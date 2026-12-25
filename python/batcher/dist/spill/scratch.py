"""Spill scratch: where an out-of-core query's bytes go, and how its input is fed in.

The plumbing every spilling breaker stands on, independent of *which* breaker is spilling:
resolving the scratch directory, building the tiered (local -> remote) store, capping the
open-file fan-out, and streaming a source into morsels small enough that the input never
bounds peak memory. `aggregate` and `dist.spill_breakers` are the operators that use it.
"""

from __future__ import annotations

from collections.abc import Iterator

import pyarrow as pa

from batcher.carbonite.spill.scratch import make_store, scratch_dir
from batcher.io.source import Source, iter_source
from batcher.plan.logical import LogicalPlan
from batcher.plan.types import logical_bytes

#: The scratch-directory and store construction both this path and the result cache's
#: disk tier need, defined once in `carbonite.spill.scratch`. Aliased under the private
#: names this module's callers already import rather than re-implemented here: `dist` may
#: import `carbonite`, and a second copy of the volume-selection rule is exactly the
#: copy-paste `.claude/rules/architecture.md` forbids between subsystems.
_work_dir = scratch_dir
_make_store = make_store


# The smallest chunk an out-of-core partition phase feeds the engine at once, whatever the
# memory budget (`spill_chunk_bytes`). A source's batch size is not the engine's to trust: a
# batch of the whole input makes peak memory scale with the input, and 256-row batches ran ~30x
# slower than 256K-row ones through the identical spill, one engine dispatch at a time.
_SPILL_INPUT_CHUNK_BYTES = 8 << 20  # 8 MiB


def map_projection(plan: LogicalPlan, source_id: int) -> list[str] | None:
    """The columns `source_id` must produce for `plan` — Kyber's answer, for a spill phase.

    Every out-of-core partition phase reads its source through `iter_spill_chunks`, and
    every one of them read it *whole*: the `projection` parameter existed and no call site
    ever passed one. Out-of-core is exactly where that costs the most, because the source
    read is the dominant IO of a spilling aggregate, join, sort, or window, and a column the
    plan never touches is decoded, chunked, hash-partitioned, compressed, written to disk,
    and read back again.

    Asked of the **breaker**, not of its map sub-plan. The sub-plan a partition phase
    executes per morsel is often a bare `Scan`, which requires every column by definition —
    what narrows the read is the operator above it (the aggregate's keys and arguments, the
    sort's key and output, the join's keys and projection). Asking Kyber keeps the decision
    in Kyber's lane.

    Args:
        plan: The breaker being spilled, rooted above the scan.
        source_id: The scan whose projection is wanted.

    Returns:
        The projection for that source, or ``None`` when the plan does not narrow it.
    """
    from batcher import kyber

    return kyber.required_columns_per_source(plan).get(source_id)


def map_predicate(plan: LogicalPlan, source_id: int) -> dict | None:
    """The predicate `source_id` may be read under for `plan` — Kyber's answer, for a spill phase.

    The sibling of `map_projection`, and missing for the same reason it once was: every spill
    phase read its source unfiltered, so `collect(spill=True)` over a Parquet table decoded
    every row group a pushed predicate would have pruned, where `collect()` over the same plan
    pruned them. Sound for the same reason pushdown is sound anywhere: the phase's map
    sub-plan still carries the `Filter` directly above the scan and applies it to each morsel,
    so a reader that returns a superset -- or ignores the predicate -- changes nothing.

    Args:
        plan: The breaker being spilled, rooted above the scan.
        source_id: The scan whose predicate is wanted.

    Returns:
        The predicate IR for that source, or ``None`` when nothing may be pushed to it.
    """
    from batcher.kyber.rules.projections import required_predicates_per_source

    return required_predicates_per_source(plan).get(source_id)


# Cap on simultaneously-open spill files: the partition phase holds one writer per
# non-empty bucket open at once, so an unbounded `num_partitions` would exhaust the
# process file-descriptor limit at scale. Capping keeps FDs bounded; a bigger
# data volume is then absorbed by grace recursion into larger-then-split
# buckets rather than more files.
_FD_SAFE_PARTITIONS = 1024


def _fd_safe(n_buckets: int) -> int:
    return max(1, min(n_buckets, _FD_SAFE_PARTITIONS))


def spill_chunk_bytes() -> int:
    """Decoded bytes an out-of-core partition phase reads per chunk: 1/16 of the envelope.

    A phase is bounded by the chunk plus what it holds between chunks, not by the input, so its
    chunk can be far larger than `_SPILL_INPUT_CHUNK_BYTES` -- and must be. A partitioner
    returns one batch per bucket for whatever it is given, so a small chunk makes every spill
    write a few KB. A small chunk is also one engine
    call per quarter-million rows: TPC-H sf100 `lineitem` took 2,448 calls, each too small to
    fill the cores, with the read serialized in front of every one. A sixteenth of the budget
    keeps two chunks (the one folding and the one prefetching) well inside it; the clamp keeps
    a small envelope from shrinking a chunk below useful and a huge one from taking seconds
    per chunk.
    """
    from batcher._internal.hardware.memory import machine_memory_bytes
    from batcher.config import active_config

    budget = active_config().memory.max_memory_bytes or machine_memory_bytes()
    return max(_SPILL_INPUT_CHUNK_BYTES, min(2 << 30, budget // 16))


def iter_spill_chunks(
    source: Source,
    projection: list[str] | None,
    predicate: dict | None,
    target_bytes: int,
) -> Iterator[list[pa.RecordBatch]]:
    """Yield `source` as lists of batches of about `target_bytes`, the next one prefetched.

    A source that can read itself a group of files at a time (`iter_chunks`, Parquet) does,
    through its concurrent native reader; any other source's stream is grouped into lists as
    it arrives. The batches are never concatenated -- the engine takes a list of morsels, so
    compacting them would be a copy of the whole input for nothing -- and one larger than the
    target is cut into zero-copy slices, so a table held as a single batch still spills in
    pieces.

    The next chunk is read on a background thread while the caller folds the current one, so
    reading and computing overlap instead of alternating. Both the native reader and the
    engine release the GIL for their work. Order is preserved, which no caller relies on
    (every fold is associative and commutative) but costs nothing to keep.
    """
    chunked = getattr(source, "iter_chunks", None)
    if callable(chunked):
        chunks = chunked(projection, predicate, target_bytes)
    else:
        chunks = grouped(iter_source(source, projection, predicate), target_bytes)
    yield from _prefetched(chunks)


def grouped(batches: Iterator[pa.RecordBatch], target_bytes: int) -> Iterator[list[pa.RecordBatch]]:
    """`batches`, in order, as lists of at most `target_bytes` (or of one larger row)."""
    pending: list[pa.RecordBatch] = []
    pending_bytes = 0
    for batch in batches:
        for piece in _sliced(batch, target_bytes):
            nbytes = logical_bytes(piece)
            if pending and pending_bytes + nbytes > target_bytes:
                yield pending
                pending, pending_bytes = [], 0
            pending.append(piece)
            pending_bytes += nbytes
    if pending:
        yield pending


def _sliced(batch: pa.RecordBatch, target_bytes: int) -> Iterator[pa.RecordBatch]:
    """`batch` as zero-copy views of about `target_bytes`, itself if it is no larger."""
    nbytes = logical_bytes(batch)
    if nbytes <= target_bytes:
        if batch.num_rows:
            yield batch
        return
    rows = max(1, target_bytes * batch.num_rows // nbytes)
    for off in range(0, batch.num_rows, rows):
        yield batch.slice(off, rows)


def _prefetched(chunks: Iterator[list[pa.RecordBatch]]) -> Iterator[list[pa.RecordBatch]]:
    """`chunks`, with the next one produced on a worker thread while the caller works."""
    from concurrent.futures import ThreadPoolExecutor

    source = iter(chunks)
    sentinel: list[pa.RecordBatch] | None = None
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="batcher-spill-read") as pool:
        pending = pool.submit(next, source, sentinel)
        while True:
            chunk = pending.result()
            if chunk is sentinel:
                return
            pending = pool.submit(next, source, sentinel)
            yield chunk
