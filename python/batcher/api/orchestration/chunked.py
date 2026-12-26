"""Run a scan-heavy plan with its largest input streamed into the engine, not read up front.

The in-memory path resolves every source to Arrow before the engine starts
(`stages.resolve_sources`), so its peak memory is the whole projected input, and reading and
computing strictly alternate. On a table larger than memory that routed the query out of core —
TPC-H sf100 q5 ran in 3 s on a 240 GB box and in 233 s on a 92 GB one, the difference being
entirely the spill path — and on one that fits, the read and the engine could never overlap.

Here the plan's driving source is handed to the engine as an iterator of chunks
(`core.execute_local_chunked`): each is a group of Parquet files decoded by the concurrent native
reader while the engine folds the previous one (`dist.spill.iter_spill_chunks`). Every other
source is resolved exactly as the in-memory path resolves it. The engine decides whether the plan
has a shape it can serve this way (`bc_interp::stream::chunked::chunkable`) and the result is the
same rows the resident path returns; a plan it cannot serve, or an aggregate whose state outgrows
the envelope, returns `None` here and takes the path it would have taken anyway.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections import Counter
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from batcher import core
from batcher.api.orchestration.chunked_sideways import (
    _scans,
    _stage,
    _walk,
    run_partitioned_build,
    run_staged_held,
    run_staged_sideways,
)
from batcher.api.orchestration.sizing import projected_input_bytes
from batcher.api.orchestration.stages import read_scanned
from batcher.io.predicate import conjuncts

if TYPE_CHECKING:
    from batcher.io.source import Source
    from batcher.plan.physical import PhysicalPlan

__all__ = [
    "CHUNKED_MIN_INPUT_BYTES",
    "UNITS_MIN_INPUT_BYTES",
    "chunk_worthy",
    "execute_chunked",
    "memory_refusal_error",
    "refused_for_memory",
    "run_chunked",
    "units_worthy",
]

#: Projected bytes of the driving source above which chunked streaming is taken even when the
#: whole input would fit in memory. Below it the resident path's read is short enough that
#: overlapping it buys nothing and the chunked path's per-chunk parallel steps are pure overhead.
CHUNKED_MIN_INPUT_BYTES = 8 << 30


#: Projected input bytes above which the engine reads a Parquet driving source itself, row group
#: by row group (`io.formats.structured.parquet.units`), rather than having it decoded whole
#: first. Below it the read is small enough that how it is scheduled does not show.
#:
#: This was 64 MiB, on the reading that a short read gains nothing from overlapping with the
#: compute. The overlap was never the point at that size; the resident read's *fixed* costs
#: are -- a Python thread per file, each batch conformed by a Python loop (`_normalize`), the
#: whole relation crossing the FFI before the engine starts. ClickBench's
#: ``COUNT(*) WHERE AdvEngineID <> 0`` over 10M rows projects one `Int16` column, sat under
#: the old bar, and spent 17 ms reading resident plus 30 ms executing for 54 ms in all; read
#: by the engine's workers it took 16 ms, against DuckDB's 25. One-file reads of 1,000 to
#: 1,000,000 rows measured the same or faster on the unit path (2.7 vs 2.7 ms, 3.6 vs 4.1 ms,
#: 8.5 vs 12.4 ms grouped). The floor stays at 1 MiB so that a query over a small input does not
#: pay the eligibility checks to find out; a query over in-memory sources alone, which can never
#: take this path, does not ask at all (`_reads_parquet`).
UNITS_MIN_INPUT_BYTES = 1 << 20


def units_worthy(input_bytes: int) -> bool:
    """Whether an input this large is worth letting the engine read row group by row group."""
    return input_bytes >= UNITS_MIN_INPUT_BYTES


def chunk_worthy(input_bytes: int) -> bool:
    """Whether an input this large is worth streaming even when it would fit in memory."""
    return input_bytes >= CHUNKED_MIN_INPUT_BYTES


#: Set when the chunked route gave way because memory ran out -- an estimate over its budget,
#: or the machine's headroom (`bc_resource::headroom`) -- for the run of `run_chunked` it last
#: started. Read by `refused_for_memory`.
_MEMORY_REFUSED: ContextVar[bool] = ContextVar("batcher_chunked_memory_refused", default=False)


def refused_for_memory() -> bool:
    """Whether the last `run_chunked` returned `None` because memory ran out.

    The caller must not answer such a refusal the way it answers a shape the chunked route does
    not take, by reading every source into memory: that is the one route certain to need more
    than the streaming one that just ran short. It goes out of core instead.
    """
    return _MEMORY_REFUSED.get()


def memory_refusal_error() -> Exception:
    """The error for a memory refusal whose plan has no out-of-core path to take instead.

    Raised rather than answered by running the plan resident, which needs every source in
    memory at once (see `refused_for_memory`).
    """
    from batcher._internal.errors import MemoryBudgetExceededError

    return MemoryBudgetExceededError(
        "the query ran out of memory streaming its input and this plan's shape has no "
        "out-of-core path; raise memory.max_memory_bytes or run it distributed"
    )


def run_chunked(
    plan, opt: PhysicalPlan, ctx, sources: list[Source], *, input_bytes: int, spill: bool
) -> pa.Table | None:
    """`execute_chunked` for the conductor: timed as a phase, returned as a table, or `None`.

    Tried when the query is going out of core (`spill`) or its projected input is large enough
    that streaming it pays (`chunk_worthy`, `units_worthy`); `None` without trying otherwise.
    After a `None`, `refused_for_memory` says whether memory was the reason.
    """
    from batcher.api._join_helpers import _empty_result_schema
    from batcher.api.orchestration import phases

    _MEMORY_REFUSED.set(False)

    python_chunks = spill or chunk_worthy(input_bytes)
    if not (python_chunks or (units_worthy(input_bytes) and _reads_parquet(sources, opt))):
        return None

    phases.begin("core.execute.chunked")
    mark = time.perf_counter()
    batches = execute_chunked(
        sources,
        opt,
        lambda i: projected_input_bytes(sources, opt.source_projections, [i]),
        python_chunks=python_chunks,
        feedback=ctx.hub,
        profile=ctx.profile,
    )
    phases.record("core.execute.chunked", time.perf_counter() - mark, profile=ctx.profile)
    if batches is None:
        return None
    return pa.Table.from_batches(
        batches,
        schema=batches[0].schema if batches else _empty_result_schema(plan, ctx.columns),
    )


def execute_chunked(
    sources: list[Source],
    opt: PhysicalPlan,
    input_bytes_of,
    *,
    python_chunks: bool = True,
    feedback=None,
    profile=None,
) -> list[pa.RecordBatch] | None:
    """The plan's result with its driving source streamed in chunks, or `None` when it cannot be.

    Args:
        sources: The plan's bound sources.
        opt: The optimized physical plan, with its pushed projections and predicates.
        input_bytes_of: Maps a source id to its projected input bytes; picks the driving one.
        python_chunks: Whether a source the engine cannot read itself may be streamed from the
            control plane in chunks. Without it only the engine's own row-group read is tried.
        feedback: Where the engine records its per-operator metrics.
        profile: The query's profile, which is handed those metrics and what the run cost.

    Returns:
        The result batches, or `None` when no source can stream itself, the engine cannot run
        the plan's shape chunked, or the aggregate state outgrew the envelope.
    """
    from batcher.dist.spill.scratch import iter_spill_chunks, spill_chunk_bytes

    run_stage = _stage_runner(python_chunks, profile)
    # Always the largest source, never the one that would need no join swapped: the choice has
    # to be the same for a query and every subquery the control plane evaluates first, because
    # TPC-H q15 compares a grouped `sum` for *equality* with a `max` of the same sums, and two
    # executors summing in different orders disagree in the last bit. Preferring an unswapped
    # source was measured doing exactly that (q15 returned no row), and on q4/q10/q18 it
    # streamed a small table to hash `lineitem`, 1.4-1.7x slower.
    if opt.prefer_sideways:
        # A decorrelated aggregate over a relation the chunks do not drive: run the outer side
        # first and stream the aggregate restricted to its keys (`chunked_sideways`). Tried
        # before the plan is judged chunkable, because its stages can be when the plan is not:
        # a semi join whose build side is the largest relation (`chunked_sideways._sideways_join`).
        staged = run_staged_sideways(
            sources,
            opt,
            input_bytes_of,
            run_stage,
        )
        if staged is not None:
            return staged
    # A selective build side over the driving scan runs first, so the join it feeds streams its
    # probe side instead of hashing it (`run_staged_build`; TPC-H q12 at sf1000).
    built = run_staged_build(
        sources,
        opt,
        input_bytes_of,
        run_stage,
        _held_limit(),
    )
    if built is not None:
        return built
    # An aggregate over an input too large to hold whole runs first, streaming that input, and
    # the rest reads its result (`chunked_sideways.run_staged_held`; TPC-H q18 at sf1000).
    held = run_staged_held(
        sources,
        opt,
        input_bytes_of,
        run_stage,
        _held_limit(),
    )
    if held is not None:
        return held
    driving = _driving_source(sources, opt, input_bytes_of)
    if driving is None or not core.plan_chunkable(opt, driving):
        return None
    # Kyber's sideways verdict on a plan that also reads the driving table through another binding
    # means the resident, materializing route restricts that binding's aggregate to the probe
    # side's keys, which the row-group read would bypass (TPC-H q21: ~660 ms routed, ~1,030 ms
    # not). Only then: with the table read once, the verdict is about an aggregate *over* the
    # streamed rows, and keeping the row-group read keeps a query and the subqueries evaluated
    # before it on one executor — TPC-H q15 compares their float sums for equality, and taking
    # this branch on the verdict alone returned no row.
    sideways = opt.prefer_sideways and _shared(sources, opt, driving)
    units = None if sideways else _unit_read(sources[driving], *_pushed(opt, driving))
    if units is None and not python_chunks:
        return None
    projection, predicate = _pushed(opt, driving)
    carrier = _schema_carrier(sources[driving], projection)
    if carrier is None:
        return None
    others = set(opt.scanned_source_ids()) - {driving}
    native = _native_reads(sources, opt, others) if units is not None else {}
    reads = read_scanned(sources, opt, others - native.keys())
    resident: list[list[pa.RecordBatch]] = [
        reads[i][0] if i in reads else [] for i in range(len(sources))
    ]
    resident[driving] = [carrier]
    for i, (schema_carrier, _) in native.items():
        resident[i] = [schema_carrier]
    try:
        if units is not None:
            out, ops, usage = core.execute_local_parquet(
                opt,
                resident,
                driving,
                units,
                _held_budget(),
                feedback,
                {i: read for i, (_, read) in native.items()},
            )
        else:
            chunks = iter_spill_chunks(sources[driving], projection, predicate, spill_chunk_bytes())
            out, ops, usage = core.execute_local_chunked(
                opt, resident, driving, chunks, _held_budget(), feedback
            )
        if profile is not None:
            profile.metric_ops = ops
            profile.record_usage(usage)
        return out
    except Exception as exc:
        if type(exc).__name__ != "MemoryBudgetExceededError":
            raise
        _MEMORY_REFUSED.set(True)
        # The build sides outgrew the envelope: try the plan in passes that each hold a slice
        # of its largest build (`chunked_sideways.run_partitioned_build`) before handing it to
        # the out-of-core route, which spills every join. Never from inside a pass.
        return _partitioned(sources, opt, input_bytes_of, run_stage, str(exc))


#: Relational operators a staged build side may hold. Row-wise only, so its output is a subset
#: of the driving scan's rows and Kyber's estimate of it is a filter selectivity.
_ROW_WISE = frozenset({"filter", "project", "scan"})

#: How many times fewer rows than the driving scan a build side over it must be estimated to
#: hold before it is staged rather than swapped onto the probe spine.
_STAGED_BUILD_RATIO = 16


def run_staged_build(
    sources: list[Source],
    opt: PhysicalPlan,
    input_bytes_of,
    run_stage,
    held_limit: int,
) -> list[pa.RecordBatch] | None:
    """The plan's result with a selective build side over the driving scan run first, or `None`.

    The chunked executors stream the driving relation through a join's *probe* side, so an inner
    join whose build side reads it is swapped (`bc_interp::stream::chunked::orient`), and the
    join's other input -- whatever its size -- becomes the hash table. When Kyber built the
    driving side because a filter makes it small, that swap hashes the large side instead.
    TPC-H q12 is the shape: `orders JOIN lineitem` with `lineitem` filtered to ~0.5% of its
    rows. Swapped, sf1000 hashed all 1.5B `orders` rows and ran in 64-118 s against DuckDB's 9.

    Here that build side -- filters and projections over the driving scan alone -- runs first as
    its own streamed stage, and the plan reads its result as a held input; the next-largest
    source then drives. Only a side Kyber estimates at most `1/_STAGED_BUILD_RATIO` of the
    scan, and within `held_limit`, is staged, because the stage holds every row it keeps.

    Args:
        sources: The plan's bound sources.
        opt: The optimized physical plan.
        input_bytes_of: Maps a source id to its projected input bytes; picks the driving scan.
        run_stage: Runs one stage on the chunked path (`execute_chunked`).
        held_limit: Bytes the staged result may be estimated to hold.

    Returns:
        The result batches, or `None` when no build side qualifies or a stage declined.
    """
    scanned = _scans(opt.ir)
    if len(set(scanned)) < 2:
        return None
    driving = max(set(scanned), key=input_bytes_of)
    found = _selective_build(opt, driving, input_bytes_of(driving), held_limit)
    if found is None or scanned.count(driving) != 1:
        return None
    path, subtree = found
    out = run_stage(list(sources), _stage(opt, copy.deepcopy(subtree)))
    if not out:
        return None
    from batcher.io.source import InMemorySource

    staged = [*sources, InMemorySource(out, zone_maps=False, ephemeral=True)]
    ir = copy.deepcopy(opt.ir)
    parent = ir
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = {"op": "scan", "source_id": len(staged) - 1}
    return run_stage(staged, _stage(opt, ir))


def _selective_build(
    opt: PhysicalPlan, driving: int, driving_bytes: int, held_limit: int
) -> tuple[tuple, dict[str, Any]] | None:
    """The path and subtree of an inner join's row-wise build side over `driving`, if selective."""
    relations = [(path, node) for path, node in _walk(opt.ir) if "e" not in node]
    if len(opt.ops) != len(relations):
        return None  # the estimates are keyed by pre-order position; without them, no verdict
    est = {path: opt.ops[i].properties.est_rows for i, (path, _) in enumerate(relations)}
    scan_rows = next(
        (est[p] for p, n in relations if n.get("op") == "scan" and n["source_id"] == driving),
        math.nan,
    )
    if not scan_rows > 0:
        return None
    for path, node in relations:
        if node.get("op") != "hash_join" or node.get("join_type") != "inner":
            continue
        build = node["right"]
        kinds = [n.get("op") for _, n in _walk(build) if "e" not in n]
        if set(kinds) - _ROW_WISE or "filter" not in kinds or _scans(build) != [driving]:
            continue
        rows = est[(*path, "right")]
        if not rows * _STAGED_BUILD_RATIO <= scan_rows:
            continue  # NaN, an unsized side, compares false too
        if driving_bytes * rows / scan_rows > held_limit:
            continue
        return (*path, "right"), build
    return None


def _pushed(opt: PhysicalPlan, i: int) -> tuple[list[str] | None, dict | None]:
    """The projection and predicate the plan pushed into source `i`'s scan."""
    return opt.source_projections.get(i), opt.source_predicates.get(i)


def _native_reads(
    sources: list[Source], opt: PhysicalPlan, ids: set[int]
) -> dict[int, tuple[pa.RecordBatch, Any]]:
    """The scans in `ids` the engine can read itself: `{id: (schema carrier, unit read)}`.

    The rest of a row-group execution's scans are read here and handed over resident, which
    exports every decoded batch to pyarrow and imports it back: on 64 cores at TPC-H sf100 that
    left q18 ~300 ms with the cores idle before the engine started. A scan qualifies when
    `parquet.units` says the engine's read returns the same rows, and when no other binding in
    `ids` reads the same source object: `read_scanned` reads such bindings once for all of them,
    which reading each here would undo. A pushed row cap or ordering keeps the resident read,
    which applies them.

    Bindings of one source that push the same filter are the exception (`_filtered_alike`):
    each is read here, filtered as it is decoded, so reading it twice costs what its filter
    keeps. TPC-H q2 binds `part` twice behind `p_size = 15 AND
    p_type LIKE '%BRASS'`; read once here it was all 20M rows decoded, exported and imported
    back, ~155 of the query's 418 ms at sf100, before the engine filtered it twice.
    """
    shared = Counter(id(sources[i]) for i in ids)
    out: dict[int, tuple[pa.RecordBatch, Any]] = {}
    for i in sorted(ids):
        if shared[id(sources[i])] > 1 and not _filtered_alike(sources, opt, ids, i):
            continue
        if opt.source_limits.get(i) is not None:
            continue
        if opt.source_orderings.get(i):
            continue
        projection, predicate = _pushed(opt, i)
        read = _unit_read(sources[i], projection, predicate)
        carrier = None if read is None else _schema_carrier(sources[i], projection)
        if read is not None and carrier is not None:
            out[i] = (carrier, read)
    return out


def _filtered_alike(sources: list[Source], opt: PhysicalPlan, ids: set[int], i: int) -> bool:
    """Whether every binding in `ids` reading `sources[i]` pushes one filter, in any order.

    The filter must be there: an unfiltered source read once per binding is decoded whole
    each time, which is what `read_scanned`'s one read for all of them avoids.
    """
    terms = _filter_terms(opt.source_predicates.get(i))
    return terms is not None and all(
        _filter_terms(opt.source_predicates.get(j)) == terms
        for j in ids
        if sources[j] is sources[i]
    )


def _filter_terms(predicate: dict | None) -> list[str] | None:
    """`predicate`'s conjuncts, each spelled canonically, sorted; `None` for no predicate."""
    if predicate is None:
        return None
    return sorted(json.dumps(term, sort_keys=True) for term in conjuncts(predicate))


def _shared(sources: list[Source], opt: PhysicalPlan, i: int) -> bool:
    """Whether another binding the plan scans reads the same source object as binding `i`."""
    return any(j != i and sources[j] is sources[i] for j in opt.scanned_source_ids())


def _reads_parquet(sources: list[Source], opt: PhysicalPlan) -> bool:
    """Whether the plan scans a source the engine can read row group by row group (`_unit_read`).

    Without control-plane chunks that read is the only one `execute_chunked` can stream, and every
    route it tries ends there, so a plan over in-memory sources alone always comes back `None`.
    Asking first spares such a plan the staged routes' analysis, deep copies of its IR included:
    1.04 ms of a warm TPC-H sf1 q21 in memory, 27.6 ms in all.
    """
    from batcher.io.formats.structured.parquet.source import ParquetSource

    return any(
        type(sources[i]) is ParquetSource for i in opt.scanned_source_ids() if i < len(sources)
    )


def _unit_read(source: Source, projection: list[str] | None, predicate: dict | None):
    """The engine's own row-group read of `source` (`parquet.units`), or None."""
    from batcher.io.formats.structured.parquet.source import ParquetSource
    from batcher.io.formats.structured.parquet.units import unit_read

    if type(source) is not ParquetSource:
        return None
    return unit_read(source, projection, predicate)


def _held_budget() -> int:
    """Bytes the chunked path may hold: half the memory envelope.

    What it holds grows with the answer, not the input — a grouped aggregate's state, or every
    output row of a plan with no aggregate (an adaptive stage whose root is a join). TPC-H sf100
    q9 stages `lineitem JOIN orders` whole, 600M rows, and held without a bound that was an OOM
    kill at 71 GB. Half leaves the resident build sides and the two in-flight chunks room.
    """
    from batcher._internal.hardware.memory import machine_memory_bytes
    from batcher.config import active_config

    return (active_config().memory.max_memory_bytes or machine_memory_bytes()) // 2


#: Set while `_partitioned` runs its passes, so a pass that still does not fit declines rather
#: than partitioning again.
_PARTITIONING: ContextVar[bool] = ContextVar("batcher_partitioning", default=False)

_BUDGET_MESSAGE = re.compile(r"\((\d+) bytes\) exceeds the memory budget \((\d+) bytes\)")


def _stage_runner(python_chunks: bool, profile):
    """Runs one stage of a staged plan on the chunked path, adding what it cost to `profile`.

    Only the cost. A stage's operators are numbered against the stage's own plan, so its counts
    would land on whichever of the query's operators share those ids.
    """

    def run(srcs: list[Source], stage: PhysicalPlan) -> list[pa.RecordBatch] | None:
        own = None if profile is None else type(profile)()
        out = execute_chunked(
            srcs,
            stage,
            lambda i: projected_input_bytes(srcs, stage.source_projections, [i]),
            python_chunks=python_chunks,
            profile=own,
        )
        if own is not None:
            profile.usage = profile.usage.merged(own.usage)
        return out

    return run


def _partitioned(sources, opt, input_bytes_of, run_stage, message: str):
    """`run_partitioned_build` for a build-side budget refusal, or `None`."""
    found = _BUDGET_MESSAGE.search(message)
    if found is None or "join build sides" not in message or _PARTITIONING.get():
        return None
    token = _PARTITIONING.set(True)
    try:
        return run_partitioned_build(
            sources,
            opt,
            input_bytes_of,
            run_stage,
            int(found.group(1)),
            int(found.group(2)),
        )
    finally:
        _PARTITIONING.reset(token)


def _held_limit() -> int:
    """Projected bytes above which an input the chunks do not drive is staged rather than held.

    A quarter of what the chunked path may hold: the input is read whole and decoded chunks and
    their concatenation coexist, so a held input costs about twice its projected bytes, and the
    builds and in-flight chunks beside it need the rest. On a 247 GiB node that is ~30 GB, which
    TPC-H sf1000 `lineitem` passes and sf100 does not.
    """
    return _held_budget() // 4


def _driving_source(sources: list[Source], opt: PhysicalPlan, input_bytes_of) -> int | None:
    """The chunked source whose filters keep the most projected bytes, or None.

    None when the source reading the most bytes cannot read itself in chunks: the plan then
    stays on the resident path, as it always has. Otherwise the driving scan streams and every
    other one is held and hashed, so among the sources that can stream, what each one *keeps*
    decides, not what it reads. Ranked on bytes read, TPC-H q16 at sf100 drove `part` (four
    columns, two of them strings) over `partsupp` (two integers), whose 80M rows the engine then
    held and hashed for ~150 ms a run; the filters above `part` keep 15% of it.
    """
    scanned = [i for i in opt.scanned_source_ids() if i < len(sources)]
    if not scanned:
        return None
    if any(opt.source_limits.get(i) is not None for i in scanned):
        return None  # a pushed row cap is a property of the whole read, not of each chunk
    streams = [i for i in scanned if callable(getattr(sources[i], "iter_chunks", None))]
    if max(scanned, key=input_bytes_of) not in streams:
        return None
    kept = _kept_shares(opt)
    return max(streams, key=lambda i: input_bytes_of(i) * kept.get(i, 1.0))


def _kept_shares(opt: PhysicalPlan) -> dict[int, float]:
    """Per scanned source, the share of its rows the filters directly above its scan keep.

    Read from the plan's own estimates: the rows of the highest `Filter` in the run of filters
    and projections over the scan, against the scan's. A source scanned more than once, or
    whose estimates are missing, keeps its full size, which is the old ranking.
    """
    parent = {i: op for op in opt.ops for i in op.inputs}
    shares: dict[int, float] = {}
    seen: set[int] = set()
    for op in opt.ops:
        source = op.params.get("source_id") if op.kind == "Scan" else None
        if source is None:
            continue
        if source in seen:
            shares.pop(source, None)
            continue
        seen.add(source)
        rows, kept, node = op.properties.est_rows, None, parent.get(op.op_id)
        while node is not None and node.kind in ("Filter", "Project"):
            if node.kind == "Filter":
                kept = node.properties.est_rows
            node = parent.get(node.op_id)
        if kept is not None and rows > 0 and 0 <= kept <= rows:
            shares[source] = kept / rows
    return shares


def _schema_carrier(source: Source, projection: list[str] | None) -> pa.RecordBatch | None:
    """A zero-row batch with the columns the driving scan reads, in the order it reads them."""
    schema = source.schema()
    if projection is not None:
        try:
            schema = pa.schema([schema.field(c) for c in projection])
        except KeyError:
            return None
    return pa.RecordBatch.from_pylist([], schema=schema)
