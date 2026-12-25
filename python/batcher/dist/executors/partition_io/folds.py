"""Streaming, byte-bounded folds of a shuffle map-side partition.

A shuffle map task must not hold its whole partition in memory just to reduce it: at scale a
partition is ~one node's share of the input (~125M rows at 1B), and materializing it before
the reduce is the #1 distributed memory peak — the difference between a bounded worker and an
OOM-killed actor. Each fold here walks the partition's batches a `_FOLD_CHUNK_BYTES` chunk at
a time, keeping only the running reduced state, so peak memory is one chunk plus that state.

Both folds are correct by the *mergeable* invariant: the reduced state is combined
chunk-by-chunk, and combine-of-per-chunk-states equals one state over the whole partition
(the map prefix is breaker-free, so per-chunk application matches whole-partition application).
"""

from __future__ import annotations

import json
import math
import os
import tempfile

import pyarrow as pa

from batcher._internal.errors import QueryCancelledError
from batcher.config.env import env_int
from batcher.plan.types import retained_bytes

_FOLD_CHUNK_BYTES = env_int("BATCHER_FOLD_CHUNK_BYTES", 256 << 20, floor=1 << 20)
# The most a fold keeps in one running partial. Arrow's 32-bit string offsets address 2 GiB, so a
# string-keyed aggregate whose groups add up to more cannot be held as one batch at all. Half
# that leaves room for the chunk being folded in.
_MAX_PARTIAL_BYTES = env_int("BATCHER_MAX_PARTIAL_BYTES", 1 << 30, floor=1)
# How often an oversized bucket is split again. Each level re-hashes with a new salt, so more
# than one means a skewed split, and a bucket still too big after three is one group's state.
_MAX_SPLIT_DEPTH = 3


def _byte_chunks(batches, chunk_bytes: int):
    """`batches` in lists of about `chunk_bytes`, each dropped before the next is read.

    Always at least one batch per chunk. Shared by every fold here and by the probe side of
    both broadcast joins. Sized by retained bytes: the bound is on memory held, and a batch
    that windows a larger parent holds the parent whatever `nbytes` reports.
    """
    chunk: list = []
    size = 0
    for b in batches:
        chunk.append(b)
        size += retained_bytes(b)
        if size >= chunk_bytes:
            yield chunk
            chunk, size = [], 0
    if chunk:
        yield chunk


def native_partial_aggregate(
    nat, map_ir, gk, aj, partition, engine_config, on_metrics=None, query_id=None
):
    """The map-side partial of a Parquet row-group partition, read and folded by the engine.

    `streaming_partial_aggregate` below drives the fold from Python: each chunk is decoded,
    handed back, mapped (every mapped row crossing the FFI), aggregated and combined in three
    native calls, and reading overlaps computing only through a read-ahead queue. On TPC-H at
    SF1000 that held a 16-core worker at 57% with its reads served from memory. Here the
    engine's own workers read the row groups, run the map prefix and fold, all in one call
    (`bc_interp::partial_aggregate_units`), and return the same partial-state batch.

    Taken only for a split manifest of plain Parquet row groups, the shape the native reader
    serves in `scan_read`; returns None for anything else, or when the engine cannot stream
    the prefix, and the caller folds the partition the old way.

    Args:
        nat: The engine module.
        map_ir: The map prefix's IR, scanning source 0.
        gk: The group keys' JSON.
        aj: The aggregates' JSON.
        partition: The partition descriptor (`partition_descriptors`).
        engine_config: The engine config JSON.
        on_metrics: Receives the map prefix's metrics document, as the streaming fold's does.
        query_id: The cancel registration the engine polls while it folds. A cancel raises
            rather than falling back, which would read the partition again the slow way.

    Returns:
        The partial-state batch, or None to fall back.
    """
    import json

    from batcher._internal.logging import note_suppressed
    from batcher.config import active_config
    from batcher.dist.executors.scan_read import _native_uri
    from batcher.io.filesystem import resolve_filesystem
    from batcher.io.formats.structured._parquet_native import native_read_batch
    from batcher.io.predicate import to_native_predicate
    from batcher.io.splits import RowGroupSplit

    splits = partition.get("splits")
    if not splits or not all(type(s) is RowGroupSplit for s in splits):
        return None
    if not hasattr(nat, "partial_aggregate_parquet"):
        return None
    if resolve_filesystem(splits[0].path).native_read_target(splits[0].path) is None:
        return None  # a disk cache is on, and the engine reads remote files past it
    projection = partition.get("projection")
    cols = list(projection) if projection is not None else None
    try:
        schema = splits[0].schema()
        if cols is not None:
            schema = pa.schema([schema.field(c) for c in cols])
        carrier = pa.RecordBatch.from_pylist([], schema=schema)
        predicate = partition.get("predicate")
        native = to_native_predicate(predicate) if predicate is not None else None
        batch = native_read_batch(schema, None, ceiling=active_config().execution.morsel_rows)
        units = [(_native_uri(s.path), rg) for s in splits for rg in s.row_groups]
        partial, metrics = nat.partial_aggregate_parquet(
            map_ir,
            gk,
            aj,
            [carrier],
            units,
            cols,
            json.dumps(native) if native is not None else None,
            batch,
            engine_config,
            query_id=query_id,
        )
    except QueryCancelledError:
        raise  # a cancel is the answer, not a reason to read the partition the slow way
    except Exception as exc:  # the streaming fold reads the partition instead
        note_suppressed("dist", "fold a Parquet partition in the engine", exc)
        return None
    if on_metrics is not None and metrics:
        on_metrics(metrics)
    return partial


def streaming_partial_aggregate(
    nat,
    map_ir,
    gk,
    aj,
    batches,
    engine_config,
    chunk_bytes=_FOLD_CHUNK_BYTES,
    on_metrics=None,
    query_id=None,
) -> list[pa.RecordBatch]:
    """Fold a partition's batches through the (breaker-free) map prefix + partial aggregate
    into its partials, a byte-bounded chunk at a time.

    One partial, unless it outgrows `_MAX_PARTIAL_BYTES`: then it is set aside and another is
    started. A group may appear in several, which the reduce merges as it merges mappers'.

    The map side never holds the whole partition or the whole mapped output: peak is one chunk
    plus the running partial. `combine` of the per-chunk partials equals one partial over the
    whole partition (see the module note).

    `on_metrics` receives each chunk's `ExecMetrics` document. It is how the **Flight**
    aggregate keeps `Core measures`: `flight_worker.map_publish` — the map side of every
    Flight aggregate, and of the whole-row `DISTINCT` that rides it — called the unmetered
    engine here, so the driver's `drain_worker_metrics` after the barrier collected nothing
    and a distributed aggregate on a Flight fleet taught the cost model nothing at all. The
    disk aggregate beside it has always metered its map task, which is why the hole was
    invisible on any fleet that resolved to disk. Left `None` by in-process callers, which
    then run exactly as before. `query_id` is the cancel registration the engine polls.
    """
    from batcher.dist.executors.ray_runtime.metering import execute_metered

    running = None
    full: list[pa.RecordBatch] = []

    def fold(rows):
        nonlocal running
        if on_metrics is None:
            mapped = nat.execute_plan(map_ir, [rows], engine_config, query_id)
        else:
            mapped, metrics_json = execute_metered(map_ir, [rows], engine_config, query_id)
            if metrics_json:
                on_metrics(metrics_json)
        partial = nat.partial_aggregate(gk, aj, mapped)
        running = partial if running is None else nat.combine(gk, aj, [running, partial])
        if retained_bytes(running) >= _MAX_PARTIAL_BYTES:
            full.append(running)
            running = None

    for rows in _byte_chunks(batches, chunk_bytes):
        fold(rows)
    if running is not None:
        full.append(running)
    if not full:  # empty partition → the empty (schema-bearing) partial
        full = [nat.partial_aggregate(gk, aj, nat.execute_plan(map_ir, [[]], engine_config))]
    return full


def shard_partials(nat, partials, n_keys: int, n_reducers: int) -> list[list[pa.RecordBatch]]:
    """Each reducer's share of a mapper's `partials`, which without keys is all of them."""
    if n_keys == 0:
        return [partials]
    # Each partial on its own: together a bucket may be more than one batch can hold.
    shards = [nat.partition_batches([p], list(range(n_keys)), n_reducers) for p in partials]
    return [[b for part in same for b in part] for same in zip(*shards, strict=True)]


def _partial_batches(paths):
    """The batches in `paths` that hold a row, one at a time.

    An empty partial is the identity of `combine`, so there is nothing to merge in one.
    """
    from batcher.dist.shuffle_io import read_ipc

    for path in paths:
        yield from (b for b in read_ipc(path) if b.num_rows)


def fold_partial_files(nat, gk, aj, paths, budget=0) -> tuple[pa.RecordBatch | None, bool]:
    """Merge the partials in `paths` into one.

    Every merge rewrites the running partial, and a bucket fetched over the network is
    thousands of small batches. So they are gathered until they weigh as much as it does:
    each byte is then rewritten a few times however many batches it came in.

    Returns:
        `(partial, True)`, the partial being `None` when no file held a batch, or
        `(None, False)` when the merged keys would not fit in one batch, or in `budget`
        bytes (0 is unbounded). The files' sizes cannot say so: scratch may be compressed.
    """
    from batcher.dist.shuffle_io import read_ipc

    keyed = bool(json.loads(gk))
    most = min(_MAX_PARTIAL_BYTES, budget) if budget > 0 else _MAX_PARTIAL_BYTES
    step = min(_FOLD_CHUNK_BYTES, max(1, most // 2))
    running = None
    held = 0  # what `running` retains
    batches = _partial_batches(paths)
    while waiting := next(_byte_chunks(batches, max(step, held)), None):
        merged = waiting if running is None else [running, *waiting]
        # Below twice the bound the inputs together stay under what one batch can address.
        if keyed and len(merged) > 1 and sum(map(retained_bytes, merged)) >= 2 * most:
            return None, False
        running = nat.combine(gk, aj, merged)
        held = retained_bytes(running)
        if keyed and held > most:
            return None, False
    if running is None:  # no rows anywhere: an empty partial still says what the schema is
        running = next((b for path in paths for b in read_ipc(path)), None)
    return running, True


def combine_partial_files(nat, gk, aj, paths) -> list[pa.RecordBatch]:
    """Merge the partials in `paths` into a few that each fit in one batch, none finalized.

    A combiner's share of a bucket too large for one batch. Like a mapper's partials, a group
    may appear in several, and whoever reads them merges it.
    """
    full: list[pa.RecordBatch] = []
    waiting: list[pa.RecordBatch] = []
    size = 0
    for batch in _partial_batches(paths):
        held = retained_bytes(batch)
        if waiting and size + held > _MAX_PARTIAL_BYTES:
            full.append(nat.combine(gk, aj, waiting))
            waiting, size = [], 0
        waiting.append(batch)
        size += held
    return [*full, nat.combine(gk, aj, waiting)] if waiting else full


def reduce_partial_files(
    nat, gk, aj, paths, budget: int, spill_dir: str, codec: str | None, *, _depth: int = 0
) -> list[pa.RecordBatch]:
    """Merge and finalize one reducer's partials, whatever they add up to.

    In memory when they fit `budget` (0 is unbounded), out of core when they do not. A bucket
    whose result would not fit in one batch is hashed again into smaller ones, each reduced on
    its own: equal keys land together, so together they are the same relation.

    Args:
        nat: The native engine.
        gk: The group keys, as JSON.
        aj: The aggregates, as JSON.
        paths: Arrow IPC files of partials.
        budget: The reducer's memory envelope in bytes.
        spill_dir: Where to put scratch files.
        codec: The spill compression.

    Returns:
        The non-empty result batches.
    """
    from batcher.dist.shuffle_io import write_shuffle_buckets
    from batcher.dist.spill.buckets import split_salt

    on_disk = sum(os.path.getsize(p) for p in paths if os.path.exists(p))
    n_keys = len(json.loads(gk))
    # What is on disk is a floor for what the merge holds, which `fold_partial_files` measures.
    if budget <= 0 or on_disk <= budget:
        running, whole = fold_partial_files(nat, gk, aj, paths, budget)
        if whole:
            if running is None or not running.num_rows:
                return []
            result = nat.combine_finalize(gk, aj, [running])
            return [result] if result.num_rows else []
    else:
        whole = on_disk <= _MAX_PARTIAL_BYTES
    if whole or not n_keys or _depth == _MAX_SPLIT_DEPTH:
        result = nat.combine_finalize_spilling(
            gk, aj, list(paths), budget or _MAX_PARTIAL_BYTES, spill_dir, codec
        )
        return [result] if result.num_rows else []

    n_sub = 2 * max(1, math.ceil(on_disk / _MAX_PARTIAL_BYTES))
    out: list[pa.RecordBatch] = []
    with tempfile.TemporaryDirectory(prefix="bc_split_", dir=spill_dir) as scratch:
        subs: list[list[str]] = [[] for _ in range(n_sub)]
        for written, rows in enumerate(_byte_chunks(_partial_batches(paths), _FOLD_CHUNK_BYTES)):
            # One partial, not several: a bucket is written as one batch, and `combine` takes a
            # batch to hold each group once. Groups repeated within it would never be merged.
            partial = nat.combine(gk, aj, rows)
            buckets = nat.partition_batches_salted(
                [partial], list(range(n_keys)), n_sub, split_salt(_depth)
            )
            names = write_shuffle_buckets(buckets, scratch, "p", written)
            for sub, name in zip(subs, names, strict=True):
                sub.append(name)
        for sub in subs:
            out += reduce_partial_files(nat, gk, aj, sub, budget, scratch, codec, _depth=_depth + 1)
    return out


def streaming_topn(
    nat,
    local_ir,
    merge_ir,
    batches,
    engine_config,
    chunk_bytes=_FOLD_CHUNK_BYTES,
    query_id=None,
):
    """Fold a partition through the map prefix + top-N heap into one running top-N, a
    byte-bounded chunk at a time.

    A top-N is mergeable (top-k of a union is the top-k of the per-part top-ks), so the worker
    never needs the whole partition — peak is one chunk plus `k` rows. Reading the split whole
    made a worker hold ~125M rows at 1B scale to pick 100: ~25 GB, an OOM-killed actor, 130 s
    for a 100-row answer. `local_ir` is map prefix + sort + limit over the raw split; `merge_ir`
    is the same sort + limit over the projected schema — the driver's merge plan, one chunk
    earlier. `query_id` is the registration a cancelled query stops the engine through.
    """
    running: list = []

    def fold(rows):
        nonlocal running
        top = nat.execute_plan(local_ir, [rows], engine_config, query_id)
        candidates = running + [b for b in top if b.num_rows > 0]
        running = (
            list(nat.execute_plan(merge_ir, [candidates], engine_config, query_id))
            if candidates
            else []
        )

    for rows in _byte_chunks(batches, chunk_bytes):
        fold(rows)
    if not running:  # empty partition → an empty, schema-bearing result
        return nat.execute_plan(local_ir, [[]], engine_config, query_id)
    return running


def streaming_map_buckets(
    nat,
    sub_ir,
    key_names,
    batches,
    n_buckets,
    engine_config,
    chunk_bytes=_FOLD_CHUNK_BYTES,
    hot_keys=(),
    salt_count=0,
    replicate=False,
    query_id=None,
    bloom=None,
):
    """Run a join's map prefix over a partition and hash it into `n_buckets`, a chunk at a time.

    The bucketing counterpart of `streaming_partial_aggregate`, and it exists for the same
    reason. The aggregate map side was taught to stream because materializing a whole partition
    is the largest distributed memory peak there is; the *join* map side was not, and it is the
    one that hurts more — it held the partition, the whole mapped output, and then a second full
    copy of that output, because `partition_batches` gathers into fresh buffers rather than
    aliasing its input. Measured on TPC-H sf100, that is a quarter of a 600M-row `lineitem`
    landing on a 30 GB node: q9 OOM-killed two workers instead of spilling.

    Streaming removes the two terms that scale with the partition. Peak is now one chunk, that
    chunk's mapped output, and the accumulating buckets — and the buckets are what has to exist
    regardless, since they are the mapper's actual result.

    Correct for the same reason the fold is: the map prefix is breaker-free, so applying it per
    chunk equals applying it to the whole partition, and hashing on the same keys sends a row to
    the same bucket whichever chunk it arrived in.

    That precondition is not an assumption — it is enforced before the query reaches here.
    `executor._join_sides_are_map_only` refuses the distributed join path for a side carrying a
    breaker (that shape is `requires_staging`, and the inner breaker runs as its own stage
    first), precisely because a breaker evaluated per *partition* already returns wrong answers:
    `limit(5).join(dim)` kept five rows on each of four workers and returned twenty. Chunking
    within a partition is safe exactly where partitioning already is.

    There is one deliberate exception, and it is the reason to say "breaker-free" rather than
    "no breaker ever": a **mergeable** breaker whose reducer re-applies it. The keyed dedup
    (`executors/distinct.py`) passes its own `Distinct` node as `sub_ir` so each mapper reduces
    before it ships, and that is sound for the property `limit` lacks — the reduction is
    idempotent and associative, so reducing per chunk and reducing the union of those results
    gives the rows reducing the whole partition would. A caller relying on this must re-apply
    the operator on the reduce side; nothing here can check that it does.

    Args:
        nat: The native engine module.
        sub_ir: The map prefix's plan IR, as JSON.
        key_names: The join key columns to hash on.
        batches: The partition's batches, as an iterator (not a materialized list).
        n_buckets: How many hash buckets to produce.
        engine_config: The worker's engine config JSON.
        chunk_bytes: Bytes of input to accumulate before running the prefix over them.
        hot_keys: Skewed key values (as strings), which are spread across `salt_count`
            sub-buckets instead of all landing on one reducer. Empty disables salting.
        salt_count: Sub-buckets per hot key. `0` disables salting.
        replicate: True on the build side (every hot row goes to *all* of its key's
            sub-buckets, so each salted reducer can match it), False on the probe side
            (each hot row goes to one). Cold keys hash identically either way, which is
            what leaves the joined relation unchanged.
        query_id: The cancel registration the engine polls while it runs the prefix.
        bloom: A bloom filter over the other side's keys. Rows it rules out are dropped
            before they are hashed; it never drops a row that has a match.

    Returns:
        `n_buckets` lists of `RecordBatch`, empty ones included, so a reducer's failed fetch
        still means a lost worker rather than an empty bucket.
    """
    # Salting is per-chunk-safe for the same reason plain bucketing is: a row's bucket is a
    # function of its key alone, so which chunk it arrived in cannot change where it lands.
    salted = bool(salt_count) and bool(hot_keys) and len(key_names) == 1
    buckets: list[list] = [[] for _ in range(n_buckets)]
    key_idx: list[int] = []

    def run(rows):
        nonlocal key_idx
        mapped = nat.execute_plan(sub_ir, [rows], engine_config, query_id)
        if not mapped:
            return
        if not key_idx:
            key_idx = [mapped[0].schema.get_field_index(k) for k in key_names]
        if bloom is not None:
            mapped = nat.bloom_filter_batches(mapped, key_idx, bloom)
        if n_buckets == 1:
            buckets[0].extend(mapped)
            return
        parts = (
            nat.salted_partition_batches(
                mapped, key_idx, n_buckets, list(hot_keys), salt_count, replicate
            )
            if salted
            else nat.partition_batches(mapped, key_idx, n_buckets)
        )
        for i, part in enumerate(parts):
            buckets[i].extend(part)

    for rows in _byte_chunks(batches, chunk_bytes):
        run(rows)
    return buckets


def streaming_divide(
    run, divide, batches, n_buckets: int, chunk_bytes=_FOLD_CHUNK_BYTES
) -> tuple[list[list[pa.RecordBatch]], pa.Schema | None]:
    """Map a partition and divide its rows into `n_buckets`, a chunk at a time.

    For a shuffle that chooses a row's bucket by something other than a hash of named columns,
    such as the key ranges of a sort. Correct under the precondition `streaming_map_buckets`
    documents: the map prefix is breaker-free, and `divide` looks at each row alone. Rows keep
    their arrival order within a bucket, which decides ties in a stable sort.

    Args:
        run: Runs the map prefix over a list of batches.
        divide: Splits mapped batches into `n_buckets` lists.
        batches: The partition's batches, as an iterator.
        n_buckets: How many buckets `divide` returns.
        chunk_bytes: Bytes of input to read before mapping them.

    Returns:
        The buckets, and the mapped rows' schema (`None` when `run` returned no batch).
    """
    buckets: list[list[pa.RecordBatch]] = [[] for _ in range(n_buckets)]
    schema = None
    for rows in _byte_chunks(batches, chunk_bytes):
        mapped = run(rows)
        if not mapped:
            continue
        schema = mapped[0].schema
        for bucket, part in zip(buckets, divide(mapped), strict=True):
            bucket.extend(part)
    return buckets, schema
