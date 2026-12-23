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

import pyarrow as pa

from batcher._internal.errors import QueryCancelledError
from batcher.config.env import env_int
from batcher.plan.types import retained_bytes

_FOLD_CHUNK_BYTES = env_int("BATCHER_FOLD_CHUNK_BYTES", 256 << 20, floor=1 << 20)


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
    from batcher.io.formats.structured._parquet_native import native_read_batch
    from batcher.io.predicate import to_native_predicate
    from batcher.io.splits import RowGroupSplit

    splits = partition.get("splits")
    if not splits or not all(type(s) is RowGroupSplit for s in splits):
        return None
    if not hasattr(nat, "partial_aggregate_parquet"):
        return None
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
):
    """Fold a partition's batches through the (breaker-free) map prefix + partial aggregate
    into one running partial, a byte-bounded chunk at a time.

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
    chunk: list = []
    size = 0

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

    for b in batches:
        chunk.append(b)
        size += retained_bytes(b)
        if size >= chunk_bytes:
            fold(chunk)
            chunk, size = [], 0
    if chunk:
        fold(chunk)
    if running is None:  # empty partition → the empty (schema-bearing) partial
        running = nat.partial_aggregate(gk, aj, nat.execute_plan(map_ir, [[]], engine_config))
    return running


def streaming_topn(nat, local_ir, merge_ir, batches, engine_config, chunk_bytes=_FOLD_CHUNK_BYTES):
    """Fold a partition through the map prefix + top-N heap into one running top-N, a
    byte-bounded chunk at a time.

    A top-N is mergeable (top-k of a union is the top-k of the per-part top-ks), so the worker
    never needs the whole partition — peak is one chunk plus `k` rows. Reading the split whole
    made a worker hold ~125M rows at 1B scale to pick 100: ~25 GB, an OOM-killed actor, 130 s
    for a 100-row answer. `local_ir` is map prefix + sort + limit over the raw split; `merge_ir`
    is the same sort + limit over the projected schema — the driver's merge plan, one chunk
    earlier.
    """
    running: list = []
    chunk: list = []
    size = 0

    def fold(rows):
        nonlocal running
        top = nat.execute_plan(local_ir, [rows], engine_config)
        candidates = running + [b for b in top if b.num_rows > 0]
        running = (
            list(nat.execute_plan(merge_ir, [candidates], engine_config)) if candidates else []
        )

    for b in batches:
        chunk.append(b)
        size += retained_bytes(b)
        if size >= chunk_bytes:
            fold(chunk)
            chunk, size = [], 0
    if chunk:
        fold(chunk)
    if not running:  # empty partition → an empty, schema-bearing result
        return nat.execute_plan(local_ir, [[]], engine_config)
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

    Returns:
        `n_buckets` lists of `RecordBatch`, empty ones included, so a reducer's failed fetch
        still means a lost worker rather than an empty bucket.
    """
    # Salting is per-chunk-safe for the same reason plain bucketing is: a row's bucket is a
    # function of its key alone, so which chunk it arrived in cannot change where it lands.
    salted = bool(salt_count) and bool(hot_keys) and len(key_names) == 1
    buckets: list[list] = [[] for _ in range(n_buckets)]
    chunk: list = []
    size = 0
    key_idx: list[int] = []

    def run(rows):
        nonlocal key_idx
        mapped = nat.execute_plan(sub_ir, [rows], engine_config, query_id)
        if not mapped:
            return
        if n_buckets == 1:
            buckets[0].extend(mapped)
            return
        if not key_idx:
            key_idx = [mapped[0].schema.get_field_index(k) for k in key_names]
        parts = (
            nat.salted_partition_batches(
                mapped, key_idx, n_buckets, list(hot_keys), salt_count, replicate
            )
            if salted
            else nat.partition_batches(mapped, key_idx, n_buckets)
        )
        for i, part in enumerate(parts):
            buckets[i].extend(part)

    for b in batches:
        chunk.append(b)
        size += retained_bytes(b)
        if size >= chunk_bytes:
            run(chunk)
            chunk, size = [], 0
    if chunk:
        run(chunk)
    return buckets
