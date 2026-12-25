"""Shared partitioning + post-breaker helpers for the distributed operators.

`_partition_source` assigns a source's *splits* to per-worker partition files —
lazily, so the driver never materializes the whole source for a splittable
source (Parquet row-groups, lakehouse fragments, …): it writes a tiny pickled
*split manifest* per worker and each worker reads only its slice directly from
storage. A source that cannot subdivide (in-memory / iterator) falls back to the
eager read-and-range-slice path, reproducing the previous behavior exactly.

`read_partition` is the worker-side reader that accepts either kind of partition
file, and `_apply_above` re-runs operators carried above a breaker single-node.

`merge_boundaries` + `bucketize` are the *range*-partitioning helpers (the distributed
sort's split-by-value step), shared by the disk and Flight sort paths so they stay in
lockstep — a distributed sort range-partitions rows by the leading key so the buckets
concatenate, in bucket order, to a globally sorted result with no final merge.
"""

from __future__ import annotations

import dataclasses
import os
import pickle

import pyarrow as pa

from batcher._internal.errors import ExecutionError
from batcher._internal.logging import note_suppressed
from batcher._internal.paths import open_private
from batcher.dist.executors.partition_io.assignment import (
    assign_clustered_splits,
    assign_splits,
    has_affinity,
)
from batcher.dist.executors.partition_io.shard_sizing import shard_count
from batcher.dist.executors.ray_runtime.capacity import fleet_worker_cpus
from batcher.dist.executors.scan_read import (
    _SCAN_PREFETCH,
    _SPLIT_TARGET_BYTES,
    _read_split_batches,
    planned_version,
)
from batcher.io.filesystem import adopt_file_cache, file_cache_setting
from batcher.io.source import InMemorySource, Source
from batcher.io.splits import Split, WholeSourceSplit
from batcher.plan.logical import LogicalPlan, Scan
from batcher.plan.schema import SchemaRef
from batcher.plan.types import empty_batch


def source_pushdown(plan: LogicalPlan, source_id: int) -> tuple[list[str] | None, dict | None]:
    """Compute the projection + pushed predicate for `source_id` in `plan`.

    Mirrors what single-node execution pushes to a source, so a distributed map
    task reads only the columns/rows it needs. Returns ``(None, None)`` if the
    analysis can't run (e.g. an opaque `MapBatches` node) — the worker then reads
    everything and the engine's operators filter/project, which is still correct.

    **Pass the whole operator sub-tree, not just its map prefix**, and index by that
    source's *own* id rather than relabelling it to 0 first. What narrows a read is the
    operator above the scan, so a prefix asked on its own requires every column it has —
    and for a join that is the whole fact table. Measured on a 13-column left joined to a
    2-column dimension and projected to three outputs: the whole plan reads `['c3', 'k']`,
    the join node asked directly reads `['c3', 'k']`, and each side's prefix asked alone
    reads all thirteen. That is the dominant IO of the query, on every worker.

    Kyber prunes a `Join`'s own `output` list, so the join node carries the narrowing even
    though no `Project` sits below it — which is why the operator is the right thing to ask
    and its side is not. The out-of-core join already did this (`map_projection(join, sid)`);
    the distributed one did not, so the same query read two columns spilled and thirteen
    distributed. `consumer_pushdown` exists for the shuffle operators whose narrowing
    context has to be re-parented instead.
    """
    try:
        from batcher.kyber.rules.projections import (
            required_columns_per_source,
            required_predicates_per_source,
        )

        projection = required_columns_per_source(plan).get(source_id)
        predicate = required_predicates_per_source(plan).get(source_id)
        return projection, predicate
    except Exception as exc:
        # Recorded, not swallowed. `(None, None)` is the safe answer -- read everything and
        # let the operator filter -- but it silently reproduces the exact defect this
        # function was written to fix, and the docstring above measures that defect: the
        # same query read two columns spilled and thirteen distributed. A plan shape the
        # analysis cannot walk would put every distributed read back to thirteen with
        # nothing to show for it but a slower query.
        #
        # Quiet in practice, which is what makes it worth logging: measured across
        # project/filter/aggregate/sort/window/union and a `map_batches` pipeline, this
        # path does not fire.
        note_suppressed("dist", "compute the source pushdown for a partitioned read", exc)
        return None, None


def stage_pushdown(
    above: list[LogicalPlan], operator: LogicalPlan, source_id: int
) -> tuple[list[str] | None, dict | None]:
    """`source_pushdown` for a whole distributed stage: the operator *and* what sits above it.

    A pass-through breaker narrows nothing by itself. A sort emits every column it is given
    and a window emits those plus its function aliases, so asking either one (or its map
    prefix) what the read needs correctly answers "all of them". What narrows the read is the
    projection **above** the breaker — and the dispatcher is holding it, in `above`, to
    re-apply on the driver once the stage lands.

    So the stage's read was as wide as the table while single-node's was as wide as the query:
    measured on a 13-column table, `df.sort("k").select("k", "c3")` reads 2 columns single-node
    and read all 13 on every worker, and the windowed equivalent the same. The rows come back
    correct either way, which is why nothing caught it — the cost is entirely in what crosses
    storage and the shuffle, multiplied by the fan-out.

    Rebuilding `above` over `operator` reconstructs exactly the sub-plan this stage computes,
    so the answer is Kyber's own, keyed on the source's real id. Falls back to the operator
    alone if the rebuild cannot be done, which is never wrong — only wider.

    **Its out-of-core counterpart is `dist.spill.narrow_to_stage`, and the two are not
    duplicates** — they answer the same question for consumers that need different things, and
    collapsing one into the other would reintroduce a bug. This returns a projection for the
    *source read*, which is safe to express in source columns alone: the per-task plan then
    computes whatever it derives from them. `narrow_to_stage` instead rewrites the plan, so its
    projection sits directly beneath the breaker and the breaker re-validates its keys against
    it — which means it must additionally keep every column the plan *derived*, or a breaker
    keyed on a `with_columns` output raises `ColumnNotFoundError`. Same rule, two obligations.

    Args:
        above: The operators stacked above `operator`, outermost first (the dispatcher's own
            ordering, the one `_apply_above` consumes).
        operator: The breaker this stage runs.
        source_id: The source whose read is being narrowed.

    Returns:
        The `(projection, predicate)` pair for that source.
    """
    import dataclasses

    plan: LogicalPlan = operator
    try:
        for node in reversed(above):
            plan = dataclasses.replace(node, input=plan)
    except Exception:  # pragma: no cover - a node that does not take `input`
        plan = operator
    return source_pushdown(plan, source_id)


def consumer_pushdown(
    consumer: LogicalPlan, map_plan: LogicalPlan, source_id: int = 0
) -> tuple[list[str] | None, dict | None]:
    """`source_pushdown` for a shuffle operator's map prefix, *including* the operator above it.

    A shuffle operator's map prefix (`agg.input`) alone answers the wrong question: the prefix
    of `group_by("k").agg(sum("v"))` is a bare `Scan`, which requires every column it has, so
    the projection came back as the source's full schema — the whole wide table read off disk
    to answer a two-column aggregate (27 GB vs 6 GB at 1B rows). Re-parenting the operator onto
    the relabeled prefix restores the context Kyber's `required_columns_per_source` needs, so
    dist schedules against Kyber's own decision (`["k","v"]`, what single-node reads) instead
    of a worse re-derived one. Pass-through operators (sort/window/distinct) narrow nothing.
    """
    import dataclasses

    try:
        rooted = dataclasses.replace(consumer, input=map_plan)
    except Exception:
        return source_pushdown(map_plan, source_id)
    return source_pushdown(rooted, source_id)


def _scan_splits(
    source: Source,
    workers: int,
    predicate: dict | None = None,
    projection: list[str] | None = None,
) -> list[Split]:
    """A source's splits sized for a `workers`-wide distributed read.

    `predicate` is the filter pushed to this scan. A source that can answer it from
    metadata — a lakehouse table format, whose log records per-file bounds — returns
    only the files that can match, so the eliminated ones never become tasks at all
    (see `io.source.plan_splits`). Sources that cannot prune return everything, and the
    engine's `Filter` re-checks the rows, so this is always safe.

    One split per native chunk (Parquet row-group) is ideal for *balance* and *prefetch
    overlap*, but a dataset with thousands of small row-groups makes per-request latency
    dominate, so we coalesce adjacent ones up to `_SPLIT_TARGET_BYTES`. The catch: over-
    coalescing a *small* dataset collapses it below the fan-out — sf10's 60 row-group
    splits became 10 whole-file splits at a 64 MB target, starving the 8 workers of
    balance and prefetch and *regressing* it 16.6 s → 40 s. So coalesce only while the
    result still has at least `workers x prefetch` splits (enough to fill every worker's
    prefetch window); below that, keep the fine splits. Large datasets (sf100: 4,900 →
    1,700) still coalesce; small ones keep their parallelism.
    """
    from batcher.io.source import plan_splits

    # Plan the COALESCED shape first, and only fall back to the fine one if coalescing
    # collapsed the dataset below the fan-out. This is the same decision as before — coalescing
    # only ever *reduces* the split count, so "fine is already at or below the floor" and
    # "coalesced is below the floor" select the same branch — but it inverts *which* case pays
    # for a second plan. Before, the large dataset (the one whose plan is expensive) always
    # planned twice: a full pass over every file, discarded, then an identical pass. Measured
    # at 50,000 Parquet files that was 28.4 s → 58.3 s, and every footer was read twice because
    # the footer cache holds 1,024 entries. Now the large dataset plans once, and only a *small*
    # one — where a second plan is cheap by definition — can pay for two.
    floor = max(1, workers) * max(1, _SCAN_PREFETCH)
    coalesced = plan_splits(
        source, target_size=_SPLIT_TARGET_BYTES, predicate=predicate, projection=projection
    )
    if len(coalesced) >= floor:
        return coalesced
    return plan_splits(source, predicate=predicate, projection=projection)


def _input_bytes(source: Source, splits: list[Split], projection: list[str] | None) -> int | None:
    """Bytes a scan of `projection` reads, from the planned splits or else the file listing."""
    from batcher.dist.executors.aligned.units import projected_bytes
    from batcher.io.source.readahead import projected_rg_bytes

    if splits and all(getattr(s, "nbytes", None) for s in splits):
        per_group = projected_rg_bytes(splits, projection)
        return int((per_group or 0) * sum(len(s.row_groups) for s in splits))
    return projected_bytes(source, projection)


def _slice_rows_evenly(batches: list[pa.RecordBatch], workers: int) -> list[list[pa.RecordBatch]]:
    """Split an ordered batch list into `workers` groups of near-equal total row count.

    Batches are sliced (zero-copy) at group boundaries, so even a single large batch is
    spread evenly across every worker rather than assigned whole to one — order preserved,
    the first ``total % workers`` groups getting one extra row. Empty groups are returned
    as ``[]`` (the caller substitutes a schema-only empty batch) so the per-worker shape
    stays uniform. The row counts of the returned groups sum to the input's total.
    """
    total = sum(b.num_rows for b in batches)
    groups: list[list[pa.RecordBatch]] = [[] for _ in range(workers)]
    if workers <= 1 or total == 0:
        groups[0] = [b for b in batches if b.num_rows]
        return groups
    base, extra = divmod(total, workers)
    targets = [base + (1 if i < extra else 0) for i in range(workers)]
    w, filled = 0, 0
    for b in batches:
        off, n = 0, b.num_rows
        while off < n:
            if w < workers - 1 and filled >= targets[w]:
                w += 1
                filled = 0
                continue
            room = (targets[w] - filled) if w < workers - 1 else (n - off)
            take = min(room, n - off)
            groups[w].append(b.slice(off, take))
            off += take
            filled += take
    return groups


def _owned_bytes(batch: pa.RecordBatch) -> int:
    """Bytes the batch's buffers actually occupy, counting each buffer once.

    `RecordBatch.nbytes` reports the *logical* size of the rows in view. A slice keeps its
    parent's buffers and only moves an offset, so a 1/8 slice reports 1/8 of the bytes while
    still referencing all of them. This reports what is referenced, which is what serializing
    it will cost. Buffers are de-duplicated by address because columns can share one.
    """
    seen: dict[int, int] = {}
    for col in batch.columns:
        for buf in col.buffers():
            if buf is not None:
                seen[buf.address] = buf.size
    return sum(seen.values())


def _compacted_for_shipping(batch: pa.RecordBatch) -> pa.RecordBatch:
    """`batch` rebuilt to own only its own bytes, when it is a slice of something larger.

    **A zero-copy slice is cheap in memory and not on the wire.** Ray serializes a task
    argument through Arrow's buffer set, and a slice's buffer set is its *parent's* — so a
    table cut into one slice per worker ships the whole table to every one of them, and the
    amplification is the worker count. Measured on a 147 MiB `FixedSizeList<uint8>` image
    batch: a 1/8 slice reports `nbytes` of 18.4 MiB and pickles to **147.0 MiB**. Across six
    partitions that is 882 MiB on the wire for a 147 MiB input, growing with the cluster.

    `pa.concat_arrays([col])` on a sliced array copies out just the slice, which is the whole
    fix; 13.7 ms for that batch against the 29.0 ms an IPC round-trip costs. Note what does
    *not* work: `Table.from_batches([slice]).combine_chunks()` returns a batch that still
    pickles to the full 147 MiB, because combining chunks is not the same as compacting a
    slice.

    Only paid when it saves something — a batch already owning its buffers is returned
    untouched, so the whole-batch and single-partition cases copy nothing. Best-effort: any
    type `concat_arrays` will not rebuild (an odd extension or dictionary array) keeps the
    slice, which is correct and merely larger.
    """
    n = batch.num_rows
    if n == 0 or not batch.num_columns:
        return batch
    # 1.25 rather than 1.0: a compact batch can still carry a little slack (padding, a
    # shared validity buffer), and copying to reclaim that is not worth a pass over the data.
    if _owned_bytes(batch) <= int(batch.nbytes * 1.25) + 1024:
        return batch
    try:
        return pa.RecordBatch.from_arrays(
            [pa.concat_arrays([col]) for col in batch.columns], schema=batch.schema
        )
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        return batch


def _compacted_table_for_shipping(table: pa.Table) -> pa.Table:
    """`table` rebuilt to own only its own bytes — the `Table` form of
    `_compacted_for_shipping`, for a shard that is a slice of a larger collected result.

    Same reason and same measurement: a slice serializes as its parent, so N shards of one
    table each carry the whole table to their worker. `pa.concat_arrays` over a column's
    chunks copies out just those chunks, which both compacts a slice and combines chunks.
    """
    if table.num_rows == 0 or not table.num_columns:
        return table
    owned = sum(_owned_bytes(b) for b in table.to_batches()) or 0
    if owned <= int(table.nbytes * 1.25) + 1024:
        return table
    try:
        return pa.Table.from_arrays(
            [pa.concat_arrays(col.chunks) if col.num_chunks else col for col in table.columns],
            schema=table.schema,
        )
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError, pa.ArrowTypeError):
        return table


def _partition_source(
    source: Source,
    workers: int,
    work_dir: str,
    tag: str = "P",
    projection: list[str] | None = None,
    predicate: dict | None = None,
    preserve_order: bool = False,
) -> list[str]:
    """Assign a source's splits to `workers` partition files.

    Splittable sources write one pickled split-manifest per worker (no data read
    on the driver), carrying the source's pushed `projection`/`predicate` so each
    worker reads only the columns/rows it needs. Non-splittable sources fall back
    to eager range-slicing into Arrow-IPC files (projection/predicate are applied
    once on the driver before slicing). Either kind is read back with
    `read_partition`.

    `preserve_order` gives each partition a **contiguous, source-ordered run** of splits
    instead of the load-balanced pick. An operator that keeps only *some* of the rows it
    orders needs it: which of several rows tied at the cut survives is decided by input
    order, so a partition holding non-adjacent splits selects a different tied row than
    single-node does. Measured on 24 files with a 5,000-value key, `ORDER BY k LIMIT 137`
    returned the right 137 *keys* either way and a different set of *rows* under the
    balanced pick. It costs almost nothing here because `_contiguous` still fills each
    group to an equal share of the total weight — it gives up reordering, not balance.
    """
    splits = _scan_splits(source, workers, predicate, projection)
    if len(splits) == 1 and isinstance(splits[0], WholeSourceSplit):
        return _eager_range_split(source, workers, work_dir, tag, projection, predicate)

    from batcher.config import active_config
    from batcher.dist.shuffle_io import write_ipc

    # Broken-record policy resolved on the driver, embedded per manifest → reaches workers.
    # So is the files' version the worker's scan cache keys on (`planned_version`).
    on_read_error = active_config().distributed.on_read_error
    meta = {
        "projection": projection,
        "predicate": predicate,
        "on_read_error": on_read_error,
        "version": planned_version(splits),
        "file_cache": file_cache_setting(),
    }
    schema = source.schema()
    paths = []
    assignment = assign_splits(
        splits, workers, preserve_order=preserve_order, capacities=fleet_worker_cpus(workers)
    )
    for i, group in enumerate(assignment):
        if group:
            path = os.path.join(work_dir, f"{tag}_part_{i}.splits")
            with open_private(path) as fh:  # a split can carry its holder's shuffle secret
                pickle.dump({"splits": group, **meta}, fh)
        else:
            # Empty group: a schema-only IPC partition keeps map tasks uniform.
            path = os.path.join(work_dir, f"{tag}_part_{i}.arrow")
            write_ipc([_projected_empty_batch(schema, projection)], path)
        paths.append(path)
    return paths


def _eager_range_split(
    source: Source,
    workers: int,
    work_dir: str,
    tag: str,
    projection: list[str] | None = None,
    predicate: dict | None = None,
) -> list[str]:
    """Stream a non-splittable source round-robin into per-worker IPC partition files.

    Reads the source one batch at a time (`iter_source`) and distributes batches
    across the worker files, so the driver never materializes the whole source — a
    larger-than-RAM streaming input is partitioned in bounded memory rather than
    OOMing the driver. Projection/predicate are applied during the streaming read so
    the IPC shards carry only the needed columns/rows, matching a splittable source's
    per-worker reads. Each worker re-partitions by key downstream, so round-robin vs
    range assignment never changes the result.
    """
    from batcher.dist.shuffle_io import write_ipc_round_robin
    from batcher.io.source import iter_source

    paths = [os.path.join(work_dir, f"{tag}_part_{i}.arrow") for i in range(workers)]
    write_ipc_round_robin(
        iter_source(source, projection, predicate),
        _projected_schema(source, projection),
        paths,
    )
    return paths


def _projected_schema(source: Source, projection: list[str] | None) -> pa.Schema:
    """The source's schema restricted to `projection` (the empty-partition schema)."""
    schema = source.schema()
    if projection is None:
        return schema
    return pa.schema([schema.field(c) for c in projection])


def partition_descriptors(
    source: Source,
    workers: int,
    projection: list[str] | None = None,
    predicate: dict | None = None,
    preserve_order: bool = False,
    worker_addrs: list[str] | None = None,
    max_partitions: int | None = None,
    cluster_by: tuple[str, ...] | None = None,
    shard_bytes: int | None = None,
) -> list[dict]:
    """Partition a source into `workers` in-memory descriptors — no shared filesystem.

    Unlike `_partition_source` (which writes per-worker files to a driver-local
    `work_dir`), this returns descriptors meant to be passed as Ray task/actor args,
    so the Flight (multi-node) path needs no shared filesystem:

    * **Splittable** sources yield a small split-manifest per worker — only split
      *references* (file + row-group), so each worker reads its slice directly from
      storage. Nothing but the manifest crosses Ray; fully shared-nothing.
    * **Non-splittable** (in-memory / iterator) sources are eagerly read and
      range-sliced into per-worker batch lists. Those batches are driver-resident
      already, so shipping them as args is bounded input movement (not shuffle).

    `preserve_order` assigns splittable splits as contiguous source-ordered runs
    (`_contiguous`) instead of load-balanced (`_balance`), so the partition-index-assembled
    concatenation reproduces the source's global row order — required by the order-sensitive
    `LIMIT` / `with_row_index` paths (the in-memory branch is already order-preserving).

    `worker_addrs` (shuffle address per worker) turns on locality-aware assignment for
    splits that are already resident on a worker — the buckets of an intermediate a prior
    stage left on the fleet. Each such split is routed to the worker holding it, so its
    read is a zero-copy local-store hit instead of a network fetch of bytes already in
    that process. Load-only balancing is kept for storage-backed splits (every worker is
    equidistant from object storage) and whenever locality would unbalance the stage.

    `cluster_by` assigns whole *clustering groups* instead of individual splits, so no two
    splits sharing a value ever land on different workers. That is what lets a consumer
    grouping on those columns skip its exchange (see `io.splits.clustering`), and it is
    checked rather than assumed: the columns the planned splits declare must be exactly the
    ones the caller was promised, or this raises. A silent fallback here would be a wrong
    answer, because the caller has already chosen a plan with no combine in it.

    `max_partitions` raises the descriptor count above `workers` — the shuffle's task
    granularity, sized by `map_partitions`. It is a **ceiling, not a target**: the count is
    the smaller of it and the number of splits the source actually has, so a ten-row-group
    input on an eight-worker cluster yields ten partitions rather than thirty-two empty
    tasks, and the returned length is the authority on how many there are. It applies only
    to splittable sources; an in-memory one stays at `workers` because its batches are
    already driver-resident, so cutting them finer buys neither a smaller recovery unit
    (the driver still holds them) nor a smaller read (there is no read).

    `shard_bytes` sizes the partitions by the data instead, for a write, where each one becomes
    a file: about that many input bytes per partition, and fewer than `workers` for a small
    input (`shard_count`). It is ignored when `max_partitions` is given or the source cannot
    say how large it is.

    Read back with `read_partition_descriptor`.
    """
    splits = _scan_splits(source, workers, predicate, projection)
    if len(splits) == 1 and isinstance(splits[0], WholeSourceSplit):
        from batcher.io.source import iter_source

        # Range-slice the source into per-worker batch lists of near-equal ROW COUNT, not
        # round-robin whole batches: a source that arrives as one large batch (a
        # `from_arrow` table, an in-memory image/tensor set) must still fan out evenly
        # across every worker instead of landing entirely on worker 0 while the rest sit
        # idle — the imbalance the round-robin-by-batch scheme produced whenever the batch
        # count was below the worker count (the common case for GPU/UDF inputs, which are
        # few, wide rows). Slices are zero-copy views, so this is bounded one-time input
        # movement (Ray task args), not shuffle, and matches the disk path's range split.
        # `_slice_rows_evenly` cuts contiguous, source-ordered slices, so this branch already
        # satisfies `preserve_order`.
        proj_schema = _projected_schema(source, projection)
        batches = list(iter_source(source, projection, predicate))
        groups = _slice_rows_evenly(batches, workers)
        empty = pa.RecordBatch.from_pylist([], schema=proj_schema)
        # Compacted before shipping: these slices become Ray task arguments, and a slice
        # serializes as its parent. See `_compacted_for_shipping` for the measurement.
        return [{"batches": [_compacted_for_shipping(b) for b in g] or [empty]} for g in groups]

    descriptors: list[dict] = []
    # More partitions than workers only where there are splits to fill them. `assign_splits`
    # would happily return empty groups, and each one still costs a task and a full set of
    # empty bucket publishes — the cost of finer granularity with none of the benefit.
    #
    # And only where the splits are *homeless*. A split that declares an `affinity()` is
    # already resident in a worker's process — the buckets of an intermediate a prior stage
    # left on the fleet — and `balance_with_affinity` places it by matching that address
    # against `worker_addrs[i]`, which only has an entry per worker. Asking it for more
    # groups than there are workers makes it bail to the plain load-balancer, silently
    # turning every zero-copy local read into a network fetch of bytes the reader already
    # holds. It is the right trade anyway: a resident intermediate is not re-read from
    # storage on recovery, so a finer partition of it buys none of what this is for.
    n_parts = workers
    if max_partitions is not None and not (worker_addrs and has_affinity(splits)):
        n_parts = max(workers, min(max_partitions, len(splits)))
    elif max_partitions is None and shard_bytes is not None:
        total = _input_bytes(source, splits, projection)
        if total:
            n_parts = min(shard_count(total, workers, shard_bytes), len(splits))
    if cluster_by is not None:
        from batcher.io.splits import declared_clustering

        got = declared_clustering(splits)
        if got != cluster_by:
            raise ExecutionError(
                f"the planned splits for this read declare clustering {got or '()'}, but the "
                f"shuffle-free plan chosen for it requires {cluster_by}. This is an engine "
                f"invariant, not a user error: report it with the source type and the query."
            )
        assigned = assign_clustered_splits(splits, n_parts)
    else:
        assigned = assign_splits(
            splits,
            n_parts,
            preserve_order=preserve_order,
            worker_addrs=worker_addrs,
            capacities=fleet_worker_cpus(n_parts),
        )
    version, file_cache = planned_version(splits), file_cache_setting()
    for group in assigned:
        if group:
            descriptors.append(
                {
                    "splits": group,
                    "projection": projection,
                    "predicate": predicate,
                    "version": version,
                    "file_cache": file_cache,
                }
            )
        else:
            # Empty group: a schema-only batch keeps the per-worker shape uniform.
            descriptors.append(empty_descriptor(source, projection))
    return descriptors


def empty_descriptor(source: Source, projection: list[str] | None = None) -> dict:
    """A partition descriptor holding no rows — one schema-only batch.

    The shape a worker gets when the split assignment left it nothing, and what a caller
    pads a short descriptor list with. A join is the case that needs the padding: it maps
    both sides through one barrier under a single source id, so the two lists must be the
    same length, and each side's partition count is bounded by *its own* splits. Padding the
    smaller side costs a no-op task rather than a second split plan of the larger one.

    Args:
        source: The source the descriptor stands in for, for its schema.
        projection: The columns the read was pushed down to, if any.

    Returns:
        A descriptor `read_partition_descriptor` returns one empty, correctly-typed batch for.
    """
    schema = source.schema()
    cols = projection or schema.names
    empty_schema = pa.schema([schema.field(c) for c in cols])
    return {"batches": [pa.RecordBatch.from_pylist([], schema=empty_schema)]}


def descriptor_rows(desc: dict) -> int:
    """Approximate row count of a partition descriptor — for skew-aware per-task sizing.

    Splittable partitions sum their splits' row counts; in-memory partitions sum their
    batch sizes. Used to give each distributed task a CPU share proportional to its data (a
    heavier partition gets more cores, a tiny one a fraction), so per-task allocation
    tracks data skew that LPT balancing could not fully even out.

    Weighed through `split_weights`, the same helper the assignment uses, so a whole-file
    split — whose count is a *footer read*, not a captured field — is not asked a second
    time here after assignment already asked, and is not asked at all once the split count
    is large enough that the metadata round trips would dominate the driver.
    """
    if "splits" in desc:
        from batcher.dist.executors.partition_io.assignment import split_weights

        return sum(split_weights(desc["splits"]))
    return sum(b.num_rows for b in desc.get("batches", []))


def read_partition_descriptor(desc: dict) -> list[pa.RecordBatch]:
    """Read a descriptor from `partition_descriptors` (split-manifest or batch list).

    A split-manifest reads each split directly from storage with the pushed
    projection/predicate (splits that don't accept a predicate ignore it — the
    engine's `Filter` re-checks, so pushdown stays safe); a batch list is returned
    as-is. A manifest fully eliminated by predicate pushdown still returns one
    schema-only batch so downstream native operators always have a schema.
    """
    if "splits" in desc:
        adopt_file_cache(desc.get("file_cache"))
        projection, predicate, splits = desc["projection"], desc["predicate"], desc["splits"]
        out = list(_read_split_batches(splits, projection, predicate, version=desc.get("version")))
        if not out and splits:
            schema = splits[0].schema()
            if projection is not None:
                schema = pa.schema([schema.field(c) for c in projection])
            out = [pa.RecordBatch.from_pylist([], schema=schema)]
        return out
    return desc["batches"]


def iter_partition_descriptor(desc: dict):
    """Yield a descriptor's batches one at a time — the streaming form of
    `read_partition_descriptor`, so the map side can aggregate a partition without
    holding it whole. Same split/empty-schema handling."""
    if "splits" in desc:
        adopt_file_cache(desc.get("file_cache"))
        projection, predicate, splits = desc["projection"], desc["predicate"], desc["splits"]
        emitted = False
        for b in _read_split_batches(splits, projection, predicate, version=desc.get("version")):
            emitted = True
            yield b
        if not emitted and splits:
            schema = splits[0].schema()
            if projection is not None:
                schema = pa.schema([schema.field(c) for c in projection])
            yield pa.RecordBatch.from_pylist([], schema=schema)
        return
    yield from desc["batches"]


# The streaming map-side folds (`streaming_partial_aggregate`, `streaming_topn`) live in
# `folds.py` — a family of their own, kept out of this file's line budget.


def _projected_empty_batch(schema: pa.Schema, projection) -> pa.RecordBatch:
    """One empty batch carrying `schema` (restricted to `projection`) — the schema a
    fully-pruned/empty partition still hands downstream so the native ops get a schema."""
    if projection is not None:
        schema = pa.schema([schema.field(c) for c in projection])
    return empty_batch(schema)


def read_partition(path: str) -> list[pa.RecordBatch]:
    """Read a partition file written by `_partition_source` (manifest or IPC).

    A split-manifest carries the pushed `projection`/`predicate`; each split reads
    only the needed columns/rows. Splits that don't accept a predicate ignore it
    (the engine's `Filter` re-checks), so pushdown is always safe.
    """
    if path.endswith(".splits"):
        with open(path, "rb") as fh:
            manifest = pickle.load(fh)
        adopt_file_cache(manifest.get("file_cache"))
        projection = manifest["projection"]
        predicate = manifest["predicate"]
        splits = manifest["splits"]
        on_read_error = manifest.get("on_read_error", "error")
        version = manifest.get("version")
        out = list(_read_split_batches(splits, projection, predicate, on_read_error, version))
        if not out and splits:
            out = [_projected_empty_batch(splits[0].schema(), projection)]
        return out
    from batcher.dist.shuffle_io import read_ipc

    return read_ipc(path)


def iter_partition(path: str):
    """Yield a partition's batches one at a time — the streaming form of `read_partition`.

    Lets a consumer process a large partition without holding all of it in memory (the
    broadcast-join probe streams its left partition this way). Same manifest/IPC handling
    and same empty-partition schema guarantee as `read_partition`.
    """
    if path.endswith(".splits"):
        with open(path, "rb") as fh:
            manifest = pickle.load(fh)
        adopt_file_cache(manifest.get("file_cache"))
        projection, predicate, splits = (
            manifest["projection"],
            manifest["predicate"],
            manifest["splits"],
        )
        on_read_error = manifest.get("on_read_error", "error")
        version = manifest.get("version")
        emitted = False
        for b in _read_split_batches(splits, projection, predicate, on_read_error, version):
            emitted = True
            yield b
        if not emitted and splits:
            yield _projected_empty_batch(splits[0].schema(), projection)
        return
    with pa.OSFile(path, "rb") as src, pa.ipc.open_stream(src) as reader:
        yield from reader


def materialize_reduce_output(result_paths, work_dir: str, fallback_schema: pa.Schema):
    """Wrap a breaker's reducer IPC output as a `MaterializedSource` (no driver collect).

    `result_paths` is the reducers' `[(ipc_path, row_count)]` (with `(None, 0)` for an
    empty bucket); the source owns `work_dir` and reclaims it on `cleanup()`. Shared by
    the distributed aggregate and join `materialize=False` paths.
    """
    from batcher.io.source import MaterializedSource
    from batcher.io.splits import IpcFileSplit

    files = [(p, n) for p, n in result_paths if p is not None]
    schema = IpcFileSplit(files[0][0]).schema() if files else fallback_schema
    return MaterializedSource(files, schema, work_dir=work_dir)


def _apply_above(above: list[LogicalPlan], agg_table: pa.Table) -> pa.Table:
    """Re-apply the operators above the aggregate to its result, single-node.

    Runs through `_single_node` — the same optimize-then-execute-locally fallback the rest of
    `dist` uses — rather than constructing a `Dataset`. Reaching for the public `api` from
    inside `dist` would make the conductor a dependency of the thing it conducts (an
    `api -> dist -> api` cycle), and `dist` already owns a runner for exactly this.
    """
    from batcher.dist.executors.ray_runtime import _single_node

    plan: LogicalPlan = Scan(0, SchemaRef.from_arrow(agg_table.schema))
    for node in reversed(above):  # innermost (closest to agg) first
        plan = dataclasses.replace(node, input=plan)
    # A zero-row table has NO batches (pyarrow drops empty chunks) and `InMemorySource`
    # needs one, so `filter(<no match>).distinct()` would die here. Feed it a schema-only
    # batch: same rows, same schema, no crash.
    batches = agg_table.to_batches() or [pa.RecordBatch.from_pylist([], schema=agg_table.schema)]
    return _single_node(plan, [InMemorySource(batches)])
