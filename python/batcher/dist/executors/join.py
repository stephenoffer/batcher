"""Distributed join: a broadcast path and a co-partition hash-shuffle path.

When the planner marks a join ``broadcast`` (a small build side), the small side is
replicated to every worker and the big side is range-split with **no shuffle** — far
cheaper than moving both sides. Otherwise both sides are co-partitioned by join key:
equal keys hash to the same bucket, so per-bucket joins are independent and their
union is the full join (the textbook distributed hash join over disk Arrow-IPC files).
"""

from __future__ import annotations

import json
import os

import pyarrow as pa

from batcher._internal.native import engine
from batcher.dist.executors.partition_io import (
    _apply_above,
    _partition_source,
    source_pushdown,
)
from batcher.dist.executors.partition_io.folds import _byte_chunks
from batcher.dist.executors.partition_io.key_bloom import expected_build_keys
from batcher.dist.executors.plan_analysis import (
    _relabel_single_source,
    empty_result_table,
)
from batcher.dist.executors.ray_runtime import (
    _ensure_ray,
    _rmtree,
    engine_config_json,
    record_worker_metrics,
)
from batcher.dist.skew import join_skew_key, resolve_hot_keys, salting_preserves_result
from batcher.io.source import Source
from batcher.plan.distribution import BROADCAST_SAFE_JOINS
from batcher.plan.execution import join_attempts
from batcher.plan.ir_specs import binary_task_ir
from batcher.plan.logical import Aggregate, Join, LogicalPlan

# Join types for which broadcasting the right (build) side and range-splitting the
# left (probe) side is correct. Read from `plan.distribution` rather than restated,
# because the GPU fan-out asks the same question and the two must not drift: a join
# type that is broadcast-safe on one backend and not the other is a duplicated row.
# RIGHT/FULL keep the co-partition shuffle even when the planner marked them
# broadcast (every strategy yields the same relation).
_BROADCAST_SAFE = BROADCAST_SAFE_JOINS


def salting_is_safe(join: Join, reducer_ir: str | None) -> bool:
    """Whether skew salting may engage for this shuffle join without changing the answer.

    Salting spreads a hot key's probe rows across several reducers (replicating its build
    rows to each), so the key's work fans across the cluster instead of overloading one
    node. That is result-preserving **only when each reducer's output is concatenated**.

    It is *not* safe when the reducer FINALIZES — a fused join+aggregate
    (`_distributed_join_aggregate`, which passes `reducer_ir`). That fusion is correct
    precisely because co-partitioning by the join key puts every group in exactly one
    bucket, letting a reducer finalize its bucket locally. Salting deliberately breaks
    that precondition: each of the salted reducers would finalize a *partial* group, and
    the union would carry several half-summed rows for the hot key instead of one correct
    row. No error is raised — the query simply returns a wrong answer.

    This guard is load-bearing rather than defensive, because salting engages on the
    **default** path: a measured hot key turns it on even when `skew_join_salt` is 0
    (see `dist.skew.resolve_hot_keys`).

    The conditions themselves live in `skew.salting_preserves_result`, shared with the
    Flight transport; this only translates *this* path's spelling of "the reducer
    finalizes" — a non-None `reducer_ir` — into the question that function asks.

    Args:
        join: The join being scheduled; salting needs a single equi-key and a left-driven
            join type, since it replicates build rows and must not duplicate output rows.
        reducer_ir: The per-bucket reducer override. `None` means the reducer is the plain
            join, whose buckets are concatenated — the only shape salting is safe for.

    Returns:
        True when salting may engage.
    """
    return salting_preserves_result(join, reducer_finalizes=reducer_ir is not None)


def _join_reducer_ir(join: Join) -> dict:
    """IR for the per-task join of a left input (source 0) with a right input
    (source 1). Mirrors `Join.to_ir()` but substitutes the per-task scans for the
    original inputs, carrying the planner's physical `strategy` through (not
    dropped). Used by both the shuffle reducer (co-partitioned buckets) and the
    broadcast task (left chunk joined with the full right).
    """
    return binary_task_ir(join)


def _distributed_join(
    above: list[LogicalPlan],
    join: Join,
    sources: list[Source],
    workers: int,
    *,
    materialize: bool = True,
    hub=None,
):
    """Run a distributed join: the broadcast path when the planner marked it broadcast
    on a broadcast-safe join type, else the co-partition shuffle. `materialize=False` lets
    **either** path keep its result partitioned (a `MaterializedSource`) for the next
    adaptive stage or for a write.

    A broadcast path that collected unconditionally would route
    `read.parquet(a).join(read.parquet(b)).write.parquet(...)` through `_distributed_write`
    -- the collect-then-reshard fallback -- while the same write after a `distinct`, a
    `group_by` or a sort stayed partitioned. A small dimension table is the common case, so
    the shape most likely to be broadcast would be the one shape that always round-trips
    the driver."""
    # Each strategy runs as an attempt of one series, so a broadcast that declines is
    # recorded with its own cost beside the shuffle that then answered (`plan.execution`).
    attempts = join_attempts(join)
    if join.strategy == "broadcast" and join.join_type in _BROADCAST_SAFE:
        with attempts.attempt("broadcast") as attempt:
            result = _broadcast_join(
                above, join, sources, workers, hub=hub, materialize=materialize
            )
            if result is None:
                attempt.decline("the build side was empty or over the broadcast budget")
        if result is not None:
            return result
    with attempts.attempt("hash"):
        return _shuffle_join(above, join, sources, workers, materialize=materialize, hub=hub)


def _shuffle_join(
    above: list[LogicalPlan],
    join: Join,
    sources: list[Source],
    workers: int,
    *,
    reducer_ir: str | None = None,
    output_names: list[str] | None = None,
    materialize: bool = True,
    hub=None,
):
    """Co-partition both sides by join key and join each bucket in parallel.

    `reducer_ir`/`output_names` override the per-bucket reducer (default: the join
    itself). Co-partitioning by the join key means equal keys share a bucket, so a
    reducer that *also* aggregates (group keys ⊇ join key) computes complete groups
    locally — `_distributed_join_aggregate` uses this to distribute a post-join
    aggregate without a second shuffle.
    """

    _ensure_ray(workers)
    cfg_json = engine_config_json()  # driver config → shipped to workers

    left_plan, left_sid = _relabel_single_source(join.left)
    right_plan, right_sid = _relabel_single_source(join.right)
    left_ir = json.dumps(left_plan.to_ir())
    right_ir = json.dumps(right_plan.to_ir())

    join_ir = reducer_ir if reducer_ir is not None else json.dumps(_join_reducer_ir(join))

    # Asked of the JOIN, keyed by each side's own source id: a side's prefix asked alone
    # requires every column it has, because what narrows the read is the join's pruned
    # `output` list above it. See `source_pushdown`.
    left_proj, left_pred = source_pushdown(join, left_sid)
    right_proj, right_pred = source_pushdown(join, right_sid)

    from batcher.dist.shuffle_io import distributed_work_dir

    work_dir = distributed_work_dir("batcher_join_")
    keep_dir = False  # set when a MaterializedSource takes ownership of work_dir
    try:
        left_parts = _partition_source(
            sources[left_sid],
            workers,
            work_dir,
            tag="L",
            projection=left_proj,
            predicate=left_pred,
        )
        right_parts = _partition_source(
            sources[right_sid],
            workers,
            work_dir,
            tag="R",
            projection=right_proj,
            predicate=right_pred,
        )

        from batcher.dist.executors.ray_runtime import (
            gather_with_backups,
            skew_join_salt,
            speculation_policy,
        )

        pol = speculation_policy()

        # Skew-aware salting: when a single left-driven join key has hot values, spread
        # the probe (left) hot rows across `salt` reducers and replicate the build
        # (right) hot rows to all of them, so a huge x huge hot key fans across the
        # cluster instead of overloading one reducer. `salt == 0` → plain co-partition,
        # bit-identical to single-node. Cold keys always hash identically on both sides, so
        # the joined relation is unchanged.
        #
        # Which values are hot, and how far to fan them, is `dist.skew.resolve_hot_keys` —
        # shared with the Flight transport rather than restated, so the two cannot disagree
        # about whether a join is skewed. Only the pre-pass differs: here the splits are
        # files read by Ray tasks, there they are descriptors read by fleet actors.
        hot: list[str] = []
        salt = 0
        if salting_is_safe(join, reducer_ir):
            cfg_salt, frac = skew_join_salt()

            def _detect() -> tuple[list[str], float]:
                lk, rk = join.left_keys[0], join.right_keys[0]
                left_hot, l_share = _detect_hot_keys(left_parts, left_ir, lk, frac, cfg_json)
                right_hot, r_share = _detect_hot_keys(right_parts, right_ir, rk, frac, cfg_json)
                return sorted(left_hot | right_hot), max(l_share, r_share)

            hot, salt = resolve_hot_keys(
                join,
                sources,
                join_skew_key(left_ir, right_ir, join),
                frac,
                workers,
                cfg_salt,
                _detect,
            )

        # Prune the probe side by a bloom over the build side's keys (`key_bloom`). Safe for
        # several keys: it is built and probed over the row-encoded key *tuple* (the shared
        # `key_rows` encoding in `bc_py::bloom`), whose order is the same on both sides.
        bloom_keys = expected_build_keys(join, sources)

        # Map tasks are pure functions of their partition → straggler-backup-safe.
        def _left_map_for(i: int, bloom_bytes=None):
            return _join_map_task.remote(
                left_ir,
                list(join.left_keys),
                left_parts[i],
                workers,
                work_dir,
                "L",
                i,
                cfg_json,
                hot,
                salt,
                False,
                bloom_bytes,
            )

        def _right_map_for(i: int, build_bloom=False):
            return _join_map_task.remote(
                right_ir,
                list(join.right_keys),
                right_parts[i],
                workers,
                work_dir,
                "R",
                i,
                cfg_json,
                hot,
                salt,
                True,
                None,
                build_bloom,
                bloom_keys or 0,
            )

        if bloom_keys is not None:
            nat = engine()
            # Build side first, so its merged bloom is ready to prune the probe side.
            right_results = gather_with_backups(
                [_right_map_for(i, build_bloom=True) for i in range(len(right_parts))],
                lambda i: _right_map_for(i, build_bloom=True),
                pol,
            )
            right_paths = [paths for paths, _bloom in right_results]
            merged_bloom = nat.merge_blooms([b for _p, b in right_results if b is not None])
            left_paths = gather_with_backups(
                [_left_map_for(i, bloom_bytes=merged_bloom) for i in range(len(left_parts))],
                lambda i: _left_map_for(i, bloom_bytes=merged_bloom),
                pol,
            )  # [mapper][bucket]
        else:
            left_paths = gather_with_backups(
                [_left_map_for(i) for i in range(len(left_parts))], _left_map_for, pol
            )  # [mapper][bucket]
            right_paths = gather_with_backups(
                [_right_map_for(i) for i in range(len(right_parts))], _right_map_for, pol
            )

        def _reduce_for(r: int):
            # `if paths` skips mappers that produced no buckets — a probe partition the
            # bloom pruned to empty (see `_join_map_task`).
            l_inputs = [paths[r] for paths in left_paths if paths]
            r_inputs = [paths[r] for paths in right_paths if paths]
            return _join_reduce_task.remote(join_ir, l_inputs, r_inputs, work_dir, r, cfg_json)

        reduce_results = gather_with_backups(
            [_reduce_for(r) for r in range(workers)], _reduce_for, pol
        )  # [(path, rows, metrics)]
        result_paths = [(path, rows) for path, rows, _m in reduce_results]
        # The reducer *is* the hash-join breaker: its `rows_build` and `peak_bytes` are the
        # only measurement of what a distributed join's hash table costs. Without them the
        # learned memory model — the one that decides whether the next join spills — is fit
        # entirely from single-node runs.
        record_worker_metrics(hub, (m for _p, _r, m in reduce_results))

        # Keep the join result partitioned on disk for the next adaptive stage.
        if not materialize and not above:
            from batcher.dist.executors.partition_io import materialize_reduce_output

            names = output_names if output_names is not None else [o.alias for o in join.output]
            fallback = empty_result_table(join, names).schema
            keep_dir = True
            return materialize_reduce_output(result_paths, work_dir, fallback)

        from batcher.dist.shuffle_io import read_ipc

        batches: list[pa.RecordBatch] = []
        for p, _rows in result_paths:
            if p is not None:
                batches.extend(read_ipc(p))
    finally:
        if not keep_dir:
            _rmtree(work_dir)

    if not batches:
        names = output_names if output_names is not None else [o.alias for o in join.output]
        result = empty_result_table(join, names)
    else:
        result = pa.Table.from_batches(batches)

    return result if not above else _apply_above(above, result)


def _distributed_join_aggregate(
    above: list[LogicalPlan],
    agg: Aggregate,
    join: Join,
    sources: list[Source],
    workers: int,
    hub=None,
) -> pa.Table:
    """Distribute an aggregate over an inner join by reusing the join's co-partitioning.

    The shuffle join co-partitions both sides by the join key, so equal keys share a
    bucket. When the aggregate's group keys include the join key, every group lies
    entirely within one bucket — so each reducer joins *and* aggregates its bucket and
    the union of reducer outputs is the complete result. This is exchange elimination:
    no second shuffle for the aggregate, and the full join never materializes on the
    driver (the dispatcher's fallback would collect it there). Forces the co-partition
    shuffle (never broadcast, whose range-split would scatter a group across chunks).
    """
    # The aggregate's own shape over the join bucket. Through `shape_ir()`, never a
    # hand-listed field set: a field added to `Aggregate` would otherwise cross on the batch
    # path and be silently dropped on this one.
    reducer_ir = json.dumps({**agg.shape_ir(), "input": _join_reducer_ir(join)})
    return _shuffle_join(
        above,
        join,
        sources,
        workers,
        reducer_ir=reducer_ir,
        output_names=agg.available_columns(),
        hub=hub,
    )


def _broadcast_join(
    above: list[LogicalPlan],
    join: Join,
    sources: list[Source],
    workers: int,
    hub=None,
    materialize: bool = True,
):
    """Broadcast the small (right/build) side of an equi-join, or `None` when it will not fit.

    `None` sends the caller to the shuffle join. The caller makes that fallback rather than this
    function, so the declined broadcast is recorded as an attempt of its own. `materialize`
    reaches both paths, so which one ran is not something the caller has to know to keep its
    result off the driver.
    """
    return broadcast_probe_join(
        above,
        join,
        join.left,
        join.right,
        _join_reducer_ir(join),
        sources,
        workers,
        hub=hub,
        materialize=materialize,
    )


def broadcast_probe_join(
    above: list[LogicalPlan],
    node: LogicalPlan,
    left: LogicalPlan,
    right: LogicalPlan,
    reducer_ir: dict,
    sources: list[Source],
    workers: int,
    hub=None,
    materialize: bool = True,
):
    """Broadcast the small (right/build) side to every worker and split the big
    (left/probe) side — no shuffle of either side's keys.

    The build side is materialized once on the driver and shipped to every probe task,
    which joins its left chunk against the full right. Because each probe task sees the
    **whole** right side, every left row's match set is computed within its own partition,
    and each left row belongs to exactly one partition — so the union of the per-partition
    results is the full relation, with nothing duplicated and nothing missed. That argument
    holds for any join whose output is a function of (one left row, all right rows), which
    is exactly `_BROADCAST_SAFE`: `right`/`full` are excluded because a right row's
    matched-ness is a global question no single partition can answer.

    Nothing here reads the join *condition*, only the `reducer_ir` the caller supplies —
    which is what lets the equi-join and the inequality (`RangeJoin`) path share it. Their
    only real difference is what to do when the build side does not fit, so that decision
    is the caller's: this returns **None** when the right side exceeds the broadcast budget,
    rather than picking a fallback the caller may not have. An empty right side is broadcast as
    a zero-row batch carrying its schema, since left/anti still owe every left row.

    Args:
        above: Operators stacked above the join, re-applied to the result.
        node: The join node itself, used for the empty result's schema.
        left: The probe side, partitioned across workers.
        right: The build side, broadcast whole to every worker.
        reducer_ir: Per-task IR joining source 0 (left chunk) with source 1 (full right).
        sources: The bound sources for the whole plan.
        workers: Probe-task fan-out.
        hub: Optional metadata hub for worker metrics.
        materialize: When False (and nothing is stacked `above`), keep each probe task's
            output where it was written and return a `MaterializedSource` over those files
            instead of concatenating them on the driver. Each probe task already writes one
            independent shard -- every left row belongs to exactly one partition and sees
            the whole build side, which is the argument this whole path rests on -- so the
            shards *are* the partitioning, and collecting them was the only reason a
            broadcast join followed by a write had to round-trip the driver.

    Returns:
        The joined table, a `MaterializedSource` when `materialize=False`, or None if the
        build side is too large to broadcast.
    """
    nat = engine()
    from batcher.dist.shuffle_io import read_ipc, write_ipc

    _ensure_ray(workers)
    cfg_json = engine_config_json()

    left_plan, left_sid = _relabel_single_source(left)
    right_plan, right_sid = _relabel_single_source(right)
    left_ir = json.dumps(left_plan.to_ir())
    join_ir = json.dumps(reducer_ir)
    # Asked of the JOIN, keyed by each side's own source id: a side's prefix asked alone
    # requires every column it has, because what narrows the read is the join's pruned
    # `output` list above it. See `source_pushdown`.
    left_proj, left_pred = source_pushdown(node, left_sid)
    right_proj, right_pred = source_pushdown(node, right_sid)

    # The Flight route's guard and reader: the *actual* size decides, whatever the planner
    # estimated, and an oversized side is refused without being read whole.
    from batcher.dist.flight_broadcast import materialize_build_side

    right_full = materialize_build_side(
        nat, right_plan, sources[right_sid], cfg_json, workers, (right_proj, right_pred)
    )
    if right_full is None:
        return None
    if node.join_type in ("inner", "semi") and not any(b.num_rows for b in right_full):
        # Nothing to match, and these types owe no unmatched rows: the probe is never read.
        result = empty_result_table(node, node.available_columns())
        return result if not above else _apply_above(above, result)

    from batcher.dist.shuffle_io import distributed_work_dir

    work_dir = distributed_work_dir("batcher_bcast_")
    keep_dir = False  # set when a MaterializedSource takes ownership of work_dir
    try:
        right_path = os.path.join(work_dir, "broadcast_right.arrow")
        write_ipc(right_full, right_path)
        left_parts = _partition_source(
            sources[left_sid],
            workers,
            work_dir,
            tag="L",
            projection=left_proj,
            predicate=left_pred,
        )

        # Each probe task is a deterministic function of its left partition (read from
        # disk) joined against the broadcast right, so a slow survivor can be backed up
        # and the barrier takes whichever copy finishes first — the same straggler
        # mitigation the shuffle-join barriers use. `relaunch(i)` re-issues task i
        # identically (it writes the same `bcast_join_i` path with the same bytes).
        # Speculation is opt-in: with `speculation_max_backups == 0` (default) this is a
        # plain ordered gather, so the result is unchanged.
        from batcher.dist.executors.ray_runtime import gather_with_backups, speculation_policy

        def _probe_task(i: int):
            return _broadcast_join_task.remote(
                left_ir, join_ir, left_parts[i], right_path, work_dir, i, cfg_json
            )

        refs = [_probe_task(i) for i in range(len(left_parts))]
        probe_results = gather_with_backups(refs, _probe_task, speculation_policy())
        record_worker_metrics(hub, (m for _path, ms, _n in probe_results for m in ms))
        if not materialize and not above:
            from batcher.dist.executors.partition_io import materialize_reduce_output

            keep_dir = True
            return materialize_reduce_output(
                [(p, n) for p, _ms, n in probe_results],
                work_dir,
                empty_result_table(node, node.available_columns()).schema,
            )
        batches: list[pa.RecordBatch] = []
        for p, _metrics, _n in probe_results:
            if p is not None:
                batches.extend(read_ipc(p))
    finally:
        if not keep_dir:
            _rmtree(work_dir)

    if not batches:
        result = empty_result_table(node, node.available_columns())
    else:
        result = pa.Table.from_batches(batches)
    return result if not above else _apply_above(above, result)


# Probe-chunk byte target: the left partition streams through the broadcast join in
# chunks of about this size, so a task's peak memory is one chunk + the (small) broadcast
# side + that chunk's output — not the whole left partition.
_BROADCAST_PROBE_CHUNK_BYTES = 32 << 20


def _broadcast_join_task(
    left_ir, join_ir, left_part_path, right_path, work_dir, task_id, engine_config
):
    from batcher.dist.executors.partition_io import iter_partition
    from batcher.dist.shuffle_io import read_ipc

    # The broadcast (right) side is small by construction — keep it resident, then stream
    # the (large) left partition past it one chunk at a time (`_stream_broadcast_join`),
    # so the left partition never has to fit in memory at once.
    path = os.path.join(work_dir, f"bcast_join_{task_id}.arrow")
    # One `ExecMetrics` document per probe chunk: each chunk is a real join of that chunk
    # against the full build side, so each is a legitimate observation for the cost and
    # memory models (peak = broadcast side + one chunk + its output).
    metrics: list[str] = []
    rows: list[int] = []
    out_path = _stream_broadcast_join(
        left_ir,
        iter_partition(left_part_path),
        join_ir,
        read_ipc(right_path),
        path,
        engine_config,
        _BROADCAST_PROBE_CHUNK_BYTES,
        metrics_sink=metrics,
        rows_sink=rows,
    )
    return out_path, metrics, (rows[0] if rows else 0)


def _stream_broadcast_join(
    left_ir,
    left_batches,
    join_ir,
    right_full,
    out_path,
    engine_config,
    chunk_bytes,
    metrics_sink: list[str] | None = None,
    rows_sink: list[int] | None = None,
):
    """Join a streamed left side against a resident broadcast `right_full`, writing the
    output incrementally — peak memory is one probe chunk + the broadcast side + that
    chunk's output. Returns `out_path` if any rows were written, else None.

    When `metrics_sink` is given, each chunk's join `ExecMetrics` document is appended to
    it, so the broadcast path feeds the cost/memory models the shuffle path already feeds.
    `rows_sink` takes the row count written, which `materialize=False` needs to describe the
    partition without re-opening it. Both are out-parameters rather than a wider return so
    the documented `out_path | None` contract, which a caller tests directly, is unchanged.
    The left sub-plan stays unmetered: it is the map prefix, already measured wherever it
    runs, and metering it here would double-count the same scan against every chunk.

    A plain helper (not a Ray task), so the chunked-probe logic is unit-testable in
    process; `_broadcast_join_task` wires it to partition IO on the worker.
    """
    nat = engine()
    from batcher.dist.executors.ray_runtime import execute_metered
    from batcher.dist.shuffle_io import IpcWriter

    # `IpcWriter`, not a bare `pa.ipc.new_stream`: this output lands in the shuffle scratch
    # dir, which is a shared cluster mount whenever the cluster can span nodes, so it needs
    # the owner-only open and the codec that path implies like every other artifact there.
    # A `with` block, so a failure part-way aborts the file rather than publishing a short one.
    with IpcWriter(out_path) as writer:
        for chunk in _byte_chunks(left_batches, chunk_bytes):
            left_rows = nat.execute_plan(left_ir, [chunk], engine_config)
            joined, metrics_json = execute_metered(join_ir, [left_rows, right_full], engine_config)
            if metrics_sink is not None and metrics_json:
                metrics_sink.append(metrics_json)
            for b in joined:
                if b.num_rows:
                    writer.write(b)
    if rows_sink is not None:
        rows_sink.append(writer.num_rows)
    return out_path if writer.num_rows else None


def _detect_hot_keys(parts, subplan_ir, key_name, fraction, cfg_json) -> tuple[set[str], float]:
    """Detect the hot values of `key_name` across a side's partitions (Misra-Gries).

    Each partition reports its local heavy hitters and row count; a value is hot
    globally when its summed count clears `fraction` of the side's total rows.
    Returns the hot values rendered as strings (matching `salted_partition_batches`)
    and the hottest one's **measured** share of the side — the figure that sizes the salt
    fan-out, which `fraction` (the threshold a value must merely clear) cannot supply.
    `(set(), 0.0)` when nothing is skewed → the caller falls back to the plain shuffle.
    """
    import ray

    refs = [_join_detect_task.remote(subplan_ir, key_name, p, fraction, cfg_json) for p in parts]
    counts: dict[str, int] = {}
    total = 0
    for pairs, n in ray.get(refs):
        total += n
        for v, c in pairs:
            counts[v] = counts.get(v, 0) + c
    if total == 0:
        return set(), 0.0
    threshold = fraction * total
    hot = {v for v, c in counts.items() if c >= threshold}
    peak = max((counts[v] / total for v in hot), default=0.0)
    return hot, peak


def _join_detect_task(subplan_ir, key_name, part_path, fraction, engine_config):
    from batcher.dist.executors.partition_io import iter_partition
    from batcher.dist.skew import sample_heavy_hitters

    # The same bounded sample the Flight transport takes, so the two agree on what is hot.
    # Streamed, because the sample stops early: reading the partition whole took 54 GB for one
    # side of TPC-H q13 at SF1000, and Ray restarts a task killed for memory without limit.
    return sample_heavy_hitters(
        engine(), subplan_ir, key_name, iter_partition(part_path), fraction, engine_config
    )


def _join_map_task(
    subplan_ir,
    key_names,
    part_path,
    n_buckets,
    work_dir,
    side,
    mapper_id,
    engine_config,
    hot_keys=(),
    salt_count=0,
    replicate=False,
    bloom_bytes=None,
    build_bloom=False,
    bloom_expected=0,
):

    nat = engine()
    from batcher.dist.executors.partition_io import iter_partition, streaming_map_buckets
    from batcher.dist.shuffle_io import write_shuffle_buckets

    # The bloom drops probe rows whose key can't be on the build side before they are written.
    # It has no false negatives, so the joined relation is unchanged.
    buckets = streaming_map_buckets(
        nat,
        subplan_ir,
        key_names,
        iter_partition(part_path),
        n_buckets,
        engine_config,
        hot_keys=hot_keys,
        salt_count=salt_count,
        replicate=replicate,
        bloom=bloom_bytes,
    )
    # Fully pruned by the bloom: nothing here matches, so write and shuffle nothing. The
    # reduce tolerates a mapper that produced no buckets.
    if bloom_bytes is not None and not any(b.num_rows for bucket in buckets for b in bucket):
        return []

    paths = write_shuffle_buckets(buckets, work_dir, f"{side}_m", mapper_id)
    # The build side returns a bloom over its keys alongside its buckets, so the
    # driver can merge them and prune the probe side. All mappers size identically so the
    # blooms merge.
    if build_bloom:
        rows = [b for bucket in buckets for b in bucket]
        key_idx = [rows[0].schema.get_field_index(k) for k in key_names]
        return paths, nat.build_key_bloom(rows, key_idx, bloom_expected)
    return paths


def _join_reduce_task(join_ir, left_paths, right_paths, work_dir, reducer_id, engine_config):
    import json as _json
    import os as _os

    from batcher.dist.executors.ray_runtime import execute_metered
    from batcher.dist.shuffle_io import read_ipc_within, reduce_envelope, write_ipc

    # When the two co-partitioned buckets together exceed the spill budget, reduce them
    # out-of-core — re-partition into sub-buckets on disk and join one pair at a time —
    # so a large or skewed bucket never has to fit in memory at once. Small buckets keep
    # the direct in-memory join (no spill overhead).
    budget = reduce_envelope(engine_config).budget
    sides, total = read_ipc_within((left_paths, right_paths), budget)
    path = _os.path.join(work_dir, f"join_reduce_{reducer_id}.arrow")
    if sides is None:
        from batcher.dist.shuffle_io import IpcWriter
        from batcher.dist.spill_breakers import iter_join_paths_spilling

        jd = _json.loads(join_ir)
        n_sub = max(2, -(-total // budget))  # ceil(total / budget): each pair ~ one budget
        # Straight from the sub-bucket join into the output file. The list form held every
        # pair's output at once, which is the larger half of a join and the half this branch
        # exists to bound — the inputs were already streamed one pair at a time. Peak here is
        # one pair's output, and the file that gets written is byte-identical either way.
        with IpcWriter(path) as writer:
            for batch in iter_join_paths_spilling(
                join_ir,
                list(jd["left_keys"]),
                list(jd["right_keys"]),
                left_paths,
                right_paths,
                work_dir,
                n_sub,
                engine_config,
            ):
                writer.write(batch)
        # The out-of-core branch joins sub-bucket pairs internally; it reports no metrics.
        return (path, writer.num_rows, "") if writer.num_rows else (None, 0, "")
    else:
        left, right = sides
        # An inner equi-join needs rows on BOTH sides; a reducer whose co-partitioned
        # bucket is empty on one side (a key present in only one input — routine under
        # skew or a high reducer count) produces no rows, so it contributes nothing to
        # the join or to an aggregate fused above it. Short-circuit rather than hand the
        # native engine a schema-less empty input, which it cannot type the result from.
        # Strictly inner `hash_join`: a left/right/full join keeps the non-empty side's
        # unmatched rows, and this same reducer also runs `asof_join` (left-style — every
        # left row is emitted with a null match even when the right bucket is empty).
        top = _json.loads(join_ir)
        join_node = top.get("input", top) if top.get("op") == "aggregate" else top
        if (
            join_node.get("op") == "hash_join"
            and join_node.get("join_type", "inner") == "inner"
            and (not any(b.num_rows for b in left) or not any(b.num_rows for b in right))
        ):
            return (None, 0, "")
        result, metrics_json = execute_metered(join_ir, [left, right], engine_config)

    rows = sum(b.num_rows for b in result) if result else 0
    if rows == 0:
        return (None, 0, metrics_json)
    write_ipc(result, path)
    return (path, rows, metrics_json)
