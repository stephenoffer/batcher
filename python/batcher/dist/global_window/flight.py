"""Distributed *global* (no-``PARTITION BY``) ordered window over an Arrow Flight shuffle.

``row_number() OVER (ORDER BY t)`` and running aggregates need one global row order, so the
hash shuffle every partitioned window uses is unavailable: there is one partition and it
cannot be split by key. Until this module, that made an ordered global window the one window
shape with **no distributed path at all** -- over splittable data it raised rather than
silently running the whole relation on one node.

It splits along the *order* instead. Range-partition the rows by the single order key into
buckets that are ordered relative to each other (the same sample-and-cut the distributed sort
uses, so equal keys never span a boundary), window each bucket on its own worker, then shift
each bucket's result by the prior buckets' contribution. The offset algebra, and the exact
set of functions it covers, is `offsets` -- shared with the single-node streamer so the
distributed answer and the streamed answer are computed by one implementation rather than two.

What scales, and what doesn't. The read, the range partition and the per-bucket window kernel
-- every superlinear term -- run once per bucket across the fleet, so they divide by the
worker count. What stays central is one vectorized ``add``/``if_else`` per bucket on the
driver, because the offsets are a prefix scan over buckets and each bucket's shift is a
single scalar. That pass is linear in the rows the driver was already going to concatenate
for `collect`, so it costs a constant factor on top of the gather, not a second sort.

Rows move node-to-node over credit-bounded Flight and never through the Ray object store;
only ``(addr, ticket)`` strings transit Ray. The per-worker Flight endpoint, credit window and
`_FlightWorker` actor are the shared ones from `flight_aggregate`, and worker loss is survived
in both phases exactly as the sort's range shuffle survives it.
"""

from __future__ import annotations

import json

import pyarrow as pa

from batcher.carbonite.resilience import SourcePlacement
from batcher.dist.adaptive_sizing import row_shuffle_reducer_count
from batcher.dist.executor import _apply_above, _ensure_ray, _relabel_single_source
from batcher.dist.executors.partition_io import (
    partition_descriptors,
    sample_probs,
    stage_pushdown,
)
from batcher.dist.executors.partition_io.sort_split import SortSplit, sampled_cut
from batcher.dist.executors.plan_analysis import empty_result_table
from batcher.dist.executors.ray_runtime import (
    buckets_for_envelope,
    drain_worker_metrics,
    engine_config_json,
    kill_workers,
    map_barrier,
    shuffle_partitions,
)
from batcher.dist.fleet import acquire_fleet, release_fleet
from batcher.dist.fleet.plan_id import next_stage_base
from batcher.dist.flight_aggregate import _shuffle_credits
from batcher.dist.flight_worker import current_plan_id
from batcher.dist.global_window.offsets import (
    OrderedBucketOffsets,
    bucket_order,
    inject_window_helpers,
)
from batcher.dist.shuffle_replication import replicate_shuffle_output, retire_replicas
from batcher.dist.sort_boundaries import key_sample_stage
from batcher.io.source import Source
from batcher.plan.ir_specs import unary_task_ir
from batcher.plan.logical import LogicalPlan, Window

__all__ = ["execute_global_window_flight"]


def execute_global_window_flight(
    above: list[LogicalPlan],
    window: Window,
    sources: list[Source],
    workers: int,
    _fault_inject: set[int] | None = None,
    *,
    _fault_inject_map: set[int] | None = None,
    hub=None,
    metrics_out: list | None = None,
) -> pa.Table:
    """Range-partition by the order key over Flight, window per bucket, offset on the driver.

    `_fault_inject` / `_fault_inject_map` are test-only hooks: worker ids to kill after /
    before the map barrier, matching the sort and hash-window paths. `hub` and `metrics_out`
    take what the workers measured, as the other Flight shuffle stages' do
    (`drain_worker_metrics`).
    """

    _ensure_ray(workers)
    cfg_json = engine_config_json()  # driver config → shipped to worker actors

    key = window.order_keys[0]  # caller guarantees a plain-column LEADING order key
    desc = key.descending

    map_plan, sid = _relabel_single_source(window.input)
    map_ir = json.dumps(map_plan.to_ir())
    # The reduce runs the window over its bucket as a single in-memory source 0.
    # `unary_task_ir` builds the window's shape fresh (never the memoized `to_ir()` dict),
    # so `inject_window_helpers` below may append to `functions` in place.
    win_ir = unary_task_ir(window)
    # `avg` is offset through its running sum and count, so ask the kernel for those two
    # alongside it under private aliases; the driver reads them back per bucket and drops
    # them before the rows are returned, so the output schema is unchanged.
    helpers = inject_window_helpers(window, win_ir)
    win_json = json.dumps(win_ir)
    credits = _shuffle_credits()

    # Borrow the query-lifetime fleet if installed (every Flight operator must, or a second
    # placement group deadlocks against the fleet's bundles); else spawn our own.
    actors, pg, fleet_addrs, workers, owns = acquire_fleet(workers, credits, cfg_json)
    n_buckets = buckets_for_envelope(
        row_shuffle_reducer_count(map_plan, shuffle_partitions(workers), sources, sid),
        sources[sid],
    )
    failed = False
    try:
        # Read only the columns/rows this stage needs, asked of the whole stage (`above` over
        # the window) and keyed by the source's own id. The window alone is the wrong
        # question: it emits its input columns plus its aliases, so it correctly answers
        # "every column" — what narrows the read is the projection above it, which the
        # dispatcher is holding in `above` to re-apply on the driver. See `stage_pushdown`.
        projection, predicate = stage_pushdown(above, window, sid)
        parts = partition_descriptors(
            sources[sid],
            workers,
            projection=projection,
            predicate=predicate,
            worker_addrs=fleet_addrs,
        )

        if _fault_inject_map:  # test hook: kill before the barrier, so nothing publishes
            kill_workers(actors, _fault_inject_map)

        # One ticket stage for THIS window's shuffle. A literal 0 would collide with any
        # other shuffle of the same query publishing byte-identical tickets, which is how a
        # reducer ends up reading another operator's buckets. See `fleet.plan_id`.
        stage_base = next_stage_base(1)
        dead: set[int] = set()

        # SAMPLE: each worker samples its own split's order-key distribution, unless this shape
        # was sampled before, so the input is never read on the driver.
        def sample(columns, ranges, within):
            nonlocal dead
            sample_ir, sample_parts = key_sample_stage(map_plan, columns, parts)
            probs = sample_probs(ranges, workers)
            grids, dead = map_barrier(
                workers,
                lambda host, src: actors[host].sample_quantiles.remote(
                    sample_ir,
                    columns[-1],
                    probs,
                    sample_parts[src],
                    within,
                    plan_id=current_plan_id(),
                ),
                dead=dead,
            )
            return grids

        cut, _grids, _learned = sampled_cut(key, map_ir, sources[sid], n_buckets, sample)
        split = SortSplit(cut)  # never spread a value: tied rows must share a bucket

        # Where each source's output lands. A map that lost its worker is published by another,
        # and recovery told nothing would condemn the wrong worker for it later.
        placement = SourcePlacement(workers)
        # MAP: range-partition each split by the boundaries and publish each bucket.
        mapper_addrs, dead = map_barrier(
            workers,
            lambda host, src: actors[host].range_publish.remote(
                map_ir,
                split,
                parts[src],
                src,
                0,
                current_plan_id(),
                stage_base,
            ),
            dead=dead,
            placement=placement,
        )

        # Placed HERE, as soon as the buckets exist and before anything can take a worker
        # away — replicating after a loss would be probing a corpse.
        replicas = replicate_shuffle_output(
            actors, mapper_addrs, n_buckets, workers, dead, stages=(stage_base,)
        )

        if _fault_inject:
            kill_workers(actors, _fault_inject)

        results = _window_reduce_with_recovery(
            actors,
            mapper_addrs,
            parts,
            map_ir,
            split,
            win_json,
            workers,
            dead=dead,
            replicas=replicas,
            stage_base=stage_base,
            placement=placement,
        )
    except BaseException:
        failed = True  # what the survivors measured is not learned; see the drain
        raise
    finally:
        drain_worker_metrics(actors, hub, metrics_out, failed=failed)
        release_fleet(actors, pg, owns)

    # Walk the buckets in global key order and shift each one's window columns to their
    # global values. Buckets are ordered relative to each other by construction, so this
    # prefix scan is the whole of what the driver has to do sequentially.
    offsets = OrderedBucketOffsets(window, helpers)
    out: list[pa.RecordBatch] = []
    for b in bucket_order(n_buckets, desc):
        batches = [x for x in results.get(b, []) if x.num_rows > 0]
        if not batches:
            continue
        out.extend(offsets.apply(pa.Table.from_batches(batches)).to_batches())
    table = (
        offsets.finalize(pa.Table.from_batches(out))
        if out
        else empty_result_table(window, window.available_columns())
    )
    return table if not above else _apply_above(above, table)


def _window_reduce_with_recovery(
    actors,
    addrs,
    parts,
    map_ir,
    split,
    win_json,
    workers,
    dead=None,
    replicas=None,
    stage_base=0,
    placement=None,
):
    """Run the per-bucket window reduce under recompute-on-worker-loss recovery.

    Returns a ``{bucket_id: windowed_batches}`` dict so the driver applies the offsets in
    key order regardless of completion order. A reducer reporting an unreachable mapper
    fetches the byte-identical bucket from a `replicas` survivor; only a source whose every
    copy is gone drives a recompute of that worker's range bucket onto a survivor, then a
    retry — matching the sort's range shuffle exactly.
    """

    from batcher.dist.executors.ray_runtime import run_bucket_reduce

    def remote_reduce(host: int, bucket: int):
        # `reduce_window` fetches the bucket and runs the given plan over it; the plan here
        # is the window IR, the same one the single-node kernel would run over these rows.
        return actors[host].reduce_window.remote(
            win_json, addrs, bucket, None, replicas, current_plan_id(), stage_base
        )

    def republish(target: int, src: int):
        # Retire before republishing — a replica taken at the old epoch reads back as an
        # empty bucket, not an error. See `dist/shuffle_replication.py::retire_replicas`.
        retire_replicas(replicas, src, target, "global_window")
        return actors[target].range_publish.remote(
            map_ir,
            split,
            parts[src],
            src,
            0,
            current_plan_id(),
            stage_base,
        )

    done = run_bucket_reduce(
        kind="global_window",
        n_buckets=split.n_physical,
        workers=workers,
        actors=actors,
        remote_reduce=remote_reduce,
        republish=republish,
        dead=dead,
        mapper_addrs=addrs,
        replicas=replicas,
        placement=placement,
    )
    # Keyed by bucket so the driver offsets ranges in key order; an "ok" reduce over an empty
    # range returns None, coerced to [] so the walk never sees a hole.
    return {bucket: (payload or []) for bucket, payload in done.items()}
