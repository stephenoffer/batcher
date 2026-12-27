"""Distributed *global* ordered window over a disk Arrow-IPC shuffle.

The same ordered-bucket-offset algebra `flight` runs, shuffled through driver-local IPC files
instead of Arrow Flight -- so the route exists on both transports, exactly as the distributed
sort does. `dist/executors/ray_runtime.choose_transport` picks disk on a single node, and a
window shape that worked on a cluster and raised on one box would be the worse failure.

Every phase here is the distributed sort's, unchanged: `executors.sort`'s sample, range-
partition and reduce tasks are *generic over the plan they run*, so this module reuses them
rather than restating three Ray tasks. The reduce is handed the window IR where the sort hands
it the sort IR; that is the entire difference in the shuffle. The driver then walks the
buckets in key order and applies the offsets.

Reaching the tasks through the module (`_sort.<name>.remote`) rather than importing them by
name is load-bearing: `_ensure_ray` rebinds each one to its `ray.remote` wrapper on the
module, so a by-name import would capture the *unwrapped* function and call it locally.
"""

from __future__ import annotations

import json

import pyarrow as pa

from batcher.dist.adaptive_sizing import row_shuffle_reducer_count
from batcher.dist.executors import sort as _sort
from batcher.dist.executors.partition_io import (
    _apply_above,
    _partition_source,
    sample_probs,
    stage_pushdown,
)
from batcher.dist.executors.partition_io.sort_split import SortSplit, sampled_cut
from batcher.dist.executors.plan_analysis import _relabel_single_source, empty_result_table
from batcher.dist.executors.ray_runtime import (
    _ensure_ray,
    _rmtree,
    buckets_for_envelope,
    engine_config_json,
    record_worker_metrics,
    shuffle_partitions,
)
from batcher.dist.global_window.offsets import (
    OrderedBucketOffsets,
    bucket_order,
    inject_window_helpers,
)
from batcher.dist.shuffle_io import distributed_work_dir, read_ipc
from batcher.dist.sort_boundaries import key_sample_stage
from batcher.io.source import Source
from batcher.plan.ir_specs import unary_task_ir
from batcher.plan.logical import LogicalPlan, Window

__all__ = ["execute_global_window_disk"]


def execute_global_window_disk(
    above: list[LogicalPlan],
    window: Window,
    sources: list[Source],
    workers: int,
    hub=None,
) -> pa.Table:
    """Range-partition by the order key, window each range in parallel, offset on the driver."""
    from batcher.dist.executors.ray_runtime import gather_with_backups, speculation_policy

    _ensure_ray(workers)
    cfg_json = engine_config_json()  # driver config → shipped to workers

    key = window.order_keys[0]  # caller guarantees a plain-column LEADING order key
    desc = key.descending

    map_plan, sid = _relabel_single_source(window.input)
    map_ir = json.dumps(map_plan.to_ir())
    # The reduce runs the window over its bucket as a single in-memory source 0.
    # `unary_task_ir` builds the window's shape fresh (never the memoized `to_ir()` dict),
    # so `inject_window_helpers` below may append to `functions` in place.
    win_ir = unary_task_ir(window)
    helpers = inject_window_helpers(window, win_ir)
    win_json = json.dumps(win_ir)
    n_buckets = buckets_for_envelope(
        row_shuffle_reducer_count(map_plan, shuffle_partitions(workers), sources, sid),
        sources[sid],
    )

    work_dir = distributed_work_dir("batcher_dglobalwin_")
    try:
        projection, predicate = stage_pushdown(above, window, sid)  # as the Flight path reads
        partitions = _partition_source(
            sources[sid], workers, work_dir, projection=projection, predicate=predicate
        )
        pol = speculation_policy()

        # SAMPLE: each worker sketches its own partition's order-key grid, unless this shape
        # was sampled before; the driver merges the small grids (rows never cross). Every task
        # is a pure function of its partition file, so a straggler can be backed up.
        def sample(columns, ranges, within):
            sample_ir, sample_parts = key_sample_stage(map_plan, columns, partitions)
            probs = sample_probs(ranges, len(partitions))

            def _sample_for(w: int):
                return _sort._sample_task.remote(
                    sample_ir, columns[-1], probs, sample_parts[w], cfg_json, within
                )

            return gather_with_backups(
                [_sample_for(w) for w in range(len(partitions))], _sample_for, pol
            )

        cut, _grids, _learned = sampled_cut(key, map_ir, sources[sid], n_buckets, sample)
        split = SortSplit(cut)  # never spread a value: tied rows must share a bucket

        # MAP: range-partition each split by the boundaries, one IPC file per bucket. Equal
        # keys land in one bucket, so no peer group spans a boundary and each bucket can be
        # windowed on its own.
        def _range_for(w: int):
            return _sort._range_task.remote(map_ir, split, partitions[w], work_dir, w, cfg_json)

        map_results = gather_with_backups(
            [_range_for(w) for w in range(len(partitions))], _range_for, pol
        )
        map_paths = [paths for paths, _metrics in map_results]

        # REDUCE: each bucket gathers its shard from every mapper and runs the WINDOW over
        # the range — the same generic reduce the sort uses, given a different plan.
        def _reduce_for(r: int):
            return _sort._sort_reduce_task.remote(
                win_json, [paths[r] for paths in map_paths], work_dir, r, cfg_json
            )

        reduce_results = gather_with_backups(
            [_reduce_for(r) for r in range(n_buckets)], _reduce_for, pol
        )
        # `_sort_reduce_task` reports `(path, rows, metrics)`; the row count is for a caller
        # keeping the result partitioned, which this one does not — it has per-bucket window
        # offsets to apply before the buckets mean anything.
        windowed_paths = [path for path, _rows, _metrics in reduce_results]
        # The reduce task *is* the window breaker: its `peak_bytes` is the only measurement of
        # what a distributed global window costs in memory, and the memory model that decides
        # spilling is fit from exactly these rows. Neither phase is recorded until both have
        # finished: the mappers of a stage whose reduce failed are survivors, not samples.
        record_worker_metrics(hub, (m for _paths, docs in map_results for m in docs))
        record_worker_metrics(hub, (m for _path, _rows, m in reduce_results))

        # Walk the buckets in global key order, shifting each one's window columns to their
        # global values. Buckets are ordered relative to each other by construction.
        offsets = OrderedBucketOffsets(window, helpers)
        out: list[pa.RecordBatch] = []
        for r in bucket_order(n_buckets, desc):
            if windowed_paths[r] is None:
                continue
            batches = [b for b in read_ipc(windowed_paths[r]) if b.num_rows > 0]
            if not batches:
                continue
            out.extend(offsets.apply(pa.Table.from_batches(batches)).to_batches())
        result = (
            offsets.finalize(pa.Table.from_batches(out))
            if out
            else empty_result_table(window, window.available_columns())
        )
    finally:
        _rmtree(work_dir)

    return result if not above else _apply_above(above, result)
