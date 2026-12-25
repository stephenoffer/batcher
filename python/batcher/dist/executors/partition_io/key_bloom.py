"""Pruning a shuffle join's probe side by the keys its build side holds.

A join whose build side was filtered matches only some of the probe's rows, and a shuffle moves
all of them to find that out. Here the build side's keys are folded into one bloom filter first,
and each mapper drops the probe rows it rules out before anything leaves the worker. A bloom has
no false negatives, so only rows that cannot match are dropped and the answer never changes.

Both transports share the decision and the sizing (`expected_build_keys`). They differ in where
the filter comes from: the disk shuffle maps its build side first and collects it on the way,
while a Flight mapper publishes both sides in one call, so there the build's key columns are read
once beforehand (`build_side_bloom`).
"""

from __future__ import annotations

import json

from batcher._internal.logging import note_suppressed
from batcher.io.source import Source
from batcher.plan.logical import Join

__all__ = ["build_side_bloom", "expected_build_keys", "fleet_key_bloom", "partition_key_bloom"]

# Join types where a probe (left) row with no matching build key is not part of the answer.
_PRUNABLE = frozenset({"inner", "semi"})

# `"auto"` engages when the probe is this much larger than the build, and large enough to repay
# building and sending the filter.
_AUTO_PROBE_RATIO = 4.0
_AUTO_MIN_PROBE_ROWS = 1 << 20

# Every mapper's filter must have the same dimensions to be merged, so one capacity is chosen for
# all of them. The ceiling is about 10 MB on the wire, sent once to each node.
_MIN_KEYS = 1 << 20
_MAX_KEYS = 1 << 23

# Rows over capacity past which a filter passes nearly everything and is not worth probing: at
# 1% false positives by design, twice the keys let through about 16% and four times about 68%.
_OVERFULL = 2


def expected_build_keys(join: Join, sources: list[Source]) -> int | None:
    """The key count to size the build side's bloom for, or None to shuffle without one.

    `distributed.runtime_bloom_join` forces it on or off. `"auto"` asks three things: the build
    side was filtered, the probe is much larger, and the filter would not be overfull. The first
    matters most. A fact table joined to a whole dimension matches every row, however lopsided
    the sizes, and a filter there costs a pass over both sides to drop nothing.

    Best-effort: an unknown estimate reads as no, and a wrong one costs time, never rows.
    """
    from batcher.config import active_config
    from batcher.dist.executors.aligned.local import reduces
    from batcher.dist.executors.ray_runtime import runtime_bloom_join
    from batcher.io.source import source_statistics
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.plan.visitor import scanned_source_ids

    policy = runtime_bloom_join()
    if (
        policy is False
        or join.join_type not in _PRUNABLE
        or not join.left_keys
        or len(join.left_keys) != len(join.right_keys)
    ):
        return None
    try:
        # The build's own bounds, or every range filter reads as keeping a third of the table.
        read = scanned_source_ids(join.right)
        stats = [source_statistics(s) if i in read else None for i, s in enumerate(sources)]
        estimator = CardinalityEstimator(
            sources, {}, active_config().optimizer.cardinality, source_stats=stats
        )
        build = estimator.estimate(join.right).rows
        probe = estimator.estimate(join.left).rows
        engaged = policy is True or (
            0 < build <= _MAX_KEYS * _OVERFULL
            and probe >= max(build * _AUTO_PROBE_RATIO, _AUTO_MIN_PROBE_ROWS)
            and reduces(join.right, sources)
        )
    except Exception as exc:
        note_suppressed("dist", "estimate whether a runtime bloom pays", exc)
        build, engaged = 0, policy is True
    return int(min(max(build, _MIN_KEYS), _MAX_KEYS)) if engaged else None


def build_side_bloom(
    nat, actors, join: Join, sources: list[Source], sid: int, workers: int, fleet_addrs
):
    """A reference to the bloom over the build side's keys, or None to shuffle unpruned.

    `sid` is the build side's source. Put once rather than passed by value: every map call
    takes it, and a node pulls one copy.
    """
    expected = expected_build_keys(join, sources)
    if expected is None:
        return None
    import ray

    from batcher.dist.executor import _relabel_single_source
    from batcher.dist.executors.partition_io import partition_descriptors, source_pushdown
    from batcher.dist.flight_broadcast import _project_join_side

    keys_plan, _ = _relabel_single_source(_project_join_side(join.right, set(join.right_keys)))
    projection, predicate = source_pushdown(keys_plan, 0)
    parts = partition_descriptors(
        sources[sid],
        workers,
        projection=projection,
        predicate=predicate,
        worker_addrs=fleet_addrs,
    )
    bloom = fleet_key_bloom(
        nat, actors, json.dumps(keys_plan.to_ir()), join.right_keys, parts, expected
    )
    return None if bloom is None else ray.put(bloom)


def partition_key_bloom(
    nat, keys_ir: str, key_names, batches, expected: int, engine_config: str, query_id=None
) -> tuple[int, bytes | None]:
    """One build partition's `(row count, bloom over its keys)`, on the worker that reads it.

    `keys_ir` projects the side to its key columns, so what is held is the keys alone.
    """
    from batcher.dist.executors.partition_io import streaming_map_buckets

    rows = streaming_map_buckets(
        nat, keys_ir, key_names, batches, 1, engine_config, query_id=query_id
    )[0]
    if not any(b.num_rows for b in rows):
        return 0, None
    key_idx = [rows[0].schema.get_field_index(k) for k in key_names]
    return sum(b.num_rows for b in rows), nat.build_key_bloom(rows, key_idx, expected)


def fleet_key_bloom(nat, actors, keys_ir: str, key_names, parts, expected: int) -> bytes | None:
    """The bloom of every key in `parts`, read by the fleet, or None to shuffle unpruned.

    None when the build turned out to hold more keys than `expected` was sized for, or when a
    worker failed: the shuffle that follows recovers from a lost worker, and does not need this.
    An empty build gives an empty filter, which prunes the whole probe.
    """
    import ray

    from batcher.dist.flight_worker import current_plan_id

    refs = [
        actors[i % len(actors)].key_bloom.remote(
            keys_ir, list(key_names), part, expected, current_plan_id()
        )
        for i, part in enumerate(parts)
    ]
    merged, total = nat.build_key_bloom([], [], expected), 0
    pending = list(refs)
    try:
        # Folded as they arrive, so the driver holds two filters however many mappers there are.
        while pending:
            done, pending = ray.wait(pending)
            rows, bloom = ray.get(done[0])
            total += rows
            if total > expected * _OVERFULL:
                return None
            if bloom is not None:
                merged = nat.merge_blooms([merged, bloom])
        return merged
    except Exception as exc:
        note_suppressed("dist", "build a runtime bloom over the join's build side", exc)
        return None
    finally:
        for ref in pending:
            ray.cancel(ref)
