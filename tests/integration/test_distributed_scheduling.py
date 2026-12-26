"""Multinode behavior of the metadata-driven scheduling + feedback machinery.

Ray local mode runs each task/actor in its own worker process, so these exercise
the real cross-process paths a multi-node cluster uses: per-task resource requests
reach the worker, distributed workers measure and ship operator metrics back to the
driver's MetadataHub (so the cost loop is fed in distributed mode too), the GPU
utilization loop round-trips driver↔worker, and distributed results stay identical
to single-node.
"""

from __future__ import annotations

import sys

import pyarrow as pa
import pytest

import batcher as bt
from _ray_cluster import op_stats_all_classes
from batcher import col

pytest.importorskip("batcher._native", reason="native engine not built")
ray = pytest.importorskip("ray", reason="ray not installed")

pytestmark = pytest.mark.integration

# Worker processes can't re-import this pytest module, so serialize its UDF classes
# by value (the pattern the other distributed-ML tests use).
ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])


class _Model:
    """A class (factory) UDF → forces the build-once stateful actor-pool path."""

    def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        return batch


def _rows(table: pa.Table) -> list:
    return sorted(tuple(sorted(r.items())) for r in table.to_pylist())


def test_per_task_resources_reach_worker():
    # The envelope → `.options(...)` mechanism must actually place a task with the
    # requested resources (verified inside the worker process, not just on the driver).
    import ray

    from batcher.dist.executors.ray_runtime import _ensure_ray, task_options
    from batcher.plan.resource import SchedulingEnvelope

    _ensure_ray(2)

    @ray.remote
    def _assigned():
        return ray.get_runtime_context().get_assigned_resources()

    env = SchedulingEnvelope(num_cpus=2.0, memory_bytes=0, num_gpus=0.0, n_tasks=2, credits=4)
    res = ray.get(_assigned.options(**task_options(env)).remote())
    assert res.get("CPU") == 2.0  # the per-task num_cpus request was honored


def test_distributed_workers_feed_the_metadata_hub():
    # A distributed aggregate's mappers run scan/filter sub-plans on worker
    # processes and ship their measured metrics back; the driver records them so the
    # cost model calibrates from distributed runs, not only single-node ones.
    # Every machine class: see `_ray_cluster.op_stats_all_classes`.
    before = len(op_stats_all_classes().get("filter", []))

    t = pa.table({"k": [i % 7 for i in range(2000)], "v": [float(i) for i in range(2000)]})
    ds = bt.from_arrow(t).filter(col("v") > 10).group_by("k").agg(s=col("v").sum())
    ds.collect(distributed=True, num_workers=4)

    rows = op_stats_all_classes()
    after = len(rows.get("filter", []))
    assert after > before, "distributed mappers must record operator feedback"
    # The recorded feedback carries real measurements (no more m_peak_bytes=0 stub).
    assert any(r["m_peak_bytes"] > 0 for r in rows["scan"])
    assert any(r["kind"] == "filter" for r in rows["filter"])


def test_distributed_equals_single_node_with_scheduling():
    # The scheduling envelope only changes placement hints, never the data path, so
    # a distributed result is byte-identical to single-node.
    t = pa.table({"k": [i % 5 for i in range(3000)], "v": [float(i % 13) for i in range(3000)]})
    ds = (
        bt.from_arrow(t)
        .filter(col("v") > 2)
        .group_by("k")
        .agg(s=col("v").sum(), n=col("v").count())
    )
    single = ds.collect()
    distrib = ds.collect(distributed=True, num_workers=4)
    assert _rows(single) == _rows(distrib)


def test_actor_pool_runs_distributed_and_gpu_feedback_is_safe():
    # The stateful actor-pool path (the GPU-inference shape) runs across worker
    # processes and produces correct results. On a GPU-less host the actors sample
    # no utilization, so the feedback recording is a safe no-op — it must not break.
    from batcher import core

    hub = core.default_hub()
    t = pa.table({"x": list(range(800))})
    # concurrency forces the actor pool; num_gpus=0 so it schedules on CPU here.
    ds = bt.from_arrow(t).map_batches(_Model, concurrency=2)
    out = ds.collect(distributed=True, num_workers=2)
    assert out.num_rows == 800
    # No GPU → nothing recorded (honest no-op), and the hub stays usable.
    assert hub.op_stats_by_kind() is not None


def test_fleet_spawn_failure_releases_placement_group(monkeypatch):
    # A failure between reserving the gang placement group and collecting every
    # worker's Flight address must not leak the reservation: the guarded spawn helper
    # kills the actors and releases the placement group before re-raising. Without the
    # guard the gang would leak (no ShuffleFleet is built, so its cleanup never runs).
    import ray

    from batcher.dist.fleet import _fleet

    released: list = []
    killed: list = []

    class _FakeActor:
        def __init__(self) -> None:
            self.addr = self

        def remote(self):  # actor.addr.remote() — a ref ray.get will choke on
            return object()

    sentinel_pg = object()

    def _fake_spawn(workers, credits, cfg_json, plan_id=None):
        return [_FakeActor() for _ in range(workers)], sentinel_pg

    def _boom(refs, *args, **kwargs):
        raise RuntimeError("actor failed to start")

    monkeypatch.setattr("batcher.dist.flight_worker.spawn_flight_workers", _fake_spawn)
    monkeypatch.setattr("batcher.dist.executors.ray_runtime.release_placement", released.append)
    # `ray.wait`, not `ray.get`. `_spawn_fleet_with_addrs` gained a bounded wait for the
    # workers' Flight addresses — the fix for an unplaceable actor hanging the query on
    # `ray.get` forever — so the address collection this test injects a failure into no
    # longer goes through `ray.get` at all. Patching only `get` left `ray.wait` to reject
    # the fake refs with `TypeError: wait() expected a list of ray.ObjectRef`, which the
    # `pytest.raises(RuntimeError)` below then failed on: the test was asserting the guard
    # while never reaching it.
    monkeypatch.setattr(ray, "wait", _boom)
    monkeypatch.setattr(ray, "get", _boom)
    monkeypatch.setattr(ray, "kill", killed.append)

    with pytest.raises(RuntimeError, match="actor failed to start"):
        _fleet._spawn_fleet_with_addrs(2, 4, "{}")

    assert released == [sentinel_pg], "the placement group must be released on spawn failure"
    assert len(killed) == 2, "every spawned actor must be killed on spawn failure"


def test_gpu_autoscale_requests_gpu_bundles(monkeypatch):
    # A GPU query must lift a GPU *bundle* floor, not just a CPU-core floor — otherwise
    # the autoscaler never provisions GPU nodes and the query hangs / falls back to CPU
    # nodes it cannot run on.
    import ray.autoscaler.sdk as sdk

    # `request_autoscale`/`release_autoscale` live in `autoscale_request`, not in `scaling`.
    # They were moved there and this test kept calling them through `scaling`, so it failed
    # with `AttributeError` rather than by checking anything — the coupling
    # `.claude/rules/concurrent-agents.md` calls out as following the name, not the file.
    from batcher.dist.executors.ray_runtime import autoscale_request

    captured: list = []
    monkeypatch.setattr(sdk, "request_resources", lambda **kw: captured.append(kw))
    # The cluster running the suite may have no GPU group, and then none would be asked for.
    monkeypatch.setattr(autoscale_request, "cluster_limit", lambda: None)

    autoscale_request.request_autoscale(4, target_gpus=2.0)
    try:
        assert captured, "request_resources must be called"
        last = captured[-1]
        assert last.get("num_cpus") == 4
        gpus = sum(b.get("GPU", 0) for b in (last.get("bundles") or []))
        assert gpus >= 2, "a GPU query must request GPU bundles from the autoscaler"
    finally:
        autoscale_request.release_autoscale()
    # Releasing the last scope drops the floor (no GPU bundles requested at rest).
    assert captured[-1].get("num_cpus") == 0
    assert not captured[-1].get("bundles")


def test_clamp_workers_bounded_by_gpu_capacity(monkeypatch):
    # A GPU stage cannot pack more workers than there are GPUs, even when the cores would
    # fit more; a CPU-only stage is unaffected by GPU capacity.
    import ray

    from batcher.dist.executors.ray_runtime import scaling

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(
        scaling, "cluster_topology", lambda: {"nodes": 2, "cpus": 16.0, "gpus": 2.0}
    )
    # `clamp_workers` gained a second bound after this test was written: `placeable_workers`
    # asks what a *single node* can host, read from the live cluster rather than from the
    # topology stubbed above. On a real GPU-less fleet that answers 0, so the assertion below
    # measured that and not the GPU arithmetic it names. `None` is the function's own "no
    # per-node constraint known", which leaves the topology term as the binding one.
    from batcher.dist.executors.ray_runtime import capacity

    monkeypatch.setattr(capacity, "placeable_workers", lambda *a, **k: None)
    # 16 cores would fit 8 one-core workers, but only 2 GPUs ⇒ clamp to 2.
    assert scaling.clamp_workers(8, num_cpus=1.0, num_gpus=1.0) == 2
    # CPU-only stage: 16 cores / 2 each = 8, GPUs irrelevant.
    assert scaling.clamp_workers(8, num_cpus=2.0, num_gpus=0.0) == 8


def test_gpu_record_and_adapt_loop_with_real_plan_key():
    # The driver half of the GPU loop, end-to-end with the real pipeline key: a
    # measured idle utilization is persisted and the next run's num_gpus is packed
    # onto a fraction. (Cross-process *measurement* needs real GPU hardware; here we
    # inject the measured value the actor would have returned.)
    from batcher import core
    from batcher.dist.executors.map import _record_gpu_feedback
    from batcher.ml.gpu import gpu_feedback_key, load_gpu_utilization, recommend_num_gpus

    hub = core.default_hub()
    ds = bt.from_pydict({"x": [1, 2, 3]}).map_batches(_Model, num_gpus=1.0, concurrency=2)

    _record_gpu_feedback(hub, ds._plan, 0.2)  # what an idle-GPU actor would report

    util = load_gpu_utilization(hub, gpu_feedback_key(ds._plan))
    assert util is not None and 0.0 < util < 0.5
    assert recommend_num_gpus(util, 1.0) < 1.0  # idle whole GPU → pack onto a fraction
