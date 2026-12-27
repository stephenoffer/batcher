"""A distributed run plans, reads history and records it as the workers, from the first query.

Some runs did not. The first distributed query of a process looked the cluster up before
attaching to Ray, so there was no topology to read and it was planned for the driver's machine
with the driver's history. And a `map_batches` run never entered the workers' scope at all: on a
four-node cluster with a different head node, all four of its runs read the driver's.

Whole-query times had the opposite fault: a fleet of the driver's own machine class shares its
fingerprint, so a query timed in this process and across the fleet fed one fit.
"""

from __future__ import annotations

import types

import pyarrow as pa
import pytest

import batcher as bt
from batcher import core
from batcher.api import executors
from batcher.api.orchestration import sizing
from batcher.dist import executor as dist_executor
from batcher.dist.executors import ray_runtime
from batcher.dist.executors.ray_runtime import scaling
from batcher.metadata import MetadataHub
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hardware_scope import local_or_planned_fingerprint

pytestmark = pytest.mark.unit

_WORKERS = types.SimpleNamespace(fingerprint="ffffffffffff")


@pytest.fixture
def cluster(monkeypatch):
    """A cluster whose topology can be read only once something has attached to it."""
    state = types.SimpleNamespace(attached_with=[])

    monkeypatch.setattr(dist_executor, "_ensure_ray", state.attached_with.append)
    monkeypatch.setattr(
        scaling, "cluster_hardware_profile", lambda: _WORKERS if state.attached_with else None
    )
    return state


def test_planning_a_distributed_run_attaches_before_it_looks(cluster):
    assert sizing.connected_hardware(4) is _WORKERS
    assert cluster.attached_with == [4]


def test_a_report_on_the_cluster_never_starts_one(cluster):
    assert sizing.distributed_hardware() is None
    assert cluster.attached_with == []


def test_a_distributed_udf_run_is_the_workers(cluster, monkeypatch):
    import batcher.dist as dist

    seen = []

    def execute(*_args, **_kwargs):
        seen.append(local_or_planned_fingerprint())
        return pa.table({"x": [1]})

    monkeypatch.setattr(dist, "execute_distributed", execute)
    ds = bt.from_pydict({"x": [1]}).map_batches(lambda b: b)
    ctx = core.ExecutionContext(columns=["x"], hub=core.default_hub(), num_workers=2)
    executors.DistributedExecutor().execute(ds._plan, ds._sources, ctx)

    assert seen == ["ffffffffffff"]
    assert local_or_planned_fingerprint() != "ffffffffffff"  # and only for the run


def test_a_distributed_run_sizes_morsels_from_the_workers_history(cluster, monkeypatch):
    """The manager that sizes a run's morsels is built before the plan is, outside the scope."""
    from batcher import carbonite
    from batcher.api.orchestration.run import relational

    class _BuiltError(Exception):
        """Stands in for the run once the manager exists; it is all this test needs."""

    def built(*_args, **_kwargs):
        raise _BuiltError(local_or_planned_fingerprint())

    monkeypatch.setattr(carbonite, "ResourceManager", built)
    ds = bt.from_pydict({"x": [1]})
    ctx = core.ExecutionContext(columns=["x"], hub=core.default_hub(), num_workers=2)
    with pytest.raises(_BuiltError, match="ffffffffffff"):
        relational.run_relational(ds._plan, ds._sources, ctx, distributed=True)


@pytest.fixture
def same_class(cluster, monkeypatch):
    """A fleet of machines just like this one, so the fingerprint cannot tell them apart."""
    monkeypatch.setattr(_WORKERS, "fingerprint", local_or_planned_fingerprint())
    return cluster


def test_a_route_timed_across_the_fleet_does_not_route_a_run_here(same_class):
    from batcher.kyber import learned_tuning as lt

    hub = MetadataHub(InProcessBackend())
    with sizing.run_scope(True, 2):
        for _ in range(4):
            lt.record_adaptive_route(hub, "q", "staged", 10.0)
            lt.record_adaptive_route(hub, "q", "one_shot", 1000.0)
        assert lt.learned_adaptive_route(hub, "q") == "staged"
    assert lt.learned_adaptive_route(hub, "q") is None


def test_a_join_timed_across_the_fleet_does_not_pick_the_strategy_here(same_class):
    from batcher.kyber import learned_tuning as lt

    hub = MetadataHub(InProcessBackend())
    arms = ("hash", "sort_merge")

    def record():
        for _ in range(8):
            lt.record_join_strategy(hub, "j", "hash", 1000.0, 1e6)
            lt.record_join_strategy(hub, "j", "sort_merge", 10.0, 1e6)

    with sizing.run_scope(True, 2):
        record()
        assert lt.learned_join_strategy(hub, "j", arms) == "sort_merge"
    assert lt.learned_join_strategy(hub, "j", arms) is None


def test_a_cluster_that_cannot_be_reached_is_tried_once(monkeypatch):
    """Every nested scope tried again, each waiting out its own connection timeout."""
    from batcher._internal.errors import BackendError

    tried = []

    def unreachable(workers):
        tried.append(workers)
        raise BackendError("could not connect to the Ray cluster")

    monkeypatch.setattr(ray_runtime, "_ensure_ray", unreachable)
    monkeypatch.setattr(dist_executor, "_ensure_ray", unreachable)
    ds = bt.from_pydict({"k": [1, 1, 2], "x": [1, 2, 3]}).group_by("k").agg(s=bt.col("x").sum())
    with pytest.raises(BackendError, match="could not connect"):
        ds.collect(distributed=True, num_workers=2)
    assert len(tried) == 1


def test_planning_without_ray_installed_is_not_an_error(monkeypatch):
    from batcher._internal.errors import MissingDependencyError

    def missing(_workers):
        raise MissingDependencyError("ray is not installed")

    monkeypatch.setattr(dist_executor, "_ensure_ray", missing)
    assert sizing.connected_hardware(2) is None


def test_a_distributed_write_of_a_udf_is_the_workers(cluster, monkeypatch, tmp_path):
    """It filed what the workers measured under the driver's machine, where no run reads it."""
    from batcher.dist.executors import write

    class _WrittenError(Exception):
        """Stands in for the write once it is reached; it is all this test needs."""

    def written(*_args, **_kwargs):
        raise _WrittenError(local_or_planned_fingerprint())

    monkeypatch.setattr(write, "_distributed_write_plan", written)
    ds = bt.from_pydict({"x": [1]}).map_batches(lambda b: b, output_columns=["x"])
    with pytest.raises(_WrittenError, match="ffffffffffff"):
        ds.write.parquet(str(tmp_path / "out"), distributed=True, num_workers=2)
