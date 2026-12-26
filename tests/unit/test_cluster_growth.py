"""A query asks for more nodes when it will outlast their boot, and only then.

The fan-out is sized from the nodes that are up, so it never asked for more than there were: a
cluster of one worker with room for four read a terabyte on the one.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.dist import executor
from batcher.dist.executors import map as map_executor
from batcher.dist.executors.aligned.units import plan_input_bytes
from batcher.dist.executors.ray_runtime import autoscale_request, scaling
from batcher.dist.executors.ray_runtime.autoscale_request import cpus_worth_adding
from batcher.dist.executors.ray_runtime.capacity import Demand
from batcher.plan.resource import SchedulingEnvelope

pytestmark = pytest.mark.unit

_TB = 1 << 40


@pytest.fixture
def room(monkeypatch):
    """A cluster of 16 cores that may grow to 64."""
    monkeypatch.setattr(autoscale_request, "cluster_limit", lambda: (64.0, 0.0))


def test_a_long_query_asks_for_the_cluster_it_may_have(room):
    assert cpus_worth_adding(_TB, 16) == 64


@pytest.mark.parametrize(
    ("read", "have"),
    [(10 << 30, 16), (_TB, 64), (None, 16), (0, 16), (_TB, 0)],
    ids=["short", "at-maximum", "unknown-size", "empty", "no-cores"],
)
def test_growth_that_would_not_pay_is_not_asked_for(room, read, have):
    assert cpus_worth_adding(read, have) == 0


def test_an_unknown_maximum_asks_for_nothing(monkeypatch):
    monkeypatch.setattr(autoscale_request, "cluster_limit", lambda: None)
    assert cpus_worth_adding(_TB, 16) == 0


class _Stop(Exception):
    """Ends the query once it has asked and waited."""


@pytest.mark.parametrize(("num_workers", "asked"), [(None, 64), (4, 4)])
def test_the_executor_asks_and_waits_for_the_same_cores(monkeypatch, room, num_workers, asked):
    """Through the real entry point; a fan-out the caller fixed is left as it is."""
    seen = {}

    def stop(_workers):
        raise _Stop

    monkeypatch.setattr(executor, "_ensure_ray", lambda _n: None)
    monkeypatch.setattr(executor, "cluster_topology", lambda: {"cpus": 16.0})
    monkeypatch.setattr(executor, "plan_input_bytes", lambda plan, sources: _TB)
    monkeypatch.setattr(executor, "request_autoscale", lambda n, *_a: seen.update(request=n))
    monkeypatch.setattr(executor, "release_autoscale", lambda: None)
    monkeypatch.setattr(executor, "await_autoscale", lambda n, *_a: seen.update(wait=n))
    monkeypatch.setattr(executor, "FanoutTrace", stop)
    ds = bt.from_pydict({"k": [1, 2]}).group_by("k").agg(n=bt.count())
    with pytest.raises(_Stop):
        executor.execute_distributed(
            ds._plan,
            ds._sources,
            num_workers,
            envelope=SchedulingEnvelope(num_cpus=1.0, n_tasks=1),
        )
    # Only a fan-out sized from the cluster is worth waiting for a bigger one.
    assert seen == (
        {"request": asked, "wait": asked} if num_workers is None else {"request": asked}
    )


def test_the_input_is_counted_once_at_the_columns_it_reads(tmp_path):
    path = str(tmp_path / "t.parquet")
    pq.write_table(pa.table({"a": range(10_000), "b": range(10_000)}), path)
    ds = bt.read.parquet(path)
    whole = plan_input_bytes(ds._plan, ds._sources)
    twice = ds.union(ds)
    assert whole > 0
    assert plan_input_bytes(twice._plan, twice._sources, lambda s: "one table") == whole


@pytest.mark.parametrize(
    ("limit", "gpus", "expected"),
    [
        ((64.0, 4.0), 0.0, True),
        ((64.0, 0.0), 0.0, False),
        ((64.0, 4.0), 4.0, False),
        (None, 0.0, False),
    ],
    ids=["scales-from-zero", "no-device-group", "at-maximum", "unknown"],
)
def test_a_device_pool_waits_for_a_group_that_starts_at_zero(monkeypatch, limit, gpus, expected):
    monkeypatch.setattr(autoscale_request, "cluster_limit", lambda: limit)
    monkeypatch.setattr(scaling, "cluster_topology", lambda: {"gpus": gpus})
    demand = Demand(num_cpus=1.0, num_gpus=1.0, memory_bytes=0, resources=(), count=2)
    assert map_executor._may_get_devices(demand) is expected


@pytest.fixture
def requests(monkeypatch):
    """What reaches the autoscaler from a driver on a 16-core cluster with nothing asked for."""
    sent = []
    monkeypatch.setattr(autoscale_request, "_apply_autoscale_floor", lambda *a: sent.append(a))
    monkeypatch.setattr(autoscale_request, "cluster_topology", lambda: {"cpus": 16.0, "gpus": 0.0})
    monkeypatch.setattr(autoscale_request, "cluster_limit", lambda: None)
    for name, value in (("active", 0), ("floor", 0), ("gpu_floor", 0), ("resources", ())):
        monkeypatch.setattr(autoscale_request, f"_autoscale_{name}", value)
    monkeypatch.setattr(autoscale_request, "_autoscale_standing", False)
    return sent


def test_a_query_the_cluster_covers_leaves_another_drivers_request_alone(requests):
    autoscale_request.request_autoscale(16)
    autoscale_request.release_autoscale()
    assert requests == []


def test_a_request_that_was_sent_is_withdrawn(requests):
    autoscale_request.request_autoscale(16)
    autoscale_request.request_autoscale(64)
    autoscale_request.release_autoscale()
    autoscale_request.release_autoscale()
    assert requests == [(64, 0, ()), (0, 0, ())]


@pytest.mark.parametrize(
    "ask", [{"target_gpus": 1.0}, {"target_resources": (("TPU", 4.0),)}], ids=["gpu", "tpu"]
)
def test_a_device_the_cluster_lacks_is_asked_for(requests, ask):
    autoscale_request.request_autoscale(4, **ask)
    assert len(requests) == 1
