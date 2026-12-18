"""A device stage's cluster fill never dispatches above its healthy devices (H4).

Four devices on one node, one of them healthy, beside three CPU-only nodes. The device fill
counted one healthy slot, called a single worker "the caller's sizing is already correct", and
returned nothing, so the *core* fill ran instead and tiled the fleet by nodes: four workers,
each asking for a device, where one device could take work. An explicit `num_workers=4` skipped
the fill altogether and dispatched four against the same single slot.

These drive the fill choice against an injected node census; nothing here needs a cluster.
"""

from __future__ import annotations

import pytest

from batcher._internal.errors import ResourceError

pytestmark = pytest.mark.unit


def _node(cpus: float, gpus: float = 0.0, *, healthy: float | None = None) -> dict:
    row = {"cpus": cpus, "gpus": gpus, "accelerator_type": None}
    if healthy is not None:
        row["healthy_gpus"] = healthy
    return row


ONE_HEALTHY_OF_FOUR = [_node(32.0, 4.0, healthy=1.0), _node(32.0), _node(32.0), _node(32.0)]


@pytest.fixture
def executor(monkeypatch):
    """`dist.executor` over a census the test sets, with the core fills made to fail loudly."""
    import batcher.dist.executors.ray_runtime.scaling as scaling
    from batcher.dist import executor as module

    census: list[dict] = []
    monkeypatch.setattr(scaling, "node_classes", lambda: census)
    module.census = census
    return module


def _forbid_core_fill(monkeypatch, executor) -> None:
    def _fail(*_a, **_k):
        raise AssertionError("a device stage was tiled by cores")

    monkeypatch.setattr(executor, "_heterogeneous_fill", _fail)
    monkeypatch.setattr(executor, "_cluster_fill_workers", _fail)


def test_one_healthy_of_four_fills_one_worker_not_one_per_node(monkeypatch, executor):
    executor.census[:] = ONE_HEALTHY_OF_FOUR
    _forbid_core_fill(monkeypatch, executor)
    fill, by_device, slots = executor._choose_fill(1.0, None)
    assert by_device and slots is None
    assert fill[0] == 1


def test_an_explicit_count_above_the_healthy_devices_is_refused(monkeypatch, executor):
    executor.census[:] = ONE_HEALTHY_OF_FOUR
    _forbid_core_fill(monkeypatch, executor)
    with pytest.raises(ResourceError, match=r"num_workers=4 at.*hold 1 such"):
        executor._choose_fill(1.0, 4)


def test_an_explicit_count_within_the_healthy_devices_stands(monkeypatch, executor):
    executor.census[:] = ONE_HEALTHY_OF_FOUR
    assert executor._choose_fill(1.0, 1) == (None, False, None)


def test_an_explicit_count_above_a_healthy_inventory_stands(monkeypatch, executor):
    # The control for the refusal: with no device excluded, a count above today's inventory is
    # what an autoscaling cluster grows into, so it is not the health check's business.
    executor.census[:] = [_node(32.0, 4.0, healthy=4.0)]
    assert executor._choose_fill(1.0, 8) == (None, False, None)


def test_a_census_with_devices_but_none_healthy_is_refused(monkeypatch, executor):
    # The cluster's own known zero. Read on the workers' devices, not the driver's.
    executor.census[:] = [_node(32.0, 4.0, healthy=0.0), _node(32.0)]
    _forbid_core_fill(monkeypatch, executor)
    with pytest.raises(ResourceError, match="hold 0 such"):
        executor._choose_fill(1.0, None)


def test_a_device_stage_on_an_unreadable_census_keeps_its_grant(monkeypatch, executor):
    # No device fill to apply; the core fill is still not the answer for a device stage.
    _forbid_core_fill(monkeypatch, executor)
    assert executor._choose_fill(1.0, None) == (None, False, None)


def test_a_cpu_stage_still_takes_the_core_fill(monkeypatch, executor):
    calls: list[str] = []
    monkeypatch.setattr(executor, "_heterogeneous_fill", lambda: calls.append("slots"))
    monkeypatch.setattr(executor, "_cluster_fill_workers", lambda: (4, 8.0, 8.0))
    assert executor._choose_fill(0.0, None) == ((4, 8.0, 8.0), False, None)
    assert calls == ["slots"]


def test_a_single_healthy_slot_is_a_device_fill_not_a_decline(monkeypatch, executor):
    # The root of the automatic case: `None` here is what handed the stage to the core fill.
    executor.census[:] = ONE_HEALTHY_OF_FOUR
    fill = executor._accelerator_fill_workers(1.0)
    assert fill is not None and fill[0] == 1
