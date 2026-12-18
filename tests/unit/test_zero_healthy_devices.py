"""Zero healthy devices is a known zero, not one device (H3).

With device health checking on, the GPU grant is clamped to the devices that pass the health
verdicts. The clamp floored that count at one, so a host whose four devices had all failed was
granted a GPU task anyway, on a device the verdicts had just excluded. These hold the four
states apart: unknown telemetry keeps the inventory, a degraded fleet is clamped to its healthy
devices, an eligible one is unchanged, and a fleet that cannot hold one task is refused before
anything is dispatched.
"""

from __future__ import annotations

import importlib

import pytest

import batcher as bt
from batcher._internal.errors import ResourceError
from batcher._internal.hardware.nvml import DeviceTelemetry
from batcher.carbonite.policies.scheduling import DefaultSchedulingPolicy
from batcher.config import AcceleratorConfig, Config, DeviceHealthConfig, config_context

pytestmark = pytest.mark.unit

executors = importlib.import_module("batcher.api.executors")


def _health_on():
    return config_context(
        Config().replace(accelerator=AcceleratorConfig(health=DeviceHealthConfig(enabled=True)))
    )


def _devices(monkeypatch, *, healthy: int, visible: int = 4) -> None:
    """`visible` devices on this host, the first `healthy` of them passing every verdict."""
    readings = tuple(
        DeviceTelemetry(
            index=i, memory_total_bytes=80 << 30, ecc_uncorrected=0 if i < healthy else 2
        )
        for i in range(visible)
    )
    monkeypatch.setattr("batcher._internal.hardware.nvml.device_telemetry", lambda: readings)


def _grant(num_gpus: float = 1.0, gpu_count: int = 4):
    return DefaultSchedulingPolicy.gpu_envelope(num_gpus=num_gpus, n_tasks=8, gpu_count=gpu_count)


@pytest.mark.parametrize("num_gpus", [1.0, 0.25])
def test_four_visible_and_none_healthy_is_refused_not_granted_one(monkeypatch, num_gpus):
    _devices(monkeypatch, healthy=0)
    with _health_on(), pytest.raises(ResourceError, match=r"4 device.* visible and 0 pass"):
        _grant(num_gpus)


def test_the_conductor_refuses_before_dispatch(monkeypatch):
    _devices(monkeypatch, healthy=0)
    monkeypatch.setattr(executors, "_gpu_device_count", lambda: 4)
    plan = bt.from_pydict({"x": [1, 2, 3]}).map_batches(lambda b: b, num_gpus=1.0)._plan
    with _health_on(), pytest.raises(ResourceError, match="health"):
        executors._map_scheduling_envelope(plan, num_workers=8, hub=None)


def test_too_few_healthy_devices_for_one_task_is_refused(monkeypatch):
    # One healthy device cannot hold a task that asks for two; granting one task anyway puts a
    # request on the cluster that never schedules.
    _devices(monkeypatch, healthy=1)
    with _health_on(), pytest.raises(ResourceError, match="num_gpus=2"):
        _grant(num_gpus=2.0)


def test_a_degraded_fleet_is_clamped_to_its_healthy_devices(monkeypatch):
    _devices(monkeypatch, healthy=1)
    with _health_on():
        assert _grant().n_tasks == 1


def test_an_eligible_fleet_keeps_its_inventory(monkeypatch):
    _devices(monkeypatch, healthy=4)
    with _health_on():
        assert _grant().n_tasks == 4


def test_unknown_telemetry_stays_distinguishable_from_zero(monkeypatch):
    # No reading is no opinion: the full inventory is granted, where a reading of zero refuses.
    monkeypatch.setattr("batcher._internal.hardware.nvml.device_telemetry", lambda: ())
    with _health_on():
        assert _grant().n_tasks == 4
