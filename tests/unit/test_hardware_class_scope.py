"""The machine class names what timings depend on, and only where it is present (H6).

A learned timing is a statement about a machine class, and three things it depends on were
outside the class. The accelerator driver: a timing measured under one driver was reused under
another. A device partition: a MIG slice reported its parent's name, so a seventh of a board
shared timings with the whole board. And the worker mix: a mixed fleet had no class at all, so
everything learned about its workers was filed under the driver's own machine.

Each is added only where it is present, so a machine without one keeps the exact class it had
and every timing it learned. Data statistics are not scoped by class at all, and are untouched.
"""

from __future__ import annotations

import importlib

import pytest

from batcher._internal.hardware import nvml
from batcher._internal.hardware.profile import HardwareProfile
from batcher.metadata.hardware_scope import scoped

pytestmark = pytest.mark.unit

BASE = {
    "logical_cpus": 16,
    "physical_cores": 8,
    "numa_nodes": 1,
    "memory_bytes": 64 << 30,
    "caches": {"l2": 1 << 20, "l3": 32 << 20},
    "simd_bits": 256,
    "vendor": "GenuineIntel",
    "model": "Xeon 8375C",
    "page_bytes": 4096,
    "storage_class": "nvme",
    "platform_system": "Linux",
}
A10G = ("NVIDIA A10G",)


def test_a_machine_without_the_new_readings_keeps_its_class():
    # The digests HEAD computed before these fields existed.
    assert HardwareProfile(**BASE).fingerprint() == "70b9282e62a6"
    assert HardwareProfile(**BASE, accelerators=A10G).fingerprint() == "24a5c9fd7c62"


def test_switching_only_the_worker_class_under_one_driver_separates_timings():
    intel = HardwareProfile(**BASE, accelerators=A10G, driver="550")
    amd = HardwareProfile(
        **{**BASE, "vendor": "AuthenticAMD", "model": "EPYC 7R13"}, accelerators=A10G, driver="550"
    )
    assert scoped("kyber.cost", intel.fingerprint()) != scoped("kyber.cost", amd.fingerprint())


def test_a_driver_change_alone_separates_timings():
    old = HardwareProfile(**BASE, accelerators=A10G, driver="535")
    new = HardwareProfile(**BASE, accelerators=A10G, driver="550")
    assert old.fingerprint() != new.fingerprint()


def test_a_partition_of_a_board_is_not_the_board():
    board = ("NVIDIA A100-SXM4-40GB",)
    whole = HardwareProfile(**BASE, accelerators=board, driver="550")
    piece = HardwareProfile(**BASE, accelerators=board, driver="550", device_partition="1g.5gb")
    assert whole.fingerprint() != piece.fingerprint()


class _FakeNvml:
    def __init__(self, names: dict[str, str]) -> None:
        self._names = names

    def nvmlSystemGetDriverVersion(self) -> bytes:
        return b"550.54.15"

    def nvmlDeviceGetHandleByUUID(self, uuid: str) -> str:
        return uuid

    def nvmlDeviceGetName(self, handle: str) -> str:
        return self._names[handle]


def test_the_driver_is_read_as_its_major_version(monkeypatch):
    monkeypatch.setattr(nvml, "_nvml", lambda: _FakeNvml({}))
    assert nvml.driver_version() == "550"
    monkeypatch.setattr(nvml, "_nvml", lambda: None)
    assert nvml.driver_version() == ""


@pytest.mark.parametrize("variable", ["CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"])
def test_a_process_handed_a_mig_slice_reads_its_profile(monkeypatch, variable):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("NVIDIA_VISIBLE_DEVICES", raising=False)
    names = {"MIG-0a1b": "NVIDIA A100-SXM4-40GB MIG 1g.5gb"}
    monkeypatch.setattr(nvml, "_nvml", lambda: _FakeNvml(names))
    assert nvml.visible_partition() == ""  # whole devices: no partition
    monkeypatch.setenv(variable, "MIG-0a1b")
    assert nvml.visible_partition() == "1g.5gb"
    monkeypatch.setattr(nvml, "_nvml", lambda: None)
    assert nvml.visible_partition() == "mig", "a slice NVML cannot name is still not a board"


def test_a_mixed_fleet_has_a_class_of_its_own(monkeypatch):
    probe = importlib.import_module("batcher.dist.executors.ray_runtime.hardware_probe")
    fleet = [{"fingerprint": "aaaaaaaaaaaa"}, {"fingerprint": "bbbbbbbbbbbb"}]
    monkeypatch.setattr(probe, "cluster_hardware_profiles", lambda: fleet)
    mixed = probe.cluster_worker_fingerprint()
    assert len(mixed) == 12 and mixed not in {"aaaaaaaaaaaa", "bbbbbbbbbbbb"}
    monkeypatch.setattr(probe, "cluster_hardware_profiles", lambda: [*reversed(fleet), fleet[0]])
    assert probe.cluster_worker_fingerprint() == mixed, (
        "the class depends on the order nodes report"
    )
    # The controls: one class is that class, and an unprobeable fleet still has none.
    monkeypatch.setattr(probe, "cluster_hardware_profiles", lambda: [fleet[0], fleet[0]])
    assert probe.cluster_worker_fingerprint() == "aaaaaaaaaaaa"
    monkeypatch.setattr(probe, "cluster_hardware_profiles", lambda: [{"fingerprint": ""}])
    assert probe.cluster_worker_fingerprint() == ""
