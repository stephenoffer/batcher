"""Memory usage is read from the cgroup whose limit it is held against.

The limit is the tightest anywhere in the ancestry. The usage used to be the mount root's
whatever the limit came from, which is a different cgroup wherever the process sits below the
root, and it failed in both directions: a namespaced Ray worker was charged for its siblings,
and one under a delegated slice was charged nothing and lost its cap.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from batcher.carbonite.memory import probe
from batcher.carbonite.memory.pressure import PressureMonitor
from batcher.config import Config, MemoryConfig, config_context

pytestmark = pytest.mark.unit

_GIB = 1 << 30
_HOST_FREE = 180 * _GIB


def _level(
    path: Path, *, cap: int | None, used: int | None, cache: int = 0, high: int | None = None
) -> str:
    path.mkdir(parents=True, exist_ok=True)
    if cap is not None:
        (path / "memory.max").write_text(f"{cap}\n")
    if high is not None:
        (path / "memory.high").write_text(f"{high}\n")
    if used is not None:
        (path / "memory.current").write_text(f"{used}\n")
        (path / "memory.stat").write_text(f"anon {used - cache}\nfile {cache}\n")
    return str(path)


@pytest.fixture
def hierarchy(monkeypatch):
    def install(*dirs: str) -> None:
        monkeypatch.setattr(probe, "cgroup_v2_dirs", lambda: dirs)
        probe.reset_memory_sampling()

    yield install
    probe.reset_memory_sampling()


def test_a_namespaced_worker_is_not_charged_for_the_rest_of_the_container(tmp_path, hierarchy):
    root = _level(tmp_path, cap=100 * _GIB, used=60 * _GIB)
    leaf = _level(tmp_path / "workers", cap=75 * _GIB, used=20 * _GIB, cache=5 * _GIB)
    hierarchy(root, leaf)
    assert probe.cgroup_current_bytes() == 15 * _GIB
    # The container has 40 GiB left and the worker slice 60, so the container binds.
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 40 * _GIB


def test_the_worker_slice_binds_when_the_container_has_room(tmp_path, hierarchy):
    root = _level(tmp_path, cap=100 * _GIB, used=22 * _GIB)
    leaf = _level(tmp_path / "workers", cap=75 * _GIB, used=20 * _GIB)
    hierarchy(root, leaf)
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 55 * _GIB


def test_a_delegated_slice_keeps_its_cap(tmp_path, hierarchy):
    """The host's root cgroup publishes neither `memory.max` nor `memory.current`."""
    root = _level(tmp_path, cap=None, used=None)
    leaf = _level(tmp_path / "ray.slice", cap=8 * _GIB, used=3 * _GIB)
    hierarchy(root, leaf)
    assert probe.cgroup_current_bytes() == 3 * _GIB
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 5 * _GIB


def test_an_outer_level_s_page_cache_is_not_usage(tmp_path, hierarchy):
    root = _level(tmp_path, cap=100 * _GIB, used=95 * _GIB, cache=60 * _GIB)
    leaf = _level(tmp_path / "workers", cap=30 * _GIB, used=10 * _GIB)
    hierarchy(root, leaf)
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 20 * _GIB


def test_the_throttle_threshold_picks_the_level_only_when_respected(tmp_path, hierarchy):
    root = _level(tmp_path, cap=40 * _GIB, used=12 * _GIB)
    leaf = _level(tmp_path / "pod", cap=50 * _GIB, used=9 * _GIB, high=20 * _GIB)
    hierarchy(root, leaf)
    with config_context(Config().replace(memory=MemoryConfig(respect_cgroup_high=True))):
        assert probe.cgroup_current_bytes() == 9 * _GIB
    probe.reset_memory_sampling()
    with config_context(Config().replace(memory=MemoryConfig(respect_cgroup_high=False))):
        assert probe.cgroup_current_bytes() == 12 * _GIB


def _add_shared_memory(directory: str, shmem: int) -> None:
    """The kernel counts tmpfs and shared memory in `file` as well as in `shmem`."""
    stat = Path(directory) / "memory.stat"
    stat.write_text(f"{stat.read_text()}shmem {shmem}\n")


def test_shared_memory_is_usage_and_not_reclaimable_cache(tmp_path, hierarchy):
    """Ray's object store is a tmpfs mapping: counted as page cache, and not droppable."""
    root = _level(tmp_path, cap=100 * _GIB, used=60 * _GIB, cache=40 * _GIB)
    _add_shared_memory(root, 30 * _GIB)
    hierarchy(root)
    assert probe.cgroup_current_bytes() == 50 * _GIB
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 50 * _GIB


def test_an_outer_level_s_shared_memory_is_usage(tmp_path, hierarchy):
    root = _level(tmp_path, cap=100 * _GIB, used=95 * _GIB, cache=60 * _GIB)
    _add_shared_memory(root, 50 * _GIB)
    leaf = _level(tmp_path / "workers", cap=30 * _GIB, used=10 * _GIB)
    hierarchy(root, leaf)
    assert probe.cap_to_cgroup_headroom(_HOST_FREE) == 15 * _GIB


def test_shared_memory_is_usage_on_cgroup_v1(monkeypatch, hierarchy):
    v1 = {"total_cache": 40 * _GIB, "total_shmem": 30 * _GIB}
    monkeypatch.setattr(
        probe, "read_cgroup_stat", lambda base, _: v1 if base.endswith("/memory") else {}
    )
    hierarchy()
    assert probe._cgroup_file_cache_bytes() == 10 * _GIB


def test_a_container_its_siblings_filled_is_pressure(tmp_path, hierarchy, monkeypatch):
    """The worker slice is nearly empty; the container around it is about to be OOM-killed."""
    root = _level(tmp_path, cap=100 * _GIB, used=98 * _GIB)
    leaf = _level(tmp_path / "workers", cap=75 * _GIB, used=20 * _GIB)
    hierarchy(root, leaf)
    monkeypatch.setattr(probe, "effective_limit_bytes", lambda: 75 * _GIB)
    assert PressureMonitor._engine_used_fraction() == pytest.approx(0.98)


def test_of_equal_limits_the_outer_cgroup_is_charged(tmp_path, hierarchy):
    """`cgroup_v2_dirs` lists the leaf before the slices around it."""
    root = _level(tmp_path, cap=None, used=None)
    outer = _level(tmp_path / "a.slice", cap=10 * _GIB, used=9 * _GIB)
    leaf = _level(tmp_path / "a.slice" / "w.scope", cap=10 * _GIB, used=2 * _GIB)
    hierarchy(root, leaf, outer)
    assert probe.cgroup_current_bytes() == 9 * _GIB
