"""The audit's reproduced findings whose fixes have not landed, held as strict contracts (V2).

The adaptive-execution audit reproduced fifteen defects. Ten are fixed, each with a test that
failed before its fix. These are the other five, written from the audit's reproductions. Each
contract is `xfail(strict=True)` naming the item that owns it, so it fails the suite the moment
the behaviour changes, and the change has to remove the marker on purpose. Each has a plain
control beside it, so a broken setup fails loudly instead of hiding inside an expected failure.

- M3: a known 1 GiB source plus an unknown one projected 0 bytes, in either order.
- M4: the warm partition seed counted rows only, so a byte-floored 16 became 4.
- G4: a one-board run's learned device rate fell as idle boards became visible.
- F2: another thread's memo miss suppressed a warm one-shot sample.
- M6: a small relational sort built more than one pressure monitor (two in the audit).
"""

from __future__ import annotations

import importlib
import threading

import pyarrow as pa
import pytest

import batcher as bt
from batcher.config import option_context
from batcher.kyber.signature import plan_signature
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hub import MetadataHub

pytestmark = pytest.mark.unit


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


# --- M3 -------------------------------------------------------------------------------------
class _Known:
    """A source declaring 2**27 int64 rows: 1 GiB of projected input."""

    def schema(self) -> pa.Schema:
        return pa.schema([("x", pa.int64())])

    def row_count(self) -> int:
        return 1 << 27


class _Unknown:
    """A source that can describe its columns and nothing about its size."""

    def schema(self) -> pa.Schema:
        return pa.schema([("y", pa.int64())])

    def statistics(self):
        return None


def _projected(sources) -> int:
    from batcher.api.orchestration.sizing import projected_input_bytes

    return projected_input_bytes(sources, {})


def test_m3_control_the_known_source_alone_projects_its_bytes():
    assert _projected([_Known()]) >= 1 << 30


@pytest.mark.xfail(strict=True, reason="M3: an unknown source zeroes the known input's bytes")
@pytest.mark.parametrize("order", ["known_first", "unknown_first"])
def test_m3_an_unknown_input_keeps_the_known_1_gib(order):
    pair = [_Known(), _Unknown()]
    sources = pair if order == "known_first" else pair[::-1]
    assert _projected(sources) >= 1 << 30


# --- M4 -------------------------------------------------------------------------------------
def _partitions_cold_and_warm() -> tuple[int, int]:
    """Auto partitions for 8,192 rows of two int64 columns, before and after learning them."""
    from batcher.api.orchestration import auto_num_partitions
    from batcher.kyber.learned_tuning.priors import record_partition_rows

    table = pa.table({"a": pa.array(range(8192), pa.int64()), "b": pa.array(range(8192))})
    ds = bt.from_arrow(table).sort("a")
    hub = _hub()
    with (
        option_context("optimizer.target_rows_per_task", 2048),
        option_context("optimizer.target_bytes_per_task", 8192),
    ):
        cold = auto_num_partitions(ds._plan, ds._sources, hub)
        record_partition_rows(hub, plan_signature(ds._plan), 8192)
        warm = auto_num_partitions(ds._plan, ds._sources, hub)
    return cold, warm


def test_m4_control_the_cold_count_holds_the_byte_floor():
    cold, _warm = _partitions_cold_and_warm()
    assert cold == 16  # 8,192 rows x 16 bytes over an 8 KiB target, above the row-derived 4


@pytest.mark.xfail(strict=True, reason="M4: the warm seed counts rows only and drops the floor")
def test_m4_the_warm_count_keeps_the_byte_floor():
    cold, warm = _partitions_cold_and_warm()
    assert warm >= cold


# --- G4 -------------------------------------------------------------------------------------
def _learned_rate(monkeypatch, visible: int) -> float:
    """The device rate learned from 1,000-row, 100 ms runs with `visible` boards in view.

    The same run is recorded as many times as the reader needs before it answers at all.
    """
    from batcher.kyber.gpu.adaptive import _MIN_TP_SAMPLES, learned_device_throughput

    route = importlib.import_module("batcher.api.terminal.gpu_backend.route")
    monkeypatch.setattr(route, "_agg_input_rows", lambda plan, sources, fallback: 1000)
    monkeypatch.setattr(route, "_cluster_gpu_count", lambda: visible)
    monkeypatch.setattr(
        "batcher.dist.executors.ray_runtime.accelerators.cluster_accelerator_type",
        lambda: "NVIDIA_A10G",
    )
    hub = _hub()
    plan = bt.from_pydict({"k": [1], "v": [1]}).group_by("k").agg(s=bt.col("v").sum())._plan
    for _ in range(_MIN_TP_SAMPLES):
        route._record_gpu_timing(hub, plan, [], est_rows=1000, wall_ms=100.0)
    return learned_device_throughput(hub, "NVIDIA_A10G")


def test_g4_control_one_visible_board_learns_10000_rows_per_second(monkeypatch):
    assert _learned_rate(monkeypatch, 1) == pytest.approx(10_000)


@pytest.mark.xfail(strict=True, reason="G4: the rate is divided by visible, not working, boards")
@pytest.mark.parametrize("visible", [4, 8])
def test_g4_a_one_board_run_keeps_its_rate_as_idle_boards_appear(monkeypatch, visible):
    assert _learned_rate(monkeypatch, visible) == pytest.approx(10_000)


# --- F2 -------------------------------------------------------------------------------------
def _recorded_one_shot(monkeypatch, miss) -> bool:
    """Whether a warm one-shot sample is recorded after `miss` runs; `miss` may be None."""
    from batcher.api.adaptive.gating import record_adaptive_route
    from batcher.kyber import plan_cache

    calls: list[str] = []
    monkeypatch.setattr(
        "batcher.kyber.learned_tuning.record_adaptive_route",
        lambda hub, sig, route, wall_ms: calls.append(route),
    )
    plan = bt.from_pydict({"x": [1]}).sort("x")._plan
    before = plan_cache.misses()
    if miss is not None:
        miss(plan_cache)
    record_adaptive_route(_hub(), plan, staged=False, wall_ms=10.0, misses_before=before)
    return calls == ["one_shot"]


def test_f2_control_a_warm_sample_alone_is_recorded(monkeypatch):
    assert _recorded_one_shot(monkeypatch, None)


def test_f2_control_a_genuine_self_miss_stays_a_cold_sample(monkeypatch):
    assert not _recorded_one_shot(monkeypatch, lambda cache: cache.lookup("f2-own-miss"))


@pytest.mark.xfail(strict=True, reason="F2: memo misses are counted per process, not per query")
def test_f2_another_threads_miss_does_not_suppress_the_sample(monkeypatch):
    def elsewhere(cache):
        thread = threading.Thread(target=cache.lookup, args=("f2-unrelated-miss",))
        thread.start()
        thread.join()

    assert _recorded_one_shot(monkeypatch, elsewhere)


# --- M6 -------------------------------------------------------------------------------------
def _monitors_built_by(monkeypatch, query) -> int:
    from batcher.carbonite.memory.pressure import PressureMonitor

    built: list[int] = []
    init = PressureMonitor.__init__

    def counted(self, *args, **kwargs):
        built.append(1)
        init(self, *args, **kwargs)

    monkeypatch.setattr(PressureMonitor, "__init__", counted)
    query()
    return len(built)


def test_m6_control_a_small_sort_builds_a_pressure_monitor(monkeypatch):
    sort = bt.from_pydict({"x": [3, 1, 2]}).sort("x")
    assert _monitors_built_by(monkeypatch, lambda: sort.collect(distributed=False)) >= 1


@pytest.mark.xfail(strict=True, reason="M6: a single-node run builds several pressure monitors")
def test_m6_a_small_sort_builds_one_pressure_monitor(monkeypatch):
    sort = bt.from_pydict({"x": [3, 1, 2]}).sort("x")
    assert _monitors_built_by(monkeypatch, lambda: sort.collect(distributed=False)) == 1
