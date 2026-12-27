"""Which CPU measurement the learning loop believes, per execution tier.

A streaming operator's `cpu_ns` is busy time, and for a breaker that is the driving thread's
wall clock: a join and sort that kept 0.2 cores busy taught the CPU-share loop `1 / threads`
for the sort, and one that saturated the machine taught it the same. These hold the loop to the
whole execution's measured CPU there, and to nothing where the measurement is not the query's.
"""

from __future__ import annotations

import json

import pytest

from batcher.config import active_config
from batcher.core import record_exec_metrics
from batcher.kyber.cpu_shares import load_cpu_utilization
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend
from batcher.plan.feedback import oversubscribed

pytestmark = pytest.mark.unit

_MS = 1_000_000
_THREADS = 8
_HW = {
    "peak_rss_bytes": 1 << 20,
    "minor_faults": 10,
    "major_faults": 900,
    "vol_ctx_switches": 5,
    "invol_ctx_switches": 90_000,
    "io_read_bytes": 4096,
    "io_write_bytes": 8192,
}


def _op(*, span_ms: int, elapsed_ms: int = 100, cpu_ms: int = 100, **extra: int) -> dict:
    return {
        "op_id": 0,
        "kind": "sort",
        "rows_in": 10,
        "rows_out": 10,
        "elapsed_ns": elapsed_ms * _MS,
        "wall_span_ns": span_ms * _MS,
        "cpu_ns": cpu_ms * _MS,
        "threads": _THREADS,
        "peak_bytes": 64,
        "spill_bytes": 32,
        **extra,
    }


def _query(*, cores: float, wall_ms: int = 100, shared: bool = False) -> dict:
    return {"wall_ns": wall_ms * _MS, "cpu_ns": int(cores * wall_ms * _MS), "shared": shared}


def _record(op: dict, query: dict | None, hub: MetadataHub | None = None) -> dict:
    hub = hub or MetadataHub(InProcessBackend())
    doc = {"ops": [op]} if query is None else {"ops": [op], "query": query}
    record_exec_metrics(hub, json.dumps(doc), batch_size=16_384)
    return hub.op_stats_by_kind()["sort"][-1]


@pytest.mark.parametrize("cores", [0.4, 4.0, 7.6])
def test_a_streaming_breaker_learns_the_execution_s_cores(cores):
    row = _record(_op(span_ms=100), _query(cores=cores))
    assert row["cpu_utilization"] == pytest.approx(cores / _THREADS, rel=1e-6)


def test_a_materializing_operator_keeps_its_own_measurement():
    row = _record(_op(span_ms=0, cpu_ms=600), _query(cores=1.0))
    assert row["cpu_utilization"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    "query",
    [None, _query(cores=4.0, shared=True), _query(cores=4.0, wall_ms=3)],
    ids=["no whole-execution reading", "overlapped", "too short to mean anything"],
)
def test_a_streaming_operator_without_a_sound_reading_is_unmeasured(query):
    assert _record(_op(span_ms=100), query)["cpu_utilization"] == 0.0


def test_an_overlapped_execution_teaches_only_what_is_its_own():
    row = _record(_op(span_ms=0, cpu_ms=600, **_HW), _query(cores=6.0, shared=True))
    assert row["cpu_utilization"] == 0.0
    assert {name: row[name] for name in _HW} == dict.fromkeys(_HW, 0)
    assert (row["n_actual"], row["m_peak_bytes"], row["spill_bytes"]) == (10, 64, 32)
    assert row["t_op_ms"] == pytest.approx(100.0)

    alone = _record(_op(span_ms=0, cpu_ms=600, **_HW), _query(cores=6.0))
    assert {name: alone[name] for name in _HW} == _HW


def test_the_loop_tells_a_busy_sort_from_an_idle_one():
    """The point of all this: it learned 1/8 for either."""

    def learned(cores: float) -> float:
        hub = MetadataHub(InProcessBackend())
        for _ in range(active_config().optimizer.cost_calibration_min_samples):
            _record(_op(span_ms=100), _query(cores=cores), hub)
        return load_cpu_utilization(hub)["sort"]

    assert learned(7.6) == pytest.approx(0.95)
    assert learned(0.8) == pytest.approx(0.1)


def test_a_streaming_operator_s_contention_is_the_execution_s():
    """Its own counters are zero by design, so a preempted run read as a quiet machine.

    The CPU-share loop shrinks a reservation on low utilization unless the machine was
    contended, and on the default executor nothing could say that it was.
    """
    hub = MetadataHub(InProcessBackend())
    query = {**_query(cores=0.8), **_HW}
    for _ in range(active_config().optimizer.cost_calibration_min_samples):
        row = _record(_op(span_ms=100, elapsed_ms=5), query, hub)
    assert (row["invol_ctx_switches"], row["major_faults"]) == (90_000, 900)
    assert row["hw_window_ms"] == pytest.approx(100.0)  # what the counts were taken over
    assert oversubscribed(hub.op_stats_by_kind()["sort"])
    assert "sort" not in load_cpu_utilization(hub)
