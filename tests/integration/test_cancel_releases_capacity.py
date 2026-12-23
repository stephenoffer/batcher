"""Cancelling a query in any phase gives back everything it held.

Review action MM09. A query is cancelled cooperatively: the engine polls a flag between
morsels, operators and spill runs, and the Python loops poll it per batch. That makes a
cancel safe only if every phase it can land in unwinds what it took: the buffer pool's
reservations, the engine pool's, the admission slot, the query's registration, the spill
scratch files, and the threads it started. These cancel each phase repeatedly, at several
points, and check all six against the figures from before.

What it cannot show on one machine is a Ray worker or a Flight credit; those need a cluster
run. Nor is the time from cancel to idle published from here, since timings are taken on
the benchmark cluster rather than a laptop; the bound asserted is a generous one, there to
catch a cancel that is ignored.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.errors import QueryCancelledError
from batcher.carbonite.memory.pool import current_process_pool, engine_pool_stats
from batcher.carbonite.policies.concurrency import process_limiter
from batcher.config import Config, active_config, config_context

pytestmark = pytest.mark.integration

_N = 4_000_000
_DELAYS = (0.0, 0.01, 0.05, 0.2)


@pytest.fixture(scope="module")
def big() -> pa.Table:
    rng = np.random.default_rng(0)
    return pa.table(
        {
            "k": rng.integers(0, _N, _N),
            "v": rng.random(_N),
            "s": pa.array(["x" * 40] * _N),
        }
    )


def _held(spill_dir: Path) -> dict[str, object]:
    pool = current_process_pool()
    engine = engine_pool_stats()
    return {
        "pool_used": pool.used if pool is not None else 0,
        "engine_used": int(engine["used_bytes"]) if engine is not None else 0,
        "admitted": process_limiter(active_config()).stats()["active"],
        "running": bt.running_queries(),
        "scratch": sorted(str(p) for p in spill_dir.rglob("*") if p.is_file()),
    }


def _cancel_during(run: Callable[[], object], delay: float) -> tuple[str, float]:
    """Run `run` on a thread, cancel it `delay` seconds into execution, and say how it ended.

    Returns:
        ``(outcome, seconds from the cancel to the thread finishing)``.
    """
    outcome: list[str] = []

    def target() -> None:
        try:
            run()
            outcome.append("completed")
        except QueryCancelledError:
            outcome.append("cancelled")
        except BaseException as exc:  # reported, so an unexpected error names itself
            outcome.append(f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=target)
    thread.start()
    deadline = time.monotonic() + 30
    while thread.is_alive() and not bt.running_queries() and time.monotonic() < deadline:
        time.sleep(0.002)
    time.sleep(delay)
    cancelled_at = time.monotonic()
    for query_id in bt.running_queries():
        bt.cancel_query(query_id)
    thread.join(120)
    return (outcome[0] if outcome else "hung"), time.monotonic() - cancelled_at


def _settled(spill_dir: Path, before: dict[str, object]) -> dict[str, object]:
    """What is held once the cancelled query has had a moment to unwind."""
    deadline = time.monotonic() + 5
    now = _held(spill_dir)
    while now != before and time.monotonic() < deadline:
        time.sleep(0.05)
        now = _held(spill_dir)
    return now


_RUNS = iter(range(1_000_000))


def _fresh(big: pa.Table) -> bt.Dataset:
    """`big` behind a filter no row fails and no other run shares.

    Identical plans are answered from the engine's caches without executing, so a cancel
    would land on nothing: each run is a plan of its own.
    """
    return bt.from_arrow(big).filter(bt.col("v") > -1.0 - next(_RUNS))


def _workloads(big: pa.Table, out: Path) -> dict[str, Callable[[], object]]:
    right = bt.from_arrow(big.select(["k", "v"]).rename_columns(["k", "w"]))
    return {
        "native aggregate": lambda: _fresh(big).group_by("k").agg(c=bt.col("v").sum()).collect(),
        "native join and sort": lambda: _fresh(big).join(right, on="k").sort("v").collect(),
        "spilled aggregate": lambda: (
            _fresh(big).group_by("k").agg(c=bt.col("v").sum()).collect(spill=True)
        ),
        "spilled sort": lambda: _fresh(big).sort("v").collect(spill=True),
        "python batch function": lambda: (
            _fresh(big.slice(0, 400_000))
            .map_batches(lambda b: (time.sleep(0.02), b)[1], batch_size=2_000)
            .collect()
        ),
        "file write": lambda: _fresh(big).write.parquet(str(_destination(out))),
    }


_WRITTEN: list[Path] = []


def _destination(out: Path) -> Path:
    """A fresh write destination, remembered so a cancelled write can be checked for output."""
    _WRITTEN.append(out / f"w{next(_RUNS)}")
    return _WRITTEN[-1]


@pytest.mark.parametrize(
    "workload",
    [
        "native aggregate",
        "native join and sort",
        "spilled aggregate",
        "spilled sort",
        "python batch function",
        "file write",
    ],
)
def test_a_cancel_in_any_phase_gives_back_what_the_query_held(tmp_path, big, workload):
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    base = Config()
    # No result cache: a repeat would be served from it in microseconds, and a cancel would
    # land on nothing.
    config = base.replace(
        memory=dataclasses.replace(
            base.memory,
            max_memory_bytes=64 << 20,
            spill_dir=str(spill_dir),
            result_cache_max_bytes=0,
        )
    )
    with config_context(config):
        run = _workloads(big, tmp_path)[workload]
        run()  # once to completion, so a pool or a thread a first run builds is not a leak
        threads = threading.active_count()
        before = _held(spill_dir)
        assert before["running"] == [] and before["scratch"] == []
        outcomes = []
        for delay in _DELAYS:
            outcome, unwind_s = _cancel_during(run, delay)
            outcomes.append(outcome)
            assert outcome in ("cancelled", "completed"), outcome
            assert unwind_s < 30, f"{workload}: {unwind_s:.1f}s from cancel to idle"
            assert _settled(spill_dir, before) == before, f"{workload} after a cancel at {delay}s"
            assert threading.active_count() <= threads
            if workload == "file write" and outcome == "cancelled":
                # Nothing a reader could take for the result: no data file at the destination.
                assert not list(_WRITTEN[-1].parent.glob(f"{_WRITTEN[-1].name}*/*.parquet"))
                assert not _WRITTEN[-1].is_file()
    assert "cancelled" in outcomes, f"{workload} finished before every cancel: {outcomes}"


def test_a_write_cancelled_mid_stream_stops_there(tmp_path):
    """A streaming write never entered the relational query scope, so with no timeout set it
    had no id in `running_queries`, nothing could cancel it, and it pulled its source to
    the end."""
    produced: list[int] = []
    third = threading.Event()

    def slow() -> object:
        for i in range(200):
            produced.append(i)
            if i == 3:
                third.set()
            time.sleep(0.01)
            yield pa.record_batch({"v": pa.array([i] * 1_000, pa.int64())})

    out = tmp_path / "out"
    outcome: list[str] = []

    def write() -> None:
        try:
            bt.from_batches(slow, schema=pa.schema([("v", pa.int64())])).write.parquet(str(out))
            outcome.append("completed")
        except QueryCancelledError:
            outcome.append("cancelled")

    thread = threading.Thread(target=write)
    thread.start()
    assert third.wait(30)
    for query_id in bt.running_queries():
        bt.cancel_query(query_id)
    thread.join(60)
    assert outcome == ["cancelled"]
    assert len(produced) < 200  # it stopped pulling the source
    assert not out.is_file() and not list(tmp_path.rglob("*.parquet"))
