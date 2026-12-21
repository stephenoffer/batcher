"""Every terminal route takes one execution slot, under a limit, and none takes two (A5).

`execution.max_concurrent_queries` is a hard cap on queries executing at once. The slot was
taken by `run_relational` and the `map_batches` executor, so a query answered by any route
that does not reach them ran with every slot taken: the streaming `limit`, an explicit
`spill=True` and the opt-in fast path all did. The slot is now taken once, where the terminal
op starts, and the admissions inside it nest rather than counting again.

Each route is forced with the only slot free, with it held by another thread, and with no
limit at all. The GPU route proper is not reachable on a host without a device; a `backend="gpu"`
request is covered as far as it goes here, which is the CPU engine it falls back to.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import threading
from collections.abc import Callable

import pytest

import batcher as bt
from batcher.carbonite.policies import concurrency
from batcher.carbonite.policies.concurrency import AdmissionTimeout
from batcher.config import active_config, config_context

pytestmark = pytest.mark.integration

terminal = importlib.import_module("batcher.api.terminal.core")


def _agg() -> bt.Dataset:
    return bt.from_pydict({"k": [1, 2, 1], "v": [1, 2, 3]}).group_by("k").agg(s=bt.col("v").sum())


def _join() -> bt.Dataset:
    left = bt.from_pydict({"k": [1, 2, 3], "v": [1, 2, 3]})
    return left.join(bt.from_pydict({"k": [1, 2], "w": [5, 6]}), on="k")


def _small() -> bt.Dataset:
    return bt.from_pydict({"x": [1, 2, 3]}).filter(bt.col("x") > 1)


def _prepared():
    ds = _small()
    ds.collect(distributed=False)  # the first run prepares; the second is answered
    return ds.collect(distributed=False)


#: route -> (fast path on, the run, the shortcut it must take, or None for the executor)
ROUTES: dict[str, tuple[bool, Callable[[], object], str | None]] = {
    "relational": (False, lambda: _agg().collect(distributed=False), None),
    "streaming_limit": (
        False,
        lambda: bt.from_pydict({"x": list(range(10))}).limit(2).collect(distributed=False),
        "streaming_limit",
    ),
    "staged": (False, lambda: _join().collect(distributed=False, adaptive=True), None),
    "explicit_spill": (False, lambda: _agg().collect(distributed=False, spill=True), None),
    "fast_path": (True, lambda: _small().collect(distributed=False), "fast_path"),
    "prepared": (True, _prepared, "prepared"),
    "map": (False, lambda: bt.from_pydict({"x": [1]}).map_batches(lambda b: b).collect(), None),
    "gpu_requested": (False, lambda: _agg().collect(distributed=False, backend="gpu"), None),
}


def _config(slots: int, fast_path: bool):
    cfg = active_config()
    return cfg.replace(
        execution=dataclasses.replace(
            cfg.execution,
            max_concurrent_queries=slots,
            admission_timeout_s=0.3,
            fast_path=fast_path,
        )
    )


@pytest.fixture
def taken(monkeypatch):
    """Record, per acquire, whether it took a slot (depth 0) or nested inside one."""
    depths: list[int] = []
    acquire = concurrency.ConcurrencyLimiter.acquire

    def spied(self, timeout=0.0):
        depths.append(getattr(self._depth, "value", 0))
        return acquire(self, timeout)

    monkeypatch.setattr(concurrency.ConcurrencyLimiter, "acquire", spied)
    return depths


@pytest.fixture
def shortcuts(monkeypatch):
    seen: list[str] = []
    report = terminal._shortcut

    def spied(plan, route, rows, started):
        seen.append(route)
        return report(plan, route, rows, started)

    monkeypatch.setattr(terminal, "_shortcut", spied)
    return seen


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_route_takes_exactly_one_slot(route, taken, shortcuts):
    fast_path, run, shortcut = ROUTES[route]
    with config_context(_config(1, fast_path)):
        run()
    if shortcut is not None:
        assert shortcut in shortcuts, f"{route} was answered by {shortcuts or 'the executor'}"
    slots = [d for d in taken if d == 0]
    if route == "prepared":
        slots = slots[1:]  # the first, preparing run took its own
    assert len(slots) == 1, f"{route} took {len(slots)} slots ({taken})"


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_no_route_runs_while_the_only_slot_is_held(route):
    fast_path, run, _shortcut = ROUTES[route]
    with config_context(_config(1, fast_path)):
        if route == "prepared":
            ds = _small()
            ds.collect(distributed=False)  # prepared while the slot is free
            run = functools.partial(ds.collect, distributed=False)  # the answer alone
        limiter = concurrency.process_limiter(active_config())
        holding, done = threading.Event(), threading.Event()

        def hold() -> None:
            limiter.acquire()
            holding.set()
            done.wait()
            limiter.release()

        holder = threading.Thread(target=hold)
        holder.start()
        holding.wait()
        try:
            with pytest.raises(AdmissionTimeout):
                run()
        finally:
            done.set()
            holder.join()


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_without_a_limit_every_route_runs(route, taken):
    fast_path, run, _shortcut = ROUTES[route]
    with config_context(_config(0, fast_path)):
        run()
