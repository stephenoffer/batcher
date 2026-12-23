"""`parse_each` runs on one process-wide pool rather than a pool per call.

A pool per call started its threads one at a time on every read, each waiting for the GIL
while the ones before it ran, which cost a 6M-row CSV read more than parsing it did. These
pin what the shared pool must keep: the results in item order, the same threads on a second
call, a call from one of its own threads run in place instead of waiting behind itself, and
a fresh pool in a forked child, which inherits the pool object but none of its threads.
"""

from __future__ import annotations

import threading
import time

import pytest

from batcher.io import _concurrent

pytestmark = pytest.mark.unit


def _thread_after(seconds: float):
    """A parse that holds its thread briefly and reports which thread it ran on."""

    def parse(item: int) -> tuple[int, str]:
        time.sleep(seconds)
        return item, threading.current_thread().name

    return parse


def test_results_come_back_in_item_order() -> None:
    items = list(range(40))
    got = _concurrent.parse_each(items, lambda i: i * i)
    assert got == [i * i for i in items]


def test_a_second_call_reuses_the_first_calls_threads() -> None:
    first = {name for _, name in _concurrent.parse_each(range(16), _thread_after(0.01))}
    second = {name for _, name in _concurrent.parse_each(range(16), _thread_after(0.01))}
    assert len(first) > 1, "the items ran on more than one thread"
    # Names rather than idents: a thread id can be reused once its thread exits, so a pool
    # per call could hand the second call the first call's ids. A new pool's names are new.
    assert second <= first


def test_a_call_from_a_pool_thread_runs_in_place() -> None:
    """Every pool thread busy with an outer item that itself fans out: queueing the inner
    items behind the outer ones would wait forever."""
    width = _concurrent._parse_pool()._max_workers

    def outer(i: int) -> list[int]:
        return _concurrent.parse_each(range(4), lambda j: i * 10 + j)

    got: list[list[int]] = []
    # A daemon thread, so a deadlock fails this test instead of hanging it.
    runner = threading.Thread(
        target=lambda: got.extend(_concurrent.parse_each(range(width * 2), outer)), daemon=True
    )
    runner.start()
    runner.join(timeout=30)
    assert not runner.is_alive(), "a call from a pool thread waited behind itself"
    assert got == [[i * 10 + j for j in range(4)] for i in range(width * 2)]


def test_a_forked_child_gets_its_own_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    parent = _concurrent._parse_pool()
    monkeypatch.setattr(_concurrent.os, "getpid", lambda: -1)
    child = _concurrent._parse_pool()
    assert child is not parent
    assert _concurrent.parse_each(range(8), lambda i: i + 1) == list(range(1, 9))
