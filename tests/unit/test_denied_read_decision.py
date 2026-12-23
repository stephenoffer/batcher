"""A read the memory pool cannot fit is a decision, charged, never an uncharged full read.

Review action MM03. Reading a spilled bucket back reserved its size against the process pool,
and a refused reservation was simply ignored: the read went ahead with nothing charged, so
the next reservation sized itself against memory this one was already using. Now a refused
read waits briefly for capacity when its size could fit, and otherwise takes the one
over-budget slot, charged past the limit, so at most one such read runs at a time. A second
reader that finds the slot taken waits for capacity or the slot and, past its deadline,
fails with `MemoryBudgetExceededError` saying why. A machine already short is refused.
"""

from __future__ import annotations

import threading
import time

import pytest

from batcher._internal.errors import MemoryBudgetExceededError
from batcher.carbonite.memory.pool import BufferPool

pytestmark = pytest.mark.unit


def test_a_read_that_fits_is_granted_and_charged():
    pool = BufferPool(1000)
    with pool.admit(400, wait_s=1) as decision:
        assert (decision, pool.used) == ("granted", 400)
    assert pool.used == 0


def test_a_tiny_cap_is_an_explicit_charged_decision_not_an_uncharged_read():
    pool = BufferPool(100)
    with pool.admit(1000, wait_s=1) as decision:
        assert decision == "emergency"
        assert pool.used == 1000  # charged past the limit, so every other reader sees it
    assert pool.used == 0
    assert pool.stats()["over_budget_reads"] == 1


def test_a_read_that_could_fit_waits_for_capacity_rather_than_going_over():
    pool = BufferPool(1000)
    decisions: list[str] = []
    with pool.admit(700, wait_s=5):
        waiter = threading.Thread(
            target=lambda: decisions.append(_admit_and_report(pool, 600)), daemon=True
        )
        waiter.start()
        time.sleep(0.2)
        assert waiter.is_alive()  # it waits; it neither runs uncharged nor goes over budget
    waiter.join(5)
    assert decisions == ["granted"]


def _admit_and_report(pool: BufferPool, n: int) -> str:
    with pool.admit(n, wait_s=5) as decision:
        return decision


def test_two_over_budget_readers_take_turns_and_both_finish():
    pool = BufferPool(100)
    spans: list[tuple[str, float, float]] = []

    def reader(name: str) -> None:
        with pool.admit(500, wait_s=10) as decision:
            start = time.monotonic()
            assert decision == "emergency"
            assert pool.used == 500  # one over-budget read at a time
            time.sleep(0.2)
            spans.append((name, start, time.monotonic()))

    threads = [threading.Thread(target=reader, args=(n,)) for n in "ab"]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(spans) == 2
    (_, _, first_end), (_, second_start, _) = sorted(spans, key=lambda s: s[1])
    assert second_start >= first_end  # the second began after the first had finished
    assert pool.used == 0


def test_a_reader_kept_from_the_slot_past_its_deadline_fails_with_a_reason():
    pool = BufferPool(100)
    holding = threading.Event()
    release = threading.Event()

    def holder() -> None:
        with pool.admit(500, wait_s=1):
            holding.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    holding.wait(5)
    try:
        with (
            pytest.raises(MemoryBudgetExceededError, match="another read is already over"),
            pool.admit(300, wait_s=0.3),
        ):
            pass
    finally:
        release.set()
        t.join(5)
    assert pool.used == 0


def test_a_thread_already_holding_a_read_does_not_wait_on_itself():
    pool = BufferPool(1000)
    with pool.admit(800, wait_s=1):
        start = time.monotonic()
        with pool.admit(500, wait_s=30) as decision:
            assert decision == "emergency"
        assert time.monotonic() - start < 1.0  # no wait for memory only this thread holds
    assert pool.used == 0


def test_a_machine_already_short_is_refused_rather_than_forced():
    pool = BufferPool(100)

    class _Short:
        limit, used, available = 100, 0, 100

        def try_reserve(self, n):
            return False

        def force_reserve(self, n):
            return False

    pool._pool = _Short()
    with pytest.raises(MemoryBudgetExceededError, match="machine"), pool.admit(500, wait_s=1):
        pass
