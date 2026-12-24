"""Queries that overlap in one process report, between them, the CPU the process used.

The operating system counts CPU per process, so each of several concurrent queries used to
claim all of it: four at once reported 53.6 CPU-seconds where the process had burned 20.7.
"""

from __future__ import annotations

import threading
import time

import pytest

import batcher as bt
from batcher import col
from batcher._internal import events

pytestmark = pytest.mark.integration


@pytest.fixture
def usages():
    seen: list[dict] = []

    def record(event) -> None:
        if event.kind == events.QUERY_END and event.fields.get("usage"):
            seen.append(event.fields["usage"])

    unsubscribe = events.subscribe(record)
    yield seen
    unsubscribe()


def test_overlapping_queries_do_not_each_claim_the_whole_process(usages):
    table = bt.range(3_000_000).select(a=col("value"), b=col("value") * 2).collect()
    ds = bt.from_arrow(table)
    start = threading.Barrier(4)

    def query() -> None:
        start.wait()
        for _ in range(3):
            ds.group_by(k=col("a") % 50_000).agg(s=(col("b") * col("b")).sum()).collect(
                distributed=False
            )

    threads = [threading.Thread(target=query) for _ in range(4)]
    usages.clear()
    before = time.process_time()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    used_ms = (time.process_time() - before) * 1e3

    assert len(usages) == 12
    reported_ms = sum(usage["cpu_ms"] for usage in usages)
    # Planning and result handling fall outside the engine's window, so less than the whole
    # process is right; more than it is CPU counted twice.
    assert 0 < reported_ms <= used_ms * 1.05
