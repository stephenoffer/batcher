"""What a distributed query reports as CPU is what its Flight workers used, and only once.

A worker's metered sub-plans report themselves and the rest of its work is added when the stage
is drained. Two queries on one fleet used to count the overlap twice, because the two halves
split it differently, and a distributed top-N reported no worker CPU at all.
"""

from __future__ import annotations

import threading

import numpy as np
import psutil
import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher._internal import events

ray = pytest.importorskip("ray", reason="distributed path requires ray")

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


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    root = tmp_path_factory.mktemp("worker_cpu")
    rows = bt.range(4_000_000).select(k=col("value") % 50_000, v=(col("value") * 7919) % 1_000_003)
    for part in range(4):
        rows.write.parquet(str(root / f"part-{part}.parquet"))
    return str(root / "*.parquet")


def _worker_cpu_ms() -> float:
    """CPU used so far by the Flight worker processes on this machine."""
    total = 0.0
    for process in psutil.process_iter(["cmdline"]):
        if "_FlightWorker" in " ".join(process.info["cmdline"] or ()):
            times = process.cpu_times()
            total += (times.user + times.system) * 1e3
    return total


def test_a_distributed_top_n_reports_its_workers_cpu(usages):
    # In memory, so the rows reach workers on other nodes, which cannot read this one's files.
    values = np.arange(8_000_000)
    ds = bt.from_arrow(pa.table({"k": values, "v": (values * 7919) % 1_000_003}))
    ds.sort("v", descending=True).limit(5).collect(
        distributed=True, num_workers=2, transport="flight"
    )
    # The driver only merges ten rows, so all but a sliver of this was used on the workers.
    assert usages[-1]["cpu_ms"] > 20


def test_concurrent_queries_do_not_count_a_workers_cpu_twice(table, usages):
    if any(node["NodeManagerAddress"] != ray.util.get_node_ip_address() for node in _nodes()):
        pytest.skip("reads worker processes on this machine, and the fleet spans several")
    ds = bt.read.parquet(table)
    heavy = ds.group_by("k").agg(s=col("v").sum(), d=col("v").count_distinct())
    light = ds.filter(col("k") < 5).group_by("k").agg(n=col("v").count())
    heavy.collect(distributed=True, num_workers=2, transport="flight")  # the fleet is up and warm
    assert _worker_cpu_ms() > 0, "no Flight worker process was found to compare with"
    usages.clear()
    before = _worker_cpu_ms()
    threads = [
        threading.Thread(
            target=query.collect,
            kwargs={"distributed": True, "num_workers": 2, "transport": "flight"},
        )
        for query in (heavy, light, light)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    used = _worker_cpu_ms() - before
    assert len(usages) == 3
    # Within 1% when every CPU-second is counted once; counting the overlap twice read 9-15% over.
    assert 0.8 * used < sum(u["cpu_ms"] for u in usages) < 1.05 * used


def _nodes() -> list[dict]:
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False)
    return [node for node in ray.nodes() if node["Alive"]]
