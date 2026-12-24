"""What a query over the disk shuffle reports as CPU is what its Ray tasks used, once."""

from __future__ import annotations

import psutil
import pytest

import batcher as bt
from batcher import col
from batcher._internal import events

ray = pytest.importorskip("ray", reason="distributed path requires ray")

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("task_cpu")
    rows = bt.range(3_000_000).select(k=col("value") % 300_000, v=(col("value") * 7919) % 1_000_003)
    for part in range(4):
        rows.write.parquet(str(root / f"part-{part}.parquet"))
    return bt.read.parquet(str(root / "*.parquet"))


def _aggregate(ds):
    return ds.group_by("k").agg(s=col("v").sum())


def _sort(ds):
    return ds.sort("v", "k")


def _join(ds):
    # Over a union, which the co-partitioned join declines, so both sides are shuffled.
    return ds.union(ds).join(_aggregate(ds), on="k").group_by("v").agg(n=col("s").count())


def _window(ds):
    return ds.select("k", n=col("v").sum().over(partition_by="k"))


def _udf(ds):
    def busy(batch):  # local, so it is sent to the workers by value
        import pyarrow.compute as pc

        for _ in range(4):
            pc.sort_indices(batch["v"])
        return batch

    return ds.map_batches(busy, input_columns=["k", "v"]).select("v")


def _union_of_aggregates(ds):
    # Each branch is a distributed run nested in the query's.
    return _aggregate(ds).union(_aggregate(ds.filter(col("k") < 200_000)))


def _worker_cpu_ms() -> dict[int, float]:
    spent = {}
    for process in psutil.process_iter(["pid", "cmdline"]):
        if " ".join(process.info["cmdline"] or ()).startswith("ray::"):
            times = process.cpu_times()
            spent[process.info["pid"]] = (times.user + times.system) * 1e3
    return spent


@pytest.mark.parametrize("shape", [_aggregate, _sort, _join, _window, _udf, _union_of_aggregates])
def test_the_disk_routes_report_their_tasks_cpu(source, shape):
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False)
    if sum(bool(node["Alive"]) for node in ray.nodes()) > 1:
        pytest.skip("reads worker processes on this machine, and the cluster spans several")
    query = shape(source)
    how = {"distributed": True, "num_workers": 2, "transport": "disk"}
    expected = query.collect(**how).num_rows  # the workers are up and warm
    usages: list[dict] = []
    unsubscribe = events.subscribe(
        lambda e: usages.append(e.fields["usage"]) if e.kind == events.QUERY_END else None
    )
    before = _worker_cpu_ms()
    try:
        assert query.collect(**how).num_rows == expected
    finally:
        unsubscribe()
    after = _worker_cpu_ms()
    used = sum(cpu - before.get(pid, 0.0) for pid, cpu in after.items())
    warm = sum(after[pid] - cpu for pid, cpu in before.items() if pid in after)
    reported = sum(usage["cpu_ms"] for usage in usages)
    assert warm > 100, "no task process was found to compare with"
    # A worker started during the query spent CPU importing, which no task reports; the driver's
    # own merge is in the report and not in `used`.
    assert 0.8 * warm < reported < 1.25 * used
