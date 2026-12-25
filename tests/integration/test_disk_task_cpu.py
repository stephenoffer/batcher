"""What a query reports as CPU is what its Ray tasks and actors used, once."""

from __future__ import annotations

import contextlib
import threading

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


def _loaded_model():
    class Model:  # a class, so it runs on a pool of actors that build it once
        def __call__(self, batch):
            import pyarrow.compute as pc

            for _ in range(4):
                pc.sort_indices(batch["v"])
            return batch

    return Model


_MODEL = _loaded_model()  # one object, so the second run finds the first one's pool


def _model(ds):
    return ds.map_batches(_MODEL, input_columns=["k", "v"]).select("v")


def _model_then_aggregate(ds):
    return _aggregate(ds.map_batches(_MODEL, input_columns=["k", "v"]))


def _union_of_aggregates(ds):
    # Each branch is a distributed run nested in the query's.
    return _aggregate(ds).union(_aggregate(ds.filter(col("k") < 200_000)))


def _read_worker_cpu_ms(spent: dict[int, float]) -> None:
    for process in psutil.process_iter(["pid", "cmdline"]):
        if " ".join(process.info["cmdline"] or ()).startswith("ray::"):
            with contextlib.suppress(psutil.Error):  # it exited since it was listed
                times = process.cpu_times()
                spent[process.info["pid"]] = (times.user + times.system) * 1e3


@contextlib.contextmanager
def _worker_cpu_ms():
    """Each worker process's CPU before the block, and at last sight during it.

    Polled, because a pool's actors can exit with the query that started them.
    """
    before: dict[int, float] = {}
    _read_worker_cpu_ms(before)
    after = dict(before)
    done = threading.Event()

    def poll():
        while not done.wait(0.05):
            _read_worker_cpu_ms(after)

    thread = threading.Thread(target=poll)
    thread.start()
    try:
        yield before, after
    finally:
        done.set()
        thread.join()
        _read_worker_cpu_ms(after)


@pytest.mark.parametrize(
    "shape",
    [
        _aggregate,
        _sort,
        _join,
        _window,
        _udf,
        _model,
        _model_then_aggregate,
        _union_of_aggregates,
    ],
)
def test_a_query_reports_the_cpu_its_workers_used(source, shape):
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
    try:
        with _worker_cpu_ms() as (before, after):
            assert query.collect(**how).num_rows == expected
    finally:
        unsubscribe()
    used = sum(cpu - before.get(pid, 0.0) for pid, cpu in after.items())
    warm = sum(after[pid] - cpu for pid, cpu in before.items() if pid in after)
    reported = sum(usage["cpu_ms"] for usage in usages)
    assert used > 100, "no worker process was found to compare with"
    # A worker started during the query spent CPU importing, which no task reports; the driver's
    # own merge is in the report and not in `used`.
    assert 0.8 * warm < reported < 1.25 * used
    # A pipeline starts every actor afresh, so there is no warm process to hold it to.
    assert reported > 0.2 * used
