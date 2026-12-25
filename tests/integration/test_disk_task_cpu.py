"""What a query reports as CPU is what its Ray tasks and actors used, once."""

from __future__ import annotations

import contextlib
import threading

import psutil
import pytest

import batcher as bt
from batcher import col
from batcher._internal import events
from batcher.api.terminal.event_log import flush_event_log

ray = pytest.importorskip("ray", reason="distributed path requires ray")

pytestmark = pytest.mark.integration

_ROUNDS = 3
_ON_DISK = {"distributed": True, "num_workers": 2, "transport": "disk"}


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("task_cpu")
    rows = bt.range(3_000_000).select(k=col("value") % 300_000, v=(col("value") * 7919) % 1_000_003)
    for part in range(4):
        rows.write.parquet(str(root / f"part-{part}.parquet"))
    return bt.read.parquet(str(root / "*.parquet"))


def _scan(ds):
    return ds.filter(col("v") > 10)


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
        started = ""  # where each process notes the CPU it had used when it built its model

        def __init__(self):
            import os
            import time

            with (
                contextlib.suppress(FileExistsError),
                open(f"{self.started}/{os.getpid()}", "x") as f,
            ):
                f.write(str(time.process_time() * 1e3))

        def __call__(self, batch):
            import pyarrow.compute as pc

            for _ in range(4):
                pc.sort_indices(batch["v"])
            return batch

    return Model


_MODEL = _loaded_model()  # one object, so the second run finds the first one's pool


@pytest.fixture(scope="module", autouse=True)
def started(tmp_path_factory):
    """The CPU milliseconds each actor's process used before its account opened, by pid."""
    root = tmp_path_factory.mktemp("started")
    _MODEL.started = str(root)
    return lambda: {int(note.name): float(note.read_text()) for note in root.iterdir()}


def _model(ds):
    return ds.map_batches(_MODEL, input_columns=["k", "v"]).select("v")


def _model_then_aggregate(ds):
    return _aggregate(ds.map_batches(_MODEL, input_columns=["k", "v"]))


def _union_of_aggregates(ds):
    # Each branch is a distributed run nested in the query's.
    return _aggregate(ds).union(_aggregate(ds.filter(col("k") < 200_000)))


def _read_worker_cpu_ms(spent: dict[int, float]) -> None:
    for process in psutil.process_iter():
        # It exited since it was listed, which macOS can also report as a `SystemError`.
        with contextlib.suppress(psutil.Error, SystemError):
            title = " ".join(process.cmdline())
            if title.startswith("ray::") and "Agent" not in title:  # Ray's agents are its own
                times = process.cpu_times()
                spent[process.pid] = (times.user + times.system) * 1e3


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
def test_a_query_reports_the_cpu_its_workers_used(source, started, shape):
    query = shape(source)
    _check(lambda: query.collect(**_ON_DISK).num_rows, started, pooled=shape is _model)


@pytest.mark.parametrize("shape", [_scan, _aggregate, _model, _union_of_aggregates])
def test_a_write_reports_the_cpu_its_workers_used(source, started, shape, tmp_path):
    query, target = shape(source), str(tmp_path / "out")

    def write() -> int:
        return query.write.parquet(target, distributed=True, num_workers=2).total_rows

    _check(write, started, pooled=shape is _model)


def _check(run, started, *, pooled: bool) -> None:
    """Hold what `run` reports to what the worker processes used."""
    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, log_to_driver=False)
    if sum(bool(node["Alive"]) for node in ray.nodes()) > 1:
        pytest.skip("reads worker processes on this machine, and the cluster spans several")
    expected = run()
    for _ in range(_ROUNDS):
        before, after, reported = _one_run(run, expected)
        used = sum(cpu - before.get(pid, 0.0) for pid, cpu in after.items())
        assert used > 100, "no worker process was found to compare with"
        # The driver's own merge is in the report and not in `used`.
        assert reported < 1.25 * used
        # A pipeline starts every actor afresh: those are held to what they used once started.
        fresh = {pid: cpu for pid, cpu in started().items() if pid in after and pid not in before}
        assert reported > 0.9 * sum(after[pid] - cpu for pid, cpu in fresh.items())
        assert fresh or not pooled, "no actor noted its start-up to compare with"
        # The rest were there before, but one that has yet to run a task spends CPU importing
        # Batcher in its first, which no task reports. So only one round has to be free of that.
        warm = sum(after[pid] - cpu for pid, cpu in before.items() if pid in after)
        if reported > 0.8 * warm:
            return
    pytest.fail(f"reported {reported:.0f} ms of the {warm:.0f} ms its running workers used")


def _one_run(run, expected: int) -> tuple[dict, dict, float]:
    """Each worker's CPU before and after one `run`, and the CPU it reported."""
    flush_event_log()  # or the previous run's end event can arrive after the subscription
    usages: list[dict] = []
    unsubscribe = events.subscribe(
        lambda e: usages.append(e.fields["usage"]) if e.kind == events.QUERY_END else None
    )
    try:
        with _worker_cpu_ms() as (before, after):
            assert run() == expected
    finally:
        unsubscribe()
    assert len(usages) == 1
    return before, after, usages[0]["cpu_ms"]
