"""A cancelled shuffle stage stops starting work, drains what is running, and raises.

The shuffle barriers (`carbonite.resilience.gather_with_backups`, `gather_in_windows`) never
asked whether their query had been cancelled, and the reduce window waited in a bare
`ray.get`, so `cancel_query` on a distributed aggregate or join ran every remaining partition
to the end. They now ask on each wake. On a cancel they cancel what has not started and wait,
bounded, for the Flight-worker calls already running (which cannot be interrupted mid-call),
so the caller's bucket cleanup never races a call still writing, and then raise.
"""

from __future__ import annotations

import pytest

ray = pytest.importorskip("ray", reason="the shuffle barriers live behind the optional ray extra")

from batcher._internal.errors import QueryCancelledError  # noqa: E402
from batcher.carbonite.resilience import gather_with_backups as carbonite_gather  # noqa: E402
from batcher.core.runtime import cancel_query, query_scope  # noqa: E402
from batcher.dist.executors.ray_runtime import gather_in_windows, gather_with_backups  # noqa: E402
from batcher.dist.executors.ray_runtime import reduce as reduce_mod  # noqa: E402

pytestmark = pytest.mark.unit


class _Cluster:
    """Ray's wait/get/cancel over refs that never finish unless told to, counting wakes."""

    def __init__(self, finish: bool) -> None:
        self.finish = finish
        self.waits = 0
        self.cancelled: list[object] = []
        self.drained: list[list[object]] = []
        self.on_wait = None

    def wait(self, refs, num_returns=1, timeout=None):
        refs = list(refs)
        if self.cancelled and refs and set(refs) <= set(self.cancelled):
            self.drained.append(refs)  # the bounded drain after a cancel
            return refs, []
        self.waits += 1
        if self.on_wait is not None:
            self.on_wait()
        if self.finish:
            return refs[:num_returns], refs[num_returns:]
        return [], refs

    def get(self, ref):
        return [self.get(r) for r in ref] if isinstance(ref, list) else ref

    def cancel(self, ref):
        self.cancelled.append(ref)


@pytest.fixture
def cluster(monkeypatch):
    def install(finish: bool) -> _Cluster:
        fake = _Cluster(finish)
        for name in ("wait", "get", "cancel"):
            monkeypatch.setattr(ray, name, getattr(fake, name))
        monkeypatch.setattr(reduce_mod, "_reduce_window", lambda workers: 2)
        return fake

    return install


def _cancel_on_second_wake(fake: _Cluster, query_id: str) -> None:
    fake.on_wait = lambda: fake.waits == 2 and cancel_query(query_id)


def test_the_barriers_gather_normally_when_nothing_is_cancelled(cluster):
    """The control: the same stand-in, uncancelled, completes on every barrier."""
    cluster(finish=True)
    with query_scope():
        assert carbonite_gather(["a", "b"], lambda i: "x") == ["a", "b"]
        assert gather_with_backups(["a", "b"], lambda i: "x") == ["a", "b"]
        assert gather_in_windows(lambda i: f"r{i}", [0, 1], 1) == ["r0", "r1"]  # fast path
        assert gather_in_windows(lambda i: f"r{i}", [0, 1, 2], 1) == ["r0", "r1", "r2"]


def test_carbonite_barrier_abandons_on_its_probe(cluster):
    fake = cluster(finish=False)
    probe_calls = []

    def cancelled() -> None:
        probe_calls.append(1)
        if len(probe_calls) == 2:
            raise QueryCancelledError("cancelled")

    with pytest.raises(QueryCancelledError):
        carbonite_gather(["a", "b"], lambda i: "x", cancelled=cancelled)
    assert sorted(fake.cancelled) == ["a", "b"]
    assert fake.drained == [["a", "b"]], "the running calls were not drained before raising"


def test_the_dist_barrier_reads_the_querys_cancellation(cluster):
    fake = cluster(finish=False)
    with query_scope() as query_id:
        _cancel_on_second_wake(fake, query_id)
        with pytest.raises(QueryCancelledError):
            gather_with_backups(["a", "b"], lambda i: "x", stage="aggregate")
    assert sorted(fake.cancelled) == ["a", "b"]


@pytest.mark.parametrize("items", [[0, 1], [0, 1, 2]], ids=["one-window", "sliding"])
def test_a_reduce_window_stops_on_a_cancel(cluster, items):
    fake = cluster(finish=False)
    with query_scope() as query_id:
        _cancel_on_second_wake(fake, query_id)
        with pytest.raises(QueryCancelledError):
            gather_in_windows(lambda i: f"r{i}", items, 1)
    assert sorted(fake.cancelled) == ["r0", "r1"]  # what was launched; the rest never starts
    assert fake.waits <= 3, "the window kept waiting after the cancel"
