"""A cancelled map or inference stage stops, rather than running every partition to the end.

`gather_map_results` is the barrier every map, UDF and write stage waits in. It woke every
5 s only to report a stall and never asked whether its query had been cancelled, so
`cancel_query` on a distributed map stage was recorded and ignored until the last partition
landed. It now asks at least twice a second, and on a cancel it cancels its in-flight tasks
(stateless, so nothing is lost a rerun would not recompute) and raises.
"""

from __future__ import annotations

import pytest

ray = pytest.importorskip("ray", reason="the map barrier lives behind the optional ray extra")

from batcher._internal.errors import QueryCancelledError  # noqa: E402
from batcher.core.runtime import cancel_query, query_scope  # noqa: E402
from batcher.dist.executors.ray_runtime.policies import _barrier  # noqa: E402

pytestmark = pytest.mark.unit


class _Cluster:
    """A stand-in for the three Ray calls the barrier makes, counting its wakes."""

    def __init__(self, finish_after: int | None) -> None:
        self.finish_after = finish_after
        self.waits = 0
        self.cancelled: list[object] = []
        self.on_wait = None

    def wait(self, refs, num_returns=1, timeout=None):
        self.waits += 1
        if self.on_wait is not None:
            self.on_wait()
        if self.finish_after is not None and self.waits >= self.finish_after:
            return [refs[0]], list(refs[1:])
        return [], list(refs)

    def get(self, ref):
        return ref

    def cancel(self, ref):
        self.cancelled.append(ref)


@pytest.fixture
def cluster(monkeypatch):
    def install(finish_after: int | None) -> _Cluster:
        fake = _Cluster(finish_after)
        for name in ("wait", "get", "cancel"):
            monkeypatch.setattr(ray, name, getattr(fake, name))
        return fake

    return install


def test_a_stage_that_is_not_cancelled_gathers_every_partition(cluster):
    """The control: the same stand-in, uncancelled, completes."""
    cluster(finish_after=1)
    with query_scope():
        got = _barrier.gather_map_results(lambda idx: f"part-{idx}", 3, stage="map")
    assert got == ["part-0", "part-1", "part-2"]


def test_a_cancelled_stage_cancels_its_tasks_and_raises(cluster):
    fake = cluster(finish_after=None)  # no partition ever lands
    with query_scope() as query_id:
        fake.on_wait = lambda: fake.waits == 2 and cancel_query(query_id)
        with pytest.raises(QueryCancelledError):
            _barrier.gather_map_results(lambda idx: f"part-{idx}", 3, stage="map")
    assert sorted(fake.cancelled) == ["part-0", "part-1", "part-2"]
    assert fake.waits <= 3, "the barrier kept waiting after the cancel"
