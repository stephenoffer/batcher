"""`iter_batches(distributed=True)` over a scan holds the scan back to its reader's pace.

It submitted every partition up front and sized the fan-out from the driver's cores, so a slow
reader let the whole scan's output pile up in the object store, a cancel was ignored, and
abandoning the iterator left the rest of the scan running.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

ray = pytest.importorskip("ray", reason="the distributed scan needs the optional ray extra")

from batcher._internal.errors import QueryCancelledError  # noqa: E402
from batcher.core.runtime import cancel_query, query_scope  # noqa: E402
from batcher.dist.executors.ray_runtime.policies import iter_map_results  # noqa: E402

pytestmark = pytest.mark.unit


class _Cluster:
    """Stands in for Ray: every submitted partition finishes as soon as it is waited for."""

    def __init__(self) -> None:
        self.submitted: list[int] = []
        self.cancelled: list[int] = []

    def submit(self, idx: int) -> int:
        self.submitted.append(idx)
        return idx

    def wait(self, refs, num_returns=1, timeout=None):
        return list(refs[:1]), list(refs[1:])

    def get(self, ref):
        return [pa.record_batch({"part": [ref]})]

    def cancel(self, ref):
        self.cancelled.append(ref)


@pytest.fixture
def cluster(monkeypatch) -> _Cluster:
    fake = _Cluster()
    for name in ("wait", "get", "cancel"):
        monkeypatch.setattr(ray, name, getattr(fake, name))
    return fake


def test_every_partition_is_yielded_once(cluster):
    assert sorted(i for i, _ in iter_map_results(cluster.submit, 20, max_pending=4)) == list(
        range(20)
    )


def test_no_partition_is_submitted_ahead_of_the_reader(cluster):
    results = iter_map_results(cluster.submit, 100, max_pending=4)
    for read in range(1, 11):
        next(results)
        assert len(cluster.submitted) <= read + 4


def test_abandoning_the_iterator_cancels_what_is_running(cluster):
    results = iter_map_results(cluster.submit, 100, max_pending=4)
    first, _ = next(results)
    results.close()
    assert set(cluster.cancelled) == set(cluster.submitted) - {first}
    assert cluster.cancelled


def test_a_cancelled_query_stops_between_partitions(cluster):
    with query_scope() as query_id, pytest.raises(QueryCancelledError):
        for _ in iter_map_results(cluster.submit, 100, max_pending=4):
            cancel_query(query_id)
    assert len(cluster.submitted) < 100


def _streamed(monkeypatch, tmp_path, cluster, files: int, cores: int):
    """`stream_distributed_map` over `files` files on a pretend cluster of `cores`."""
    import contextlib

    import pyarrow.parquet as pq

    import batcher as bt
    from batcher.dist.executors import map as dist_map

    for i in range(files):
        pq.write_table(pa.table({"x": [i]}), str(tmp_path / f"{i:03d}.parquet"))
    ds = bt.read.parquet(str(tmp_path))

    @contextlib.contextmanager
    def launcher(_plan, _plan0, partitions, *_a, **_k):
        assert len(partitions) > cores
        yield cluster.submit, 1.0

    monkeypatch.setattr(dist_map, "_ensure_ray", lambda *_a: None)
    monkeypatch.setattr(dist_map, "_map_launcher", launcher)
    monkeypatch.setattr(dist_map, "_cluster_cores", lambda: float(cores))
    monkeypatch.setattr(dist_map, "_adaptive_partition_count", lambda *_a: files)
    return dist_map.stream_distributed_map(ds._plan, ds._sources, files)


def test_a_streamed_scan_runs_no_more_at_once_than_the_cluster_has_cores(
    monkeypatch, tmp_path, cluster
):
    batches = _streamed(monkeypatch, tmp_path, cluster, files=12, cores=2)
    next(batches)
    assert len(cluster.submitted) <= 3
    batches.close()
    assert cluster.cancelled
