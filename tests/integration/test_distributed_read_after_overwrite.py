"""A distributed read after an overwrite returns the new rows, never the ones they replaced.

`FileSink` writes deterministic names, so overwriting a Parquet output rewrites
`part-00000.parquet` in place. The scan cache on a persistent Ray worker kept decoded batches
keyed on path and row-groups alone, so a read that landed on a worker which had read the old
file returned the old rows: 6 of 12 rounds on two workers, before the key carried each file's
size and mtime. Taken from the worker's own stat, that still failed every round on an 8-node
NFS cluster, where a node that did not write the file keeps its old attributes cached for
seconds, so the key now carries the version the driver planned against
(`dist/executors/scan_read.py::planned_version`). This file runs on one host and cannot see
that second failure; `tests/unit/test_scan_cache_rewritten_file.py` simulates it, and pins the
key. This pins what a user sees.

CI installs Ray only in the `distributed` lane, so this suite never runs in the PR gate.
"""

from __future__ import annotations

import os

import pytest

import batcher as bt
from _ray_cluster import ray_session_fixture

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

_WORKERS = 2
#: Each round failed about half the time before the fix, so twelve leave a stale cache
#: roughly a one-in-four-thousand chance of passing.
_ROUNDS = 12

_ray_session = ray_session_fixture(_WORKERS)

_OLD = {"id": [1, 2, 3], "v": ["a", "b", "c"]}
_NEW = {"id": [1, 2, 3, 4, 5], "v": ["A", "B", "C", "D", "E"]}


def _distributed(path: str) -> dict:
    query = bt.read.parquet(path).sort("id")
    return query.collect(distributed=True, num_workers=_WORKERS).to_pydict()


def _worker_cache_hits() -> dict[int, int]:
    """Scan-cache hits of each worker process a distributed read can land on, by pid.

    Those are the warm session fleet's actors, when there is one, and the processes Ray
    keeps for Batcher's tasks. The tasks carry Batcher's own `runtime_env`, so Ray runs
    them in a pool of their own: a probe without that environment lands in a different
    pool and reads empty caches. That pool is sampled, not listed, with enough probes to
    reach every process a two-CPU session keeps.
    """
    import ray

    from batcher.dist.executors.ray_runtime.scheduling import worker_runtime_env
    from batcher.dist.fleet.eviction import fleet_actors_for_eviction

    def stats() -> tuple[int, int]:
        from batcher.dist.executors.scan_read import scan_cache_stats

        return os.getpid(), int(scan_cache_stats()["hits"])

    actors = fleet_actors_for_eviction()
    fleet = ray.get([actor.__ray_call__.remote(lambda _actor: stats()) for actor in actors])
    env = worker_runtime_env()
    probe = ray.remote(num_cpus=0.01)(stats).options(**({"runtime_env": env} if env else {}))
    pool = ray.get([probe.remote() for _ in range(200)])
    return dict(fleet + pool)


def test_a_distributed_read_after_an_overwrite_sees_the_new_rows(cluster_tmp_path):
    for round_ in range(_ROUNDS):
        path = str(cluster_tmp_path / f"t{round_}")
        bt.from_pydict(_OLD).write.parquet(path)
        assert _distributed(path) == _OLD, round_
        bt.from_pydict(_NEW).write.parquet(path, mode="overwrite")
        assert _distributed(path) == _NEW, round_


def test_a_repeated_distributed_read_is_served_from_the_workers_cache(cluster_tmp_path):
    """The positive control: the test above would pass just as well if nothing were cached."""
    path = str(cluster_tmp_path / "warm")
    bt.from_pydict(_NEW).write.parquet(path)
    before = _worker_cache_hits()
    for _ in range(3):
        assert _distributed(path) == _NEW
    # By process: a total falls when Ray retires a worker that an earlier test had warmed.
    assert any(hits > before.get(pid, 0) for pid, hits in _worker_cache_hits().items())
