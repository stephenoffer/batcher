"""A distributed read after an overwrite returns the new rows, never the ones they replaced.

`FileSink` writes deterministic names, so overwriting a Parquet output rewrites
`part-00000.parquet` in place. The scan cache on a persistent Ray worker kept decoded batches
keyed on path and row-groups alone, so a read that landed on a worker which had read the old
file returned the old rows: 6 of 12 rounds on two workers, before the key carried each file's
size and mtime (`dist/executors/scan_read.py::_scan_cache_key`).
`tests/unit/test_scan_cache_rewritten_file.py` pins the key; this pins what a user sees.

CI installs Ray only in the `distributed` lane, so this suite never runs in the PR gate.
"""

from __future__ import annotations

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


def test_a_distributed_read_after_an_overwrite_sees_the_new_rows(cluster_tmp_path):
    for round_ in range(_ROUNDS):
        path = str(cluster_tmp_path / f"t{round_}")
        bt.from_pydict(_OLD).write.parquet(path)
        assert _distributed(path) == _OLD, round_
        bt.from_pydict(_NEW).write.parquet(path, mode="overwrite")
        assert _distributed(path) == _NEW, round_
