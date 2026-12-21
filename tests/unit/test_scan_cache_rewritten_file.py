"""A worker's scan cache never serves a file's previous contents after it is rewritten in place.

`FileSink` writes deterministic names (`part-00000.parquet`), so a job that overwrites its
output reuses every path. The decoded-batch cache on a persistent Ray worker was keyed on path
and row-groups alone, so a later read of a rewritten file, landing on a worker that had read
the old one, returned the old rows. On CI that showed up as an SCD type 2 history losing its
second load under `distributed.mode="always"` in roughly one run in twenty: which worker a read
lands on is chance, and only some of them had the old file cached.
"""

from __future__ import annotations

import collections
import os

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher.dist.executors import scan_read
from batcher.io.splits import FileSplit, RowGroupSplit

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _empty_scan_cache(monkeypatch):
    monkeypatch.setattr(scan_read, "_SCAN_CACHE", collections.OrderedDict())
    monkeypatch.setattr(scan_read, "_SCAN_CACHE_BYTES", 0)
    monkeypatch.setattr(scan_read, "_SCAN_CACHE_HITS", 0)
    monkeypatch.setattr(scan_read, "_SCAN_CACHE_MISSES", 0)


def _split(kind: str, path: str):
    if kind == "row_groups":
        return RowGroupSplit(path=path, row_groups=(0,))
    return FileSplit(format_name="parquet", path=path)


def _read(split) -> list:
    batches = list(scan_read._read_split_batches([split], None, None))
    return pa.Table.from_batches(batches).column("v").to_pylist()


@pytest.mark.parametrize("kind", ["row_groups", "file"])
def test_an_unchanged_file_is_served_from_the_cache(tmp_path, kind):
    """The positive control: without it, a fix that turned the cache off would pass."""
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    split = _split(kind, path)
    assert _read(split) == [1, 2, 3]
    assert _read(split) == [1, 2, 3]
    assert scan_read.scan_cache_stats()["hits"] == 1


@pytest.mark.parametrize("kind", ["row_groups", "file"])
def test_a_rewritten_file_is_read_again(tmp_path, kind):
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    split = _split(kind, path)
    assert _read(split) == [1, 2, 3]
    pq.write_table(pa.table({"v": [10, 20, 30, 40, 50]}), path)
    assert _read(split) == [10, 20, 30, 40, 50]


def test_a_same_size_rewrite_is_told_apart_by_its_mtime(tmp_path):
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    split = _split("row_groups", path)
    assert _read(split) == [1, 2, 3]
    before = os.stat(path)
    pq.write_table(pa.table({"v": [7, 8, 9]}), path)
    assert os.stat(path).st_size == before.st_size
    # A later write, even on a filesystem whose clock granularity would hide this one.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert _read(split) == [7, 8, 9]


def test_a_file_that_cannot_be_identified_is_not_cached(tmp_path, monkeypatch):
    """With no version to key on, a later rewrite could not be seen, so nothing is kept."""
    monkeypatch.setattr(scan_read, "files_version", lambda *_a, **_k: None)
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    split = _split("row_groups", path)
    assert _read(split) == [1, 2, 3]
    assert len(scan_read._SCAN_CACHE) == 0
    pq.write_table(pa.table({"v": [4, 5]}), path)
    assert _read(split) == [4, 5]
