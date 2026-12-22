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

import batcher as bt
from batcher.dist.executors import partition_io, scan_read
from batcher.dist.executors.partition_io import (
    partition_descriptors,
    read_partition,
    read_partition_descriptor,
)
from batcher.io.filesystem import resolve_filesystem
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
    """Plan and read `split` in one process, as the driver-side callers do."""
    version = scan_read.planned_version([split])
    batches = list(scan_read._read_split_batches([split], None, None, version=version))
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


def _plan(handoff: str, path: str, work_dir):
    """What the driver ships to one worker for a read of `path`."""
    source = bt.read.parquet(path)._sources[0]
    if handoff == "descriptor":
        return partition_descriptors(source, 1)[0]
    work_dir.mkdir()
    return partition_io._partition_source(source, 1, str(work_dir))[0]


def _consume(handoff: str, planned) -> list:
    """What the worker reads back from it."""
    if handoff == "descriptor":
        batches = read_partition_descriptor(planned)
    else:
        batches = read_partition(planned)
    return pa.Table.from_batches(batches).column("v").to_pylist()


@pytest.mark.parametrize("handoff", ["descriptor", "manifest"])
def test_a_worker_whose_stat_is_stale_still_reads_the_rewritten_file(
    tmp_path, monkeypatch, handoff
):
    """The worker keys on the version the driver planned against, never on its own stat.

    On NFS, a node that did not write a file keeps its old size and mtime in the client's
    attribute cache for seconds after an overwrite. On an 8-node cluster over NFSv4 every other
    node reported the old values in every round, so a key built from the worker's own stat
    matched the old entry and the read returned the replaced rows. The worker here is given
    that stale answer by pinning its `files_version` to the pre-overwrite one.
    """
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    assert _consume(handoff, _plan(handoff, path, tmp_path / "first")) == [1, 2, 3]
    stale = scan_read.files_version([path], resolve_filesystem(path))
    pq.write_table(pa.table({"v": [10, 20, 30, 40, 50]}), path)
    planned = _plan(handoff, path, tmp_path / "second")  # the driver, which wrote the file
    monkeypatch.setattr(scan_read, "files_version", lambda *_a, **_k: stale)
    assert _consume(handoff, planned) == [10, 20, 30, 40, 50]


@pytest.mark.parametrize("handoff", ["descriptor", "manifest"])
def test_a_planned_read_is_served_from_the_cache(tmp_path, handoff):
    """The positive control for the test above: the shipped version does reach the cache."""
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    assert _consume(handoff, _plan(handoff, path, tmp_path / "first")) == [1, 2, 3]
    assert _consume(handoff, _plan(handoff, path, tmp_path / "second")) == [1, 2, 3]
    assert scan_read.scan_cache_stats()["hits"] == 1


def test_a_read_shipped_without_a_version_is_not_cached(tmp_path):
    """A caller that forgets the version reads slower, never stale."""
    path = str(tmp_path / "part-00000.parquet")
    pq.write_table(pa.table({"v": [1, 2, 3]}), path)
    unversioned = {k: v for k, v in _plan("descriptor", path, tmp_path).items() if k != "version"}
    assert _consume("descriptor", unversioned) == [1, 2, 3]
    assert len(scan_read._SCAN_CACHE) == 0
    pq.write_table(pa.table({"v": [4, 5]}), path)
    assert _consume("descriptor", unversioned) == [4, 5]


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
