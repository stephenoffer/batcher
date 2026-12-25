"""The files a distributed write leaves: sized by the data, and in the result's order."""

from __future__ import annotations

import glob

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.config import option_context

pytestmark = pytest.mark.integration

_ROWS = 4_000_000  # 32 MB in 20 row groups
_WORKERS = 2


@pytest.fixture(autouse=True)
def every_worker_writes():
    """Undo the directory's fixture of this name: the size floor is under test here."""


@pytest.fixture
def source(cluster_tmp_path) -> str:
    path = str(cluster_tmp_path / "in.parquet")
    values = pa.array(range(_ROWS), pa.int64())
    pq.write_table(pa.table({"v": values}), path, row_group_size=_ROWS // 20)
    return path


def _columns(out: str) -> list[list[int]]:
    """Each file's values, in file-name order."""
    files = sorted(glob.glob(f"{out}/part-*"))
    return [pq.read_table(f).column("v").to_pylist() for f in files]


def test_a_scan_writes_files_of_the_target_size_in_order(source, cluster_tmp_path):
    out = str(cluster_tmp_path / "out")
    with option_context("optimizer.target_bytes_per_task", 4 << 20):
        bt.read.parquet(source).write.parquet(out, distributed=True, num_workers=_WORKERS)
    files = _columns(out)
    assert len(files) >= 7, "the files grew with the data instead of the count"
    assert [v for f in files for v in f] == list(range(_ROWS))


def test_a_small_write_is_one_file(cluster_tmp_path):
    source, out = str(cluster_tmp_path / "s.parquet"), str(cluster_tmp_path / "out")
    pq.write_table(pa.table({"v": list(range(1000))}), source, row_group_size=100)
    bt.read.parquet(source).write.parquet(out, distributed=True, num_workers=4)
    assert _columns(out) == [list(range(1000))]


def test_a_sorted_write_is_in_order_across_its_files(source, cluster_tmp_path):
    out = str(cluster_tmp_path / "out")
    ds = bt.read.parquet(source).sort("v", descending=True)
    ds.write.parquet(out, distributed=True, num_workers=_WORKERS)
    files = _columns(out)
    assert len(files) > 1, "one file: nothing to order"
    assert [v for f in files for v in f] == list(range(_ROWS - 1, -1, -1))


@pytest.mark.parametrize("num_files", [1, 3, 7])
@pytest.mark.parametrize("shape", ["scan", "sort", "udf"])
def test_num_files_is_exact(source, cluster_tmp_path, shape, num_files):
    ds = bt.read.parquet(source)
    if shape == "sort":
        ds = ds.sort("v")
    elif shape == "udf":
        ds = ds.map_batches(lambda batch: batch)  # shipped by value
    out = str(cluster_tmp_path / "out")
    ds.repartition(num_files=num_files).write.parquet(out, distributed=True, num_workers=4)
    files = _columns(out)
    assert len(files) == num_files
    assert sorted(v for f in files for v in f) == list(range(_ROWS))
