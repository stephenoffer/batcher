"""A distributed write sizes its files by the data, not by the cluster."""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from batcher.dist.executors.partition_io import partition_descriptors, shard_sizing
from batcher.dist.executors.partition_io.assignment import assign_splits
from batcher.dist.executors.partition_io.shard_sizing import (
    collected_shards,
    shard_bytes,
    shard_count,
)
from batcher.dist.executors.write import plan_write_shards
from batcher.io.base._layout import FileLayout
from batcher.io.formats.structured.csv import CSVSource
from batcher.io.formats.structured.parquet import ParquetSource
from batcher.io.sink import SINKS

pytestmark = pytest.mark.unit

_MIB = 1 << 20


@pytest.mark.parametrize(
    ("total", "workers", "expected"),
    [
        (1, 100, 1),  # a tiny write is one file, however wide the cluster
        (40 * _MIB, 100, 10),  # not one 400 KiB file per worker
        (1024 * _MIB, 8, 8),  # every worker writes
        (100 * 1024 * _MIB, 8, 400),  # files keep their size as the data grows
    ],
)
def test_the_file_count_follows_the_data(total, workers, expected):
    assert shard_count(total, workers, 256 * _MIB) == expected


class _Split:
    def __init__(self, rows: int) -> None:
        self.rows = rows


@pytest.mark.parametrize("weights", [[5] * 8, [10, 9, 11, 10, 10, 9, 12], [1] * 7 + [50]])
def test_contiguous_shards_use_the_workers_and_keep_the_order(weights):
    splits = [_Split(w) for w in weights]
    groups = assign_splits(splits, 7, preserve_order=True)
    assert [s for g in groups for s in g] == splits
    loads = [sum(s.rows for s in g) for g in groups]
    assert max(loads) <= sum(weights) / 7 + max(weights)
    if weights[-1] != 50:
        assert all(groups), "a worker was left idle"


@pytest.fixture
def source(tmp_path):
    """Twenty row groups of about 64 KiB each."""
    path = str(tmp_path / "in.parquet")
    pq.write_table(pa.table({"v": list(range(160_000))}), path, row_group_size=8_000)
    return ParquetSource(path)


def _rows(parts):
    return [b for p in parts for s in p["splits"] for b in s.read()]


def test_a_write_is_cut_by_bytes_in_source_order(source, monkeypatch):
    monkeypatch.setattr(shard_sizing, "_MIN_SHARD_BYTES", 1)
    size = sum(s.nbytes for s in source.splits())
    parts = partition_descriptors(source, 2, preserve_order=True, shard_bytes=size // 10)
    assert 10 <= len(parts) <= 11
    values = pa.Table.from_batches(_rows(parts)).column("v").to_pylist()
    assert values == list(range(160_000))


def test_a_small_input_is_not_one_file_per_worker(source):
    assert len(partition_descriptors(source, 16)) == 16
    assert len(partition_descriptors(source, 16, shard_bytes=256 * _MIB)) == 1


def test_a_text_source_is_sized_from_its_listing(tmp_path, monkeypatch):
    monkeypatch.setattr(shard_sizing, "_MIN_SHARD_BYTES", 1)
    for i in range(6):
        (tmp_path / f"{i}.csv").write_text("v\n" + "123456789\n" * 100)
    source = CSVSource(str(tmp_path))
    assert len(partition_descriptors(source, 1, shard_bytes=2_100)) == 3


@pytest.mark.parametrize("num_files", [1, 3, 40])
def test_num_files_bounds_the_shards(source, tmp_path, num_files):
    sink = SINKS.get("parquet")()
    layout = FileLayout(num_files=num_files)
    parts = plan_write_shards(
        lambda n, m: partition_descriptors(source, n, max_partitions=m, preserve_order=True),
        8,
        None,
        sink=sink,
        path=str(tmp_path / "out"),
        partition_by=None,
        layout=layout,
        resume=False,
    )
    shares = [layout.for_shard(i, len(parts)).num_files for i in range(len(parts))]
    assert sum(shares) == num_files
    assert all("splits" in p for p in parts), "a shard with no input holds a file's share"


def test_a_collected_result_is_sized_the_same_way():
    sink, table = SINKS.get("parquet")(), pa.table({"v": list(range(1000))})
    assert collected_shards(sink, table, 8, FileLayout()) == 1
    assert collected_shards(sink, table, 8, FileLayout(num_files=3)) == 3
    assert collected_shards(sink, table, 8, FileLayout(target_bytes_per_file=10)) == 8


def test_only_files_are_sized_by_the_data():
    assert shard_bytes(SINKS.get("parquet")(), None) == 256 * _MIB
    assert shard_bytes(SINKS.get("parquet")(), FileLayout(target_bytes_per_file=1)) is None
    assert shard_bytes(SINKS.get("clickhouse")(host="h"), None) is None
