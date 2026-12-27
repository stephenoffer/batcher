"""A job may overwrite the directory it reads, whatever the format and the width.

The output files used to take the names of the input's (`part-00000.parquet`, ...), so a file
could be replaced before the write had read it: rows came back twice, or not at all.
"""

from __future__ import annotations

import importlib.util

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher.io import ParquetSink
from batcher.io.base.sink import FileSink
from batcher.io.sink import SINKS

pytestmark = pytest.mark.integration

ROWS = 40_000


def _table(path: str, fmt: str, rows_per_file: int) -> None:
    source = bt.from_arrow(pa.table({"id": pa.array(range(ROWS)), "w": pa.array([1] * ROWS)}))
    source.write(path, fmt, max_rows_per_file=rows_per_file, distributed=False)


def _state(path: str, fmt: str) -> dict:
    ds = bt.read(path, format=fmt)
    totals = ds.agg(n=bt.count(), ids=col("id").sum(), w=col("w").sum())
    return totals.collect(distributed=False).to_pylist()[0]


@pytest.mark.parametrize("fmt", ["parquet", "csv", "json", "arrow"])
def test_smaller_files_do_not_replace_input_that_is_still_unread(tmp_path, fmt):
    path = str(tmp_path / "t")
    _table(path, fmt, 1_000)
    doubled = bt.read(path, format=fmt).with_columns(w=col("w") * 2)
    doubled.write(path, fmt, max_rows_per_file=100, distributed=False)
    assert _state(path, fmt) == {"n": ROWS, "ids": ROWS * (ROWS - 1) // 2, "w": ROWS * 2}


@pytest.mark.skipif(importlib.util.find_spec("ray") is None, reason="ray not installed")
def test_a_distributed_overwrite_reads_every_input_file_before_it_goes(tmp_path):
    path = str(tmp_path / "t")
    _table(path, "parquet", 5_000)
    current = bt.read.parquet(path)
    # Two branches over one input: the second reads files the first one's shards may replace.
    both = current.filter(col("id") % 2 == 0).union(current.filter(col("id") % 2 == 1))
    both.write.parquet(path, mode="overwrite", distributed=True, num_workers=3)
    assert _state(path, "parquet") == {"n": ROWS, "ids": ROWS * (ROWS - 1) // 2, "w": ROWS}


@pytest.mark.parametrize("partition_by", [None, ["p"]])
def test_an_overwrite_that_fails_leaves_the_input_as_it_was(tmp_path, monkeypatch, partition_by):
    path = str(tmp_path / "t")
    _table(path, "parquet", 1_000)
    before = _state(path, "parquet")
    written = []

    def failing(method):
        def write(self, *args, **kwargs):
            if len(written) >= 5:
                raise OSError("storage refused the write")
            written.append(method(self, *args, **kwargs))
            return written[-1]

        return write

    monkeypatch.setattr(ParquetSink, "write", failing(ParquetSink.write))
    monkeypatch.setattr(ParquetSink, "write_stream", failing(ParquetSink.write_stream))
    changed = bt.read.parquet(path).with_columns(w=col("w") * 2, p=col("id") % 20)
    with pytest.raises(OSError, match="storage refused"):
        changed.write.parquet(
            path,
            mode="overwrite",
            partition_by=partition_by,
            max_rows_per_file=700,
            distributed=False,
        )
    monkeypatch.undo()
    assert len(written) >= 5
    assert _state(path, "parquet") == before
    assert len(list((tmp_path / "t").rglob("*.parquet"))) == ROWS // 1_000


def test_a_write_elsewhere_keeps_its_plain_file_names(tmp_path):
    _table(str(tmp_path / "in"), "parquet", 20_000)
    out = tmp_path / "out"
    bt.read.parquet(str(tmp_path / "in")).write.parquet(
        str(out), max_rows_per_file=30_000, distributed=False
    )
    assert sorted(p.name for p in out.glob("*.parquet")) == [
        "part-00000-00000.parquet",
        "part-00000-00001.parquet",
    ]


def test_every_file_sink_can_be_given_names_of_its_own():
    sinks = {n: s for n in SINKS.names() if isinstance(s := SINKS.get(n), type)}
    files = {n: s for n, s in sinks.items() if issubclass(s, FileSink)}
    assert len(files) > 8
    for name, sink in files.items():
        assert "-abc" in sink(file_token="abc").part_suffix, name
