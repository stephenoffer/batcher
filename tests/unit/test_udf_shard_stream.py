"""A worker writes a decoded shard a window at a time instead of holding all of it.

Held whole, a worker needed memory for its share of the decoded result, which for camera
frames is thousands of times the partition of step references it was handed. The file's
name and rows must be those of the write that holds everything, which the undeclared case is.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher.dist.executors.map import _map_udf_task
from batcher.io.base._layout import FileLayout

pytestmark = pytest.mark.unit

ROWS = 1_500


def _shard(tmp_path, *, declared: bool = True, keep: int = ROWS, **spec):
    """Run one worker's task over `ROWS` rows; return its files, schema and window sizes."""
    windows: list[int] = []

    def enlarge(batch: pa.RecordBatch) -> pa.RecordBatch:
        windows.append(batch.num_rows)
        blob = pa.array([b"x" * (1 << 20)] * batch.num_rows, type=pa.binary())
        return pa.record_batch({"i": batch.column("i"), "blob": blob})

    schema = pa.schema([("i", pa.int64()), ("blob", pa.binary())])
    rows = pa.record_batch({"i": list(range(ROWS))})
    ds = bt.from_arrow(pa.Table.from_batches([rows])).map_batches(
        enlarge, output_columns=schema if declared else ["i", "blob"]
    )
    plan = ds.filter(col("i") < keep)._plan
    write_spec = {"fmt": "parquet", "path": str(tmp_path / "out"), "partition_by": None, **spec}
    files, reported = _map_udf_task(plan, {"batches": [rows]}, 1, None, write_spec, 3)
    return files, reported, windows


def test_the_stage_never_holds_the_whole_decoded_shard(tmp_path):
    files, schema, windows = _shard(tmp_path)
    assert max(windows) <= 512
    assert [f.path.rsplit("/", 1)[1] for f in files] == ["part-00003.parquet"]
    assert pq.read_table(files[0].path, columns=["i"])["i"].to_pylist() == list(range(ROWS))
    assert files[0].rows == ROWS
    assert schema.names == ["i", "blob"]


def test_undeclared_types_are_written_whole(tmp_path):
    """A column typed `null` in one window and `string` in the next cannot share a file."""
    files, _schema, windows = _shard(tmp_path, declared=False)
    assert windows == [ROWS]
    assert [f.path.rsplit("/", 1)[1] for f in files] == ["part-00003.parquet"]


@pytest.mark.parametrize(
    ("layout", "expected"),
    [
        (FileLayout(max_rows_per_file=600), [600, 600, 300]),
        (FileLayout(max_rows_per_file=5_000), [ROWS]),
        (FileLayout(target_bytes_per_file=501 << 20), [500, 500, 500]),
    ],
)
def test_a_file_layout_is_resolved_from_the_whole_shard(tmp_path, layout, expected):
    """The first window's bytes per row can be nothing like the shard's."""
    files, _schema, windows = _shard(tmp_path, layout=layout)
    assert windows == [ROWS]
    assert [f.rows for f in files] == pytest.approx(expected, abs=1)


def test_a_shard_that_keeps_nothing_writes_nothing_and_says_what_it_would_hold(tmp_path):
    files, schema, _windows = _shard(tmp_path, keep=0)
    assert files == []
    assert schema.names == ["i", "blob"]
