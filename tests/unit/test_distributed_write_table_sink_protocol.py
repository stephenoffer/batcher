"""A distributed write hands each sink the shard protocol that sink implements.

File sinks take the file-shard options (`resume`, `max_rows_per_file`); table sinks (SQL,
NoSQL, Lance) implement only ``write_partitioned(table, path, *, partition_by,
file_index)``. The collected-table path (`_write_shard`) and the `map_batches` writing path
(`_write_udf_output`) passed the file options to every sink, so each shard of a distributed
write into a database table died inside its Ray worker with ``TypeError: write_partitioned()
got an unexpected keyword argument 'resume'``. No Ray is needed to show it: both functions are
called here exactly as a worker calls them.
"""

from __future__ import annotations

import sqlite3

import pyarrow as pa
import pytest

from batcher._internal.errors import BackendError
from batcher.dist.executors import write as dist_write
from batcher.dist.executors.map import _write_udf_output
from batcher.io.formats.sql.dbapi.sink import DBAPISink
from batcher.io.formats.structured.lance import LanceSink

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path) -> str:
    path = tmp_path / "app.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE t (id INTEGER, v TEXT)")
    conn.commit()
    conn.close()
    return str(path)


def _rows(db: str) -> list[tuple]:
    conn = sqlite3.connect(db)
    try:
        return sorted(conn.execute("SELECT * FROM t").fetchall())
    finally:
        conn.close()


_SHARD = pa.table({"id": [1, 2], "v": ["a", "b"]})


def test_a_table_sink_shard_is_written_through_the_narrow_protocol(db) -> None:
    sink = DBAPISink(uri=f"sqlite:///{db}", mode="append")
    dist_write.write_partitioned_shard(sink, _SHARD, "t", None, 1, resume=True)
    assert _rows(db) == [(1, "a"), (2, "b")]


def test_a_map_batches_shard_reaches_a_table_sink(db) -> None:
    spec = {"fmt": "dbapi", "path": "t", "sink_kwargs": {"uri": f"sqlite:///{db}"}}
    _write_udf_output(_SHARD.to_batches(), {**spec, "resume": True, "shards": 2}, 1)
    assert _rows(db) == [(1, "a"), (2, "b")]


def test_a_file_sink_still_gets_the_file_options(tmp_path) -> None:
    """The positive control: a file sink must keep `max_rows_per_file`, not be narrowed."""
    from batcher.dist.executors.write import FileLayout
    from batcher.io.sink import SINKS

    files = dist_write.write_partitioned_shard(
        SINKS.get("parquet")(),
        pa.table({"id": list(range(10))}),
        str(tmp_path / "out"),
        None,
        0,
        FileLayout(max_rows_per_file=4),
    )
    assert [f.rows for f in files] == [4, 4, 2]


@pytest.mark.parametrize("mode", ["create", "append", "overwrite"])
def test_a_multi_shard_lance_write_is_refused_before_any_shard_runs(mode) -> None:
    """Every Lance mode commits to one manifest, so no mode can take two shards."""
    with pytest.raises(BackendError, match="Nothing was written"):
        dist_write._refuse_destructive_shards(LanceSink(mode=mode), "/tmp/ds", 2)
    dist_write._refuse_destructive_shards(LanceSink(mode=mode), "/tmp/ds", 1)
