"""A shard that appends to a table is not run a second time by the engine.

It commits inside the worker, so when the worker is lost nobody knows whether it had. Running
it again stored its rows twice whenever it had.
"""

from __future__ import annotations

import sqlite3

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.errors import BackendError

pytestmark = pytest.mark.integration

_ROWS = 400


@pytest.fixture
def source(cluster_tmp_path) -> str:
    path = str(cluster_tmp_path / "in.parquet")
    pq.write_table(pa.table({"id": list(range(_ROWS))}), path, row_group_size=50)
    return path


@pytest.fixture
def table(cluster_tmp_path) -> str:
    db = str(cluster_tmp_path / "t.db")
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, v INTEGER)")
        conn.execute("CREATE TABLE keyed (id INTEGER PRIMARY KEY)")
    return db


def _column(db: str, sql: str) -> list[int]:
    with sqlite3.connect(db) as conn:
        return [r[0] for r in conn.execute(sql)]


def _dies_after_its_first_commit(marker: str):
    """A connection class that ends its process once, right after rows are committed.

    Local, so Ray ships it by value.
    """

    class Dying(sqlite3.Connection):
        def commit(self):
            import os

            wrote = self.in_transaction and self.total_changes > 0
            super().commit()
            if not wrote:
                return
            try:
                os.close(os.open(marker, os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                return
            os._exit(1)

    return Dying


def _pipeline(source: str, shape: str):
    def identity(batch):
        return batch

    class Identity:
        def __call__(self, batch):
            return batch

    ds = bt.read.parquet(source)
    if shape == "task udf":
        return ds.map_batches(identity)
    if shape == "actor udf":
        return ds.map_batches(Identity)
    return ds


def _sink(db: str, marker, **kwargs) -> dict:
    connect = {"database": db, "timeout": 60}
    if marker is not None:
        connect["factory"] = _dies_after_its_first_commit(str(marker))
    return {"module": "sqlite3", "connect_kwargs": connect, "create_table": False, **kwargs}


@pytest.mark.parametrize("shape", ["scan", "task udf", "actor udf"])
def test_an_append_whose_worker_died_after_committing_is_not_repeated(
    source, table, cluster_tmp_path, shape
):
    ds = _pipeline(source, shape).rename({"id": "v"})
    marker = cluster_tmp_path / "died"
    with pytest.raises(BackendError, match="was not run again"):
        ds.write(
            "t", "dbapi", distributed=True, num_workers=4, **_sink(table, marker, mode="append")
        )
    assert marker.exists(), "no worker was lost, so nothing was tested"
    stored = _column(table, "SELECT v FROM t")
    assert stored, "the shard that died had committed"
    assert len(stored) == len(set(stored))


@pytest.mark.parametrize("shape", ["scan", "actor udf"])
def test_a_keyed_write_still_recovers_from_the_same_loss(source, table, cluster_tmp_path, shape):
    marker = cluster_tmp_path / "died"
    _pipeline(source, shape).write(
        "keyed",
        "dbapi",
        distributed=True,
        num_workers=4,
        **_sink(table, marker, mode="upsert", key_columns=["id"]),
    )
    assert marker.exists(), "no worker was lost, so nothing was tested"
    assert _column(table, "SELECT id FROM keyed ORDER BY id") == list(range(_ROWS))


@pytest.mark.parametrize("shape", ["scan", "task udf", "actor udf"])
def test_a_refused_overwrite_leaves_the_table_alone(source, table, shape):
    with sqlite3.connect(table) as conn:
        conn.executemany("INSERT INTO keyed VALUES (?)", [(-1,), (-2,)])
    with pytest.raises(BackendError, match="cannot be used for a distributed write"):
        _pipeline(source, shape).write(
            "keyed",
            "dbapi",
            distributed=True,
            num_workers=4,
            **_sink(table, None, mode="overwrite"),
        )
    assert _column(table, "SELECT id FROM keyed ORDER BY id") == [-2, -1]
