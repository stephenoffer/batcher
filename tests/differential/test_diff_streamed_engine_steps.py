"""Relational work between a scan and a GPU stage streams per chunk, and answers as before.

A `Project` or `Filter` beneath a model stage used to take the chain off the streaming path,
so the whole partition was projected before the first model call. `core.udf.stream` now runs
such a run of row-wise nodes as an `EngineStep`, natively, one chunk at a time on its own
thread. Each node is `is_partition_independent`, so the result must be the row multiset DuckDB
gives for the same SQL, and the tests below hold it there, with a spy showing the rows really
went through the per-chunk step rather than the materializing path.
"""

from __future__ import annotations

import duckdb
import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col
from batcher.core.udf import stream

pytestmark = pytest.mark.differential

_N = 3_000


class _Identity:
    """A load-once model stage that returns its batch: the stage's output is its input."""

    def __call__(self, batch):
        return batch


def _table() -> pa.Table:
    return pa.table(
        {
            "x": pa.array([i if i % 17 else None for i in range(_N)], pa.int64()),
            "name": pa.array([f"n{i % 23}" if i % 29 else None for i in range(_N)]),
            "tags": pa.array([[i % 3, i % 5][: i % 3] for i in range(_N)], pa.list_(pa.int64())),
        }
    )


def _source() -> bt.Dataset:
    """Several batches, so the stream really chunks: a chain over one batch tests nothing."""
    return bt.from_arrow(pa.Table.from_batches(_table().to_batches(max_chunksize=211)))


@pytest.fixture
def chunked(monkeypatch):
    """Count the chunks the engine step ran, so a test can show the stream took them."""
    calls: list[int] = []
    run = stream._apply_engine_stream

    def counted(gen, step, rows, cfg, record=None):
        for out in run(gen, step, rows, cfg, record):
            calls.append(out.num_rows)
            yield out

    monkeypatch.setattr(stream, "_apply_engine_stream", counted)
    return calls


def _duck(sql: str):
    con = duckdb.connect()
    con.register("t", _table())
    return con.sql(sql)


def test_a_filter_and_projection_under_a_gpu_stage(chunked):
    ds = (
        _source()
        .filter((col("x") % 3) != 0)
        .with_columns(y=col("x") * 2 + 1, s=col("name").str.upper())
        .select("x", "name", "y", "s")
        .map_batches(_Identity, num_gpus=1, batch_size=100)
    )
    got = ds.to_arrow()
    assert len(chunked) > 1, "the rows did not stream through the engine step"
    assert_same(
        got, _duck("SELECT x, name, x * 2 + 1 AS y, upper(name) AS s FROM t WHERE x % 3 != 0")
    )


def test_an_explode_under_a_gpu_stage(chunked):
    ds = _source().explode("tags").map_batches(_Identity, num_gpus=1, batch_size=64)
    got = ds.to_arrow()
    assert len(chunked) > 1, "the rows did not stream through the engine step"
    assert_same(got, _duck("SELECT x, name, unnest(tags) AS tags FROM t"))


def test_a_filter_matching_nothing_returns_nothing(chunked):
    ds = _source().filter(col("x") < 0).map_batches(_Identity, num_gpus=1, batch_size=50)
    assert ds.to_arrow().num_rows == 0


def test_the_chain_is_cut_into_engine_steps_and_stages():
    ds = (
        _source()
        .filter(col("x") > 3)
        .with_columns(y=col("x") + 1)
        .map_batches(_Identity, num_gpus=1, batch_size=10)
        .with_columns(z=col("y") * 2)
    )
    _scan, steps = stream.linear_map_chain(ds._plan)
    kinds = [
        [type(n).__name__ for n in s.nodes] if isinstance(s, stream.EngineStep) else "map"
        for s in steps
    ]
    assert kinds == [["Filter", "Project"], "map", ["Project"]]
    assert stream.stream_eligible(steps)


def test_a_breaker_keeps_the_chain_off_the_stream():
    ds = _source().sort("x").map_batches(_Identity, num_gpus=1, batch_size=10)
    assert stream.linear_map_chain(ds._plan) is None


def test_chunks_close_on_rows_bytes_and_a_schema_change():
    a = pa.record_batch({"v": pa.array(range(30), pa.int64())})
    b = pa.record_batch({"w": pa.array(range(5), pa.int64())})
    sizes = [[x.num_rows for x in c] for c in stream._chunks(iter([a, a, a, b, a]), 50, 1 << 30)]
    assert sizes == [[30, 30], [30], [5], [30]]
    by_bytes = list(stream._chunks(iter([a, a, a]), 10_000, a.nbytes))
    assert [[x.num_rows for x in c] for c in by_bytes] == [[30], [30], [30]]


def test_a_chunk_the_engine_returns_in_several_batches_keeps_every_row(chunked):
    n = 40_000
    table = pa.table({"x": pa.array(range(n), pa.int64())})
    ds = (
        bt.from_arrow(table)
        .with_columns(y=col("x") * 3)
        .map_batches(_Identity, num_gpus=1, batch_size=n)
    )
    got = ds.to_arrow()
    assert len(chunked) > 1, "one native call returned one batch: the split was not exercised"
    con = duckdb.connect()
    con.register("t", table)
    assert_same(got, con.sql("SELECT x, x * 3 AS y FROM t"))
