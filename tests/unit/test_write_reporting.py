"""Every write is one reported query, whichever way it runs, and its cost is counted once."""

from __future__ import annotations

import time

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher._internal import events

pytestmark = pytest.mark.unit


@pytest.fixture
def ends():
    """The fields of every `QUERY_END` the test publishes, which must pair with a start each."""
    seen: list[events.Event] = []
    unsubscribe = events.subscribe(seen.append)
    try:
        yield lambda: [e.fields for e in seen if e.kind == events.QUERY_END]
    finally:
        unsubscribe()
    started = [e.query_id for e in seen if e.kind == events.QUERY_START]
    assert started == [e.query_id for e in seen if e.kind == events.QUERY_END]


@pytest.fixture
def stored(tmp_path):
    path = str(tmp_path / "in.parquet")
    bt.range(200_000).select(k=col("value") % 100, v=col("value")).write.parquet(path)
    return bt.read.parquet(path)


#: One plan per route through `_write`, with the rows it stores.
ROUTES = {
    "streamed": (lambda ds: ds.filter(col("v") >= 10), {}, 199_990),
    "streamed_in_parts": (lambda ds: ds.select("v"), {"max_rows_per_file": 50_000}, 200_000),
    "collected": (lambda ds: ds.group_by("k").agg(s=col("v").sum()), {}, 100),
    "partitioned": (lambda ds: ds.filter(col("v") < 1_000), {"partition_by": ["k"]}, 1_000),
    "provably_empty": (lambda ds: ds.limit(0), {}, 0),
    "udf": (lambda ds: ds.map_batches(lambda batch: batch), {}, 200_000),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_a_write_is_one_query_with_its_cost(route, stored, ends, tmp_path):
    shape, options, rows = ROUTES[route]
    before = time.process_time()
    shape(stored).write.parquet(str(tmp_path / "out"), distributed=False, **options)
    spent_ms = (time.process_time() - before) * 1e3
    (end,) = ends()
    assert end["ok"]
    assert end["rows"] == rows
    # Not more than the process used: what the engine metered is not counted again.
    assert 0 < end["usage"]["cpu_ms"] <= spent_ms


def test_a_failed_write_is_one_failed_query(ends, tmp_path):
    def broken(batch):
        raise ValueError("no")

    ds = bt.from_arrow(pa.table({"v": [1, 2, 3]})).map_batches(broken)
    with pytest.raises(ValueError, match="no"):
        ds.write.parquet(str(tmp_path / "out"), distributed=False)
    (end,) = ends()
    assert not end["ok"]


def test_a_query_after_a_write_reports_on_its_own(stored, ends, tmp_path):
    stored.write.parquet(str(tmp_path / "out"), distributed=False)
    stored.group_by("k").agg(s=col("v").sum()).collect(distributed=False)
    assert [end["rows"] for end in ends()] == [200_000, 100]
