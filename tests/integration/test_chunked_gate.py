"""A plan over in-memory sources alone never asks the chunked executor, which cannot run it.

Without control-plane chunks the chunked executor streams only a Parquet source, read row group
by row group, so for in-memory sources it always declines, after analyzing the plan for its
staged routes. `chunked.run_chunked` now answers that before asking. The control is the same
query over Parquet, which must still be asked.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher.api.orchestration import chunked

pytestmark = pytest.mark.integration

_N = 50_000


def _table() -> pa.Table:
    return pa.table({"k": [i % 7 for i in range(_N)], "v": list(range(_N))})


def _query(ds: bt.Dataset) -> dict:
    return ds.filter(bt.col("v") > 100).group_by("k").agg(s=bt.col("v").sum()).sort("k").to_pydict()


@pytest.fixture
def asked(monkeypatch):
    """Every input clears the size bar; a list that grows by one per `execute_chunked` call."""
    monkeypatch.setattr(chunked, "units_worthy", lambda _bytes: True)
    calls: list[int] = []
    real = chunked.execute_chunked

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(chunked, "execute_chunked", spy)
    return calls


def test_in_memory_sources_are_not_offered_to_the_chunked_executor(asked):
    want = _query(bt.from_arrow(_table()))
    assert asked == [], "an in-memory plan reached execute_chunked"
    assert want["k"] == list(range(7))


def test_a_parquet_source_still_is(asked, tmp_path):
    path = tmp_path / "t.parquet"
    pq.write_table(_table(), path)
    got = _query(bt.read.parquet(str(path)))
    assert asked, "a Parquet plan never reached execute_chunked"
    assert got == _query(bt.from_arrow(_table()))
