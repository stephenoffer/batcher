"""A runtime join filter skips the probe row groups its build side's key range cannot reach.

On the engine's row-group read, a runtime join filter reaches the probe scan with the build
side's keys (`UnitSource::read_keyed`). On a table clustered by the key, most row groups hold no
key inside the build side's `[min, max]`, and the reader skips them from their footers instead of
decoding their key column (`bc_py::chunked::ranges`). TPC-DS `inventory` is the shape: written
week by week, so a year's dates reach about a fifth of its row groups.

The probe table here is clustered the same way: 40 row groups, each holding 40 consecutive date
keys, and a dimension of ten 160-day years. Every query is held to DuckDB with the filter forced
on: inner and semi joins, a build side spanning a gap, a `LEFT JOIN` whose probe side must keep
every row, and a build side of one key. The control: a row group outside the build range
whose key column is corrupt fails the query when the filter is off, and is skipped when it is on.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query
from batcher._internal.errors import ExecutionError

pytestmark = pytest.mark.differential

_GROUPS = 40
_GROUP_ROWS = 2_000
_ROWS = _GROUPS * _GROUP_ROWS
_DAYS = 1_600


def _probe() -> pa.Table:
    return pa.table(
        {
            # 40 dates per row group, in order; a few NULL keys, which can never match.
            "d": pa.array(
                [None if i % 991 == 0 else i * _DAYS // _ROWS for i in range(_ROWS)], pa.int64()
            ),
            "v": pa.array([i % 97 for i in range(_ROWS)], pa.int64()),
        }
    )


_DIM = pa.table(
    {
        "d_sk": pa.array(range(_DAYS), pa.int64()),
        "year": pa.array([d // 160 for d in range(_DAYS)], pa.int64()),
    }
)

_QUERIES = [
    "SELECT year, count(*) AS n, sum(v) AS s FROM probe JOIN dim ON d = d_sk "
    "WHERE year = 3 GROUP BY year",
    "SELECT count(*) AS n, sum(v) AS s FROM probe WHERE d IN (SELECT d_sk FROM dim WHERE year = 3)",
    # Two years: the range spans the years between them, whose row groups are read.
    "SELECT year, count(*) AS n FROM probe JOIN dim ON d = d_sk "
    "WHERE year IN (2, 7) GROUP BY year ORDER BY year",
    # The probe side of a LEFT JOIN keeps every row, so nothing may be skipped.
    "SELECT count(*) AS n, count(d_sk) AS matched, sum(v) AS s FROM probe "
    "LEFT JOIN (SELECT d_sk FROM dim WHERE year = 3) y ON d = d_sk",
    # A build side of one key, whose range is a single value.
    "SELECT count(*) AS n, sum(v) AS s FROM probe JOIN dim ON d = d_sk WHERE d_sk = 1234",
]


def _write(path, corrupt_group: int | None = None) -> None:
    """The probe table, uncompressed and plain-encoded; optionally with one key chunk scrambled."""
    pq.write_table(
        _probe(), path, row_group_size=_GROUP_ROWS, compression="NONE", use_dictionary=False
    )
    if corrupt_group is None:
        return
    chunk = pq.ParquetFile(path).metadata.row_group(corrupt_group).column(0)
    with open(path, "r+b") as fh:
        fh.seek(chunk.data_page_offset)
        fh.write(b"\xff" * chunk.total_compressed_size)


@pytest.fixture(scope="module")
def probe_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("runtime_filter_row_groups")
    _write(root / "probe.parquet")
    return root


def _session(path) -> bt.Session:
    session = bt.Session()
    session.register("probe", bt.read.parquet(str(path)))
    session.register("dim", _DIM)
    return session


@pytest.mark.parametrize("query", _QUERIES)
def test_skipping_row_groups_by_the_build_key_range_matches_duckdb(
    duck, probe_dir, engine_read, monkeypatch, query
):
    monkeypatch.setenv("BATCHER_RUNTIME_JOIN_FILTER", "force")
    duck.register("probe", _probe())
    duck.register("dim", _DIM)
    got = _session(probe_dir / "probe.parquet").sql(query).collect()
    assert engine_read, "the query did not take the engine's row-group read"
    assert_same_for_query(got, duck.sql(query), query)


def test_a_row_group_outside_the_build_range_is_never_read(
    duck, tmp_path, engine_read, monkeypatch
):
    """Row group 30 holds dates 1200-1239, outside year 3's 480-639, and its key chunk is garbage.

    With the filter off, the read decodes it and fails, which shows the corruption is visible;
    with it on, the reader skips the row group and the query matches DuckDB.
    """
    path = tmp_path / "probe.parquet"
    _write(path, corrupt_group=30)
    query = _QUERIES[0]
    monkeypatch.setenv("BATCHER_RUNTIME_JOIN_FILTER", "0")
    with pytest.raises(ExecutionError, match="reading the chunked driving source failed"):
        _session(path).sql(query).collect()
    monkeypatch.setenv("BATCHER_RUNTIME_JOIN_FILTER", "force")
    got = _session(path).sql(query).collect()
    assert engine_read, "the query did not take the engine's row-group read"
    duck.register("probe", _probe())
    duck.register("dim", _DIM)
    assert_same_for_query(got, duck.sql(query), query)
