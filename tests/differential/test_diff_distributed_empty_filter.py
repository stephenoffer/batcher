"""A distributed aggregate over a filter the planner proves empty returns DuckDB's one row.

The planner writes a filter its footer statistics prove empty as `LIMIT 0`, and distributed
execution refused an aggregate over one as a breaker beneath a breaker (`requires_staging`),
raising `PlanError` for a query whose answer is a single row of zeros and nulls.
"""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_QUERIES = [
    "SELECT count(*) AS c, sum(k) AS sk FROM t WHERE k > 1000000",
    "SELECT count(*) AS c, min(k) AS lo, max(k) AS hi FROM t WHERE d > DATE '2100-01-01'",
]


@pytest.fixture(scope="module")
def table_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("distributed_empty_filter")
    rows = 3_000
    table = pa.table(
        {
            "k": pa.array(range(rows), pa.int64()),
            "d": pa.array([dt.date(1990, 1, 1) + dt.timedelta(days=i) for i in range(rows)]),
        }
    )
    for part in range(2):
        half = table.slice(part * rows // 2, rows // 2)
        pq.write_table(half, root / f"{part}.parquet", row_group_size=300)
    return root


@pytest.fixture
def session(duck, table_dir):
    """A session and DuckDB connection that both read the fixture files as `t`."""
    glob = str(table_dir / "*.parquet")
    session = bt.Session()
    session.register("t", bt.read.parquet(glob))
    duck.sql(f"CREATE OR REPLACE VIEW t AS SELECT * FROM read_parquet('{glob}')")
    return session


@pytest.mark.parametrize("query", _QUERIES)
def test_an_aggregate_over_a_proven_empty_filter_matches_duckdb(duck, session, query):
    got = session.sql(query).collect(distributed=True, num_workers=2)
    assert_same_for_query(got, duck.sql(query), query)
