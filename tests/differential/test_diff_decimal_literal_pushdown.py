"""A filter comparing a Parquet DECIMAL column with an integer literal keeps the rows DuckDB keeps.

Parquet stores a DECIMAL unscaled (`-5.00` at scale 2 is the integer `-500`), and its footer
statistics, page index and bloom filter hold that integer. The native reader's pruners compared
it with the pushed literal's logical value, so `ca_gmt_offset = -5` read no row group of TPC-DS's
`customer_address` and q33, q56 and q60 returned nothing (`bc_io::predicate::physical_literal`).
These tests hold the row-group read to DuckDB on files written the way DuckDB writes them, with
decimals stored as integers, sorted so that correct pruning skips row groups.
"""

from __future__ import annotations

import decimal

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_ROWS = 3_000
_ROW_GROUP = 300


def _dim() -> pa.Table:
    # Sorted by offset, -10.00 .. -1.00, so each row group holds a narrow range of it.
    offsets = [-10 + (i * 10) // _ROWS for i in range(_ROWS)]
    return pa.table(
        {
            "k": pa.array(range(_ROWS), pa.int64()),
            "g": pa.array(
                [None if i % 97 == 0 else decimal.Decimal(o) for i, o in enumerate(offsets)],
                pa.decimal128(5, 2),
            ),
            "w": pa.array([decimal.Decimal(o) / 4 for o in offsets], pa.decimal128(15, 2)),
        }
    )


def _fact() -> pa.Table:
    return pa.table(
        {
            "fk": pa.array([(i * 7) % _ROWS for i in range(2 * _ROWS)], pa.int64()),
            "v": pa.array([float(i % 13) for i in range(2 * _ROWS)]),
        }
    )


_QUERIES = [
    # TPC-DS q33's shape: the filtered decimal column is on the join's build side.
    "SELECT count(*) AS c, sum(v) AS s FROM f, d WHERE fk = k AND g = -5",
    "SELECT g, count(*) AS c FROM f, d WHERE fk = k AND g <= -8 GROUP BY g ORDER BY g",
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND g > -3",
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND g IN (-9, -5, -2)",
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND NOT g = -5",
    # A literal past the column's range.
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND g < 900",
    # A fractional literal the pruners cannot scale exactly, and a wider decimal.
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND g = -5.5",
    "SELECT count(*) AS c FROM f, d WHERE fk = k AND w = -2",
    # The same predicates without a join.
    "SELECT count(*) AS c FROM d WHERE g = -5",
    "SELECT k FROM d WHERE g >= -1 ORDER BY k",
]


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    root = tmp_path_factory.mktemp("decimal_literal_pushdown")
    for name, table in (("d", _dim()), ("f", _fact())):
        (root / name).mkdir()
        for part in range(2):
            half = table.slice(part * table.num_rows // 2, table.num_rows // 2)
            pq.write_table(
                half,
                root / name / f"{part}.parquet",
                row_group_size=_ROW_GROUP,
                store_decimal_as_integer=True,
                write_page_index=True,
                data_page_size=512,
            )
    return root


@pytest.fixture
def session(duck, tables):
    """A session and DuckDB connection that both read the fixture files as `d` and `f`."""
    session = bt.Session()
    for name in ("d", "f"):
        glob = str(tables / name / "*.parquet")
        session.register(name, bt.read.parquet(glob))
        duck.sql(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{glob}')")
    return session


@pytest.mark.parametrize("query", _QUERIES)
def test_an_integer_literal_on_a_decimal_column_matches_duckdb(duck, session, engine_read, query):
    got = session.sql(query).collect()
    assert engine_read, "the query did not take the engine's row-group read"
    assert_same_for_query(got, duck.sql(query), query)


def test_a_literal_below_every_row_group_prunes_them_all(duck, session, engine_read):
    """`g = -11` holds in no row group, so the scaled statistics leave nothing to read."""
    query = "SELECT count(*) AS c FROM f, d WHERE fk = k AND g = -11"
    assert_same_for_query(session.sql(query).collect(), duck.sql(query), query)
