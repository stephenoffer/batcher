"""TPC-DS queries that sf0.1 runs empty, held to DuckDB on a fixture where each returns rows.

At sf0.1, 18 of the 99 TPC-DS queries return no rows, because their parameters name dates,
states or managers that the small dataset never generated. An empty answer compares equal
on every engine, so in the benchmark those cases pass without checking anything.

`tools/reduce_tpcds_fixtures.py` cut the sf1 tables down to the rows on which each query
returns a non-null value and on which one recorded edit of a predicate or aggregate changes
the answer. Here each query is compared with DuckDB on its own rows, and the edited query is
shown to fail that same comparison, so a pass means the rows that matter were compared.

The benchmark suite is unchanged and still runs these queries empty at sf0.1.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

import batcher as bt
from _harness import assert_same_for_query

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO / "benchmarks") not in sys.path:
    sys.path.insert(0, str(_REPO / "benchmarks"))

from harness.names import canonical_names  # noqa: E402
from suites.standard._vendored import load_queries  # noqa: E402
from suites.standard.tpcds import QUERY_FILE  # noqa: E402

DATA = Path(__file__).parent / "data" / "tpcds_productive"
TAG = "__fixtures"
FIXTURES: dict[str, dict] = json.loads((DATA / "fixtures.json").read_text())["queries"]
QUERIES = load_queries(QUERY_FILE)
TABLES = {p.stem: pq.read_table(p) for p in sorted(DATA.glob("*.parquet"))}


def _tables(name: str) -> dict[str, pa.Table]:
    """Every fixture table, holding only the rows recorded for `name`."""
    out = {}
    for table_name, table in TABLES.items():
        tags = table.column(TAG).combine_chunks()
        hit = pc.equal(pc.list_flatten(tags), name)
        rows = pc.unique(pc.filter(pc.list_parent_indices(tags), hit))
        out[table_name] = table.drop_columns([TAG]).take(rows)
    return out


def _duckdb(tables: dict[str, pa.Table], sql: str) -> pa.Table:
    con = duckdb.connect()
    for table_name, table in tables.items():
        con.register(table_name, table)
    return con.sql(sql).to_arrow_table()


def _batcher(tables: dict[str, pa.Table], sql: str) -> pa.Table:
    session = bt.Session()
    for table_name, table in tables.items():
        session.register(table_name, table)
    return session.sql(sql).collect()


def _named_like(out: pa.Table, reference: pa.Table) -> pa.Table:
    """`out` under `reference`'s column names, once the two agree up to spelling and order.

    A derived column with no alias has no name in the query, so each engine invents one:
    q85's ``substring(r_reason_desc, 1, 20)`` is ``main."substring"(r_reason_desc, 1, 20)``
    in DuckDB. `benchmarks/harness/names.py` is the one definition of what such spellings
    share, and the benchmark gate compares names through it too.
    """
    assert canonical_names(out) == canonical_names(reference)
    return out.rename_columns(reference.column_names)


def _edited(name: str) -> str:
    sql, edit = QUERIES[name], FIXTURES[name]["mutation"]
    start, end = edit["offset"], edit["offset"] + len(edit["from"])
    assert sql[start:end] == edit["from"], f"{name}: the vendored query no longer has the edit"
    return sql[:start] + edit["to"] + sql[end:]


def test_every_recorded_query_has_rows_in_the_fixture() -> None:
    tagged = {
        name for table in TABLES.values() for name in pc.list_flatten(table.column(TAG)).to_pylist()
    }
    assert FIXTURES, "fixtures.json records no query"
    assert tagged == set(FIXTURES)
    assert set(FIXTURES) <= set(QUERIES)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_query_matches_duckdb_on_rows_it_returns(name: str) -> None:
    sql, tables = QUERIES[name], _tables(name)
    reference = _duckdb(tables, sql)
    assert reference.num_rows > 0
    assert any(column.null_count < len(column) for column in reference.columns)
    assert_same_for_query(_named_like(_batcher(tables, sql), reference), reference, sql)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_the_comparison_fails_on_the_recorded_edit(name: str) -> None:
    sql, edited, tables = QUERIES[name], _edited(name), _tables(name)
    out, reference = _batcher(tables, edited), _duckdb(tables, sql)
    edited_reference = _duckdb(tables, edited)
    assert_same_for_query(_named_like(out, edited_reference), edited_reference, edited)
    # By position: the edit can rename an unaliased column, and only the rows may count here.
    renamed = out.rename_columns(reference.column_names)
    with pytest.raises(AssertionError):
        assert_same_for_query(renamed, reference, sql)
