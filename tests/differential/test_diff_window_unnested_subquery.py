"""A correlated MIN/MAX/AVG subquery over the outer query's own tables, as a window, matches DuckDB.

TPC-H q2 compares each part's supply cost with ``(SELECT min(ps_supplycost) FROM partsupp,
supplier, nation, region WHERE p_partkey = ps_partkey AND ...)``, whose tables and filters are the
outer query's own. `scalar_sub.window_unnested` computes it as ``min(ps_supplycost) OVER
(PARTITION BY p_partkey)`` over the rows the outer query already joins, instead of joining a
second copy of those tables. Each query here is held to DuckDB, and to whether the window was
used: q2's shape and its variants must take it; a subquery whose rows differ from the outer's
must keep the keyed join, and still answer correctly. TPC-H q17 is the same shape over an average
inside arithmetic, ``0.2 * avg(l_quantity)``: a mean, like an extreme, is unmoved by an outer
table that repeats every row of a key equally, where a sum or a count is multiplied.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same_for_query

pytestmark = pytest.mark.differential

_TABLES = {
    "part": pa.table(
        {
            "p_partkey": list(range(1, 41)),
            "p_size": [15 if i % 3 else 7 for i in range(1, 41)],
            "p_type": ["SMALL BRASS" if i % 4 else "LARGE TIN" for i in range(1, 41)],
        }
    ),
    "supplier": pa.table(
        {
            "s_suppkey": list(range(1, 13)),
            "s_nationkey": [i % 5 for i in range(1, 13)],
            "s_acctbal": [float(i * 37 % 101) for i in range(1, 13)],
        }
    ),
    "partsupp": pa.table(
        {
            "ps_partkey": [p for p in range(1, 41) for _ in range(4)],
            "ps_suppkey": [(p * 7 + k * 5) % 12 + 1 for p in range(1, 41) for k in range(4)],
            # Ties for the minimum, and a few NULL costs, which MIN skips.
            "ps_supplycost": [
                None if (p + k) % 11 == 0 else float((p * 3 + k * 7) % 9)
                for p in range(1, 41)
                for k in range(4)
            ],
        }
    ),
    "nation": pa.table({"n_nationkey": list(range(5)), "n_regionkey": [0, 1, 0, 1, 2]}),
    "region": pa.table({"r_regionkey": [0, 1, 2], "r_name": ["EUROPE", "ASIA", "AFRICA"]}),
    # Several rows per part: an outer table that repeats a key without moving an extreme.
    "tag": pa.table(
        {"t_partkey": [p for p in range(1, 41) for _ in range(2)], "t_label": ["a", "b"] * 40}
    ),
}

_JOINS = (
    "p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND s_nationkey = n_nationkey "
    "AND n_regionkey = r_regionkey AND r_name = 'EUROPE'"
)
_INNER = (
    "SELECT {item} FROM partsupp, supplier, nation, region "
    "WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey AND s_nationkey = n_nationkey "
    "AND n_regionkey = r_regionkey AND r_name = 'EUROPE'{extra}"
)
_OUTER = (
    "SELECT s_acctbal, p_partkey, ps_suppkey, ps_supplycost FROM part, supplier, partsupp, nation, "
    "region{tables} WHERE {joins} AND p_size = 15 AND p_type LIKE '%BRASS'{extra} "
    "AND ps_supplycost {op} ({inner}) ORDER BY s_acctbal DESC, p_partkey, ps_suppkey"
)


def _query(
    agg="min", op="=", inner_extra="", outer_extra="", tables="", joins=_JOINS, item=None
) -> str:
    inner = _INNER.format(item=item or f"{agg}(ps_supplycost)", extra=inner_extra)
    return _OUTER.format(tables=tables, joins=joins, extra=outer_extra, op=op, inner=inner)


#: An outer table repeating every row of each key twice.
_TAG = {"tables": ", tag", "joins": f"{_JOINS} AND t_partkey = p_partkey"}

_CASES = [
    # (query, whether the window must be used)
    (_query(), True),
    (_query(agg="max"), True),
    (_query(op="<="), True),
    (_query(tables=", tag", joins=f"{_JOINS} AND t_partkey = p_partkey"), True),
    # The outer query filters the subquery's tables further, so its rows per key are fewer.
    (_query(outer_extra=" AND ps_supplycost > 2"), False),
    # The subquery filters further than the outer query does.
    (_query(inner_extra=" AND ps_suppkey > 3"), False),
    # A mean, over the same rows, exactly as an extreme is.
    (_query(agg="avg"), True),
    # An outer table repeating each key's rows equally leaves the mean where it was...
    (_query(agg="avg", op="<=", **_TAG), True),
    # ...inside arithmetic over literals too, TPC-H q17's `0.2 * avg(l_quantity)`...
    (_query(item="0.5 * avg(ps_supplycost) + 1", op="<"), True),
    # ...but multiplies a sum and a count, which keep the keyed join.
    (_query(agg="sum", op="<=", **_TAG), False),
    (_query(item="count(ps_supplycost)", op="<="), False),
]


@pytest.fixture
def unnested(monkeypatch):
    """Whether `window_unnested` rewrote the query: one entry per call, True when it did."""
    from batcher._sql.parser.subquery import scalar_sub

    calls: list[bool] = []
    real = scalar_sub.window_unnested

    def spy(*args, **kwargs):
        out = real(*args, **kwargs)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(scalar_sub, "window_unnested", spy)
    return calls


@pytest.mark.parametrize(("query", "windowed"), _CASES)
def test_a_correlated_extreme_matches_duckdb(duck, unnested, query, windowed):
    session = bt.Session()
    for name, table in _TABLES.items():
        session.register(name, bt.from_arrow(table))
        duck.register(name, table)
    got = session.sql(query).collect()
    assert any(unnested) is windowed
    assert_same_for_query(got, duck.sql(query), query)
