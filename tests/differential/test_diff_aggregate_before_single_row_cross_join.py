"""A grouped aggregate over a cross join to a one-row relation, grouped first, against DuckDB.

TPC-DS q23's `best_ss_customer` keeps the customers whose total passes half of a global
maximum computed in a CTE and cross-joined in. `aggregate_before_single_row_cross_join` groups
the other input first and joins the one row to its groups, turning `min`/`max` of the one-row
column into the column. The fixtures put nulls in the group key and the measure, make the
one-row value null (the maximum of nothing), empty the grouped input, write the one-row side
first, and group by an expression.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import kyber
from batcher.plan.logical import Aggregate, Join, Project
from batcher.plan.logical.transforms import is_cartesian_key_pair
from batcher.plan.visitor import walk

pytestmark = pytest.mark.differential

_SALES = pa.table(
    {
        "cust": [1, 1, 2, 3, 3, 3, None, None, 4],
        "v": [5.0, 1.0, 4.0, 2.0, 2.0, None, 7.0, 1.0, None],
        "q": [1, 2, 3, 4, 5, 6, 7, 8, 9],
    }
)
_OTHER = pa.table({"w": [3.0, 9.0, None, 7.0], "tag": ["a", "b", "c", "a"]})

_MAX = "(SELECT max(w) AS m FROM other{where}) mx"

_CASES = [
    # q23's shape: totals against half the global maximum.
    "SELECT cust, sum(v) AS total FROM sales, "
    + _MAX.format(where="")
    + " GROUP BY cust HAVING sum(v) > 0.5 * max(m)",
    # The one-row column read back, and every aggregate the rule moves.
    "SELECT cust, sum(v) AS total, count(*) AS n, count(v) AS nv, min(v) AS lo, avg(q) AS aq,"
    " max(m) AS hi, min(m) AS lo_m FROM sales, " + _MAX.format(where="") + " GROUP BY cust",
    # The maximum of no rows is null: every comparison with it is null and no group passes.
    "SELECT cust, sum(v) AS total, max(m) AS hi FROM sales, "
    + _MAX.format(where=" WHERE tag = 'zzz'")
    + " GROUP BY cust",
    "SELECT cust, sum(v) AS total FROM sales, "
    + _MAX.format(where=" WHERE tag = 'zzz'")
    + " GROUP BY cust HAVING sum(v) > 0.5 * max(m)",
    # No rows to group: no groups, whatever the one row holds.
    "SELECT cust, sum(v) AS total, max(m) AS hi FROM sales, "
    + _MAX.format(where="")
    + " WHERE q > 100 GROUP BY cust",
    # The one-row side written first, and a group key that is an expression.
    "SELECT q % 2 AS odd, sum(v) AS total, max(m) AS hi FROM "
    + _MAX.format(where="")
    + ", sales GROUP BY q % 2",
    # Two group keys, one of them nullable, and the measure an expression over both inputs'
    # columns only on the grouped side.
    "SELECT cust, q % 3 AS r, sum(v * q) AS s, max(m) AS hi FROM sales, "
    + _MAX.format(where="")
    + " GROUP BY cust, q % 3",
]


def _session() -> bt.Session:
    session = bt.Session()
    session.register("sales", bt.from_arrow(_SALES))
    session.register("other", bt.from_arrow(_OTHER))
    return session


def _grouped_below_a_cross_join(plan) -> bool:
    def grouped(node) -> bool:
        while isinstance(node, Project):
            node = node.input
        return isinstance(node, Aggregate) and bool(node.group_keys)

    return any(
        isinstance(n, Join)
        and n.left_keys
        and all(
            is_cartesian_key_pair(n.left, lk, n.right, rk)
            for lk, rk in zip(n.left_keys, n.right_keys, strict=True)
        )
        and (grouped(n.left) or grouped(n.right))
        for n in walk(plan)
    )


@pytest.mark.parametrize("query", _CASES)
def test_grouping_before_a_one_row_cross_join_matches_duckdb(duck, query):
    session = _session()
    duck.register("sales", _SALES)
    duck.register("other", _OTHER)
    ds = session.sql(query)
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    assert _grouped_below_a_cross_join(plan), "the rewrite under test must have fired"
    assert_same(ds.collect(), duck.sql(query))


def test_a_sum_of_the_one_row_column_is_left_alone_and_correct(duck):
    """`sum(m)` depends on the group's row count, so the rule declines and the answer holds."""
    query = "SELECT cust, sum(m) AS s, count(*) AS n FROM sales, " + _MAX.format(where="")
    query += " GROUP BY cust"
    session = _session()
    duck.register("sales", _SALES)
    duck.register("other", _OTHER)
    ds = session.sql(query)
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    assert not _grouped_below_a_cross_join(plan)
    assert_same(ds.collect(), duck.sql(query))


def test_a_global_aggregate_over_no_rows_keeps_its_null(duck):
    """Over an empty input a global `max(m)` is null; grouping first would have returned `m`."""
    query = "SELECT sum(v) AS s, max(m) AS hi FROM sales, " + _MAX.format(where="")
    query += " WHERE q > 100"
    session = _session()
    duck.register("sales", _SALES)
    duck.register("other", _OTHER)
    assert_same(session.sql(query).collect(), duck.sql(query))
