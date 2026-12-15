"""Set-operation differential tests vs DuckDB — the DISTINCT and the ALL forms.

The ALL forms carry multiplicity (``INTERSECT ALL`` keeps a row min(l, r) times,
``EXCEPT ALL`` keeps it max(l - r, 0) times), which a plain membership test cannot
express. These pin that multiplicity — and the NULL-compares-equal set semantics —
against the oracle, along with how a chain of three operands is grouped.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same, assert_same_ordered

# (left rows, right rows) — duplicates, disjoint, nulls, and a right side that
# subtracts more copies than the left has.
_DATA = [
    ([1, 1, 2, 3], [1, 3]),
    ([1, 1, 2], [1, 1, 3]),
    ([1, None, None, 2], [None, 2]),
    ([5, 5, 5], [5]),
    ([1, 2], [3, 4]),
    ([1], [1, 1, 1]),
]

_OPS = ["UNION", "UNION ALL", "INTERSECT", "INTERSECT ALL", "EXCEPT", "EXCEPT ALL"]


@pytest.mark.differential
@pytest.mark.parametrize("op", _OPS)
@pytest.mark.parametrize("left,right", _DATA)
def test_diff_setop(duck, op, left, right):
    lt, rt = pa.table({"x": left}), pa.table({"x": right})
    duck.register("l", lt)
    duck.register("r", rt)
    query = f"SELECT x FROM l {op} SELECT x FROM r"
    got = bt.sql(query, l=bt.from_arrow(lt), r=bt.from_arrow(rt)).collect()
    assert_same(got, duck.sql(query))


@pytest.mark.differential
@pytest.mark.parametrize("op", _OPS)
def test_diff_setop_multi_column(duck, op):
    """Multi-column set ops: the whole row is the key, nulls included."""
    lt = pa.table({"a": [1, 1, 2, None], "b": ["x", "x", "y", None]})
    rt = pa.table({"a": [1, None], "b": ["x", None]})
    duck.register("l", lt)
    duck.register("r", rt)
    query = f"SELECT a, b FROM l {op} SELECT a, b FROM r"
    got = bt.sql(query, l=bt.from_arrow(lt), r=bt.from_arrow(rt)).collect()
    assert_same(got, duck.sql(query))


# Three operands, chosen so the grouping is visible in the answer: `INTERSECT` binds tighter
# than `UNION` and `EXCEPT`, so `t UNION ALL u INTERSECT v` is `t UNION ALL (u INTERSECT v)`.
# Read left to right instead it was `(t UNION ALL u) INTERSECT v`, and answered [2] where
# DuckDB answers [1, 2, 2, 3].
_THREE = {
    "t": pa.table({"x": [1, 2, 3, 2]}),
    "u": pa.table({"y": [2, 3, 4, 2]}),
    "v": pa.table({"z": [2, 5]}),
}


@pytest.mark.differential
@pytest.mark.parametrize(
    "query",
    [
        "SELECT x FROM t UNION ALL SELECT y FROM u INTERSECT SELECT z FROM v",
        "SELECT x FROM t EXCEPT SELECT y FROM u INTERSECT SELECT z FROM v",
        "SELECT x FROM t UNION SELECT y FROM u INTERSECT SELECT z FROM v",
        "SELECT x FROM t UNION ALL SELECT y FROM u INTERSECT ALL SELECT z FROM v",
        "SELECT x FROM t EXCEPT ALL SELECT y FROM u INTERSECT ALL SELECT z FROM v",
        # Left-associative where the precedence is equal, and where INTERSECT comes first.
        "SELECT x FROM t UNION ALL SELECT y FROM u EXCEPT SELECT z FROM v",
        "SELECT x FROM t INTERSECT SELECT y FROM u UNION ALL SELECT z FROM v",
        # Parentheses override the precedence.
        "(SELECT x FROM t UNION ALL SELECT y FROM u) INTERSECT SELECT z FROM v",
    ],
)
def test_diff_setop_three_operands_follow_duckdb_precedence(duck, query):
    for name, table in _THREE.items():
        duck.register(name, table)
    tables = {name: bt.from_arrow(table) for name, table in _THREE.items()}
    assert_same(bt.sql(query, **tables).collect(), duck.sql(query))


@pytest.mark.differential
def test_diff_setop_three_operands_order_and_limit_the_whole_result(duck):
    """A trailing ORDER BY / LIMIT applies to the combined result, not the last operand."""
    for name, table in _THREE.items():
        duck.register(name, table)
    tables = {name: bt.from_arrow(table) for name, table in _THREE.items()}
    query = (
        "SELECT x FROM t UNION ALL SELECT y FROM u INTERSECT SELECT z FROM v "
        "ORDER BY x DESC LIMIT 3"
    )
    assert_same_ordered(bt.sql(query, **tables).collect(), duck.sql(query))
