"""Joining on an implied equality returns what the written equalities return.

Join reordering now adds an edge between two tables a chain of written equalities makes equal
(`order._with_implied_edges`): q9's `part` and `partsupp` through `l_partkey`, q5's `customer`
and `nation` through `s_nationkey`. Every key column here holds NULLs, duplicates and values
the other tables lack, which is where an inferred equality could keep or drop a row the
written ones would not.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same

pytestmark = pytest.mark.differential

pytest.importorskip("duckdb")

_N = 3_000
_LINEITEM = pa.table(
    {
        "l_partkey": [None if i % 97 == 0 else i % 60 for i in range(_N)],
        "l_suppkey": [None if i % 89 == 0 else i % 9 for i in range(_N)],
        "l_qty": [float(i % 13) for i in range(_N)],
    }
)
_PART = pa.table(
    {
        "p_partkey": [None, *range(50), 7, 7],
        "p_name": [
            "green x",
            *(f"green {i}" if i % 3 else "blue" for i in range(50)),
            "green",
            "x",
        ],
    }
)
_PARTSUPP = pa.table(
    {
        "ps_partkey": [None, *(p for p in range(55) for _ in range(4))],
        "ps_suppkey": [3, *(s for _ in range(55) for s in (0, 2, 4, None))],
        "ps_cost": [9.0, *(float(i % 11) for i in range(220))],
    }
)
_SUPPLIER = pa.table(
    {"s_suppkey": [None, *range(8)], "s_nationkey": [1, 0, 1, 2, 0, None, 1, 2, 2]}
)
_NATION = pa.table({"n_nationkey": [0, 1, 2, None], "n_name": ["a", "b", "c", "d"]})
_CUSTOMER = pa.table(
    {
        "c_custkey": list(range(40)),
        "c_nationkey": [None if c % 7 == 0 else c % 3 for c in range(40)],
    }
)
_ORDERS = pa.table({"o_orderkey": list(range(300)), "o_custkey": [o % 45 for o in range(300)]})
_LINEORDER = pa.table(
    {
        "lo_orderkey": [i % 320 for i in range(_N)],
        "lo_suppkey": [None if i % 50 == 0 else i % 9 for i in range(_N)],
    }
)
_TABLES = {
    "lineitem": _LINEITEM,
    "part": _PART,
    "partsupp": _PARTSUPP,
    "supplier": _SUPPLIER,
    "nation": _NATION,
    "customer": _CUSTOMER,
    "orders": _ORDERS,
    "lineorder": _LINEORDER,
}

_Q9 = """
SELECT n_name, p_name, sum(l_qty * ps_cost) AS amount, count(*) AS n
FROM part, supplier, lineitem, partsupp, nation
WHERE s_suppkey = l_suppkey AND ps_suppkey = l_suppkey AND ps_partkey = l_partkey
  AND p_partkey = l_partkey AND s_nationkey = n_nationkey AND p_name LIKE '%green%'
GROUP BY n_name, p_name
"""

_Q5 = """
SELECT n_name, count(*) AS n
FROM customer, orders, lineorder, supplier, nation
WHERE c_custkey = o_custkey AND lo_orderkey = o_orderkey AND lo_suppkey = s_suppkey
  AND c_nationkey = s_nationkey AND s_nationkey = n_nationkey
GROUP BY n_name
"""


@pytest.fixture
def registered(duck):
    for name, table in _TABLES.items():
        duck.register(name, table)
    return duck


@pytest.mark.parametrize("query", [_Q9, _Q5], ids=["q9_shape", "q5_shape"])
def test_an_implied_join_returns_the_written_joins_rows(registered, query):
    assert_same(bt.sql(query, **_TABLES).collect(), registered.sql(query))


def test_a_chain_through_a_narrower_type_joins_its_ends(duck):
    """The middle `k` is an int32 between two int64 columns, widened losslessly to meet them,
    so equality still chains and the two int64 ends gain an implied edge."""
    tables = {
        "a": pa.table({"k": pa.array([1, 2, 2, None, 5, 2**40], pa.int64())}),
        "b": pa.table({"k": pa.array([1, 2, 4, None, 5, 5], pa.int32())}),
        "c": pa.table({"k": pa.array([1, 2, 3, None, 5, 2**40], pa.int64()), "v": list(range(6))}),
    }
    for name, table in tables.items():
        duck.register(name, table)
    query = "SELECT a.k AS ak, c.v FROM a, b, c WHERE a.k = b.k AND b.k = c.k"
    assert_same(bt.sql(query, **tables).collect(), duck.sql(query))
