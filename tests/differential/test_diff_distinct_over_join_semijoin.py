"""A `DISTINCT` of one side's columns over comma-joined tables, planned as a semi join, vs DuckDB.

TPC-DS q37 and q82 group item columns over `item, inventory, date_dim, store_sales` with no
aggregate. The fact table only tests that an item sold, so the join to it is a semi join, but the
`WHERE` reaches it as join keys only after pushdown, and once joins are ordered the item columns
sit on the join's right side. `join_to_semijoin` now runs after pushdown too and takes either side.
The answers are held to DuckDB, and the plan to whether a semi join was used: a `DISTINCT` that
also reads the fact table's columns must keep the inner join.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import kyber
from batcher.plan.logical import Join
from batcher.plan.visitor import walk

pytestmark = pytest.mark.differential


def _tables() -> dict[str, pa.Table]:
    items = 60
    return {
        "item": pa.table(
            {
                "i_item_sk": list(range(items)),
                "i_item_id": [f"ITEM{i % 45:03d}" for i in range(items)],  # some ids repeat
                "i_current_price": [float(10 + i % 40) for i in range(items)],
            }
        ),
        "inventory": pa.table(
            {
                "inv_item_sk": [i % items for i in range(2_000)],
                "inv_date_sk": [i % 30 for i in range(2_000)],
                "inv_quantity_on_hand": [(i * 37) % 900 for i in range(2_000)],
            }
        ),
        "date_dim": pa.table({"d_date_sk": list(range(30)), "d_moy": [i % 12 for i in range(30)]}),
        # Sales of every third item, several rows each: an item never sold must drop out.
        "store_sales": pa.table(
            {
                "ss_item_sk": [(3 * i) % items for i in range(500)],
                "ss_quantity": [i % 7 for i in range(500)],
            }
        ),
    }


_WHERE = """
WHERE i_current_price BETWEEN 15 AND 40
  AND inv_item_sk = i_item_sk AND d_date_sk = inv_date_sk AND d_moy BETWEEN 2 AND 6
  AND inv_quantity_on_hand BETWEEN 100 AND 500 AND ss_item_sk = i_item_sk
"""
_FROM = "FROM item, inventory, date_dim, store_sales"

_CASES = [
    # (query, whether the fact table's join must be a semi join)
    (
        f"SELECT i_item_id, i_current_price {_FROM} {_WHERE} GROUP BY i_item_id, i_current_price",
        True,
    ),
    (f"SELECT DISTINCT i_item_id, i_current_price {_FROM} {_WHERE}", True),
    (f"SELECT DISTINCT i_item_id, ss_quantity {_FROM} {_WHERE}", False),
]


def _fact_join_type(ds: bt.Dataset) -> str:
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    (join,) = (
        n
        for n in walk(plan)
        if isinstance(n, Join) and "ss_item_sk" in (*n.left_keys, *n.right_keys)
    )
    return join.join_type


@pytest.mark.parametrize(("query", "semi"), _CASES)
def test_a_distinct_over_a_join_to_facts_matches_duckdb(duck, query, semi):
    session = bt.Session()
    for name, table in _tables().items():
        session.register(name, bt.from_arrow(table))
        duck.register(name, table)
    ds = session.sql(query)
    assert (_fact_join_type(ds) == "semi") is semi
    got = ds.collect()
    assert got.num_rows > 0
    assert_same(got, duck.sql(query))
