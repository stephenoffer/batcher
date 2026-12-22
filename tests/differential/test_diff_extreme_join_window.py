"""A view joined to its own `min`/`max`, answered as a window over the view, against DuckDB.

TPC-H q15 keeps the rows of a `revenue` view whose total equals ``(SELECT max(total) FROM
revenue)``. `extreme_join_to_window` computes the view once with ``max(total) OVER ()`` beside
it, where the plan used to run the view twice or materialize it in a stage of its own. The
fixture has two suppliers tied at the maximum, a NULL total, and a view row whose supplier is
missing; a second view puts that missing supplier at the maximum, where the answer is empty.
Two more fixtures make the maximum NaN, and a tie between -0.0 and 0.0.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import kyber
from batcher.plan.logical import Window
from batcher.plan.visitor import walk

pytestmark = pytest.mark.differential

_SALES = pa.table(
    {
        "supp": [1, 1, 2, 2, 3, 3, 4, 5, 5, 9],
        "amount": [5.0, 5.0, 4.0, 6.0, 3.0, None, 1.0, None, None, 2.0],
    }
)
# Supplier 9 sells but is missing here; supplier 6 exists and sells nothing.
_SUPPLIER = pa.table({"s_key": [1, 2, 3, 4, 5, 6], "s_name": ["a", "b", "c", "d", "e", "f"]})

_VIEW = "WITH revenue AS (SELECT supp, sum(amount) AS total FROM sales{where} GROUP BY supp)"
_QUERY = (
    _VIEW + " SELECT s_key, s_name, total FROM supplier, revenue"
    " WHERE s_key = supp AND total {op} (SELECT {func}(total) FROM revenue)"
)

_CASES = [
    # (query, whether the window form must be used)
    (_QUERY.format(where="", op="=", func="max"), True),  # suppliers 1 and 2 tie at 10
    (_QUERY.format(where="", op="=", func="min"), True),
    # Over suppliers 4, 5 and 9 the maximum is 9's, who has no supplier row: the answer is empty.
    (_QUERY.format(where=" WHERE supp >= 4", op="=", func="max"), True),
    # Not an equality: the extreme is a bound, not a match, and the join form stays.
    (_QUERY.format(where="", op=">=", func="max"), False),
    # The query reads the extreme itself: the window's column is carried up to answer it.
    (
        _VIEW.format(where="") + " SELECT s_key, total, m FROM supplier, revenue,"
        " (SELECT max(total) AS m FROM revenue) mx WHERE s_key = supp AND total = m",
        True,
    ),
]


@pytest.mark.parametrize(("query", "windowed"), _CASES)
def test_a_view_joined_to_its_own_extreme_matches_duckdb(duck, query, windowed):
    session = bt.Session()
    for name, table in (("sales", _SALES), ("supplier", _SUPPLIER)):
        session.register(name, bt.from_arrow(table))
        duck.register(name, table)
    ds = session.sql(query)
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    assert any(isinstance(n, Window) for n in walk(plan)) is windowed
    assert_same(ds.collect(), duck.sql(query))


@pytest.mark.parametrize(
    "amounts",
    [
        # Supplier 2's total is NaN, which both engines order above every number.
        [5.0, 5.0, 4.0, float("nan"), 3.0, None, 1.0, None, None, 2.0],
        # Suppliers 1 and 2 total -0.0 and 0.0, equal to each other and to the maximum.
        [-0.0, -0.0, 0.0, 0.0, -3.0, None, -1.0, None, None, -2.0],
    ],
    ids=["nan", "signed_zero"],
)
def test_an_extreme_that_is_nan_or_a_signed_zero_matches_duckdb(duck, amounts):
    sales = _SALES.set_column(1, "amount", pa.array(amounts, pa.float64()))
    query = _QUERY.format(where="", op="=", func="max")
    session = bt.Session()
    for name, table in (("sales", sales), ("supplier", _SUPPLIER)):
        session.register(name, bt.from_arrow(table))
        duck.register(name, table)
    ds = session.sql(query)
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    assert any(isinstance(n, Window) for n in walk(plan))
    got = ds.collect()
    assert got.num_rows > 0
    assert_same(got, duck.sql(query))
