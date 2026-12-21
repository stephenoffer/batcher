"""A `WHERE` that rejects an outer join's padded rows, reaching it only by pushdown, vs DuckDB.

TPC-DS q49 writes `sales LEFT JOIN returns ON (...), date_dim WHERE ret_amt > 10000 AND ...`.
The `WHERE` sits over the comma join, so it lands directly on the outer join only once pushdown
has moved it there, after the rewrite phase in which `outer_to_inner_join` used to run alone.
`outer_to_inner_join_after_pushdown` strengthens the join then. The fixture holds a sale with no
return (padded by the left join), a return under the threshold, a sale outside the month, and a
duplicated key on each side. A `WHERE` that accepts the padded rows must keep the `LEFT JOIN`.
"""

from __future__ import annotations

import pytest

import batcher as bt
from _harness import assert_same
from batcher import kyber
from batcher.plan.logical import Join
from batcher.plan.visitor import walk

pytestmark = pytest.mark.differential

_SALES = {
    "item": [1, 1, 2, 3, 4, 5, 5],
    "tick": [1, 2, 1, 1, 1, 1, 1],
    "sold": [10, 10, 11, 12, 99, 10, 10],
    "paid": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
}
# (1,1) and (5,1) return over the threshold, (1,2) under it; (2,1), (3,1), (4,1) never return.
_RETS = {
    "r_item": [1, 1, 5, 5],
    "r_tick": [1, 2, 1, 1],
    "amt": [500.0, 20.0, 700.0, 300.0],
}
_DATES = {"d_sk": [10, 11, 12, 99], "moy": [12, 12, 12, 1]}

_QUERY = """
SELECT item, sum(coalesce(amt, 0)) AS returned, sum(paid) AS paid, count(*) AS n
FROM sales LEFT OUTER JOIN rets ON (tick = r_tick AND item = r_item), dates
WHERE {where} AND sold = d_sk AND moy = 12
GROUP BY item
"""

_CASES = [
    # (the outer join's null-rejecting or null-accepting WHERE, the join type it must end as)
    ("amt > 100", "inner"),
    ("(amt > 100 OR amt IS NULL)", "left"),
]


def _sales_join_type(ds: bt.Dataset) -> str:
    plan = kyber.optimize_logical(ds._plan, sources=list(ds._sources))
    (join,) = (n for n in walk(plan) if isinstance(n, Join) and "tick" in n.left_keys)
    return join.join_type


@pytest.mark.parametrize(("where", "join_type"), _CASES)
def test_a_pushed_null_rejecting_where_matches_duckdb(duck, where, join_type):
    session = bt.Session()
    for name, data in (("sales", _SALES), ("rets", _RETS), ("dates", _DATES)):
        session.register(name, bt.from_pydict(data))
        duck.register(name, bt.from_pydict(data).collect())
    query = _QUERY.format(where=where)
    ds = session.sql(query)
    assert _sales_join_type(ds) == join_type
    got = ds.collect()
    assert got.num_rows > 0
    assert_same(got, duck.sql(query))
