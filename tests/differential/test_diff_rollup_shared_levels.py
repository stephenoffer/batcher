"""Multi-level GROUP BY computed from one shared finest aggregate matches DuckDB.

`api.multi_group` builds a `ROLLUP`/`CUBE`/`GROUPING SETS` as one aggregate at the finest
grouping, holding each aggregate's partial state, with every level merging those partials.
The edges that merging gets wrong are the ones covered here: a count over an empty input
(a sum of no partial counts is NULL, the count is 0), NULL measures (a `count(x)` must not
count them, a `mean` must not divide by them), a `mean` over integers as well as floats, a
decimal `mean` (declined, so each level aggregates on its own) and the placeholder `max(k)`
the grand total groups a key by.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same_for_query
from batcher.api import multi_group
from batcher.plan.logical import Aggregate, Join, Window
from batcher.plan.visitor import walk

pytestmark = pytest.mark.differential

_FACT = pa.table(
    {
        "k": pa.array([1, 1, 2, 2, 3, 3, 4, None], pa.int64()),
        "v": pa.array([10, None, 30, 40, None, 60, 70, 80], pa.int64()),
        "f": pa.array([1.5, 2.5, None, 4.0, 5.0, 6.5, 7.0, 8.0], pa.float64()),
        "m": pa.array(
            [Decimal("1.10"), Decimal("2.20"), None, Decimal("4.40")] * 2, pa.decimal128(9, 2)
        ),
    }
)
_DIM = pa.table(
    {
        "k": pa.array([1, 2, 3, 4], pa.int64()),
        "region": pa.array(["e", "e", "w", None]),
        "city": pa.array(["x", "y", "z", "z"]),
    }
)
_EMPTY_WHERE = "f.v > 1000"

_JOIN = "FROM fact f JOIN dim d ON f.k = d.k"
_AGGS = (
    "count(*) AS n, count(f.v) AS nv, sum(f.v) AS s, min(f.f) AS lo, max(f.v) AS hi, "
    "avg(f.v) AS av, avg(f.f) AS af"
)

_PLAIN_AGGS = "count(*) AS n, count(f) AS nf, sum(f) AS s, min(f) AS lo, max(f) AS hi, avg(f) AS af"

_RANKED = (
    "SELECT d.region, d.city, sum(f.v) AS s, grouping(d.region) + grouping(d.city) AS lvl, "
    "rank() OVER (PARTITION BY grouping(d.region) + grouping(d.city), "
    "CASE WHEN grouping(d.city) = 0 THEN d.region END ORDER BY sum(f.v) DESC) AS rk "
    f"{_JOIN} GROUP BY ROLLUP(d.region, d.city)"
)

_QUERIES = [
    f"SELECT d.region, d.city, {_AGGS} {_JOIN} GROUP BY ROLLUP(d.region, d.city)",
    f"SELECT d.region, d.city, {_AGGS} {_JOIN} GROUP BY CUBE(d.region, d.city)",
    f"SELECT d.region, d.city, {_AGGS} {_JOIN} "
    "GROUP BY GROUPING SETS ((d.region, d.city), (d.city), ())",
    # Every level empty but the grand total, which still has one row: counts must say 0.
    f"SELECT d.region, d.city, {_AGGS} {_JOIN} WHERE {_EMPTY_WHERE} "
    "GROUP BY ROLLUP(d.region, d.city)",
    # A decimal mean has no partial form here: the levels aggregate on their own.
    f"SELECT d.region, avg(f.m) AS am, sum(f.m) AS sm {_JOIN} GROUP BY ROLLUP(d.region)",
    # A window over each level (TPC-DS q70's shape): every branch is a window above its
    # aggregate, which the shared form must carry over unchanged.
    _RANKED,
    # A HAVING filter above each level's aggregate.
    f"SELECT d.region, d.city, sum(f.v) AS s {_JOIN} GROUP BY ROLLUP(d.region, d.city) "
    "HAVING count(*) > 1",
]

# A plain table, which shares the finest aggregate only once it is large enough to pay for the
# extra run; `_shared` lowers that floor so these eight rows take the shared path. Both keys
# hold genuine nulls, which a level's subtotal null must not merge with.
_PLAIN_QUERIES = [
    f"SELECT k, v, {_PLAIN_AGGS} FROM fact GROUP BY CUBE(k, v)",
    f"SELECT k, v, {_PLAIN_AGGS} FROM fact WHERE v > 1000 GROUP BY ROLLUP(k, v)",
    f"SELECT k, {_PLAIN_AGGS} FROM fact GROUP BY GROUPING SETS ((k), ())",
]


def _session() -> bt.Session:
    s = bt.Session()
    s.register("fact", _FACT)
    s.register("dim", _DIM)
    return s


@pytest.fixture
def _shared(monkeypatch):
    monkeypatch.setattr(multi_group, "_MIN_SHARED_ROW_LEVELS", 0)


@pytest.mark.parametrize("query", _QUERIES)
def test_shared_levels_match_duckdb(duck, query):
    duck.register("fact", _FACT)
    duck.register("dim", _DIM)
    got = _session().sql(query).collect()
    assert_same_for_query(got, duck.sql(query), query)


@pytest.mark.parametrize("query", _PLAIN_QUERIES)
def test_plain_shared_levels_match_duckdb(duck, query, _shared):
    duck.register("fact", _FACT)
    got = _session().sql(query).collect()
    assert_same_for_query(got, duck.sql(query), query)
    assert _shared_aggregates(_session().sql(query)._plan), "the case must take the shared path"


def _shared_aggregates(plan) -> list[Aggregate]:
    return [
        n
        for n in walk(plan)
        if isinstance(n, Aggregate)
        and any(re.fullmatch(r"__lvl_\d+", s.alias) for s in n.aggregates)
    ]


def test_the_levels_really_share_one_aggregate():
    """The positive control: without it every case above could pass on the old lowering."""
    shared = _shared_aggregates(_session().sql(_QUERIES[0])._plan)
    assert len(shared) == 3, "ROLLUP(a, b) has three levels, each reading the shared aggregate"
    assert len({id(n) for n in shared}) == 1, "the levels must read one and the same aggregate"


def test_the_finest_level_reads_the_shared_aggregate_without_regrouping(duck):
    """The level grouped by every key is one row per shared group, so it is a projection.

    ROLLUP(a, b) has three levels over the shared aggregate. Two of them merge partials in an
    aggregate of their own; the (a, b) level's groups are the shared aggregate's groups, so it
    reads them through a projection. Its answer, nulls and empty groups included, is held to
    DuckDB's by the cases above, which all take this path.
    """
    query = _QUERIES[0]
    plan = _session().sql(query)._plan
    shared = _shared_aggregates(plan)
    assert len({id(n) for n in shared}) == 1
    (finest,) = {id(n): n for n in shared}.values()
    over_finest = [n for n in walk(plan) if isinstance(n, Aggregate) and n.input is finest]
    assert len(over_finest) == 2, "only the two coarser levels re-aggregate the shared groups"
    duck.register("fact", _FACT)
    duck.register("dim", _DIM)
    assert_same_for_query(_session().sql(query).collect(), duck.sql(query), query)


@pytest.mark.parametrize(("extra", "shares"), [(0, False), (1, True)])
def test_a_plain_table_shares_once_it_pays(extra, shares):
    """No join or aggregate beneath the levels: the shared form applies past a size floor.

    It used to apply only above a join or an aggregate, so a `CUBE` over a plain table grouped
    the whole input once per level: eight full group-bys for a three-key cube over 6M rows.
    Below the floor, the extra engine run the shared aggregate costs outweighs the re-reads it
    saves, and each level groups the input on its own.
    """
    # CUBE(k, v) has four levels, so three re-reads of every row are at stake.
    rows = math.ceil(multi_group._MIN_SHARED_ROW_LEVELS / 3) - 1 + extra
    table = pa.table({"k": np.arange(rows) % 7, "v": np.arange(rows) % 5})
    s = bt.Session()
    s.register("t", table)
    shared = _shared_aggregates(s.sql("SELECT k, v, sum(v) AS s FROM t GROUP BY CUBE(k, v)")._plan)
    if shares:
        assert len(shared) == 4, "CUBE(k, v) has four levels, each reading the shared aggregate"
        assert len({id(n) for n in shared}) == 1
    else:
        assert shared == []


def test_windowed_levels_share_one_aggregate():
    """The windowed levels read the shared aggregate too, not three copies of the join."""
    plan = _session().sql(_RANKED)._plan
    assert any(isinstance(n, Window) for n in walk(plan)), "the case must carry its window"
    shared = _shared_aggregates(plan)
    assert len(shared) == 3 and len({id(n) for n in shared}) == 1
    joins = {id(n) for n in walk(plan) if isinstance(n, Join)}
    assert len(joins) == 1, "the join runs once, under the shared aggregate"
