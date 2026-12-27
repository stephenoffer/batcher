"""Plan-shape tests for `aggregate_before_single_row_cross_join`.

A grouped aggregate over a cross join to a one-row relation (a scalar CTE) is computed on the
other input first, and the one row is joined to its groups. These pin when the rule fires and
when it must not; `tests/differential/test_diff_aggregate_before_single_row_cross_join.py`
proves the rewritten plans return what DuckDB returns.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher import kyber
from batcher.config import active_config
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.registry import DEFAULT_REGISTRY
from batcher.kyber.rules.agg_pushdown import aggregate_before_single_row_cross_join
from batcher.kyber.stats.estimator import StatsEstimator
from batcher.plan.logical import Aggregate, Join, LogicalPlan, Project
from batcher.plan.logical.transforms import is_cartesian_key_pair
from batcher.plan.visitor import walk

pytestmark = pytest.mark.unit

_SALES = pa.table({"cust": [1, 1, 2, 3, 3, 3], "v": [5.0, 1.0, 4.0, 2.0, 2.0, 2.0]})
_OTHER = pa.table({"w": [3.0, 9.0, 7.0]})

# TPC-DS q23's `best_ss_customer`, reduced: each customer's total against a global maximum.
_BEST = (
    "SELECT cust, sum(v) AS total FROM sales, (SELECT max(w) AS m FROM other) mx"
    " GROUP BY cust HAVING sum(v) > 0.5 * max(m)"
)


def _optimized(query: str) -> LogicalPlan:
    session = bt.Session()
    session.register("sales", bt.from_arrow(_SALES))
    session.register("other", bt.from_arrow(_OTHER))
    ds = session.sql(query)
    return kyber.optimize_logical(ds._plan, sources=list(ds._sources))


def _cross_joins(plan: LogicalPlan) -> list[Join]:
    return [
        n
        for n in walk(plan)
        if isinstance(n, Join)
        and n.left_keys
        and all(
            is_cartesian_key_pair(n.left, lk, n.right, rk)
            for lk, rk in zip(n.left_keys, n.right_keys, strict=True)
        )
    ]


def _groups_by_cust(node: LogicalPlan) -> bool:
    while isinstance(node, Project):
        node = node.input
    return isinstance(node, Aggregate) and [k.alias for k in node.group_keys] == ["cust"]


def _grouped_below_the_cross_join(plan: LogicalPlan) -> bool:
    """Whether the `cust` grouping is an input of a cross join rather than sitting above one."""
    return any(_groups_by_cust(j.left) or _groups_by_cust(j.right) for j in _cross_joins(plan))


def _aggregate_on_the_cross_join(plan: LogicalPlan, keys: list[str]) -> bool:
    """Whether an aggregate grouped by `keys` still reads a cross join directly: not rewritten."""
    crosses = {id(j) for j in _cross_joins(plan)}
    return any(
        isinstance(n, Aggregate)
        and [k.alias for k in n.group_keys] == keys
        and id(n.input) in crosses
        for n in walk(plan)
    )


def test_rule_registered():
    assert "aggregate_before_single_row_cross_join" in {r.name for r in DEFAULT_REGISTRY.rules()}


def test_groups_before_the_cross_join():
    plan = _optimized(_BEST)
    assert _cross_joins(plan), "the scalar CTE must still be cross-joined in"
    assert _grouped_below_the_cross_join(plan)
    assert plan.available_columns() == ["cust", "total"]


def test_reading_the_one_row_column_in_the_select_still_groups_first():
    plan = _optimized(
        "SELECT cust, sum(v) AS total, max(m) AS hi, min(m) AS lo"
        " FROM sales, (SELECT max(w) AS m FROM other) mx GROUP BY cust"
    )
    assert _grouped_below_the_cross_join(plan)


def test_no_fire_when_the_aggregate_counts_the_one_row_column():
    """`sum(m)` over a group is `m` times its row count, not `m`: it cannot become the column."""
    plan = _optimized(
        "SELECT cust, sum(m) AS s FROM sales, (SELECT max(w) AS m FROM other) mx GROUP BY cust"
    )
    assert _aggregate_on_the_cross_join(plan, ["cust"])


def test_no_fire_on_a_global_aggregate():
    """Over no rows a global `max(m)` is null, where the rewrite would return `m`."""
    plan = _optimized(
        "SELECT sum(v) AS s, max(m) AS hi FROM sales, (SELECT max(w) AS m FROM other) mx"
    )
    assert _aggregate_on_the_cross_join(plan, [])


def test_no_fire_when_the_other_side_has_many_rows():
    """A grouped subquery is not one row, so the join may multiply the groups' rows."""
    plan = _optimized(
        "SELECT cust, sum(v) AS total, max(m) AS hi FROM sales,"
        " (SELECT w, max(w) AS m FROM other GROUP BY w) mx GROUP BY cust"
    )
    assert _aggregate_on_the_cross_join(plan, ["cust"])


def test_optimizing_is_deterministic_and_the_rule_idempotent():
    """Two optimizations agree, and the rule finds nothing left to do in its own output."""
    first = _optimized(_BEST)
    assert first.to_ir() == _optimized(_BEST).to_ir()
    session = bt.Session()
    session.register("sales", bt.from_arrow(_SALES))
    session.register("other", bt.from_arrow(_OTHER))
    sources = list(session.sql(_BEST)._sources)
    ctx = OptimizerContext(
        config=active_config(),
        sources=sources,
        hub=None,
        estimator=StatsEstimator(sources, learned={}),
    )
    aggregates = [n for n in walk(first) if isinstance(n, Aggregate)]
    assert aggregates
    assert all(aggregate_before_single_row_cross_join(n, ctx) is None for n in aggregates)
