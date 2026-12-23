"""A constraint pushed into every branch of a union is seen there, so it is not inferred again.

Review action KY02. TPC-DS q5 at a scale with one `store` row: statistics prove the join key
`s_store_sk = 1`, the optimizer mirrors `store_sk = 1` onto the union of sales and returns,
and pushes it into each branch as `ss_store_sk = 1` and `sr_store_sk = 1`. The constraint
analysis then stopped at the union, saw nothing there, and inferred the predicate above it
again; pushed down, deduplicated, inferred again: an A/B cycle to the iteration cap, with
"PUSHDOWN phase did not reach a fixpoint" on every such query. A union now proves what every
one of its branches proves, and declines what only some do.

Varied as the review asks: the iteration cap, nulls in the keys, the branch order, a branch
that computes its key rather than renaming it, and an outer join. Each must settle without the
warning and return DuckDB's rows.
"""

from __future__ import annotations

import logging

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col
from batcher.config import option_context

pytestmark = pytest.mark.differential

_WARNING = "did not reach a fixpoint"


@pytest.fixture
def tables(duck):
    data = {
        "sales": pa.table(
            {
                "ss_store_sk": pa.array([1, 2, 1, None], pa.int64()),
                "ss_date": pa.array([10, 11, 10, 12], pa.int64()),
                "v": [1.0, 2.0, 3.0, 4.0],
            }
        ),
        "rets": pa.table(
            {
                "sr_store_sk": pa.array([1, 2, None], pa.int64()),
                "sr_date": pa.array([10, 12, 11], pa.int64()),
                "v": [5.0, 6.0, 7.0],
            }
        ),
        "dates": pa.table({"d_date_sk": [10, 11, 12], "d_year": [2000, 2000, 2001]}),
        # One store row: its key is provably constant, which is what starts the inference.
        "store": pa.table({"s_store_sk": pa.array([1], pa.int64()), "s_id": ["a"]}),
    }
    for name, table in data.items():
        duck.register(name, table)
    return {name: bt.from_arrow(table) for name, table in data.items()}


def _union(t, *, swapped: bool, computed: bool):
    sales_key = col("ss_store_sk") + 0 if computed else col("ss_store_sk")
    sales = t["sales"].select(store_sk=sales_key, date_sk=col("ss_date"), v=col("v"))
    rets = t["rets"].select(store_sk=col("sr_store_sk"), date_sk=col("sr_date"), v=col("v"))
    return rets.union(sales) if swapped else sales.union(rets)


def _union_sql(*, swapped: bool, computed: bool) -> str:
    sales_key = "ss_store_sk + 0" if computed else "ss_store_sk"
    sales = f"SELECT {sales_key} AS store_sk, ss_date AS date_sk, v FROM sales"
    rets = "SELECT sr_store_sk AS store_sk, sr_date AS date_sk, v FROM rets"
    return f"{rets} UNION ALL {sales}" if swapped else f"{sales} UNION ALL {rets}"


@pytest.mark.parametrize("iterations", [8, 30, 64])
@pytest.mark.parametrize("swapped", [False, True], ids=["sales-first", "returns-first"])
@pytest.mark.parametrize("computed", [False, True], ids=["renamed-key", "computed-key"])
@pytest.mark.parametrize("how", ["inner", "left"])
def test_the_q5_shape_settles_and_matches_duckdb(
    duck, tables, caplog, iterations, swapped, computed, how
):
    with option_context("optimizer.fixpoint_iterations", iterations):
        q = (
            _union(tables, swapped=swapped, computed=computed)
            .join(
                tables["dates"].filter(col("d_year") == 2000),
                left_on="date_sk",
                right_on="d_date_sk",
            )
            .join(tables["store"], left_on="store_sk", right_on="s_store_sk", how=how)
            .group_by("s_id")
            .agg(t=col("v").sum(), n=col("v").count())
        )
        with caplog.at_level(logging.WARNING, logger="batcher.kyber"):
            got = q.collect()
    assert [r.getMessage() for r in caplog.records if _WARNING in r.getMessage()] == []
    union_sql = _union_sql(swapped=swapped, computed=computed)
    expected = duck.sql(
        f"SELECT s_id, sum(v) AS t, count(v) AS n FROM ({union_sql}) u "
        "JOIN dates ON date_sk = d_date_sk AND d_year = 2000 "
        f"{'LEFT ' if how == 'left' else ''}JOIN store ON store_sk = s_store_sk GROUP BY s_id"
    )
    assert_same(got, expected)


def test_without_the_union_arm_the_same_shape_cycles(tables, caplog, monkeypatch):
    """The positive control, so the absence asserted above is about the shape and the fix."""
    from batcher.kyber.rules.pushdown import constraints

    monkeypatch.setattr(constraints, "_union_constraints", lambda side, name: [])
    q = (
        _union(tables, swapped=False, computed=False)
        .join(tables["store"], left_on="store_sk", right_on="s_store_sk")
        .group_by("s_id")
        .agg(t=col("v").sum())
    )
    with caplog.at_level(logging.WARNING, logger="batcher.kyber"):
        q.explain()
    assert [r.getMessage() for r in caplog.records if _WARNING in r.getMessage()]
