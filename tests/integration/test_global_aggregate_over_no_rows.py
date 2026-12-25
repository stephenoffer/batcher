"""A keyless aggregate over a distributed join that matched nothing is one row, not none.

`SELECT count(*)` over an empty relation is one row. The distributed join aggregates answered
with a zero-row table when no worker produced a partial, so a caller reading the first row of
a count got none.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from _harness import assert_same, assert_tables_equal

pytestmark = pytest.mark.integration

bt = pytest.importorskip("batcher")
duckdb = pytest.importorskip("duckdb")
pytest.importorskip("ray", reason="the distributed path needs Ray")

LEFT = pa.table({"k": pa.array(range(2_000)), "v": pa.array(range(2_000))})
#: No key of `LEFT` appears here, which statistics on the key alone could prove, and a filter
#: that no row passes, which they cannot.
RIGHT = pa.table({"k": pa.array(range(50)), "w": pa.array(range(50))})


@pytest.mark.parametrize("transport", ["flight", "disk"])
@pytest.mark.parametrize("how", ["inner", "semi"])
@pytest.mark.parametrize("empty", ["build", "probe", "no_match"])
def test_a_global_aggregate_over_an_empty_join_is_one_row(transport, how, empty):
    left, right = LEFT, RIGHT
    if empty == "build":
        right = RIGHT.slice(0, 0)
    elif empty == "probe":
        left = LEFT.slice(0, 0)
    else:
        right = RIGHT.set_column(0, "k", pa.array(range(100_000, 100_050)))
    duck = duckdb.connect()
    duck.register("l", left)
    duck.register("r", right)
    ds = (
        bt.from_arrow(left)
        .join(bt.from_arrow(right), on="k", how=how)
        .agg(n=bt.count(), s=bt.col("v").sum())
    )
    got = ds.collect(distributed=True, num_workers=2, transport=transport)
    assert got.num_rows == 1
    assert_tables_equal(got, ds.collect(distributed=False))
    op = "SEMI JOIN" if how == "semi" else "JOIN"
    assert_same(got, duck.sql(f"SELECT count(*) AS n, sum(v) AS s FROM l {op} r USING (k)"))
