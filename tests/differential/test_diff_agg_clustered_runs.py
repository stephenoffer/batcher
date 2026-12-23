"""Grouping a key that comes in long runs without being sorted matches DuckDB.

``bc_runtime::agg::group::runs`` groups a key by its runs of equal adjacent values. A sorted
key's runs are its groups; a key that is only *clustered* -- long runs in no order, the same
value recurring in a later run -- is grouped by hashing one row per run and giving the run that
row's group. ``test_diff_agg_sorted_input.py`` covers the first; this covers the second, where
the danger is a recurring value split into two groups.

The shapes are built so each morsel's runs average at least the 16 rows the clustered path
asks for and break the order inside the first 256-row scan chunk, which is what routes them
there: ``unpivot``'s ``variable`` column (one run per melted column, in the order they were
named), a value recurring after another, string, float and composite keys, and runs of 15 and
16 rows either side of the threshold. A key with nulls declines to the hash path and is here
as the control that both paths answer alike.

A split group can hide. Over several morsels the per-morsel partials meet in ``combine``, which
regroups their keys and puts a group split inside one partial back together, so the many-morsel
cases pass even on an engine that takes clustered runs for groups; that was checked against
such an engine, where only the window case failed. The one-morsel cases are the ones it cannot
pass: a lone partial is the answer, with no merge after it.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col

# More than one 16,384-row morsel, so runs recur across morsel boundaries as well as inside
# them, and the per-morsel partials meet in `combine`.
_N = 50_000


def _blocks(pattern: list, run: int, n: int = _N) -> list:
    """`pattern` repeated as runs of `run` equal values, cut to `n` rows."""
    return [pattern[(i // run) % len(pattern)] for i in range(n)]


def _clustered_int(run: int = 40) -> pa.Table:
    """A key in runs whose values go down, up and recur: 1 comes back after 4."""
    g = _blocks([3, 1, 4, 1, 5, 9, 2, 6], run)
    return pa.table({"g": g, "x": [float(i % 97) for i in range(_N)], "i": list(range(_N))})


def _grouped(t: pa.Table, duck, key: str = "g"):
    duck.register("t", t)
    expected = duck.sql(f"SELECT {key}, sum(x) AS s, count(x) AS n FROM t GROUP BY {key}")
    ds = bt.from_arrow(t).group_by(*key.split(", ")).agg(s=col("x").sum(), n=col("x").count())
    return ds, expected


def test_unpivot_then_group_by_the_variable(duck):
    """The shape that motivated the path: four runs per batch, named in no order."""
    on = ["quantity", "extendedprice", "discount", "tax"]
    t = pa.table(
        {
            "k": list(range(_N)),
            **{m: [float((i * (j + 3)) % 101) for i in range(_N)] for j, m in enumerate(on)},
        }
    )
    duck.register("t", t)
    out = (
        bt.from_arrow(t)
        .unpivot(index="k", on=on)
        .group_by("variable")
        .agg(s=col("value").sum(), n=col("value").count())
        .collect()
    )
    expected = duck.sql(
        "SELECT variable, sum(value) AS s, count(*) AS n FROM "
        f"(UNPIVOT t ON {', '.join(on)} INTO NAME variable VALUE value) GROUP BY variable"
    )
    assert_same(out, expected)


def test_a_value_that_recurs_in_a_later_run_is_one_group(duck):
    ds, expected = _grouped(_clustered_int(), duck)
    assert_same(ds.collect(), expected)


@pytest.mark.parametrize(
    "pattern",
    [[3, 1, 4, 1, 5, 9, 2, 6], ["delta", "alpha", "charlie", "alpha", "bravo"]],
    ids=["int", "string"],
)
def test_a_recurring_value_in_one_morsel_is_one_group(duck, pattern):
    """One morsel, so its partial is the result and nothing downstream merges a split group."""
    n = 10_000
    t = pa.table({"g": _blocks(pattern, 40, n), "x": [float(i % 97) for i in range(n)]})
    ds, expected = _grouped(t, duck)
    assert_same(ds.collect(), expected)


def test_runs_either_side_of_the_threshold(duck):
    """Runs of 15 decline to the hash path and runs of 16 take the run path; both are right."""
    for run in (15, 16):
        ds, expected = _grouped(_clustered_int(run), duck)
        assert_same(ds.collect(), expected)


def test_a_clustered_string_key(duck):
    g = _blocks(["delta", "alpha", "charlie", "alpha", "bravo"], 200)
    ds, expected = _grouped(pa.table({"g": g, "x": [float(i % 11) for i in range(_N)]}), duck)
    assert_same(ds.collect(), expected)


def test_a_clustered_float_key_with_both_zeros_and_nan(duck):
    """-0.0 and 0.0 are one group, every NaN another, though their runs are far apart."""
    g = _blocks([0.0, 1.5, -0.0, float("nan"), 1.5, float("nan")], 30)
    t = pa.table({"g": pa.array(g, pa.float64()), "x": [float(i % 7) for i in range(_N)]})
    ds, expected = _grouped(t, duck)
    assert_same(ds.collect(), expected)


def test_a_clustered_composite_key(duck):
    pairs = _blocks([(2, 1), (1, 1), (2, 1), (1, 2), (3, 0)], 50)
    t = pa.table(
        {
            "a": [p[0] for p in pairs],
            "b": [p[1] for p in pairs],
            "x": [float(i % 5) for i in range(_N)],
        }
    )
    ds, expected = _grouped(t, duck, key="a, b")
    assert_same(ds.collect(), expected)


def test_a_clustered_key_with_nulls_takes_the_hash_path_and_agrees(duck):
    g = _blocks([None, 1, None, 2], 30)
    t = pa.table({"g": pa.array(g, pa.int64()), "x": [float(i % 3) for i in range(_N)]})
    ds, expected = _grouped(t, duck)
    assert_same(ds.collect(), expected)


def test_clustered_distinct(duck):
    """DISTINCT shares `assign_groups`, so it reaches the clustered path too."""
    t = _clustered_int()
    duck.register("t", t)
    assert_same(
        bt.from_arrow(t).select("g").distinct().collect(), duck.sql("SELECT DISTINCT g FROM t")
    )


def test_clustered_window_partition(duck):
    t = _clustered_int()
    duck.register("t", t)
    out = (
        bt.from_arrow(t)
        .with_columns(s=col("x").sum().over(partition_by="g"))
        .select("i", "g", "s")
        .collect()
    )
    assert_same(out, duck.sql("SELECT i, g, sum(x) OVER (PARTITION BY g) AS s FROM t"))


def test_clustered_key_streamed_and_spilled(duck):
    """The streaming fold and the spilling collect cut the runs at their own batch boundaries."""
    ds, expected = _grouped(_clustered_int(), duck)
    streamed = pa.Table.from_batches(list(ds.iter_batches()))
    assert_same(streamed, expected)
    assert_same(ds.collect(num_partitions=4), expected)
