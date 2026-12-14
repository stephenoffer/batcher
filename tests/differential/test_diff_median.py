"""MEDIAN aggregate (exact, mergeable list-state) differential tests vs DuckDB."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _harness import assert_same
from batcher import col


@pytest.fixture
def t(duck):
    rng = np.random.default_rng(0)
    tbl = pa.table(
        {
            "k": (np.arange(400) % 5).astype("int64"),
            "v": rng.integers(0, 100, 400).astype("int64"),
            "f": rng.normal(0, 1, 400),
        }
    )
    duck.register("t", tbl)
    return tbl


def test_median_grouped(duck, t):
    out = bt.from_arrow(t).group_by("k").agg(m=col("v").median(), mf=col("f").median()).collect()
    assert_same(out, duck.sql("SELECT k, median(v) m, median(f) mf FROM t GROUP BY k"))


def test_median_global(duck, t):
    out = bt.from_arrow(t).group_by().agg(m=col("v").median()).collect()
    assert_same(out, duck.sql("SELECT median(v) m FROM t"))


def test_mixed_value_list_and_constant_state_aggregates(duck, t):
    # A value-list aggregate (median) mixed with constant-state aggregates
    # (sum/count) and another value-list (n_unique) — the shape that falls to the
    # grace path. Must match DuckDB across columns.
    out = (
        bt.from_arrow(t)
        .group_by("k")
        .agg(
            m=col("v").median(), s=col("v").sum(), n=col("v").count(), nd=col("v").count_distinct()
        )
        .collect()
    )
    assert_same(
        out,
        duck.sql(
            "SELECT k, median(v) m, sum(v) s, count(v) n, count(DISTINCT v) nd FROM t GROUP BY k"
        ),
    )


def test_mixed_aggregates_under_forced_spill(duck, t):
    # Force the out-of-core path with a tiny memory budget and confirm a mixed
    # value-list + constant-state aggregate still matches DuckDB — the end-to-end
    # guard for the mixed-aggregate spill contract.
    import dataclasses

    from batcher.config import active_config, config_context

    cfg = active_config()
    spill_cfg = cfg.replace(memory=dataclasses.replace(cfg.memory, max_memory_bytes=4096))
    with config_context(spill_cfg):
        out = bt.from_arrow(t).group_by("k").agg(m=col("v").median(), s=col("v").sum()).collect()
    assert_same(out, duck.sql("SELECT k, median(v) m, sum(v) s FROM t GROUP BY k"))


def test_median_even_and_odd_counts(duck):
    tbl = pa.table({"k": [1, 1, 1, 1, 2, 2, 2], "v": [4, 2, 3, 1, 3, 1, 2]})
    duck.register("e", tbl)
    out = bt.from_arrow(tbl).group_by("k").agg(m=col("v").median()).collect()
    assert_same(out, duck.sql("SELECT k, median(v) m FROM e GROUP BY k"))


def test_median_via_sql(duck, t):
    q = "SELECT k, median(v) AS m FROM t GROUP BY k"
    assert_same(bt.sql(q, t=t).collect(), duck.sql(q))


def _skewed_with_nulls():
    """A hot key (75% of rows) plus ~10% null values and an all-null group — the
    shape that makes the exact per-group value list exceed a tight memory budget."""
    rng = np.random.default_rng(3)
    n = 20000
    k = np.concatenate([np.zeros(15000, "int64"), rng.integers(1, 50, n - 15000).astype("int64")])
    vals = rng.integers(0, 1000, n).astype("float64")
    v = pa.array(vals, mask=rng.random(n) < 0.1)  # ~10% NULL (Arrow nulls, not NaN)
    # An all-null group (key 99) whose median must come back NULL.
    k = np.concatenate([k, np.full(60, 99, "int64")])
    v = pa.concat_arrays([v, pa.array(np.zeros(60), mask=np.ones(60, bool))])
    return pa.table({"k": k, "v": v})


# A memory cap small enough that the per-group value list spills, forcing the bounded
# out-of-core median/quantile path (a hot key is computed on disk).
def _tight_cap():
    from batcher.config import Config, MemoryConfig

    return Config().replace(memory=MemoryConfig(max_memory_bytes=1 << 14))


def test_median_grouped_spilled(duck):
    from batcher.config import config_context

    tbl = _skewed_with_nulls()
    duck.register("s", tbl)
    with config_context(_tight_cap()):
        out = bt.from_arrow(tbl).group_by("k").agg(m=col("v").median()).collect()
    assert_same(out, duck.sql("SELECT k, median(v) m FROM s GROUP BY k"))


@pytest.mark.parametrize("p", [0.1, 0.25, 0.5, 0.9])
def test_quantile_grouped_spilled(duck, p):
    from batcher.config import config_context

    tbl = _skewed_with_nulls()
    duck.register("s", tbl)
    with config_context(_tight_cap()):
        out = bt.from_arrow(tbl).group_by("k").agg(q=col("v").quantile(p)).collect()
    assert_same(out, duck.sql(f"SELECT k, quantile_cont(v, {p}) q FROM s GROUP BY k"))


def test_median_global_spilled(duck):
    from batcher.config import config_context

    tbl = _skewed_with_nulls()
    duck.register("s", tbl)
    with config_context(_tight_cap()):
        out = bt.from_arrow(tbl).group_by().agg(m=col("v").median()).collect()
    assert_same(out, duck.sql("SELECT median(v) m FROM s"))


def test_median_partition_independent():
    # Mergeability: same result whether input is one chunk or many.
    rng = np.random.default_rng(2)
    tbl = pa.table(
        {"k": (np.arange(300) % 4).astype("int64"), "v": rng.integers(0, 50, 300).astype("int64")}
    )

    def run(ds):
        return ds.group_by("k").agg(m=col("v").median()).collect().to_pylist()

    def norm(rows):
        return sorted((r["k"], r["m"]) for r in rows)

    one = run(bt.from_arrow(tbl.combine_chunks().to_batches()))
    many = run(bt.from_arrow(tbl.combine_chunks().to_batches(max_chunksize=16)))
    assert norm(one) == norm(many)


def _large(n: int, groups: int) -> pa.Table:
    """`n` floats with nulls, NaN, both zeros, infinities and duplicates, in `groups` groups.

    Each group is past the 1,048,576 values from which the engine selects ranks in parallel
    (`agg/median/select.rs`) rather than by one quickselect, so this is that path's oracle.
    """
    rng = np.random.default_rng(11)
    f = np.round(rng.normal(0, 1_000, n), 1)
    i = np.arange(n)
    f[i % 101 == 0] = np.nan
    f[i % 103 == 1] = -0.0
    f[i % 107 == 2] = 0.0
    f[i % 211 == 3] = np.inf
    f[i % 223 == 4] = -np.inf
    return pa.table(
        {
            "k": (i % groups).astype("int64"),
            "f": pa.array(f, mask=(i % 97 == 5)),
        }
    )


@pytest.mark.parametrize("groups", [1, 2])
def test_median_and_quantiles_of_groups_selected_in_parallel(duck, groups):
    t = _large(1_200_000 * groups, groups)
    duck.register("big", t)
    out = (
        bt.from_arrow(t)
        .group_by("k")
        .agg(
            m=col("f").median(),
            q01=col("f").quantile(0.01),
            q50=col("f").quantile(0.5),
            q90=col("f").quantile(0.9),
            q999=col("f").quantile(0.999),
            d90=col("f").quantile_disc(0.9),
        )
        .collect()
    )
    assert_same(
        out,
        duck.sql(
            "SELECT k, median(f) m, quantile_cont(f, 0.01) q01, quantile_cont(f, 0.5) q50, "
            "quantile_cont(f, 0.9) q90, quantile_cont(f, 0.999) q999, "
            "quantile_disc(f, 0.9) d90 FROM big GROUP BY k"
        ),
    )
