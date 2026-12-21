"""Selinger-style predicate selectivity in the cardinality estimator."""

from __future__ import annotations

import batcher as bt
from batcher import col, lit
from batcher.kyber.cardinality import CardinalityEstimator


def _rows(ds, learned=None) -> float:
    est = CardinalityEstimator(ds._sources, learned)
    return est.estimate(ds._plan).rows


def test_equality_is_selective():
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") == lit(5))
    assert _rows(ds) == 100 * 0.1


def test_not_equal_complements_equality():
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") != lit(5))
    assert abs(_rows(ds) - 90.0) < 1e-9


def test_range_selectivity():
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") > lit(5))
    assert abs(_rows(ds) - 100.0 / 3.0) < 1e-9


def test_conjunction_exponential_backoff():
    ds = bt.from_pydict({"x": list(range(100)), "y": list(range(100))}).filter(
        (col("x") == lit(5)) & (col("y") > lit(3))
    )
    # Conjuncts (0.1, 1/3) combine with exponential backoff: most selective at full
    # weight, the next dampened by a 1/2 exponent — `0.1 · (1/3)^(1/2)`. This sits
    # above the pure independence product (3.33 rows), the correlation-robust bias.
    expected = 100 * (0.1 * (1.0 / 3.0) ** 0.5)
    assert abs(_rows(ds) - expected) < 1e-9
    assert _rows(ds) > 100 * 0.1 * (1.0 / 3.0)  # backoff ≥ pure product


def test_conjunction_backoff_is_order_independent_and_damped():
    # Three conjuncts, each 0.1: pure product would be 0.001 (0.1 rows). Backoff
    # damps the tail: 0.1 · 0.1^(1/2) · 0.1^(1/4) = far less aggressive.
    base = {"x": list(range(100)), "y": list(range(100)), "z": list(range(100))}
    ds = bt.from_pydict(base).filter(
        (col("x") == lit(5)) & (col("y") == lit(5)) & (col("z") == lit(5))
    )
    expected = 100 * (0.1 * 0.1**0.5 * 0.1**0.25)
    assert abs(_rows(ds) - expected) < 1e-9
    assert _rows(ds) > 100 * 0.1**3  # strictly above the independence product


def test_disjunction_inclusion_exclusion():
    # Two *different* columns are combined by the independent-union rule 1 - (1-a)(1-b):
    # 0.1 + 0.1 - 0.1*0.1 = 0.19. (Same-column equalities instead *sum*, since they select
    # disjoint values — see test_disjunction_same_column_sums.)
    data = {"x": list(range(100)), "y": list(range(100))}
    ds = bt.from_pydict(data).filter((col("x") == lit(5)) | (col("y") == lit(6)))
    assert abs(_rows(ds) - 19.0) < 1e-9


def test_disjunction_same_column_sums():
    # `x = 5 OR x = 6` cannot both hold, so the union is the sum 0.1 + 0.1 = 0.2 — the same
    # as `x IN (5, 6)`, not the inclusion-exclusion 0.19 that assumes independent events.
    ds = bt.from_pydict({"x": list(range(100))}).filter((col("x") == lit(5)) | (col("x") == lit(6)))
    assert abs(_rows(ds) - 20.0) < 1e-9


def test_negation_complements():
    ds = bt.from_pydict({"x": list(range(100))}).filter(~(col("x") > lit(5)))
    assert abs(_rows(ds) - 100 * (1.0 - 1.0 / 3.0)) < 1e-9


def test_learned_ndv_sharpens_equality():
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") == lit(5))
    # With a known 50 distinct values, equality keeps ~1/50 of rows.
    assert _rows(ds, learned={"__column_ndv__": {"x": 50}}) == 100 * (1.0 / 50.0)


def test_mcv_sharpens_equality_on_skew_value():
    # A heavy value (60% of rows) — far from the uniform 1/ndv. The measured MCV
    # frequency is used directly, so `x == 5` keeps 60% of rows, not 1/ndv.
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") == lit(5))
    learned = {"__column_mcv__": {"x": {"5": 0.6}}, "__column_ndv__": {"x": 50}}
    assert abs(_rows(ds, learned=learned) - 60.0) < 1e-9


def test_mcv_only_applies_to_listed_value_else_falls_to_residual_uniform():
    # `x == 7` is not a most-common-value, so it does not get an MCV frequency — but it does
    # not get the whole column's `1/ndv` either. The MCV table says the listed values already
    # took 60% of the mass, so the other 49 distinct values share the remaining 40%:
    # (1 - 0.6) / (50 - 1) per value, well below the uniform 1/50. Pricing an unlisted value
    # at 1/ndv double-counts the skew the table exists to record.
    learned = {"__column_mcv__": {"x": {"5": 0.6}}, "__column_ndv__": {"x": 50}}
    unlisted = bt.from_pydict({"x": list(range(100))}).filter(col("x") == lit(7))
    residual = (1.0 - 0.6) / (50.0 - 1.0)
    assert abs(_rows(unlisted, learned=learned) - 100 * residual) < 1e-9
    # And with no measured skew at all the estimate is exactly the uniform 1/ndv.
    no_mcv = {"__column_ndv__": {"x": 50}}
    assert abs(_rows(unlisted, learned=no_mcv) - 100 * (1.0 / 50.0)) < 1e-9


def test_mcv_complements_under_not_equal():
    # `x != 5` keeps the complement of the heavy value's frequency: 1 - 0.6 = 0.4.
    ds = bt.from_pydict({"x": list(range(100))}).filter(col("x") != lit(5))
    learned = {"__column_mcv__": {"x": {"5": 0.6}}}
    assert abs(_rows(ds, learned=learned) - 40.0) < 1e-9


def test_composite_join_key_ndv_is_damped():
    # A two-column join key with learned per-column ndvs 100 and 50. The classic
    # independence product would treat the key as 100*50 = 5000 distinct, but real
    # composite keys are correlated: the damped estimate is 100 · 50^(1/2) ≈ 707,
    # between the max (100) and the product (5000). Join rows ≈ |L|·|R| / ndv.
    # Inputs larger than the damped ndv so the rows-cap doesn't mask the damping.
    left = bt.from_pydict({"a": list(range(2000)), "b": list(range(2000))})
    right = bt.from_pydict({"a": list(range(2000)), "b": list(range(2000))})
    ds = left.join(right, on=["a", "b"])
    damped_ndv = 100.0 * 50.0**0.5
    rows = _rows(ds, learned={"__column_ndv__": {"a": 100.0, "b": 50.0}})
    assert abs(rows - (2000 * 2000) / damped_ndv) < 1.0
    assert rows > (2000 * 2000) / (100.0 * 50.0)  # damped ndv < product ⇒ more rows


def test_is_null_predicates():
    ds = bt.from_pydict({"x": list(range(100))})
    assert abs(_rows(ds.filter(col("x").is_null())) - 5.0) < 1e-9
    assert abs(_rows(ds.filter(col("x").is_not_null())) - 95.0) < 1e-9


def test_window_preserves_input_cardinality():
    # A Window appends columns and never changes the row count. Before the
    # cardinality branch existed, a Window fell through to `unknown_rows` (1e12),
    # poisoning cost decisions above it.
    base = bt.from_pydict({"g": [1, 1, 2] * 10, "v": list(range(30))})
    ds = base.window(
        partition_by=["g"],
        order_by=["v"],
        functions={"rn": "row_number"},
    )
    assert _rows(ds) == 30.0


def test_filter_above_window_is_not_unknown():
    # Cost above a Window must track the real input size, not the 1e12 fallback.
    base = bt.from_pydict({"g": [1, 1, 2] * 10, "v": list(range(30))})
    ds = base.window(partition_by=["g"], order_by=["v"], functions={"rn": "row_number"}).filter(
        col("v") > lit(5)
    )
    # 30 rows, range selectivity 1/3 → 10, well below `unknown_rows`.
    assert abs(_rows(ds) - 30.0 / 3.0) < 1e-9


def test_join_uses_key_ndv_when_known():
    left = bt.from_pydict({"k": list(range(200)), "a": list(range(200))})
    right = bt.from_pydict({"k": list(range(50)), "b": list(range(50))})
    ds = left.join(right, on="k")
    # |L|·|R| / max(ndv) = 200·50 / 100 = 100
    assert _rows(ds, learned={"__column_ndv__": {"k": 100}}) == 100.0
    # Without ndv, fall back to the larger side.
    assert _rows(ds) == 200.0


def test_composite_join_key_damps_combined_ndv():
    # A two-column join key: each side's distinct-combination count combines the
    # per-key ndvs with exponential backoff (correlation-robust), not a raw product.
    # With ndv 10 and 10: 10 · 10^(1/2) ≈ 31.62 (capped at each side's rows), so the
    # denominator is 31.62 and 200·50 / 31.62 ≈ 316.2.
    left = bt.from_pydict({"k1": list(range(200)), "k2": list(range(200))})
    right = bt.from_pydict({"k1": list(range(50)), "k2": list(range(50))})
    ds = left.join(right, on=["k1", "k2"])
    learned = {"__column_ndv__": {"k1": 10, "k2": 10}}
    damped = 10.0 * 10.0**0.5
    assert abs(_rows(ds, learned=learned) - (200 * 50) / damped) < 1e-6
    # Without ndv on the keys, still falls back to the larger side.
    assert _rows(ds) == 200.0


def _composite_join_rows(fk: dict, unique: dict) -> float:
    from batcher.api.source_stats import build_estimator

    ds = bt.from_pydict(fk).join(bt.from_pydict(unique), left_on=["a", "b"], right_on=["c", "d"])
    return build_estimator(ds._sources, None).estimate(ds._plan).rows


def test_a_unique_composite_key_matches_only_the_rows_whose_key_it_holds():
    """The TPC-DS q72 shape: a side unique on (c, d) holds half of each key column's values.

    Each of the 20,000 rows matches at most one, and by containment on each column a
    quarter of them find a partner: 5,000. The count used to be all 20,000, as if the
    unique side held every key, which priced q72's two-key join to `inventory` like its
    one-key join and let the search pick the one 180x larger.
    """
    fk = {"a": [i % 100 for i in range(20_000)], "b": [(i // 100) % 100 for i in range(20_000)]}
    unique = {"c": list(range(50)), "d": list(range(50))}
    assert abs(_composite_join_rows(fk, unique) - 20_000 * 0.5 * 0.5) < 1.0


def test_control_a_unique_composite_key_holding_every_key_matches_every_row():
    """TPC-H Q9's shape: `partsupp` holds every (part, supplier) `lineitem` names."""
    fk = {"a": [i % 1_000 for i in range(20_000)], "b": [i % 1_000 for i in range(20_000)]}
    unique = {"c": list(range(1_000)), "d": list(range(1_000))}
    assert _composite_join_rows(fk, unique) == 20_000


# --- a fractional sample must not shrink an unknown-size input into a real estimate ---


def test_fractional_sample_of_known_input_scales():
    from batcher.plan.logical import Sample

    base = bt.from_pydict({"a": list(range(100))})
    node = Sample(input=base._plan, n=None, fraction=0.25, seed=0)
    est = CardinalityEstimator(base._sources)
    assert est.estimate(node).rows == 25.0


def test_fractional_sample_of_unknown_input_stays_a_placeholder():
    # Scaling the `unknown_rows` placeholder down by the fraction would drop it below the
    # threshold, letting admission budget a guess and wrongly reject a small query.
    from batcher.config import active_config
    from batcher.kyber.stats import StatsEstimator
    from batcher.plan.logical import Sample

    unknown = active_config().optimizer.cardinality.unknown_rows

    class _Uncountable:  # no row_count → the estimator's unknown placeholder
        pass

    base = bt.from_pydict({"a": [1, 2, 3]})
    node = Sample(input=base._plan, n=None, fraction=0.1, seed=0)
    est = StatsEstimator([_Uncountable()])
    assert est.estimate(node).rows >= unknown


def test_fixed_count_sample_is_a_real_bound_over_unknown_input():
    from batcher.kyber.stats import StatsEstimator
    from batcher.plan.logical import Sample

    class _Uncountable:
        pass

    base = bt.from_pydict({"a": [1, 2, 3]})
    node = Sample(input=base._plan, n=7, fraction=None, seed=0)
    est = StatsEstimator([_Uncountable()])
    assert est.estimate(node).rows == 7.0


# --- partial group-key ndv: the measured keys still floor the group count ----------


def test_partial_group_key_ndv_floors_the_estimate():
    # GROUP BY (a, b) where only `a` has a measured ndv (600 over 1000 rows). Adding `b` can
    # only add groups, so the estimate must be at least `a`'s 600 — not the blunt 0.1·rows.
    ds = bt.from_pydict({"a": list(range(1000)), "b": list(range(1000))})
    ds = ds.group_by("a", "b").agg(c=col("a").count())
    learned = {"__column_ndv__": {"a": 600.0}}  # only `a` measured
    assert _rows(ds, learned=learned) >= 600.0


def test_partial_distinct_ndv_floors_the_estimate():
    # A DISTINCT over (a, b) with only `a` measured is floored the same way.
    from batcher.config import active_config
    from batcher.kyber.stats import StatsEstimator
    from batcher.plan.logical import Distinct

    ds = bt.from_pydict({"a": list(range(1000)), "b": list(range(1000))})
    node = Distinct(input=ds._plan)
    learned = {"__column_ndv__": {"a": 600.0}}
    est = StatsEstimator(ds._sources, learned, active_config().optimizer.cardinality)
    assert est.estimate(node).rows >= 600.0


def test_a_constant_group_key_counts_as_one_group():
    """`nullif(k, k)` is NULL on every row, so it multiplies the group count by one.

    This is how both front-ends mark a key a `ROLLUP`/`CUBE` level rolls up
    (`api.multi_group`, and the SQL translator's `grouping_sets`). It is not a `Col`, so
    before this every level but the finest had an underivable key set and fell to the blunt
    `0.1 * rows` fallback -- which compounds per key, and is wrong in the direction that
    makes a level look too big to be worth sharing.
    """
    from batcher.api.source_stats import build_estimator
    from batcher.plan.expr_ir import nullif

    n = 100_000
    ds = bt.from_pydict({"a": list(range(n)), "b": [i % 7 for i in range(n)], "v": [1] * n})

    def rows(d):
        # The estimator the execution path builds, so the source's own column statistics
        # are present -- `b`'s seven values are measured rather than guessed.
        return build_estimator(list(d._sources), None).estimate(d._plan).rows

    # `b` alone has seven values, and nulling `a` out must not change that.
    keyed = ds.group_by(b=col("b"), a=nullif(col("a"), col("a"))).agg(s=col("v").sum())
    assert rows(keyed) == rows(ds.group_by(b=col("b")).agg(s=col("v").sum())) == 7.0
    assert keyed.collect().num_rows == 7

    # Every key rolled up is the grand-total level: exactly one group.
    total = ds.group_by(a=nullif(col("a"), col("a")), b=nullif(col("b"), col("b"))).agg(
        s=col("v").sum()
    )
    assert rows(total) == 1.0
    assert total.collect().num_rows == 1


def test_a_constant_group_key_is_not_claimed_for_an_ordinary_nullif():
    """`nullif(a, b)` over two *different* expressions is not constant and must not read as
    one group -- the rule is structural equality of the two arms, not the tag."""
    from batcher.plan.expr_ir import nullif

    n = 1000
    ds = bt.from_pydict({"a": list(range(n)), "b": list(range(n))})
    node = ds.group_by(k=nullif(col("a"), col("b"))).agg(c=col("a").count())
    assert _rows(node) > 1.0


def test_a_unique_key_caps_the_join_estimate_at_the_other_sides_rows():
    """A unique key on one side bounds the join's output by the *other* side's rows.

    This is a ceiling, not a heuristic: if every key value on one side is distinct, each row
    of the other side finds at most one partner, so the result cannot be larger than that
    other side. The Selinger ratio does not know that — with only one side's distinct count
    measured it divides by the one it has, which over-estimates by design ("safe for memory").
    Safe for memory is the wrong direction for *join order*, and an estimate above a provable
    ceiling is simply wrong: on the Join Order Benchmark's `q32a` a 219,569-row intermediate
    joined to an 18-row dimension on its primary key was estimated at 411,452,101 rows.

    `inf` where nothing is proven, so an unmeasured join keeps whatever the caller estimated.
    """
    from batcher.kyber.stats.estimator import _unique_key_row_cap
    from batcher.plan.stats import Provenance, RelStats

    rel = lambda n: RelStats(rows=n, provenance=Provenance.DEFAULT)  # noqa: E731

    # A unique-key dimension on the right bounds the output by the left's rows.
    assert _unique_key_row_cap(rel(219_569), rel(18), None, 18.0) == 219_569
    # ...and symmetrically.
    assert _unique_key_row_cap(rel(18), rel(219_569), 18.0, None) == 219_569
    # Both unique: the smaller side bounds it, since each side matches at most once.
    assert _unique_key_row_cap(rel(100), rel(50), 100.0, 50.0) == 50
    # A key that repeats (16 distinct over 29,997 rows) proves nothing.
    assert _unique_key_row_cap(rel(597), rel(29_997), None, 16.0) == float("inf")
    # Nothing measured proves nothing.
    assert _unique_key_row_cap(rel(10), rel(20), None, None) == float("inf")


def _estimated(ds, ndv=None) -> float:
    """The join's estimate as the optimizer makes it, from the sources' statistics."""
    from batcher.api.source_stats import collect_source_stats
    from batcher.kyber.stats.estimator import StatsEstimator

    stats = collect_source_stats(ds._sources, None)
    learned = {"__column_ndv__": ndv} if ndv else {}
    return StatsEstimator(ds._sources, learned, source_stats=stats).estimate(ds._plan).rows


def test_a_join_to_a_one_value_key_counts_the_rows_that_hold_it():
    """A side whose key is one value, constant or filtered to `key = v`, matches every fact row
    holding that value. Its range is a point with no width, and reading the overlap by width
    matched none of the facts' keys and priced the join at one row."""
    facts = bt.from_pydict({"k": [i // 1000 for i in range(10_000)], "v": list(range(10_000))})
    spread = bt.from_pydict({"r": list(range(10)), "w": list(range(10))})
    # Control: a side holding every key value.
    assert _estimated(facts.join(spread, left_on="k", right_on="r")) == 10_000
    constant = bt.from_pydict({"r": [0] * 5, "w": list(range(5))})
    assert _estimated(facts.join(constant, left_on="k", right_on="r")) == 5_000
    one = spread.filter(col("r") == 3)
    assert _estimated(facts.join(one, left_on="k", right_on="r")) == 1_000
