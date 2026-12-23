"""`quantile_cont` interpolation: the convex form exactly, and a stated bound on its error.

The engine interpolates between the two bracketing order statistics. There are two algebraically
identical ways to write that, and they are not numerically identical:

* subtractive, ``lo + (hi - lo) * frac``
* convex, ``lo * (1 - frac) + hi * frac``

They differ in the last ulp on roughly a quarter of ordinary inputs, and they differ
catastrophically at the top of the range: ``hi - lo`` overflows to infinity for two large
opposite-signed doubles, so the subtractive form returned ``inf`` for a finite input.

The engine uses the convex form, so three things are checked, and a tolerance alone would not
do: it passes for either form. The answer is the convex form in plain double arithmetic, bit for
bit, which catches a change of formula. It is within `LINEAR_QUANTILE_ULPS` of the exact
interpolation, computed in rational arithmetic, which catches an overflow. And DuckDB's answer
is within the same bound of the same exact value, which keeps it the oracle.

Equality with DuckDB is not the contract (review action QA03). On an arm64 Mac, DuckDB 1.5.4 and
2.0.1 both answer differently from the convex form on 18 of the 120 random cases below, each time
nearer the exact value: their largest error is 0.75 ulp, the convex form's 1.04. That is what a
fused multiply and add would do, though not confirmed, and either way it is a property of how
DuckDB was built rather than of the query, so an equality test passed or failed by platform.
"""

from __future__ import annotations

import math
import random

import pytest

import batcher as bt
from _harness import LINEAR_QUANTILE_ULPS, linear_quantile_error_ulps, one_row

pytestmark = pytest.mark.differential

_QUANTILES = [0.0, 0.05, 0.1, 0.25, 0.33, 0.5, 0.66, 0.75, 0.9, 0.95, 1.0]


def _duck_quantile(con, values: list[float], q: float) -> float:
    rows = " union all ".join(f"select {v!r}::DOUBLE as x" for v in values)
    return one_row(con.sql(f"select quantile_cont(x, {q}) from ({rows})"))[0]


def _batcher_quantile(values: list[float], q: float) -> float:
    return bt.from_pydict({"x": list(values)}).agg(r=bt.col("x").quantile(q)).to_pydict()["r"][0]


def _convex(values: list[float], q: float) -> float:
    """The convex form in plain double arithmetic: CPython never fuses a multiply and an add."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    rank = math.floor(pos)
    frac = pos - rank
    if frac == 0.0:
        return ordered[rank]
    return ordered[rank] * (1.0 - frac) + ordered[rank + 1] * frac


def test_continuous_quantile_is_the_convex_form_within_the_bound_of_the_exact_value():
    """Exact equality with the convex form, not `approx`: a tolerance passes for either formula.

    The two spellings agree to within any tolerance anyone would write and disagree in the last
    bit, so only bit equality with the convex form pins it. The bound against the exact value is
    the external check, and DuckDB is held to the same bound.
    """
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    rng = random.Random(20260826)
    off_form, out_of_bound = [], []
    for _ in range(120):
        n = rng.randint(2, 40)
        values = [round(rng.uniform(-1000.0, 1000.0), 1) for _ in range(n)]
        q = rng.choice(_QUANTILES)
        got = _batcher_quantile(values, q)
        if got != _convex(values, q):
            off_form.append((q, n, got, _convex(values, q)))
        for engine, answer in (("batcher", got), ("duckdb", _duck_quantile(con, values, q))):
            if linear_quantile_error_ulps(values, q, answer) > LINEAR_QUANTILE_ULPS:
                out_of_bound.append((engine, q, n, answer))
    assert not off_form, f"{len(off_form)} quantiles are not the convex form: {off_form[:5]}"
    assert not out_of_bound, f"outside the bound of the exact value: {out_of_bound[:5]}"


@pytest.mark.parametrize("q", [0.25, 0.5, 0.75])
def test_a_finite_input_never_yields_an_infinite_quantile(q):
    """The two extremes of the double range bracket a finite answer.

    ``hi - lo`` is ``3.4e308`` here, which is not representable, so the subtractive form
    produced ``inf`` for every quantile of a two-row table. Nothing about the input is
    exceptional except its magnitude.
    """
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    values = [-1.7e308, 1.7e308]
    got = _batcher_quantile(values, q)
    assert math.isfinite(got), f"quantile({q}) of two finite doubles came back {got}"
    assert got == _convex(values, q)
    assert linear_quantile_error_ulps(values, q, got) <= LINEAR_QUANTILE_ULPS
    assert linear_quantile_error_ulps(values, q, _duck_quantile(con, values, q)) <= (
        LINEAR_QUANTILE_ULPS
    )


def test_median_of_two_large_doubles_is_their_midpoint():
    """``(a + b) / 2`` overflows before it halves; the median must not.

    ``median`` reduces to the ``q = 0.5`` interpolation, so this is the same defect seen through
    the aggregate users actually call. DuckDB answers ``1.35e308``.
    """
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    values = [1e308, 1.7e308]
    got = bt.from_pydict({"x": values}).agg(m=bt.col("x").median()).to_pydict()["m"][0]
    assert math.isfinite(got), f"median of two finite doubles came back {got}"
    assert (
        got
        == one_row(
            con.sql(
                "select median(x) from (select 1e308::DOUBLE as x union all select 1.7e308::DOUBLE)"
            )
        )[0]
    )


def test_window_and_list_median_agree_with_the_aggregate():
    """The same value through three code paths — aggregate, window, list — must be one number.

    They are three separate implementations of "the middle of two doubles", which is exactly how
    two of them come to be fixed and the third not.
    """
    values = [1e308, 1.7e308]
    agg = bt.from_pydict({"x": values}).agg(m=bt.col("x").median()).to_pydict()["m"][0]
    win = (
        bt.from_pydict({"g": [1, 1], "x": values})
        .with_columns(m=bt.col("x").median().over(partition_by="g"))
        .to_pydict()["m"]
    )
    lst = bt.from_pydict({"l": [values]}).select(m=bt.col("l").list.median()).to_pydict()["m"][0]
    assert win == [agg, agg]
    assert lst == agg
