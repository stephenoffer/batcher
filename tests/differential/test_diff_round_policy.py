"""`round(x, digits)` on a DOUBLE keeps DuckDB 1.5's rule, and DuckDB 2.0's is recorded beside it.

Review action UX10. Batcher scales by ``10^digits`` in double arithmetic, rounds half away from
zero, and scales back, which is what DuckDB 1.5 does. DuckDB 2.0.1 instead rounds the double's
exact binary value, as Python's `round` does. The two part company exactly where the scaled
product lands on a tie the binary value does not: ``1.775`` is stored a hair under 1.775, but
``1.775 * 100`` rounds to exactly ``177.5``, so Batcher answers 1.78 and DuckDB 2.0 1.77.
TPC-DS q78 hits it at 71/40, 61/40, 53/40 and 78/80.

Batcher keeps the 1.5 rule (decided 2026-12-20). ``1.005`` and ``2.675`` pin that the rule is
the scaled product and not the decimal a reader sees: ``1.005 * 100`` is
``100.49999999999999``, so it rounds to 1.0, not 1.01. The expected values are computed here
from the rule with exact decimal arithmetic, so they restate no engine. Each DuckDB version is
held to its own rule, so the test fails if either engine's answer moves.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import pytest

import batcher as bt
from _harness import one_row

pytestmark = pytest.mark.differential

duckdb = pytest.importorskip("duckdb")

_TIES = [71 / 40, 61 / 40, 53 / 40, 78 / 80]
_VALUES = [*_TIES, *(-v for v in _TIES), 1.005, 2.675, -1.005]


def _scaled_half_away(x: float, digits: int) -> float:
    """DuckDB 1.5's rule: scale in double arithmetic, round the product exactly, scale back."""
    scale = 10.0**digits
    rounded = Decimal(x * scale).quantize(Decimal(1), ROUND_HALF_UP)
    return float(rounded) / scale


def test_the_fixtures_tell_the_two_rules_apart() -> None:
    differ = [x for x in _VALUES if _scaled_half_away(x, 2) != round(x, 2)]
    assert len(differ) == 9  # the eight q78 values and 2.675; neither 1.005


@pytest.mark.parametrize("x", _VALUES)
def test_round_keeps_duckdb_1_5s_rule_through_sql_and_the_dataframe(x: float) -> None:
    want = _scaled_half_away(x, 2)
    data = bt.from_pydict({"x": [x]})
    assert bt.sql("SELECT round(x, 2) AS r FROM t", t=data).to_pydict()["r"] == [want]
    assert data.select(r=bt.col("x").round(2)).to_pydict()["r"] == [want]


@pytest.mark.parametrize("x", _VALUES)
def test_each_duckdb_version_is_held_to_its_own_rule(x: float) -> None:
    got = one_row(duckdb.sql(f"SELECT round({x!r}::DOUBLE, 2)"))[0]
    major = int(duckdb.__version__.split(".")[0])
    # 2.0 rounds the double's exact value, as Python's round does; 1.5 scales first.
    assert got == (round(x, 2) if major >= 2 else _scaled_half_away(x, 2))
