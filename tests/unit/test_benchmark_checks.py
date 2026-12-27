"""The benchmark gate reports names, types, values and order as four separate checks.

One `correct` bool used to fold all four together, and the gate never looked at types at
all, so a column that changed type passed unseen and a failure did not say which check it
failed. Each engine's result now carries all four. A type difference never fails a row,
because engines legitimately type the same answer differently, but it is named: by the
`harness.promotions` policy that permits it, or as unexplained. No policy excuses a value.
"""

from __future__ import annotations

import sys
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
if str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))

from harness import RESULT_PREFIX, compare, emit_result  # noqa: E402
from harness.promotions import PERMITTED_PROMOTIONS, disposition  # noqa: E402
from harness.report import _parse_result, print_table  # noqa: E402

pytestmark = pytest.mark.unit

_HUGEINT = pa.decimal128(38, 0)


def _run(duckdb: pa.Table, batcher: pa.Table, ordered_by=()):
    fns = {"duckdb": lambda: duckdb, "batcher": lambda: batcher}
    return compare("q", fns, ["batcher", "duckdb"], runs=1, ordered_by=ordered_by)


def _sum_of(values, dtype) -> pa.Table:
    return pa.table({"k": [1, 2], "s": pa.array(values, dtype)})


def test_a_hugeint_sum_against_int64_is_a_permitted_promotion() -> None:
    result = _run(_sum_of([Decimal(3), Decimal(4)], _HUGEINT), _sum_of([3, 4], pa.int64()))
    er = result.engines["batcher"]
    assert result.status == "OK" and er.correct is True
    assert er.checks == {"names": "ok", "types": "permitted", "values": "ok", "order": "n/a"}
    assert er.type_differences == ["s: decimal128(38, 0) vs int64 (hugeint-sum)"]


def test_a_type_difference_no_policy_covers_is_unexplained_but_not_a_failure() -> None:
    result = _run(_sum_of(["a", "b"], pa.string()), _sum_of(["a", "b"], pa.large_string()))
    er = result.engines["batcher"]
    assert result.status == "OK" and er.correct is True
    assert er.checks["types"] == "unexplained"
    assert er.type_differences == ["s: string vs large_string (unexplained)"]


def test_a_permitted_promotion_never_hides_a_wrong_value() -> None:
    result = _run(_sum_of([Decimal(3), Decimal(4)], _HUGEINT), _sum_of([3, 5], pa.int64()))
    er = result.engines["batcher"]
    assert result.status == "FAILED" and er.correct is False
    assert er.checks["types"] == "permitted"
    assert er.checks["values"] == "mismatch"


def test_the_same_columns_spelled_differently_are_a_spelling_difference() -> None:
    duck = pa.table({'main."substring"(s, 1, 3)': ["ab"]})
    result = _run(duck, pa.table({"substring(s, 1, 3)": ["ab"]}))
    assert result.status == "OK"
    assert result.engines["batcher"].checks["names"] == "spelling"
    assert result.engines["duckdb"].checks["names"] == "ok"


def test_different_columns_leave_types_and_values_uncompared() -> None:
    result = _run(pa.table({"a": [1]}), pa.table({"b": [1]}))
    er = result.engines["batcher"]
    assert result.status == "FAILED" and er.correct is False
    assert er.checks == {
        "names": "mismatch",
        "types": "not compared",
        "values": "not compared",
        "order": "n/a",
    }


def test_a_broken_sort_fails_the_order_check_alone() -> None:
    duck = pa.table({"x": [1, 2, 3]})
    result = _run(duck, pa.table({"x": [3, 1, 2]}), ordered_by=[("x", False)])
    er = result.engines["batcher"]
    assert result.status == "FAILED"
    assert er.checks == {"names": "ok", "types": "ok", "values": "ok", "order": "violation"}
    assert result.engines["duckdb"].checks["order"] == "ok"


def test_a_lone_result_reports_its_checks_as_unchecked() -> None:
    fns = {"duckdb": None, "batcher": lambda: pa.table({"x": [1]})}
    result = compare("q", fns, ["batcher", "duckdb"], runs=1)
    assert result.status == "UNVERIFIED"
    checks = result.engines["batcher"].checks
    assert (checks["names"], checks["types"], checks["values"]) == ("unchecked",) * 3


def test_the_checks_survive_the_isolated_child(capsys: pytest.CaptureFixture) -> None:
    result = _run(_sum_of([Decimal(3), Decimal(4)], _HUGEINT), _sum_of([3, 4], pa.int64()))
    emit_result(result)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(RESULT_PREFIX))
    back = _parse_result(line).engines["batcher"]
    assert back.checks == result.engines["batcher"].checks
    assert back.type_differences == result.engines["batcher"].type_differences


def test_the_table_lists_every_unexplained_difference(capsys: pytest.CaptureFixture) -> None:
    permitted = _run(_sum_of([Decimal(3), Decimal(4)], _HUGEINT), _sum_of([3, 4], pa.int64()))
    unexplained = _run(_sum_of(["a", "b"], pa.string()), _sum_of(["a", "b"], pa.large_string()))
    print_table([permitted, unexplained], ["batcher", "duckdb"])
    out = capsys.readouterr().out
    assert "1 permitted by a policy in harness/promotions.py, 1 unexplained" in out
    assert "q batcher: s: string vs large_string (unexplained)" in out


@pytest.mark.parametrize(
    ("reference", "other", "want"),
    [
        (pa.int32(), pa.int64(), "boundary-widening"),
        (pa.float32(), pa.float64(), "boundary-widening"),
        (_HUGEINT, pa.int64(), "hugeint-sum"),
        (pa.decimal128(38, 2), pa.int64(), "unexplained"),  # not an integer SUM
        (pa.int64(), pa.int32(), "unexplained"),  # narrowing is never a promotion
    ],
)
def test_a_policy_covers_exactly_its_pair(reference, other, want) -> None:
    assert disposition("duckdb", reference, other) == want
    assert disposition("duckdb_arrow", reference, other) == want


def test_a_policy_is_its_reference_dialects_alone() -> None:
    assert disposition("polars", pa.int32(), pa.int64()) == "unexplained"


def test_every_policy_says_why_and_where_to_check() -> None:
    for promotion in PERMITTED_PROMOTIONS:
        assert promotion.reason.strip() and promotion.citation.strip(), promotion.name
        path = promotion.citation.split(",")[0]
        assert (_BENCHMARKS.parent / path).exists(), f"{promotion.name} cites {path}"


def test_a_suite_wide_divergence_cannot_sign_with_the_comparators_own_prefix() -> None:
    from harness.divergences import Divergence, _validate

    generic = Divergence(
        case="",
        engine="duckdb",
        versus="batcher",
        signature="column mismatch",
        verdict="batcher",
        reason="a reason long enough to pass the length rule",
        citation="anywhere",
    )
    with pytest.raises(ValueError, match="comparator's own prefix"):
        _validate((generic,))


def _q78(batcher_ratio: float, duck_ratio: float, duck_sales: float = 5.0):
    """TPC-DS q78's shape: Batcher's DuckDB-1.5 rounding against DuckDB 2.0's (UX10)."""
    batcher = pa.table({"ratio": [batcher_ratio, 0.5], "store_sales_price": [5.0, 6.0]})
    duck = pa.table({"ratio": [duck_ratio, 0.5], "store_sales_price": [duck_sales, 6.0]})
    fns = {"batcher": lambda: batcher, "duckdb": lambda: duck}
    return compare("tpcds-q78", fns, ["batcher", "duckdb"], runs=1)


def test_q78s_rounding_under_duckdb_2_is_recorded_not_failed() -> None:
    result = _q78(1.78, 1.77)
    assert result.status == "DIVERGENT"
    assert result.engines["batcher"].checks["values"] == "divergent"


def test_any_other_difference_on_q78_still_fails() -> None:
    assert _q78(0.5, 0.5, duck_sales=7.0).status == "FAILED"


def _q44(duck_rnk: int, batcher_rnk: int, duck_worst: str = "w7", reference: str = "duckdb"):
    """TPC-DS q44's shape: one tied item's rank in row 7, product names alongside."""
    names = [f"p{i}" for i in range(10)]
    ranks = [1, 2, 3, 4, 5, 6, 7, 8, 8, 10]
    worst = [f"w{i}" for i in range(10)]
    duck = pa.table(
        {
            "rnk": [*ranks[:7], duck_rnk, *ranks[8:]],
            "best_performing": names,
            "worst_performing": [*worst[:7], duck_worst, *worst[8:]],
        }
    )
    batcher = pa.table(
        {
            "rnk": [*ranks[:7], batcher_rnk, *ranks[8:]],
            "best_performing": names,
            "worst_performing": worst,
        }
    )
    fns = {"batcher": lambda: batcher, reference: lambda: duck}
    return compare("tpcds-q44", fns, ["batcher", reference], runs=1)


# `duckdb_arrow` is DuckDB reading Arrow instead of its own storage: the same engine, so a
# difference recorded against DuckDB is the same difference on either binding.
@pytest.mark.parametrize("reference", ["duckdb", "duckdb_arrow"])
def test_duckdb_breaking_q44s_float_tie_is_recorded_not_failed(reference: str) -> None:
    result = _q44(duck_rnk=9, batcher_rnk=8, reference=reference)
    assert result.status == "DIVERGENT"
    assert result.engines["batcher"].checks["values"] == "divergent"


@pytest.mark.parametrize("reference", ["duckdb", "duckdb_arrow"])
def test_batcher_breaking_q44s_tie_still_fails(reference: str) -> None:
    assert _q44(duck_rnk=8, batcher_rnk=9, reference=reference).status == "FAILED"


def test_any_other_difference_on_q44_still_fails() -> None:
    assert _q44(duck_rnk=8, batcher_rnk=8, duck_worst="other").status == "FAILED"
