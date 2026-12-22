"""Plan-shape, idempotence, and safety unit tests for `disjunction_infer`.

The rule derives per-column ``IN`` predicates implied by a multi-column DNF conjunct
so pushdown can sink them. Each check covers: it fires and adds the intended
membership(s), applying it twice equals once (idempotence — the fixpoint driver
needs it), and it does *not* fire on a plain single-column ``OR`` (left to
``or_to_in_and_range``) or where a column is not pinned in every disjunct.
"""

from __future__ import annotations

import json

import batcher as bt
from batcher import col
from batcher.kyber.registry import DEFAULT_REGISTRY
from batcher.kyber.rules.extra import disjunction_infer as m
from batcher.plan.expr_ir import Binary, Col, InList, Lit
from batcher.plan.expr_rewrite import split_conjuncts
from batcher.plan.logical import Filter


def _plan(pred) -> Filter:
    ds = bt.from_pydict({"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3]})
    return ds.filter(pred)._plan


def _added(node) -> set[str]:
    """The IR of every conjunct on the rewritten filter (the original plus what was added)."""
    return {json.dumps(c.to_ir(), sort_keys=True) for c in split_conjuncts(node.predicate)}


def test_registered():
    names = {r.name for r in DEFAULT_REGISTRY.rules()}
    assert "infer_disjunction_in_lists" in names


def test_two_column_dnf_derives_both_in_lists():
    # (a=1 AND b=2) OR (a=3 AND b=4)  ->  adds a IN (1,3) and b IN (2,4)
    pred = ((col("a") == 1) & (col("b") == 2)) | ((col("a") == 3) & (col("b") == 4))
    out = m.infer_disjunction_in_lists(_plan(pred), None)
    assert out is not None
    added = _added(out)
    import json

    assert json.dumps(InList(Col("a"), (1, 3)).to_ir(), sort_keys=True) in added
    assert json.dumps(InList(Col("b"), (2, 4)).to_ir(), sort_keys=True) in added


def test_idempotent():
    pred = ((col("a") == 1) & (col("b") == 2)) | ((col("a") == 3) & (col("b") == 4))
    once = m.infer_disjunction_in_lists(_plan(pred), None)
    assert once is not None
    again = m.infer_disjunction_in_lists(once, None)
    assert again is None or again.to_ir() == once.to_ir()


def test_column_pinned_to_one_value_becomes_equality():
    # a is 1 in both disjuncts -> a = 1 (sharper than IN); b differs -> b IN (2,4)
    pred = ((col("a") == 1) & (col("b") == 2)) | ((col("a") == 1) & (col("b") == 4))
    out = m.infer_disjunction_in_lists(_plan(pred), None)
    assert out is not None
    added = _added(out)
    import json

    assert json.dumps(Binary("eq", Col("a"), Lit(1)).to_ir(), sort_keys=True) in added


def test_does_not_fire_on_single_column_or():
    # plain c=1 OR c=2 — no disjunct is a conjunction; left to or_to_in_and_range
    pred = (col("c") == 1) | (col("c") == 2)
    assert m.infer_disjunction_in_lists(_plan(pred), None) is None


def test_column_not_in_every_disjunct_is_skipped():
    # b appears only in the first disjunct so it is not derivable; a is pinned in both,
    # and the first disjunct being a conjunction qualifies the DNF, so a IN (1,3) is added
    # while no `b` membership is (a superset of `b` cannot be proven).
    import json

    pred = ((col("a") == 1) & (col("b") == 2)) | (col("a") == 3)
    out = m.infer_disjunction_in_lists(_plan(pred), None)
    assert out is not None
    added = _added(out)
    assert json.dumps(InList(Col("a"), (1, 3)).to_ir(), sort_keys=True) in added
    assert not any('"name": "b"' in a and "in_list" in a for a in added)


def _ir(expr) -> str:
    return json.dumps(expr.to_ir(), sort_keys=True)


def _joined(pred, a=(1, 2, 3)) -> Filter:
    """`pred` over a join with `a` on one side and `b` on the other: a disjunction over both
    stays above the join, which is where the hulls and list unions are derived."""
    left = bt.from_pydict({"a": list(a), "k": [1, 2, 3]})
    right = bt.from_pydict({"b": [1, 2, 3], "k2": [1, 2, 3]})
    return left.join(right, left_on="k", right_on="k2").filter(pred)._plan


def _new(pred, plan=None) -> set[str]:
    """The conjuncts the rule adds to a filter over `pred`, without the ones already there."""
    plan = plan if plan is not None else _joined(pred)
    out = m.infer_disjunction_in_lists(plan, None)
    return set() if out is None else _added(out) - _added(plan)


def test_bounds_on_one_side_in_every_disjunct_give_their_hull():
    # a in [1, 5] or [10, 20]: implied a >= 1 and a <= 20, both inclusive.
    pred = ((col("a") >= 1) & (col("a") <= 5) & (col("b") == 1)) | (
        (col("a") >= 10) & (col("a") <= 20) & (col("b") == 2)
    )
    added = _added(m.infer_disjunction_in_lists(_joined(pred), None))
    assert _ir(Binary("ge", Col("a"), Lit(1))) in added
    assert _ir(Binary("le", Col("a"), Lit(20))) in added


def test_a_strict_bound_widens_to_an_inclusive_hull():
    pred = ((col("a") > 1) & (col("b") == 1)) | ((col("a") > 3) & (col("b") == 2))
    added = _added(m.infer_disjunction_in_lists(_joined(pred), None))
    assert _ir(Binary("ge", Col("a"), Lit(1))) in added


def test_a_side_one_disjunct_leaves_free_is_not_bounded():
    # The second disjunct places no lower bound on a, and the first no upper bound.
    pred = ((col("a") >= 1) & (col("b") == 1)) | ((col("a") <= 5) & (col("b") == 2))
    new = _new(pred)
    assert new == {_ir(InList(Col("b"), (1, 2)))}, new


def test_a_list_in_every_disjunct_gives_the_union():
    # An `IN` node and the OR of equalities a SQL `IN` lowers to are both lists.
    as_or = (col("a") == 1) | (col("a") == 2)
    for first in (InList(Col("a"), (1, 2)), as_or):
        pred = (first & (col("b") == 1)) | ((col("a") == 3) & (col("b") == 2))
        added = _added(m.infer_disjunction_in_lists(_joined(pred), None))
        assert _ir(InList(Col("a"), (1, 2, 3))) in added


def test_dates_take_a_hull_and_numbers_never_mix_with_them():
    import datetime

    d1, d2 = datetime.date(2000, 1, 1), datetime.date(2001, 6, 30)
    days = (d1, d2, datetime.date(2002, 1, 1))
    pred = ((col("a") >= d1) & (col("b") == 1)) | ((col("a") >= d2) & (col("b") == 2))
    added = _added(m.infer_disjunction_in_lists(_joined(pred, a=days), None))
    assert _ir(Binary("ge", Col("a"), Lit(d1))) in added
    mixed = ((col("a") >= d1) & (col("b") == 1)) | ((col("a") >= 5) & (col("b") == 2))
    new = _new(mixed, _joined(mixed, a=days))
    assert new == {_ir(InList(Col("b"), (1, 2)))}, new


def test_hulls_are_idempotent():
    pred = ((col("a") >= 1) & (col("a") <= 5) & (col("b") == 1)) | (
        (col("a") >= 10) & (col("a") <= 20) & (col("b") == 2)
    )
    once = m.infer_disjunction_in_lists(_joined(pred), None)
    assert once is not None
    again = m.infer_disjunction_in_lists(once, None)
    assert again is None or again.to_ir() == once.to_ir()


def test_a_disjunction_over_one_relation_gains_no_hull_or_union():
    """Pushed down whole, it would only re-count its own selectivity (TPC-DS q53/q63/q89)."""
    pred = ((col("a") >= 1) & (col("a") <= 5) & (col("c") == 1)) | (
        (col("a") >= 10) & (col("a") <= 20) & (col("c") == 2)
    )
    assert _new(pred, _plan(pred)) == {_ir(InList(Col("c"), (1, 2)))}
    joined = ((col("a") >= 1) & (col("a") <= 5) & (col("b") == 1)) | (
        (col("a") >= 10) & (col("a") <= 20) & (col("b") == 2)
    )
    assert _ir(Binary("ge", Col("a"), Lit(1))) in _new(joined)
