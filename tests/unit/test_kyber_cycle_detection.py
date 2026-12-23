"""A fixpoint phase that returns to a plan it already produced stops there and names the rules.

Review action KY01. The fixpoint test compared each iteration's plan with the one before it
only, so a phase alternating between two plans ran to its iteration cap, and which of the two
it handed back depended on whether the cap was odd or even. It now remembers the plans of the
phase, stops at the first one that repeats, keeps the smallest plan of the cycle so the result
does not depend on the cap, and names the iteration that repeated and the rules that rewrite it.
"""

from __future__ import annotations

import logging

import pytest

import batcher as bt
from batcher.kyber.optimizer.driver import _fingerprint, _run_phase
from batcher.kyber.rule import Phase, Rule

pytestmark = pytest.mark.unit


def _context(ds):
    from batcher.config import active_config
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.kyber.pass_base import OptimizerContext

    return OptimizerContext(
        config=active_config(),
        sources=ds._sources,
        hub=None,
        estimator=CardinalityEstimator(ds._sources, {}),
    )


def _oscillator(ds):
    """A rule flipping between two plans with different IR, and the count of its calls."""
    bare, projected = ds._plan, ds.select("k")._plan
    calls = [0]

    def flip(plan, _ctx):
        calls[0] += 1
        return projected if plan is bare else bare

    return Rule(name="flip_projection", phase=Phase.PUSHDOWN, fn=flip), calls, bare


@pytest.mark.parametrize("cap", [4, 5, 30])
def test_a_two_plan_cycle_stops_at_its_first_repeat_whatever_the_cap(caplog, cap):
    ds = bt.from_pydict({"k": [1, 2]})
    rule, calls, bare = _oscillator(ds)
    with caplog.at_level(logging.WARNING, logger="batcher.kyber"):
        out, _ = _run_phase(ds._plan, [rule], _context(ds), max_iterations=cap)
    # Two applications reach the repeat; then each rule is applied once more, alone, to name
    # which ones rewrite the repeating plan.
    assert calls[0] <= 3
    assert _fingerprint(out) == _fingerprint(bare)  # the smaller plan of the two, at every cap
    [message] = [r.getMessage() for r in caplog.records]
    assert message.startswith("PUSHDOWN phase did not reach a fixpoint")
    assert "iteration 1 repeats the plan of iteration 0" in message
    assert "flip_projection" in message


def test_a_phase_that_settles_says_nothing(caplog):
    ds = bt.from_pydict({"k": [1, 2]})
    settle = Rule(name="settle", phase=Phase.PUSHDOWN, fn=lambda plan, _ctx: plan)
    with caplog.at_level(logging.WARNING, logger="batcher.kyber"):
        out, _ = _run_phase(ds._plan, [settle], _context(ds), max_iterations=30)
    assert out is ds._plan
    assert caplog.records == []
