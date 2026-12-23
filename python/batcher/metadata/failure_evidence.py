"""Failed runs, kept apart from what successful runs teach.

A learned statistic is a claim about what a strategy costs when it finishes. A run that ran out
of memory, was cancelled or raised has no such cost: its time is only a lower bound on what
finishing would have taken, and the strategy may not finish at all. Folded into the success
statistics it becomes a fast sample, because the run stopped early. Skipped, it becomes missing
data, and the next plan repeats it. Before this store a relational run that raised was the
second case: every success closer runs after a run returns, so an out-of-memory join left
nothing behind.

So a failure is kept here, per shape and per arm, with its kind and what it cost. The keys are
the ones the success statistics use (`outcome_context.outcome_keys`, every back-off level) and
the namespace is scoped to the machine class (`hardware_scope.scoped`), because running out of
memory is a property of the machine as much as of the plan. Nothing here is folded into a
success statistic, and no success statistic is read here. The reader that weighs it when
choosing among arms is risk-bounded exploration (audit item F6).

Layer: metadata (neutral).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from batcher._internal.errors import MemoryBudgetExceededError, QueryCancelledError
from batcher._internal.logging import note_suppressed
from batcher.metadata.hardware_scope import scoped
from batcher.metadata.outcome_context import outcome_keys

if TYPE_CHECKING:
    from batcher.metadata.hub import MetadataHub
    from batcher.metadata.outcome_context import OutcomeContext

__all__ = ["KINDS", "WHOLE", "failure_kind", "load_failures", "record_failure"]

#: The kinds of failure kept apart. A cancellation is the caller's choice rather than the
#: plan's, so it is kept as its own kind for a reader to weigh or ignore.
KINDS = ("oom", "cancelled", "error")

_NS = "risk."

#: The arm a whole-shape failure is filed under, for a family with no arms.
WHOLE = "*"


def failure_kind(exc: BaseException) -> str:
    """The kind of failure `exc` ended a run with.

    Args:
        exc: The exception the run raised.

    Returns:
        `"oom"` for running out of memory (the engine's `MemoryBudgetExceededError`, which a
        denied reservation also raises, or Python's `MemoryError`), `"cancelled"` for a
        cancellation or an interrupt, else `"error"`.
    """
    if isinstance(exc, (MemoryError, MemoryBudgetExceededError)):
        return "oom"
    if isinstance(exc, (QueryCancelledError, KeyboardInterrupt)):
        return "cancelled"
    return "error"


def record_failure(
    hub: MetadataHub | None,
    family: str,
    shape: str,
    kind: str,
    cost_ms: float,
    *,
    arm: str = WHOLE,
    context: OutcomeContext | None = None,
) -> None:
    """Keep one failed run: its kind and what it cost before it stopped. Best-effort.

    Args:
        hub: The metadata hub, or `None` when learning is off.
        family: What failed, such as `"query"` or `"join"`; each family has its own namespace.
        shape: The shape the success statistics key the run by, such as a plan signature.
        kind: One of `KINDS`.
        cost_ms: Wall time from the run's start to the failure. A non-finite or negative
            figure is counted with no cost rather than dropped, so the failure itself is kept.
        arm: The alternative that failed, such as a join strategy, or `WHOLE`.
        context: The run's measured conditions, keyed the way its success statistics are.
    """
    if hub is None or kind not in KINDS:
        return
    cost = cost_ms if math.isfinite(cost_ms) and cost_ms >= 0.0 else 0.0
    try:
        for key in outcome_keys(shape, context):
            hub.update_keyed_param(
                scoped(_NS + family), key, lambda stored: _folded(stored, arm, kind, cost)
            )
    except Exception as exc:  # a learned write must never break a query, least of all a failed one
        note_suppressed("metadata", f"record a {kind} failure for {family}", exc)


def load_failures(
    hub: MetadataHub | None,
    family: str,
    shape: str,
    *,
    context: OutcomeContext | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """The failures kept for `shape`, as `{arm: {kind: {"n", "ms", "max_ms"}}}`.

    Read at the most specific level of `context` that holds any, as the success statistics are.

    Args:
        hub: The metadata hub, or `None`.
        family: The family the failures were recorded under.
        shape: The shape they were recorded for.
        context: The conditions to read them under.

    Returns:
        The failures, or an empty dict when none are kept.
    """
    if hub is None:
        return {}
    try:
        for key in outcome_keys(shape, context):
            stored = hub.get_keyed_param(scoped(_NS + family), key)
            if isinstance(stored, dict) and stored:
                return stored
    except Exception as exc:  # pragma: no cover - a read never breaks planning
        note_suppressed("metadata", f"read failures for {family}", exc)
    return {}


def _folded(stored: object, arm: str, kind: str, cost: float) -> dict:
    """`stored` with one more `kind` failure of `arm` at `cost`, as a new dict."""
    prior = stored if isinstance(stored, dict) else {}
    kinds = dict(prior.get(arm) or {})
    seen = kinds.get(kind) or {}
    kinds[kind] = {
        "n": float(seen.get("n", 0.0)) + 1.0,
        "ms": float(seen.get("ms", 0.0)) + cost,
        "max_ms": max(float(seen.get("max_ms", 0.0)), cost),
    }
    return {**prior, arm: kinds}
