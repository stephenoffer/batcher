"""The execution record: which way each stage of a query actually ran.

See `attempts` for the identity it carries and why a declined attempt is recorded at all.
"""

from __future__ import annotations

from batcher.plan.execution.attempts import (
    DECLINED,
    FAILED,
    WON,
    AttemptSeries,
    ExecutionAttempt,
    advance_placement_epoch,
    current_attempt_id,
    execution_scope,
    join_attempts,
    reported_query_id,
    stage_id_of,
)

__all__ = [
    "DECLINED",
    "FAILED",
    "WON",
    "AttemptSeries",
    "ExecutionAttempt",
    "advance_placement_epoch",
    "current_attempt_id",
    "execution_scope",
    "join_attempts",
    "reported_query_id",
    "stage_id_of",
]
