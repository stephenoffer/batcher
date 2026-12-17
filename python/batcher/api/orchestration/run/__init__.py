"""The contract loop: Kyber optimizes, Carbonite admits, Core executes, metadata flows back.

A package rather than one module because the sequence outgrew the size limit. `relational`
is the conductor itself; `planning` holds the Kyber and Carbonite steps, `execute` the local
engine run, and `learning_loops` what a completed run records. The import path
`batcher.api.orchestration.run` is unchanged.
"""

from __future__ import annotations

from batcher.api.orchestration.run.learning_loops import (
    close_plan_learning_loops,
    record_cardinality_outcome,
)
from batcher.api.orchestration.run.relational import narrowed_to_grant, run_relational
from batcher.api.orchestration.sizing import DEFAULT_PARTITIONS, partitions_from_physical

__all__ = [
    "DEFAULT_PARTITIONS",
    "close_plan_learning_loops",
    "narrowed_to_grant",
    "partitions_from_physical",
    "record_cardinality_outcome",
    "run_relational",
]
