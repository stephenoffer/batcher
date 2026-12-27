"""Learned execution-time sizing for the distributed executor (façade).

The distributed map/agg/shuffle path sizes several *scheduling* parameters — partition count, a
UDF's per-task CPU share, reducer count — from plan estimates. This subpackage learns them from
what earlier runs of the same source, UDF or plan measured, so the next run of a recurring shape
starts tuned instead of cold. Every parameter is a pure scheduling knob: none can change a result
(see `sizing` for the invariance argument).
"""

from __future__ import annotations

from batcher.dist.adaptive_sizing.sizing import (
    aggregate_reducer_count,
    learned_cpu_weight_factor,
    learned_partition_rows,
    record_aggregate_cardinality,
    record_partition_rows,
    record_task_load,
    row_shuffle_reducer_count,
)

__all__ = [
    "aggregate_reducer_count",
    "learned_cpu_weight_factor",
    "learned_partition_rows",
    "record_aggregate_cardinality",
    "record_partition_rows",
    "record_task_load",
    "row_shuffle_reducer_count",
]
