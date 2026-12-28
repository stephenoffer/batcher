"""Conductor adaptive-tuning: activate the learned decisions and close the feedback loops.

The façade over `decisions.py`; see it for the contract. Every export tunes performance and
scheduling only — a first run over a cold hub is byte-for-byte the pre-tuning behavior.
"""

from __future__ import annotations

from batcher._internal.concurrency.providers import provide
from batcher.api.tuning.decisions import (
    auto_num_partitions,
    distributed_grant,
    learned_num_workers,
    learned_output_rows,
    record_distributed,
    record_failed_run,
    record_join_outcomes,
    record_run_feedback,
    spill_compression_scope,
    total_source_rows,
)
from batcher.api.tuning.report import learned_entries, learning_report

__all__ = [
    "auto_num_partitions",
    "distributed_grant",
    "learned_entries",
    "learned_num_workers",
    "learned_output_rows",
    "learning_report",
    "record_distributed",
    "record_failed_run",
    "record_join_outcomes",
    "record_run_feedback",
    "spill_compression_scope",
    "total_source_rows",
]

# The dashboard shows what was learned, from a layer that may not import this one.
provide("learning", learning_report)
provide("learned_entries", learned_entries)
