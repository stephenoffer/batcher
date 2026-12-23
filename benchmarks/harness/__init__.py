"""A tiny benchmarking + correctness-checking framework.

Each query is expressed once per engine as a zero-argument callable that returns a
``pyarrow.Table``. ``compare`` runs all engines, verifies they produce the same result, and
records best-of-N wall-clock timings. ``print_table`` renders an aligned summary.

Three responsibilities, one per module:

``compare``
    Canonicalize each engine's result, reconcile column types across the lineup, compare as
    row multisets tolerant of float rounding, and time what agreed.
``order``
    The half of correctness a multiset comparison cannot see. Both sides get sorted before
    they are compared, so an engine that skipped an ``ORDER BY`` entirely still matches; a
    case that asked for an order is additionally checked for monotonicity in its own.
``report``
    The aligned table, the one-line result format an isolated child hands back, and the
    per-case subprocess isolation that keeps one engine's ``SIGKILL`` from taking the run.
"""

from __future__ import annotations

from .accepted import AcceptedResult
from .classes import column_classes
from .compare import (
    FLOAT_ATOL,
    FLOAT_RTOL,
    GRID_ATOL,
    ROUND_DECIMALS,
    CompareResult,
    EngineResult,
    RowSet,
    compare,
    results_match,
    rowsets_match,
    timing_order,
    to_rowset,
)
from .divergences import KNOWN_DIVERGENCES, Divergence, explain
from .names import canonical_column_name, canonical_names
from .order import OrderKey, order_keys_of, order_violation
from .promotions import type_differences
from .report import (
    RESULT_PREFIX,
    case_payload,
    emit_result,
    print_table,
    run_failures,
    run_isolated,
    write_run_record,
)
from .summary import (
    Summary,
    case_ratios,
    format_repeats,
    format_summary,
    format_unstable,
    geomean,
    summarize,
)
from .timing import Timing, bench, bench_samples

__all__ = [
    "FLOAT_ATOL",
    "FLOAT_RTOL",
    "GRID_ATOL",
    "KNOWN_DIVERGENCES",
    "RESULT_PREFIX",
    "ROUND_DECIMALS",
    "AcceptedResult",
    "CompareResult",
    "Divergence",
    "EngineResult",
    "OrderKey",
    "RowSet",
    "Summary",
    "Timing",
    "bench",
    "bench_samples",
    "canonical_column_name",
    "canonical_names",
    "case_payload",
    "case_ratios",
    "column_classes",
    "compare",
    "emit_result",
    "explain",
    "format_repeats",
    "format_summary",
    "format_unstable",
    "geomean",
    "order_keys_of",
    "order_violation",
    "print_table",
    "results_match",
    "rowsets_match",
    "run_failures",
    "run_isolated",
    "summarize",
    "timing_order",
    "to_rowset",
    "type_differences",
    "write_run_record",
]
