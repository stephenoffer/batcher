"""The Core local executor.

Drives a `PhysicalPlan` to completion against in-memory input relations by
handing the lowered IR to the native engine, then transcribes the native
engine's per-operator `ExecMetrics` into `OperatorFeedback` for the MetadataHub.
Core *measures* — it does not optimize: it faithfully reports what the data plane
observed (rows in/out, time, peak bytes, spill, backend), keyed by the same
pre-order operator id Kyber assigns in `annotate_ops`. The morsel scheduler and
JIT tier-up replace the single `execute_plan_metered` call without changing this
interface. Re-optimization is **not** one of them: the stage-boundary loop lives
in `api/adaptive/`, in the control plane, because it re-runs Kyber between
stages. There is no `bc-adapt` crate and the Rust side has no adaptivity of its
own; earlier revisions of this docstring said otherwise.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import pyarrow as pa

from batcher._internal.hardware import fingerprint
from batcher._internal.hardware.cgroup import cgroup_throttled_ratio
from batcher._internal.hardware.cpu import cpu_thermal_events
from batcher._internal.logging import get_logger
from batcher._internal.mathx import safe_div
from batcher._internal.native import engine
from batcher.config import active_config
from batcher.core.runtime import current_query_id
from batcher.io.source.imported import engine_sources
from batcher.plan.execution import current_attempt_id, reported_query_id
from batcher.plan.feedback import FeedbackSink, OperatorFeedback, cpu_utilization
from batcher.plan.ids import OpId
from batcher.plan.physical import PhysicalOp, PhysicalPlan

if TYPE_CHECKING:
    from batcher.io.formats.structured.parquet.units import ParquetUnitRead

__all__ = [
    "LocalExecutor",
    "execute_local",
    "execute_local_chunked",
    "execute_local_metered",
    "execute_local_parquet",
    "plan_chunkable",
    "record_exec_metrics",
]

_log = get_logger("core")


def record_exec_metrics(
    sink: FeedbackSink | None,
    metrics_json: str,
    batch_size: int,
    planned: Sequence[PhysicalOp] = (),
) -> None:
    """Transcribe a native `ExecMetrics` document into per-operator `OperatorFeedback`.

    The one place the engine's measured runtime facts (rows in/out, time, peak
    bytes, spill, backend) become feedback — shared by the single-node executor and
    the distributed workers (which run sub-plans and ship their metrics back to the
    driver). Calibration buckets by operator `kind`, so the sub-plan-local `op_id`s a
    distributed worker reports need no global correlation — such a caller passes no
    `planned` ops and its rows carry no signature. Best-effort: a malformed or empty
    document drops silently rather than failing the query.
    """
    if sink is None:
        return
    try:
        doc = json.loads(metrics_json)
    except (ValueError, TypeError):
        return
    if not isinstance(doc, dict):
        return  # a document of the wrong shape is not an error, it is nothing to record
    ops = _ops_of(doc)
    if not ops:
        return
    query = doc.get("query")
    _record_op_feedback(sink, ops, batch_size, planned, query if isinstance(query, dict) else {})


def _ops_of(doc: dict) -> list[dict]:
    """The document's ``ops``, each marked ``runtime_filtered`` when the engine listed it so.

    The engine lists by `op_id` the operators whose input a runtime join filter reduced
    (`ExecMetrics::runtime_filtered`): their `rows_out` is what reached the join the filter
    serves, which depends on the plan around them, so it is not their cardinality. Marking
    the op itself keeps that fact next to the count it qualifies, for every reader.
    """
    ops = doc.get("ops") or []
    if not isinstance(ops, list):
        return []
    filtered = doc.get("runtime_filtered") or ()
    if filtered:
        marked = set(filtered)
        for op in ops:
            if isinstance(op, dict) and op.get("op_id") in marked:
                op["runtime_filtered"] = True
    return ops


_tracing_started = False


def _ensure_native_tracing(native) -> None:
    """Install the Rust data-plane tracing bridge once, at the configured level.

    Core is the layer allowed to touch the native engine, so it (not the neutral logging
    module) calls `init_tracing` — keeping `_native` out of `_internal` and the
    layer-independence contract intact. A no-op after the first call and when logging is
    unconfigured or the engine predates the bridge.
    """
    global _tracing_started
    if _tracing_started:
        return
    from batcher._internal.logging import native_tracing_settings

    settings = native_tracing_settings()
    init = getattr(native, "init_tracing", None)
    if settings is not None and init is not None:
        import contextlib

        with contextlib.suppress(Exception):  # tracing init must never break a query
            init(*settings)
        _tracing_started = True


def _record_op_feedback(
    sink: FeedbackSink,
    ops: list[dict],
    batch_size: int,
    planned: Sequence[PhysicalOp] = (),
    query: Mapping[str, Any] = MappingProxyType({}),
) -> None:
    """Build and record one `OperatorFeedback` per already-parsed `ExecMetrics` op.

    `planned` are Kyber's annotated operators for the plan that produced `ops`, indexed
    by `op_id` (both are the plan's pre-order walk). When supplied, each feedback row
    carries the operator's stable `signature` and the *uncorrected* row estimate, which
    is what closes Kyber's cardinality-correction loop. It is omitted by the distributed
    workers, whose `op_id`s address their own sub-plan and cannot be correlated with the
    driver's tree — they still feed the per-`kind` cost calibration.

    `query` is the document's whole-execution block, which `_cpu_utilization` needs and which
    says whether another execution was running in this process at the time.
    """
    if query.get("shared"):
        # The OS counters are process-wide, so an overlapping execution's CPU, memory and I/O
        # are in every one of these. Rows, times and byte counts are the operator's own.
        ops = [{k: v for k, v in op.items() if k not in _PROCESS_WIDE} for op in ops]
    # The machine these measurements describe. A worker stamps its *own* fingerprint into the
    # document before shipping it, so a heterogeneous cluster's rows stay attributed to the
    # node that produced them; falling back to this process's fingerprint is right for every
    # single-node run and for a worker whose document predates the stamp.
    local_fingerprint = fingerprint()
    # How hard this process's CPU quota was biting while the work ran. A property of the
    # cgroup rather than of any one operator, so it is read once and stamped on every row of
    # the batch — the same shape as the fingerprint above, and for the same reason: it
    # describes the machine the measurements were taken on, not the operator that took them.
    # `None` (no cgroup, or unreadable counters) records `0.0`, which is "no evidence".
    local_throttled = cgroup_throttled_ratio() or 0.0
    # And whether the silicon clamped *itself* while the work ran. Read once per batch, and
    # a *delta* since the previous batch, so it describes this run rather than the machine's
    # whole uptime. Always `0` on a virtualized host, which does not expose the counters.
    local_thermal = cpu_thermal_events()
    for op in ops:
        if not isinstance(op, dict):
            continue
        try:
            _record_one(
                sink,
                op,
                batch_size,
                planned,
                local_fingerprint,
                local_throttled,
                local_thermal,
                _cpu_utilization(op, query),
                query,
            )
        except Exception:  # measurement must never break a query
            _log.warning("skipped an unreadable operator metrics entry", exc_info=True)


def _num(op: Mapping[str, Any], key: str, default: float = 0.0) -> float:
    """One numeric field of a metrics entry, with `null` read as `default`.

    Every counter in the document is optional twice over: an older engine omits the key, and
    a platform that cannot read a counter reports `null` for it. `dict.get(key, default)`
    only covers the first — the second hands back `None`, and `None` reaches an arithmetic
    comparison as a `TypeError` raised out of the *feedback* path and into the query, which
    is precisely what "Core measures, best-effort" forbids. Most fields here already spelled
    `or 0`; the ones feeding `cpu_utilization` and the elapsed time did not.
    """
    value = op.get(key)
    # The common case first: the engine reports a plain int or float. `type(...) in` rather
    # than `isinstance`, because `bool` subclasses `int` and must still read as `default`.
    if type(value) in _PLAIN_NUMBERS:
        return float(value)
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


#: The types `_num` converts without the general path. Exactly these: `bool` is excluded.
_PLAIN_NUMBERS = (int, float)


#: The metrics an operator reads off the operating system, which counts the whole process.
_PROCESS_WIDE = frozenset(
    {
        "cpu_ns",
        "peak_rss_bytes",
        "minor_faults",
        "major_faults",
        "vol_ctx_switches",
        "invol_ctx_switches",
        "io_read_bytes",
        "io_write_bytes",
    }
)


def _cpu_utilization(op: dict, query: Mapping[str, Any]) -> float:
    """The share of its cores `op` kept busy, or `0.0` when nothing measured it.

    On the materializing executor an operator runs alone, so the CPU the process burned
    meanwhile is its own. On the streaming executor (marked by a `wall_span_ns`) operators
    interleave, so no wall interval belongs to one of them to divide its CPU by. What was
    measured there is the whole execution, and it is also the figure wanted, since a task's
    CPU share covers the whole pipeline it runs. An execution another one overlapped has no
    measurement of its own.
    """
    threads = int(_num(op, "threads", 1.0))
    if _num(op, "wall_span_ns") <= 0:
        return cpu_utilization(_num(op, "cpu_ns"), _num(op, "elapsed_ns"), threads)
    if query.get("shared") or _num(query, "wall_ns") < _MIN_UTILIZATION_WALL_NS:
        return 0.0
    return cpu_utilization(_num(query, "cpu_ns"), _num(query, "wall_ns"), threads)


#: Shortest streaming execution whose utilization is learned from. Below it the pool's wake-up
#: and the serial set-up are most of the wall clock, so a cheap interactive query would teach
#: the cluster that its operators leave their cores idle: on 45 cores one aggregate read 0.25
#: over 1.5 ms, 0.70 over 9.7 ms and 0.78 over 28 ms (`benchmarks/BENCHMARK_RESULTS.md`).
_MIN_UTILIZATION_WALL_NS = 10_000_000


def _record_one(
    sink: FeedbackSink,
    op: dict,
    batch_size: int,
    planned: Sequence[PhysicalOp],
    local_fingerprint: str,
    local_throttled: float,
    local_thermal: int,
    utilization: float,
    query: Mapping[str, Any],
) -> None:
    """Transcribe one metrics entry into an `OperatorFeedback` and record it."""
    # The counts that say whether the box was contended. A streaming operator reports none of
    # its own, and without the execution's the guard on shrinking a CPU share never fired on
    # the default executor (`plan.feedback.oversubscribed`).
    whole = utilization > 0.0 and _num(op, "wall_span_ns") > 0
    contention = query if whole else op
    rows_in = _num(op, "rows_in")
    rows_out = _num(op, "rows_out")
    runtime_filtered = bool(op.get("runtime_filtered"))
    op_id = int(_num(op, "op_id"))
    annotated = planned[op_id] if 0 <= op_id < len(planned) else None
    sink.record(
        OperatorFeedback(
            op_id=OpId(op_id),
            kind=op.get("kind", ""),
            n_actual=int(rows_out),
            t_op_ms=_num(op, "elapsed_ns") / 1e6,
            m_peak_bytes=int(_num(op, "peak_bytes")),
            selectivity=safe_div(rows_out, rows_in, 1.0),
            batch_size=batch_size,
            backend=op.get("backend", "interp"),
            algorithm="spill" if op.get("spilled") else "",
            spill_bytes=int(_num(op, "spill_bytes")),
            peak_rss_bytes=int(_num(op, "peak_rss_bytes")),
            cpu_utilization=utilization,
            cpu_ms=_num(op, "cpu_ns") / 1e6,
            threads=int(_num(op, "threads")),
            n_input=int(rows_in),
            n_build=int(_num(op, "rows_build")),
            result_bytes=int(_num(op, "result_bytes") or _num(op, "peak_bytes")),
            signature=_signature_of(annotated),
            # `0` is the correction loop's "nothing to learn from" (`kyber.learning`): a count a
            # runtime join filter reduced is not this operator's cardinality, so its q-error
            # would teach the next plan a correction that plan's own filters contradict. TPC-H
            # q7 at sf10 re-planned every few runs that way, between a 76 ms plan and a 95 ms one.
            n_estimated=0.0 if runtime_filtered else _raw_estimate_of(annotated),
            runtime_filtered=runtime_filtered,
            expr_factor=annotated.properties.expr_factor if annotated else 1.0,
            # The engine flattens its hardware counters into the same document, so they
            # read as ordinary keys. `or 0` covers both an older engine that omits the key
            # and a platform that reports null for a counter it cannot read.
            minor_faults=int(_num(op, "minor_faults")),
            major_faults=int(_num(contention, "major_faults")),
            vol_ctx_switches=int(_num(op, "vol_ctx_switches")),
            invol_ctx_switches=int(_num(contention, "invol_ctx_switches")),
            hw_window_ms=_num(query, "wall_ns") / 1e6 if whole else 0.0,
            io_read_bytes=int(_num(op, "io_read_bytes")),
            io_write_bytes=int(_num(op, "io_write_bytes")),
            hw_fingerprint=str(op.get("hw_fingerprint", "") or local_fingerprint),
            # A distributed worker stamps its own reading into the document before it
            # travels, exactly as it does the fingerprint, so a driver recording on its
            # behalf attributes the throttling to the node that suffered it.
            cpu_throttled_ratio=_num(op, "cpu_throttled_ratio") or local_throttled,
            cpu_thermal_events=int(_num(op, "cpu_thermal_events")) or local_thermal,
            query_id=reported_query_id(),
            attempt_id=current_attempt_id(),
        )
    )


def _signature_of(op: PhysicalOp | None) -> str:
    """The annotated operator's stable signature, or `""` when it is unavailable."""
    return op.properties.signature if op is not None else ""


def _raw_estimate_of(op: PhysicalOp | None) -> float:
    """The pre-correction row estimate, or `0.0` when unavailable/not a number."""
    if op is None:
        return 0.0
    raw = op.properties.est_rows_raw
    return float(raw) if raw == raw and raw > 0 else 0.0  # NaN-safe


class LocalExecutor:
    """Executes physical plans in-process via the native engine."""

    def __init__(self, feedback: FeedbackSink | None = None) -> None:
        self._feedback = feedback

    def execute(
        self,
        plan: PhysicalPlan,
        sources: list[list[pa.RecordBatch]],
    ) -> list[pa.RecordBatch]:
        # Import the native submodule directly (not `from batcher import _native`),
        # so Core never routes through the package root — keeping it independent of
        # the api/kyber/carbonite layers per the import contract.
        _native = engine()
        cfg = active_config()
        # Ship Kyber's per-operator spill budgets alongside the plan so the engine
        # budgets each stateful operator individually (not one global cap for all).
        engine_cfg = cfg.engine_config_json_with(
            plan.op_budgets(),
            prefer_materializing_aggregate=plan.prefer_materializing_aggregate,
            prefer_sideways=plan.prefer_sideways,
        )
        # Collect per-operator metrics only when there is a sink to consume them;
        # the plain entry point avoids the (tiny) JSON serialization otherwise.
        _ensure_native_tracing(_native)
        # The id makes this execution cancellable. `""` outside a `query_scope` — which is
        # every non-terminal-op caller — and the engine then registers nothing and polls
        # nothing, so an uncancellable path costs exactly what it did before.
        query_id = current_query_id() or None
        sources = engine_sources(sources)
        if self._feedback is None:
            return _native.execute_plan(plan.to_json(), sources, engine_cfg, query_id)

        out, metrics_json = _native.execute_plan_metered(
            plan.to_json(), sources, engine_cfg, query_id
        )
        record_exec_metrics(self._feedback, metrics_json, cfg.execution.morsel_rows, plan.ops)
        return out


def execute_local(
    plan: PhysicalPlan,
    sources: list[list[pa.RecordBatch]],
    feedback: FeedbackSink | None = None,
) -> list[pa.RecordBatch]:
    """Convenience wrapper around `LocalExecutor.execute`."""
    return LocalExecutor(feedback).execute(plan, sources)


def plan_chunkable(plan: PhysicalPlan, driving: int) -> bool:
    """Whether the engine can run `plan` with source `driving` streamed in chunks."""
    return bool(engine().plan_chunkable(plan.to_json(), driving))


def execute_local_chunked(
    plan: PhysicalPlan,
    sources: list[list[pa.RecordBatch]],
    driving: int,
    chunks: Iterator[list[pa.RecordBatch]],
    memory_budget: int,
    feedback: FeedbackSink | None = None,
) -> tuple[list[pa.RecordBatch], list[dict], dict]:
    """Execute `plan` in-process with `sources[driving]` pulled from `chunks`.

    `sources[driving]` holds only a zero-row batch carrying the driving relation's schema. The
    engine prepares every build side once, then folds each chunk as it arrives, so the driving
    relation is never resident in full (`bc_interp::stream::chunked`). Raises the engine's
    `MemoryBudgetExceededError` when what the path holds (aggregate state, or the collected rows
    of a plan with no aggregate) outgrows `memory_budget` bytes.

    One meter spans every chunk, so the operator counts are the query's and not one chunk's; they
    are recorded into `feedback` as the resident executor records its own. Returns
    ``(batches, ops, usage)`` as `execute_local_metered` does.
    """
    cfg = active_config()
    engine_cfg = cfg.engine_config_json_with(
        plan.op_budgets(),
        prefer_materializing_aggregate=plan.prefer_materializing_aggregate,
        prefer_sideways=plan.prefer_sideways,
    )
    native = engine()
    _ensure_native_tracing(native)
    out, metrics_json = native.execute_plan_chunked_metered(
        plan.to_json(),
        sources,
        driving,
        chunks,
        engine_cfg,
        current_query_id() or None,
        memory_budget,
    )
    ops, usage = _parse_metrics(metrics_json)
    if feedback is not None and ops:
        _record_op_feedback(feedback, ops, cfg.execution.morsel_rows, plan.ops, usage)
    return out, ops, usage


def execute_local_parquet(
    plan: PhysicalPlan,
    sources: list[list[pa.RecordBatch]],
    driving: int,
    read: ParquetUnitRead,
    memory_budget: int,
    feedback: FeedbackSink | None = None,
    resident_reads: dict[int, ParquetUnitRead] | None = None,
) -> tuple[list[pa.RecordBatch], list[dict], dict]:
    """Execute `plan` in-process with `sources[driving]` read from Parquet by the engine's workers.

    Each worker decodes its own row groups and pushes them straight through its pipeline
    (`bc_interp::stream::chunked::execute_units`), so decoding overlaps computing and the driving
    relation is never resident. `sources[driving]` is the zero-row schema carrier; the budget is
    `execute_local_chunked`'s. The measured counts are recorded into `feedback` as the resident
    executor records its own. Returns ``(batches, ops, usage)`` as `execute_local_metered` does.

    `resident_reads` names other sources the engine reads itself, whole, before it runs: for
    each, `sources[i]` is its zero-row schema carrier, replaced by the rows read.
    """
    cfg = active_config()
    engine_cfg = cfg.engine_config_json_with(
        plan.op_budgets(),
        prefer_materializing_aggregate=plan.prefer_materializing_aggregate,
        prefer_sideways=plan.prefer_sideways,
    )
    native = engine()
    _ensure_native_tracing(native)
    out, metrics_json = native.execute_plan_parquet(
        plan.to_json(),
        sources,
        driving,
        read.uris,
        read.columns,
        read.predicate,
        read.batch_size,
        engine_cfg,
        current_query_id() or None,
        memory_budget,
        [
            (i, r.uris, r.columns, r.predicate, r.batch_size)
            for i, r in sorted((resident_reads or {}).items())
        ],
    )
    ops, usage = _parse_metrics(metrics_json)
    if feedback is not None and ops:
        _record_op_feedback(feedback, ops, cfg.execution.morsel_rows, plan.ops, usage)
    return out, ops, usage


def _parse_metrics(metrics_json: str) -> tuple[list[dict], dict]:
    """The ``ops`` list and ``query`` block of a metrics document; empty when it is malformed."""
    try:
        doc = json.loads(metrics_json)
        return _ops_of(doc), doc.get("query") or {}
    except (ValueError, TypeError, AttributeError):
        return [], {}


def execute_local_metered(
    plan: PhysicalPlan,
    sources: list[list[pa.RecordBatch]],
    feedback: FeedbackSink | None = None,
) -> tuple[list[pa.RecordBatch], list[dict], dict]:
    """Execute and return ``(batches, ops, usage)``.

    `ops` is *this run's* raw per-operator `ExecMetrics` (one dict per operator: ``op_id``,
    ``kind``, ``rows_in``, ``rows_out``, ``elapsed_ns``, ``peak_bytes``, ``spilled``,
    ``backend``, ``cpu_ns``, ``threads``). `usage` is the document's ``query`` block — what
    the whole execution cost the machine (CPU, peak RSS, faults, real block-device bytes).

    The two are separate because they hold on different tiers. Per-operator hardware
    counters are only sound where each operator owns an exclusive wall interval, which the
    streaming executor — the default — does not give them, so it reports zeros. The
    whole-execution reading is measured at the FFI boundary and holds everywhere, which
    makes it the one that answers "what did this cost" on the common path.

    Core *measures*; this is the same metered native call the feedback loop uses,
    surfaced directly so the control plane can report measured per-operator stats
    (`Dataset.stats()` / `explain(analyze=True)`). When `feedback` is supplied the
    same ops are also recorded into the sink, so a profiled run still feeds the
    learning loop. A malformed/empty metrics document yields an empty `ops` list and an
    empty `usage` rather than raising.
    """
    _native = engine()
    # The same tracing bridge `LocalExecutor.execute` installs. Without it a session whose
    # queries are *all* profiled (`stats()` / `explain(analyze=True)`) — which is exactly
    # when data-plane traces are wanted — never got any, because this second entry point to
    # the same native call silently skipped the install.
    _ensure_native_tracing(_native)
    cfg = active_config()
    plan_json, batches = plan.to_json(), engine_sources(sources)
    # The routing hint travels with the budgets, exactly as `LocalExecutor.execute` ships it.
    # Dropping it here silently disarmed the whole optimization on the ordinary path:
    # `collect()` reaches the engine through *this* entry point, so a plan Kyber had marked
    # as a materializing aggregate was executed as a streaming one anyway — and only a run
    # that took the unmetered wrapper ever saw the faster route.
    engine_config = cfg.engine_config_json_with(
        plan.op_budgets(),
        prefer_materializing_aggregate=plan.prefer_materializing_aggregate,
        prefer_sideways=plan.prefer_sideways,
    )
    started = time.perf_counter_ns()
    out, metrics_json = _native.execute_plan_metered(
        plan_json, batches, engine_config, current_query_id() or None
    )
    call_ns = time.perf_counter_ns() - started
    ops, usage = _parse_metrics(metrics_json)
    if usage:
        # Timed here because the engine's own figures cover only its inside: the difference
        # is the FFI crossing in both directions (`QueryUsage.ffi_ms`).
        usage["call_ns"] = call_ns
    if feedback is not None and ops:
        _record_op_feedback(feedback, ops, cfg.execution.morsel_rows, plan.ops, usage)
    return out, ops, usage
