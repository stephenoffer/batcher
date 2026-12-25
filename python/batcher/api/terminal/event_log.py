"""Per-query event log — one JSON document per query (Spark's event-log analog).

When ``observability.event_log`` is on, each executed query writes a structured record to
``$BATCHER_HOME/logs`` (or ``~/.batcher/logs``): the logical and optimized plan, the
Kyber/Carbonite decisions, and the measured per-operator profile — the same `QueryProfile`
`explain(analyze=True)` renders. It is the developer/operator artifact for understanding,
after the fact, what a query planned and did.

It is **on by default** (`ObservabilityConfig.event_log`, and `docs/configuration/options.md`
documents it that way). An enabled log attaches the collector for the whole query and then
assembles, JSON-encodes, and writes one document per query — ~0.3 ms, which on a small
`collect()` is a quarter of the entire control plane. That is a real cost on every query,
for an artifact many callers have no reader for; `explain(analyze=True)` and `stats()`
produce the same profile on demand, so `event_log=False` gets the overhead back.

Note the cost is *not* the disk: the write is a page-cached `open`/`write`/`close`. The
expensive part is the profile assembly and the `json.dumps`, which is GIL-bound Python.

Moving only the *write* to a background thread measured no improvement (1.13 ms async vs
1.09 ms sync), and that is why the whole document used to be produced inline. Deferring the
assembly and the encode as well — everything after the engine returns — is a different
trade. It takes **0.9-1.35 ms off the latency to result** of a warm TPC-H sf1 q2/q8/q17
(paired A/B with the writer idle before each timed run), and ~0.4 ms off each query of a
tight back-to-back loop, where the deferred Python still competes with the next query for
the GIL. (An A/B alternating single runs read 2.0-2.7 ms; it was biased, charging each
deferred run's write to the inline run after it.) So when the file is the only consumer (no
bus subscriber, no OTel, no OpenLineage) the document goes through one ordered background
writer (`_WRITER`), and anything that reads the directory calls `flush_event_log` first.

The collector is attached to the execution context only when the feature is on, so a
disabled event log adds nothing.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import time
from collections import deque
from collections.abc import Iterator, Sequence
from itertools import count
from pathlib import Path
from typing import Any

from batcher._internal.concurrency.serial import SerialWorker
from batcher._internal.logging import note_suppressed
from batcher._internal.paths import private_dir, write_private
from batcher.plan.profile import ProfileCollector
from batcher.plan.types import logical_bytes

__all__ = [
    "event_log_collector",
    "flush_event_log",
    "pipeline_signature",
    "query_label",
    "report_failure",
    "report_shortcut",
    "report_stream",
    "start_query_report",
    "write_event_log",
]

# Per-process query counter, so two queries in the same millisecond get distinct ids.
_counter = count()

# The one writer every deferred document goes through, in report order — see `write_event_log`.
_WRITER = SerialWorker("batcher-event-log", capacity=256)


def event_log_collector() -> ProfileCollector | None:
    """A `ProfileCollector` when a profile consumer is enabled, else `None` (zero overhead).

    The same measured profile feeds the JSON event log, the OpenTelemetry span emit, and
    the event bus (the dashboard's timeline and plan DAG), so the collector is attached
    when *any* of them is on and the (small) profile-assembly cost is paid once for all
    three. Checking the bus matters: without it, opening the dashboard with the event log
    turned off would show queries appearing and finishing but no per-operator detail —
    the profile would never have been measured.
    """
    from batcher._internal import events
    from batcher.config import active_config

    obs = active_config().observability
    if not (obs.event_log or obs.otel_traces or obs.openlineage or events.listening()):
        return None
    return ProfileCollector()


def pipeline_signature(plan: object) -> str:
    """A stable hash of `plan`'s *shape*, used to group runs into a pipeline.

    Two runs of the same pipeline over different data share a signature; a structurally
    different query does not. Reuses Kyber's `plan_signature` — the same identity the
    learned-stats loop keys on — rather than inventing a second scheme, so "the dashboard's
    pipeline" and "the thing the optimizer learned about" are the same thing.

    Args:
        plan: The `LogicalPlan` about to execute.

    Returns:
        A short hex signature, or `""` if the plan cannot be signed.
    """
    try:
        from batcher.kyber.signature import plan_signature

        return plan_signature(plan)
    except Exception as exc:  # an unsignable plan must not fail the query
        note_suppressed("api", "sign the plan for the event log", exc)
        return ""


def start_query_report(label: str, signature: str = "") -> str:
    """Allocate this query's id, announce it on the event bus, and return the id.

    Called by the conductor before execution so the terminal progress bar and the dashboard
    can show a query *while* it runs, not only once it has finished. The id it mints is the
    same one `write_event_log` later stamps on the profile and the on-disk document, so the
    live view and the archived artifact refer to the query by one name.

    Returns `""` when no sink is attached and lineage emission is off, which is the
    default. Minting an id costs a
    `strftime` and a `getpid`, and this runs on every terminal op — so the common case,
    where nobody is watching, must not pay for a name nothing will ever read.

    Args:
        label: A short human name for the query (the terminal op and root operator).
        signature: The pipeline signature from `pipeline_signature`, grouping repeated runs.

    Returns:
        The query id, to hand back to `write_event_log`, or `""` if nothing is listening.
    """
    from batcher._internal import events
    from batcher.api.terminal.lineage import openlineage_enabled

    # Lineage emission consumes the id too: without this the START event minted its own
    # placeholder and the COMPLETE event used the one `write_event_log` allocated, so the
    # two halves of one run reached the backend as two unrelated runs. `events.listening()`
    # is checked first so the common case still costs one attribute read.
    if not (events.listening() or openlineage_enabled()):
        return ""
    query_id = _query_id(next(_counter))
    events.publish(
        events.QUERY_START,
        query_id=query_id,
        name=label,
        label=label,
        signature=signature,
        query_label=user_query_label(),
    )
    return query_id


def user_query_label() -> str:
    """The caller's `observability.query_label` for the query running now, or ``""``.

    Read on the caller's thread, where the scope that set it is active: the event-log
    writer thread would see the process default instead.

    Returns:
        The label, or the empty string when none is set.
    """
    from batcher.config import active_config

    return active_config().observability.query_label


def write_event_log(
    collector: ProfileCollector | None,
    *,
    total_ms: float,
    rows: int,
    query_id: str | None = None,
    plan: object = None,
    sources: list | None = None,
) -> None:
    """Report `collector`'s profile: the JSON event log and/or OpenTelemetry spans.

    Writes no profile when no consumer is enabled (`collector is None`) or the query never
    reached the optimizer (a metadata-answered fast path leaves `optimized_ir` unset) — but
    it still closes the query out on the event bus, because a `QUERY_START` that never gets
    its `QUERY_END` leaves a progress bar spinning and a dashboard row stuck on "running"
    for a query that finished. The profile is assembled once and fed to both sinks.
    Best-effort: a filesystem or exporter error is swallowed so observability never fails a
    query.

    `plan` and `sources` are what let a **`map_batches`/ML pipeline** report at all. That
    shape has no engine IR — `to_ir()` deliberately raises on an opaque UDF — so
    `optimized_ir` stays `None` and the early return above used to swallow it whole: no
    event-log document, no spans, no stage events, and therefore no operators, no rows
    scanned and no machine cost in the metrics export. Only `query_start` and `query_end`
    ever reached the bus. The orchestrator *did* measure every stage into the
    `StageRecorder` all along; `stats()` rendered it against the logical tree and nothing
    else consumed it. Given the plan, this takes the same route `stats()` does, so the
    batch-inference pipeline is observable through the same four surfaces as a relational
    query rather than being the one shape that reports nothing.

    Assembling the profile is not free — it walks every operator and renders the whole
    document to a plain dict — so it happens only once something will actually read it: a
    bus subscriber, the JSON event log, or an OTel exporter. With none attached, this closes
    the query out on the bus and stops.

    **`ObservabilityConfig.event_log` defaults to `True`, so by default one *is* attached.**
    An earlier version of this note claimed the opposite — that the default kept observability
    off the critical path of a sub-second query — which was never true of the shipped default.
    Measured on a `filter -> group_by -> sum`, the render plus dump plus write costs **+0.32 ms
    (+23%) at 1,000 rows and +1.11 ms (+34%) at 2,000,000**, because the document grows with
    the plan while the fixed part does not amortize on a small query.

    That is the price of every query leaving a debuggable artifact, and it is a deliberate
    default rather than an oversight — but it is a price, and this is where someone chasing
    per-query overhead will look for it. To get the behavior the old wording described, set
    `observability.event_log` to `False` through `bt.set_config` / `bt.config_context`, or
    export `BATCHER_OBSERVABILITY_EVENT_LOG=0`.
    """
    if collector is None or not _has_something_to_report(collector, plan):
        _publish_end(query_id, total_ms=total_ms, rows=rows, profile=None)
        return
    from batcher._internal import events
    from batcher.api.terminal.lineage import openlineage_enabled
    from batcher.api.terminal.otel import otel_enabled
    from batcher.config import active_config

    cfg = active_config().observability
    if not (cfg.event_log or events.listening() or otel_enabled() or openlineage_enabled()):
        _publish_end(query_id, total_ms=total_ms, rows=rows, profile=None)
        return
    # The file is the only consumer, and nothing reads it until the query has returned
    # (`flush_event_log` is what a reader calls first). So the assembly, the encode and the
    # write — ~1 ms of a warm TPC-H sf1 query's latency — run on `_WRITER` instead of between
    # the engine returning and the caller getting its rows. A full queue writes inline.
    file_only = cfg.event_log and not (
        events.listening() or otel_enabled() or openlineage_enabled()
    )
    label = user_query_label()
    if file_only and _WRITER.submit(
        _emit, collector, plan, sources, total_ms, rows, query_id, label
    ):
        return
    _emit(collector, plan, sources, total_ms, rows, query_id, label)


def flush_event_log(timeout_s: float | None = None) -> bool:
    """Wait for every event-log document already reported to reach the log directory.

    Documents are written off the query's critical path when the file is their only reader
    (see `write_event_log`), so a caller that reads the directory itself calls this first.

    Examples:
        .. doctest::

            >>> from batcher.api.terminal.event_log import flush_event_log
            >>> flush_event_log(5.0)
            True

    Args:
        timeout_s: The most to wait, or None to wait as long as it takes.

    Returns:
        Whether every pending document had been written when this returned.
    """
    return _WRITER.flush(timeout_s)


def _emit(
    collector: ProfileCollector,
    plan: object,
    sources: list | None,
    total_ms: float,
    rows: int,
    query_id: str | None,
    query_label: str = "",
) -> None:
    """Assemble one query's profile and send it to every enabled sink (`write_event_log`)."""
    from batcher._internal.logging import get_logger
    from batcher.api.terminal.lineage import emit_run_complete
    from batcher.api.terminal.otel import emit_query_spans
    from batcher.config import active_config

    cfg = active_config().observability
    seq = next(_counter)
    # Reuse the id `start_query_report` already announced, so the live view and the archived
    # document name the same query; mint one only for a caller that never announced a start.
    query_id = query_id or _query_id(seq)
    profile = _assemble(collector, plan, sources, total_ms=total_ms, rows=rows, query_id=query_id)
    # One render, both sinks: `to_dict` walks the whole operator tree, and the bus payload
    # and the on-disk document are the same document.
    document = profile.to_dict()
    if query_label:
        document["query_label"] = query_label  # the `query_label` column of `query_history()`
    _publish_stages(profile, query_id)
    _publish_end(
        query_id,
        total_ms=total_ms,
        rows=rows,
        profile=document,
        usage=document.get("usage"),
    )
    if cfg.event_log:
        try:
            log_dir = _resolve_dir(cfg.event_log_dir)
            name = f"{query_id}.json"
            write_private(os.path.join(log_dir, name), _encode(document, collector).encode("utf-8"))
            # Retention runs on every write because it is now O(1) there — see `_prune`.
            _prune(log_dir, cfg.event_log_max_files, wrote=name, seq=seq)
        except Exception:  # pragma: no cover - event logging must never break a query
            get_logger("api").debug("event-log write failed", exc_info=True)
    # The emitter is itself a no-op unless OTel is enabled and a provider is configured.
    emit_query_spans(profile)
    emit_run_complete(profile, plan, sources)


def _encode(document: dict[str, Any], collector: ProfileCollector) -> str:
    """`document` as JSON, splicing in the IR text the collector already holds.

    The two IR fields are most of the document (39 KB logical + 10 KB optimized of 76 KB on
    TPC-H q8) and both already exist as JSON on every run — the logical plan serialized its
    IR to compute its `content_key`, and a cached physical plan memoizes `to_json`. Encoding
    them again was over half of the event log's per-query cost. A field is spliced only when
    the document still holds the very dict the text was made from; anything else is encoded,
    so the output is always the document's content.
    """
    texts = {
        key: text
        for key, text, source in (
            ("logical_ir", collector.logical_ir_json, collector.logical_ir),
            ("optimized_ir", collector.optimized_ir_json, collector.optimized_ir),
        )
        if text is not None and source is not None and document.get(key) is source
    }
    if not texts:
        return json.dumps(document, default=str)
    body = json.dumps({k: v for k, v in document.items() if k not in texts}, default=str)
    spliced = ", ".join(f"{json.dumps(k)}: {text}" for k, text in texts.items())
    return "{" + spliced + "}" if body == "{}" else body[:-1] + ", " + spliced + "}"


def _is_udf_pipeline(plan: object) -> bool:
    """Whether `plan` is a `map_batches`/ML pipeline, which has no engine IR to profile."""
    if plan is None:
        return False
    from batcher import core

    return bool(core.has_map_batches(plan))


def _has_something_to_report(collector: ProfileCollector, plan: object) -> bool:
    """Whether this run measured anything worth assembling a profile from.

    Three shapes qualify and they are measured by different things. A relational query is
    measured by the engine and joined against the lowered IR, so `optimized_ir` is the tell.
    A UDF pipeline has no lowered IR at all and is measured by the orchestrator into the
    `StageRecorder` instead — checking only the former is what made the batch-inference
    shape report nothing. A staged query has an IR per stage, none of its own, and its usage.
    """
    return bool(collector.optimized_ir or collector.usage.wall_ms) or _is_udf_pipeline(plan)


def _assemble(
    collector: ProfileCollector,
    plan: object,
    sources: list | None,
    *,
    total_ms: float,
    rows: int,
    query_id: str,
):
    """The `QueryProfile` for this run, by whichever route measured it.

    The same branch `run_profiled` takes for `stats()`, so the archived document, the
    dashboard's timeline and the terminal table can never disagree about a pipeline.

    Ordered so a relational query never pays for the question: having a lowered IR settles
    it, and `has_map_batches` walks the plan tree — cheap, but this runs on every profiled
    query and the answer is already known.
    """
    if collector.optimized_ir is None and _is_udf_pipeline(plan):
        from batcher.api.terminal.profile import _udf_measured_profile

        return _udf_measured_profile(
            plan,  # type: ignore[arg-type]
            sources or [],
            collector,
            total_ms=total_ms,
            rows=rows,
            query_id=query_id,
        )
    return collector.to_profile(total_ms=total_ms, rows=rows, query_id=query_id)


def query_label(plan: object) -> str:
    """A short human name for `plan` — its root operator, e.g. ``"aggregate"``.

    Deliberately cheap and structural. The label is a glance-value on a progress bar and a
    list row, so it reads the plan's class name rather than rendering the plan text, which
    on a wide projection would be kilobytes of string work per query for a field that gets
    truncated to ~22 columns anyway.

    Args:
        plan: The `LogicalPlan` about to execute.

    Returns:
        A lowercase operator name.
    """
    return type(plan).__name__.lower()


def report_failure(query_id: str | None, *, total_ms: float, exc: BaseException) -> None:
    """Close a failed query out on the event bus and in the trace, recording the exception.

    Args:
        query_id: The id `start_query_report` returned, or None if none was announced.
        total_ms: Wall time from execution start to the failure.
        exc: The exception that ended the query.
    """
    from batcher._internal import events
    from batcher.api.terminal.lineage import emit_run_failure
    from batcher.api.terminal.otel import emit_failure_span

    label = user_query_label()
    if label:
        exc.add_note(f"query_label: {label}")
    if not query_id:
        return
    events.publish(
        events.QUERY_END,
        query_id=query_id,
        ok=False,
        total_ms=total_ms,
        rows=0,
        error=f"{type(exc).__name__}: {exc}",
        profile=None,
    )
    # A failed query used to reach the bus and nothing else: `emit_query_spans` runs off a
    # profile, and a query that raised has none. So the one class of run an operator most
    # wants to find in a trace backend was the only class that was never in it, and a
    # latency histogram built from these spans silently excluded every timeout.
    emit_failure_span(query_id, total_ms, exc)
    emit_run_failure(query_id, exc)


#: What each answered-without-executing route did, as a phrase a reader can act on.
#:
#: Carried on the `QUERY_END` event and rendered on the console summary. The route is the
#: whole point of reporting these at all: a `sum()` that took 0.2 ms because it was read off
#: a Parquet footer and one that took 0.2 ms because the data was already resident are very
#: different facts about a system, and neither is distinguishable from "no query ran".
SHORTCUT_REASONS = {
    "metadata_aggregate": "answered from source statistics, no scan",
    "metadata_count": "row count read from metadata, no scan",
    "metadata_empty": "provably empty, no scan",
    "pushed_count": "counted by the source, no rows transferred",
    "cached": "served from the cached result",
    "prepared": "replayed a prepared plan",
    "fast_path": "small-query fast path",
    "gpu": "ran on the device tier",
    "streaming_limit": "stopped reading once the limit was met",
    "streaming_peek": "bounded peek off a streaming source",
}


def report_shortcut(
    plan: object, *, route: str, rows: int, total_ms: float, documents: Sequence[dict] = ()
) -> None:
    """Report a query that a shortcut answered without reaching the executor.

    Six routes through `_collect` return a finished table before the instrumentation the
    ordinary path runs under: a prepared-plan replay, a bounded peek off a streaming source,
    a keyless aggregate answered from source statistics, a provably-empty result, the device
    tier, and the opt-in small-query fast path. Each is a correct answer to a real query and
    each was **invisible to every sink at once** -- the console printed no line, the
    dashboard showed no row, the OTel exporter emitted no span, and `batcher_queries_total`
    did not count it. A job built out of `agg()` over a statistics-bearing source therefore
    reported that it had run no queries at all, which is the shape of wrongness that reads
    as healthy.

    It also hid the optimization from the person it benefits. A shortcut that fires is worth
    saying out loud, and there was no way to find out that one had.

    Deliberately *not* routed through `start_query_report` plus `write_event_log`: there is
    no profile to assemble, because there are no operators and no measured stages. This
    announces and closes the query in one pair of events, so a progress bar cannot be left
    spinning on a query that has already returned.

    The plan is taken rather than a rendered label so that *both* the label and the pipeline
    signature are computed behind the `listening()` guard. Signing a plan hashes its shape,
    and these routes are the cheapest paths in the engine -- a `count()` read off a Parquet
    footer -- so paying for one at a call site that will usually discard it would put a real
    cost on the fastest thing Batcher does.

    Args:
        plan: The `LogicalPlan` that was answered.
        route: Which shortcut answered it; a key of `SHORTCUT_REASONS`.
        rows: Rows in the returned answer.
        total_ms: Wall time from the start of the terminal op.
        documents: `ExecMetrics` documents of what it cost, from a route that measures it.

    Returns:
        None.
    """
    from batcher._internal import events

    if not events.listening():
        return
    cost = ProfileCollector()
    for document in documents:
        cost.record_usage(document.get("query"))
    query_id = _query_id(next(_counter))
    reason = SHORTCUT_REASONS.get(route, route)
    label = query_label(plan)
    events.publish(
        events.QUERY_START,
        query_id=query_id,
        name=label,
        label=label,
        stage=reason,
        # The signature is what groups repeated runs into one pipeline in the dashboard.
        # Without it every shortcut-answered query is its own singleton -- and a `count()`
        # in a loop, which is exactly the shape these routes serve, is the case where that
        # grouping matters most.
        signature=pipeline_signature(plan),
    )
    usage = cost.usage.to_dict() if documents else None
    detail = {"shortcut": route, "note": reason}
    _publish_end(query_id, total_ms=total_ms, rows=rows, profile=None, usage=usage, **detail)


def report_stream(batches: Iterator[Any], *, label: str, signature: str = "") -> Iterator[Any]:
    """Yield `batches` unchanged, publishing per-batch progress to the event bus.

    This is the one place the engine reports *live* progress, and it can only exist on the
    streaming path: `collect` measures inside Rust and hands the profile back at the end,
    whereas `iter_batches` already surfaces each `RecordBatch` in Python, so reading
    `num_rows` off one costs nothing and touches no tuple. Per batch, not per row — an
    `O(rows)` control-plane loop would violate the data-plane boundary.

    Passes through untouched when nothing is listening, so the default path adds one
    generator frame and a tuple check per batch.

    Args:
        batches: The batch iterator to wrap.
        label: A short human name for the stream (the root operator).
        signature: The pipeline signature grouping repeated runs of this shape.

    Returns:
        An iterator yielding exactly the batches it was given.
    """
    from batcher._internal import events
    from batcher.observe import ensure_sinks

    # Streaming is a terminal op too, so it must attach the configured sinks the same way
    # `_collect` does — otherwise the one path that can report *live* progress is the one
    # path with nothing listening to it.
    ensure_sinks()
    if not events.listening():
        yield from batches
        return
    query_id = _query_id(next(_counter))
    events.publish(
        events.QUERY_START,
        query_id=query_id,
        name=label,
        label=label,
        stage="streaming",
        signature=signature,
        query_label=user_query_label(),
    )
    rows = 0
    t0 = time.perf_counter()
    try:
        for batch in batches:
            rows += batch.num_rows
            events.publish(
                events.PROGRESS,
                query_id=query_id,
                name=label,
                rows=batch.num_rows,
                bytes=logical_bytes(batch),
            )
            yield batch
    except GeneratorExit:
        # The consumer stopped early (`break`, or a `head()`-style partial read). That is
        # ordinary use of a stream, not a failure — close the query out as OK with the rows
        # actually delivered, or the progress bar would spin forever and the dashboard would
        # show a red row for a `for batch in ...: break` that did exactly what was asked.
        _publish_end(query_id, total_ms=_ms_since(t0), rows=rows, profile=None)
        raise
    except BaseException as exc:
        report_failure(query_id, total_ms=_ms_since(t0), exc=exc)
        raise
    else:
        _publish_end(query_id, total_ms=_ms_since(t0), rows=rows, profile=None)


def _ms_since(t0: float) -> float:
    """Milliseconds elapsed since the `perf_counter` reading `t0`."""
    return (time.perf_counter() - t0) * 1000.0


def _publish_stages(profile: object, query_id: str) -> None:
    """Replay the measured profile onto the bus as per-operator start/end pairs.

    The engine measures operators in Rust and hands the whole profile back at once, so the
    per-stage events are emitted here, after the fact, rather than live. That is an honest
    limit of where the measurement happens: the dashboard's timeline is exact, and it fills
    in when the query completes rather than growing during it.

    A distributed run's *worker* sub-plan is replayed too, tagged ``scope="worker"``. Its
    operators live in a separate op-id space from the driver tree, so a sink that keys on
    `op_id` must filter on the scope rather than assume the ids are unique — `observe.store`
    does. Without them a distributed query reported no scan at all, because on that path the
    scan happens on the workers and only the combine survives on the driver.
    """
    from batcher._internal import events

    if not events.listening():
        return
    for op in getattr(profile, "ops", ()):
        events.publish(
            events.STAGE_START,
            query_id=query_id,
            # Normalized here as well as on the end event, so the pair naming one `op_id`
            # cannot disagree about what that operator is called — and so a dashboard shows
            # `map_batches` beside `scan` and `hash_join` rather than one node in a
            # different case from all its neighbours.
            name=_metric_kind(op.kind),
            op_id=op.op_id,
            est_rows=None if op.est_rows != op.est_rows else op.est_rows,  # NaN → None
        )
        events.publish(events.STAGE_END, query_id=query_id, **_stage_fields(op, "driver"))
    for op in getattr(profile, "worker_ops", ()):
        events.publish(events.STAGE_END, query_id=query_id, **_stage_fields(op, "worker"))
    for decision in getattr(profile, "decisions", ()):
        events.publish(events.DECISION, query_id=query_id, **decision.to_dict())


_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def _metric_kind(kind: str) -> str:
    """One operator vocabulary for the counters, whichever tree the profile came from.

    The engine names operators by their IR tag — `scan`, `hash_join`. A UDF pipeline has no
    IR, so its profile is built off the *logical* tree and names each node by its class:
    `Scan`, `MapBatches`. Both are correct where they are rendered, and folding them into
    one counter map without reconciling them gives `scan` and `Scan` as separate series for
    the same operator — which also made "rows read from sources" miss every ML pipeline,
    because the scan it was looking for was spelled the other way.

    Snake-casing the class name lands exactly on the IR tag for every relational node and
    leaves an already-tagged name untouched, so this is a normalization rather than a second
    vocabulary. It keeps the one distinction the logical tree adds and the IR cannot:
    `MapRows` and `MapBatches` are the same node and 10-100x apart in cost, so they stay
    apart as `map_rows` and `map_batches`.

    Args:
        kind: The operator name off an `OpProfile`.

    Returns:
        The snake_case name to report it under.
    """
    return _CAMEL_BOUNDARY.sub("_", kind).lower()


def _stage_fields(op: Any, scope: str) -> dict[str, Any]:
    """The whole measured record for one operator, as `STAGE_END` fields.

    The engine measures far more than time and output rows — CPU across every worker thread,
    the bytes routed to spill, real block-device I/O, page faults, which tier ran the per-row
    work — and this event was carrying three of those fields. Everything the profile holds
    goes on the bus, because the process-wide export cannot report a figure that never
    reached it, and `plan.profile` is where the transcription already happened.
    """
    return {
        "name": _metric_kind(op.kind),
        "op_id": op.op_id,
        "scope": scope,
        # False on a path the engine did not measure — an out-of-core run, or a plan the
        # metadata fast path answered. The timeline still wants the stage; a counter must not
        # fold it in, or every such query would add operators with zero rows and zero time
        # and deflate the per-kind averages a capacity dashboard reads.
        "measured": op.measured,
        "rows_in": op.rows_in,
        "rows_out": op.rows_out,
        "elapsed_ms": op.elapsed_ms,
        "cpu_ms": op.cpu_ms,
        "threads": op.threads,
        "result_bytes": op.result_bytes,
        "peak_rss_bytes": op.peak_rss_bytes,
        "spilled": op.spilled,
        "spill_bytes": op.spill_bytes,
        "backend": op.backend,
        "minor_faults": op.minor_faults,
        "major_faults": op.major_faults,
        "vol_ctx_switches": op.vol_ctx_switches,
        "invol_ctx_switches": op.invol_ctx_switches,
        "io_read_bytes": op.io_read_bytes,
        "io_write_bytes": op.io_write_bytes,
    }


def _publish_end(
    query_id: str | None,
    *,
    total_ms: float,
    rows: int,
    profile: dict | None,
    usage: dict | None = None,
    **detail: str,
) -> None:
    """Close the query out on the bus. A no-op when the caller never announced a start.

    `usage` is carried as its own field rather than left inside `profile` so a sink that
    only wants the machine cost — the metrics collector does — never has to parse a whole
    plan document to find it. `None` on a path that assembled no profile.
    """
    from batcher._internal import events

    if not query_id:
        return
    events.publish(
        events.QUERY_END,
        query_id=query_id,
        ok=True,
        total_ms=total_ms,
        rows=rows,
        profile=profile,
        usage=usage,
        **detail,
    )


def _query_id(seq: int) -> str:
    """A sortable, process-unique per-query id: ``YYYYmmdd-HHMMSS-<pid>-<seq>``.

    The pid disambiguates concurrent processes (two batch jobs in the same second would
    otherwise both write ``...-000000.json`` and clobber each other); the per-process
    counter disambiguates queries within a process.
    """
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}-{seq:06d}"


# Resolved directories, keyed by the two inputs that determine one. Both the `mkdir`
# syscall and the resolution itself are memoized: the event log is on by default, so this
# runs on every query, and `expanduser` is not the free string work it looks like — it can
# consult the password database, and it measured 31 us per query, ~2% of the whole fixed
# per-query cost. Keying on `(configured, BATCHER_HOME)` keeps the property the per-call
# resolution was there for: change either and the next query resolves afresh.
_RESOLVED_DIRS: dict[tuple[str, str | None], Path] = {}


def _resolve_dir(configured: str) -> Path:
    """The event-log directory, created owner-only if absent (``$BATCHER_HOME/logs``).

    Private because an event-log document is not metadata: it carries the whole plan,
    including literal predicate constants, so a `WHERE ssn = '...'` ends up on disk in it.
    """
    home = os.environ.get("BATCHER_HOME")
    key = (configured, home)
    cached = _RESOLVED_DIRS.get(key)
    if cached is not None:
        return cached
    if configured:
        path = Path(configured)
    else:
        path = Path(home or os.path.join(os.path.expanduser("~"), ".batcher")) / "logs"
    private_dir(path)
    _RESOLVED_DIRS[key] = path
    return path


#: Names this process has written, oldest first, per log directory — the retention window
#: held in memory so the steady state costs a `popleft` and one `unlink` rather than a scan.
_WRITTEN: dict[Path, deque[str]] = {}

#: Writes between full directory scans. A scan is the only way to see documents *another*
#: process (or an earlier session) left, so it cannot be dropped entirely — but it is the
#: expensive half, and it does not have to run on the same cadence as the deletions.
_RESCAN_EVERY = 512


def _prune(log_dir: Path, max_files: int, *, wrote: str, seq: int) -> None:
    """Keep at most `max_files` event-log documents in `log_dir`, deleting the oldest first.

    Ordered by name, which is why `_query_id` leads with a timestamp: the id sorts the way
    the clock does, so "oldest" needs no `stat`.

    **Incremental, because the scan was the cost.** Retention was previously a
    `glob` + `sort` of the whole directory every 64 writes, and at the default cap of 200
    that measured **0.184 ms per query** — 11% of a small query's entire control plane, and
    the single largest item in the event log's budget, larger than assembling the document
    and encoding it put together. It also grew with the cap, so raising retention silently
    taxed every query.

    So the window is held in memory instead. This process knows the names it wrote and it
    wrote them in order, which is exactly the state a scan was re-deriving each time: one
    `popleft` and one `unlink` retire one document, and nothing is listed. A directory is
    scanned once, on the first write into it, to seed the window from whatever an earlier
    session left, and every `_RESCAN_EVERY` writes thereafter so that documents written by
    *other* processes sharing the directory are still collected. Between rescans a
    multi-writer directory can exceed the cap by what its other writers produced in that
    window; the cap is a retention bound on an observability artifact, not a quota, and the
    alternative was paying a scan on every query to hold it exactly.

    Args:
        log_dir: The directory holding the documents.
        max_files: Retention cap; non-positive disables pruning.
        wrote: The document just written, which joins the window as its newest entry.
        seq: This write's sequence number, which paces the reconciling rescan.
    """
    if max_files <= 0:
        return
    window = _WRITTEN.get(log_dir)
    if window is None or seq % _RESCAN_EVERY == 0:
        # The scan already sees `wrote`, so it is seeded rather than appended.
        window = deque(sorted(entry.name for entry in os.scandir(log_dir) if _is_document(entry)))
        _WRITTEN[log_dir] = window
    else:
        window.append(wrote)
    while len(window) > max_files:
        # `os.unlink` on a joined string rather than `Path.unlink`: this runs on every query,
        # and building and rendering a fresh `Path` per deletion was a third of its cost.
        with contextlib.suppress(FileNotFoundError):
            os.unlink(os.path.join(log_dir, window.popleft()))


def _is_document(entry: os.DirEntry[str]) -> bool:
    """Whether a directory entry is an event-log document (a ``*.json`` file)."""
    return entry.name.endswith(".json") and entry.is_file()
