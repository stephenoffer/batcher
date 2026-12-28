"""The bounded in-memory record of recent engine activity — the UI's data model.

One bus sink that folds the flat `Event` stream into the shape a human asks about: a
list of queries, each with its operators, its live progress, its decisions, and the log
lines emitted while it ran. The web UI serves this; nothing else in the engine reads it.

Bounded on purpose. A long-lived process (a notebook, a service) would otherwise grow a
list forever, so full run documents and logs live in `deque(maxlen=...)` ring buffers and the
oldest simply fall off. What outlasts them is the `catalog`: a small summary of each run, for
far more runs, which also covers the ones other processes left in the per-query JSON event log
(`api/terminal/event_log.py`). Opening an older run reads its document back from there.

Thread-safe because the bus is: morsel progress arrives from engine threads while an HTTP
handler thread is serializing a snapshot. Every mutation and every read takes `_lock`, and
reads return deep-enough copies that a caller can never observe a half-updated query.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from statistics import median
from typing import Any

from batcher._internal import events
from batcher._internal.concurrency.providers import ask
from batcher._internal.logging import get_logger
from batcher.config import active_config
from batcher.observe.analytics import (
    compare_runs,
    failure_groups,
    health_report,
    operator_rollup,
    percentiles,
    pipeline_report,
    throughput_series,
)
from batcher.observe.catalog import Catalog, Feed, RunSummary, SavedRuns
from batcher.observe.catalog.summary import ended_as
from batcher.observe.inference import InferenceProgress
from batcher.observe.live import ResourceHistory, StreamHistory
from batcher.observe.pipelines import PipelineRegistry, group_pipelines
from batcher.observe.records import QueryRecord, StageRecord

__all__ = ["ActivityStore", "QueryRecord", "StageRecord"]

#: How many full run documents and log lines the ring buffers retain.
DEFAULT_MAX_QUERIES = 100
DEFAULT_MAX_LOGS = 10_000
#: How many of a pipeline's runs a run page lists, and a pipeline page analyzes.
_MAX_SIBLINGS = 100
_MAX_ANALYZED = 40
#: Phase changes kept per run. A staged query repeats its phases once per stage.
_MAX_PHASES = 200
#: How long one reading of the learned store is served for.
_LEARNED_FOR_S = 3.0
_LEVELS = {"DEBUG": 10, "INFO": 20, "WARNING": 30, "ERROR": 40, "CRITICAL": 50}

#: Event kinds that describe *how the work is being executed* rather than what the query
#: did — partition completion, GPU load, inference throughput, dropped rows, actor pool
#: size. They are folded by `InferenceProgress`, not by the query record.
_LIVE_KINDS = frozenset(
    {
        events.PARTITION,
        events.GPU,
        events.INFER,
        events.SKIPPED,
        events.MALFORMED,
        events.POOL,
        events.RECOVERY,
    }
)


class ActivityStore:
    """A bus sink holding the last N queries and log lines, and serving them as JSON.

    Attach with `attach` (which returns a detach callable) — the store does not subscribe
    itself on construction, so a test can build one and feed it events directly.
    """

    def __init__(
        self,
        *,
        max_queries: int = DEFAULT_MAX_QUERIES,
        max_logs: int = DEFAULT_MAX_LOGS,
        registry: PipelineRegistry | None = None,
        history: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._queries: deque[QueryRecord] = deque(maxlen=max_queries)
        self._by_id: dict[str, QueryRecord] = {}
        self._logs: deque[dict[str, Any]] = deque(maxlen=max_logs)
        # The one piece of durable, writable state the dashboard owns: what a person named a
        # pipeline, keyed by the same signature Kyber keys learned stats on. Injectable so a
        # test can point it at a tmp file instead of `$BATCHER_HOME`.
        self._registry = registry if registry is not None else PipelineRegistry()
        # `history` is the event-log directory. Without one only this process's runs are known.
        self._saved = SavedRuns(history) if history is not None else None
        #: What the newest query ran under. Config belongs to a thread, and a request is served on
        #: another one, which would otherwise report the defaults.
        self.config = active_config()
        self._feed = Feed(Catalog(self._registry), self._saved)
        # Composed, not reimplemented: `InferenceProgress` already folds the distributed
        # and accelerator event kinds into a bounded per-job view, and a second fold of the
        # same events is exactly the copy-paste that lets two panels disagree about how many
        # partitions finished. This store routes those kinds to it and reads its snapshot.
        self._live = InferenceProgress()
        self.streams = StreamHistory()
        self._learned: tuple[float, dict[str, Any] | None] | None = None
        self._learned_lock = threading.Lock()
        self.resources = ResourceHistory()
        # Total lines ever appended (not `len(self._logs)`, which stops growing once the
        # ring is full). This is the cursor space `logs` reports against, so a poller can
        # tell "nothing new" apart from "everything I had was evicted".
        self._log_seq = 0

    # --- lifecycle ----------------------------------------------------------

    def attach(self) -> Callable[[], None]:
        """Subscribe this store to the event bus; returns the detach callable."""
        unsubscribe = events.subscribe(self.handle)
        self._feed.start()
        self.resources.start()

        def detach() -> None:
            unsubscribe()
            self._feed.stop()
            self.resources.stop()

        return detach

    # --- ingest -------------------------------------------------------------

    def handle(self, event: events.Event) -> None:
        """Fold one bus event into the store. This is the sink handed to `subscribe`."""
        if event.kind == events.LOG:
            self._add_log(event)
            return
        if event.kind == events.STREAM:
            self.streams.handle(event)
            return
        if event.kind in _LIVE_KINDS:
            # Distributed and accelerator telemetry. Handed straight on: these kinds carry no
            # query-record state, and they arrive from worker threads at a sampling interval
            # rather than at the query lifecycle points the rest of this method folds.
            self._live.handle(event)
            return
        with self._lock:
            if event.kind == events.QUERY_START:
                self._start_query(event)
                return
            record = self._by_id.get(event.query_id)
            if record is None:
                # An event for a query that has already aged out of the ring buffer (or
                # one emitted before its QUERY_START, which the bus does not order). Drop
                # it rather than resurrecting a partial record the UI would show as a
                # ghost query with no plan and no start time.
                return
            self._apply(record, event)

    def _start_query(self, event: events.Event) -> None:
        record = QueryRecord(
            query_id=event.query_id,
            label=str(event.fields.get("label") or event.name or event.query_id),
            signature=str(event.fields.get("signature") or ""),
            started_wall=event.wall,
            started_ts=event.ts,
            query_label=str(event.fields.get("query_label") or ""),
            cancel_id=str(event.fields.get("cancel_id") or ""),
        )
        self.config = active_config()  # a query announces itself on its own thread
        self._feed.begin(
            record.query_id, record.signature, event.wall, record.query_label, record.label
        )
        if len(self._queries) == self._queries.maxlen:
            # `deque` is about to evict the oldest; drop its index entry too or `_by_id`
            # grows without bound and keeps every evicted record alive.
            self._by_id.pop(self._queries[0].query_id, None)
        self._queries.append(record)
        self._by_id[record.query_id] = record

    def _apply(self, record: QueryRecord, event: events.Event) -> None:
        """Dispatch a non-start, non-log event onto its query record."""
        fields = event.fields
        if event.kind == events.STAGE_START:
            op_id = int(fields.get("op_id", 0))
            record.stages[op_id] = StageRecord(
                op_id=op_id,
                kind=event.name,
                est_rows=fields.get("est_rows"),
                started_ts=event.ts,
            )
        elif event.kind == events.STAGE_END:
            # Worker stages are numbered against the map sub-plan, a different op-id space
            # from the driver tree this timeline shows. Their ids collide with the driver's,
            # so folding them in here would overwrite a driver stage's numbers with an
            # unrelated operator's — the cumulative metrics export wants them, this view
            # does not.
            if fields.get("scope", "driver") != "driver":
                return
            stage = record.stages.get(int(fields.get("op_id", 0)))
            if stage is not None:
                stage.rows_out = int(fields.get("rows_out", stage.rows_out))
                stage.elapsed_ms = float(fields.get("elapsed_ms", 0.0))
                stage.cpu_ms = float(fields.get("cpu_ms", 0.0) or 0.0)
                stage.spilled = bool(fields.get("spilled", False))
                stage.spill_bytes = int(fields.get("spill_bytes", 0) or 0)
                stage.done = True
        elif event.kind == events.PROGRESS:
            # `or 0` on both, matching `STAGE_END` above: the bus is best-effort and a sink
            # that raises on a malformed payload is now *detached* after three strikes, so
            # one publisher passing `None` where a number was documented would cost the
            # dashboard its whole feed rather than one event.
            record.rows_seen += int(fields.get("rows", 0) or 0)
            record.bytes_seen += int(fields.get("bytes", 0) or 0)
        elif event.kind == events.PHASE:
            if len(record.phases) < _MAX_PHASES:
                at = (event.ts - record.started_ts) * 1000.0
                record.phases.append({"label": event.name, "at": at})
        elif event.kind == events.DECISION:
            record.decisions.append(dict(fields))
        elif event.kind == events.QUERY_END:
            record.status = "ok" if fields.get("ok", True) else "error"
            record.total_ms = float(fields.get("total_ms", 0.0))
            record.rows = int(fields.get("rows", 0))
            record.error = str(fields.get("error", ""))
            profile = fields.get("profile")
            if isinstance(profile, dict):
                record.profile = profile
            record.shortcut = str(fields.get("note") or "")
            record.preview = fields.get("preview")
            self._feed.finish(self._ended(record, fields.get("report")))

    def _ended(self, record: QueryRecord, report: dict[str, Any] | None) -> dict[str, Any]:
        """A finished run as the catalog takes it. A failure has a `report` and no profile."""
        if record.profile is None and report:
            record.profile = {"ops": [], **report}
        return {
            "id": record.query_id,
            "signature": record.signature,
            "status": "done" if record.status == "ok" else ended_as(record.error),
            "started": record.started_wall,
            "duration": record.total_ms,
            "rows": record.rows,
            "error": record.error,
            "label": record.label,
            "query_label": record.query_label,
            "profile": record.profile,
            "live": self._live.snapshot(record.query_id),
            "decisions": list(record.decisions),
            "shortcut": record.shortcut,
        }

    def _add_log(self, event: events.Event) -> None:
        with self._lock:
            self._logs.append(
                {
                    "wall": event.wall,
                    "level": event.fields.get("level", "INFO"),
                    "logger": event.name,
                    "message": event.fields.get("message", ""),
                    "fields": event.fields.get("fields") or {},
                    "query_id": event.query_id,
                }
            )
            self._log_seq += 1

    # --- read ---------------------------------------------------------------

    def queries(self) -> list[dict[str, Any]]:
        """Every retained query as a summary dict, newest first."""
        with self._lock:
            return [q.to_dict() for q in reversed(self._queries)]

    @property
    def catalog(self) -> Catalog:
        """Every known run and pipeline, including runs that have just finished."""
        self._feed.sync()
        return self._feed.catalog

    @property
    def loading(self) -> bool:
        """Whether the runs saved on disk are still being read."""
        return self._feed.loading

    def query(self, query_id: str) -> dict[str, Any] | None:
        """The full detail document for one query, or `None` when nothing has it any more.

        A run that has left the ring buffer, or that another process made, is read back from
        the event log.
        """
        catalog = self.catalog
        with self._lock:
            record = self._by_id.get(query_id)
        if record is None:
            record = self._from_saved(query_id)
        if record is None:
            return None
        summary = catalog.get(query_id)
        key = summary.pipeline if summary else record.signature
        others = catalog.runs(key) if key else []
        with self._lock:
            document = record.to_dict(
                detail=True,
                baseline=_baseline(record, others),
                siblings=[_sibling(r) for r in reversed(others[:_MAX_SIBLINGS])],
                live=_since(self._live.snapshot(query_id), record.started_ts),
            )
        document["summary"] = summary.to_dict() if summary else None
        return document

    def _from_saved(self, query_id: str) -> QueryRecord | None:
        run = self._saved.run(query_id) if self._saved is not None else None
        if run is None:
            return None
        return QueryRecord(
            query_id=query_id,
            label=run["label"],
            signature=run["signature"],
            status="error" if run["error"] else "ok",
            started_wall=run["started"],
            total_ms=run["duration"],
            rows=run["rows"],
            error=run["error"],
            decisions=list(run["profile"].get("decisions") or []),
            profile={"ops": [], **run["profile"]},
        )

    def live(self, query_id: str | None = None) -> dict[str, Any] | None:
        """Distributed and accelerator telemetry for a job, or the most recently active one.

        Args:
            query_id: The run to read, or None for whichever job last reported.

        Returns:
            The live snapshot, or None when no distributed or inference work has been seen.
        """
        return self._live.snapshot(query_id)

    def logs(self, *, since: int = 0, limit: int = 200) -> dict[str, Any]:
        """Log lines from cursor `since`, plus the cursor to pass on the next poll.

        The cursor counts lines *ever* appended, not an index into the ring buffer, so a
        poller that falls behind eviction resumes at the oldest surviving line instead of
        silently replaying or skipping.
        """
        with self._lock:
            # The oldest surviving line has cursor `_log_seq - len(_logs)`; clamp a
            # stale `since` up to it so an evicted range is skipped, not replayed.
            oldest = self._log_seq - len(self._logs)
            start = max(0, min(since, self._log_seq) - oldest)
            lines = list(self._logs)[start : start + limit]
            cursor = oldest + start + len(lines)
        return {"lines": lines, "cursor": cursor}

    @property
    def log_cursor(self) -> int:
        """How many log lines have ever arrived."""
        return self._log_seq

    def find_logs(
        self,
        text: str = "",
        *,
        level: str = "",
        query_id: str = "",
        pipeline: str = "",
        limit: int = 500,
    ) -> dict[str, Any]:
        """The newest log lines that match, newest first.

        Args:
            text: Words that must all appear in the message, the logger or the fields.
            level: The lowest level to include.
            query_id: Only lines from this run.
            pipeline: Only lines from this pipeline's runs.
            limit: The most lines to return; `matched` still counts them all.

        Returns:
            ``{"lines": [...], "matched": int, "total": int, "recording": str}``, the last being
            the lowest level the engine logs at now. Anything below it was never recorded.
        """
        with self._lock:
            held = list(self._logs)
        words = text.lower().split()
        lowest = _LEVELS.get(level.upper(), 0)
        runs = {r.id for r in self.catalog.runs(pipeline)} if pipeline else None
        found = [
            line
            for line in reversed(held)
            if _LEVELS.get(line["level"], 0) >= lowest
            and (not query_id or line["query_id"] == query_id)
            and (runs is None or line["query_id"] in runs)
            and (not words or _mentions(line, words))
        ]
        return {
            "lines": found[: max(limit, 1)],
            "matched": len(found),
            "total": len(held),
            "recording": logging.getLevelName(get_logger("observe").getEffectiveLevel()),
        }

    def pipelines(self) -> list[dict[str, Any]]:
        """Retained queries grouped into pipelines by plan shape, busiest first.

        A *pipeline* is every run of the same plan shape — the unit a person actually thinks
        in ("my nightly rollup"), as opposed to a query id, which is one execution of it.
        Grouping by `plan_signature` means two runs over different data land together while a
        structurally different query does not, and it is the same identity Kyber's learned
        stats key on, so the dashboard and the optimizer agree on what "the same query" means.

        The per-pipeline trend (`recent_ms`, oldest → newest) is what makes this worth
        grouping: a single run tells you a duration, a series tells you whether the pipeline
        is degrading.

        Returns:
            One dict per pipeline, ordered by total time spent.
        """
        with self._lock:
            queries = list(self._queries)
        # The grouping and enrichment live with the pipeline identity code, so the store
        # stays the run buffer and does not also own what "a pipeline" means across runs.
        return group_pipelines(queries, self._registry)

    def set_pipeline_meta(
        self,
        pipeline_id: str,
        *,
        name: str | None = None,
        note: str | None = None,
        tags: list[str] | None = None,
        starred: bool | None = None,
        muted: list[str] | None = None,
    ) -> dict[str, Any]:
        """Name, annotate, tag, star or mute a pipeline, persisting it across restarts.

        This touches only the pipeline registry — a small
        JSON file of what people said — never the engine or a run, so it cannot affect a
        result or a measurement.

        Args:
            pipeline_id: The pipeline's stable id (its plan signature).
            name: A new human name, or None to leave it unchanged.
            note: A new free-text note, or None to leave it unchanged.
            tags: New tags in place of the old ones, or None to leave them unchanged.
            starred: Whether it is starred, or None to leave that unchanged.
            muted: Rules whose warnings are muted for it, or None to leave them unchanged.

        Returns:
            The updated metadata as a dict.
        """
        return self._registry.set_meta(
            pipeline_id, name=name, note=note, tags=tags, starred=starred, muted=muted
        ).to_dict()

    def cancel(self, query_id: str) -> bool:
        """Ask a run of this process to stop. Returns whether it was still running."""
        with self._lock:
            record = self._by_id.get(query_id)
        if record is None or record.status != "running":
            return False
        return bool(record.cancel_id) and ask("cancel", record.cancel_id, default=False)

    def learning(self) -> dict[str, Any] | None:
        """What the optimizer has learned, with the runs and pipelines it is about named.

        Values taken from the data are left out unless `ui_result_rows` already shows rows.

        Returns:
            The report, or None before this process has run a query.
        """
        # A page asks again on every change, and a shared store can be slow to read in full.
        with self._learned_lock:
            if self._learned is None or time.monotonic() - self._learned[0] > _LEARNED_FOR_S:
                report = ask("learning", self.config, self.config.observability.ui_result_rows > 0)
                self._learned = (time.monotonic(), report and self._linked(report))
            return self._learned[1]

    def _linked(self, report: dict[str, Any]) -> dict[str, Any]:
        """The report with the runs and pipelines its entries are about."""
        catalog = self.catalog
        titles = {p.id: p.name or p.title for p in catalog.pipelines()}
        with self._lock:
            # Measurements carry the executor's id for a query, as `cancel` does.
            ids = {q.cancel_id: q.query_id for q in self._queries if q.cancel_id}
            chosen = {
                (decision.get("detail") or {}).get("signature"): (q.query_id, q.signature)
                for q in self._queries
                for decision in q.decisions or (q.profile or {}).get("decisions") or []
            }
        for join in report["joins"]:
            join["run"], pipeline = chosen.get(join["signature"], ("", ""))
            join["title"] = titles.get(pipeline, "")
        for shape in (*report["estimates"]["shapes"], *report["shapes"], *report["routes"]):
            run = catalog.get(ids.get(shape["run"], shape["run"]))
            # Every plan's own signature is its pipeline's id. Any other is a part of some plan.
            shape["pipeline"] = shape["signature"] if shape["signature"] in titles else ""
            of = shape["pipeline"] or (run.pipeline if run else "")
            shape["title"] = titles.get(of, "")
            shape["run"] = run.id if run else ""
        return report

    def learned_entries(self, family: str) -> dict[str, Any]:
        """The raw stored entries of one family of learned values."""
        shown = self.config.observability.ui_result_rows > 0
        return ask("learned_entries", family, shown, default={"entries": []})

    def details(self) -> list[dict[str, Any]]:
        """Full documents for every retained run, for the cross-run analyses.

        Built on demand rather than kept alongside the records: the DAG and insights are
        derived, so storing them too would be a second copy that can fall out of date with
        the profile it came from.
        """
        with self._lock:
            ids = [q.query_id for q in self._queries]
        return [doc for doc in (self.query(qid) for qid in ids) if doc]

    def timeseries(self) -> dict[str, Any]:
        """Throughput and run counts bucketed across the session, for the overview chart."""
        return throughput_series(self.queries())

    def operators(self) -> list[dict[str, Any]]:
        """Session-wide totals per operator kind, costliest first."""
        return operator_rollup(self.details())

    def compare(self, a_id: str, b_id: str) -> dict[str, Any]:
        """A step-by-step diff of two runs, matched by `op_id`."""
        return compare_runs(self.query(a_id), self.query(b_id))

    def failures(self) -> list[dict[str, Any]]:
        """Failed runs grouped by error message, most frequent first."""
        return failure_groups(self.queries())

    def pipeline(self, signature: str) -> dict[str, Any]:
        """Cross-run analysis for one pipeline: its steady bottleneck and recurring findings."""
        newest = [r.id for r in self.catalog.runs(signature)[:_MAX_ANALYZED]]
        return pipeline_report(signature, list(filter(None, map(self.query, newest))))

    def health(self, system: dict[str, Any]) -> dict[str, Any]:
        """The engine's current verdict and the checks behind it."""
        return health_report(self.queries(), self.details(), system)

    def summary(self) -> dict[str, Any]:
        """Engine-level counters for the UI header: totals, throughput, failures."""
        with self._lock:
            queries = list(self._queries)
        done = [q for q in queries if q.status != "running"]
        total_ms = sum(q.total_ms for q in done)
        total_rows = sum(q.rows for q in done)
        spill_bytes = sum(
            int(op.get("spill_bytes", 0))
            for q in queries
            for op in ((q.profile or {}).get("ops") or [])
        )
        return {
            "n_queries": len(queries),
            "n_running": sum(1 for q in queries if q.status == "running"),
            "spill_bytes": spill_bytes,
            "percentiles": percentiles([q.total_ms for q in done]),
            "n_failed": sum(1 for q in queries if q.status == "error"),
            "n_pipelines": len({q.signature or f"~{q.query_id}" for q in queries}),
            "total_rows": total_rows,
            "total_ms": total_ms,
            "rows_per_sec": (total_rows / (total_ms / 1000.0)) if total_ms > 0 else 0.0,
            "median_ms": median([q.total_ms for q in done]) if done else 0.0,
        }


def _since(live: dict[str, Any] | None, started: float) -> dict[str, Any] | None:
    """A live snapshot with partition finish times as milliseconds after the run began."""
    for stage in (live or {}).get("partitions", {}).get("stages", {}).values():
        stage["finished"] = [round((ts - started) * 1000.0, 1) for ts in stage["finished"]]
    return live


def _mentions(line: dict[str, Any], words: list[str]) -> bool:
    fields = " ".join(f"{k}={v}" for k, v in line["fields"].items())
    haystack = f"{line['logger']} {line['message']} {fields} {line['query_id']}".lower()
    return all(word in haystack for word in words)


def _baseline(record: QueryRecord, others: list[RunSummary]) -> dict[str, Any] | None:
    """How a run compares with the rest of its pipeline, or None when it has no peer."""
    peers = [r.duration for r in others if r.status == "done" and r.id != record.query_id]
    if not peers:
        return None
    typical = median(peers)
    return {
        "runs": len(peers),
        "median_ms": typical,
        "ratio": (record.total_ms / typical) if typical > 0 else None,
        "fastest_ms": min(peers),
        "slowest_ms": max(peers),
    }


def _sibling(run: RunSummary) -> dict[str, Any]:
    return {
        "query_id": run.id,
        "started_wall": run.started,
        "total_ms": run.duration,
        "status": {"done": "ok", "failed": "error"}.get(run.status, run.status),
        "rows": run.returned or 0,
    }
