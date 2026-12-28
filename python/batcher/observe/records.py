"""One run as it is folded from bus events, and the full document the run page is drawn from.

Everything derived (the plan graph, the plan diff, the insights) is computed when the document
is asked for, never while the query runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from batcher.observe.dag import build_dag, explain_rows, plan_diff
from batcher.observe.insights import derive_insights

__all__ = ["QueryRecord", "StageRecord"]


@dataclass(slots=True)
class StageRecord:
    """One operator's live state — the planned estimate plus what has happened so far."""

    op_id: int
    kind: str
    est_rows: float | None = None
    rows_out: int = 0
    elapsed_ms: float = 0.0
    spilled: bool = False
    done: bool = False
    started_ts: float = 0.0
    #: CPU milliseconds summed across this operator's worker threads. `0` on an executor
    #: that cannot attribute OS counters to one operator — see `plan.profile.QueryUsage`.
    cpu_ms: float = 0.0
    #: Logical bytes the operator routed to disk. The magnitude behind `spilled`, which
    #: cannot tell a 1 GB spill from a 100 GB one.
    spill_bytes: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "kind": self.kind,
            "est_rows": self.est_rows,
            "rows_out": self.rows_out,
            "elapsed_ms": self.elapsed_ms,
            "cpu_ms": self.cpu_ms,
            "spilled": self.spilled,
            "spill_bytes": self.spill_bytes,
            "done": self.done,
        }


@dataclass(slots=True)
class QueryRecord:
    """One query's whole story: what it planned, what it did, and what it said.

    `status` is ``"running"`` until a `QUERY_END` event arrives, then ``"ok"`` or
    ``"error"``. `profile` is the full `QueryProfile` dict once finished — the same
    document the on-disk event log holds, so the UI's detail view and the archived
    artifact can never disagree.
    """

    query_id: str
    label: str = ""
    #: The plan-shape signature grouping repeated runs into one pipeline; "" if unsigned.
    signature: str = ""
    status: str = "running"
    started_wall: float = 0.0
    started_ts: float = 0.0
    total_ms: float = 0.0
    rows: int = 0
    rows_seen: int = 0
    bytes_seen: int = 0
    error: str = ""
    stages: dict[int, StageRecord] = field(default_factory=dict)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    profile: dict[str, Any] | None = None
    #: The caller's `observability.query_label`.
    query_label: str = ""
    #: How the answer was reached when no plan had to run, as a phrase (`cached result`).
    shortcut: str = ""
    #: The first rows of the result, held only when `observability.ui_result_rows` asks for them.
    preview: list[list[Any]] | None = None
    #: The executor's own id for this query: what `cancel` takes, and what the learned
    #: measurements it produced are filed under.
    cancel_id: str = ""
    #: Each control-plane phase as it began: its label, and milliseconds after the start.
    phases: list[dict[str, Any]] = field(default_factory=list)

    def timeline(self) -> list[dict[str, Any]]:
        """The phases as spans. The last one ends with the run, or is still open."""
        last = None if self.status == "running" else self.total_ms
        ends = [*(p["at"] for p in self.phases[1:]), last]
        return [
            {**p, "ms": None if end is None else max(end - p["at"], 0.0)}
            for p, end in zip(self.phases, ends, strict=False)
        ]

    def to_dict(
        self,
        *,
        detail: bool = False,
        baseline: dict[str, Any] | None = None,
        siblings: list[dict[str, Any]] | None = None,
        live: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The query as JSON. `detail` adds the per-stage, decision, and profile payload.

        The list view fetches every query on a poll interval, so it takes only the summary
        fields; the detail view fetches one query and can afford the full document.

        `baseline` carries how this run compares to the rest of its pipeline. A duration
        means little alone — 40 ms is fine or alarming depending entirely on what this same
        query usually takes — so the comparison travels with the run rather than leaving the
        reader to find the pipeline and do the arithmetic.
        """
        summary = {
            "query_id": self.query_id,
            "label": self.label,
            "signature": self.signature,
            "status": self.status,
            "started_wall": self.started_wall,
            "total_ms": self.total_ms,
            "rows": self.rows,
            "rows_seen": self.rows_seen,
            "bytes_seen": self.bytes_seen,
            "n_stages": len(self.stages),
            "n_done": sum(1 for s in self.stages.values() if s.done),
            "error": self.error,
        }
        if not detail:
            return summary
        profile = self.profile or {}
        ops = profile.get("ops", [])
        logical_ir, optimized_ir = profile.get("logical_ir"), profile.get("optimized_ir")
        return {
            **summary,
            "query_label": self.query_label or profile.get("query_label", ""),
            "shortcut": self.shortcut,
            "sources": profile.get("sources", []),
            "columns": profile.get("columns", []),
            "output": profile.get("output"),
            "raised_at": profile.get("raised_at", []),
            "preview": self.preview,
            "sql": profile.get("sql"),
            "timeline": self.timeline(),
            "cancellable": bool(self.cancel_id) and self.status == "running",
            "stages": [s.to_dict() for s in sorted(self.stages.values(), key=lambda s: s.op_id)],
            "decisions": list(self.decisions),
            "profile": self.profile,
            # Derived on read, not on ingest: all of these are pure functions of the profile,
            # and computing them while the query was still running would spend engine time on
            # a view nobody may open.
            "dag": build_dag(optimized_ir, ops),
            # The plan *as written*, alongside the plan that ran. Both documents are already
            # on the profile; showing only the second one hides the optimizer's whole
            # contribution, which is the thing this engine is built around.
            "logical_dag": build_dag(logical_ir, []),
            "plan_diff": plan_diff(logical_ir, optimized_ir),
            "explain": explain_rows(optimized_ir, ops),
            "logical_explain": explain_rows(logical_ir, []),
            "insights": derive_insights(self.profile),
            "baseline": baseline,
            # The pipeline's other runs, so the run page can offer prev/next and a compare
            # picker without a second request — and without the caller having to know that
            # "the same pipeline" means "the same signature".
            "siblings": siblings or [],
            # Distributed / batch-inference telemetry for this run: partitions done, GPU
            # load, actor pool, rows dropped. `None` for an ordinary single-node query,
            # which is the common case and must not render an empty accelerator panel.
            "live": live,
        }
