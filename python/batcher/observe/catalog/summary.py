"""One run reduced to what a list, a filter or a search needs.

A finished run's document is tens of kilobytes: two plans, every operator, every decision.
Holding thousands of those to draw a table would cost hundreds of megabytes, so the catalog
keeps this instead and the full document is read again only when somebody opens the run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from batcher.observe.catalog.findings import estimate_miss, find_problems, slower_than_usual
from batcher.observe.catalog.names import name_plan, step_kind, step_words
from batcher.observe.insights import derive_insights

__all__ = ["RunSummary", "ended_as", "summarize"]

#: Findings the engine draws from the machine as it is *now*. Applied to a run read back from
#: disk they would describe a machine that run may never have been on.
_NOW_ONLY = frozenset({"device-bottleneck", "host-link-derated", "core-budget-mismatch"})
_MAX_ERROR = 600
#: How much of a statement a search looks in.
_MAX_SQL = 600


@dataclass(slots=True, eq=False)
class RunSummary:
    """The facts about one run that lists, filters and searches read."""

    id: str
    pipeline: str
    #: ``running``, ``done``, ``failed`` or ``cancelled``.
    status: str
    started: float
    duration: float = 0.0
    title: str = ""
    about: str = ""
    label: str = ""
    error: str = ""
    returned: int | None = None
    read: int | None = None
    cpu: float | None = None
    memory: int | None = None
    spill: int = 0
    spilled: bool = False
    estimate: float | None = None
    steps: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    output: str = ""
    distributed: bool = False
    #: How the answer was reached without running a plan, when it was (`from cache`).
    shortcut: str = ""
    #: Whether this came from the event log rather than from this process.
    saved: bool = False
    problems: list[dict[str, Any]] = field(default_factory=list)
    #: The median of this pipeline's runs before this one, how many that is, and the ratio.
    usual: float | None = None
    peers: int = 0
    ratio: float | None = None
    #: Whether the title was read off this run's own plan rather than guessed from its label.
    named: bool = False
    #: The start of the SQL it was written as, for searching.
    sql: str = ""
    text: str = ""

    def compare(self, usual: float | None, peers: int) -> None:
        """Set how this run compares with the ones before it."""
        self.problems = [p for p in self.problems if p["rule"] != "slower"]
        self.usual, self.peers, self.ratio = usual, peers, None
        if self.status != "done" or not usual:
            return
        self.ratio = self.duration / usual
        if slow := slower_than_usual(self.duration, usual, peers):
            self.problems.insert(0, slow)

    def index(self) -> None:
        """Gather the text a free-text search looks in."""
        words = (self.title, self.about, self.id, self.label, self.error, self.output, self.sql)
        self.text = " ".join(words + self.sources).lower()

    def to_dict(self) -> dict[str, Any]:
        """The run as the API sends it."""
        out = {name: getattr(self, name) for name in _PUBLIC}
        if self.status == "running":
            out["duration"] = max(0.0, (time.time() - self.started) * 1000.0)
        return out


_PUBLIC = tuple(name for name in RunSummary.__slots__ if name not in ("text", "named", "sql"))


def ended_as(error: str) -> str:
    """The status of a run that raised: ``cancelled`` when somebody stopped it, else ``failed``.

    A query that ran out of time raises the same error type and did fail, so the message decides.
    """
    stopped = error.startswith("QueryCancelledError") and error.rstrip().endswith("was cancelled")
    timed_out = "query_timeout_s" in error
    interrupted = error.startswith("KeyboardInterrupt")
    return "cancelled" if interrupted or (stopped and not timed_out) else "failed"


def summarize(run: dict[str, Any]) -> RunSummary:
    """Reduce a run to its `RunSummary`.

    Args:
        run: ``id``, ``signature``, ``status``, ``started``, ``duration``, ``rows``, ``error``,
            ``label``, ``profile`` (the run's document, or what was saved about a failure),
            ``live``, ``decisions`` and ``saved``.

    Returns:
        The summary, not yet compared with the pipeline's other runs.
    """
    profile = run.get("profile") or {}
    ops = [o for o in profile.get("ops") or [] if isinstance(o, dict)]
    measured = [o for o in ops if o.get("measured")]
    scans = [o for o in measured if step_kind(o.get("kind", "")) == "scan"]
    title, about = name_plan(
        profile.get("logical_ir"), ops, run.get("label", ""), profile.get("functions")
    )
    insights = derive_insights(profile)
    if run.get("saved"):
        insights = [i for i in insights if i["rule"] not in _NOW_ONLY]
    output = (profile.get("output") or {}).get("destination") or ""
    summary = RunSummary(
        id=run["id"],
        pipeline=run.get("signature") or profile.get("signature") or f"~{run['id']}",
        status=run["status"],
        started=run["started"],
        duration=run["duration"],
        title=title,
        about=about,
        label=str(run.get("query_label") or profile.get("query_label") or ""),
        error=str(run.get("error") or "")[:_MAX_ERROR],
        returned=run.get("rows") if run["status"] == "done" else None,
        read=sum(o.get("rows_out") or 0 for o in scans) if scans else None,
        cpu=sum(o.get("elapsed_ms") or 0.0 for o in measured) if measured else None,
        memory=(profile.get("usage") or {}).get("peak_rss_bytes") or None,
        spill=sum(o.get("spill_bytes") or 0 for o in ops) or profile.get("total_spill_bytes") or 0,
        spilled=bool(profile.get("spilled")) or any(o.get("spilled") for o in ops),
        estimate=max(map(estimate_miss, measured)) if measured else None,
        steps=tuple(dict.fromkeys(step_words(o.get("kind", "")).lower() for o in ops)),
        sources=tuple(dict.fromkeys(s for s in profile.get("sources") or [] if s)),
        columns=tuple(str(c.get("name")) for c in profile.get("columns") or []),
        output=str(output),
        distributed=bool(profile.get("distributed")),
        shortcut=str(run.get("shortcut") or ""),
        saved=bool(run.get("saved")),
        sql=str((profile.get("sql") or {}).get("text") or "")[:_MAX_SQL],
        problems=find_problems(run, insights),
        named=bool(profile.get("logical_ir") or ops or profile.get("functions")),
    )
    summary.index()
    return summary
