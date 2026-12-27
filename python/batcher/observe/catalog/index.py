"""The runs the dashboard knows about, and the pipelines they belong to.

A *pipeline* is every run of one plan shape. The catalog keeps a small summary of each run,
works out how it compares with the runs before it, and rolls runs up into pipelines. Pipelines
whose runs have all aged out stay listed from the registry, so what somebody named last month
can still be found.
"""

from __future__ import annotations

import threading
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, field
from heapq import nsmallest
from itertools import islice
from statistics import median, quantiles
from typing import Any

from batcher.observe.catalog.summary import RunSummary
from batcher.observe.pipelines import PipelineMeta, PipelineRegistry

__all__ = ["Catalog", "Pipeline"]

#: How many run summaries are kept, across every pipeline. The oldest are dropped first.
MAX_RUNS = 20_000
#: How many earlier runs "the usual time" is the median of.
_WINDOW = 50
_TREND = 24
#: The registry entry that holds what is muted for every pipeline.
EVERY_PIPELINE = "*"


@dataclass(slots=True, eq=False)
class Pipeline:
    """One pipeline as the lists show it."""

    id: str
    name: str
    #: The name generated from the plan, shown when nobody has given one.
    title: str
    about: str
    note: str
    tags: tuple[str, ...]
    starred: bool
    muted: tuple[str, ...]
    first_seen: float
    #: ``failing`` (the last run failed), ``running``, ``ok``, or ``idle`` (no run is kept).
    status: str
    runs: int = 0
    failed: int = 0
    median: float | None = None
    p95: float | None = None
    total: float = 0.0
    last: float = 0.0
    last_id: str = ""
    last_ms: float | None = None
    last_status: str = ""
    label: str = ""
    sources: tuple[str, ...] = ()
    columns: tuple[str, ...] = ()
    steps: tuple[str, ...] = ()
    output: str = ""
    #: What the newest finished run was flagged with: the state of the pipeline now.
    problems: list[dict[str, Any]] = field(default_factory=list)
    #: ``[id, status, milliseconds]`` for the newest runs, oldest first.
    trend: list[list[Any]] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        """The pipeline as the API sends it."""
        return {name: getattr(self, name) for name in Pipeline.__slots__ if name != "text"}


class Catalog:
    """Run summaries indexed by id and by pipeline. Safe to use from several threads."""

    def __init__(self, registry: PipelineRegistry, *, max_runs: int = MAX_RUNS) -> None:
        self.registry = registry
        self._lock = threading.RLock()
        self._max = max_runs
        self._runs: dict[str, RunSummary] = {}
        self._groups: dict[str, list[RunSummary]] = {}
        self._listed: tuple[tuple[int, int], list[Pipeline]] = ((-1, -1), [])
        self._ordered: tuple[int, list[RunSummary]] = (-1, [])
        #: Goes up on every change. A page asks for its data again only when this has moved.
        self.revision = 0

    # --- write --------------------------------------------------------------

    def add(self, runs: Iterable[RunSummary]) -> None:
        """Add runs, or replace the ones already held under the same ids."""
        with self._lock:
            for run in runs:
                self._add(run)
            extra = len(self._runs) - self._max
            if extra > 0:
                for run in nsmallest(extra, self._runs.values(), key=lambda r: r.started):
                    self._drop(run)
            self.revision += 1

    def _add(self, run: RunSummary) -> None:
        if old := self._runs.get(run.id):
            self._groups[old.pipeline].remove(old)
        self._runs[run.id] = run
        group = self._groups.setdefault(run.pipeline, [])
        at = bisect_right(group, run.started, key=lambda r: r.started)
        group.insert(at, run)
        # Only the runs whose window reaches back to this one can change. Runs mostly arrive in
        # order, so that is nearly always this one alone.
        for i in range(at, min(at + _WINDOW + 1, len(group))):
            earlier = (
                r.duration
                for r in islice(reversed(group), len(group) - i, None)
                if r.status == "done"
            )
            before = list(islice(earlier, _WINDOW))
            group[i].compare(median(before) if len(before) > 1 else None, len(before))
        if not run.named:
            # Nothing is known about a plan while it runs, but this pipeline has run before.
            known = self.registry.get(run.pipeline)
            if known is not None and known.title:
                run.title, run.about = known.title, known.about
                run.index()
        if run.status != "running":
            self.registry.remember(
                run.pipeline,
                title=run.title if run.named else "",
                about=run.about,
                status=run.status,
                started=run.started,
                ms=run.duration,
            )

    def _drop(self, run: RunSummary) -> None:
        del self._runs[run.id]
        group = self._groups[run.pipeline]
        group.remove(run)
        if not group:
            del self._groups[run.pipeline]

    # --- read ---------------------------------------------------------------

    def __contains__(self, run_id: str) -> bool:
        return run_id in self._runs

    def get(self, run_id: str) -> RunSummary | None:
        """One run, or None when it is not held."""
        return self._runs.get(run_id)

    def runs(self, pipeline: str = "") -> list[RunSummary]:
        """Every run, newest first; or only one pipeline's."""
        with self._lock:
            if pipeline:
                return self._groups.get(pipeline, [])[::-1]
            if self._ordered[0] != self.revision:
                ordered = sorted(self._runs.values(), key=lambda r: r.started, reverse=True)
                self._ordered = (self.revision, ordered)
            return self._ordered[1]

    def pipelines(self) -> list[Pipeline]:
        """Every pipeline with a kept run or a remembered name, most recent first."""
        with self._lock:
            version = (self.revision, self.registry.revision)
            if self._listed[0] != version:
                known = self.registry.all()
                found = [
                    _roll_up(key, runs, known.get(key) or PipelineMeta())
                    for key, runs in self._groups.items()
                ]
                found += [
                    _remembered(key, meta)
                    for key, meta in known.items()
                    if key not in self._groups and (meta.title or meta.name)
                ]
                found.sort(key=lambda p: p.last, reverse=True)
                self._listed = (version, found)
            return self._listed[1]

    def pipeline(self, key: str) -> Pipeline | None:
        """One pipeline, or None when nothing is known under that id."""
        return next((p for p in self.pipelines() if p.id == key), None)

    def muted_everywhere(self) -> tuple[str, ...]:
        """The rules muted for every pipeline."""
        meta = self.registry.get(EVERY_PIPELINE)
        return meta.muted if meta else ()


def _roll_up(key: str, runs: list[RunSummary], meta: PipelineMeta) -> Pipeline:
    """One pipeline from its runs, oldest first."""
    ended = [r for r in runs if r.status != "running"]
    times = [r.duration for r in runs if r.status == "done"]
    newest = runs[-1]
    last = ended[-1] if ended else newest
    # A failed run knows little about its plan, so the description comes from one that finished.
    told = next((r for r in reversed(ended) if r.status == "done"), last)
    # Stopping a run says nothing about the pipeline, so the one before it decides.
    judged = next((r.status for r in reversed(ended) if r.status != "cancelled"), "")
    status = {"failed": "failing", "done": "ok"}.get(judged, "idle")
    pipeline = Pipeline(
        id=key,
        name=meta.name,
        title=told.title,
        about=told.about,
        note=meta.note,
        tags=meta.tags,
        starred=meta.starred,
        muted=meta.muted,
        first_seen=min(meta.first_seen_wall or runs[0].started, runs[0].started),
        status="running" if newest.status == "running" else status,
        runs=len(runs),
        failed=sum(r.status == "failed" for r in runs),
        median=median(times) if times else None,
        p95=quantiles(times, n=20, method="inclusive")[-1] if len(times) >= 20 else None,
        total=sum(r.duration for r in ended),
        last=newest.started,
        last_id=newest.id,
        last_ms=last.duration if ended else None,
        last_status=last.status,
        label=next((r.label for r in reversed(runs) if r.label), ""),
        sources=told.sources or last.sources,
        columns=told.columns,
        steps=told.steps,
        output=told.output,
        problems=last.problems if ended else [],
        trend=[[r.id, r.status, r.duration] for r in runs[-_TREND:]],
    )
    return _searchable(pipeline)


def _remembered(key: str, meta: PipelineMeta) -> Pipeline:
    """A pipeline none of whose runs are kept any more."""
    return _searchable(
        Pipeline(
            id=key,
            name=meta.name,
            title=meta.title,
            about=meta.about,
            note=meta.note,
            tags=meta.tags,
            starred=meta.starred,
            muted=meta.muted,
            first_seen=meta.first_seen_wall,
            status="idle",
            last=meta.last_wall,
            last_ms=meta.last_ms or None,
            last_status=meta.last_status,
        )
    )


def _searchable(p: Pipeline) -> Pipeline:
    words = (p.name, p.title, p.about, p.note, p.id, p.label, p.output, *p.tags, *p.sources)
    p.text = " ".join(words).lower()
    return p
