"""What each dashboard page asks the catalog for: filtered, sorted, counted and cut to a page.

Everything here is a pure read. The browser never receives more than a page of rows, so the
dashboard costs the same to open whether it knows ten pipelines or ten thousand.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from batcher.observe.catalog.filters import PIPELINE_FIELDS, RUN_FIELDS, Query, parse
from batcher.observe.catalog.findings import RULES, SEVERITIES
from batcher.observe.catalog.index import Catalog, Pipeline
from batcher.observe.catalog.summary import RunSummary

__all__ = [
    "Ask",
    "home",
    "open_problems",
    "pipelines_page",
    "problems_page",
    "repeated_problems",
    "runs_page",
    "search",
]

_MAX_LIMIT = 10_000
#: Up to this many runs are drawn one by one; past it they are counted into bars.
_MAX_POINTS = 400
_BARS = 60
#: The bars of the front page's strip: half an hour each once there is a full day of runs.
_DAY_BARS = 48
_RUN_SORTS = frozenset(
    [
        "started",
        "duration",
        "title",
        "status",
        "ratio",
        "cpu",
        "read",
        "returned",
        "memory",
        "spill",
        "estimate",
        "label",
        "id",
    ]
)
_PIPELINE_SORTS = frozenset(
    [
        "last",
        "name",
        "status",
        "runs",
        "failed",
        "median",
        "p95",
        "total",
        "last_ms",
        "first_seen",
        "label",
    ]
)
_STATUS_ORDER = {
    "failing": 0,
    "failed": 0,
    "running": 1,
    "ok": 2,
    "done": 2,
    "cancelled": 3,
    "idle": 3,
}


@dataclass(frozen=True, slots=True)
class Ask:
    """What a list was asked for."""

    text: str = ""
    sort: str = ""
    offset: int = 0
    limit: int = 100
    #: Keep only the last this many seconds, or an explicit span of start times.
    last_seconds: float = 0.0
    since: float = 0.0
    until: float = 0.0
    pipeline: str = ""

    def in_time(self, wall: float) -> bool:
        """Whether a start time falls in the span asked for."""
        if self.last_seconds:
            return wall >= time.time() - self.last_seconds
        return self.since <= wall and (not self.until or wall <= self.until)

    def page(self, rows: list[Any]) -> list[dict[str, Any]]:
        """The rows of the page asked for, ready to send."""
        limit = min(max(self.limit, 1), _MAX_LIMIT)
        start = max(self.offset, 0)
        return [row.to_dict() for row in rows[start : start + limit]]


def runs_page(catalog: Catalog, ask: Ask) -> dict[str, Any]:
    """Runs matching a search, with counts and the points of the chart above them."""
    everything = catalog.runs(ask.pipeline)
    query = parse(ask.text, RUN_FIELDS)
    in_time = [r for r in everything if ask.in_time(r.started)]
    found = [r for r in in_time if query.matches(r)] if query.tests else in_time
    rows = _sorted(found, ask.sort, _RUN_SORTS, "started")
    return {
        **_about(query, everything, found, ask),
        "counts": _counts(found),
        "rows": ask.page(rows),
        "chart": _chart(found),
    }


def pipelines_page(catalog: Catalog, ask: Ask) -> dict[str, Any]:
    """Pipelines matching a search, with how many are in each state."""
    everything = catalog.pipelines()
    query = parse(ask.text, PIPELINE_FIELDS)
    found = [p for p in everything if ask.in_time(p.last) and query.matches(p)]
    rows = _sorted(found, ask.sort, _PIPELINE_SORTS, "last")
    return {
        **_about(query, everything, found, ask),
        "counts": _counts(found),
        "rows": ask.page(rows),
    }


def _about(query: Query, everything: list, found: list, ask: Ask) -> dict[str, Any]:
    return {
        "total": len(everything),
        "matched": len(found),
        "offset": max(ask.offset, 0),
        "terms": list(query.terms),
        "errors": list(query.errors),
    }


def _counts(rows: list[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        out[row.status] = out.get(row.status, 0) + 1
    return out


def _sorted(rows: list[Any], spec: str, allowed: frozenset[str], default: str) -> list[Any]:
    """Sort by a column, descending with a leading ``-``. Blanks go last either way."""
    name = spec.removeprefix("-")
    down = spec.startswith("-")
    if name not in allowed:
        name, down = default, True

    def key(row: Any) -> Any:
        if name == "status":
            return _STATUS_ORDER.get(row.status, 9)
        if name in ("name", "title"):
            return (getattr(row, "name", "") or row.title).lower() or None
        value = getattr(row, name)
        return None if value == "" else value

    known = [r for r in rows if key(r) is not None]
    blank = [r for r in rows if key(r) is None]
    return sorted(known, key=key, reverse=down) + blank


def _chart(runs: list[RunSummary]) -> dict[str, Any]:
    """Runs over time: one point each, or counted into bars when there are too many to draw."""
    if len(runs) <= _MAX_POINTS:
        return {"points": [[r.id, r.started, r.duration, r.status, r.title] for r in runs]}
    return _bars(runs, runs[-1].started, runs[0].started, _BARS)


def _bars(runs: list[RunSummary], first: float, last: float, count: int) -> dict[str, Any]:
    """How many runs started, and how many of them failed, in each of `count` equal spans."""
    width = max((last - first) / count, 1e-3)
    bars = [[first + i * width, 0, 0] for i in range(count)]
    for run in runs:
        bar = bars[min(max(int((run.started - first) / width), 0), count - 1)]
        bar[1] += 1
        bar[2] += run.status == "failed"
    return {"bars": bars, "width": width}


# --- warnings ---------------------------------------------------------------------------------


def problems_page(catalog: Catalog, *, every_run: bool = False, limit: int = 50) -> dict[str, Any]:
    """Warnings grouped by rule, each with the pipelines it affects.

    Args:
        catalog: The catalog to read.
        every_run: Count every kept run. By default only each pipeline's newest finished run
            counts, so a problem that has since gone away is not listed.
        limit: The most open and the most muted pipelines listed under one rule. `pipelines`
            and `open` still count them all.
    """
    everywhere = set(catalog.muted_everywhere())
    rules: dict[str, dict[str, Any]] = {}
    for pipeline in catalog.pipelines():
        for rule, hits in _hits(catalog, pipeline, every_run).items():
            entry = rules.setdefault(
                rule,
                {
                    "rule": rule,
                    "title": RULES.get(rule, rule),
                    "severity": "info",
                    "muted": rule in everywhere,
                    "runs": 0,
                    "affected": [],
                },
            )
            run, problem = hits[0]
            entry["severity"] = min(entry["severity"], problem["severity"], key=SEVERITIES.index)
            entry["runs"] += len(hits)
            entry["affected"].append(
                {
                    "pipeline": pipeline.id,
                    "name": pipeline.name or pipeline.title,
                    "muted": rule in everywhere or rule in pipeline.muted,
                    "runs": len(hits),
                    "run": run.id,
                    "started": run.started,
                    "problem": problem,
                }
            )
    for entry in rules.values():
        found = sorted(entry["affected"], key=lambda a: -a["started"])
        unmuted, muted = ([a for a in found if a["muted"] is m] for m in (False, True))
        entry["pipelines"], entry["open"] = len(found), len(unmuted)
        entry["last"] = found[0]["started"]
        # Cut separately: a long open list would otherwise push every muted one off the end.
        entry["affected"] = unmuted[:limit] + muted[:limit]
    ranked = sorted(
        rules.values(), key=lambda e: (SEVERITIES.index(e["severity"]), -e["open"], -e["last"])
    )
    return {"rules": ranked}


def _hits(
    catalog: Catalog, pipeline: Pipeline, every_run: bool
) -> dict[str, list[tuple[RunSummary, dict[str, Any]]]]:
    """Per rule, the runs of a pipeline it was raised on, newest first."""
    ended = [r for r in catalog.runs(pipeline.id) if r.status != "running"]
    out: dict[str, list[tuple[RunSummary, dict[str, Any]]]] = {}
    for run in ended if every_run else ended[:1]:
        for problem in {p["rule"]: p for p in reversed(run.problems)}.values():
            out.setdefault(problem["rule"], []).append((run, problem))
    return out


def repeated_problems(catalog: Catalog, key: str) -> list[dict[str, Any]]:
    """The rules raised on more than one kept run of a pipeline, most often first.

    Each carries the newest finding, how many runs had it, and out of how many that finished.
    """
    ended = [r for r in catalog.runs(key) if r.status != "running"]
    counts: dict[str, dict[str, Any]] = {}
    for run in ended:
        for problem in {p["rule"]: p for p in run.problems}.values():
            entry = counts.setdefault(problem["rule"], {**problem, "run": run.id, "count": 0})
            entry["count"] += 1
    found = [{**e, "title": RULES[e["rule"]], "of": len(ended)} for e in counts.values()]
    return sorted((e for e in found if e["count"] > 1), key=lambda e: -e["count"])


def open_problems(catalog: Catalog) -> int:
    """How many pipelines need somebody to look at them, leaving out notes and muted rules."""
    everywhere = set(catalog.muted_everywhere())
    return sum(1 for p in catalog.pipelines() if _is_open(p, everywhere))


def _is_open(pipeline: Pipeline, everywhere: set[str]) -> bool:
    ignored = everywhere | set(pipeline.muted)
    return any(p["severity"] != "info" and p["rule"] not in ignored for p in pipeline.problems)


# --- the front page and search ------------------------------------------------------------------


def home(catalog: Catalog, *, rows: int = 8) -> dict[str, Any]:
    """What a person opening the dashboard should see first."""
    pipelines = catalog.pipelines()
    everywhere = set(catalog.muted_everywhere())
    needs = [p for p in pipelines if _is_open(p, everywhere)]
    needs.sort(key=lambda p: (p.status != "failing", -p.last))
    kept = [p for p in pipelines if p.runs]
    now = time.time()
    since = now - 86_400
    recent = [r for r in catalog.runs() if r.started >= since]
    return {
        "pipelines": len(pipelines),
        "runs": len(catalog.runs()),
        "day": {
            "runs": len(recent),
            "failed": sum(r.status == "failed" for r in recent),
            "time": sum(r.duration for r in recent),
        },
        # The span starts at the first run of the day, so a morning's work is not one lone bar.
        "activity": _bars(recent, min(recent[-1].started, now - 60), now, _DAY_BARS)
        if recent
        else None,
        "running": [r.to_dict() for r in catalog.runs() if r.status == "running"][:rows],
        "needs": [p.to_dict() for p in needs[:rows]],
        "n_needs": len(needs),
        "starred": [p.to_dict() for p in pipelines if p.starred][:rows],
        "costly": [p.to_dict() for p in sorted(kept, key=lambda p: -p.total)[:rows]],
        "recent": [r.to_dict() for r in catalog.runs()[:rows]],
    }


def search(catalog: Catalog, text: str, *, limit: int = 6) -> dict[str, Any]:
    """Everything whose name, id, table, column, tag or error mentions `text`.

    Args:
        catalog: The catalog to read.
        text: What to look for. Every word must match.
        limit: The most results of each kind.

    Returns:
        Pipelines and runs, and the tables, columns, tags and labels the text names.
    """
    words = text.lower().split()
    if not words:
        return {"pipelines": [], "runs": [], "terms": []}
    pipelines = catalog.pipelines()
    hits = [p for p in pipelines if all(w in p.text for w in words)]
    hits.sort(key=lambda p: _rank(p, words))
    # A pipeline's runs all share its name, so a run is listed only for what is its own.
    runs = [r for r in catalog.runs() if all(w in f"{r.id} {r.error}".lower() for w in words)]
    terms: dict[tuple[str, str], int] = {}
    whole = " ".join(words)
    for p in pipelines:
        for kind, values in (
            ("source", p.sources),
            ("column", p.columns),
            ("tag", p.tags),
            ("label", (p.label,) if p.label else ()),
        ):
            for value in values:
                if whole in value.lower():
                    terms[kind, value] = terms.get((kind, value), 0) + 1
    ranked = sorted(terms.items(), key=lambda t: (-t[1], t[0]))
    return {
        "pipelines": [p.to_dict() for p in hits[:limit]],
        "n_pipelines": len(hits),
        "runs": [r.to_dict() for r in runs[:limit]],
        "n_runs": len(runs),
        "terms": [{"kind": k, "value": v, "pipelines": n} for (k, v), n in ranked[:limit]],
    }


def _rank(pipeline: Pipeline, words: list[str]) -> tuple[int, int, float]:
    """Best first: a name that starts with the text, then one that has it, then the rest."""
    name = (pipeline.name or pipeline.title).lower()
    where = 0 if name.startswith(words[0]) else 1 if all(w in name for w in words) else 2
    return where, not pipeline.starred, -pipeline.last
