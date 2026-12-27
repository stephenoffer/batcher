"""What is worth telling somebody about a run, stated only from what was measured.

`observe.insights` holds the engine's own analysis of a profile. This chooses the ones a person
should be warned about, adds the ones the profile alone cannot say (the run failed, it was
slower than this pipeline usually is, it lost a worker), and words them all the same way.
"""

from __future__ import annotations

import re
from typing import Any

from batcher._internal.humanize import byte_size, count, duration_ms, percent
from batcher.observe.catalog.names import step_kind, step_words

__all__ = ["RULES", "SEVERITIES", "estimate_miss", "find_problems", "slower_than_usual"]

#: Most serious first; the order findings are sorted in.
SEVERITIES = ("critical", "warning", "info")

#: Every rule a run can be flagged with, and what the dashboard calls it.
RULES = {
    "failed": "Run failed",
    "slower": "Slower than usual",
    "spill": "Spilled to disk",
    "memory": "Close to the memory limit",
    "estimate": "Row estimate far off",
    "cores": "Ran on fewer cores",
    "untimed": "Step timings are incomplete",
    "dropped": "Input was skipped",
    "workers": "Lost a worker",
    "exploding-join": "Join multiplied its rows",
    "udf-dominates": "Python function dominates",
    "per-row-map": "Python runs once per row",
    "row-exploding-stage": "Python function multiplied its rows",
    "gpu-starved": "GPU was waiting for data",
    "device-bottleneck": "GPU transfer bottleneck",
    "host-link-derated": "GPU link is running slow",
    "cpu-throttled": "CPU was throttled",
    "core-budget-mismatch": "Core budget mismatch",
    "memory-paging": "Memory was paging",
    "spilled-with-headroom": "Spilled with memory to spare",
}
#: The engine's own rules shown as it words them. The rest are left out because a finding here
#: already states them, or because the run page shows the measurement they are drawn from.
_ENGINE_RULES = frozenset(RULES) - {
    "failed",
    "slower",
    "spill",
    "memory",
    "estimate",
    "cores",
    "untimed",
    "dropped",
    "workers",
}

#: A run is only called slow against at least this many others, by this ratio and this much time.
_SLOW_PEERS = 3
_SLOW_RATIO = 1.5
_SLOW_MS = 100.0
_MEMORY_TIGHT = 0.85
_ESTIMATE_MISS = 10.0
_ESTIMATE_ROWS = 100_000
_UNTIMED_MS = 50.0
_UNTIMED_SHARE = 0.1
_CORE_CUT = re.compile(r"fan-out reduced (\d+) -> (\d+) cores")


def estimate_miss(op: dict[str, Any]) -> float:
    """How far a step's row estimate was off, as a factor of at least 1 in either direction."""
    if not op.get("measured") or op.get("est_rows") is None:
        return 1.0
    actual, guess = max(op.get("rows_out", 0), 1), max(op["est_rows"], 1)
    return max(actual / guess, guess / actual)


def _finding(
    rule: str, severity: str, short: str, text: str, hint: str = "", op: int | None = None
) -> dict[str, Any]:
    return {
        "rule": rule,
        "severity": severity,
        "short": short,
        "text": text,
        "hint": hint,
        "op": op,
    }


def slower_than_usual(duration: float, usual: float | None, peers: int) -> dict[str, Any] | None:
    """The finding for a run well above its pipeline's usual time, or None.

    Args:
        duration: This run's milliseconds.
        usual: The median of the pipeline's earlier runs, or None when there are too few.
        peers: How many runs that median is over.
    """
    if not usual or peers < _SLOW_PEERS:
        return None
    ratio = duration / usual
    if ratio < _SLOW_RATIO or duration - usual <= _SLOW_MS:
        return None
    return _finding(
        "slower",
        "warning",
        f"{ratio:.1f}x the usual time",
        f"Took {duration_ms(duration)}. The {peers} runs before it have a median of "
        f"{duration_ms(usual)}.",
        "Compare it with an earlier run to see which step changed.",
    )


def find_problems(run: dict[str, Any], insights: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every finding that can be made from one run on its own, most serious first.

    Args:
        run: The run as the index holds it: `status`, `error`, `duration`, `profile`, `live`
            and `decisions`.
        insights: The engine's analysis of the profile (`observe.insights`).

    Returns:
        Findings as JSON-encodable dicts.
    """
    profile = run.get("profile") or {}
    ops = [o for o in profile.get("ops") or [] if isinstance(o, dict)]
    out: list[dict[str, Any]] = []
    if run["status"] == "failed":
        first = (run["error"].splitlines() or [""])[0][:160] or "The run failed"
        after = f"It failed after {duration_ms(run['duration'])}."
        out.append(_finding("failed", "critical", first, first, after))
    out += _spills(profile, ops)
    out += _memory(profile)
    out += _estimate(ops)
    for insight in insights:
        if insight["rule"] in _ENGINE_RULES:
            severity = "info" if insight["severity"] == "info" else "warning"
            text = insight.get("evidence") or insight.get("title", "")
            op = (insight.get("detail") or {}).get("op_id")
            title = RULES[insight["rule"]]
            out.append(
                _finding(insight["rule"], severity, title, text, insight.get("action", ""), op)
            )
    out += _cluster(run.get("live") or {})
    out += _cores(run.get("decisions") or profile.get("decisions") or [])
    if run["status"] == "done":
        out += _untimed(run["duration"], ops)
    return sorted(out, key=lambda f: SEVERITIES.index(f["severity"]))


def _spills(profile: dict[str, Any], ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for op in ops:
        if not op.get("spilled"):
            continue
        size = op.get("spill_bytes") or 0
        wrote = f" and wrote {byte_size(size)} to disk" if size else " and used disk"
        out.append(
            _finding(
                "spill",
                "warning",
                f"Spilled {byte_size(size)}" if size else "Spilled to disk",
                f"{_step(op)} did not fit in memory{wrote}.",
                "More memory, or fewer rows and columns reaching this step, would avoid it.",
                op.get("op_id"),
            )
        )
    if profile.get("spilled") and not out:
        out.append(
            _finding(
                "spill",
                "warning",
                "Spilled to disk",
                "This run did not fit in memory and used disk.",
                "More memory, or fewer rows and columns, would avoid it. The engine did not "
                "record which step spilled.",
            )
        )
    return out


def _memory(profile: dict[str, Any]) -> list[dict[str, Any]]:
    budget = profile.get("memory_budget_bytes") or 0
    peak = (profile.get("usage") or {}).get("peak_rss_bytes") or 0
    if budget <= 0 or peak <= budget * _MEMORY_TIGHT:
        return []
    return [
        _finding(
            "memory",
            "warning",
            f"Used {percent(peak / budget)} of its memory",
            f"Peak memory was {byte_size(peak)} of a {byte_size(budget)} limit.",
        )
    ]


def _estimate(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The step where a bad row estimate starts, not every step above that inherits it."""
    worst = None
    for i, op in enumerate(ops):
        if estimate_miss(op) < _ESTIMATE_MISS:
            continue
        if max(op["rows_out"], op["est_rows"]) < _ESTIMATE_ROWS:
            continue
        child = next((c for c in ops[i + 1 :] if c.get("depth") == op.get("depth", 0) + 1), None)
        inherited = (
            child is not None
            and child.get("est_rows") == op["est_rows"]
            and estimate_miss(child) >= _ESTIMATE_MISS
        )
        if not inherited and (worst is None or estimate_miss(op) > estimate_miss(worst)):
            worst = op
    if worst is None:
        return []
    joins = any("join" in step_kind(o.get("kind", "")) for o in ops)
    side = "high" if worst["est_rows"] > worst["rows_out"] else "low"
    return [
        _finding(
            "estimate",
            "warning" if joins else "info",
            f"Row estimate {count(estimate_miss(worst))}x too {side}",
            f"The optimizer expected {round(worst['est_rows']):,} rows from {_step(worst)}, and "
            f"got {worst['rows_out']:,}.",
            "Join order and memory are planned from estimates like this."
            if joins
            else "This plan has no join, so no join order depended on it.",
            worst.get("op_id"),
        )
    ]


def _cluster(live: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    if lost := (live.get("recovery") or {}).get("workers_lost"):
        workers = f"{lost} worker{'' if lost == 1 else 's'}"
        out.append(
            _finding(
                "workers", "warning", f"Lost {workers}", f"{workers} went away while this ran."
            )
        )
    skipped = live.get("skipped") or {}
    if total := skipped.get("total"):
        inputs = f"{total:,} input{'' if total == 1 else 's'}"
        why = ", ".join(f"{k}: {v}" for k, v in (skipped.get("by_reason") or {}).items())
        text = f"{inputs} could not be read, so the result does not include them."
        out.append(_finding("dropped", "warning", f"Skipped {inputs}", text, why))
    return out


def _cores(decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cut = next(filter(None, (_CORE_CUT.search(str(d.get("summary"))) for d in decisions)), None)
    if cut is None:
        return []
    return [
        _finding(
            "cores",
            "info",
            f"Used {cut[2]} of {cut[1]} cores",
            f"Ran on {cut[2]} of {cut[1]} cores because other programs were using the machine.",
            "An idle machine would probably be faster.",
        )
    ]


def _untimed(duration: float, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not ops or duration <= _UNTIMED_MS:
        return []
    seen = sum((o.get("elapsed_ms") or 0) / max(o.get("threads") or 1, 1) for o in ops)
    if seen >= duration * _UNTIMED_SHARE:
        return []
    timed = [o["elapsed_ms"] for o in ops if o.get("measured")]
    text = (
        f"The steps account for only {duration_ms(sum(timed))} of CPU time in a "
        f"{duration_ms(duration)} run, so they don't explain where the time went."
        if timed
        else "The engine did not time any step of this run."
    )
    return [_finding("untimed", "info", RULES["untimed"], text)]


def _step(op: dict[str, Any]) -> str:
    detail = str(op.get("detail") or "").split(" · ")[0]
    return f"{step_words(op.get('kind', ''))} {detail}".strip()
