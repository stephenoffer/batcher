"""The read-only JSON API — one table mapping a path to the store call behind it.

A table rather than an if-chain because the routes are data: the handler iterates it, the
`/api` index route publishes it, and adding an endpoint is one entry instead of an edit in
three places. Every handler is a pure read; nothing here mutates the engine or the store,
which is what makes it safe to serve a dashboard beside a running query.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from batcher.observe.catalog import pages
from batcher.observe.catalog.filters import PIPELINE_FIELDS, RUN_FIELDS, describe_fields
from batcher.observe.live import thread_stacks
from batcher.observe.metrics import metrics_snapshot
from batcher.observe.server.params import ask, flag, number, text
from batcher.observe.store import ActivityStore
from batcher.observe.system import settings_list, system_snapshot

__all__ = ["ROUTES", "Route", "resolve"]

#: A route handler: the store and the parsed query string in, a JSON-encodable payload out.
Route = Callable[[ActivityStore, dict[str, list[str]]], Any]


def _pulse(store: ActivityStore) -> dict[str, Any]:
    """The few numbers the page polls, cheap enough to ask for every second."""
    catalog = store.catalog
    runs = catalog.runs()
    return {
        "pid": os.getpid(),
        "revision": f"{catalog.revision}.{catalog.registry.revision}",
        "loading": store.loading,
        "running": sum(r.status == "running" for r in runs),
        "runs": len(runs),
        "pipelines": len(catalog.pipelines()),
        "open": pages.open_problems(catalog),
        "log": store.log_cursor,
        "streams": len(store.streams),
    }


def _pipeline(store: ActivityStore, key: str) -> dict[str, Any]:
    """One pipeline: what the lists show of it, and the analysis across its newest runs."""
    found = store.catalog.pipeline(key)
    return {
        **store.pipeline(key),
        "pipeline": found.to_dict() if found else None,
        "repeated": pages.repeated_problems(store.catalog, key),
    }


#: Every JSON route, with the one-line description the `/api` index publishes. Keep the
#: description honest: it is the only documentation a person poking at the API will find.
ROUTES: dict[str, tuple[Route, str]] = {
    "/api/pulse": (
        lambda store, _q: _pulse(store),
        "Counts and a revision that moves when anything changes. What the page polls.",
    ),
    "/api/home": (
        lambda store, _q: pages.home(store.catalog),
        "What needs attention, what is running, starred pipelines and recent runs.",
    ),
    "/api/catalog": (
        lambda store, q: pages.pipelines_page(store.catalog, ask(q)),
        "Pipelines, one page at a time. Takes ?q=, ?sort=, ?offset=, ?limit=, ?last=.",
    ),
    "/api/runs": (
        lambda store, q: pages.runs_page(store.catalog, ask(q)),
        "Runs, one page at a time. Takes the same as /api/catalog, and ?pipeline=, ?since=, "
        "?until=.",
    ),
    "/api/warnings": (
        lambda store, q: pages.problems_page(store.catalog, every_run=flag(q, "every")),
        "Warnings by kind and the pipelines they affect now. ?every=1 counts every kept run.",
    ),
    "/api/search": (
        lambda store, q: pages.search(store.catalog, text(q, "q")),
        "Pipelines, runs, tables, columns and tags that mention ?q=.",
    ),
    "/api/fields": (
        lambda _store, _q: {
            "runs": describe_fields(RUN_FIELDS),
            "pipelines": describe_fields(PIPELINE_FIELDS),
        },
        "What ?q= can filter runs and pipelines by.",
    ),
    "/api/summary": (
        lambda store, _q: store.summary(),
        "Engine-level counters: runs, pipelines, throughput, failures.",
    ),
    "/api/queries": (
        lambda store, _q: {"queries": store.queries()},
        "Every retained run as a summary, newest first.",
    ),
    "/api/pipelines": (
        lambda store, _q: {"pipelines": store.pipelines()},
        "Runs grouped by plan shape, busiest first.",
    ),
    "/api/system": (
        lambda store, _q: system_snapshot(store.config),
        "The machine, the engine build, and the sizing config every timing is relative to.",
    ),
    "/api/timeseries": (
        lambda store, _q: store.timeseries(),
        "Throughput and run counts bucketed across the session.",
    ),
    "/api/operators": (
        lambda store, _q: {"operators": store.operators()},
        "Session-wide totals per operator kind, costliest first.",
    ),
    "/api/failures": (
        lambda store, _q: {"groups": store.failures()},
        "Failed runs grouped by error message.",
    ),
    "/api/pipeline": (
        lambda store, q: _pipeline(store, text(q, "signature")),
        "Cross-run analysis for one pipeline. Takes ?signature=.",
    ),
    "/api/health": (
        lambda store, _q: store.health(system_snapshot(store.config)),
        "The engine's current verdict and the checks behind it.",
    ),
    "/api/compare": (
        lambda store, q: store.compare(text(q, "a"), text(q, "b")),
        "A step-by-step diff of two runs. Takes ?a= and ?b=.",
    ),
    "/api/logs": (
        lambda store, q: store.logs(since=int(number(q, "since"))),
        "Log lines from a cursor. Takes ?since=.",
    ),
    "/api/logs/search": (
        lambda store, q: store.find_logs(
            text(q, "q"),
            level=text(q, "level"),
            query_id=text(q, "run"),
            pipeline=text(q, "pipeline"),
            limit=int(number(q, "limit", 500)),
        ),
        "The newest log lines matching ?q=, ?level=, ?run= or ?pipeline=.",
    ),
    "/api/live": (
        lambda store, q: store.live(text(q, "id") or None) or {},
        "Distributed and accelerator telemetry: partitions, GPU load, actor pool, drops.",
    ),
    "/api/streams": (
        lambda store, _q: {"streams": store.streams.snapshot()},
        "Continuous queries and their newest micro-batches.",
    ),
    "/api/learning": (
        lambda store, _q: store.learning() or {"empty": True},
        "What the optimizer has learned: estimates, tables, joins, costs and stored entries.",
    ),
    "/api/learning/entries": (
        lambda store, q: store.learned_entries(text(q, "family")),
        "The stored entries of one family. Takes ?family=.",
    ),
    "/api/resources": (
        lambda store, _q: store.resources.snapshot(),
        "CPU and memory of this process over the last half hour.",
    ),
    "/api/settings": (
        lambda store, _q: {"settings": settings_list(store.config)},
        "Every setting, its default, and whether it was changed. Secrets are redacted.",
    ),
    "/api/threads": (
        lambda _store, _q: {"threads": thread_stacks()},
        "Where every Python thread is now. Places only, never source text.",
    ),
    "/api/metrics": (
        lambda _store, _q: metrics_snapshot(),
        "Cumulative process counters — the same numbers as the Prometheus export.",
    ),
}


def resolve(route: str) -> Route | None:
    """The handler for a path, or `None` when the path is not an API route.

    Args:
        route: The request path, already stripped of its query string and trailing slash.

    Returns:
        The route handler, or None.
    """
    entry = ROUTES.get(route)
    return entry[0] if entry else None


def index() -> dict[str, Any]:
    """The API's own directory — what a person gets for poking at `/api`."""
    return {
        "routes": [
            {"path": path, "description": description}
            for path, (_handler, description) in sorted(ROUTES.items())
        ],
        "dynamic": [
            {"path": "/api/query/<id>", "description": "The full document for one run."},
            {"path": "/metrics", "description": "Prometheus text exposition of the counters."},
        ],
        "write": [
            {
                "path": "/api/pipeline/meta",
                "method": "POST",
                "description": "Name, annotate, tag, star or mute a pipeline. Body: {pipeline_id, "
                "name?, note?, tags?, starred?, muted?}. It never touches the "
                "engine.",
            },
            {
                "path": "/api/run/cancel",
                "method": "POST",
                "description": "Ask a running query of this process to stop. Body: {run_id}. "
                "Refused unless the dashboard is bound to loopback.",
            },
        ],
    }
