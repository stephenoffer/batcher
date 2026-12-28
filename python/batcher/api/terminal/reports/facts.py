"""What makes a finished run findable: its pipeline, what it read, and what it produced.

The measured profile says how a run went. These are the facts somebody searches by: which
pipeline it was, when it started, the tables it read, the columns it returned, and where a write
landed. They travel on the same document the profile does, so the event log on disk and the
dashboard agree about them.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import json
import os
import time
import traceback
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from batcher._internal.humanize.redaction import relation_name
from batcher._internal.logging import note_suppressed
from batcher.api.terminal.reports.sql_text import sql_of

if TYPE_CHECKING:
    import pyarrow as pa

__all__ = ["failure_document", "public_name", "result_preview", "run_facts", "source_names"]

#: The longest a previewed cell may be. A preview shows what the rows look like; it is not a
#: way to read a document column.
_MAX_CELL = 200
#: How many of the innermost frames of a failure are recorded.
_MAX_FRAMES = 8


def run_facts(
    plan: Any,
    *,
    total_ms: float,
    columns: pa.Schema | None = None,
    output: dict[str, Any] | None = None,
    query_label: str = "",
) -> dict[str, Any]:
    """The identifying facts of a run that has just ended.

    Args:
        plan: The `LogicalPlan` that ran.
        total_ms: How long it took, from which its start time is derived.
        columns: The schema of what it returned or wrote, when known.
        output: Where a write landed and how large it was.
        query_label: The caller's `observability.query_label`, left out when empty.

    Returns:
        The facts, as JSON-encodable values.
    """
    from batcher.api.terminal.event_log import pipeline_signature
    from batcher.api.terminal.event_log import query_label as operator_label

    facts: dict[str, Any] = {"started_wall": time.time() - total_ms / 1000.0}
    if plan is not None:
        try:
            facts["signature"] = pipeline_signature(plan)
            facts["label"] = operator_label(plan)
            if functions := _function_names(plan):
                facts["functions"] = functions
            text, whole = sql_of(plan)
            if text:
                facts["sql"] = {"text": text, "whole": whole}
        except Exception as exc:  # describing a run must not fail the query that ran
            note_suppressed("api", "describe a query for the event log", exc)
    if columns is not None:
        facts["columns"] = [{"name": f.name, "type": str(f.type)} for f in columns]
    if output is not None:
        facts["output"] = output
    if query_label:
        facts["query_label"] = query_label
    return facts


def failure_document(
    plan: Any,
    sources: list | None,
    total_ms: float,
    exc: BaseException,
    query_label: str = "",
) -> dict[str, Any] | None:
    """What is known about a run that raised: its plan as written, and the error.

    Args:
        plan: The plan that failed.
        sources: Its bound sources.
        total_ms: How long it ran before failing.
        exc: What it raised.
        query_label: The caller's `observability.query_label`.

    Returns:
        The document, or None when even that could not be assembled.
    """
    try:
        document = {
            **run_facts(plan, total_ms=total_ms, query_label=query_label),
            "total_ms": total_ms,
            "rows": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "raised_at": _raised_at(exc),
            "sources": source_names(sources),
        }
        # A plan holding a Python function has no engine IR, and says so by raising.
        with contextlib.suppress(Exception):
            document["logical_ir"] = plan.to_ir()
        # Here rather than where it is written, so a value JSON cannot hold is caught below.
        document = json.loads(json.dumps(document, default=str))
    except Exception as exc:  # reporting a failure must not replace it
        note_suppressed("api", "describe a failed query for the event log", exc)
        return None
    return document


def _raised_at(exc: BaseException) -> list[str]:
    """Where a failure came from, innermost call last.

    Places only: the text of a source line can hold a literal credential, and this is written
    to disk. Batcher's own frames are left out unless the failure was inside it, because the
    ones a person can act on are theirs.
    """
    from batcher import __file__ as package

    every = traceback.extract_tb(exc.__traceback__)
    ours = (os.path.dirname(package), os.path.dirname(concurrent.futures.__file__))
    theirs = [f for f in every if not f.filename.startswith(ours)]
    inside = every and every[-1] not in theirs
    frames = [*theirs, every[-1]] if inside else theirs
    frames = frames[-_MAX_FRAMES:]
    return [f"{f.filename}:{f.lineno}, in {f.name}" for f in frames]


def _function_names(plan: Any) -> list[str]:
    """The Python functions a plan calls, from the result down. They tell its pipelines apart."""
    from batcher.plan.visitor import children

    names, nodes = [], [plan]
    while nodes:
        node = nodes.pop()
        fn = getattr(node, "fn", None)
        if callable(fn):
            names.append(getattr(fn, "__name__", type(fn).__name__).replace("<lambda>", "lambda"))
        nodes += children(node)
    return names


def source_names(sources: list | None) -> list[str]:
    """What each source is called, in scan order, with any credentials removed.

    Args:
        sources: The plan's bound sources.

    Returns:
        One name per source: its path or table, a stand-in for one read by a query, or `""` for
        data that has no durable name.
    """
    from batcher.api.security import table_name

    names = []
    for source in sources or []:
        try:
            kind = str(source.identity()).partition(":")[0] if hasattr(source, "identity") else ""
            names.append(relation_name(table_name(source), kind))
        except Exception as exc:  # a source that cannot name itself is only unnamed
            note_suppressed("api", "name a source for the event log", exc)
            names.append("")
    return names


def public_name(name: str) -> str:
    """`name` without the user info and query string a URL can carry secrets in.

    Examples:
        .. doctest::

            >>> from batcher.api.terminal.reports.facts import public_name
            >>> public_name("https://u:p@example.com/orders.csv?token=SECRET")
            'https://example.com/orders.csv'
            >>> public_name("s3://sales/orders")
            's3://sales/orders'
    """
    if "://" not in name:
        return name
    parts = urlsplit(name)
    return f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}{parts.path}"


def result_preview(table: pa.Table | None, rows: int) -> list[list[Any]] | None:
    """The first `rows` rows of `table` as short, JSON-encodable cells.

    Args:
        table: The finished result, or None when the run did not collect one.
        rows: How many rows to take; zero or less takes none.

    Returns:
        One list of cells per row, or None when no preview was asked for or possible.
    """
    if table is None or rows <= 0:
        return None
    try:
        head = table.slice(0, rows)
        cells = [[_cell(value) for value in column.to_pylist()] for column in head.columns]
    except Exception as exc:  # some Arrow values have no Python form; the query still succeeded
        note_suppressed("api", "preview a result for the dashboard", exc)
        return None
    return [list(row) for row in zip(*cells, strict=True)]


def _cell(value: Any) -> Any:
    """One value as something JSON holds exactly, cut to a readable length."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, bytes):
        return f"<{len(value):,} bytes>"
    text = str(value)
    return text if len(text) <= _MAX_CELL else f"{text[: _MAX_CELL - 1]}…"
