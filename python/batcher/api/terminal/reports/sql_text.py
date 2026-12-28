"""Remembers the SQL a plan was written as, so a run can show it.

The text is kept on the plan node the statement produced and is found again from whatever is built
on top of it, so nothing has to be passed down to the terminal operation. It is judged and cleaned
when a run is reported, not when it is written, so an unreported query pays nothing.
"""

from __future__ import annotations

import re
from typing import Any

from batcher._internal.humanize.redaction import QUOTED, sql_without_secrets
from batcher.plan.logical import Scan
from batcher.plan.visitor import children

__all__ = ["note_sql", "sql_of"]

_SLOT = "_c_sql_text"
_MAX_CHARS = 20_000
_WRITES = re.compile(
    r"\b(insert|update|delete|merge|create|replace\s+into|copy|alter|drop|attach)\b", re.I
)


def note_sql(plan: Any, text: str) -> None:
    """Record that `plan` was written as the SQL statement `text`.

    A bare table is left alone: `SELECT * FROM t` may return the table's own node, which every
    other query over that table shares.
    """
    if not isinstance(plan, Scan):
        plan.__dict__.setdefault(_SLOT, text)


def sql_of(plan: Any) -> tuple[str, bool]:
    """The SQL nearest the top of `plan`, and whether it describes all of it.

    Only a statement that reads counts. One that writes leaves its node registered as a table, and
    every later query over that table would otherwise claim to be that statement.

    Returns:
        The statement without credentials, or `""` when no part of the plan came from a query. The
        flag is False when more steps were added after the statement.
    """
    level, seen, whole = [plan], {id(plan)}, True
    while level:
        for node in level:
            text = node.__dict__.get(_SLOT)
            if text and not _WRITES.search(QUOTED.sub(" ", text[:_MAX_CHARS])):
                return _presentable(text), whole
        below = {id(child): child for node in level for child in children(node)}
        level = [child for key, child in below.items() if key not in seen]
        seen |= below.keys()
        whole = False
    return "", False


def _presentable(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_CHARS:
        return sql_without_secrets(text)
    # A cut can fall inside quotes, or inside an address before the `@` that marks its credentials.
    # So nothing quoted is kept, nor the last word.
    kept = text[:_MAX_CHARS]
    ends = [i for i in map(kept.find, "'\"`") if i >= 0]
    kept = kept[: min(ends)] if ends else kept[: max(map(kept.rfind, " \n\t")) + 1]
    return sql_without_secrets(kept) + "..."
