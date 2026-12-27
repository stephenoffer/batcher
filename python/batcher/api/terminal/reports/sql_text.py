"""Remembers the SQL a plan was written as, so a run can show it.

The text is kept on the plan node the statement produced and is found again from whatever is built
on top of it, so nothing has to be passed down to the terminal operation.
"""

from __future__ import annotations

import re
from typing import Any

from batcher.plan.logical import Scan
from batcher.plan.visitor import children

__all__ = ["note_sql", "sql_of"]

_SLOT = "_c_sql_text"
_MAX_CHARS = 20_000
#: The parts of a URL that can carry a credential: the user info, and the query string.
_URL = re.compile(r"(\b[a-z][a-z0-9+.-]*://)(?:[^\s/'\"@]*@)?([^\s'\"?]*)(\?[^\s'\"]*)?", re.I)


def note_sql(plan: Any, text: str) -> None:
    """Record that `plan` was written as the SQL statement `text`.

    A bare table is left alone: `SELECT * FROM t` may return the table's own node, which every
    other query over that table shares.
    """
    if not isinstance(plan, Scan):
        clean = _URL.sub(lambda m: m[1] + m[2] + ("?..." if m[3] else ""), text.strip())
        plan.__dict__.setdefault(_SLOT, clean[:_MAX_CHARS])


def sql_of(plan: Any) -> tuple[str, bool]:
    """The SQL nearest the top of `plan`, and whether it describes all of it.

    Returns:
        The statement, or `""` when no part of the plan came from SQL. The flag is False when
        more steps were added after the statement.
    """
    level, whole = [plan], True
    while level:
        for node in level:
            if text := node.__dict__.get(_SLOT):
                return text, whole
        level, whole = [child for node in level for child in children(node)], False
    return "", False
