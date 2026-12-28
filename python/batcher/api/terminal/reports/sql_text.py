"""Remembers the SQL a plan was written as, so a run can show it.

The text is kept on the plan node the statement produced and is found again from whatever is built
on top of it, so nothing has to be passed down to the terminal operation. Credentials are taken out
when a run is reported, not when it is written, so an unreported query pays nothing.
"""

from __future__ import annotations

from typing import Any

from batcher._internal.humanize.redaction import without_secrets
from batcher.plan.logical import Scan
from batcher.plan.visitor import children

__all__ = ["note_sql", "sql_of"]

_SLOT = "_c_sql_text"
_MAX_CHARS = 20_000
#: What a statement that only reads can begin with. Anything else may leave its node registered as
#: a table, and every later query over that table would find the text.
_READS = ("select", "with", "from", "values", "(")


def note_sql(plan: Any, text: str) -> None:
    """Record that `plan` was written as the SQL statement `text`, if it is a query.

    A bare table is left alone: `SELECT * FROM t` may return the table's own node, which every
    other query over that table shares.
    """
    if not isinstance(plan, Scan) and _opening(text).startswith(_READS):
        plan.__dict__.setdefault(_SLOT, text)


def sql_of(plan: Any) -> tuple[str, bool]:
    """The SQL nearest the top of `plan`, and whether it describes all of it.

    Returns:
        The statement without credentials, or `""` when no part of the plan came from SQL. The
        flag is False when more steps were added after the statement.
    """
    level, seen, whole = [plan], {id(plan)}, True
    while level:
        for node in level:
            if text := node.__dict__.get(_SLOT):
                return _presentable(text), whole
        below = {id(child): child for node in level for child in children(node)}
        level = [child for key, child in below.items() if key not in seen]
        seen |= below.keys()
        whole = False
    return "", False


def _opening(text: str) -> str:
    """The first word or so of a statement, after any comments, in lower case."""
    at, end = 0, len(text)
    while at < end:
        if text[at].isspace():
            at += 1
        elif text.startswith("--", at):
            at = (text.find("\n", at) + 1) or end
        elif text.startswith("/*", at):
            at = (text.find("*/", at + 2) + 2) if "*/" in text[at + 2 :] else end
        else:
            break
    return text[at : at + 8].lower()


def _presentable(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_CHARS:
        return without_secrets(text)
    # A cut can fall inside a URL and drop the `@` that marks its credentials, so the last word
    # goes too.
    kept = text[:_MAX_CHARS]
    return without_secrets(kept[: max(kept.rfind(c) for c in " \n\t") + 1]) + "..."
