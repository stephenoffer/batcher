"""Reading the query string of an API request, forgiving anything that does not parse.

A hand-edited or out-of-date link should show the default view, not an error page, so every
reader here falls back rather than raising.
"""

from __future__ import annotations

import math

from batcher.observe.catalog.pages import Ask

__all__ = ["ask", "flag", "number", "text"]

#: The parsed query string: every value given for each name.
Params = dict[str, list[str]]


def text(params: Params, name: str) -> str:
    """One string parameter, or `""` when absent."""
    values = params.get(name)
    return values[0] if values else ""


def number(params: Params, name: str, default: float = 0) -> float:
    """One finite number, or `default` when absent or not one."""
    try:
        value = float(text(params, name))
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def flag(params: Params, name: str) -> bool:
    """Whether a parameter is set to something other than `0`."""
    return text(params, name) not in ("", "0")


def ask(params: Params) -> Ask:
    """What a list page was asked for."""
    return Ask(
        text=text(params, "q"),
        sort=text(params, "sort"),
        offset=int(number(params, "offset")),
        limit=int(number(params, "limit", 100)),
        last_seconds=number(params, "last"),
        since=number(params, "since"),
        until=number(params, "until"),
        pipeline=text(params, "pipeline"),
    )
