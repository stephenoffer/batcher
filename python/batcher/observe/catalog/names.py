"""What to call a run nobody has named: the plan as its author wrote it, in their column names.

`revenue by region` tells two pipelines apart; `aggregate` and `aggregate` do not. The name is
read off the *logical* plan, because the optimized one carries steps the author never wrote.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["name_plan", "step_kind", "step_words"]

_KINDS = {
    "scan": "Read",
    "filter": "Filter",
    "project": "Select columns",
    "aggregate": "Aggregate",
    "sort": "Sort",
    "top_n": "Sort",
    "hash_join": "Join",
    "join": "Join",
    "distinct": "Distinct",
    "limit": "Limit",
    "window": "Window",
    "union": "Union",
    "asof_join": "Nearest-match join",
    "range_join": "Range join",
    "unnest": "Expand lists",
    "unpivot": "Unpivot",
    "row_id": "Number rows",
    "sample": "Sample",
    "map_batches": "Python function",
    "mapbatches": "Python function",
}
_OPERATORS = {
    "eq": "is",
    "ne": "is not",
    "gt": ">",
    "ge": "≥",
    "lt": "<",
    "le": "≤",
    "add": "+",
    "sub": "-",
    "mul": "*",
    "div": "/",
    "and": "and",
    "or": "or",
}
#: Columns the engine adds for its own use, which an author would not recognize.
_INTERNAL = "__"
_MAX_DEPTH = 6


def step_kind(kind: str) -> str:
    """An operator tag in snake case, whether it came from the IR or from a class name."""
    return re.sub(r"([a-z])([A-Z])", r"\1_\2", str(kind or "")).lower()


def step_words(kind: str) -> str:
    """An operator tag as a person would say it: `hash_join` is `Join`."""
    tag = step_kind(kind)
    return _KINDS.get(tag) or tag.replace("_", " ").capitalize()


def name_plan(
    ir: Any,
    ops: list[dict[str, Any]] | None = None,
    label: str = "",
    functions: list[str] | None = None,
) -> tuple[str, str]:
    """A title for a plan and a phrase about how it gets there.

    Args:
        ir: The logical plan as JSON IR, or None when the run has none.
        ops: The run's operators, which name a Python-function pipeline that has no IR.
        label: The root operator's name, the last resort.
        functions: The Python functions the plan calls.

    Returns:
        `(title, about)`; `about` is empty when there is nothing to add.
    """
    nodes = _spine(ir)
    if not nodes:
        if functions:
            steps = [step_words(o.get("kind", "")) for o in ops or []]
            rest = ", ".join(s for s in steps if s != _KINDS["map_batches"])
            return f"Python function {_listed(list(dict.fromkeys(functions)))}", rest
        if ops:
            detail = str(ops[0].get("detail") or "").split(" · ")[0]
            rest = ", ".join(step_words(o.get("kind", "")) for o in ops[1:])
            return f"{step_words(ops[0].get('kind', ''))} {detail}".strip(), rest
        return step_words(label) or "Run", ""
    aggregate = _find(nodes, "aggregate")
    joins = [n for n in nodes if "join" in n["op"]]
    # A filter above the aggregate can be one the engine added, so it is not the author's.
    first = nodes.index(aggregate) if aggregate else -1
    filters = [n for i, n in enumerate(nodes) if n["op"] == "filter" and i > first]
    title = _title(nodes, aggregate, joins, filters)
    return title, _about(nodes, aggregate, joins, filters)


def _title(nodes: list[dict], aggregate: dict | None, joins: list[dict], filters: list) -> str:
    if aggregate:
        keys = _names(aggregate.get("group_keys"))
        values = _names(aggregate.get("aggregates"))
        if values:
            return _listed(values) + (f" by {_listed(keys)}" if keys else "")
        return f"distinct {_listed(keys)}"
    if joins:
        keys = [k for j in joins for k in j.get("left_keys") or []]
        return f"Join on {_listed(_visible(dict.fromkeys(keys)))}"
    if filters:
        return f"Rows where {_expr(filters[0].get('predicate'))}"
    project = _find(nodes, "project") or {}
    columns = _names(project.get("exprs") or project.get("items"))
    return _listed(columns) if columns else step_words(nodes[0]["op"])


def _about(nodes: list[dict], aggregate: dict | None, joins: list[dict], filters: list) -> str:
    parts = []
    if joins and aggregate:
        keys = _listed(_visible(joins[0].get("left_keys") or []))
        parts.append(f"{len(joins)} joins" if len(joins) > 1 else f"joined on {keys}")
    if aggregate and filters:
        parts.append(f"where {' and '.join(_expr(f.get('predicate')) for f in filters[:3])}")
    if sort := _find(nodes, "sort"):
        parts.append(f"sorted by {_listed(_names(sort.get('keys')))}")
    limit = _find(nodes, "limit") or {}
    rows = limit.get("n", limit.get("limit"))
    if isinstance(rows, int) and rows:
        parts.append(f"limited to {rows:,} rows")
    text = ", ".join(parts)
    return text[:1].upper() + text[1:]


def _spine(ir: Any) -> list[dict[str, Any]]:
    """The plan's main line, from the result down through each first input."""
    out = []
    node = ir
    while isinstance(node, dict) and "op" in node:
        out.append(node)
        inputs = node.get("inputs")
        first = inputs[0] if isinstance(inputs, list) and inputs else None
        node = node.get("input") or node.get("left") or first
    return out


def _find(nodes: list[dict[str, Any]], op: str) -> dict[str, Any] | None:
    return next((n for n in nodes if n["op"] == op), None)


def _names(keys: Any) -> list[str]:
    out = []
    for key in keys or []:
        name = key if isinstance(key, str) else key.get("alias") or _expr(key.get("expr"))
        if name:
            out.append(str(name))
    return _visible(out)


def _visible(names: Any) -> list[str]:
    return [n for n in names if not n.startswith(_INTERNAL)]


def _listed(names: list[str]) -> str:
    if len(names) > 4:
        return f"{', '.join(names[:3])} and {len(names) - 3} more"
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _expr(expr: Any, depth: int = 0) -> str:
    """A predicate in words. Anything past the simple cases is named rather than spelled out."""
    if not isinstance(expr, dict) or depth > _MAX_DEPTH:
        return "an expression"
    kind = expr.get("e")
    if kind == "col":
        return str(expr.get("name"))
    if kind == "lit":
        value = expr.get("value")
        if isinstance(value, dict):
            value = next(iter(value.values()), None)
        return str(value)
    if kind == "binary":
        left, right = _expr(expr.get("left"), depth + 1), _expr(expr.get("right"), depth + 1)
        op = str(expr.get("op"))
        return f"{left} {_OPERATORS.get(op, op)} {right}"
    return "an expression"
