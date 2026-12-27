"""The dashboard's search language: free text plus `field:value`, with `-` in front for "not".

`duration:>1s status:failed orders` finds failed runs over a second that mention orders. The
same grammar covers runs and pipelines; only the fields differ. It is evaluated here rather than
in the browser so that searching ten thousand runs never means sending ten thousand runs.
"""

from __future__ import annotations

import operator
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from batcher.observe.catalog.findings import RULES, SEVERITIES

__all__ = ["PIPELINE_FIELDS", "RUN_FIELDS", "Field", "Query", "describe_fields", "parse"]

_TIME = {"": 1.0, "ms": 1.0, "s": 1e3, "m": 6e4, "min": 6e4, "h": 36e5}
_COUNT = {"": 1.0, "k": 1e3, "m": 1e6, "b": 1e9}
_SIZE = {"": 1.0, "b": 1.0}
for _i, _unit in enumerate(("k", "m", "g", "t"), start=1):
    _SIZE[f"{_unit}b"] = 1000.0**_i
    _SIZE[f"{_unit}ib"] = 1024.0**_i

_COMPARE = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "=": operator.eq,
}
_TOKEN = re.compile(r'(-?)([A-Za-z]+):(?:"([^"]*)"|(\S*))|"([^"]*)"|(\S+)')
_AMOUNT = re.compile(r"(\d+\.?\d*|\.\d+)\s*([a-z]*)")


@dataclass(frozen=True, slots=True)
class Field:
    """One thing a list can be filtered by."""

    label: str
    get: Callable[[Any], Any]
    #: Suffixes a number may carry. None for a field that holds text.
    units: dict[str, float] | None = None
    #: The only values the field takes, when it is a choice.
    values: tuple[str, ...] = ()
    hint: str = ""


def _attr(name: str) -> Callable[[Any], Any]:
    return lambda row: getattr(row, name)


def _rules(row: Any) -> list[str]:
    found = [p["rule"] for p in row.problems] + [p["severity"] for p in row.problems]
    return [*found, "any"] if found else ["none"]


_STEPS = ("join", "aggregate", "sort", "filter", "window", "union", "distinct", "python function")
_WARNING = Field("Warning", _rules, values=("any", "none", *SEVERITIES, *RULES))
_SHARED = {
    "source": Field("Reads from", _attr("sources"), hint="orders.parquet"),
    "column": Field("Returns column", _attr("columns"), hint="revenue"),
    "step": Field("Has step", _attr("steps"), hint="join"),
    "label": Field("Label", _attr("label"), hint="nightly"),
    "output": Field("Writes to", _attr("output"), hint="s3://"),
}

RUN_FIELDS: dict[str, Field] = {
    "status": Field("Status", _attr("status"), values=("running", "failed", "done", "cancelled")),
    "warning": _WARNING,
    "duration": Field("Duration", _attr("duration"), units=_TIME, hint=">1s"),
    "cpu": Field("CPU time", _attr("cpu"), units=_TIME, hint=">1s"),
    "read": Field("Rows read", _attr("read"), units=_COUNT, hint=">1M"),
    "returned": Field("Rows returned", _attr("returned"), units=_COUNT, hint="<100"),
    "memory": Field("Peak memory", _attr("memory"), units=_SIZE, hint=">1GB"),
    "spill": Field("Spilled", _attr("spill"), units=_SIZE, hint=">0"),
    "estimate": Field("Estimate off by", _attr("estimate"), units=_COUNT, hint=">10"),
    **_SHARED,
    "error": Field("Error", _attr("error"), hint="MemoryError"),
    "pipeline": Field("Pipeline ID", _attr("pipeline"), hint="0de6b454"),
    "id": Field("Run ID", _attr("id"), hint="000020"),
}

PIPELINE_FIELDS: dict[str, Field] = {
    "status": Field("Status", _attr("status"), values=("failing", "running", "ok", "idle")),
    "warning": _WARNING,
    "starred": Field("Starred", lambda p: "yes" if p.starred else "no", values=("yes", "no")),
    "tag": Field("Tag", _attr("tags"), hint="finance"),
    "runs": Field("Runs", _attr("runs"), units=_COUNT, hint=">10"),
    "failed": Field("Failed runs", _attr("failed"), units=_COUNT, hint=">0"),
    "median": Field("Median time", _attr("median"), units=_TIME, hint=">1s"),
    "total": Field("Total time", _attr("total"), units=_TIME, hint=">1m"),
    **_SHARED,
    "id": Field("Pipeline ID", _attr("id"), hint="0de6b454"),
}


@dataclass(frozen=True, slots=True)
class Query:
    """A parsed search: what each term means, what could not be understood, and the test."""

    terms: tuple[dict[str, str], ...]
    errors: tuple[str, ...]
    tests: tuple[Callable[[Any], bool], ...]

    def matches(self, row: Any) -> bool:
        """Whether `row` passes every term."""
        return all(test(row) for test in self.tests)


def parse(text: str, fields: dict[str, Field]) -> Query:
    """Read a search.

    Args:
        text: What was typed.
        fields: The fields it may filter by.

    Returns:
        The parsed `Query`. A term that makes no sense is reported in `errors` and left out,
        so a half-typed filter never empties the page.
    """
    terms: list[dict[str, str]] = []
    errors: list[str] = []
    tests: list[Callable[[Any], bool]] = []
    for match in _TOKEN.finditer(text or ""):
        minus, name, quoted, bare, phrase, word = match.groups()
        if name is None:
            if needle := (phrase if phrase is not None else word).lower():
                tests.append(lambda row, needle=needle: needle in row.text)
            continue
        value = (quoted if quoted is not None else bare).strip().lower()
        field = fields.get(name.lower())
        if field is None:
            errors.append(f'There is no filter called "{name}".')
            continue
        if not value:
            errors.append(f'Add a value after "{name}:".')
            continue
        test, problem = _test(name.lower(), field, value)
        if test is None:
            errors.append(problem)
            continue
        negate = minus == "-"
        tests.append((lambda row, test=test: not test(row)) if negate else test)
        shown = RULES.get(value, value) if name.lower() == "warning" else value
        label = f"{field.label} {'is not ' if negate else ''}{shown}"
        terms.append({"raw": match.group(0), "label": label})
    return Query(tuple(terms), tuple(errors), tuple(tests))


def _test(name: str, field: Field, value: str) -> tuple[Callable[[Any], bool] | None, str]:
    """The predicate for one `field:value`, or None and why there isn't one."""
    get = field.get
    if field.units is not None:
        sign = re.match(r">=|<=|>|<|=", value)
        amount = _AMOUNT.fullmatch(value[sign.end() :].strip() if sign else value)
        if amount is None or amount[2] not in field.units:
            tip = f"Try {name}:{field.hint}."
            return None, f'"{value}" does not work for {field.label.lower()}. {tip}'
        wanted = float(amount[1]) * field.units[amount[2]]
        compare = _COMPARE[sign[0] if sign else "="]
        return lambda row: (found := get(row)) is not None and compare(found, wanted), ""
    if field.values and value not in field.values:
        choices = ", ".join(field.values[:8])
        return None, f'"{value}" is not a {field.label.lower()}. Use {choices}.'
    if field.values:
        return lambda row: value in _texts(get(row)), ""
    return lambda row: any(value in text.lower() for text in _texts(get(row))), ""


def _texts(found: Any) -> Iterable[str]:
    return (found,) if isinstance(found, str) else found or ()


def describe_fields(fields: dict[str, Field]) -> list[dict[str, Any]]:
    """The fields as the search box needs them: names, choices and an example each."""
    return [
        {
            "name": name,
            "label": field.label,
            "values": list(field.values) or (list(_STEPS) if name == "step" else []),
            "number": field.units is not None,
            "hint": field.hint,
        }
        for name, field in fields.items()
    ]
