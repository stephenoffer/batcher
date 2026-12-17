"""What binds a query's resources, who set each bound, and how long it holds.

A number that sizes work can mean five different things, and reading one as another is how
an explicit argument gets silently ignored or an estimate refuses a query:

* a **hard cap** is a bound nothing may exceed, such as a node's memory, or the zero cluster
  workers of a run pinned to this process;
* a **reservation** is what a scheduler sets aside before it places work, such as Ray's
  `.options(memory=, num_cpus=, num_gpus=)`. It decides where a task may land. Ray does not
  stop the task from using more;
* a **soft trigger** is a threshold that starts a reaction, such as spilling once an operator
  reaches its budget. It never refuses work;
* a **desired** value is what the engine would like, such as a fan-out sized from estimated
  rows. It is negotiated into whatever binds;
* a **pin** is what the user explicitly asked for. It is never changed silently.

Pins, hard caps and reservations *bind*; desired values and soft triggers are *negotiated*.
`negotiate` intersects the binding constraints on each resource and refuses, naming both
sides, when they cannot all hold, so a contradictory request fails before anything is
dispatched instead of running with one of its arguments ignored.

Each constraint also carries its unit, the scope it applies at and when it expires, because
the same figure means different things in different places: a reservation is per task, a cap
may be per node or per query, and a pin made for one query must not outlive it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Literal

from batcher._internal.errors import PlanError

__all__ = ["Constraint", "Settlement", "negotiate"]

Kind = Literal["hard_cap", "reservation", "soft_trigger", "desired", "pin"]
#: Where a constraint applies: the whole query, one stage, each task, or each node.
Scope = Literal["query", "stage", "task", "node"]
#: When a constraint stops holding: at the end of one attempt (so a retry re-derives it), of
#: the query, or of the session (configuration).
Expiry = Literal["attempt", "query", "session"]

_BINDING = frozenset({"hard_cap", "reservation", "pin"})


@dataclass(frozen=True, slots=True)
class Constraint:
    """One bound on one resource: what kind it is, its unit, scope and expiry, and who set it.

    A pin, desired value or soft trigger is a point (`low == high`); a hard cap sets only
    `high` and a reservation only `low`, and a pin may also be one-sided ("at least one").
    `source` is the setting as the user would write it, such as ``"num_workers=4"``, and
    `reason` says in plain words why the bound exists. Both go into the error a conflict
    raises, which is what makes it actionable.
    """

    resource: str
    kind: Kind
    low: float = 0.0
    high: float = math.inf
    unit: str = ""
    scope: Scope = "query"
    expiry: Expiry = "query"
    source: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"constraint {self.source!r}: low {self.low} > high {self.high}")


@dataclass(frozen=True, slots=True)
class Settlement:
    """The feasible range on one resource, and its negotiable constraints moved into it.

    `negotiated` holds every desired value and soft trigger on the resource, each clamped
    into ``[low, high]``; one that had to move keeps its `source`, so a caller can report
    what was negotiated and why.
    """

    low: float
    high: float
    negotiated: tuple[Constraint, ...] = ()


def negotiate(constraints: Iterable[Constraint], *, func: str) -> dict[str, Settlement]:
    """Settle every resource's constraints, or refuse the request before anything runs.

    Args:
        constraints: The constraints in force, over any number of resources.
        func: The call the constraints came from, such as ``"collect"``, for the message.

    Returns:
        Each resource's `Settlement`.

    Raises:
        PlanError: If a resource's binding constraints cannot all hold. The message names
            the two that collide, what each needs, and why.
    """
    by_resource: dict[str, list[Constraint]] = {}
    for constraint in constraints:
        by_resource.setdefault(constraint.resource, []).append(constraint)
    return {name: _settle(group, func) for name, group in by_resource.items()}


def _settle(group: list[Constraint], func: str) -> Settlement:
    binding = [c for c in group if c.kind in _BINDING]
    floor = max(binding, key=lambda c: c.low, default=None)
    ceiling = min(binding, key=lambda c: c.high, default=None)
    low = floor.low if floor is not None else 0.0
    high = ceiling.high if ceiling is not None else math.inf
    if floor is not None and ceiling is not None and low > high:
        raise PlanError(
            f"{func}(): {floor.source} needs {_amount(floor, low)}{_because(floor)}, but "
            f"{ceiling.source} allows {_amount(ceiling, high, most=True)}{_because(ceiling)}. "
            f"Change {floor.source} or {ceiling.source} so both can hold."
        )
    moved = tuple(
        replace(c, low=min(max(c.low, low), high), high=min(max(c.high, low), high))
        for c in group
        if c.kind not in _BINDING
    )
    return Settlement(low, high, moved)


def _amount(constraint: Constraint, value: float, *, most: bool = False) -> str:
    unit = constraint.unit[:-1] if value == 1 and constraint.unit.endswith("s") else constraint.unit
    exact = constraint.low == constraint.high
    bound = "" if exact else ("at most " if most else "at least ")
    return f"{bound}{value:g} {unit}".rstrip()


def _because(constraint: Constraint) -> str:
    return f" ({constraint.reason})" if constraint.reason else ""
