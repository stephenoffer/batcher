"""A join to a relation's own `min`/`max`, as a window over that relation where the join reads it.

TPC-H q15 keeps the suppliers whose revenue equals ``(SELECT max(total_revenue) FROM revenue)``,
where `revenue` is a view the outer query reads too. That plans as
``Join(X, Aggregate(max(v))(R'), v = max)`` with an `R` inside `X` computing what `R'` computes:
the view runs twice, or `api.subplan_reuse` materializes it in a stage of its own and hands it back
through Python before the rest of the query runs. ``max(v) OVER ()`` over the `R` that `X` reads
is the same value from one computation: the window ranges over every row of `R`, which are the rows
the subquery aggregates, and keeping the rows whose `v` equals it keeps the rows the join kept.

`kyber.common_subplan` asks `extreme_self_join` too, so it does not materialize a repeat this rule
removes.

Layer: kyber (rules). Pure plan to plan.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass

from batcher.kyber.common_subplan import structural_key
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.registry import rule
from batcher.kyber.rule import Phase
from batcher.plan.expr_ir import Col
from batcher.plan.logical import (
    Aggregate,
    Filter,
    Join,
    JoinOutputCol,
    LogicalPlan,
    Project,
    Projection,
    Window,
    WindowFuncSpec,
)
from batcher.plan.visitor import children, one_id_per_source, with_children

__all__ = ["ExtremeSelfJoin", "extreme_join_to_window", "extreme_self_join"]

_EXTREMES = frozenset({"min", "max"})


@dataclass(frozen=True)
class ExtremeSelfJoin:
    """A join of `X` to the `func` of column `value` over `shared`, which `X` reads at `path[-1]`.

    `path` runs from `X` down to that appearance; `x_side` names `X`'s side of the join.
    """

    func: str
    value: str
    shared: LogicalPlan
    path: tuple[LogicalPlan, ...]
    x_side: str


def extreme_self_join(
    join: LogicalPlan, identity: Callable[[LogicalPlan], str | None]
) -> ExtremeSelfJoin | None:
    """The `Join(X, extreme(v)(R'), k = extreme)` shape with `R'` read inside `X`, or None.

    `identity` names the relation a subtree computes, so two appearances compare equal; the
    join key must trace down `X` to that relation's column `v` through filters, bare-column
    projections and inner joins only.
    """
    if not isinstance(join, Join) or join.join_type != "inner" or len(join.left_keys) != 1:
        return None
    for agg_side, x_side in (("right", "left"), ("left", "right")):
        keys = (join.left_keys, join.right_keys)
        agg_key, x_key = (keys[1], keys[0]) if agg_side == "right" else (keys[0], keys[1])
        extreme = _extreme(getattr(join, agg_side), agg_key[0])
        if extreme is None:
            continue
        func, value, shared = extreme
        target = identity(shared)
        path = _path_to(getattr(join, x_side), x_key[0], value, target, identity)
        if path is not None:
            return ExtremeSelfJoin(func, value, shared, tuple(path), x_side)
    return None


@rule(name="extreme_join_to_window", phase=Phase.FUSION, matches=(Join,))
def extreme_join_to_window(node: Join, ctx: OptimizerContext) -> LogicalPlan | None:
    """`Join(X, Aggregate(extreme(v))(R'), k = extreme)` as a filtered window over R inside X.

    Fires when `extreme_self_join` holds. Each step on the path keeps the argument exact: an
    inner join or filter passes a row's `v` up unchanged or drops the row, so a row of `X`
    meets the extreme exactly when the row of `R` it came from does. A NULL `v` matches neither
    an equi-join nor ``v = m``, NaN compares equal to NaN in both, and an empty `R` leaves the
    join and the window empty alike. The window's column is carried up the path, so the
    join's outputs from the extreme's side are read from it and the output is unchanged.
    """
    sources = list(ctx.sources or ())
    found = extreme_self_join(node, lambda p: structural_key(one_id_per_source(p, sources)))
    if found is None:
        return None
    agg_key = node.right_keys[0] if found.x_side == "left" else node.left_keys[0]
    if any(o.name != agg_key for o in node.output if o.side != found.x_side):
        return None  # the extreme's side carries something besides the extreme
    alias = f"__bc_{found.func}_{found.value}"
    window = Window(found.path[-1], (), (), (WindowFuncSpec(found.func, Col(found.value), alias),))
    kept = Filter(window, Col(found.value) == Col(alias))
    rebuilt = _replace_along(found.path, kept, alias)
    items = tuple(
        Projection(o.alias, Col(o.name if o.side == found.x_side else alias)) for o in node.output
    )
    return Project(rebuilt, items)


def _extreme(side: LogicalPlan, key: str) -> tuple[str, str, LogicalPlan] | None:
    """`(func, v, R')` when `side` is an ungrouped `min`/`max` of `R'`'s column `v`, as `key`.

    Bare-column projections are looked through on both sides of the aggregate, as the plan is
    written before projections are pruned.
    """
    node, key = _through_projections(side, key)
    if not isinstance(node, Aggregate) or node.group_keys or len(node.aggregates) != 1:
        return None
    spec = node.aggregates[0]
    if spec.alias != key or spec.agg.func not in _EXTREMES or spec.agg.input2 is not None:
        return None
    if not isinstance(spec.agg.input, Col):
        return None
    shared, value = _through_projections(node.input, spec.agg.input.name)
    return spec.agg.func, value, shared


def _through_projections(node: LogicalPlan, key: str) -> tuple[LogicalPlan, str]:
    """`node` below any projections that pass `key` through as a bare column, and its name there."""
    while isinstance(node, Project) and (step := _step(node, key)) is not None:
        node, key = step
    return node, key


def _step(node: LogicalPlan, key: str) -> tuple[LogicalPlan, str] | None:
    """The child column `key` comes from, as `(child, name there)`, or None.

    Only a filter, a projection passing `key` through as a bare column, and an inner join are
    stepped through; every other node may change which rows carry the value.
    """
    if isinstance(node, Filter):
        return node.input, key
    if isinstance(node, Project):
        item = next((i for i in node.items if i.alias == key), None)
        if item is None or not isinstance(item.expr, Col):
            return None
        return node.input, item.expr.name
    if isinstance(node, Join) and node.join_type == "inner":
        col = next((o for o in node.output if o.alias == key), None)
        if col is None:
            return None
        return (node.left if col.side == "left" else node.right), col.name
    return None


def _path_to(
    node: LogicalPlan,
    key: str,
    value: str,
    target: str | None,
    identity: Callable[[LogicalPlan], str | None],
) -> list[LogicalPlan] | None:
    """The nodes from `node` down to a subtree computing `target` whose column `value` is `key`."""
    if target is None:
        return None
    path: list[LogicalPlan] = []
    while True:
        path.append(node)
        if key == value and identity(node) == target:
            return path
        step = _step(node, key)
        if step is None:
            return None
        node, key = step


def _replace_along(
    path: tuple[LogicalPlan, ...], replacement: LogicalPlan, carry: str
) -> LogicalPlan:
    """`path[0]` with `path[-1]` replaced, each node in between rebuilt to pass `carry` up."""
    new = replacement
    for parent, old in zip(reversed(path[:-1]), reversed(path[1:]), strict=True):
        rebuilt = with_children(parent, [new if c is old else c for c in children(parent)])
        if isinstance(rebuilt, Project):
            rebuilt = dataclasses.replace(
                rebuilt, items=(*rebuilt.items, Projection(carry, Col(carry)))
            )
        elif isinstance(rebuilt, Join):
            side = "left" if parent.left is old else "right"
            out = (*rebuilt.output, JoinOutputCol(side, carry, carry))
            rebuilt = dataclasses.replace(rebuilt, output=out)
        new = rebuilt
    return new
