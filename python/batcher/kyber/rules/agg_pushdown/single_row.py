"""An aggregate over a cross join to a one-row relation, computed before the join.

TPC-DS q23's `best_ss_customer` keeps the customers whose sales pass half the largest
customer's: ``FROM store_sales, customer, max_store_sales ... GROUP BY c_customer_sk HAVING
sum(...) > 0.5 * max(tpcds_cmax)``, where `max_store_sales` is a global aggregate. That plans
as an `Aggregate` over a cross join (the synthetic `__cross_key`) to a relation of one row, so
every row of ``store_sales JOIN customer`` is widened with `tpcds_cmax` and only then grouped,
and no pushdown rule can move the aggregate below the customer join, because it reads a column
of the one-row side. At sf10 that aggregate took 1,064 ms of the CTE's 1,438, against 92 ms for
the same CTE with the maximum written as a literal.

Joined on an always-true key to exactly one row, each row of the other input appears once, all
of them carrying the same values. So the groups are that input's groups, an aggregate of its
columns is unchanged, and the `min` or `max` of a one-row column over any group is that
column's single value, null included. The aggregate therefore runs on the other input alone,
the one row is joined to its groups, and each such `min`/`max` becomes a projection of the
column.

Layer: kyber (rules). Pure plan to plan.
"""

from __future__ import annotations

import dataclasses

from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.registry import rule
from batcher.kyber.rule import Phase
from batcher.plan.expr_ir import Col, Lit, referenced_columns, remap_columns
from batcher.plan.logical import (
    Aggregate,
    AggregateSpec,
    Join,
    JoinOutputCol,
    LogicalPlan,
    Project,
    Projection,
)
from batcher.plan.logical.transforms import constant_column_value

__all__ = ["aggregate_before_single_row_cross_join"]

# Over a group whose every row carries the same value, these return that value (null if it is
# null). `count`, `sum` and the rest depend on how many rows the group has, so they do not.
_ONE_VALUE = frozenset({"min", "max"})


@rule(name="aggregate_before_single_row_cross_join", phase=Phase.FUSION, matches=(Aggregate,))
def aggregate_before_single_row_cross_join(
    node: Aggregate, ctx: OptimizerContext
) -> LogicalPlan | None:
    """`Agg(G; f(L), max(R.c))(L x R)`, `R` one row, as `Project(Agg(G; f(L))(L) x R)`.

    Fires on an inner join whose keys are always true (`_cartesian_keys`) when one side has an
    EXACT row count of one. Every group key must read the other side only, and every aggregate
    must either read the other side only (it moves below the join unchanged) or be a plain
    `min`/`max` of a one-row column (it becomes that column). A grouped aggregate is required:
    a global one over an empty input still returns a row, whose `max` of the one-row column is
    null, and the rewrite would return the column's value there.

    Runs in `FUSION`, after join ordering: a SQL comma join is a cross product under its
    `WHERE` until then, so at `REWRITE` the aggregate sits on a `Filter` and there is no join to
    see (`pre_aggregation_through_reordered_join` runs there for the same reason). Needs no
    cost gate: the join's input shrinks from the rows to the groups and no work is added.
    Idempotent, because the result is a `Project` and the aggregate it holds no longer sits on
    the join.

    Args:
        node: The aggregate.
        ctx: The optimizer context, for the EXACT row count.

    Returns:
        The rewritten plan, or None when the shape does not hold.
    """
    # Imported here, not at the top: importing `kyber.rules.extra` registers that package's
    # rules, and doing it while this module loads would register them ahead of their place and
    # reorder the optimizer (`tests/unit/test_kyber_rule_order.py`).
    from batcher.kyber.rules.extra.adaptive_meta import _exact_rows
    from batcher.kyber.rules.extra.join_elim.evidence import _cartesian_keys

    join = node.input
    if not isinstance(join, Join) or join.join_type != "inner" or not node.group_keys:
        return None
    if not node.aggregates or not _cartesian_keys(join):
        return None
    if _exact_rows(join.right, ctx) == 1:
        one, many_side = join.right, "left"
    elif _exact_rows(join.left, ctx) == 1:
        one, many_side = join.left, "right"
    else:
        return None
    many = join.left if many_side == "left" else join.right
    many_keys = join.left_keys if many_side == "left" else join.right_keys
    to_many = {o.alias: o.name for o in join.output if o.side == many_side}
    one_aliases = {o.alias for o in join.output if o.side != many_side}

    keys: list[Projection] = []
    for key in node.group_keys:
        if not referenced_columns(key.expr) <= to_many.keys():
            return None
        keys.append(Projection(key.alias, remap_columns(key.expr, to_many)))
    moved: list[AggregateSpec] = []
    taken: dict[str, str] = {}  # aggregate alias -> the one-row column it becomes
    for spec in node.aggregates:
        reads = frozenset().union(*(referenced_columns(e) for e in spec.agg.operands()))
        if reads <= to_many.keys():
            remapped = spec.agg.map_operands(lambda e: remap_columns(e, to_many))
            moved.append(AggregateSpec(spec.alias, remapped))
        elif _one_value(spec, one_aliases):
            taken[spec.alias] = spec.agg.input.name
        else:
            return None
    names = [k.alias for k in keys] + [s.alias for s in moved]
    grouped_out = [*names, *many_keys]
    if len(set(grouped_out)) != len(grouped_out) or set(names) & set(taken.values()):
        return None  # an output name would shadow a join key or a one-row column
    # Each join key is the same literal on both sides (`_cartesian_keys`), so the grouped side
    # projects that literal back under the key's name and the join is unchanged. Grouping by it
    # instead would split no group, but would cost a single-key aggregate its fast path.
    values = [constant_column_value(join.left, k) for k in join.left_keys]
    grouped = Project(
        Aggregate(many, tuple(keys), tuple(moved)),
        tuple(Projection(n, Col(n)) for n in names)
        + tuple(Projection(k, Lit(v)) for k, v in zip(many_keys, values, strict=True)),
    )
    output = tuple(JoinOutputCol(many_side, n, n) for n in names) + tuple(
        o for o in join.output if o.side != many_side and o.alias in taken.values()
    )
    sides = {many_side: grouped, ("right" if many_side == "left" else "left"): one}
    rejoined = dataclasses.replace(join, left=sides["left"], right=sides["right"], output=output)
    return Project(
        rejoined,
        tuple(Projection(k.alias, Col(k.alias)) for k in node.group_keys)
        + tuple(Projection(s.alias, Col(taken.get(s.alias, s.alias))) for s in node.aggregates),
    )


def _one_value(spec: AggregateSpec, one_aliases: set[str]) -> bool:
    """Whether `spec` is a plain `min`/`max` of one of the one-row side's columns."""
    agg = spec.agg
    return (
        agg.func in _ONE_VALUE
        and isinstance(agg.input, Col)
        and agg.input.name in one_aliases
        and agg.input2 is None
        and not agg.order_by
    )
