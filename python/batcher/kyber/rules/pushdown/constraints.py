"""What a subtree provably holds about one of its columns: constants a join may mirror.

`column_constraints` traces a column down through a plan and collects the `col OP literal`
conjuncts that every output row satisfies. The pushdown rules consult it twice: to find a
constraint on one join key worth mirroring onto the other, and to see that a side already
proves one, so it is not added again.
"""

from __future__ import annotations

from batcher.kyber.stats.selectivity import comparison_col_side
from batcher.plan.expr_ir import Binary, Col, Expr, referenced_columns, remap_columns
from batcher.plan.expr_rewrite import expr_key, split_conjuncts
from batcher.plan.ir_tags import COMPARISON_OPS
from batcher.plan.logical import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    Limit,
    LogicalPlan,
    Project,
    Sample,
    Sort,
    Union,
)

__all__ = ["column_constraints"]


def column_constraints(side: LogicalPlan, col: str) -> list[Expr]:
    """Constant `col OP literal` constraints provably true for column `col` of `side`'s
    output, found by tracing `col` *down* through the subtree.

    Following the column through filters (collect), through row-preserving operators
    (sort/limit/sample/distinct), through a projection that merely renames it, and into
    the originating side of a join is what makes inference *transitive*: a constraint deep
    under a chain of joins (`a.k = b.k = c.k AND a.k > 10`) reaches every member. A group
    key is followed into its aggregate's input. Renames are followed by name, never guessed
    — a projection that *computes* `col`, or a join side that may be null-extended, stops
    the trace, so a found constraint always holds for `side`'s output rows. Constraints are
    rephrased onto `col` so the caller can mirror them across the join's key pair.
    """
    if isinstance(side, Filter):
        # Conjuncts constraining `col` itself; `col` passes a filter unchanged, so
        # constraints below it apply too. (Already phrased on `col` — no remap.)
        here = [c for c in split_conjuncts(side.predicate) if _sole_constrained_column(c) == col]
        return here + column_constraints(side.input, col)
    if isinstance(side, (Sort, Limit, Sample, Distinct)):
        return column_constraints(side.input, col)
    if isinstance(side, Project):
        for item in side.items:
            if item.alias == col and isinstance(item.expr, Col):  # pure rename `col ← src`
                src = item.expr.name
                return [remap_columns(c, {src: col}) for c in column_constraints(side.input, src)]
        return []
    if isinstance(side, Join):
        for o in side.output:
            # An output column carries its input's values exactly when its side is never
            # null-extended: both sides of an inner join, the preserved side of an outer one,
            # and the left of a semi/anti join, which only filters it.
            if o.alias == col and o.side in _UNEXTENDED.get(side.join_type, ()):
                child = side.left if o.side == "left" else side.right
                below = column_constraints(child, o.name)
                return [remap_columns(c, {o.name: col}) for c in below]
        return []
    if isinstance(side, Aggregate):
        # A group key's values are drawn from its input's, so a constraint every input row
        # satisfies, every group satisfies. TPC-DS q78's `ss_sold_year` is the `d_year`
        # group key of an aggregate over `date_dim` filtered to one year.
        for key in side.group_keys:
            if key.alias == col and isinstance(key.expr, Col):
                below = column_constraints(side.input, key.expr.name)
                return [remap_columns(c, {key.expr.name: col}) for c in below]
        return []
    if isinstance(side, Union):
        return _union_constraints(side, col)
    return []  # Scan / Window / a null-extended join side: stop the trace


def _union_constraints(side: Union, col: str) -> list[Expr]:
    """The constraints on `col` that every branch of `side` proves, and only those.

    A union's row is some branch's row, so a constraint holds for its output exactly when it
    holds in every branch; one proven in only some is declined, as is one whose literal is
    typed differently between branches (the keys then differ). Branches share the union's
    column names, so `col` is the same column in each, and a branch's own renames are
    followed by the `Project` arm. Stopping at the union instead hid a conjunct pushed into
    every branch, so it was inferred again above, pushed down and deduplicated for the whole
    PUSHDOWN budget: TPC-DS q5's `store_sk = 1`, cycling between two plans to the cap.
    """
    common: dict[str, Expr] | None = None
    for branch in side.inputs:
        found = {expr_key(c): c for c in column_constraints(branch, col)}
        common = found if common is None else {k: c for k, c in common.items() if k in found}
        if not common:
            return []
    return list(common.values())


#: Per join type, the sides whose output columns are never null-extended.
_UNEXTENDED = {
    "inner": ("left", "right"),
    "left": ("left",),
    "right": ("right",),
    "semi": ("left",),
    "anti": ("left",),
}


def _sole_constrained_column(conj: Expr) -> str | None:
    """The column name of a `col OP literal` conjunct that references only that one
    column (an inferable constant constraint), else None."""
    if not isinstance(conj, Binary) or conj.op not in COMPARISON_OPS:
        return None
    cs = comparison_col_side(conj)
    if cs is not None and referenced_columns(conj) == {cs[0]}:
        return cs[0]
    return None
