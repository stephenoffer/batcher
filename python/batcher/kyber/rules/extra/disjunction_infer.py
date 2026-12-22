"""NORMALIZE-phase implied-predicate inference from a multi-column disjunction.

A join-spanning disjunction of conjunctions — the DNF shape SQL writes as
``(a = 1 AND b = 2) OR (a = 3 AND b = 4)`` — is opaque to predicate pushdown: it
references two tables at once, so it cannot sink below the join that brings them
together, and every dimension row flows through the join before the disjunction
finally rejects it. But the disjunction *implies* a single-column constraint on
each column that is equality-pinned in **every** disjunct: any row it keeps has
``a`` equal to one of ``{1, 3}`` and ``b`` to one of ``{2, 4}``. Adding
``a IN (1, 3)`` and ``b IN (2, 4)`` — ANDed with the original disjunction — removes
no row (each is a provable superset of the disjunction) and adds none (it is an
extra conjunct), yet each derived ``IN`` references a single table, so pushdown
sinks it onto that dimension's scan and shrinks the join inputs before the join.

This is the classic win on TPC-H Q7 (the ``(n1=FRANCE AND n2=GERMANY) OR
(n1=GERMANY AND n2=FRANCE)`` nation pair, which without it joins all 25 nations
through the fact table) and Q19 (three OR-ed brand/quantity/container cubes).

A column bounded on the same side in every disjunct implies the hull of those bounds,
and one held to a list in every disjunct (``col = v`` or ``col IN (…)``) implies the
union of the lists. TPC-H Q19's ``l_quantity`` ranges imply ``l_quantity BETWEEN 1 AND
30`` and its ``p_container`` lists their union; TPC-DS Q85's branches each bound
``ws_sales_price`` and ``ws_net_profit``, so ``web_sales`` is cut before it meets
``web_returns`` rather than after. Hull bounds are inclusive even where a disjunct's is
strict, which only widens them, and are taken over numbers or over dates, never across
the two. These two are derived only for a disjunction whose columns reach both sides of some
join: a disjunction over one relation is pushed down whole, and deriving its parts there only
re-counts its selectivity -- TPC-DS q53, q63 and q89 each slowed 5-9% when their `item`-only
disjunctions gained three lists. It is
the multi-column companion to ``or_to_in_and_range`` (which handles the
*single*-column ``c = v1 OR c = v2`` case with range bounds); the two are disjoint —
this rule fires only when a disjunct is itself a conjunction, which the single-column
rule never sees.

Sound under three-valued logic: a ``Filter`` keeps a row iff the predicate is TRUE,
so a kept row makes some disjunct TRUE, meaning every leaf of that disjunct — in
particular its ``col = v`` — is TRUE, so ``col`` is non-null and equals a value in
the derived list, making ``col IN (…)`` TRUE there too. NULL/bool literals are
excluded (never safe to reason about by equality).
"""

from __future__ import annotations

import datetime
import decimal

from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.registry import rule
from batcher.kyber.rule import Phase
from batcher.plan.expr_ir import Binary, Col, Expr, InList, Lit, referenced_columns
from batcher.plan.expr_rewrite import combine_conjuncts, split_conjuncts
from batcher.plan.logical import Filter, Join, LogicalPlan, Project

__all__ = ["infer_disjunction_in_lists"]


def _split_or(expr: Expr) -> list[Expr]:
    """Flatten a top-level ``OR`` tree into its disjuncts (a non-``OR`` node is one)."""
    if isinstance(expr, Binary) and expr.op == "or":
        return [*_split_or(expr.left), *_split_or(expr.right)]
    return [expr]


def _col_eq_lit(expr: Expr) -> tuple[str, object] | None:
    """``(column, value)`` for a ``col = literal`` / ``literal = col`` leaf, else None.
    NULL and bool literals are rejected — neither is safe to reason about by equality."""
    if not (isinstance(expr, Binary) and expr.op == "eq"):
        return None
    left, right = expr.left, expr.right
    if isinstance(left, Col) and isinstance(right, Lit):
        name, value = left.name, right.value
    elif isinstance(right, Col) and isinstance(left, Lit):
        name, value = right.name, left.value
    else:
        return None
    return None if value is None or isinstance(value, bool) else (name, value)


#: An ordering comparison read from the column's side: ``lit < col`` is ``col > lit``.
_FLIP = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}


def _family(value: object) -> str | None:
    """Which literals `value` can be ordered against: numbers, dates or timestamps."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float | decimal.Decimal):
        return None if value != value else "number"  # NaN orders against nothing
    if isinstance(value, datetime.datetime):
        return "timestamp"
    return "date" if isinstance(value, datetime.date) else None


def _spans_a_join(plan: LogicalPlan, cols: set[str]) -> bool:
    """Whether `cols` reach both sides of some join under `plan`, where a disjunction over them
    stays above the join and what it implies is worth deriving.

    Follows the columns through filters, bare-column projections and the side of each join that
    holds all of them. A node it cannot follow them through counts as spanning, which derives as
    before; reaching a single relation does not."""
    while True:
        if isinstance(plan, Filter):
            plan = plan.input
        elif isinstance(plan, Project):
            items = {i.alias: i.expr for i in plan.items}
            if not all(isinstance(items.get(c), Col) for c in cols):
                return True
            cols = {items[c].name for c in cols}
            plan = plan.input
        elif isinstance(plan, Join):
            for side, child in (("left", plan.left), ("right", plan.right)):
                names = {c.alias: c.name for c in plan.output if c.side == side}
                if cols <= names.keys():
                    cols, plan = {names[c] for c in cols}, child
                    break
            else:
                return True
        else:
            return False


def _pins(leaf: Expr) -> tuple[str, tuple[object, ...]] | None:
    """``(column, values)`` for ``col = lit``, ``col IN (lits)``, or an ``OR`` of ``col = lit``
    on one column -- the form a SQL ``IN`` list takes until it is folded -- else None."""
    eqs = [_col_eq_lit(d) for d in _split_or(leaf)]
    if all(eqs) and len({name for name, _ in eqs}) == 1:
        return eqs[0][0], tuple(value for _, value in eqs)
    usable = all(v is not None and not isinstance(v, bool) for v in getattr(leaf, "values", ()))
    if isinstance(leaf, InList) and isinstance(leaf.input, Col) and leaf.values and usable:
        return leaf.input.name, tuple(leaf.values)
    return None


def _bound(leaf: Expr) -> tuple[str, str, Lit] | None:
    """``(column, "ge" or "le", literal)`` for an ordering comparison of a column with a literal."""
    if not (isinstance(leaf, Binary) and leaf.op in _FLIP):
        return None
    op, left, right = leaf.op, leaf.left, leaf.right
    if isinstance(right, Col) and isinstance(left, Lit):
        op, left, right = _FLIP[op], right, left
    if not (isinstance(left, Col) and isinstance(right, Lit)) or _family(right.value) is None:
        return None
    return left.name, ("ge" if op in ("gt", "ge") else "le"), right


def _hull(bounds: list[Lit], side: str) -> Lit | None:
    """The loosest of one column's per-disjunct bounds on `side`, or None across families."""
    if len({_family(b.value) for b in bounds}) != 1:
        return None
    pick = min if side == "ge" else max
    return pick(bounds, key=lambda b: b.value)


def _column_in_lists(conj: Expr, widen: bool = True) -> list[Expr]:
    """The single-column predicates a DNF ``conj`` implies, or ``[]`` if none apply.

    Fires only on a disjunction of ≥2 disjuncts where at least one disjunct is itself
    a conjunction (so the single-column ``or_to_in_and_range`` does not already cover
    it). A column held to a list in *every* disjunct gets the union as an ``IN`` (or an
    equality, for one value); any other column bounded on one side in every disjunct gets
    that side's hull. A column a disjunct leaves free on a side gets nothing on that side,
    since that disjunct places no bound there. Without `widen` only equalities pin a column and
    no hull is taken -- the derivation for a disjunction that does not span a join."""
    disjuncts = _split_or(conj)
    if len(disjuncts) < 2:
        return []
    per_disjunct: list[dict[str, list[object]]] = []
    bounded: list[dict[tuple[str, str], Lit]] = []
    saw_conjunction = False
    for disjunct in disjuncts:
        leaves = split_conjuncts(disjunct)
        saw_conjunction = saw_conjunction or len(leaves) > 1
        pinned: dict[str, list[object]] = {}
        bounds: dict[tuple[str, str], Lit] = {}
        for leaf in leaves:
            eq = _col_eq_lit(leaf)
            pins = _pins(leaf) if widen else (eq and (eq[0], (eq[1],)))
            if pins is not None:
                pinned.setdefault(pins[0], []).extend(pins[1])
            found = _bound(leaf) if widen else None
            if found is not None:
                name, side, lit = found
                # Within a disjunct any one bound is sound; the tightest is the sharpest.
                held = bounds.get((name, side))
                if (
                    held is None
                    or _family(held.value) != _family(lit.value)
                    or (lit.value > held.value) == (side == "ge")
                ):
                    bounds[(name, side)] = lit
        per_disjunct.append(pinned)
        bounded.append(bounds)
    if not saw_conjunction:
        return []  # a plain `c = v1 OR c = v2` — left to `or_to_in_and_range`
    shared = set.intersection(*(set(p) for p in per_disjunct))
    out: list[Expr] = []
    for name in sorted(shared):
        values: list[object] = []
        for pinned in per_disjunct:
            values.extend(pinned[name])
        deduped = tuple(dict.fromkeys(values))
        if len(deduped) == 1:
            out.append(Binary("eq", Col(name), Lit(deduped[0])))
        else:
            out.append(InList(Col(name), deduped))
    for key in sorted(set.intersection(*(set(b) for b in bounded))):
        name, side = key
        if name in shared:
            continue  # its membership is already the sharper predicate
        hull = _hull([b[key] for b in bounded], side)
        if hull is not None:
            out.append(Binary(side, Col(name), hull))
    return out


@rule(name="infer_disjunction_in_lists", phase=Phase.NORMALIZE, matches=(Filter,))
def infer_disjunction_in_lists(node: Filter, _ctx: OptimizerContext) -> LogicalPlan | None:
    """Add a per-column ``IN`` alongside a multi-column DNF conjunct so pushdown can
    sink it: ``(a = 1 AND b = 2) OR (a = 3 AND b = 4)`` gains ``a IN (1, 3)`` and
    ``b IN (2, 4)``.

    Each derived membership is a provable superset of the disjunction (see the module
    docstring), so ANDing it in changes no result — but it references a single table,
    so the pushdown phase drops it below the join and shrinks the join inputs. Fires
    only when a disjunct is itself a conjunction (the multi-column case), keeping it
    disjoint from ``or_to_in_and_range``. Idempotent: a derived predicate already
    present is not re-added, and once added the enclosing disjunction is unchanged."""
    conjuncts = split_conjuncts(node.predicate)
    existing = [c.to_ir() for c in conjuncts]  # IR dicts are unhashable → list + `in`
    added: list[Expr] = []
    for conj in conjuncts:
        widen = _spans_a_join(node.input, set(referenced_columns(conj)))
        for pred in _column_in_lists(conj, widen):
            if pred.to_ir() not in existing:
                added.append(pred)
                existing.append(pred.to_ir())
    if not added:
        return None
    return Filter(node.input, combine_conjuncts([*conjuncts, *added]))
