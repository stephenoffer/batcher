"""Correlated scalar subqueries as keyed LEFT JOINs.

A scalar subquery is a relation that must yield **at most one row** for each outer row, read
as a value. `(SELECT max(v) FROM u WHERE u.k = t.k)` becomes a LEFT JOIN with
`SELECT k, max(v) FROM u GROUP BY k`, keyed on the correlation, so it runs when the query
runs. An uncorrelated one is not planned here: `expressions.scalar._scalar_subquery`
evaluates it while translating and inlines the value as a literal (see the note in
`decorrelate_scalar_subqueries` for why a join is not used instead).

Three rules make the per-key relation mean what SQL says (see `shape` for the reading of the
clauses themselves):

1. **One row per key or an error.** DuckDB raises "More than one row returned by a subquery"
   rather than picking one. A relation that can hold several rows per key is checked when it
   runs (`_single_row_per_key`); the old plan deduplicated with `DISTINCT` and LEFT JOINed,
   which *multiplied* the outer rows instead.
2. **LIMIT/OFFSET/ORDER BY per key.** A top-N inside the subquery ranks rows within each
   correlation key, never across the whole inner table.
3. **The empty group has a value.** An outer key nothing matches still sees an ungrouped
   aggregate evaluate over zero rows, so `count(*) + 1` is 1 there, not NULL.
"""

from __future__ import annotations

from sqlglot import expressions as exp

from batcher._internal.errors import ExecutionError
from batcher._sql.parser.core_utils import (
    _factor_common_conjuncts,
    _join_and,
    _split_and,
)
from batcher._sql.parser.subquery import shape
from batcher._sql.parser.subquery.correlation import (
    _correlation_pair,
    _local_columns,
    _local_tables,
    _outer_key_reducer,
    _reject_correlated,
)
from batcher.api.dataset import Dataset
from batcher.plan.expr_ir import Col, col, lit, nullif, when

__all__ = ["MULTIPLE_ROWS_MESSAGE", "decorrelate_scalar_subqueries", "equality_join"]

#: DuckDB's wording, so a ported query fails with the message its author already knows.
MULTIPLE_ROWS_MESSAGE = (
    "More than one row returned by a subquery used as an expression - "
    "scalar subqueries can only return a single row."
)

_ROWS_COLUMN = "__bc_subq_rows"


def decorrelate_scalar_subqueries(tr, ds: Dataset, roots, outer_node=None) -> Dataset:
    """Replace every correlated scalar subquery under `roots` by a column joined onto `ds`.

    Args:
        tr: The translator.
        ds: The outer relation, before its WHERE residual, projection or HAVING.
        roots: The expressions to search — the SELECT list, the WHERE residual, HAVING.
        outer_node: The enclosing SELECT, for the semi-join key reducer.

    Returns:
        `ds` with one extra column per correlated subquery; each such node now names it.
    """
    for root in roots:
        if root is None:
            continue
        for sub in list(root.find_all(exp.Subquery)):
            inner = sub.this
            if not isinstance(inner, exp.Select) or _is_predicate_operand(sub):
                continue
            corr, local_preds = _split_correlation(tr, inner)
            if corr:
                ds = _correlated(tr, ds, sub, corr, local_preds, outer_node)
            # An uncorrelated one is left to `_scalar`, which evaluates it at translation time
            # and inlines the value: joining its one row on a constant key measured ~60x
            # slower than filtering on the literal (1.2 s against 20 ms over 4M rows).
    return ds


def _is_predicate_operand(sub) -> bool:
    """Whether `sub` is the set of an ``IN``/``EXISTS``/quantified test rather than a value."""
    return isinstance(sub.parent, (exp.In, exp.Exists, exp.Any, exp.All))


def _split_correlation(tr, inner) -> tuple[list[tuple[str, str]], list]:
    """The `(outer, inner)` equality pairs correlating `inner`, and its local predicates."""
    local = _local_tables(inner)
    local_cols = _local_columns(tr, inner)
    where = inner.args.get("where")
    corr, local_preds = [], []
    if where is not None:
        # A correlation repeated inside every arm of an `OR` is still a correlation;
        # factoring it back out is what lets it be seen at all (TPC-DS q41).
        for leaf in _split_and(_factor_common_conjuncts(where.this)):
            pair = _correlation_pair(leaf, local, local_cols)
            (corr if pair is not None else local_preds).append(pair or leaf)
    return corr, local_preds


def _next_names(tr, n_keys: int) -> tuple[str, list[str], str]:
    n = tr._scalar_sub_n
    tr._scalar_sub_n += 1
    return f"__bc_scalar_{n}", [f"__bc_jk_{n}_{i}" for i in range(n_keys)], f"__bc_sm_{n}"


def _correlated(tr, ds: Dataset, sub, corr, local_preds, outer_node) -> Dataset:
    """Decorrelate one equality-correlated scalar subquery into a keyed LEFT JOIN."""
    inner = sub.this
    if len(inner.expressions) != 1:
        raise NotImplementedError("scalar subquery must project one value")
    alias, jk, matched = _next_names(tr, len(corr))
    ics = [ic for (_oc, ic) in corr]

    m = inner.copy()
    items = list(m.expressions)
    value = items[0].this if isinstance(items[0], exp.Alias) else items[0]
    m.set("where", exp.Where(this=_join_and(local_preds)) if local_preds else None)
    limit, offset = shape.paging(m)
    projected = [exp.alias_(exp.column(ic), k) for k, ic in zip(jk, ics, strict=True)]
    projected.append(exp.alias_(value, alias))

    top_n = empty = passed = None
    check = False
    if shape.is_one_row_aggregate(m):
        if limit == 0 or offset:
            sub.replace(exp.Null())  # the one row is paged away for every key
            return ds
        having = m.args.get("having")
        empty = _empty_value(value, having)
        if having is not None:
            # HAVING drops a key's one row; carried as a column instead, so a key that has
            # rows but fails HAVING (NULL) stays distinguishable from a key with no rows
            # (the empty group's value).
            passed = f"{alias}_having"
            projected.append(exp.alias_(having.this.copy(), passed))
            m.set("having", None)
        m.set("group", exp.Group(expressions=[exp.column(ic) for ic in ics]))
        _reduce_keys(tr, m, outer_node, sub, corr)
    else:
        if limit == 0:
            sub.replace(exp.Null())
            return ds
        group = m.args.get("group")
        if group is not None:
            keys = [exp.column(ic) for ic in ics]
            m.set("group", exp.Group(expressions=[*keys, *group.expressions]))
        if limit is not None or offset:
            if m.args.get("order") is None:
                # Any row is a correct answer to an unordered LIMIT; ranking needs an order,
                # and ordering by the value itself at least makes the choice repeatable.
                m.set("order", exp.Order(expressions=[exp.Ordered(this=value.copy())]))
            projected.append(shape.top_n_window(m, ics, items))
            top_n = (limit, offset)
        check = not (top_n is not None and limit == 1)
    shape.strip_paging(m)
    m.set("expressions", projected)
    _reject_correlated(m)

    derived = tr.statement(m)
    if top_n is not None:
        derived = derived.filter(shape.rank_predicate(*top_n)).drop(shape.RANK_COLUMN)
    if check:
        derived = _single_row_per_key(derived, jk)
    if empty is not None:
        derived = derived.with_columns(**{matched: lit(True)})
    ds = ds.join(derived, left_on=[oc for (oc, _ic) in corr], right_on=jk, how="left")
    leftover = [k for k in jk if k in ds.columns]
    if leftover:
        ds = ds.drop(*leftover)
    if passed is not None:
        typed_null = nullif(col(alias), col(alias))
        ds = ds.with_columns(**{alias: when(col(passed)).then(col(alias)).otherwise(typed_null)})
        ds = ds.drop(passed)
    if empty is not None:
        ds = _fill_unmatched(tr, ds, derived, alias, matched, empty)
    sub.replace(exp.column(alias))
    return ds


def _empty_value(value, having) -> exp.Expression | None:
    """What the ungrouped aggregate yields for a key with no rows, or None for NULL."""
    empty = shape.empty_group_value(value)
    if empty is None or having is None:
        return empty
    passes = shape.empty_group_value(having.this)
    if passes is None:
        return None  # HAVING is NULL over the empty group, so the one row is dropped
    return exp.case().when(passes, empty)


def _reduce_keys(tr, m, outer_node, sub, corr) -> None:
    """Pre-filter a per-key aggregate to the keys the outer query can produce."""
    reducer = _outer_key_reducer(tr, outer_node, sub, corr)
    if reducer is None:
        return
    ics = [exp.column(ic) for (_oc, ic) in corr]
    lhs = ics[0] if len(ics) == 1 else exp.Tuple(expressions=ics)
    in_pred = exp.In(this=lhs, query=reducer)
    cur = m.args.get("where")
    m.set("where", exp.Where(this=exp.and_(cur.this, in_pred) if cur is not None else in_pred))


def _fill_unmatched(tr, ds: Dataset, derived: Dataset, alias: str, matched: str, empty):
    """Give an unmatched outer row the aggregate's empty-group value instead of NULL."""
    fill = tr._scalar(empty)
    schema = derived._plan.available_schema()
    dtype = None
    if schema is not None:
        dtype = next((f.type for f in schema.arrow if f.name == alias), None)
    if dtype is not None:
        fill = fill.cast(dtype)
    value = when(col(matched).is_null()).then(fill).otherwise(col(alias))
    return ds.with_columns(**{alias: value}).drop(matched)


def _single_row_per_key(derived: Dataset, keys: list[str]) -> Dataset:
    """`derived`, raising when it runs if any key holds more than one row.

    The count is a window over the keys, so the check needs no second pass and no join; the
    raise happens in a batch callback that reads one column per batch, never a row loop.
    """
    counter = lit(1).count()
    counted = derived.with_columns(
        **{_ROWS_COLUMN: counter.over(partition_by=keys) if keys else counter.over()}
    )
    return counted.map_batches(_raise_on_multiple_rows).drop(_ROWS_COLUMN)


def _raise_on_multiple_rows(batch):
    """Batch callback for `_single_row_per_key`: pass the batch through or raise."""
    import pyarrow.compute as pc

    if batch.num_rows and (pc.max(batch.column(_ROWS_COLUMN)).as_py() or 0) > 1:
        raise ExecutionError(MULTIPLE_ROWS_MESSAGE)
    return batch


def equality_join(tr, ds: Dataset, pred) -> Dataset | None:
    """`column = (SELECT agg(...) FROM t)` as an equi-join onto its one row, or None.

    An uncorrelated scalar subquery is otherwise evaluated while the SQL is translated and
    inlined as a literal (`expressions.scalar._scalar_subquery`), which runs it as a query
    of its own. When it reads a relation the outer query reads too, that is the relation
    computed twice: TPC-H q15 aggregates `lineitem` into its `revenue` CTE, then keeps the
    supplier whose revenue equals `(SELECT max(total_revenue) FROM revenue)`, and the eager
    evaluation cost a full second scan and aggregate of `lineitem`. As one plan, the CTE is
    a repeated subtree `kyber.common_subplan` finds and `api.subplan_reuse` computes once.

    Taken only where the join means exactly what the comparison does: the subquery is an
    ungrouped aggregate, so it yields at most one row and cannot multiply the outer rows;
    a NULL or missing value matches nothing, as `x = NULL` keeps nothing; and both sides
    have the same type, so the join compares what `=` would. Without a relation shared with
    the outer query the literal stays, since then there is nothing to compute once and a
    literal filter is cheaper than a join.
    """
    if not isinstance(pred, exp.EQ):
        return None
    for outer, sub in ((pred.this, pred.expression), (pred.expression, pred.this)):
        if isinstance(outer, exp.Column) and isinstance(sub, exp.Subquery):
            break
    else:
        return None
    inner = sub.this
    if not _ungrouped_aggregate(inner):
        return None
    # A correlated subquery is `decorrelate_scalar_subqueries`' to plan. Detected the way that
    # path detects it: `_reject_correlated` assumes an unqualified column is local, and TPC-H
    # q2's `ps_supplycost = (SELECT min(ps_supplycost) ... WHERE p_partkey = ps_partkey)`
    # correlates through exactly such a column.
    corr, _local = _split_correlation(tr, inner)
    if corr:
        return None
    try:
        tr._reject_correlated(inner)
    except Exception:
        return None
    key = tr._scalar(outer)
    if not isinstance(key, Col):
        return None
    saved = tr._agg_map, tr._agg_n
    try:
        value = tr.statement(inner.copy())
    except Exception:  # anything this path cannot build, the literal path still can
        return None
    finally:
        tr._agg_map, tr._agg_n = saved
    if len(value.columns) != 1 or not {id(s) for s in value._sources} & {
        id(s) for s in ds._sources
    }:
        return None
    left, right = ds.schema, value.schema
    if key.name not in left.names or left.field(key.name).type != right.field(0).type:
        return None
    alias, _, _ = _next_names(tr, 0)
    value = value.rename({value.columns[0]: alias})
    joined = ds.join(value, left_on=key.name, right_on=alias, how="inner")
    # The key pair is equal on every joined row, so the join may already keep one of them.
    return joined.drop(alias) if alias in joined.columns else joined


def _ungrouped_aggregate(inner) -> bool:
    """Whether `inner` is a plain `SELECT agg(...) FROM ...`: one row at most, always."""
    if not isinstance(inner, exp.Select) or len(inner.expressions) != 1:
        return False
    if any(inner.args.get(k) for k in ("group", "limit", "offset", "distinct", "qualify")):
        return False
    item = inner.expressions[0]
    return item.find(exp.AggFunc) is not None and item.find(exp.Window) is None


#: Aggregates a window stands in for without a key being proven unique. An outer table the
#: subquery does not read joins its rows only through the correlation key (`window_unnested`
#: checks that), so it can drop a key's rows whole or repeat *every* one of them the same number
#: of times, and neither moves a minimum, a maximum or a mean. A sum or a count would be
#: multiplied by the repeat, so they keep the keyed join.
_WINDOWED = (exp.Min, exp.Max, exp.Avg)
_WINDOW_FUNC = {exp.Min: "min", exp.Max: "max", exp.Avg: "mean"}

_COMPARISONS = (exp.EQ, exp.NEQ, exp.LT, exp.LTE, exp.GT, exp.GTE)


def window_unnested(tr, ds: Dataset, node, residual):
    """The residual's one correlated `MIN`/`MAX`/`AVG` subquery as a window over `ds`, or None.

    TPC-H q2 keeps the parts whose supply cost equals ``(SELECT min(ps_supplycost) FROM
    partsupp, supplier, nation, region WHERE p_partkey = ps_partkey AND ...)``, whose tables and
    filters are the outer query's own. The keyed LEFT JOIN `_correlated` builds reads those four
    tables a second time; over the rows the outer query already joins,
    ``min(ps_supplycost) OVER (PARTITION BY p_partkey)`` is the same value, read once.

    The two agree only when the outer rows sharing a correlation key are the subquery's rows for
    that key, so everything here checks that, and any doubt returns None for the keyed join:

    - both read plain tables joined by commas, each base table named once, and the subquery's
      tables are among the outer's;
    - the subquery's conjuncts, with every column named by its base table, are exactly the
      outer conjuncts that read any of its tables; its correlation equalities are among them;
    - inside the subquery an outer column appears only in a ``col = col`` correlation, on a table
      the subquery does not read, so the outer tables it adds join only through the key;
    - the subquery selects one `MIN`, `MAX` or `AVG`, possibly inside arithmetic over literals
      (TPC-H q17's ``0.2 * avg(l_quantity)``), with no grouping, ordering or paging.

    An outer table the subquery does not read can then only drop a key's rows whole or repeat
    each of them equally, and neither moves an extreme or a mean. A key's partition always holds
    the row being compared, so the subquery's empty-set NULL cannot arise.

    Args:
        tr: The translator.
        ds: The outer relation, before its WHERE residual.
        node: The enclosing SELECT.
        residual: The WHERE conjuncts still to apply.

    Returns:
        ``(ds, residual)``: `ds` filtered by the other conjuncts with the window column added,
        and the comparison now reading that column; or None.
    """
    if node.args.get("group") or node.args.get("having"):
        return None
    conjuncts = _split_and(residual)
    holding = [c for c in conjuncts if c.find(exp.Subquery) is not None]
    if len(holding) != 1 or not isinstance(holding[0], _COMPARISONS):
        return None
    comparison = holding[0]
    sides = (comparison.this, comparison.expression)
    subs = [s for s in sides if isinstance(s, exp.Subquery)]
    if len(subs) != 1 or any(s.find(exp.Subquery) for s in sides if s is not subs[0]):
        return None
    sub = subs[0]
    shape_ok = _windowed_of(sub.this)
    outer_tables, inner_tables = _plain_tables(tr, node), _plain_tables(tr, sub.this)
    if shape_ok is None or outer_tables is None or inner_tables is None:
        return None
    inner_bases = set(inner_tables.values())
    if not inner_bases <= set(outer_tables.values()):
        return None
    inner_preds, keys = _subquery_conjuncts(tr, sub.this, inner_tables, outer_tables)
    if inner_preds is None or not keys:
        return None
    rest = [c for c in conjuncts if c is not comparison]
    matched: set[str] = set()
    for c in rest:
        canon = _canonical(tr, c, [outer_tables])
        if canon is None:
            return None
        if canon[1] & inner_bases:
            if canon[0] not in inner_preds:
                return None
            matched.add(canon[0])
    if matched != inner_preds:
        return None
    agg, item = shape_ok
    arg = agg.this
    names = {c.name for c in arg.find_all(exp.Column)} | set(keys)
    if any(n not in ds.columns or _owners(tr, outer_tables, n) != 1 for n in names):
        return None
    if arg.find(exp.Column) is None:
        return None
    value = tr._scalar(arg.transform(_unqualified))
    value = getattr(value, _WINDOW_FUNC[type(agg)])().over(partition_by=keys)
    if rest:
        ds, (kept,) = tr._hoist_udfs(ds, [_join_and(rest)])
        ds = ds.filter(tr._scalar(kept))
    alias, _, _ = _next_names(tr, 0)
    ds = ds.with_columns(**{alias: value})
    if item is agg:
        sub.replace(exp.column(alias))
    else:
        agg.replace(exp.column(alias))
        sub.replace(item)
    return ds, comparison


def _windowed_of(inner) -> tuple[exp.AggFunc, exp.Expression] | None:
    """``(the aggregate, the item holding it)`` for a plain one-item SELECT, else None.

    The item is one `MIN`, `MAX` or `AVG`, or arithmetic over literals around exactly one: every
    column it reads is the aggregate's, so replacing the aggregate by its window leaves an
    expression the outer row can evaluate.
    """
    if not isinstance(inner, exp.Select) or len(inner.expressions) != 1:
        return None
    clauses = ("group", "having", "order", "limit", "offset", "distinct", "qualify", "with")
    if any(inner.args.get(k) for k in clauses):
        return None
    item = inner.expressions[0]
    item = item.this if isinstance(item, exp.Alias) else item
    aggs = list(item.find_all(exp.AggFunc))
    if len(aggs) != 1 or not isinstance(aggs[0], _WINDOWED):
        return None
    agg = aggs[0]
    if agg.this.find(exp.AggFunc, exp.Window, exp.Subquery) or item.find(exp.Window, exp.Subquery):
        return None
    if any(c.find_ancestor(exp.AggFunc) is not agg for c in item.find_all(exp.Column)):
        return None
    where = inner.args.get("where")
    if where is not None and where.find(exp.Subquery) is not None:
        return None
    return agg, item


def _plain_tables(tr, select) -> dict[str, str] | None:
    """`{alias or name -> base table}` for a SELECT over comma-joined registered tables."""
    from_ = select.args.get("from") or select.args.get("from_")
    joins = select.args.get("joins") or []
    if from_ is None or any(j.args.get(k) for j in joins for k in ("on", "using", "kind", "side")):
        return None
    tables = {}
    for t in [from_.this, *(j.this for j in joins)]:
        if not isinstance(t, exp.Table) or t.name not in tr._registry:
            return None
        tables[t.alias or t.name] = t.name
    return tables if len(set(tables.values())) == len(tables) else None


def _owners(tr, tables: dict[str, str], name: str) -> int:
    """How many of `tables` hold a column called `name`."""
    return sum(name in tr._registry[base].columns for base in set(tables.values()))


def _table_of(tr, column, scopes) -> tuple[str, int] | None:
    """``(base table, scope index)`` a column reads, searching `scopes` innermost first."""
    for depth, tables in enumerate(scopes):
        if column.table:
            if column.table in tables:
                return tables[column.table], depth
            continue
        owners = [b for b in set(tables.values()) if column.name in tr._registry[b].columns]
        if len(owners) > 1:
            return None
        if owners:
            return owners[0], depth
    return None


def _canonical(tr, pred, scopes) -> tuple[str, frozenset[str], list] | None:
    """`pred` as SQL with each column named by its base table, the tables it reads, and the
    columns found only in an enclosing scope."""
    copy = pred.copy()
    tables, outer = set(), []
    for column in list(copy.find_all(exp.Column)):
        found = _table_of(tr, column, scopes)
        if found is None:
            return None
        base, depth = found
        tables.add(base)
        if depth:
            outer.append((column.name, base))
        column.replace(exp.column(column.name, table=base))
    text = copy.sql()
    if isinstance(copy, exp.EQ):
        text = " = ".join(sorted((copy.this.sql(), copy.expression.sql())))
    return text, frozenset(tables), outer


def _subquery_conjuncts(tr, inner, inner_tables, outer_tables):
    """The subquery's conjuncts in canonical form, and the outer columns it correlates on."""
    where = inner.args.get("where")
    preds, keys = set(), []
    inner_bases = set(inner_tables.values())
    for p in _split_and(where.this) if where is not None else []:
        canon = _canonical(tr, p, [inner_tables, outer_tables])
        if canon is None:
            return None, []
        text, _, outer = canon
        if outer:
            pair = isinstance(p, exp.EQ) and all(
                isinstance(s, exp.Column) for s in (p.this, p.expression)
            )
            if not pair or len(outer) != 1 or outer[0][1] in inner_bases:
                return None, []
            keys.append(outer[0][0])
        preds.add(text)
    return preds, keys


def _unqualified(node):
    """A column reference by its bare name, as the outer relation's columns are named."""
    return exp.column(node.name) if isinstance(node, exp.Column) else node
