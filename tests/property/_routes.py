"""One generated query description, run down every execution route (support module).

A route is a way of executing the same query: spelled as a `Dataset` chain or as SQL, planned
by the full optimizer or by none, run one-shot, staged adaptively, spilled to disk, or
distributed. Each is checked against DuckDB somewhere, but a route that disagrees with
*another route* on the same engine is a defect DuckDB tolerances can hide, so this module
holds the routes to each other: the same column names, exactly the same Arrow types, the same
multiset of rows, and, only where the query has an outermost ``ORDER BY``, the same sequence
of its key.

`Query` is plain data, so a counterexample Hypothesis shrinks can be stored verbatim as an
executable case. `SEEDS` plants one defect in each route's own code; a matrix that cannot
catch its seed is not testing that route (see ``test_prop_route_equivalence.py``).

The JIT is not a route here: nothing in the Python surface forces or forbids it, because the
engine compiles any supported expression and falls back per batch on its own. Its agreement
with the interpreter is held in Rust (``bc-codegen``'s ``force_scalar`` parity tests).
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import pyarrow as pa
from hypothesis import strategies as st

import batcher as bt
from batcher import col
from batcher.config import active_config, config_context

SCHEMA = pa.schema([("k", pa.int64()), ("i", pa.int64()), ("f", pa.float64()), ("s", pa.string())])
_ints = st.one_of(st.none(), st.sampled_from([-3, -1, 0, 1, 2, 7]))
_floats = st.one_of(st.none(), st.sampled_from([0.0, -0.0, 1.5, -1.5, 2.5, float("nan")]))
_strs = st.one_of(st.none(), st.sampled_from(["a", "b", "", "ab"]))


def table_of(columns: dict[str, list]) -> pa.Table:
    """The test table for stored column lists, in `SCHEMA`'s types."""
    return pa.table({f.name: pa.array(columns[f.name], f.type) for f in SCHEMA}, schema=SCHEMA)


@st.composite
def tables(draw: st.DrawFn) -> pa.Table:
    """A small table with NULLs, empties, duplicates, NaN and ``-0.0``."""
    n = draw(st.integers(min_value=0, max_value=30))
    values = {"k": st.one_of(st.none(), st.integers(0, 3)), "i": _ints, "f": _floats, "s": _strs}
    return table_of({c: draw(st.lists(v, min_size=n, max_size=n)) for c, v in values.items()})


_OPS = {">": "__gt__", ">=": "__ge__", "<": "__lt__", "<=": "__le__", "=": "__eq__", "!=": "__ne__"}
_AGGS = {"sum": "SUM", "count": "COUNT", "min": "MIN", "max": "MAX", "mean": "AVG"}
# The columns each shape outputs, which are the keys an ``ORDER BY`` over it may use.
_OUTPUTS = {
    "project": ("k", "x", "f", "s"),
    "distinct": ("k", "s"),
    "group_agg": ("k", "v"),
    "global_agg": ("v",),
}


def _sql_value(v: object) -> str:
    return f"'{v}'" if isinstance(v, str) else repr(v)


@dataclass(frozen=True)
class Query:
    """A query as data, rendered for each front end by `dataset` and `sql`.

    `where` is ``("none",)``, ``("cmp", column, op, value)``, ``("is_null", column)``,
    ``("not_null", column)``, ``("and",)`` or ``("self", column)`` (``c = c``, which is
    NULL rather than true on a NULL row). `order` is ``(key, descending)`` for an outermost
    ``ORDER BY ... NULLS LAST``, or ``None``.
    """

    where: tuple
    shape: str
    agg: str = ""
    column: str = ""
    order: tuple[str, bool] | None = None

    def _predicate(self) -> tuple[bt.Expr, str]:
        kind, *args = self.where
        if kind == "cmp":
            c, op, v = args
            return getattr(col(c), _OPS[op])(v), f"{c} {op} {_sql_value(v)}"
        if kind == "is_null":
            return col(args[0]).is_null(), f"{args[0]} IS NULL"
        if kind == "not_null":
            return col(args[0]).is_not_null(), f"{args[0]} IS NOT NULL"
        if kind == "self":
            return col(args[0]) == col(args[0]), f"{args[0]} = {args[0]}"
        return (col("k") >= 1) & (col("i") < 7), "k >= 1 AND i < 7"

    def dataset(self, ds: bt.Dataset) -> bt.Dataset:
        if self.where[0] != "none":
            ds = ds.filter(self._predicate()[0])
        if self.shape == "project":
            ds = ds.select("k", (col("i") * 2).alias("x"), "f", "s")
        elif self.shape == "distinct":
            ds = ds.select("k", "s").distinct()
        else:
            agg = getattr(col(self.column), self.agg)()
            grouped = ds.group_by("k") if self.shape == "group_agg" else ds
            ds = grouped.agg(v=agg)
        if self.order is not None:
            key, descending = self.order
            ds = ds.sort(key, descending=descending, nulls_first=False)
        return ds

    @property
    def sql(self) -> str:
        where = "" if self.where[0] == "none" else f" WHERE {self._predicate()[1]}"
        agg = f"{_AGGS.get(self.agg, '')}({self.column}) AS v"
        select, tail = {
            "project": ("k, i * 2 AS x, f, s", ""),
            "distinct": ("DISTINCT k, s", ""),
            "group_agg": (f"k, {agg}", " GROUP BY k"),
            "global_agg": (agg, ""),
        }[self.shape]
        if self.order is not None:
            key, descending = self.order
            tail += f" ORDER BY {key} {'DESC' if descending else 'ASC'} NULLS LAST"
        return f"SELECT {select} FROM t{where}{tail}"


_cmp = st.sampled_from(sorted(_OPS))
_predicates = st.one_of(
    st.just(("none",)),
    st.tuples(st.just("cmp"), st.just("i"), _cmp, st.sampled_from([-1, 0, 2])),
    st.tuples(st.just("cmp"), st.just("f"), _cmp, st.sampled_from([0.0, 1.5, -1.5])),
    st.tuples(
        st.just("cmp"), st.just("s"), st.sampled_from(["=", "!="]), st.sampled_from(["a", ""])
    ),
    st.tuples(st.sampled_from(["is_null", "not_null", "self"]), st.sampled_from(["i", "s"])),
    st.just(("and",)),
)


@st.composite
def queries(draw: st.DrawFn) -> Query:
    """A random `Query` over `SCHEMA`."""
    where, shape = draw(_predicates), draw(st.sampled_from(sorted(_OUTPUTS)))
    agg = column = ""
    if shape in ("group_agg", "global_agg"):
        agg = draw(st.sampled_from(sorted(_AGGS)))
        column = draw(st.sampled_from(["i", "f", "s"] if agg == "count" else ["i", "f"]))
    order = draw(st.none() | st.tuples(st.sampled_from(_OUTPUTS[shape]), st.booleans()))
    return Query(where, shape, agg, column, order)


def _unoptimized(table: pa.Table, query: Query) -> pa.Table:
    """The plan executed with no optimizer rule at all, typed by the engine's declared schema."""
    from batcher.core import execute_local
    from batcher.io.source import read_source
    from batcher.kyber.optimizer import Optimizer

    ds = query.dataset(bt.from_arrow(table))
    opt = Optimizer(sources=list(ds._sources), rules=[]).optimize(ds._plan)
    batches = execute_local(opt, [read_source(s, None, None) for s in ds._sources])
    return pa.Table.from_batches(batches, schema=batches[0].schema if batches else ds.schema)


def _collect(**options) -> Callable[[pa.Table, Query], pa.Table]:
    return lambda table, query: query.dataset(bt.from_arrow(table)).collect(**options)


#: Every route, keyed by name. The first is the baseline the others are held to.
ROUTES: dict[str, Callable[[pa.Table, Query], pa.Table]] = {
    "dataset": _collect(distributed=False, adaptive=False),
    "sql": lambda table, query: bt.sql(query.sql, t=bt.from_arrow(table)).collect(
        distributed=False, adaptive=False
    ),
    "unoptimized": _unoptimized,
    "adaptive": _collect(distributed=False, adaptive=True),
    "spill": _collect(distributed=False, spill=True),
}
DISTRIBUTED = _collect(distributed=True, num_workers=2)


def _coerce(v: object) -> object:
    if isinstance(v, float):
        if math.isnan(v):
            return "<nan>"
        return round(v, 9) + 0.0  # `+ 0.0` folds -0.0 onto 0.0: equal under SQL `=`
    return v


def _rowset(table: pa.Table) -> list[tuple]:
    rows = [tuple(_coerce(v) for v in r.values()) for r in table.to_pylist()]
    return sorted(rows, key=lambda t: tuple((v is None, str(type(v)), str(v)) for v in t))


def _difference(query: Query, base: pa.Table, other: pa.Table) -> str | None:
    if other.schema.names != base.schema.names or other.schema.types != base.schema.types:
        return f"schema {other.schema} vs {base.schema}"
    if _rowset(other) != _rowset(base):
        return f"rows {_rowset(other)} vs {_rowset(base)}"
    if query.order is not None:
        key = query.order[0]
        seq = [_coerce(v) for v in other.column(key).to_pylist()]
        want = [_coerce(v) for v in base.column(key).to_pylist()]
        if seq != want:
            return f"{key} in order {seq} vs {want}"
    return None


def _run(route: Callable, table: pa.Table, query: Query) -> pa.Table | BaseException:
    try:
        return route(table, query)
    except Exception as e:  # compared below: every route must fail the same way
        return e


def diverging(table: pa.Table, query: Query, routes: dict[str, Callable]) -> dict[str, str]:
    """Each route whose result differs from the first route's, with how it differs."""
    (base_name, base_route), *rest = routes.items()
    base = _run(base_route, table, query)
    out: dict[str, str] = {}
    for name, route in rest:
        got = _run(route, table, query)
        if isinstance(base, BaseException) or isinstance(got, BaseException):
            if type(got) is not type(base):
                out[name] = f"{got!r} where {base_name} gave {base!r}"[:500]
            continue
        if (diff := _difference(query, base, got)) is not None:
            out[name] = diff[:500]
    return out


@contextlib.contextmanager
def _patched(owner: object, name: str, wrap: Callable[[Callable], Callable]) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, wrap(original))
    try:
        yield
    finally:
        setattr(owner, name, original)


@contextlib.contextmanager
def _seed_sql() -> Iterator[None]:
    """The SQL parser truncates a float literal: ``f > 1.5`` reads as ``f > 1``."""
    from batcher._sql.parser.expressions import scalar

    def wrap(literal):
        def truncated(node):
            if not node.is_string and "." in node.this:
                return bt.lit(int(float(node.this)))
            return literal(node)

        return truncated

    with _patched(scalar, "_literal", wrap):
        yield


@contextlib.contextmanager
def _seed_optimizer() -> Iterator[None]:
    """`x = x` folds to TRUE without its non-null guard, so a NULL row survives the filter.

    The real rule (`kyber/rules/exprs/comparisons.py`) folds only a non-nullable operand,
    because ``NULL = NULL`` is NULL. Every route except ``unoptimized`` runs the rule, so the
    seeded difference surfaces there. The plan cache is off, or a plan memoized before the
    seed would answer for it.
    """
    from batcher.kyber.registry import DEFAULT_REGISTRY
    from batcher.plan.expr_ir import Lit
    from batcher.plan.expr_ir.core import Binary
    from batcher.plan.expr_rewrite import expr_key

    def fold(expr, _schema):
        same = isinstance(expr, Binary) and expr_key(expr.left) == expr_key(expr.right)
        return Lit(True) if same and expr.op == "eq" else expr

    rule = next(r for r in DEFAULT_REGISTRY.rules() if r.name == "self_comparison_eq_to_true")
    original = rule.expr_schema_fn
    cfg = active_config()
    no_cache = cfg.replace(optimizer=dataclasses.replace(cfg.optimizer, plan_cache_entries=0))
    object.__setattr__(rule, "expr_schema_fn", fold)  # a frozen dataclass, restored below
    try:
        with config_context(no_cache):
            yield
    finally:
        object.__setattr__(rule, "expr_schema_fn", original)


@contextlib.contextmanager
def _seed_adaptive() -> Iterator[None]:
    """An adaptive stage that produced no rows types every column null.

    This is the defect `api/adaptive/staging.py::_table` records fixing: an empty stage was
    built as ``pa.table({c: [] ...})``, so the adaptive route returned null-typed columns
    where the one-shot route returned ``int64``.
    """
    from batcher.api.adaptive import staging

    def wrap(as_table):
        def null_typed(result, node):
            table = as_table(result, node)
            if table.num_rows:
                return table
            return pa.table({n: pa.array([], pa.null()) for n in table.column_names})

        return null_typed

    with _patched(staging, "_as_table", wrap):
        yield


@contextlib.contextmanager
def _seed_spill() -> Iterator[None]:
    """The spilled aggregate loses its last output row, as if its last bucket never flushed."""
    from batcher.dist.spill import aggregate

    def wrap(execute):
        def short(*args, **kwargs):
            table = execute(*args, **kwargs)
            return table.slice(0, max(table.num_rows - 1, 0))

        return short

    with _patched(aggregate, "execute_spilling_aggregate", wrap):
        yield


@contextlib.contextmanager
def seed_distributed() -> Iterator[None]:
    """The driver's gather of the distributed result loses its last row.

    Planted on the driver because a patch in this process never reaches a Ray worker.
    """
    from batcher import dist

    def wrap(execute):
        def short(*args, **kwargs):
            table = execute(*args, **kwargs)
            return table.slice(0, max(table.num_rows - 1, 0))

        return short

    with _patched(dist, "execute_distributed", wrap):
        yield


#: One planted defect per local route, each in that route's own code, keyed by its route.
SEEDS: dict[str, Callable[[], contextlib.AbstractContextManager]] = {
    "sql": _seed_sql,
    "unoptimized": _seed_optimizer,
    "adaptive": _seed_adaptive,
    "spill": _seed_spill,
}
