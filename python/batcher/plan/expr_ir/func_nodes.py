"""IR node classes built by the accessor namespaces (`.str`/`.dt`/`.list`/…).

These are the `Expr` subclasses the namespace accessors in `namespaces.py`
construct (one per function family). They are split out from `namespaces.py` so
that file holds only the accessor logic and dispatch tables; the edge points one
way (`namespaces` → `func_nodes` → `core`). The `Expr` base never references them.

Each node is a declarative `IRNode`: it sets a wire ``tag`` and annotates its
fields with the `child`/`scalar`/`literal` factories, and the generic
`IRNode.to_ir` assembles the JSON. See `node_base` for the mechanism.
"""

from __future__ import annotations

from batcher._internal.errors import PlanError
from batcher.plan.expr_ir.core import Expr
from batcher.plan.expr_ir.fn_names import (
    DATE_FNS,
    GEO_FNS,
    KEYED_STR_FNS,
    LIST_FNS,
    MAKE_TEMPORAL_FNS,
    SPATIAL_FNS,
    STR_FNS,
    ListBinaryFn,
    ListSetFn,
    ListZipFn,
    MapFn,
)
from batcher.plan.expr_ir.node_base import (
    IRNode,
    child,
    children,
    expr_node,
    literal,
    scalar,
)
from batcher.plan.ir_tags import ExprTag


def _require_plan_time_literal(node: IRNode, **args: object) -> None:
    """Reject an `Expr` where a plan-time constant is required, naming what to do.

    These slots are lowered into the JSON IR as *values*, so an expression in one cannot
    be evaluated — but nothing checked, and the failure surfaced far from the call. A
    column passed to `.str.jaccard` reached `json.dumps` and raised
    ``TypeError: Object of type Col is not JSON serializable``, naming neither the
    function nor the argument; the `.map`/`.list` literal slots raised a bare
    ``TypeError: unsupported literal type: Col`` at plan-build time, equally far away.

    Both are internal errors escaping to a user who wrote an ordinary expression. Checked
    here, at construction, the message names the method, the argument and the constraint —
    and it is a `PlanError`, which is what the rest of the API raises.
    """
    # Prefer the function the user actually called (`jaccard`) over the node class
    # (`StrFunc`) — the class name is an implementation detail they never typed.
    called = getattr(node, "fn", None) or type(node).__name__
    for name, value in args.items():
        if isinstance(value, Expr):
            raise PlanError(
                f"{called}(): {name!r} must be a plain Python value known when the plan "
                f"is built, not an expression (got {value!r}). This argument is lowered "
                "into the plan as a constant, so it cannot be computed per row."
            )


@expr_node
class StrFunc(IRNode):
    """A string function over a sub-expression. Built via the `.str` namespace."""

    tag = ExprTag.STR
    vocab = STR_FNS
    fn: str = scalar()
    input: Expr = child()
    pattern: str | None = scalar(omit_none=True, default=None)
    replacement: str | None = scalar(omit_none=True, default=None)
    start: int | None = scalar(omit_none=True, default=None)
    length: int | None = scalar(omit_none=True, default=None)

    def __post_init__(self) -> None:
        """Validate the family vocabulary, then the plan-time-constant slots."""
        super().__post_init__()
        _require_plan_time_literal(self, pattern=self.pattern, replacement=self.replacement)

    def __repr__(self) -> str:
        """Render the node, redacting an inline `pattern` key for the crypto functions.

        For `aes_encrypt`/`aes_decrypt`/`hmac_sha256` the ``pattern`` slot holds the key.
        A `repr` is the value that ends up in tracebacks, debugger frames, notebook cells,
        and log lines, so it is the most likely place for a key to escape; an *inline*
        literal is shown as ``'***'``. A key *reference* (``env:`` / ``file:`` / ``cmd:``) is
        not secret — it names where the key lives, not the key — so it is shown verbatim,
        which is what an operator needs to see. `to_ir()` is unaffected — the engine
        still receives the pattern as written. `dataclass` leaves an explicitly-declared
        ``__repr__`` in place, so this wins over the generated one.
        """
        from batcher.plan.functions.security import _is_key_ref  # cycle: functions -> expr_ir

        p = self.pattern
        is_secret = self.fn in KEYED_STR_FNS and p and not _is_key_ref(p)
        args = []
        if p is not None:
            args.append("'***'" if is_secret else repr(p))
        for extra in (self.replacement, self.start, self.length):
            if extra is not None:
                args.append(repr(extra))
        return f"{self.input!r}.str.{self.fn}({', '.join(args)})"


@expr_node
class StrFuncDyn(IRNode):
    """A string function whose parameters are computed per row rather than fixed.

    `StrFunc` carries ``pattern``/``replacement``/``start``/``length`` as plan-time
    constants, which is what the engine's string kernels are written against. SQL does not
    require them to be constant — ``replace(s, old_col, new_col)``,
    ``substr(s, from_col, len_col)`` and ``s LIKE pattern_col`` are ordinary — so this node
    carries each as a sub-expression instead. The engine groups rows by their distinct
    parameter tuple and calls the *same* kernel per group, so there is one definition of
    each function's semantics rather than two that can drift.

    Built by the SQL front-end; the `.str` namespace keeps the constant-argument spelling,
    which is what a DataFrame author writes.
    """

    tag = ExprTag.STR_DYN
    vocab = STR_FNS
    fn: str = scalar()
    input: Expr = child()
    pattern: Expr | None = child(omit_none=True, default=None)
    replacement: Expr | None = child(omit_none=True, default=None)
    start: Expr | None = child(omit_none=True, default=None)
    length: Expr | None = child(omit_none=True, default=None)

    def __repr__(self) -> str:
        """Render the node the way `StrFunc` does, with the parameters as expressions."""
        params = (self.pattern, self.replacement, self.start, self.length)
        # `if a` would call `Expr.__bool__`, which refuses by design.
        args = [repr(a) for a in params if a is not None]
        return f"{self.input!r}.str.{self.fn}({', '.join(args)})"


@expr_node
class GeoFunc(IRNode):
    """A geospatial function over an argument list. Built by `plan.functions.geo`.

    One node for the whole `ST_*` surface rather than one per shape, because at the wire
    level every geospatial function *is* the same shape — a name and an ordered argument
    list — and the arities run from one to seven. The engine checks the count against
    `bc_expr::GeoFunc::arity`, which is the only place that knows it; the Python
    constructors each build a fixed list, so a mismatch cannot be written by a user.

    Geometry arguments and geometry results travel as WKB in a Binary column, which is
    what lets a geometry column move through every operator, spill path and shuffle the
    engine already has without a new physical type.
    """

    tag = ExprTag.GEO
    vocab = GEO_FNS
    fn: str = scalar()
    args: list[Expr] = children()

    def __repr__(self) -> str:
        """Render as the call the user wrote: ``st_area(col('g'))``."""
        return f"{self.fn}({', '.join(repr(a) for a in self.args)})"


@expr_node
class SpatialFunc(IRNode):
    """A rigid-body function over an argument list. Built by `plan.functions.spatial`.

    Shaped like `GeoFunc` and for the same reason: at the wire level the whole family
    is a name and an ordered argument list, and the arities run from three to ten. The
    engine checks the count against `bc_expr::SpatialFunc::arity`; the Python
    constructors each build a fixed list, so a user cannot write a mismatch.

    Every argument and every result is a plain number, so unlike a geometry this node
    introduces no new physical type at all. A coordinate-frame transform is an ordinary
    `Float64` projection, which is what lets it be pushed down, spilled and shuffled
    like any other arithmetic.
    """

    tag = ExprTag.SPATIAL
    vocab = SPATIAL_FNS
    fn: str = scalar()
    args: list[Expr] = children()

    def __repr__(self) -> str:
        """Render as the call the user wrote: ``quat_to_yaw(col('qx'), ...)``."""
        return f"{self.fn}({', '.join(repr(a) for a in self.args)})"


@expr_node
class DateFunc(IRNode):
    """A date/time field extraction. Built via the `.dt` namespace."""

    tag = ExprTag.DATE
    vocab = DATE_FNS
    fn: str = scalar()
    input: Expr = child()


@expr_node
class MakeTemporal(IRNode):
    """Build a Date/Timestamp from integer parts or an epoch count.

    The inverse direction of `DateFunc`. One node covers both shapes because they
    share their whole contract: every argument is coerced to Int64, a null in any
    argument nulls the row, and a value that names no real instant (month 13,
    February 30, an epoch count that overflows) yields null rather than raising.
    """

    tag = ExprTag.MAKE_TEMPORAL
    vocab = MAKE_TEMPORAL_FNS
    fn: str = scalar()
    args: list[Expr] = children()


@expr_node
class DateTrunc(IRNode):
    """`date_trunc(unit, ts)` — truncate to the start of a unit. → Timestamp.

    `preserve_type` keeps a Date input a Date; `keep_time` truncates only the calendar
    part and keeps the time of day. Both are omitted from the wire when off, so the
    default shape is DuckDB's `date_trunc` byte for byte."""

    tag = ExprTag.DATE_TRUNC
    input: Expr = child()
    unit: str = scalar()
    preserve_type: bool = scalar(omit_falsy=True, default=False)
    keep_time: bool = scalar(omit_falsy=True, default=False)


@expr_node
class ListBinary(IRNode):
    """A pairwise reduction over two List columns (`dot`/`cosine_similarity`/
    `l2_distance`). Built via the `.list` namespace. → Float64."""

    tag = ExprTag.LIST_BINARY
    vocab = frozenset(ListBinaryFn)
    fn: str = scalar()
    left: Expr = child()
    right: Expr = child()


@expr_node
class ListSet(IRNode):
    """A set op between two List columns (`array_intersect`/`array_except`) — the
    distinct left elements present in / absent from the right list. Built via
    ``.list.intersect`` / ``.list.difference``. → List."""

    tag = ExprTag.LIST_SET
    vocab = frozenset(ListSetFn)
    fn: str = scalar()
    left: Expr = child()
    right: Expr = child()


@expr_node
class ListZip(IRNode):
    """Element-wise arithmetic between two equal-length numeric List columns
    (`list_add`/`list_subtract`/`list_multiply`) — the embedding-math primitive. Built
    via ``.list.add`` / ``.list.subtract`` / ``.list.multiply``. → List<Float64>."""

    tag = ExprTag.LIST_ZIP
    vocab = frozenset(ListZipFn)
    fn: str = scalar()
    left: Expr = child()
    right: Expr = child()


#: The names a list lambda body binds itself: the element (`bt.element()`) and its 0-based
#: position in its list (`bt.element_index()`). Must match `eval/list_ops/list_hof.rs`.
ELEMENT_COL = "element"
ELEMENT_INDEX_COL = "element_index"
LAMBDA_BOUND = frozenset({ELEMENT_COL, ELEMENT_INDEX_COL})


@expr_node
class ListTransform(IRNode):
    """`list.transform(func)` — apply the element sub-expression `func` to every list
    element, preserving lengths. → List.

    `func` is a lambda body: ``element()`` and ``element_index()`` are bound by the node,
    and every other column it reads is a *capture* -- ``captures[i]`` is evaluated over
    the enclosing row and bound inside the body as ``capture_names[i]``. The captures are
    ordinary children, so a rewrite of the enclosing projection reaches them; the body
    itself is scoped and rewrites stop at it."""

    tag = ExprTag.LIST_TRANSFORM
    input: Expr = child()
    func: Expr = child()
    captures: tuple[Expr, ...] = children(omit_falsy=True, default=())
    capture_names: tuple[str, ...] = scalar(omit_falsy=True, default=())


@expr_node
class ListFilter(IRNode):
    """`list.filter(pred)` — keep elements where the boolean element predicate `pred`
    is true. → List. Scoped exactly as `ListTransform`'s body is."""

    tag = ExprTag.LIST_FILTER
    input: Expr = child()
    pred: Expr = child()
    captures: tuple[Expr, ...] = children(omit_falsy=True, default=())
    capture_names: tuple[str, ...] = scalar(omit_falsy=True, default=())


@expr_node
class ListZipStruct(IRNode):
    """`list.zip(other, pad=)` — pair two lists element by element into
    ``List<Struct<left, right>>``. Unequal lengths raise unless `pad`. → List."""

    tag = ExprTag.LIST_ZIP_STRUCT
    left: Expr = child()
    right: Expr = child()
    pad: bool = scalar(omit_falsy=True, default=False)


@expr_node
class StructUpdate(IRNode):
    """Edit a struct's fields: drop `drop`, rename each ``(old, new)`` in `rename`, then
    set ``names[i]`` to ``values[i]`` (replacing in place, else appending). The input's
    null mask and untouched fields, metadata included, are kept. → Struct."""

    tag = ExprTag.STRUCT_UPDATE
    input: Expr = child()
    names: tuple[str, ...] = scalar(omit_falsy=True, default=())
    values: tuple[Expr, ...] = children(omit_falsy=True, default=())
    drop: tuple[str, ...] = scalar(omit_falsy=True, default=())
    rename: tuple[tuple[str, str], ...] = scalar(omit_falsy=True, default=())


@expr_node
class JsonDoc(IRNode):
    """A whole-document JSON function: `decode`/`decode_strict` text into the type `dtype`
    (the nested wire form of `plan.types.dtype_to_wire`), `encode` a value as JSON text,
    or `merge_patch` the document with the RFC 7386 patch in `other`."""

    tag = ExprTag.JSON_DOC
    vocab = frozenset({"decode", "decode_strict", "encode", "merge_patch"})
    fn: str = scalar()
    input: Expr = child()
    other: Expr | None = child(omit_none=True, default=None)
    dtype: str | tuple | None = scalar(omit_none=True, default=None)


@expr_node
class Strftime(IRNode):
    """`strftime(ts, format)` — format a Date/Timestamp with a chrono/strftime
    format string (e.g. ``%Y-%m-%d``). → Utf8."""

    tag = ExprTag.STRFTIME
    input: Expr = child()
    format: str = scalar()


@expr_node
class Strptime(IRNode):
    """`strptime(s, format)` — parse a string column into a Timestamp using a
    chrono/strftime format (e.g. ``%Y-%m-%d %H:%M:%S``). Values that do not match
    become NULL (DuckDB ``try_strptime``), or raise when ``strict`` (DuckDB ``strptime``,
    Polars ``strict=True``). → Timestamp(us). ``strict`` is left out of the IR when false,
    so a non-strict parse serializes exactly as it did before the field existed.

    ``format`` is one string or a list tried in order (DuckDB ``strptime(s, [f1, f2])``);
    a single format serializes as the plain string it always was."""

    tag = ExprTag.STRPTIME
    input: Expr = child()
    format: str | list[str] = scalar()
    strict: bool = scalar(omit_falsy=True, default=False)


@expr_node
class ConvertTimezone(IRNode):
    """`convert_timezone(from_tz, to_tz, ts)` — the naive wall clock in `to_tz` of each
    instant. A naive input is a wall clock in `from_tz`; a tz-aware one is read as the
    instant it is. `ambiguous`/`nonexistent` resolve a DST overlap/gap; ``None`` (omitted
    from the IR) is the engine's default, null."""

    tag = ExprTag.CONVERT_TIMEZONE
    input: Expr = child()
    from_tz: str = scalar()
    to_tz: str = scalar()
    ambiguous: str | None = scalar(omit_none=True, default=None)
    nonexistent: str | None = scalar(omit_none=True, default=None)


@expr_node
class ReplaceTimezone(IRNode):
    """`replace_timezone(tz, ts)` — keep each wall clock and label it with `tz` (choosing a
    new instant), or strip the zone when `tz` is ``None``. → `timestamp[us, tz]`."""

    tag = ExprTag.REPLACE_TIMEZONE
    input: Expr = child()
    tz: str | None = scalar(omit_none=True, default=None)
    ambiguous: str | None = scalar(omit_none=True, default=None)
    nonexistent: str | None = scalar(omit_none=True, default=None)


@expr_node
class BusinessDay(IRNode):
    """A business-day calendar op: ``add`` (`other` = per-row day count), ``count``
    (`other` = end date, half-open) or ``is``. `holidays` are days since the epoch and
    `weekmask` seven Monday-first flags; both are omitted from the IR at their defaults
    (no holidays, Monday to Friday)."""

    tag = ExprTag.BUSINESS_DAY
    vocab = frozenset({"add", "count", "is"})
    fn: str = scalar()
    input: Expr = child()
    other: Expr | None = child(omit_none=True, default=None)
    holidays: list[int] = scalar(omit_falsy=True, default=())
    weekmask: list[bool] | None = scalar(omit_none=True, default=None)
    roll: str | None = scalar(omit_none=True, default=None)


@expr_node
class DateOffset(IRNode):
    """`offset_by` — shift a Date/Timestamp by `months` (calendar), `days`, and
    `micros` (exact). Built via ``.dt.offset_by``. Type-preserving.

    Zero components are omitted from the IR (serde defaults them) to keep it compact.
    """

    tag = ExprTag.DATE_OFFSET
    input: Expr = child()
    months: int = scalar(omit_falsy=True)
    days: int = scalar(omit_falsy=True)
    micros: int = scalar(omit_falsy=True)


@expr_node
class WindowStart(IRNode):
    """`window_start(ts, width, origin)` — the start of the fixed-width tumbling
    window containing each instant. Built via `window(col, duration)`. → Timestamp."""

    tag = ExprTag.WINDOW_START
    input: Expr = child()
    width_micros: int = scalar()
    origin_micros: int = scalar(omit_falsy=True, default=0)


@expr_node
class WindowBuckets(IRNode):
    """`window_buckets(ts, width, slide)` — the starts of every sliding window that
    contains each instant, as a `List<Timestamp>`. Built via `window(col, duration,
    slide)`; fan out with `unnest` then group-by the start."""

    tag = ExprTag.WINDOW_BUCKETS
    input: Expr = child()
    width_micros: int = scalar()
    slide_micros: int = scalar()


@expr_node
class ListFunc(IRNode):
    """A per-row scalar reduction over a List column. Built via the `.list`
    namespace. `len`/`n_unique` → Int64; `sum`/`min`/`max`/`mean` → Float64."""

    tag = ExprTag.LIST
    vocab = LIST_FNS
    fn: str = scalar()
    input: Expr = child()


@expr_node
class ListGet(IRNode):
    """`list[index]` — the element at `index` of each row's list (null where the
    row is null or the index is out of range). Negative indices count from the end.
    Type-preserving."""

    tag = ExprTag.LIST_GET
    input: Expr = child()
    index: int = scalar()


@expr_node
class ListGetDyn(IRNode):
    """`list[index]` with the index computed **per row** rather than fixed at plan time.

    `ListGet` takes a plan-time index, which is what the `.list.get` accessor is typed
    for. SQL does not require one — ``a[i]`` and ``list_extract(a, i)`` over an index
    *column* are ordinary — and the constant node cannot carry it. Same addressing rule
    as `ListGet`: 0-based, negatives count from the end, out of range is null, and a null
    index yields a null element.
    """

    tag = ExprTag.LIST_GET_DYN
    input: Expr = child()
    index: Expr = child()


@expr_node
class ListSimhash(IRNode):
    """A random-hyperplane (SimHash) signature of an embedding → `List<Int64>` of
    `num_bits` bits. The fraction of positions two signatures agree on estimates the
    cosine similarity of the originals. Null/empty list → null."""

    tag = ExprTag.LIST_SIMHASH
    input: Expr = child()
    num_bits: int = scalar()
    seed: int = scalar(omit_falsy=True, default=0)


@expr_node
class ListContains(IRNode):
    """`list.contains(value)` — true where any element equals the literal. → Bool."""

    tag = ExprTag.LIST_CONTAINS
    input: Expr = child()
    value: int | float | bool | str = literal()

    def __post_init__(self) -> None:
        """Reject an expression in the literal slot."""
        super().__post_init__()
        _require_plan_time_literal(self, value=self.value)


@expr_node
class ListPosition(IRNode):
    """`list.position(value)` — the 1-based index of the first element equal to the
    literal, 0 if absent (DuckDB `list_position`). → Int64."""

    tag = ExprTag.LIST_POSITION
    input: Expr = child()
    value: int | float | bool | str = literal()

    def __post_init__(self) -> None:
        """Reject an expression in the literal slot."""
        super().__post_init__()
        _require_plan_time_literal(self, value=self.value)


@expr_node
class ListSlice(IRNode):
    """`list.slice(offset, length)` — the 0-based sub-range of each row's list."""

    tag = ExprTag.LIST_SLICE
    input: Expr = child()
    offset: int = scalar()
    length: int | None = scalar(omit_none=True, default=None)


@expr_node
class StructField(IRNode):
    """`struct.field` — a named field of a Struct column (type-preserving;
    null where the struct row is null)."""

    tag = ExprTag.STRUCT_FIELD
    input: Expr = child()
    field: str = scalar()


@expr_node
class MapFunc(IRNode):
    """A Map-column accessor (``map_keys``/``map_values``/``element_at``) built via
    the ``.map`` namespace. `element_at` carries a literal lookup ``key``."""

    tag = ExprTag.MAP
    vocab = frozenset(MapFn)
    fn: str = scalar()
    input: Expr = child()
    key: object | None = literal(omit_none=True, default=None)

    def __post_init__(self) -> None:
        """Validate the family vocabulary, then the plan-time-constant key."""
        super().__post_init__()
        _require_plan_time_literal(self, key=self.key)
