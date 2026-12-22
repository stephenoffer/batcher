"""`LogicalPlan` — the base class for declarative plan nodes.

Immutable node tree. Each fluent `Dataset` operation returns a new `LogicalPlan`
wrapping the previous one. Validation (column references resolve against the
input's available columns) happens at build time so mistakes fail fast, before
the optimizer or engine ever runs. Logical plans lower to the relational IR JSON
via `to_ir()`; types of derived columns are resolved by the engine.
"""

from __future__ import annotations

import functools
import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar

from batcher._internal.errors import ColumnNotFoundError, PlanError
from batcher._internal.errors import suggestion as _suggestion
from batcher.plan.expr_ir import Col, Expr
from batcher.plan.expr_ir import referenced_columns as _referenced_columns
from batcher.plan.types import infer_type, widen

if TYPE_CHECKING:
    from batcher.plan.schema import SchemaRef

__all__ = [
    "LogicalPlan",
    "SortKeySpec",
    "content_memo_key",
    "memoize_by_content",
    "validate_dedup_keys",
    "validate_key_domains",
]

# Sentinel distinguishing "not yet cached" from a cached `None` (an `available_schema`
# that legitimately returns "unknown").
_UNSET: Any = object()

# Instance-`__dict__` slot for `available_column_set`, named like the `_memoize_noarg`
# slots (`_c_to_ir`, `_c_available_columns`) it sits beside.
_COLUMN_SET_SLOT = "_c_available_column_set"


def _memoize_noarg(fn, slot: str):
    """Wrap a no-argument pure method so its result is cached per node instance.

    Plan nodes are immutable, so `to_ir`/`available_schema`/`available_columns` are pure
    functions of the node — but the optimizer calls them repeatedly (canonical keys,
    fixpoint change detection, type inference, reference validation) and each recurses over
    the whole subtree. Caching in the instance `__dict__` (present because the `LogicalPlan`
    base sets no `__slots__`, even though frozen subclasses do) collapses that to one
    computation per node. Writing to `__dict__` bypasses the frozen `__setattr__`; the
    cached value is treated as read-only (verified across all call sites: nothing mutates a
    `to_ir()` dict, a `SchemaRef`, or an `available_columns()` list in place).
    """

    @functools.wraps(fn)
    def wrapper(self):
        cache = self.__dict__
        val = cache.get(slot, _UNSET)
        if val is not _UNSET:
            return val
        val = fn(self)
        cache[slot] = val
        return val

    wrapper._memoized = True  # type: ignore[attr-defined]
    return wrapper


_T = TypeVar("_T")

# Bounded, content-keyed memo for pure analyses of a plan that live *outside* the node
# classes. See `memoize_by_content`. 1,024 entries is two orders of magnitude past the
# distinct plans a session re-issues, and each value is a small set of column names.
_CONTENT_MEMO: OrderedDict[tuple[str, str], Any] = OrderedDict()
_CONTENT_MEMO_MAX = 1024
_CONTENT_MEMO_LOCK = threading.Lock()


def memoize_by_content(plan: LogicalPlan, name: str, compute: Callable[[LogicalPlan], _T]) -> _T:
    """`compute(plan)`, cached under the plan's content fingerprint rather than its identity.

    The per-node `_memoize_noarg` cache dies with the node, and a re-issued query rebuilds
    every node: `Session.sql` re-parses the text on each call, so the plan a warm `collect`
    hands the conductor is a new tree with an old `content_key`. Pure analyses the conductor
    runs on every execution (which columns need statistics, which need a distinct count)
    therefore re-walked the whole tree each time. Keying on `content_key` — which the plan
    cache computes anyway — makes the second run a dict lookup.

    `compute` must be a pure function of the plan's content, and its result is shared across
    callers, so return an immutable value (a `frozenset`, a tuple). A plan that can only be
    keyed by identity (an opaque UDF node) is computed every time instead: its key would be
    its address, which CPython hands to the next object once this one is freed, and this memo
    holds no reference to stop that -- so a later plan with a *different* function inherits
    the answer (`content_memo_key`).

    Args:
        plan: The plan to analyze.
        name: A name for the analysis, unique across callers, so two analyses of one plan
            never share an entry.
        compute: The analysis.

    Returns:
        What `compute(plan)` returned the first time this content was analyzed.
    """
    content = content_memo_key(plan)
    if content is None:
        return compute(plan)
    key = (name, content)
    with _CONTENT_MEMO_LOCK:
        hit = _CONTENT_MEMO.get(key, _UNSET)
        if hit is not _UNSET:
            _CONTENT_MEMO.move_to_end(key)
            return hit
    value = compute(plan)
    with _CONTENT_MEMO_LOCK:
        _CONTENT_MEMO[key] = value
        while len(_CONTENT_MEMO) > _CONTENT_MEMO_MAX:
            _CONTENT_MEMO.popitem(last=False)
    return value


def _reject_duplicate_aliases(aliases: list[str], *, what: str) -> None:
    """Raise `PlanError` if `aliases` names a column more than once.

    A relation's output column names must be unique: a duplicate silently collapses
    when the result is materialized to a name-keyed structure (``to_pydict``), losing
    one of the columns. Rejecting at build time (as Polars does) turns that silent data
    loss into an actionable error. `what` labels the site (e.g. ``"select"``).
    """
    # The common answer — no duplicates — is one C-level `set` build and a length
    # comparison. This runs on every projection, aggregate, and join a plan builds, so
    # the interpreted loop that used to decide it cost a Python iteration per output
    # column of every relation, to conclude "nothing wrong" every time.
    if len(set(aliases)) == len(aliases):
        return
    # A duplicate does exist: name them, in first-seen order, for the message. Membership
    # is tested against a set rather than the growing `dups` list, so reporting stays
    # linear even when a projection repeats one name across thousands of columns.
    seen: set[str] = set()
    dups: list[str] = []
    dup_set: set[str] = set()
    for name in aliases:
        if name in seen:
            if name not in dup_set:
                dup_set.add(name)
                dups.append(name)
        else:
            seen.add(name)
    if dups:
        raise PlanError(
            f"{what} would produce duplicate output column(s) {dups}; each output column "
            "needs a distinct name — rename one with .alias('...') or a keyword"
        )


def available_column_set(plan: LogicalPlan) -> set[str]:
    """`plan.available_columns()` as a set, memoized on the node.

    Every node validates its expressions against the *set* of its input's output columns,
    so building an N-node plan built N sets — each one a fresh O(width) pass over a list
    that is itself memoized. Caching the set beside the list makes a deep plan over a wide
    relation linear in its size rather than in size times width. Read-only by contract,
    like the other memos on `LogicalPlan` (the callers only test membership and subset).

    Args:
        plan: The node whose output column names are wanted.

    Returns:
        The node's output column names.
    """
    cache = plan.__dict__
    columns = cache.get(_COLUMN_SET_SLOT)
    if columns is None:
        columns = _ColumnSet(plan.available_columns())
        columns.source = plan
        cache[_COLUMN_SET_SLOT] = columns
    return columns


class _ColumnSet(set):
    """A node's output column set that remembers the node, for the unknown-column hint."""

    __slots__ = ("source",)


def _undeclared_udf_hint(source: LogicalPlan | None) -> str:
    """A next action when an unknown column may come from an undeclared UDF output.

    A `map_batches`/`map` stage with no `output_columns` is assumed to keep its input's
    columns, so a column its `fn` *adds* is unknown to every node built on top of it. The
    stage is found by walking the single-input chain from `source`; only the error path
    pays for the walk.
    """
    from batcher.plan.logical.map_batches import MapBatches

    node = source
    while node is not None:
        if isinstance(node, MapBatches) and node.output_columns is None:
            return (
                "An upstream map_batches/map stage did not declare output_columns, so the "
                "plan assumes it keeps its input columns; pass output_columns=[...] naming "
                "every column its fn returns."
            )
        node = getattr(node, "input", None)
    return ""


def _validate_refs(expr: Expr, available: set[str], *, what: str) -> None:
    """Raise `ColumnNotFoundError` if `expr` references a column not in `available`.

    The single source of the "unknown column(s)" validation message; `what`
    labels the site (e.g. ``"filter"``, ``f"projection {alias!r}"``).

    The error is the narrow `ColumnNotFoundError` rather than a bare `PlanError`, so
    `except ColumnNotFoundError` and `except KeyError` both catch the most common plan
    mistake there is. It subclasses `PlanError`, so handlers catching that still work, and
    the message is unchanged — only the type is more specific.
    """
    missing = _referenced_columns(expr) - available
    if missing:
        # The available columns are passed as the structured field and NOT also
        # inlined into the message. Doing both rendered them twice --
        # "... available: ['a', 'b'] Available columns: 'a', 'b'" -- and the inlined
        # copy was the unbounded one: `BatcherError.__str__` truncates the field
        # ("(+N more)"), where an f-string of `sorted(available)` prints all of them,
        # so a miss against a wide table buried the actual error under its schema.
        names = sorted(missing)
        raise ColumnNotFoundError(
            f"{what} references unknown column(s) {names}",
            column=names[0],
            # The closest match, from the one ranking engine (`_internal.errors.suggest`).
            # Without it the four highest-traffic misses in the whole API -- a typo in a
            # `filter`, a `select`, a `sort` key or an `agg` -- printed the schema and left
            # the reader to diff two similar strings by eye, while `drop`, `rename` and
            # `group_by` (which go through other call sites) named the intended column.
            suggestion=_suggestion(names[0], available),
            available=sorted(available),
            available_label="Available columns",
            hint=_undeclared_udf_hint(getattr(available, "source", None)),
        )


def _validate_projection_refs(expr: Expr, available: set[str], alias: str) -> None:
    """`_validate_refs` for one `Project` item, labelling the site only when it fails.

    `with_columns` on a wide relation emits one projection per column, nearly all of them
    bare pass-through ``Col``s, so this is the per-column inner loop of the whole
    projection path. Two things it used to pay unconditionally now happen only on the
    error path: formatting a ``f"projection {alias!r}"`` label for a failure that is not
    going to occur, and — for a bare column — building a one-element reference set and a
    set difference to answer a question a single membership test answers.
    """
    if type(expr) is Col:
        if expr.name in available:
            return
    elif _referenced_columns(expr) <= available:
        return
    _validate_refs(expr, available, what=f"projection {alias!r}")


def _with_child_keys(value: Any, keys: dict[int, str]) -> Any:
    """`value` (a node's IR) with every embedded child IR replaced by that child's key."""
    if isinstance(value, dict):
        key = keys.get(id(value))
        if key is not None:
            return {"@child": key}
        return {k: _with_child_keys(v, keys) for k, v in value.items()}
    if isinstance(value, list):
        return [_with_child_keys(v, keys) for v in value]
    return value


class LogicalPlan:
    """Base class for logical plan nodes."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        # Memoize the pure, no-arg structural methods each concrete node defines. Runs
        # once when the subclass is created (and again, harmlessly, when
        # `@dataclass(slots=True)` re-creates it — the `_memoized` guard makes that a
        # no-op). Only wraps a method the subclass actually overrides.
        super().__init_subclass__(**kwargs)
        # `available_columns` joins the memoized set for the same reason: it is pure and
        # no-arg, and it is the single most-called structural method in the control plane.
        # Every node's `__post_init__` asks its *input* for it to validate column
        # references, so building an N-node plan asked N times and each answer rebuilt a
        # list of the node's output names — O(width) per call on a wide relation, which
        # is exactly where `with_columns` already does the most work.
        #
        # `identity_suffix` too: it is `Scan`'s schema rendered as text for `content_key`,
        # and a scan outlives every query built over it. Rendering it per fresh plan also
        # dropped the GIL in pyarrow, which let the event-log writer take it mid-planning
        # (profiled at ~0.2 ms of a 1.6 ms query) instead of during the engine call.
        for name in ("to_ir", "available_schema", "available_columns", "identity_suffix"):
            fn = cls.__dict__.get(name)
            if fn is not None and not getattr(fn, "_memoized", False):
                setattr(cls, name, _memoize_noarg(fn, f"_c_{name}"))

    def to_ir(self) -> dict[str, Any]:  # overridden
        raise NotImplementedError

    def content_key(self) -> str:
        """A stable content fingerprint of this plan's lowered IR (memoized per node).

        Two plans with byte-identical `to_ir()` share a key; any node change changes it.
        `kyber.plan_cache` keys its optimizer memo on this so a re-issued identical query
        reuses its plan. Building the hash (serialize the IR + `blake2b`) is essentially
        the whole cost of a plan-cache lookup, so it is cached in the instance `__dict__`
        the way `to_ir` is: a plan keyed repeatedly — a `collect` loop, an adaptive
        re-optimization of the same subtree — then pays it once, not once per lookup.

        `sort_keys` is unnecessary — `to_ir()` builds its dicts in a fixed, deterministic
        order, so the serialization already canonicalizes an identical plan — which is why
        the compact, unsorted dump is a safe key (never a wrong hit; at worst a missed one).

        A plan carrying an **opaque** node (`map_batches` runs in Python and deliberately has
        no engine IR, so its `to_ir()` raises) cannot be fingerprinted by content. Such a plan
        is keyed by *instance identity* instead: the memo still hits when the same plan object
        is optimized twice (the adaptive loop, a `collect` loop), and two different UDFs can
        never collide onto one key — a collision would hand one query the other's optimized
        plan, i.e. a wrong answer. A rebuilt-from-scratch UDF plan simply misses and
        re-optimizes, which is only ever a cost, never an error.

        The IR alone is **not** the whole identity, because a `Scan`'s IR is only its
        `source_id`: the engine reads column types off the Arrow batches it is handed, so
        the schema is deliberately not on the wire. That made two runs of one query text
        over sources with the same column *names* and different column *types* collide,
        and handed the second run the plan optimized for the first one's types — silently,
        because every schema-dependent rewrite (key-type validation, cast folding, a range
        join's row encoding) had already made its decision. Each node therefore contributes
        an `identity_suffix()` alongside its IR; `Scan` returns its schema there.
        """
        cache = self.__dict__
        val = cache.get("_c_content_key", _UNSET)
        if val is _UNSET:
            payload = self._content_payload()
            if payload is None:
                payload = f"opaque:{id(self):x}|" + self._identity_suffixes()
            val = hashlib.blake2b(payload.encode(), digest_size=16).hexdigest()
            cache["_c_content_key"] = val
        return val

    def _content_payload(self) -> str | None:
        """What `content_key` hashes: this node's IR with each child's IR replaced by its key.

        Composed from the children's keys rather than serializing the whole subtree here. A
        plan is re-planned into fresh node objects on every `collect`, so a whole-subtree dump
        per node made keying a plan quadratic in its size: TPC-DS q64 spent ~0.5 s of a
        ~1.2 s query keying its 2,000-node plan for common-subplan analysis. The child's key
        stands for exactly what it replaces -- its IR and its subtree's identity suffixes --
        so two subtrees still key equal exactly when their IR and suffixes are equal.

        A child is found by identity: `to_ir` is memoized, so a parent's IR embeds the very
        dict its child returns. A node that rebuilds a child's IR instead simply has it
        serialized in full, which is the same answer at the old cost. `None` for an opaque
        plan, whose `to_ir` raises.
        """
        from batcher.plan.visitor import children

        try:
            ir = self.to_ir()
        except NotImplementedError:
            return None
        keys = {}
        for child in children(self):
            try:
                keys[id(child.to_ir())] = child.content_key()
            except NotImplementedError:
                continue  # not in this node's IR, which serialized; nothing to replace
        own = json.dumps(_with_child_keys(ir, keys), separators=(",", ":"), default=str)
        return own + "|" + self.identity_suffix()

    def ir_json(self) -> str | None:
        """`to_ir()` as compact JSON text (memoized per node), or `None` for an opaque plan.

        The serialization `content_key` hashes, kept rather than discarded: the per-query event
        log embeds this same IR, and re-encoding it there was half the log's cost — 39 KB of a
        76 KB document on TPC-H q8, `json.dumps`-ed afresh after every execution
        (`api.terminal.event_log`). An opaque node (`map_batches`) has no IR, hence `None`.
        """
        cache = self.__dict__
        val = cache.get("_c_ir_json", _UNSET)
        if val is _UNSET:
            try:
                val = json.dumps(self.to_ir(), separators=(",", ":"), default=str)
            except NotImplementedError:
                val = None
            cache["_c_ir_json"] = val
        return val

    def identity_suffix(self) -> str:
        """Any part of this node's identity its `to_ir()` does not carry.

        Empty for every node whose IR is its whole identity, which is all of them but
        `Scan`. Overriding this is how a node keeps `content_key` honest without widening
        the wire contract.
        """
        return ""

    def _identity_suffixes(self) -> str:
        """This subtree's identity suffixes, in a fixed pre-order."""
        from batcher.plan.visitor import walk

        return ";".join(f"{i}:{n.identity_suffix()}" for i, n in enumerate(walk(self)))

    def available_columns(self) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError

    def available_schema(self) -> SchemaRef | None:
        """The output schema (names **and** Arrow types), or ``None`` if not inferable.

        A type-carrying companion to `available_columns()`: nodes that can compute
        their output types from the scan-leaf schema plus per-expression inference
        override this; anything uncertain returns ``None`` so callers fall back to a
        zero-row execution. Pure analysis — it never touches the IR or runs the
        engine. The default is ``None`` (unknown).
        """
        return None

    def _check(self, expr: Expr) -> None:
        """Raise `PlanError` if `expr` references a column not produced by input."""
        _validate_refs(expr, available_column_set(self), what="expression")


@dataclass(frozen=True, slots=True)
class SortKeySpec:
    """One ordering term: an expression and how it orders.

    Lives here, in the neutral base, because three nodes in two sibling modules order rows
    by it — `Sort` and `Distinct` in one, `Window` in the other — and both modules already
    depend on this one. Its previous home next to `Sort` made `relational` import
    `aggregate` while `aggregate` imports `relational`, which is a cycle.

    `nulls_first` defaults to `False` to match SQL's `ORDER BY`, not arrow's `SortOptions`,
    whose default is the opposite. The engine reads this flag rather than defaulting.
    """

    expr: Expr
    descending: bool = False
    nulls_first: bool = False


def validate_key_domains(source, keys, *, operation: str) -> None:
    """Reject a key column whose type the row encoder cannot encode, at build time.

    Grouping, `DISTINCT` and hash joins all identify rows through one encoder, so they share
    one rule (`plan.types.domains.key_domain_error`) rather than three transcriptions of it.
    Silent when the input's types are not known, exactly as `_validate_agg_input_types` is:
    a plan that cannot be typed statically is not a plan to guess about.

    Args:
        source: The plan node the keys are resolved against.
        keys: The key expressions (anything `infer_type` accepts).
        operation: What is being attempted, named in the message.
    """
    from batcher.plan.types.domains import key_domain_error

    schema = source.available_schema()
    if schema is None:
        return
    for expr, label in keys:
        dt = infer_type(expr, schema)
        if dt is None:
            continue
        problem = key_domain_error(label, widen(dt), operation)
        if problem is not None:
            raise PlanError(problem)


def validate_dedup_keys(node: LogicalPlan, keys, *, operation: str) -> None:
    """Reject a dedup whose keys — or whose whole schema — the key encoder cannot encode.

    The two set operations differ only in *which* columns are keys, and a caller should not
    have to know that: a keyed `DISTINCT ON` keys on `keys`, while a whole-row `DISTINCT`
    and a `UNION` with `distinct=True` collapse rows that agree everywhere and therefore key
    on the entire schema. Empty `keys` means the whole relation, which is exactly what both
    of those pass.

    A `UNION` checks every branch rather than the first. The branches are positionally
    aligned and type-coerced, so a `map` in any one of them is a `map` in the deduped
    output, and checking only branch 0 would admit a union whose second branch carries one.

    Args:
        node: The relation being deduplicated.
        keys: The key column names, or empty for "every column".
        operation: What is being attempted, named in the message.
    """
    from batcher.plan.expr_ir import col as _col

    names = tuple(keys) or tuple(node.available_columns())
    validate_key_domains(node, [(_col(n), n) for n in names], operation=operation)


def content_memo_key(plan: object) -> str | None:
    """`plan`'s `content_key` when it is a sound key for a memo by *content*, else `None`.

    An answer read off a plan's structure and schemas alone -- the columns it carries, the
    widest row it introduces -- is a function of its lowered IR plus each scan's schema, which
    is exactly what `content_key` hashes. Keying such an answer by content lets a query that is
    rebuilt for every run (a DataFrame pipeline is a new object each time) hit where an
    identity memo cannot. Anything the IR does not carry (a scan's `source_key`, which names
    *which* relation) must not be read by such an answer.

    `None` for an opaque plan (a `map_batches`, which has no IR): its `content_key` is built
    from the object's address, which is only sound while something holds the object, and a
    value-keyed memo does not.

    Args:
        plan: A logical plan, or anything else (which has no content key).

    Returns:
        The content key, or `None` when the plan cannot be keyed by content.
    """
    if not isinstance(plan, LogicalPlan) or plan.ir_json() is None:
        return None
    return plan.content_key()
