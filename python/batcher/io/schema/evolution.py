"""Schema reconciliation for multi-file reads — column union, type promotion, drift.

Reading a directory of files written over time is the canonical ETL ingestion
pain: ``day=1`` has columns ``[a, b]``, ``day=30`` has ``[a, b, c]`` and a column
that was ``int`` is now ``float``. This module reconciles those into one schema and
normalizes each file's batches to it.

It is pure (functions over ``pyarrow.Schema``/``RecordBatch``) and lives in the
neutral ``io`` layer — the same character as the Rust FFI narrow-type widening
(``Int32→Int64`` at the boundary), just driven by the file-level schema and applied
one layer earlier where the heterogeneity is known. It never iterates a row: every
operation is a vectorized Arrow kernel (``cast`` / ``nulls`` / column reorder).
"""

from __future__ import annotations

import logging

import pyarrow as pa

from batcher._internal.errors import SchemaError
from batcher._internal.logging import get_logger, log_kv
from batcher.io.schema._casts import checked_cast, require_non_null
from batcher.plan.types import promote

__all__ = [
    "conform_batch",
    "normalize_batch",
    "note_dropped_columns",
    "reconcile_batches",
    "unify_schemas",
]


def _common_supertype(a: pa.DataType, b: pa.DataType) -> pa.DataType | None:
    """The common non-lossy supertype of `a` and `b`, recursing into nested types.

    Delegates scalar types to the neutral `plan.types.promote` lattice, then extends
    it *structurally*: a list/struct/map whose leaves each have a common supertype has
    one too. So ``list<int32>`` and ``list<int64>`` unify to ``list<int64>`` (the exact
    nested analogue of the flat ``int32``/``int64`` widening the lattice already does),
    and ``struct<a>`` merging with ``struct<a, b>`` yields ``struct<a, b>`` with ``b``
    read as null where absent — the routine "a nested field was added / its element
    width grew across files" evolution, which otherwise raised even though a lossless
    common type exists. Returns ``None`` when there is genuinely no non-lossy common
    type (an int/string collision, mismatched list kinds), so the caller still raises.
    """
    scalar = promote(a, b)
    if scalar is not None:
        return scalar
    # The scalar arms that used to sit here — `string`/`large_string` offset widening and
    # timestamp resolution — are the shared `promote` lattice's job and were restated in
    # this file. A second answer to the same question in a second place is exactly how the
    # io layer and the engine came to disagree about a `timestamp[ms]` file. What remains
    # is genuinely this module's own: the *structural* recursion into nested types, which
    # only the file-level reader needs. (`promote` unwraps a dictionary of a scalar; the
    # arms below re-do it so a `dictionary<list<...>>` reaches the nested recursion too.)
    if pa.types.is_dictionary(a):
        return _common_supertype(a.value_type, b)
    if pa.types.is_dictionary(b):
        return _common_supertype(a, b.value_type)
    tensor = _tensor_common(a, b)
    if tensor is not None:
        return tensor
    if pa.types.is_struct(a) and pa.types.is_struct(b):
        return _merge_structs(a, b)
    if pa.types.is_map(a) and pa.types.is_map(b):
        key = _common_supertype(a.key_type, b.key_type)
        item = _common_supertype(a.item_type, b.item_type)
        if key is None or item is None:
            return None
        return pa.map_(key, item)
    a_kind = _list_kind(a)
    if a_kind is not None and a_kind == _list_kind(b):
        value = _common_supertype(a.value_type, b.value_type)
        if value is None:
            return None
        # A fixed-size list keeps its width only when both sides agree on it; otherwise
        # it widens to a variable list (the lengths differ across files).
        if a_kind == "fixed" and a.list_size == b.list_size:
            return pa.list_(pa.field("item", value), a.list_size)
        make = pa.large_list if a_kind == "large" else pa.list_
        return make(pa.field("item", value))
    return None


def _list_kind(t: pa.DataType) -> str | None:
    """``"list"``/``"large"``/``"fixed"`` for a list-like Arrow type, else ``None``."""
    if pa.types.is_large_list(t):
        return "large"
    if pa.types.is_fixed_size_list(t):
        return "fixed"
    if pa.types.is_list(t):
        return "list"
    return None


def _merge_structs(a: pa.DataType, b: pa.DataType) -> pa.DataType | None:
    """Union two struct types field-by-field (first-seen order), else ``None``.

    A field present in both must have a common supertype; a field on one side only is
    carried through as nullable (it reads null in the files that lack it).
    """
    b_fields = {f.name: f.type for f in b}
    fields: list[pa.Field] = []
    for f in a:
        if f.name in b_fields:
            common = _common_supertype(f.type, b_fields[f.name])
            if common is None:
                return None
            fields.append(pa.field(f.name, common))
        else:
            fields.append(pa.field(f.name, f.type))
    a_names = {f.name for f in a}
    fields.extend(pa.field(f.name, f.type) for f in b if f.name not in a_names)
    return pa.struct(fields)


def _is_ragged(dtype: pa.DataType) -> bool:
    """Whether `dtype` is the ragged-tensor struct, without importing at module scope."""
    from batcher.io.formats.ml.ragged import is_ragged_tensor_column

    return is_ragged_tensor_column(dtype)


def _tensor_common(a: pa.DataType, b: pa.DataType) -> pa.DataType | None:
    """Two tensor columns that disagree on shape unify to the *ragged* encoding.

    A `map_batches` UDF that returns arrays of differing shapes produces a ragged column
    single-node, because one call sees every row and the shapes plainly differ. Distributed,
    the same UDF runs per partition -- and a partition whose rows happen to agree yields a
    `fixed_shape_tensor` of *that* shape. Two such partitions then have no common type and the
    reconcile raised, so a ragged column was a `SchemaError` on the distributed path and a
    result single-node. Which partitions agree depends on the partition count, so the same
    query failed or succeeded according to how it was scheduled.

    `struct<data, shape, dtype>` is the common type these actually have: it is what the
    single-node path already picks for the same rows, so unifying to it makes the distributed
    answer the single-node answer rather than inventing a third one.

    Returns `None` for anything that is not a pair of tensor columns, so every other type
    keeps the behaviour it had -- including two *identical* fixed-shape tensors, which unify
    to themselves and must not be widened to ragged.
    """
    from batcher.io.formats.ml.ragged import is_ragged_tensor_column, ragged_tensor_type

    def tensorish(t: pa.DataType) -> bool:
        return isinstance(t, pa.FixedShapeTensorType) or is_ragged_tensor_column(t)

    if not (tensorish(a) and tensorish(b)):
        return None
    return a if a.equals(b) else ragged_tensor_type()


def _fixed_tensor_to_ragged(array: pa.Array) -> pa.Array:
    """A fixed-shape-tensor column re-encoded as a ragged one, row shapes preserved.

    The cast `normalize_batch` would otherwise reach for cannot do this: `struct` is not a
    cast target for an extension type, and the row buffers have to be rewritten anyway.
    """
    from batcher.io.formats.ml.ragged import to_ragged_tensor_column
    from batcher.io.formats.ml.tensor import tensor_rows

    # A null row is carried through as `None`, which `to_ragged_tensor_column` stores as a
    # null row.
    return to_ragged_tensor_column(tensor_rows(array))


def _incompatible(
    column: str, held: list[tuple[pa.DataType, str | None]], dtype: pa.DataType, where: str | None
) -> SchemaError:
    """The cross-file error for `dtype` (in `where`) meeting the column's earlier types.

    Names the earliest occurrence that `dtype` has no common type with (else the first),
    the file each came from when known, and the path into a struct down to the field that
    disagrees.
    """
    other, other_where = next(
        ((t, w) for t, w in held if _common_supertype(t, dtype) is None), held[0]
    )

    def located(t: pa.DataType, w: str | None) -> str:
        return f"{t} in {w}" if w is not None else str(t)

    return SchemaError(
        f"column {_conflict_path(other, dtype, column)!r} has incompatible types across "
        f"files: {located(other, other_where)} vs {located(dtype, where)} (no non-lossy "
        "common type). Cast explicitly or use schema_mode='latest'."
    )


def _conflict_path(a: pa.DataType, b: pa.DataType, path: str) -> str:
    """The dotted path down two structs to the first field the two cannot share a type for."""
    if pa.types.is_struct(a) and pa.types.is_struct(b):
        for field in a:
            index = b.get_field_index(field.name)
            if index >= 0 and _common_supertype(field.type, b.field(index).type) is None:
                return _conflict_path(field.type, b.field(index).type, f"{path}.{field.name}")
    return path


def unify_schemas(
    schemas: list[pa.Schema], mode: str = "union", *, sources: list[str] | None = None
) -> pa.Schema:
    """Reconcile `schemas` into one, per `mode`.

    - ``"strict"``: every schema must equal the first; any difference raises.
    - ``"union"``: the union of columns (first-seen order, then new columns
      appended), each column promoted to the common supertype of its occurrences.
    - ``"latest"``: the last schema wins; its column order and types are used (older
      files are cast toward it on read).

    Under ``"union"`` the outcome depends on which types the files hold, never on the order
    they come in. The type lattice is not associative: a boolean meets an integer at
    ``int64`` and an integer meets a decimal, but a boolean has no cast into a decimal. So
    the pairwise fold is checked against every occurrence, and a column whose fold some file
    cannot be read as is refused in every order rather than in some.

    `sources` names the file each schema came from, for the error to point at.

    Raises `SchemaError` on an incompatible type collision (``union``) or any
    mismatch (``strict``).
    """
    if not schemas:
        raise SchemaError("unify_schemas() requires at least one schema")
    if mode == "strict":
        first = schemas[0]
        for s in schemas[1:]:
            if not s.equals(first):
                raise SchemaError(
                    "schema_mode='strict' but files have differing schemas: "
                    f"{first} vs {s}. Use schema_mode='union' to reconcile them."
                )
        return first
    if mode == "latest":
        # The newest file's names, order and types, but a field stays non-nullable only if
        # *every* file declares it so. An older file that lacks the column, or holds it as
        # nullable, reads nulls into it, and a non-nullable declaration over those nulls is
        # rejected by the engine long after the read, naming neither file nor column.
        required = {f.name for f in schemas[0] if not f.nullable}
        for s in schemas[1:]:
            required &= {f.name for f in s if not f.nullable}
        return pa.schema([f if f.name in required else f.with_nullable(True) for f in schemas[-1]])
    if mode != "union":
        raise SchemaError(f"unknown schema_mode {mode!r}; use 'strict'/'union'/'latest'")

    wheres: list[str | None] = list(sources) if sources is not None else [None] * len(schemas)
    # Each column's distinct types, first-seen, with the first file holding each: a thousand
    # files that agree are one type to reconcile, not a thousand.
    held: dict[str, dict[pa.DataType, str | None]] = {}
    for s, where in zip(schemas, wheres, strict=True):
        for f in s:
            held.setdefault(f.name, {}).setdefault(f.type, where)
    return pa.schema(
        [pa.field(name, _reconcile(name, list(t.items()))) for name, t in held.items()]
    )


def _reconcile(column: str, held: list[tuple[pa.DataType, str | None]]) -> pa.DataType:
    """The one type every one of `held` reads as, whatever order they are listed in.

    A type that cannot meet the running result yet is deferred rather than refused: a
    boolean and a decimal share nothing, but once a float has joined both meet it. Refused
    only when a pass makes no progress, and then checked: the result must hold every type,
    because a fold can reach a type one of them has no cast into (`int64` then a decimal,
    past a boolean).
    """
    result = held[0][0]
    pending = held[1:]
    while pending:
        deferred = []
        for dtype, where in pending:
            common = _common_supertype(result, dtype)
            if common is None:
                deferred.append((dtype, where))
            else:
                result = common
        if len(deferred) == len(pending):
            dtype, where = deferred[0]
            raise _incompatible(column, [h for h in held if h[0] != dtype], dtype, where)
        pending = deferred
    for dtype, where in held:
        if _common_supertype(result, dtype) != result:
            raise _incompatible(column, [h for h in held if h[0] != dtype], dtype, where)
    return result


def reconcile_batches(batches: list[pa.RecordBatch]) -> list[pa.RecordBatch]:
    """Reconcile a list of batches with possibly-differing schemas to one union schema.

    A no-op (fast path) when every batch already shares the first's schema. Otherwise the
    columns are unioned (missing columns become typed nulls, promotable types widened) so the
    batches can be concatenated, iterated, or written as one table. This is what lets a
    `map_batches` UDF whose output schema DRIFTS across batches — e.g. LLM structured outputs
    where later batches carry extra fields — succeed instead of failing at the concat, the
    schema-inference footgun Ray Data hits (it infers from the first batch and the merge
    fails). Vectorized Arrow kernels only; never iterates rows."""
    if len(batches) <= 1:
        return batches
    first = batches[0].schema
    if all(b.schema.equals(first) for b in batches[1:]):
        return batches
    target = unify_schemas([b.schema for b in batches], mode="union")
    return [normalize_batch(b, target) for b in batches]


def note_dropped_columns(batches: list[pa.RecordBatch], *, context: str) -> None:
    """Warn when reconciliation had to null-fill a column a later batch stopped emitting.

    `reconcile_batches` unions drifting schemas on purpose, and for the case it was built
    for -- a `map_batches` UDF whose later batches carry *extra* fields, e.g. LLM
    structured outputs -- that is exactly right: the earlier rows genuinely have no value
    for a field that did not exist yet.

    The reverse drift is not that. When a column present in an earlier batch is *absent*
    from a later one, the union keeps the column and fills the later rows with nulls, so a
    UDF that renames or drops a column returns a full-height table that is mostly null and
    says nothing about it. Measured on a 40,000-row input across three morsels, a UDF that
    renamed its output column after the first batch produced a 40,000x2 result in which
    each column was ~50% null -- a plausible-looking table that is wrong, which is the
    worst shape this can take.

    It stays a warning rather than an error because the additive case is a supported
    feature and the two are indistinguishable at the schema level. Readers are deliberately
    *not* wired to this: a file missing a column is ordinary schema evolution, not a bug.

    Args:
        batches: The batches about to be reconciled, in the order they were produced.
        context: What produced them, named in the warning, e.g. ``"map_batches"``.
    """
    if len(batches) <= 1:
        return
    # The same fast path `reconcile_batches` takes, for the same reason: this runs on
    # every `map_batches` output list, and the overwhelmingly common case is a stable
    # schema. A list comparison per batch costs less than building a set per batch, so
    # the no-drift path allocates nothing.
    first_names = batches[0].schema.names
    if all(batch.schema.names == first_names for batch in batches[1:]):
        return
    seen: set[str] = set(first_names)
    dropped: set[str] = set()
    for batch in batches[1:]:
        names = set(batch.schema.names)
        dropped |= seen - names
        seen |= names
    if dropped:
        log_kv(
            get_logger(__name__),
            logging.WARNING,
            "output schema dropped a column between batches; the missing rows are "
            "null-filled, not removed",
            context=context,
            dropped=sorted(dropped),
        )


def normalize_batch(
    batch: pa.RecordBatch, target: pa.Schema, *, path: str | None = None
) -> pa.RecordBatch:
    """Reshape `batch` to `target`: add missing columns as typed nulls, cast
    promotable columns, and reorder to the target field order. Vectorized (no row
    iteration).

    A cast that *widens* toward the reconciled type is applied directly. One that does not
    (``schema_mode='latest'`` casting an older file toward the newest file's type) is
    verified, and a value it would change raises `SchemaError` naming `path`, the column and
    both types, rather than coming back altered. `path` is optional because the drifting
    output of a `map_batches` UDF is reconciled here too, and it has no file.

    The source column index is built **once** per batch rather than being re-derived per
    target field. `Schema.names` is a property that materializes a fresh Python list on
    every access, so asking `field.name in batch.schema.names` inside the loop was
    quadratic in the column count — and this runs per batch on every schema-evolving read
    (single-node and on each distributed worker via `NormalizedFileSplit`) and on every
    drifting `map_batches` output via `reconcile_batches`. Measured cost of the lookup
    alone, per batch: 16 columns 0.10 ms, 64 columns 1.4 ms, 256 columns 25 ms, 1,024
    columns 323 ms. A wide table did not read slowly so much as stop reading: the control
    plane spent a third of a second per 16,384-row morsel deciding which columns it had.
    A dict keyed on the names list makes it linear (1,024 columns: 323 ms -> 1.9 ms).
    """
    import pyarrow.compute as pc

    where = f"file {path!r}" if path is not None else "a batch"
    names = batch.schema.names
    source = {name: i for i, name in enumerate(names)}
    # A duplicate column name makes the index ambiguous, and `RecordBatch.column(name)`
    # raises on exactly that rather than picking one. Keeping the raise is the point: the
    # dict would silently resolve to whichever occurrence it kept, so an ambiguous batch
    # would start returning *a* column instead of saying it cannot choose.
    ambiguous = len(source) != len(names)
    cols: list[pa.Array] = []
    for field in target:
        index = source.get(field.name)
        if index is not None:
            arr = batch.column(field.name) if ambiguous else batch.column(index)
            if arr.type.equals(field.type):
                cols.append(arr)
            elif isinstance(arr.type, pa.FixedShapeTensorType) and _is_ragged(field.type):
                # The one unification whose target is not reachable by a cast; see
                # `_tensor_common` for why two partitions can disagree in the first place.
                cols.append(_fixed_tensor_to_ragged(arr))
            else:
                # `promote` picks `float64` for an int/float column mix — its one
                # deliberately-lossy widening (a column stored as int in older files,
                # float in newer ones). A *safe* cast rejects any int64 above 2^53 that
                # float64 cannot hold exactly, so it would raise on exactly the data the
                # lattice already decided to coerce. DuckDB coerces such a union to
                # double (large ints rounded to the nearest float); match it. Every other
                # promotion the lattice makes is lossless and stays a safe cast.
                if pa.types.is_integer(arr.type) and field.type.equals(pa.float64()):
                    cols.append(pc.cast(arr, field.type, safe=False))
                else:
                    cols.append(
                        checked_cast(
                            arr,
                            field.type,
                            verify=not _widens(arr.type, field.type),
                            keep_tz_awareness=False,
                            describe=f"{where} has column {field.name!r} as {arr.type}, which "
                            f"the reconciled schema reads as {field.type}",
                            hint="Cast the column explicitly after reading, or use "
                            "schema_mode='union', which only ever widens.",
                        )
                    )
            require_non_null(
                cols[-1],
                field,
                describe=f"column {field.name!r} of {where}",
                hint="Use schema_mode='union', which declares every column nullable.",
            )
        else:
            if not field.nullable and batch.num_rows:
                raise SchemaError(
                    f"{where} has no column {field.name!r}, which the reconciled schema "
                    "declares non-nullable. Use schema_mode='union' to fill it with nulls."
                )
            cols.append(pa.nulls(batch.num_rows, type=field.type))
    return pa.RecordBatch.from_arrays(cols, schema=target)


def _widens(src: pa.DataType, to: pa.DataType) -> bool:
    """Whether `to` is the reconciled supertype of `src`, so casting cannot change a value.

    The one exception the lattice makes deliberately, an integer read as ``float64``, is
    handled by the caller before this is asked. An integer that overflows a widening (a
    ``uint64`` above ``2**63`` read as ``int64``) is still caught, by the safe cast itself.
    """
    common = _common_supertype(src, to)
    return common is not None and common.equals(to)


def conform_batch(batch: pa.RecordBatch, target: pa.Schema, *, path: str) -> pa.RecordBatch:
    """Reshape `batch` to `target` under ``schema_mode='strict'``, or raise `SchemaError`.

    Strict mode declares that the **first file's schema is the contract** for the whole
    source, and everything downstream — the plan's output schema, the optimizer's column
    pruning, the final `Table.from_batches` — trusts that declaration. Nothing was
    enforcing it, so a file that disagreed produced one of two silent-ish failures: an
    extra column was dropped without a word, and a differing *type* surfaced hundreds of
    lines later as a bare `pyarrow.lib.ArrowInvalid` from the concat, after the whole
    read had been paid for. This makes the declaration true at the point it is made.

    The rules match DuckDB's non-``union_by_name`` reader, which has the same "file 0
    defines the contract" semantics:

    - a column in the file but not in `target` is **dropped** (it is not in the contract);
    - a column in `target` but not in the file **raises** — the contract promised it;
    - a differing type is **cast** to the contract's type.

    The cast must not change a value, which is the one deliberate departure from DuckDB:
    DuckDB reads a ``float64`` file against an ``int64`` contract by truncating, so ``2.5``
    silently becomes ``2``. Silently corrupting a value is exactly the failure mode this
    function exists to remove, so a lossy conformance raises and names
    ``schema_mode='union'``, which promotes the column to ``float64`` and returns ``2.5``
    intact. Arrow's own safe cast is not enough for that, because it lets ``5`` become
    ``true``, a timestamp lose its time of day as a ``date32``, and ``0.1`` round to
    ``float32``; any cast that is not a widening is verified value by value
    (`_casts.checked_cast`). A timezone-aware column read against a naive contract (or the
    reverse) raises too, and so does a null in a column the contract marks non-nullable.

    Args:
        batch: One batch as the file produced it.
        target: The source's declared schema (already narrowed to any projection).
        path: The file `batch` came from, for the error message.

    Returns:
        `batch` reshaped to `target`, or `batch` itself when it already conforms.

    Raises:
        SchemaError: If `path` lacks a declared column, or holds one whose type cannot be
            cast to the declared type without losing data.
    """
    if batch.schema.equals(target):
        return batch
    present = set(batch.schema.names)
    hint = (
        "Use schema_mode='union' to promote the column to a type that holds every file, "
        "or cast it explicitly after reading."
    )
    cols: list[pa.Array] = []
    for field in target:
        if field.name not in present:
            raise SchemaError(
                f"file {path!r} is missing column {field.name!r}, which the source's schema "
                f"declares (it is present in the first file). Columns here: "
                f"{sorted(present)}. Use schema_mode='union' to read files whose columns "
                "differ, filling the absent ones with nulls."
            )
        arr = batch.column(field.name)
        arr = checked_cast(
            arr,
            field.type,
            verify=not _widens(arr.type, field.type),
            keep_tz_awareness=True,
            describe=f"file {path!r} has column {field.name!r} as {arr.type}, but the "
            f"source's schema declares {field.type} (from the first file)",
            hint=hint,
        )
        require_non_null(arr, field, describe=f"column {field.name!r} of file {path!r}", hint=hint)
        cols.append(arr)
    return pa.RecordBatch.from_arrays(cols, schema=target)
