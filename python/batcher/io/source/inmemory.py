"""`InMemorySource` — a relation already materialized as Arrow record batches.

The source `from_pydict`/`from_arrow` produce. Because the batches are immutable and
already resident, its statistics are EXACT and computed at most once: the learned-metadata
moat starts here, since a repeat `MIN`/`MAX`/`COUNT(*) WHERE …` can be answered from
metadata without touching the data again. The heavy column passes live in `inmemory_stats`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator

import pyarrow as pa

from batcher._internal.errors import PlanError
from batcher.config import active_config
from batcher.io.source.imported import ImportedBatches
from batcher.io.splits import Split, WholeSourceSplit
from batcher.plan.source_stats import SourceStatistics

__all__ = ["InMemorySource"]

#: Distinct projections `InMemorySource.read` keeps the projected batch list for. A handful of
#: queries over one table read a handful of column sets; the bound only stops an ad-hoc
#: workload from growing the cache without limit, oldest projection first.
_READ_CACHE_PROJECTIONS = 32

# Overflow-safe narrow → canonical widenings the engine normalizes to at the FFI
# boundary anyway (Int8/16/32, UInt8/16/32 → Int64; Float16/32 → Float64; LargeUtf8 →
# Utf8). Doing it once here — instead of the Rust boundary re-casting on *every* query —
# turns a per-query O(rows) `cast` (arrow's int16→int64 cast is ~47 ms / 10 M rows) into a
# one-time cost. `LargeUtf8 → Utf8` is here because the engine's string kernels (compare,
# `contains`, `upper`, join keys) accept only `Utf8`, so an un-normalized `LargeUtf8`
# column crashes them ("expected a Utf8 argument, got LargeUtf8") where the identical
# `Utf8` column succeeds — DuckDB treats both as `VARCHAR`. UInt64 (can overflow Int64),
# dictionaries, and everything else are left to the Rust `normalize_batch`, which stays the
# correctness backstop (a no-op on already-wide cols). `_widen_narrow_type` applies this leaf
# mapping recursively, so a narrow numeric buried in a struct/list/map is widened here too —
# matching the Rust boundary, which likewise recurses into nested children.
_WIDEN_NARROW: dict[pa.DataType, pa.DataType] = {
    pa.int8(): pa.int64(),
    pa.int16(): pa.int64(),
    pa.int32(): pa.int64(),
    pa.uint8(): pa.int64(),
    pa.uint16(): pa.int64(),
    pa.uint32(): pa.int64(),
    pa.float16(): pa.float64(),
    pa.float32(): pa.float64(),
    pa.large_utf8(): pa.utf8(),
}

# Source types whose widening leaves every *statistic* unchanged, so the statistics passes
# read them uncast. An integer widening is an order- and equality-preserving injection, so
# min/max/ndv/null-count/sum/mean/predicate-count are identical either way — while the cast
# itself is an O(rows) pass per column, charged for every column of the relation by
# `statistics()`. Floats are deliberately absent: widening is exact for their bounds but
# changes the accumulation width of `sum`/`mean`. `large_utf8` is absent for the narrower
# reason that nothing measured it. See `InMemorySource._build_column`.
_STATS_EXACT_NARROW: frozenset[pa.DataType] = frozenset(
    {pa.int8(), pa.int16(), pa.int32(), pa.uint8(), pa.uint16(), pa.uint32()}
)


def _unimportable_targets(schema: pa.Schema) -> dict[str, pa.DataType]:
    """Cast targets for the columns arrow-rs's FFI reader cannot import at all.

    Distinct from the narrow-widening below in *kind*, which is why it is applied
    unconditionally rather than skipped under ``shrink_output_dtypes``. Widening is an
    optimization -- the Rust boundary does it anyway, so doing it here only saves a repeated
    cast. A list-view layout never reaches that boundary: arrow-rs's C Data Interface reader
    rejects it, so the query dies with a raw ``ArrowException`` while `Dataset.schema` (which
    reads `plan.types.widen`) reports the ``list`` it would have arrived as. See
    `plan.types.layout`.
    """
    from batcher.plan.types.layout import importable_type

    return {f.name: t for f in schema if (t := importable_type(f.type)) is not None}


def _widen_schema(schema: pa.Schema, targets: dict[str, pa.DataType]) -> pa.Schema:
    """`schema` with each `targets` column retyped to its widened type (metadata only)."""
    return pa.schema([f.with_type(targets[f.name]) if f.name in targets else f for f in schema])


def _widen_narrow_type(dt: pa.DataType) -> pa.DataType | None:
    """`dt`'s widened form if this source widens it *eagerly*, else None.

    Applies the leaf `_WIDEN_NARROW` mapping to a top-level scalar and to a scalar inside a
    ``struct``. **A list element is deliberately left alone**, and so is a map's key/item.

    The eager cast is an optimization, not the contract: it exists so a *relational* query
    does not re-cast a narrow column on every execution, and `normalize_batch` on the Rust
    side stays the correctness backstop — it widens whatever actually reaches a kernel, and
    is a no-op on a column already wide. So declining to widen here changes what a query
    *costs*, never what it returns.

    For a list payload that trade inverts, because widening multiplies the column rather
    than re-typing it. A ``fixed_size_list<uint8>`` image is the case the multimodal path is
    built on, and `uint8 -> int64` makes it **8x** larger: measured on 256 224x224x3 images,
    `from_arrow` turned a 36.8 MiB table into 294.0 MiB of source batches, on the driver,
    before a single row was read. An embedding column (``list<float32>``) doubles the same
    way. That cost is paid by every such table whether or not any query touches the payload
    relationally — and a UDF is the overwhelmingly common thing to do with one, which
    touches no kernel at all.

    The parquet path already behaves this way and is the evidence the backstop is enough:
    the same image column read from a file reaches a `map_batches` UDF as ``uint8``, while
    from `from_arrow` it arrived as ``int64``. Two sources disagreeing about the type a UDF
    receives is the defect; this makes them agree, on the cheaper side.

    A relational query over a nested narrow column now pays its cast per execution. That is
    the documented trade of the paragraph above, taken deliberately in the direction that
    does not multiply a payload nobody asked to widen.
    """
    flat = _WIDEN_NARROW.get(dt)
    if flat is not None:
        return flat
    if pa.types.is_struct(dt):
        widened = [(f, _widen_narrow_type(f.type)) for f in dt]
        if not any(w is not None for _, w in widened):
            return None
        return pa.struct([f.with_type(w) if w is not None else f for f, w in widened])
    return None


class InMemorySource:
    """A relation already materialized as Arrow record batches.

    Narrow numeric columns (Int8/16/32, UInt8/16/32, Float16/32) are widened to
    Int64/Float64 — the types the engine normalizes to at the FFI boundary anyway — but
    **lazily and per column, with caching**: only the columns a query actually reads are
    cast, and the cast happens once (arrow's int16→int64 cast is ~47 ms / 10 M rows, and
    the Rust boundary would otherwise redo it on *every* query). This is skipped when
    ``shrink_output_dtypes`` is on — that opt-in path re-narrows pass-through outputs from
    the source widths, which pre-widening would erase — so that path keeps the Rust
    boundary as the (correctness-equivalent) fallback.

    `zone_maps=False` drops the O(rows) column-bounds pass in `statistics()`, leaving the
    exact row count. Pass it for a relation the engine produced and consumes exactly once (an
    adaptive stage boundary), whose bounds would be rebuilt and discarded every run.

    `ephemeral=True` says the same thing about the *relation's identity*: this object exists
    for one execution, so nothing measured from it can be looked up again. It is what keeps
    a stage boundary's statistics out of the cross-query learned store — see
    `api.terminal._metadata.seed_column_ndv` for what recording them did instead.

    `derivation` is the escape hatch from that, and only the engine sets it: a string naming
    *how this relation was derived* — the subplan's content key over its inputs' own keys — for
    an intermediate the engine will derive again, identically, on the next run of the same
    query. An object keyed that way is ephemeral in lifetime and stable in identity, which is
    exactly what a memo needs: `kyber.plan_cache` will cache a plan built over it (see
    `_source_keys`), where an `id()`-keyed relation could only ever be written and never read
    back. `api.subplan_reuse` and `api.adaptive.staging` set it, from
    `plan.source_stats.derivation_key`.

    Examples:
        .. doctest::

            >>> import pyarrow as pa
            >>> from batcher.io import InMemorySource
            >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
            >>> src.row_count()
            3
    """

    __slots__ = (
        "__weakref__",  # lets `plan.source_stats` key statistics per instance, not by `id()`
        "_ascending_cache",
        "_batches",
        "_bounds_cache",
        "_cache",
        "_cheap_cache",
        "_identity",
        "_mean_cache",
        "_ndv_cache",
        "_read_cache",
        "_row_count",
        "_schema",
        "_stats",
        "_sum_cache",
        "_targets",
        "_valuecount_cache",
        "_zone_maps",
        "derivation",
        "ephemeral",
    )
    bounded = True
    # The batches are already in RAM, so a statistics pass over them costs no I/O. The
    # conductor reads this before sketching cold-start distinct counts on the query path
    # (`api.terminal._metadata.seed_column_ndv`); a file-backed source leaves it False and
    # learns its ndv from the batches a run already scanned, rather than re-reading them.
    resident = True
    # `identity()` is shape-based for in-memory data (see `identity`), so two *different*
    # in-memory relations sharing a schema+size collide on it. Fine for the optimizer's shape
    # keys, but NOT for the cross-query source-stats cache, whose entries (row count, column
    # min/max) depend on the actual data — so in-memory stats are never stored under the
    # shared identity; they are memoized per instance in `statistics()`.
    stable_stats_identity = False

    def __init__(
        self,
        batches: list[pa.RecordBatch],
        *,
        zone_maps: bool = True,
        ephemeral: bool = False,
        derivation: str | None = None,
    ) -> None:
        if not batches:
            raise PlanError("InMemorySource needs at least one record batch, for its schema")
        self._batches = batches
        self._zone_maps = zone_maps
        self.ephemeral = ephemeral
        self.derivation = derivation
        # `batches` is fixed for the source's life, so its row count and shape key are too.
        # Both are asked for several times per query and each answer walked every batch —
        # the key also re-rendering the whole schema to a string. Resolved on first use.
        self._row_count: int | None = None
        self._identity: str | None = None
        src_schema = batches[0].schema
        if active_config().execution.shrink_output_dtypes:
            self._targets: dict[str, pa.DataType] = {}
        else:
            self._targets = {
                f.name: t for f in src_schema if (t := _widen_narrow_type(f.type)) is not None
            }
        # Applied last, and on both paths, so a layout that cannot cross the FFI at all is
        # respelled even where the optional widening is deliberately left to Rust.
        self._targets.update(_unimportable_targets(src_schema))
        self._schema = _widen_schema(src_schema, self._targets) if self._targets else src_schema
        self._cache: dict[tuple[int, str], pa.Array] = {}
        self._read_cache: dict[tuple[str, ...] | None, ImportedBatches] = {}
        self._stats: object | None = None
        self._ndv_cache: dict[str, int | None] = {}
        self._mean_cache: dict[str, float | None] = {}
        self._cheap_cache: dict[str, object] = {}
        self._sum_cache: dict[str, float | int | None] = {}
        self._valuecount_cache: dict[tuple[str, str, object], int | None] = {}
        self._bounds_cache: dict[str, object] = {}
        self._ascending_cache: dict[str, bool] = {}

    def schema(self) -> pa.Schema:
        """The batches' schema, with narrow numeric columns widened.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> InMemorySource([pa.record_batch({"x": [1]})]).schema().names
                ['x']

        Returns:
            The Arrow schema every batch this source produces conforms to.
        """
        return self._schema

    def _build_column(self, name: str) -> pa.ChunkedArray | pa.Array:
        """Column `name` across all batches as one Arrow column, for the statistics passes.

        **Widened only where widening can change the answer**, which for an integer is
        nowhere. Every fact this column is built to produce — min, max, null count, distinct
        count, sum, mean, the surviving count of a comparison — is invariant under an
        order- and equality-preserving injection, and `int8/16/32 -> int64` and
        `uint8/16/32 -> int64` are exactly that; Arrow promotes a narrow column against a
        wide literal rather than truncating it, so even a predicate against a value outside
        the narrow range compares correctly. Float widening is *not* in that set: it is
        exact for bounds but changes the accumulation width of `sum`/`mean`, so a float
        column keeps the cast.

        This matters because `statistics()` walks **every** column of the relation, so the
        widening it forced was paid for columns no query reads. Measured on a 12-column
        10M-row `int32` table with a query naming two of them: the first execution cost
        **595-757 ms against 49 ms** for the same table already `int64` — a ~12x cold-query
        penalty that was a cast of ten columns nothing asked for. The read path
        (`_widened`/`_project`) is untouched and still widens what it hands the engine.
        """
        chunks = [
            b.column(name)
            if self._stats_skip_widening(name)
            else self._widened(bi, name, b.column(name))
            for bi, b in enumerate(self._batches)
        ]
        return pa.chunked_array(chunks) if len(chunks) > 1 else chunks[0]

    def _stats_skip_widening(self, name: str) -> bool:
        """Whether `name`'s statistics may be read off the source column, uncast."""
        target = self._targets.get(name)
        return (
            target is not None and self._batches[0].schema.field(name).type in _STATS_EXACT_NARROW
        )

    def column_ndv(self, name: str) -> int | None:
        """EXACT distinct count of `name`'s non-null values, computed once and cached.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 1, 2]})])
                >>> src.column_ndv("x")
                2

        Args:
            name: The column to count distinct values of.

        Returns:
            The exact distinct count, or None for a type it cannot count.
        """
        if name not in self._ndv_cache:
            from batcher.io.source import inmemory_aggregates

            self._ndv_cache[name] = inmemory_aggregates.column_ndv(self._build_column, name)
        return self._ndv_cache[name]

    def column_mean(self, name: str) -> float | None:
        """EXACT average of `name`'s non-null values, computed once and cached.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
                >>> src.column_mean("x")
                2.0

        Args:
            name: The column to average.

        Returns:
            The exact mean, or None for a non-numeric or all-null column.
        """
        if name not in self._mean_cache:
            from batcher.io.source import inmemory_aggregates

            self._mean_cache[name] = inmemory_aggregates.column_mean(self._build_column, name)
        return self._mean_cache[name]

    def column_sum(self, name: str) -> float | int | None:
        """EXACT total of `name`'s non-null values (exactly representable), else None.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
                >>> src.column_sum("x")
                6

        Args:
            name: The column to total.

        Returns:
            The exact sum, or None when it is not exactly representable.
        """
        if name not in self._sum_cache:
            from batcher.io.source import inmemory_aggregates

            self._sum_cache[name] = inmemory_aggregates.column_sum(self._build_column, name)
        return self._sum_cache[name]

    def column_bounds(self, name: str):
        """EXACT `ColumnStat` (min/max/null-count) of `name`, computed once and cached.

        The single-column form of `statistics()`: the conductor requests bounds only for
        the columns a query's predicate references, so a filter over one column of a wide
        relation scans that column alone instead of every column (see
        `api.source_stats.collect_source_stats`).

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [3, 1, 2]})])
                >>> src.column_bounds("x").min
                1

        Args:
            name: The column to bound.

        Returns:
            The column's exact min/max/null-count; for a column with no trustworthy bounds
            (a string, a nested type, an all-null column) an exact **null count** alone;
            `None` only when nothing exact is derivable.

            That fallback is the same one `statistics()` applies, and sharing one rule
            (`inmemory_stats.column_stat`) is the point: this method used to return `None`
            for those columns while claiming to match `statistics()`, and it is the form the
            conductor actually calls — every real query narrows to the columns its
            predicates name. So the exact null count was thrown away with the bounds it sat
            beside, on precisely the column types most tables are made of.
        """
        if not self._zone_maps:
            # The constructor's contract: an engine-produced, consume-once relation reports no
            # bounds. This narrowed form is the one the conductor calls, and it ignored the flag,
            # so every intermediate paid the O(rows) pass anyway — and exposed a float SUM whose
            # last bit moves with parallel summation order, which changed the plan-cache key and
            # re-planned TPC-DS q80's final stage on alternate runs (~50 ms each). Only the O(1)
            # facts remain, which is what `column_cheap_stat` already reports.
            return self.column_cheap_stat(name)
        if name not in self._bounds_cache:
            from batcher.io.source import inmemory_stats

            field = self._schema.field(name)
            self._bounds_cache[name] = inmemory_stats.column_stat(
                self._build_column, field.type, name
            )
        return self._bounds_cache[name]

    def column_ascending(self, name: str) -> bool:
        """Whether `name` never decreases in storage order, computed once and cached.

        The single-column form of `SourceStatistics.ascending`, for the narrowed statistics a
        query's plan actually receives (`api.source_stats._resident_subset_stats`). An
        estimation hint, never a sort proof: see `inmemory_stats.column_ascending`.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 2], "y": [3, 1, 2]})])
                >>> src.column_ascending("x"), src.column_ascending("y")
                (True, False)

        Args:
            name: The column to test.

        Returns:
            True when every value is at least the one before it and none is null.
        """
        if not self._zone_maps:
            return False  # no bounds, so no order claim either (see `column_bounds`)
        if name not in self._ascending_cache:
            from batcher.io.source import inmemory_stats

            self._ascending_cache[name] = inmemory_stats.column_ascending(
                self._build_column, self._schema.field(name).type, name
            )
        return self._ascending_cache[name]

    def column_cheap_stat(self, name: str):
        """`name`'s null count and average width — the facts that cost O(1), no bounds pass.

        What the conductor asks for on a column whose *bounds* no predicate needs. See
        `inmemory_stats.column_cheap_stat`: the narrowing exists to skip an O(rows) pass, and
        the width is a buffer-field read that was being skipped with it.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, None]})])
                >>> stat = src.column_cheap_stat("x")
                >>> stat.null_count, stat.min
                (1.0, None)

        Args:
            name: The column to describe.

        Returns:
            A bounds-free `ColumnStat`, or `None` when neither fact is derivable.
        """
        if name not in self._cheap_cache:
            from batcher.io.source import inmemory_stats

            self._cheap_cache[name] = inmemory_stats.column_cheap_stat(self._build_column, name)
        return self._cheap_cache[name]

    def column_predicate_count(self, op: str, name: str, value: object) -> int | None:
        """EXACT surviving count of ``name <op> value`` (nulls excluded), cached per key.

        Lets a repeat ``COUNT(*) WHERE col <op> v`` be answered from metadata — the
        learned-metadata moat for any single-column comparison filter.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
                >>> src.column_predicate_count("gt", "x", 1)
                2

        Args:
            op: The comparison — one of ``eq``/``ne``/``lt``/``le``/``gt``/``ge``.
            name: The column being compared.
            value: The literal it is compared against.

        Returns:
            The exact number of surviving rows, or None when the comparison
            cannot be evaluated on this column's type.
        """
        key = (op, name, value)
        if key not in self._valuecount_cache:
            from batcher.io.source import inmemory_aggregates

            self._valuecount_cache[key] = inmemory_aggregates.column_predicate_count(
                self._build_column, op, name, value
            )
        return self._valuecount_cache[key]

    def statistics(self):
        """EXACT per-column min/max/null-count over the ordered columns, computed once.

        An in-memory relation is immutable, so its column bounds are exact and constant; the
        one vectorized pass (memoized per instance) lets Kyber answer an unfiltered
        ``MIN``/``MAX`` from metadata on every subsequent run — the learned-metadata moat a
        static optimizer can't match. See `io.inmemory_stats` for the computation. The pass
        is O(rows), so it pays for itself only on a relation queried more than once;
        `zone_maps=False` reports the row count alone (see the constructor).

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
                >>> src.statistics().row_count
                3

        Returns:
            The relation's exact row count and per-column bounds.
        """
        if self._stats is None:
            rows = self.row_count()
            if not self._zone_maps:
                return SourceStatistics(row_count=rows, byte_size=self._resident_bytes())
            from batcher.io.source import inmemory_stats

            self._stats = dataclasses.replace(
                inmemory_stats.statistics(self._build_column, self._schema, rows),
                byte_size=self._resident_bytes(),
            )
        return self._stats

    def _resident_bytes(self) -> int:
        """What the batches actually hold, which this source alone knows for free.

        A `FileSource` reports its stored size here; the in-memory source reported nothing,
        so every consumer sizing from `byte_size` -- the byte-bounded map, the read-time
        prediction, the ordered-window bucket count -- fell back to a coarse
        `rows x type-width` guess. On a wide string column that guess is the optimizer's
        64-byte-per-string default against a real average an order of magnitude larger, and
        under-sizing is the direction that overruns a memory budget rather than wasting one.

        Deliberately paired with `content_byte_size` left **False**: the width estimator must
        keep its type-derived answer. `SourceStatistics.content_byte_size` records why --
        feeding it a sharper width re-tunes the broadcast threshold and was measured making
        TPC-H plans worse. This reports the size; it does not re-tune anything.

        Returns:
            The retained size of the resident batches, in bytes.
        """
        from batcher.plan.types.footprint import total_retained_bytes

        # Per buffer, not per batch: slices of one table each pin the whole parent, and
        # summing per batch charged it once per slice (sixteen slices, sixteen times).
        return total_retained_bytes(self._batches)

    def _widened(self, bi: int, name: str, col: pa.Array) -> pa.Array:
        """The widened (and cached) form of column `name` in batch `bi`, or `col` as-is."""
        target = self._targets.get(name)
        if target is None:
            return col
        key = (bi, name)
        arr = self._cache.get(key)
        if arr is None:
            from batcher.plan.types.layout import importable_array

            # `importable_array`, not `pc.cast`: it *is* `cast` for every ordinary widening,
            # and the hand-rolled rebuild for a list-view layout — which pyarrow's own cast
            # gets wrong, emitting a `list` whose offsets buffer is a slot short (see
            # `plan.types.layout`).
            arr = importable_array(col, target)
            self._cache[key] = arr
        return arr

    def _project(self, bi: int, b: pa.RecordBatch, projection: list[str] | None) -> pa.RecordBatch:
        if projection is None and not self._targets:
            return b
        names = projection if projection is not None else b.schema.names
        selected = b.select(names)
        if not self._targets:
            return selected
        arrays = [self._widened(bi, n, selected.column(j)) for j, n in enumerate(names)]
        return pa.RecordBatch.from_arrays(
            arrays, schema=_widen_schema(selected.schema, self._targets)
        )

    def read(self, projection: list[str] | None = None) -> list[pa.RecordBatch]:
        """Return the resident batches, projected (and widened) as asked.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2], "y": [3, 4]})])
                >>> src.read(["x"])[0].num_columns
                1

        Args:
            projection: Columns to produce. All columns when omitted.

        Returns:
            The source's batches. No copy is made beyond the projection itself.
        """
        # Memoized per projection: the batches never change, and re-projecting them is a
        # per-*batch* Python loop -- a select, a widening lookup and a rebuild for each one.
        # TPC-DS sf10's `inventory` registers as 1,084 batches, and that loop was ~27 ms of
        # every query reading it, re-run identically on each execution. Only the batch
        # wrappers are held; their columns are the source's own arrays (or the widened ones
        # `_cache` already keeps), so a hit costs no memory beyond the list.
        key = None if projection is None else tuple(projection)
        hit = self._read_cache.get(key)
        if hit is None:
            hit = ImportedBatches(
                [self._project(i, b, projection) for i, b in enumerate(self._batches)]
            )
            if len(self._read_cache) >= _READ_CACHE_PROJECTIONS:
                self._read_cache.pop(next(iter(self._read_cache)))
            self._read_cache[key] = hit
        # A copy the caller may change, sharing the memo's import into the engine: a query after
        # the first then crosses the FFI with one object instead of every array (`imported`).
        return hit.copy_shared()

    def iter_batches(self, projection: list[str] | None = None) -> Iterator[pa.RecordBatch]:
        """Yield the resident batches one at a time.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> src = InMemorySource([pa.record_batch({"x": [1, 2, 3]})])
                >>> next(src.iter_batches()).num_rows
                3

        Args:
            projection: Columns to produce. All columns when omitted.

        Returns:
            An iterator over the source's batches.
        """
        for i, b in enumerate(self._batches):
            yield self._project(i, b, projection)

    def row_count(self) -> int | None:
        """The exact number of resident rows.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> InMemorySource([pa.record_batch({"x": [1, 2, 3]})]).row_count()
                3

        Returns:
            The summed row count of every batch.
        """
        if self._row_count is None:
            self._row_count = sum(b.num_rows for b in self._batches)
        return self._row_count

    def identity(self) -> str:
        """A shape-based key (schema + size) — in-memory data has no cross-run identity.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> InMemorySource([pa.record_batch({"x": [1]})]).identity()[:4]
                'mem:'

        Returns:
            A key the optimizer's shape-keyed metadata is stored under. Two
            different relations of the same schema and size collide on it, which
            is why `stable_stats_identity` is False.
        """
        # In-memory data has no stable cross-run identity; key by schema + size.
        if self._identity is None:
            self._identity = f"mem:{self._schema}:{self.row_count()}"
        return self._identity

    def splits(self, target_size: int | None = None) -> list[Split]:  # noqa: ARG002
        """One `WholeSourceSplit` — resident batches are not re-partitioned for reading.

        Examples:
            .. doctest::

                >>> import pyarrow as pa
                >>> from batcher.io import InMemorySource
                >>> len(InMemorySource([pa.record_batch({"x": [1]})]).splits())
                1

        Args:
            target_size: Ignored — the batches are already in memory, so there is
                nothing to size a read against.

        Returns:
            A single split wrapping this source.
        """
        return [WholeSourceSplit(self)]
