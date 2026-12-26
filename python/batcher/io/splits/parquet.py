"""Parquet-dataset split locators — row groups, the footer cache, the fragment index.

`RowGroupSplit` is the finest distributed-read granularity Batcher has: a worker
reads only its assigned row-groups of one file (a single object-store range read).
The footer cache and the `pyarrow.dataset` fragment index live here because both
exist for the same reason — a worker reading many slices of one file (or one
dataset) must never re-read the metadata it already has. `fragment_index` is shared
with the lakehouse connectors, whose tables are Parquet datasets underneath.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from batcher._internal.logging import note_suppressed
from batcher.config.env import env_int
from batcher.io.splits.base import Split
from batcher.io.stats.file_identity import FileMetaCache, file_identity

__all__ = [
    "FileKeyBounds",
    "RowGroupSplit",
    "file_key_bounds",
    "footer_column_bytes",
    "fragment_index",
    "parquet_row_group_splits",
]


# Per-process LRU of ``key -> (dataset, {fragment_path: fragment})``. A worker
# lists/opens a dataset ONCE and reuses the path→fragment index across all the
# splits it reads, instead of re-listing the whole dataset on every read (which
# would be O(files^2) over a per-file-split read — catastrophic at scale).
_FRAGMENT_INDEX_CACHE: OrderedDict[Any, tuple[Any, dict[str, Any]]] = OrderedDict()
_FRAGMENT_CACHE_MAX = 8


def fragment_index(key: Any, build_dataset: Any) -> tuple[Any, dict[str, Any]]:
    """Return ``(dataset, {fragment_path: fragment})`` for `key`, building once.

    `build_dataset` is a zero-arg callable returning a `pyarrow.dataset.Dataset`.
    The index is cached per process so each worker lists the dataset a single time
    regardless of how many of its fragments it reads. The cache is a bounded **LRU**:
    a hit marks the entry most-recently-used, and an insert past the bound evicts only
    the least-recently-used entry — so a worker cycling through more than
    `_FRAGMENT_CACHE_MAX` tables keeps its hot ones resident instead of dropping the
    whole cache (the old clear-all forced an O(files) re-list of every live table).
    """
    cached = _FRAGMENT_INDEX_CACHE.get(key)
    if cached is not None:
        _FRAGMENT_INDEX_CACHE.move_to_end(key)  # most-recently-used
        return cached
    dataset = build_dataset()
    index = {frag.path: frag for frag in dataset.get_fragments()}
    cached = (dataset, index)
    _FRAGMENT_INDEX_CACHE[key] = cached  # appended as most-recently-used
    while len(_FRAGMENT_INDEX_CACHE) > _FRAGMENT_CACHE_MAX:
        _FRAGMENT_INDEX_CACHE.popitem(last=False)  # evict least-recently-used
    return cached


def _parquet_footer(path: str, fs: Any | None = None):
    """The Parquet `FileMetaData` for `path`, read once per *version* and cached.

    Reading the footer (row-group offsets, schema) is a ~100ms object-store round trip;
    a worker reads many row-group splits of the same file, so caching the footer turns
    N footer reads into one.

    Pass `fs` whenever the caller already has the filesystem the file was listed through —
    the driver planning a whole dataset's splits always does. Without it the identity probe
    below resolves a filesystem *per file*, and the instance it resolves is not the one that
    listed the directory, so it holds none of the sizes and mtimes that listing already
    fetched: every file then costs a fresh backend lookup plus a real `get_file_info`, which
    is a syscall locally and a HEAD request per file on an object store. Over 4,096 local
    files that was 38 ms against 1.8 ms — and on S3 it is an O(files) round-trip sweep on
    the driver for information the listing had already paid for.

    Keyed on the file's identity — `(path, size, mtime)` — not on the path. The path
    alone was justified by "Parquet is write-once", which holds for an immutable lake and
    not for a pipeline re-run: `FileSink` writes deterministic names, so a job overwrites
    its own output, and a path-keyed footer then describes the *previous* file. That is
    not a stale file but stale metadata about a new one — row-group offsets from the old
    footer index into the middle of the new bytes (`RowGroupSplit` passes this metadata
    straight to `ParquetFile`), and a cached row count answers a `count()` that
    `collect()` then contradicts.

    A file that cannot be stat-ed is read uncached rather than cached under a token that
    could not detect its changing.
    """
    identity = file_identity(path, fs)
    if identity is None:
        return _read_footer(path, fs)
    hit = _FOOTERS.get(identity)
    if hit is None:
        hit = _read_footer(identity[0], fs)
        # Weighed by row groups: that is what makes the footer's resident size, and it is
        # what lets a small-file corpus keep every footer for the cost of a few wide ones.
        _FOOTERS.put(identity, hit, weight=int(getattr(hit, "num_row_groups", 1) or 1))
    return hit


#: Row groups the footer cache may hold. Weighed by row-group count rather than entries,
#: because a `FileMetaData` is not a fixed-size thing — see `FileMetaCache`. Sized so a full
#: planning pass at the per-file-sweep ceiling (10,000 files) stays resident for the workers
#: that then read the same files, with ample room for the small-file corpus this serves:
#: a million single-row-group files cost what a few thousand wide ones do. It was 1,024
#: *entries*, an order of magnitude below the one pass guaranteed to fill it.
#: Env-overridable for a process reading unusually wide files.
_MAX_CACHED_ROW_GROUPS = env_int("BATCHER_FOOTER_CACHE_ROW_GROUPS", 262144, floor=1)

_FOOTERS = FileMetaCache(_MAX_CACHED_ROW_GROUPS)

#: Planned splits per `(file identity, target size, predicate)`. Weighed by split count, the
#: same way `_FOOTERS` is weighed by row groups and for the same reason: what makes this
#: resident is how finely a file was cut, not how many files there are. Bounded at the same
#: figure, since one split per row group is the finest cut this produces.
_SPLITS = FileMetaCache(_MAX_CACHED_ROW_GROUPS)


def _read_footer(path: str, fs: Any | None = None):
    import pyarrow.parquet as pq

    if fs is None:
        from batcher.io.filesystem import resolve_filesystem

        fs = resolve_filesystem(path)
    with fs.open_partial(path) as fh:
        return pq.ParquetFile(fh).metadata


@dataclass(frozen=True, slots=True)
class FileKeyBounds:
    """One file's footer extent in one column: the key range a key-range split relies on."""

    path: str
    lo: Any
    hi: Any
    rows: int
    nbytes: int
    #: NULLs in the column, or None when a footer did not record the count.
    nulls: int | None = 0


def file_key_bounds(files: list[str], column: str, fs: Any) -> list[FileKeyBounds] | None:
    """Each file's min/max of `column` from its footer, in file order, or None if unknown.

    Read from the same footer cache split planning fills, concurrently for a remote store,
    so on a table the query is about to read this costs no round trip at all. None when any
    file lacks the column or a row group lacks a recorded statistic for it: a range the
    footer does not bound cannot be used to decide which rows a file might hold.
    """
    from batcher.io._concurrent import read_each_file

    def _one(filesystem: Any, path: str) -> FileKeyBounds | None:
        return _from_footer(
            path, filesystem, ("key_bounds", column), lambda m: _key_bounds(m, path, column)
        )

    try:
        bounds = read_each_file(fs, list(files), _one)
    except Exception as exc:
        note_suppressed("io", "read parquet footers for key bounds", exc)
        return None
    return None if any(b is None for b in bounds) else bounds


def _key_bounds(meta: Any, path: str, column: str) -> FileKeyBounds | None:
    """One file's extent in `column` from its footer, or None when the footer does not bound it."""
    names = meta.schema.names
    if column not in names:
        return None
    ci = names.index(column)
    lo = hi = None
    nbytes = 0
    nulls: int | None = 0
    for rg in range(meta.num_row_groups):
        group = meta.row_group(rg)
        nbytes += group.total_byte_size
        stats = group.column(ci).statistics
        if group.num_rows == 0:
            continue
        if stats is None or not stats.has_min_max:
            return None
        lo = stats.min if lo is None else min(lo, stats.min)
        hi = stats.max if hi is None else max(hi, stats.max)
        count = stats.null_count if stats.has_null_count else None
        nulls = None if nulls is None or count is None else nulls + count
    return FileKeyBounds(path, lo, hi, meta.num_rows, nbytes, nulls)


def _column_totals(meta: Any) -> dict[str, int]:
    """Uncompressed bytes of each column across one file's row groups, from its footer."""
    names = meta.schema.names
    totals: dict[str, int] = {}
    for rg in range(meta.num_row_groups):
        group = meta.row_group(rg)
        for ci in range(group.num_columns):
            name = names[ci] if ci < len(names) else group.column(ci).path_in_schema
            totals[name] = totals.get(name, 0) + group.column(ci).total_uncompressed_size
    return totals


#: What `file_key_bounds` and `footer_column_bytes` derive from each footer, per
#: `(file identity, what)`. The footer itself is cached, but the walk over its row groups was
#: not, and the aligned route asks again for every candidate plan it weighs: on 8 dist8n
#: nodes at TPC-H SF1000 the driver spent 23 s of the suite in the key-bounds walk and 10 s
#: in the column-size walk with every worker idle, 1,000 files of 49 row groups a call.
#: Keyed on the file's identity like the footer, so an overwritten file is walked afresh.
_DERIVED = FileMetaCache(_MAX_CACHED_ROW_GROUPS)


def _from_footer(path: str, fs: Any, what: tuple, derive: Callable[[Any], Any]) -> Any:
    """`derive(footer)` for `path`, computed once per version of the file."""
    identity = file_identity(path, fs)
    if identity is None:
        return derive(_read_footer(path, fs))
    key = (identity, what)
    hit = _DERIVED.get(key)
    if hit is None:
        hit = (derive(_parquet_footer(path, fs)),)  # boxed: a derived None is an answer too
        _DERIVED.put(key, hit)
    return hit[0]


def footer_column_bytes(files: list[str], fs: Any, sample: int = 4) -> dict[str, int] | None:
    """Estimated uncompressed bytes per column across `files`, from a sample of footers.

    A column's share of a table is nothing like its share of the columns: TPC-H
    `customer`'s comment is a third of its bytes and its segment a twentieth. Reads at most
    `sample` footers (cached ones cost nothing) and scales their per-column totals by the
    file count, which is exact for files written by one writer and close for any other.
    """
    if not files:
        return None
    picked = files[:: max(1, len(files) // sample)][:sample]
    totals: dict[str, int] = {}
    try:
        for path in picked:
            for name, size in _from_footer(path, fs, ("column_bytes",), _column_totals).items():
                totals[name] = totals.get(name, 0) + size
    except Exception as exc:
        note_suppressed("io", "read parquet footers for column sizes", exc)
        return None
    scale = len(files) / len(picked)
    return {name: int(total * scale) for name, total in totals.items()}


@dataclass(frozen=True, slots=True)
class RowGroupSplit:
    """A contiguous run of Parquet row-groups within one file.

    The finest distributed-read granularity for Parquet: a worker reads only its
    assigned row-groups (a single S3 range read), not the whole file. `rows` is the
    footer-derived row count captured when the split was built, so balancing the
    splits never re-opens the file just to count.

    Examples:
        .. doctest::

            >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
            >>> split = RowGroupSplit("big.parquet", (0, 1), rows=2048)  # doctest: +SKIP
            >>> split.row_count()  # from the captured footer count  # doctest: +SKIP
            2048
    """

    path: str
    row_groups: tuple[int, ...]
    rows: int | None = None
    #: The run's uncompressed bytes from the footer (`total_byte_size`), captured with
    #: `rows` so assignment can balance decode work rather than row counts: a row of a wide
    #: table costs more to read than a row of a narrow one. `None` when not known.
    nbytes: int | None = None

    def _file(self) -> Any:
        import pyarrow.parquet as pq

        from batcher.io.filesystem import ensure_io_threads, resolve_filesystem

        ensure_io_threads()
        fs = resolve_filesystem(self.path)
        footer = _parquet_footer(self.path)
        # Pass the cached footer so opening this row-group reader does NOT re-read the
        # Parquet metadata from object storage. A worker reads several row-group splits
        # of one file; re-reading the footer per split is ~100ms each on S3 (the
        # dominant distributed-scan overhead). The footer is immutable, so sharing it
        # is safe; only a fresh data stream is opened per read.
        #
        # Prefer the native `(fs, path)` target: reading through a Python handle serializes
        # pyarrow's per-column decode threads (the `_read_table` finding — 2,831 vs 1,653 ms
        # for a 4-column read), and this per-split reader is the primary distributed fallback.
        # `pre_buffer` coalesces the column-chunk byte ranges into a few large asynchronous
        # object-store reads instead of one small GET per (column, row-group). Result-invariant.
        target = fs.native_read_target(self.path)
        if target is not None:
            pafs, in_path = target
            return pq.ParquetFile(in_path, filesystem=pafs, metadata=footer, pre_buffer=True)
        return pq.ParquetFile(fs.open(self.path), metadata=footer, pre_buffer=True)

    def schema(self) -> pa.Schema:
        """The file's schema, from the cached footer (no data scan).

        Examples:
            .. doctest::

                >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
                >>> RowGroupSplit("big.parquet", (0,)).schema().names  # doctest: +SKIP
                ['id', 'ts']

        Returns:
            The Arrow schema of the file this split slices.
        """
        return self._file().schema_arrow

    def read(
        self, projection: list[str] | None = None, predicate: dict | None = None
    ) -> list[pa.RecordBatch]:
        """Read only this split's row-groups, filtering before the shuffle.

        Examples:
            .. doctest::

                >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
                >>> split = RowGroupSplit("big.parquet", (0, 1))  # doctest: +SKIP
                >>> len(split.read(["id"]))  # doctest: +SKIP
                2

        Args:
            projection: Columns to read. All columns when omitted.
            predicate: A filter applied to the decoded rows, so fewer rows cross
                the network. The engine re-checks it regardless.

        Returns:
            The batches of this split's row-groups.
        """
        table = self._file().read_row_groups(list(self.row_groups), columns=projection)
        if predicate is not None:
            from batcher.io.predicate import to_pyarrow_expression

            expr = to_pyarrow_expression(predicate)
            if expr is not None:
                table = table.filter(expr)  # reduce rows before the shuffle
        return table.to_batches()

    def iter_batches(self, projection: list[str] | None = None) -> Iterator[pa.RecordBatch]:
        """Stream this split's row-groups batch by batch.

        Examples:
            .. doctest::

                >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
                >>> split = RowGroupSplit("big.parquet", (0,))  # doctest: +SKIP
                >>> next(split.iter_batches()).num_rows  # doctest: +SKIP
                1024

        Args:
            projection: Columns to read. All columns when omitted.

        Returns:
            An iterator over the split's batches.
        """
        yield from self._file().iter_batches(row_groups=list(self.row_groups), columns=projection)

    def row_count(self) -> int | None:
        """The split's exact rows — the captured count, else summed from the footer.

        Examples:
            .. doctest::

                >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
                >>> RowGroupSplit("big.parquet", (0, 1), rows=2048).row_count()  # doctest: +SKIP
                2048

        Returns:
            The exact number of rows in this split's row-groups.
        """
        if self.rows is not None:
            return self.rows
        meta = self._file().metadata
        return sum(meta.row_group(i).num_rows for i in self.row_groups)

    def identity(self) -> str:
        """The ``parquet:path:rg<ids>`` key naming this run of row-groups.

        Examples:
            .. doctest::

                >>> from batcher.io import RowGroupSplit  # doctest: +SKIP
                >>> RowGroupSplit("big.parquet", (0, 1)).identity()  # doctest: +SKIP
                'parquet:big.parquet:rg0,1'

        Returns:
            A key that distinguishes this split from the file's other row-groups.
        """
        return f"parquet:{self.path}:rg{','.join(map(str, self.row_groups))}"


def parquet_row_group_splits(
    path: str, target_size: int | None, predicate: dict | None = None, fs: Any | None = None
) -> list[Split]:
    """Build `RowGroupSplit`s for a single Parquet file, dropping the ones that cannot match.

    `predicate` prunes at **plan** time, from the footer this function already reads. That is a
    different thing from the row-group pruning the reader does at read time, and a strictly
    better one: a row-group eliminated here never becomes a `Split`, so it is never balanced,
    never shipped to a worker, and never *opened*. A file whose every row-group is ruled out
    returns **no splits at all** and drops out of the query entirely — the task is never created.

    Sound by construction: `file_prune_mask` drops a row-group only when its recorded bounds
    *prove* it holds no matching row, and anything unknown (a missing statistic, an
    unrepresentable predicate) keeps it. The engine's `Filter` re-checks every surviving row
    regardless, so an over-broad survivor set only costs I/O; an over-narrow one would lose rows,
    and cannot happen.
    """
    # The cached footer avoids re-reading the metadata here AND on the worker that later
    # reads these splits (a ~100ms object-store round trip per call); see `_parquet_footer`,
    # which also explains why `fs` is worth threading down from a caller that has one.
    #
    # The *splits* are cached too, and separately, because the footer cache only removes the
    # I/O. Everything below it — decoding `.statistics` per row-group per predicate column,
    # building the manifest, packing the runs — is pure Python over the file's physical
    # layout, and it is redone on every query even though its inputs (an identified file, a
    # predicate, a target size) cannot have changed. On TPC-H sf1000 that is 49,000 row
    # groups across 1,000 files: **666 ms of driver time per query, with all 65 nodes idle**,
    # since no task can be submitted until the last split exists. Measured as 22% of a
    # 4.5-second `scan + group-by`, and a larger share of every smaller query.
    identity = file_identity(path, fs)
    key = None
    if identity is not None:
        key = (identity, target_size, _predicate_key(predicate))
        hit = _SPLITS.get(key)
        if hit is not None:
            # A fresh list of shared, frozen splits: `RowGroupSplit` is immutable, but the
            # list is not, and every caller here goes on to balance and slice it.
            return list(hit)

    meta = _parquet_footer(path, fs)
    targets = list(range(meta.num_row_groups))
    if predicate is not None:
        targets = _surviving_row_groups(meta, predicate)
        if not targets:
            if key is not None:
                _SPLITS.put(key, (), weight=1)
            return []  # provably no matching row in this file — do not create a task for it

    sizes = [meta.row_group(i).total_byte_size for i in range(meta.num_row_groups)]
    rows = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
    runs = _pack(targets, sizes, target_size)
    # Carry the footer-derived row count and byte size so balancing never re-opens the file.
    splits = [
        RowGroupSplit(path, run, sum(rows[i] for i in run), sum(sizes[i] for i in run))
        for run in runs
    ]
    if key is not None:
        _SPLITS.put(key, tuple(splits), weight=max(1, len(splits)))
    return splits


def _predicate_key(predicate: dict | None) -> str:
    """A stable cache key for a pushed-down predicate, or `""` for none.

    The predicate is the JSON IR, so it serializes; `default=repr` covers a node carrying a
    value JSON has no encoding for (a `Decimal`, a date) rather than raising. A predicate
    that cannot be keyed at all returns a value unequal to any other, which costs a cache
    miss and never a wrong hit -- the direction that matters, since a stale hit here would
    prune row groups against the wrong filter and silently lose rows.
    """
    if predicate is None:
        return ""
    try:
        import json

        return json.dumps(predicate, sort_keys=True, default=repr)
    except Exception:
        return f"<unkeyable {id(predicate)}>"


def _pack(targets: list[int], sizes: list[int], target_size: int | None) -> list[list[int]]:
    """Group `targets` (already pruned, ascending) into runs of ~`target_size` bytes.

    Only *adjacent surviving* groups are coalesced. Pruning can leave gaps, and a run must stay
    a contiguous row-group range for the reader — so a gap ends the run.
    """
    if not target_size:
        return [[i] for i in targets]
    runs: list[list[int]] = []
    current: list[int] = []
    total = 0
    for i in targets:
        if current and (i != current[-1] + 1 or total + sizes[i] > target_size):
            runs.append(current)
            current, total = [], 0
        current.append(i)
        total += sizes[i]
    if current:
        runs.append(current)
    return runs


def _surviving_row_groups(meta: Any, predicate: dict) -> list[int]:
    """The row-groups whose footer statistics do not rule them out.

    Shapes the per-row-group stats into the very same **add-action layout** a lakehouse
    transaction log publishes (``path | num_records | min.<col> | max.<col> | null_count.<col>``)
    and hands them to `io.stats.file_skipping.file_prune_mask`. That evaluator is already
    vectorized over the file dimension, already three-valued-sound, and already tested — a
    Parquet footer is just another manifest, so it should not have a second zone-map
    implementation to keep in step with the first.
    """
    try:
        import pyarrow.compute as pc

        from batcher.io.stats.file_skipping import file_prune_mask

        columns = _columns_in(predicate)
        if not columns:
            return list(range(meta.num_row_groups))
        manifest = _row_group_manifest(meta, sorted(columns))
        if manifest is None:
            return list(range(meta.num_row_groups))
        mask = file_prune_mask(predicate, manifest)
        if mask is None:
            return list(range(meta.num_row_groups))
        keep = pc.fill_null(mask, True).to_pylist()
        return [i for i, k in enumerate(keep) if k]
    except Exception as exc:
        note_suppressed("io", "prune parquet row groups", exc)
        return list(range(meta.num_row_groups))  # a footer we cannot read prunes nothing


def _row_group_manifest(meta: Any, columns: list[str]) -> pa.Table | None:
    """Per-row-group bounds for `columns`, in the add-action layout `file_skipping` consumes."""
    # One name -> position map, then one lookup per wanted column. The `in names` test and
    # the `names.index(c)` that followed it were each a linear scan of the file's schema,
    # so building this map cost O(columns x file width) — the quadratic term that shows up
    # exactly on the wide Parquet files whose row-group pruning matters most.
    position = {name: i for i, name in enumerate(meta.schema.names)}
    wanted = {c: i for c in columns if (i := position.get(c)) is not None}
    if not wanted:
        return None

    n = meta.num_row_groups
    # ONE pass over the row groups, not one per column. `meta.row_group(i)` reads the footer
    # metadata for the group, and the loop below used to ask for it `1 + len(wanted)` times per
    # group — once for `num_records` and again inside every column's own loop. On a 16-column
    # file with seven predicate columns that is eight passes to read what one pass has in hand.
    #
    # The row-group handle is the part worth hoisting and the statistics are not: measured on
    # 196 row groups of `lineitem`, eight passes of `meta.row_group(i)` cost 0.9 ms against
    # 0.1 ms for one, while reading `.statistics` and decoding `.min`/`.max` cost 6.9 ms and is
    # unavoidable — the bounds are what the caller asked for. So this removes the pass count,
    # not the decode.
    records: list[int] = []
    lows: dict[str, list[Any]] = {name: [] for name in wanted}
    highs: dict[str, list[Any]] = {name: [] for name in wanted}
    nulls: dict[str, list[int | None]] = {name: [] for name in wanted}
    for i in range(n):
        group = meta.row_group(i)
        records.append(group.num_rows)
        for name, index in wanted.items():
            stats = group.column(index).statistics
            if stats is None or not getattr(stats, "has_min_max", False):
                lows[name].append(None)
                highs[name].append(None)
                nulls[name].append(None)
                continue
            low, high = stats.min, stats.max
            # A NaN bound is unordered; treat it as "unknown", which keeps the row-group.
            if _is_nan(low) or _is_nan(high):
                low = high = None
            lows[name].append(low)
            highs[name].append(high)
            nulls[name].append(
                stats.null_count if getattr(stats, "has_null_count", False) else None
            )

    data: dict[str, Any] = {
        "path": [str(i) for i in range(n)],
        "num_records": records,
    }
    for name in wanted:
        data[f"min.{name}"] = lows[name]
        data[f"max.{name}"] = highs[name]
        data[f"null_count.{name}"] = nulls[name]
    try:
        return pa.table(data)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        return None  # bounds that will not unify into one column type prune nothing


def _columns_in(node: Any, out: set[str] | None = None) -> set[str]:
    """Every column name the predicate IR reads. Walks the dict, so no node kind is missed."""
    out = set() if out is None else out
    if isinstance(node, dict):
        if node.get("e") == "col" and isinstance(node.get("name"), str):
            out.add(node["name"])
        for value in node.values():
            _columns_in(value, out)
    elif isinstance(node, list):
        for value in node:
            _columns_in(value, out)
    return out


def _is_nan(value: Any) -> bool:
    import math

    return isinstance(value, float) and math.isnan(value)
