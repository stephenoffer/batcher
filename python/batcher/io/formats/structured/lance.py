"""Lance format — columnar, random-access read + write via `pylance` (lance).

Lance is a columnar table format built for fast random access and vector search.
`LanceSource` reads a `lance.LanceDataset` as Arrow with projection and predicate
pushdown, exposing *fragment-level* splits — one `LanceFragmentSplit` per dataset
fragment — so a distributed read scans only its assigned fragment. Unlike Parquet,
Lance is designed for cheap random row access (``take``), which Batcher uses for
point lookups; bulk scans here are the streaming path.

All `lance` imports are deferred — importing this module never requires the
optional dependency. A missing dependency raises `BackendError` with a
``pip install 'batcher-engine[lance]'`` hint.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pyarrow as pa

from batcher._internal.errors import BackendError, PlanError
from batcher._internal.optional import require
from batcher.io.formats.base import SINKS, SOURCES
from batcher.io.manifest import WriteManifest, WrittenFile
from batcher.io.splits import Split

__all__ = [
    "LanceFragmentSplit",
    "LanceSink",
    "LanceSource",
    "lance_create_vector_index",
    "lance_vector_search",
]


def _require_lance() -> Any:
    """Import and return the `lance` module or raise `BackendError`."""
    return require("lance", feature="Lance", provides="pylance", extra="lance")


def lance_vector_search(
    uri: str,
    query: Any,
    *,
    column: str = "embedding",
    k: int = 10,
    columns: list[str] | None = None,
    filter: str | None = None,
    nprobes: int | None = None,
    refine_factor: int | None = None,
    exact: bool = False,
) -> pa.Table:
    """Nearest-neighbor search over a Lance vector column, approximate unless `exact`.

    Returns the `k` rows nearest to `query` (a 1-D vector), with a ``_distance``
    column, using the column's ANN index when one exists (else a brute-force scan).
    `filter` is a SQL predicate applied alongside the search (pre/post-filtering is
    Lance's choice); `nprobes`/`refine_factor` trade recall for latency. `exact` passes
    ``use_index=False``, so Lance scans every vector even when an index exists, and the
    index-only knobs are refused with it rather than ignored.
    """
    import numpy as np

    if exact and (nprobes is not None or refine_factor is not None):
        raise PlanError(
            "vector_search(exact=True) scans every vector without the ANN index, so "
            "nprobes= and refine_factor= (index tuning knobs) have no meaning; drop them "
            "or search with exact=False"
        )
    lance = _require_lance()
    nearest: dict[str, Any] = {"column": column, "q": np.asarray(query, dtype=np.float32), "k": k}
    if exact:
        nearest["use_index"] = False
    if nprobes is not None:
        nearest["nprobes"] = nprobes
    if refine_factor is not None:
        nearest["refine_factor"] = refine_factor
    dataset = lance.LanceDataset(uri)
    return dataset.to_table(columns=columns, nearest=nearest, filter=filter)


def lance_create_vector_index(
    uri: str,
    column: str,
    *,
    index_type: str = "IVF_PQ",
    metric: str = "L2",
    replace: bool = True,
    **index_kwargs: Any,
) -> None:
    """Build an ANN index on a Lance vector `column` (IVF_PQ by default).

    `index_kwargs` (e.g. ``num_partitions``, ``num_sub_vectors``) pass through to
    Lance's ``create_index``; pass them to tune the index to the dataset size.
    """
    lance = _require_lance()
    dataset = lance.LanceDataset(uri)
    dataset.create_index(
        column, index_type=index_type, metric=metric, replace=replace, **index_kwargs
    )


# Per-process cache: uri -> (dataset, {fragment_id: fragment}). A worker opens a
# Lance dataset once and reuses the id→fragment index across the splits it reads,
# instead of reopening + linear-scanning per read (which would be O(fragments^2)).
_LANCE_FRAGMENTS: dict[str, tuple[Any, dict[int, Any]]] = {}
_LANCE_CACHE_MAX = 8


def _lance_fragments(uri: str) -> tuple[Any, dict[int, Any]]:
    cached = _LANCE_FRAGMENTS.get(uri)
    if cached is None:
        dataset = _require_lance().LanceDataset(uri)
        index = {frag.fragment_id: frag for frag in dataset.get_fragments()}
        if len(_LANCE_FRAGMENTS) >= _LANCE_CACHE_MAX:
            _LANCE_FRAGMENTS.clear()
        cached = (dataset, index)
        _LANCE_FRAGMENTS[uri] = cached
    return cached


def _lance_filter(base: str | None, predicate: dict | None) -> str | None:
    """Combine a ctor SQL filter string with a Kyber-pushed predicate IR.

    Lance scanners take a SQL-style filter string, so the pushable subset of the
    predicate translates via `to_sql_where`; both filters are AND-combined.
    """
    extra = None
    if predicate is not None:
        from batcher.io.predicate import to_sql_where

        extra = to_sql_where(predicate)
    parts = [p for p in (base, extra) if p]
    return " AND ".join(f"({p})" for p in parts) if parts else None


@dataclass(frozen=True, slots=True)
class LanceFragmentSplit:
    """One fragment of a Lance dataset, scanned in isolation on a worker.

    Carries only ``(uri, fragment_id, predicate)`` so it pickles cheaply; `read`
    reopens the dataset and scans just that fragment with the pushed-down filter.
    """

    uri: str
    fragment_id: int
    predicate: str | None = None

    def _fragment(self) -> Any:
        # Open the dataset + index its fragments by id ONCE per worker (cached),
        # not per read — a per-read reopen+linear-scan would be O(fragments^2).
        _, index = _lance_fragments(self.uri)
        frag = index.get(self.fragment_id)
        if frag is None:
            raise BackendError(f"Lance fragment {self.fragment_id} not found in {self.uri!r}")
        return frag

    def schema(self) -> pa.Schema:
        return self._fragment().schema

    def read(
        self, projection: list[str] | None = None, predicate: dict | None = None
    ) -> list[pa.RecordBatch]:
        flt = _lance_filter(self.predicate, predicate)
        return self._fragment().scanner(columns=projection, filter=flt).to_table().to_batches()

    def iter_batches(
        self, projection: list[str] | None = None, predicate: dict | None = None
    ) -> Iterator[pa.RecordBatch]:
        flt = _lance_filter(self.predicate, predicate)
        yield from self._fragment().scanner(columns=projection, filter=flt).to_batches()

    def row_count(self) -> int | None:
        return self._fragment().count_rows()

    def identity(self) -> str:
        return f"lance:{self.uri}:frag{self.fragment_id}"


@SOURCES.register("lance")
class LanceSource:
    """A Lance dataset read as Arrow with projection + predicate pushdown.

    Args:
        uri: The dataset root (local path or cloud URI).
        predicate: Optional SQL-style filter string pushed down to the Lance
            scanner (e.g. ``"x > 10 AND y = 'a'"``).
    """

    # Predicate pushdown: Kyber's pushed predicate → a Lance SQL filter string
    # (combined with any constructor `predicate`).
    supports_predicate = True

    __slots__ = ("_predicate", "_uri")

    def __init__(self, uri: str, *, predicate: str | None = None) -> None:
        self._uri = uri
        self._predicate = predicate

    def _dataset(self) -> Any:
        lance = _require_lance()
        try:
            return lance.LanceDataset(self._uri)
        except Exception as exc:
            raise BackendError(f"failed to open Lance dataset {self._uri!r}: {exc}") from exc

    def schema(self) -> pa.Schema:
        return self._dataset().schema

    def read(
        self, projection: list[str] | None = None, predicate: dict | None = None
    ) -> list[pa.RecordBatch]:
        flt = _lance_filter(self._predicate, predicate)
        return self._dataset().scanner(columns=projection, filter=flt).to_table().to_batches()

    def iter_batches(
        self, projection: list[str] | None = None, predicate: dict | None = None
    ) -> Iterator[pa.RecordBatch]:
        flt = _lance_filter(self._predicate, predicate)
        yield from self._dataset().scanner(columns=projection, filter=flt).to_batches()

    def row_count(self) -> int | None:
        """The exact row count from the Lance manifest, honoring the source's own filter.

        `count_rows` reads the manifest (no scan) and accepts the constructor `predicate`, so
        a source built with ``predicate=`` reports its *filtered* cardinality. Passing the
        filter is a correctness requirement, not an optimization: `row_count()` seeds an EXACT
        `SourceStatistics`, from which a terminal ``count()`` may be answered without
        executing — so an unfiltered count here would answer ``count()`` for a predicated
        source with the whole dataset's size, an exact-looking result that is simply wrong.

        Kyber's separately pushed *read-time* predicates are not baked into the source and are
        correctly excluded, exactly as a Scan leaf's statistics describe the base relation.
        """
        return self._dataset().count_rows(self._predicate)

    def identity(self) -> str:
        return f"lance:{self._uri}"

    def splits(self, target_size: int | None = None) -> list[Split]:  # noqa: ARG002
        fragments = self._dataset().get_fragments()
        return [LanceFragmentSplit(self._uri, f.fragment_id, self._predicate) for f in fragments]


@SINKS.register("lance")
class LanceSink:
    """Write a Lance dataset.

    Args:
        mode: ``"create"`` (default), ``"append"``, or ``"overwrite"`` — passed
            through to ``lance.write_dataset``.
    """

    __slots__ = ("mode",)

    #: Every mode commits to one transactional manifest, so no mode can take two shards: the
    #: distributed writer refuses a multi-shard Lance write before any shard runs, rather
    #: than letting shard 0 commit while the others raise.
    destructive_modes: frozenset[str] = frozenset({"create", "append", "overwrite"})
    #: Each shard commits as it writes, so writing one again adds its rows again.
    unretryable_modes: frozenset[str] = frozenset({"append"})

    def __init__(self, mode: str = "create") -> None:
        self.mode = mode

    def write(self, table: pa.Table, path: str) -> WrittenFile:
        """Write `table` as a Lance dataset rooted at `path`."""
        lance = _require_lance()
        try:
            lance.write_dataset(table, path, mode=self.mode)
        except Exception as exc:
            raise BackendError(f"failed to write Lance dataset {path!r}: {exc}") from exc
        return WrittenFile(path=path, rows=table.num_rows, bytes=0)

    def commit(self, manifest: WriteManifest, path: str) -> None:  # noqa: ARG002 (no-op)
        """Finalize the write — nothing to do, because Lance already published it.

        `ds.write(...)` calls `commit` on every sink unconditionally, after merging the
        shards' manifests. Every other format writer inherits a `commit` from `FileSink`;
        this sink cannot, because `FileSink` writes a *file handle* and a Lance dataset is a
        directory that `lance.write_dataset` owns end to end. Without this method the write
        raised ``AttributeError: 'LanceSink' object has no attribute 'commit'`` **after
        writing the data**, so every `format="lance"` write failed while leaving a valid
        dataset on disk.

        There is deliberately no `_SUCCESS` marker, which is what `FileSink.commit` publishes
        to distinguish a complete output directory from a half-written one. A Lance dataset
        already carries its own transactional manifest — a version is visible only once it is
        committed — so the marker would add nothing and would put a foreign file inside a
        directory whose layout Lance defines.

        Args:
            manifest: Every file the write produced, merged across shards.
            path: The dataset root that was written.
        """
        return

    def write_partitioned(
        self,
        table: pa.Table,
        path: str,
        *,
        partition_by: list[str] | None = None,
        file_index: int = 0,
    ) -> list[WrittenFile]:
        """One shard of a partitioned or distributed write.

        Declines the two shapes it cannot honour, with a message naming the alternative,
        rather than letting the caller hit ``AttributeError: 'LanceSink' object has no
        attribute 'write_partitioned'`` — which is what a `partition_by=` or
        `distributed=True` Lance write raised, from inside a Ray task, after three retries.

        `partition_by` is a Hive directory layout, and a Lance dataset is a single
        self-describing directory with its own fragment layout; nesting one per key would
        produce N datasets rather than one partitioned dataset. A concurrent multi-shard
        write is declined for a sharper reason: every shard would commit to the same
        transactional manifest, and the outcome of that race is the dataset's business, not
        something this sink can promise. Write from one worker, or give each shard its own
        path and read the directory back as one relation.

        Args:
            table: This shard's rows.
            path: The dataset root.
            partition_by: Hive partition columns, if the caller asked for any.
            file_index: This shard's index within the write.

        Returns:
            The single written dataset, when there is exactly one shard and no partitioning.

        Raises:
            BackendError: If partitioning was requested, or this is not the only shard.
        """
        if partition_by:
            raise BackendError(
                "Lance does not support partition_by: a Lance dataset is one self-describing "
                "directory, so a Hive layout would write a separate dataset per key. Write "
                "the whole dataset and use a filter on read, or write each partition to its "
                "own path yourself."
            )
        if file_index != 0:
            raise BackendError(
                "a Lance write cannot be sharded: every shard would commit to the same "
                "transactional manifest. Write it from one worker (`distributed=False`), or "
                "write each shard to its own path under a directory and read the directory "
                "back as one relation."
            )
        return [self.write(table, path)]
