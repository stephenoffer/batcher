"""An in-memory source's batches, with their import into the engine made once and reused.

Layer 2 (`io`). A source held in memory crosses into the engine on every query: pyarrow exports
each batch through the Arrow C data interface and the engine imports it, array by array, with
the GIL held. Nothing about those batches changes between queries. Measured on TPC-H sf10 held
in memory on a 45-core node, that crossing and its setup took 2-9.5 ms of each query, 5.3 ms of
q6's 23.6, where `lineitem` arrives as 490 batches.

`InMemorySource.read` returns an `ImportedBatches`. To every caller it is the list of batches
it always was, and it pickles as itself without its import. The executor alone asks it for
`engine_relation()`: the batches imported into the engine (`ImportedRelation`), built on first
use and shared by every later read of the same projection, so a query after the first passes one
object instead of re-importing every array. A list that no longer holds exactly the batches it
was read with answers `None`, and the executor passes the batches themselves, as before.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa

__all__ = ["ImportedBatches", "engine_sources"]


class _Import:
    """The engine-side relation every copy of one memoized read shares."""

    __slots__ = ("ids", "relation")

    def __init__(self, batches: list[pa.RecordBatch]) -> None:
        # The batches are held alive by the read's memo, so no other object can take one of
        # these ids while the memo lives.
        self.ids = tuple(map(id, batches))
        self.relation: Any = None


class ImportedBatches(list):
    """A read's batches, which can also hand the executor their import into the engine.

    Args:
        batches: The batches of one read.
        shared: The import every copy of this read shares; a new one when omitted.
    """

    __slots__ = ("_import",)

    def __init__(self, batches: list[pa.RecordBatch], shared: _Import | None = None) -> None:
        super().__init__(batches)
        self._import = shared if shared is not None else _Import(batches)

    def __reduce__(self) -> tuple[type, tuple[list[pa.RecordBatch]]]:
        """Pickle as itself, to be imported afresh wherever it is unpickled.

        An import is a handle into one process's engine, so it never travels; the batches do,
        and the copy builds its own on first use. Pickling as a plain list instead broke the
        source's read memo on a Ray worker, which unpickled its entries as lists.
        """
        return (ImportedBatches, (list(self),))

    def copy_shared(self) -> ImportedBatches:
        """A copy a caller may change, still sharing this read's import.

        Returns:
            A new list of the same batches.
        """
        return ImportedBatches(self, self._import)

    def engine_relation(self) -> Any | None:
        """These batches imported into the engine, or `None` to pass them as a list.

        Returns:
            The shared `ImportedRelation`, built on first use; `None` when the list has changed
            since it was read or the engine has no such relation.
        """
        shared = self._import
        if tuple(map(id, self)) != shared.ids:
            return None
        if shared.relation is None:
            from batcher._internal.native import engine_or_none

            make = getattr(engine_or_none(), "ImportedRelation", None)
            if make is None:
                return None
            shared.relation = make(list(self))
        return shared.relation


def engine_sources(sources: list[list[pa.RecordBatch]]) -> list[Any]:
    """Each source as the engine should receive it: its import where it has one, else its list.

    Args:
        sources: The batches of each scanned source, in source-id order.

    Returns:
        A list of the same length, each entry a batch list or an `ImportedRelation`.
    """
    out: list[Any] = []
    for batches in sources:
        relation = batches.engine_relation() if isinstance(batches, ImportedBatches) else None
        out.append(batches if relation is None else relation)
    return out
