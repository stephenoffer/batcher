"""Fold partial aggregates whose partitions disagree about a column's type.

A Python function infers its output types from the rows it is given. A partition holding one null
returns a pandas integer column as floats, and one holding nothing but nulls returns it with no
type at all. Single-node execution reconciles the batches before aggregating them, so the workers
have to agree on a schema too: the partial states of an integer sum and of a float sum have
different shapes, and combining them failed.

Agreeing ahead of time would cost every query a round trip, so each worker reports the schema it
aggregated and only the partitions that disagree with the common one are run again.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from typing import Any

import pyarrow as pa

from batcher._internal.native import engine
from batcher.io.schema.evolution import normalize_batch, unify_schemas
from batcher.plan.types import widen

__all__ = ["DriftingFold", "partial_of_mapped"]


def _aggregated_schema(schema: pa.Schema, group_keys: str, aggregates: str) -> pa.Schema:
    """The columns of `schema` the aggregate names, at the width the engine reads them."""
    spec = group_keys + aggregates
    return pa.schema(
        [pa.field(f.name, widen(f.type)) for f in schema if json.dumps(f.name) in spec]
    )


def partial_of_mapped(
    batches: list[pa.RecordBatch],
    group_keys: str,
    aggregates: str,
    target: pa.Schema | None = None,
) -> tuple[pa.RecordBatch, pa.Schema] | None:
    """Partial-aggregate one partition's mapped rows, on the worker that mapped them.

    Args:
        batches: The partition's rows, all of one schema.
        group_keys: The aggregate's group keys, as JSON.
        aggregates: The aggregate's items, as JSON.
        target: The schema the partitions agreed on, when this one has to be cast to it.

    Returns:
        The partial state and the schema it was computed from, or None for no rows.
    """
    batches = [b for b in batches if b.num_rows]
    if not batches:
        return None
    if target is not None:
        batches = [normalize_batch(b, target) for b in batches]
    state = engine().partial_aggregate(group_keys, aggregates, batches)
    return state, _aggregated_schema(batches[0].schema, group_keys, aggregates)


class DriftingFold:
    """The running aggregate state of a stage, kept apart by the schema it was computed from."""

    def __init__(self, group_keys: str, aggregates: str) -> None:
        self._spec = (group_keys, aggregates)
        self._states: dict[pa.Schema, pa.RecordBatch] = {}
        self._members: dict[pa.Schema, list[int]] = {}

    def add(self, idx: int, result: tuple[pa.RecordBatch, pa.Schema] | None) -> None:
        """Fold in partition `idx`'s partial state (None when it had no rows)."""
        if result is None:
            return
        partial, schema = result
        held = self._states.get(schema)
        self._states[schema] = (
            partial if held is None else engine().combine(*self._spec, [held, partial])
        )
        self._members.setdefault(schema, []).append(idx)

    def finish(
        self, rerun: Callable[[list[int], pa.Schema], Iterable[Any]]
    ) -> pa.RecordBatch | None:
        """The whole stage's state, after running again the partitions that disagreed.

        Args:
            rerun: Maps and aggregates the given partitions with their rows cast to the given
                schema, returning one `partial_of_mapped` result each.

        Returns:
            The folded partial state, or None when every partition was empty.
        """
        if len(self._states) > 1:
            target = unify_schemas(list(self._states), mode="union")
            stale = [s for s in self._states if not s.equals(target)]
            redo = sorted(i for s in stale for i in self._members.pop(s))
            for schema in stale:
                del self._states[schema]
            for idx, result in zip(redo, rerun(redo, target), strict=True):
                if result is not None:
                    # Cast to `target`, whatever order its own columns were reported in.
                    self.add(idx, (result[0], target))
        return next(iter(self._states.values()), None)
