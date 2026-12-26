"""Folding and typing an already-mapped `map_batches` stream (control plane, `api`).

The windows that drive a stage's `fn` over a stream live in `core.streaming.windows`, where a
distributed worker can use them too. These two helpers take the batches that come out. They
carry no execution state, so both terminals that stream (`stream` and `core`) import them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pyarrow as pa

from batcher.plan.logical import LogicalPlan

__all__ = ["peek_stream", "stream_map_aggregate"]


def stream_map_aggregate(
    plan: LogicalPlan,
    mapped: Iterator[pa.RecordBatch],
    batch_size: int | None,
) -> Iterator[pa.RecordBatch]:
    """Fold an already-mapped stream into one running aggregate state, then yield it.

    `plan` is a top-level `Aggregate` over a `map_batches` input; `mapped` streams that
    map's output (windowed + parallel, bounded memory). Each mapped batch is partial-
    aggregated and combined into a single running `_AggFold` state, so a large `map→agg`
    never materializes the whole mapped output — the streaming (out-of-core) counterpart
    of the materializing collect path, with the same mergeable result.
    """
    import dataclasses

    from batcher.core.streaming import _AggFold, _rebatch
    from batcher.plan.logical import Scan
    from batcher.plan.schema import SchemaRef

    first = next(mapped, None)
    if first is None:
        return
    # The map is already applied, so the fold's input is a plain scan of the mapped schema
    # (identity) — it only partial-aggregates + combines, never re-runs the UDF.
    ident = dataclasses.replace(plan, input=Scan(0, SchemaRef.from_arrow(first.schema)))
    fold = _AggFold(ident)
    fold.push(first)
    for batch in mapped:
        fold.push(batch)
    result = fold.finalize()
    if result is not None:
        yield from _rebatch(result, batch_size)


def peek_stream(
    batches: Iterator[pa.RecordBatch],
    empty_schema: Callable[[], pa.Schema],
) -> tuple[pa.Schema, Iterator[pa.RecordBatch]]:
    """Pull the first batch to learn the output schema, then re-chain it in.

    Reading the schema off the first streamed batch avoids a whole extra pass over an
    opaque (`map_batches`) pipeline just to type its output. `empty_schema` supplies the
    schema only when the stream is empty (so a sink can still write a valid empty file);
    it is called at most once, on the empty path, where the source is already exhausted.
    """
    import itertools

    try:
        first = next(batches)
    except StopIteration:
        return empty_schema(), iter(())
    return first.schema, itertools.chain([first], batches)
