"""Windowed streaming for `map_batches` (UDF) pipelines.

A `map_batches` UDF parallelizes across `num_workers` only when handed several batches
at once, so the streaming paths drive it in *windows*: enough rows per round to fill
the worker pool, few enough that the input and what it turns into both fit in memory. The
streaming iterator, the streaming write and a distributed worker's shard all use these.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from time import monotonic

import pyarrow as pa

from batcher.core.udf.sizing import _CPU_STREAM_BATCH_BYTES
from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan
from batcher.plan.types import logical_bytes, retained_bytes

__all__ = [
    "OutputBound",
    "max_map_workers",
    "output_bound_for",
    "stream_windowed",
]

# Resident-input budget for one streaming window. Reused from `core.udf.sizing`, which already
# bounds the per-call chunk by the same figure and for the same reason, so the window and the
# chunks it is cut into are governed by one number rather than two that can drift.
_WINDOW_BYTES = _CPU_STREAM_BATCH_BYTES

# Resident-output budget for one window. Several times the input's, so a stage whose rows stay
# about the size they came in is still bounded by its input alone and keeps the windows it had.
_WINDOW_OUTPUT_BYTES = 4 * _WINDOW_BYTES
# Rows in the first window of a stage that states no `batch_size`, before anything is known
# about how large its output is, and how fast later windows may grow from there.
_FIRST_WINDOW_ROWS = 256
_WINDOW_GROWTH = 8


class OutputBound:
    """How many rows a window may hold, from how many bytes the last one turned into.

    A stage that decodes turns a row holding a path into megabytes of pixels. Its input never
    reaches a row or byte budget, so one window took in the whole dataset: the first 32 steps
    of a 7,490-step robot dataset peaked at 5 GB. What the output weighs is known only once the
    stage has run, so the first window is small and each later one is cut from the last.

    `call_rows` is what the stage needs to fill its workers once (its `batch_size` times its
    workers). A window is a whole number of those, and never less than one, because the caller
    who set them has said how much may be in flight.
    """

    __slots__ = ("_call_rows", "rows")

    def __init__(self, call_rows: int | None = None) -> None:
        self._call_rows = call_rows
        self.rows = call_rows or _FIRST_WINDOW_ROWS

    def observe(self, rows_in: int, out: list[pa.RecordBatch]) -> None:
        """Set the next window's `rows` from one that took `rows_in` rows and gave `out`."""
        # What the rows address, not what they retain: a `fn` that returns its input returns
        # slices, and charging each for the batch it was cut from shrank the window to nothing.
        per_row = sum(logical_bytes(b) for b in out) / max(1, rows_in)
        fits = int(_WINDOW_OUTPUT_BYTES / per_row) if per_row else self.rows * _WINDOW_GROWTH
        rows = min(fits, self.rows * _WINDOW_GROWTH)
        step = self._call_rows or 1
        self.rows = max(step, rows - rows % step)


def _pieces(batch: pa.RecordBatch, room: Callable[[], int]) -> Iterator[tuple[pa.RecordBatch, int]]:
    """`batch` cut so that no piece exceeds `room()`, each with its share of the batch's bytes.

    `room` is asked again before every cut, because the window it describes may have been
    flushed in between.
    """
    total, start = retained_bytes(batch), 0
    while start < batch.num_rows:
        take = min(room(), batch.num_rows - start)
        # A slice retains its whole parent, so its own footprint would count the batch again.
        yield batch.slice(start, take), total * take // batch.num_rows
        start += take


def max_map_workers(plan: LogicalPlan) -> int:
    """The largest `num_workers` across the plan's `map_batches` stages (>=1).

    Sizes the streaming window so a `map_batches` UDF is handed enough batches per
    round to fill its worker pool — the difference between serial and all-cores.
    """
    from batcher.plan.logical import MapBatches
    from batcher.plan.visitor import children

    best = 1
    if isinstance(plan, MapBatches):
        best = max(best, int(plan.num_workers or 1))
    # Children come from `plan.visitor`, which caches each node class's child-bearing
    # fields — rather than re-deriving them per node with `dataclasses.fields`.
    for child in children(plan):
        best = max(best, max_map_workers(child))
    return best


def output_bound_for(plan: LogicalPlan) -> OutputBound:
    """The `OutputBound` a stream of `plan` starts from.

    Args:
        plan: The pipeline, whose `map_batches` stages say how many rows fill them once.

    Returns:
        A bound whose window holds one call of the largest stated `batch_size` per worker, or
        a small guess when no stage states one.
    """
    from batcher.plan.logical import MapBatches
    from batcher.plan.visitor import walk

    sizes = [n.batch_size for n in walk(plan) if isinstance(n, MapBatches) and n.batch_size]
    return OutputBound(max(sizes) * max_map_workers(plan) if sizes else None)


def stream_windowed(
    source: Source,
    run_window: Callable[[list[pa.RecordBatch]], list[pa.RecordBatch]],
    target_rows: int,
    batch_size: int | None,
    projection: list[str] | None = None,
    latency_seconds: float | None = None,
    predicate: dict | None = None,
    coalesce: bool = True,
    ramp_after_rows: int | None = None,
    output_bound: OutputBound | None = None,
) -> Iterator[pa.RecordBatch]:
    """Stream `source` through `run_window` in windows of ~`target_rows` rows or `_WINDOW_BYTES`.

    Accumulates source batches until the window holds ~`target_rows` rows **or**
    `_WINDOW_BYTES` of data, applies the (parallel) UDF pipeline to the whole window at once,
    and yields the results — so the per-batch calls fan across the worker pool (the pipeline
    re-morselizes the window internally) while driver memory stays bounded to one window
    (+ its output), never the whole input.

    The byte bound is what makes that last clause true. A row count alone bounds nothing: the
    same 245,760-row window is 5 MB of narrow numerics and **2 GB of 8 KB blobs**, and the
    multimodal scan is exactly the shape whose rows are huge and whose consumer reached for
    `iter_batches` *because* the data does not fit. It is the same argument
    `core.udf.sizing._CPU_STREAM_BATCH_BYTES` already makes one level down, for the per-call
    chunk; the window above it simply never got it, and this reuses that budget rather than
    inventing a second one.

    It cuts the other way too. Bounded in rows, a *narrow* window was far smaller than memory
    required, so the fixed per-window cost (a plan walk, a re-chunk, a schema reconcile) was
    paid tens of times more often than it needed to be — measured at **1.9x** on a four-stage
    chain over 8 M narrow rows. Letting rows run to a generous cap and bytes do the bounding
    fixes both ends with one rule.

    `projection` is the column list Kyber decided the pipeline needs (`None` = every column,
    which is what an undeclared `map_batches` requires). It narrows what is decoded per
    window, so a wide source costs what the `fn` actually reads rather than what it stores.

    `latency_seconds` bounds how long a partially-filled window may wait, and is what makes
    this loop usable on an **unbounded** source. Both size bounds above describe how much
    data a window holds, which is the right question for a bounded input and the wrong one
    for a stream: a stream is bounded in *rate*, so "4,000,000 rows or 128 MiB" is a
    duration, and at 2,000 rows/s it is 33 minutes before the first row is emitted. With a
    latency bound the window also closes on age, so a slow stream stays responsive while a
    fast one still fills whole windows and keeps its throughput. `None` (the default, and
    what a bounded source passes) restores the pure size-based window exactly.

    `predicate` is pushed into the source read, as the relational pipeline's optimized plan
    asks. `coalesce=False` yields each window's output batches as the pipeline produced them
    rather than copying them into one; see the coalescing comment below for who wants it.
    `ramp_after_rows` runs one batch per window until the stream has read that many rows, then
    doubles the batch count each window up to the size bounds. A short stream, or a consumer
    that stops after a few batches, reads exactly what it took, as a per-batch loop would;
    a long stream reaches full-width windows within a few steps.
    `output_bound` also closes a window at the rows whose *output* fits in memory, cutting a
    source batch where it has to; see `OutputBound` for what happens to a decode without it.

    The age is measured from the first batch buffered into the current window and checked
    only when a batch arrives, so it never interrupts a blocking read — a source silent for
    a minute flushes on its next batch rather than on a timer. Cutting a window early cannot
    change a result: `map_batches` makes no promise about how rows are grouped into calls,
    and the size bounds already vary that grouping with row width and worker count.
    """
    from batcher.io.source import iter_source

    def flush(buf):
        out = [b for b in run_window(buf) if b.num_rows]
        if output_bound is not None:
            output_bound.observe(sum(b.num_rows for b in buf), out)
        if not out:
            return
        if batch_size is None and not coalesce:
            yield from out
        elif batch_size is None:
            # Coalesce the window's per-morsel outputs into one batch so a downstream
            # sink writes a few large row-groups, not thousands of tiny ones (an
            # incremental Parquet write over morsel-sized batches is many times slower
            # than over window-sized ones). One window's rows are already resident, so
            # this adds no memory beyond the bound the window already sets.
            combined = pa.Table.from_batches(out).combine_chunks().to_batches()
            yield from (b for b in combined if b.num_rows)
        else:
            for b in out:
                for off in range(0, b.num_rows, batch_size):
                    yield b.slice(off, batch_size)

    buf: list[pa.RecordBatch] = []
    rows = 0
    nbytes = 0
    opened = 0.0
    width = None if ramp_after_rows is None else 1  # batches that close a window while ramping
    seen = 0

    def room() -> int:
        return target_rows if output_bound is None else output_bound.rows - rows

    for whole in iter_source(source, projection, predicate):
        if whole.num_rows == 0:
            continue
        pieces = [(whole, retained_bytes(whole))] if output_bound is None else _pieces(whole, room)
        for batch, size in pieces:
            if not buf and latency_seconds is not None:
                opened = monotonic()
            buf.append(batch)
            rows += batch.num_rows
            seen += batch.num_rows
            nbytes += size
            aged = latency_seconds is not None and monotonic() - opened >= latency_seconds
            ramped = width is not None and len(buf) >= width
            full = output_bound is not None and rows >= output_bound.rows
            if rows >= target_rows or nbytes >= _WINDOW_BYTES or aged or ramped or full:
                yield from flush(buf)
                buf = []
                rows = 0
                nbytes = 0
                if width is not None and ramp_after_rows is not None and seen >= ramp_after_rows:
                    width *= 2
    if buf:
        yield from flush(buf)
