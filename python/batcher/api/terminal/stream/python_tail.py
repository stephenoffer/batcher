"""A Python stage above a breaker: run the breaker, then feed the stage its output.

`map_batches` over a sort, a window or a join has a breaker under it, so the plan as a whole
is not breaker-free, and both bounded-memory terminals used to give up on it: `iter_batches`
collected the finished result first, and a distributed write gathered it on the driver before
resharding it. That is the shape of most work that prepares model inputs, where a window
picks the rows of a history and a Python stage then decodes them, and the Python stage is the
one that makes the rows large.

The split is the one `dispatch` makes for row-wise operators above a breaker. A batch UDF
cannot observe how its input was cut, so running it over the breaker's output one piece at a
time is the same computation.
"""

from __future__ import annotations

import contextlib
import itertools
from collections.abc import Callable, Iterator

import pyarrow as pa

from batcher.io.source import InMemorySource, IteratorSource, Source, is_bounded
from batcher.plan.logical import (
    LogicalPlan,
    MapBatches,
    Scan,
    is_partition_independent,
    rebuild_over_scan,
)

__all__ = ["split_python_tail", "staged_below_python", "stream_python_tail"]


def split_python_tail(plan: LogicalPlan) -> tuple[list[LogicalPlan], LogicalPlan] | None:
    """The per-batch operators above `plan`'s topmost breaker, when one of them is Python.

    Args:
        plan: The plan to split.

    Returns:
        `(tail, below)` with `tail` outermost first and `below` rooted at the breaker, or
        `None` when no `map_batches` sits above a breaker.
    """
    tail: list[LogicalPlan] = []
    below = plan
    while isinstance(below, MapBatches) or is_partition_independent(below):
        tail.append(below)
        below = below.input
    if isinstance(below, Scan) or not any(isinstance(node, MapBatches) for node in tail):
        return None
    from batcher.dist.spill import narrow_to_stage

    return tail, narrow_to_stage(tail, below)


def stream_python_tail(
    tail: list[LogicalPlan],
    below: LogicalPlan,
    run: Callable[[LogicalPlan], Iterator[pa.RecordBatch]],
) -> Iterator[pa.RecordBatch]:
    """Stream `below` through `run`, and the Python stages above it over what comes out.

    Args:
        tail: The operators above the breaker, outermost first.
        below: The plan rooted at the breaker.
        run: Streams a plan's result, by whichever route suits it.

    Yields:
        The result's batches, in the order `below` produced their rows.
    """
    from batcher.api.terminal.stream.pipeline import _iter_streaming

    batches = run(below)
    first = next(batches, None)
    if first is None:
        return
    source = IteratorSource(lambda: itertools.chain([first], batches), first.schema)
    yield from _iter_streaming(rebuild_over_scan(tail, first.schema), [source], None)


@contextlib.contextmanager
def staged_below_python(
    plan: LogicalPlan, sources: list[Source], num_workers: int | None
) -> Iterator[tuple[LogicalPlan, list[Source]]]:
    """Run what lies under `plan`'s Python stages on the cluster, and hold its output.

    The output stays partitioned on the workers where the breaker supports it, and is
    released on exit. The shuffle scope spans the whole block for the reason
    `distributed_stream.iter_distributed` gives: leaving it frees buckets still to be read.

    Args:
        plan: The plan about to run distributed.
        sources: Its bound sources.
        num_workers: The caller's fan-out, or `None`.

    Yields:
        A breaker-free plan over one source, or `plan` and `sources` unchanged when no
        Python stage sits above a breaker.
    """
    split = split_python_tail(plan)
    if split is None or not all(is_bounded(s) for s in sources):
        yield plan, sources
        return
    from batcher.api.terminal.distributed_stream import run_partitioned
    from batcher.dist.fleet.plan_id import query_shuffle_scope

    tail, below = split
    with query_shuffle_scope():
        result = run_partitioned(below, sources, below.available_columns(), num_workers, "auto")
        if isinstance(result, pa.Table):
            batches = result.to_batches() or [pa.RecordBatch.from_pylist([], schema=result.schema)]
            yield (
                rebuild_over_scan(tail, result.schema),
                [InMemorySource(batches, zone_maps=False, ephemeral=True)],
            )
            return
        try:
            yield rebuild_over_scan(tail, result.schema()), [result]
        finally:
            result.cleanup()
