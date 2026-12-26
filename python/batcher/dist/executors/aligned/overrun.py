"""What an aligned plan turned out to be too large for, remembered for its next run.

A broadcast's size, and how many groups a by-file aggregate returns, are known only once they
have run. Each has a limit past which another plan is faster; this module holds the driver's
limit and, per plan and tables, which limits an earlier run passed.
"""

from __future__ import annotations

from collections import OrderedDict

from batcher._internal.logging import note_suppressed
from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan

__all__ = [
    "DRIVER",
    "OVERRAN",
    "overran_key",
    "partial_limit",
    "remember_overrun",
    "table_identity",
]

#: Beside the ids of sources too large to broadcast: the driver, handed more unit results than
#: it should gather.
DRIVER = -1

#: Partial groups the driver merges in less time than an exchange takes to start.
_FREE_PARTIAL_BYTES = 256 << 20


def partial_limit(plan: LogicalPlan, sources: list[Source], workers: int) -> int | None:
    """Bytes of partial groups past which `plan` is faster shuffled, or None when unsized.

    A cut whose aggregate is not grouped by its key sends every unit's groups over the
    driver's one link. The shuffle sends the same groups, and both inputs of every join, over
    one link per node, so it wins once `groups > (groups + join inputs) / nodes`. Counting 200M
    rows by a 20M-value key and joining the counts back took 6.1 s aligned and 2.4 s shuffled,
    on four nodes; with a second join between them the aligned plan was still the faster one.
    """
    from batcher.dist.adaptive_sizing.sizing import _estimated_width, _sizing_rows
    from batcher.dist.executors.ray_runtime.scaling import alive_node_count
    from batcher.plan.logical import Join
    from batcher.plan.visitor import children, walk

    links = min(workers, alive_node_count())
    if links < 2:
        return None
    exchanged = 0.0
    for join in (n for n in walk(plan) if isinstance(n, Join)):
        for side in children(join):
            rows = _sizing_rows(side, sources)
            if rows is None:
                return None
            exchanged += rows * _estimated_width(side, sources)
    return max(_FREE_PARTIAL_BYTES, int(exchanged / (links - 1)))


#: Per (plan, tables): the sources whose broadcast overran its bound on an earlier run, and
#: `DRIVER` when the units returned more than the driver should merge.
OVERRAN: OrderedDict[tuple, frozenset[int]] = OrderedDict()
_ENTRIES = 256


def overran_key(plan: LogicalPlan, sources: list[Source]) -> tuple | None:
    """The memo key for `plan` over `sources`, or None when either cannot be keyed."""
    try:
        return (plan.content_key(), tuple(str(table_identity(s)) for s in sources))
    except Exception as exc:  # a memo key must never fail the query
        note_suppressed("dist", "key an aligned plan's overrun broadcasts", exc)
        return None


def remember_overrun(key: tuple, overran: frozenset[int]) -> None:
    """Keep what overran for `key`, dropping the oldest entries past the cap."""
    OVERRAN[key] = overran
    while len(OVERRAN) > _ENTRIES:
        OVERRAN.popitem(last=False)


def table_identity(source: Source) -> object:
    """The table `source` reads, by `source_stats_key`; without one, only the object.

    Not `identity()`, which for in-memory data is its schema and row count: two different
    lookups of one shape would read as one table, and `rewrite.shared_semi_scan` would then
    semi-join a fact table to one of them for a join that reads the other.
    """
    from batcher.plan.source_stats import source_stats_key

    key = source_stats_key(source)
    return id(source) if key is None else key
