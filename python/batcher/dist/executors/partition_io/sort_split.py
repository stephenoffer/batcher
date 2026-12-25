"""Where a distributed sort cuts its rows: one decision, used by both shuffle transports.

The Flight and disk sorts range-partition the same way, so they ask one function where to cut:
sample the leading key (or reuse a learned grid), cut it into ranges, and spread a value that
holds more than its share. Each hands in how to run its own sample barrier.

A dominant value gets a bucket of its own (`plan_hot_split`), and how that bucket is then
divided depends on the sort:

* With one key, its rows all tie, so each mapper's share goes to a different piece.
* With more keys they do not tie, and the second key orders them. The bucket is range-cut again
  on that key, from a second sample taken over the dominant value's rows alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import pyarrow as pa

from batcher.dist.executors.partition_io.ranges import (
    bucketize,
    hot_sub_bucket,
    merge_boundaries,
    plan_hot_split,
    range_partitionable,
    sample_key_grid,
    split_hot_bucket,
)
from batcher.dist.sort_boundaries import (
    load_learned_grids,
    persist_grids,
    sort_grid_kind,
    sort_key_identity,
    sort_shape_key,
)
from batcher.io.source import Source
from batcher.plan.expr_ir import Col
from batcher.plan.logical import Sort, SortKeySpec

__all__ = ["RangeCut", "SortSplit", "plan_sort_split", "sample_partition", "sampled_cut"]


@dataclass(frozen=True, slots=True)
class RangeCut:
    """One key and the boundaries that divide rows into `n_buckets` ordered ranges by it."""

    key_name: str
    boundaries: list
    n_buckets: int
    nulls_first: bool
    descending: bool

    def divide(self, rows: list[pa.RecordBatch]) -> list[list[pa.RecordBatch]]:
        """`rows` in `n_buckets` lists, ordered by this key."""
        return bucketize(
            rows,
            self.key_name,
            self.boundaries,
            self.n_buckets,
            self.nulls_first,
            self.descending,
        )


@dataclass(frozen=True, slots=True)
class SortSplit:
    """How a sort's rows are divided into its physical buckets.

    `hot_bucket` is the bucket of `lead` that one dominant value fills, or -1 for none. It is
    spread over `subs` physical buckets: by `next_key` when the sort has a second key, else by
    mapper.
    """

    lead: RangeCut
    hot_bucket: int = -1
    subs: int = 1
    next_key: RangeCut | None = None

    @property
    def n_physical(self) -> int:
        """How many buckets the reduce runs over."""
        return self.lead.n_buckets + self.subs - 1

    def divide(
        self, rows: list[pa.RecordBatch], mapper_id: int, n_mappers: int
    ) -> list[list[pa.RecordBatch]]:
        """One mapper's `rows` in physical buckets, in the order the driver concatenates them.

        Args:
            rows: The mapped rows.
            mapper_id: This mapper's index.
            n_mappers: How many mappers the shuffle has.

        Returns:
            `n_physical` lists of batches.
        """
        parts = self.lead.divide(rows)
        if self.hot_bucket < 0:
            return parts
        desc = self.lead.descending
        if self.next_key is None:
            sub = hot_sub_bucket(mapper_id, n_mappers, self.subs, desc)
            return split_hot_bucket(parts, self.hot_bucket, self.subs, sub)
        pieces = self.next_key.divide(parts[self.hot_bucket])
        # `pieces` ascend by the second key, and the driver walks the physical buckets down
        # for a descending leading key. They read in the right order only if the two agree.
        if self.next_key.descending != desc:
            pieces.reverse()
        return [*parts[: self.hot_bucket], *pieces, *parts[self.hot_bucket + 1 :]]


# Runs a sample barrier over the map partitions and returns their grids. Called with the
# columns to read (the key to sample is the last), how many ranges the grid must resolve, and
# the split whose dominant rows to sample, or None for every row.
Sampler = Callable[[list[str], int, SortSplit | None], list[tuple[list, int]]]


def sample_partition(
    rows: list[pa.RecordBatch], key_name: str, probs: list[float], within: SortSplit | None = None
) -> tuple[list, int]:
    """One mapper's sample of `key_name`: its quantile grid and the rows it describes.

    Args:
        rows: The mapped rows.
        key_name: The key to sample.
        probs: Ascending probabilities to sample the distribution at.
        within: Sample only the rows of this split's dominant value. They are picked by the
            routing that will shuffle them, so the sample is of exactly those rows.

    Returns:
        `(grid, row_count)`, the pair `merge_boundaries` merges.
    """
    if within is not None and rows:
        rows = within.lead.divide(rows)[within.hot_bucket]
    n = sum(b.num_rows for b in rows)
    return (sample_key_grid(rows, key_name, list(probs)), n) if n else ([], 0)


def sampled_cut(
    key: SortKeySpec, map_ir: str, source: Source, n_buckets: int, sample: Sampler
) -> tuple[RangeCut, list, bool]:
    """Cut rows into `n_buckets` ranges by `key`, from a learned grid or a sample.

    Args:
        key: The leading ordering key, a plain column.
        map_ir: The IR of the map prefix, which identifies a learned grid.
        source: The source the map prefix reads.
        n_buckets: The bucket count the shuffle was sized for.
        sample: Runs a sample barrier (see `Sampler`).

    Returns:
        The cut, the grids it was made from, and whether they were learned.
    """
    name = key.expr.name
    grids, learned = _grids(map_ir, name, source, [name], n_buckets, None, sample)
    # Cut into `n_buckets`, not one per worker: the reducer count can be trimmed below the
    # worker count, and a longer boundary list would route rows past the last bucket.
    boundaries = merge_boundaries(grids, n_buckets)
    return RangeCut(name, boundaries, n_buckets, key.nulls_first, key.descending), grids, learned


def plan_sort_split(
    sort: Sort, map_ir: str, source: Source, n_buckets: int, sample: Sampler
) -> tuple[SortSplit, bool]:
    """Decide how `sort` range-partitions its rows into about `n_buckets` buckets.

    Args:
        sort: The sort, whose leading key is a plain column.
        map_ir: The IR of the sort's map prefix, which identifies a learned grid.
        source: The source the map prefix reads.
        n_buckets: The bucket count the shuffle was sized for.
        sample: Runs a sample barrier (see `Sampler`).

    Returns:
        The split, and whether the leading grid was learned rather than sampled.
    """
    cut, grids, learned = sampled_cut(sort.keys[0], map_ir, source, n_buckets, sample)
    whole = SortSplit(cut), learned

    schema = sort.input.available_schema()
    second = sort.keys[1] if len(sort.keys) > 1 else None
    if second is not None and not (
        isinstance(second.expr, Col)
        and schema is not None
        and range_partitionable(schema.field(second.expr.name).type)
    ):
        return whole
    planned = plan_hot_split(
        grids,
        cut.boundaries,
        n_buckets,
        cut.nulls_first,
        cut.descending,
        key_type=schema.field(cut.key_name).type if schema is not None else None,
        by_next_key=second is not None,
    )
    if planned is None:
        return whole
    widened, logical, hot_bucket, subs = planned
    split = SortSplit(replace(cut, boundaries=widened, n_buckets=logical), hot_bucket, subs)
    if second is None:
        return split, learned

    then = second.expr.name
    shape = f"{cut.key_name}={widened[hot_bucket - 1]!r}, {then}"
    hot_grids, _ = _grids(map_ir, shape, source, [cut.key_name, then], subs, split, sample)
    boundaries = merge_boundaries(hot_grids, subs)
    if not boundaries:  # none of those rows has a second key to divide them by
        return whole
    next_key = RangeCut(
        then, boundaries, len(boundaries) + 1, second.nulls_first, second.descending
    )
    return replace(split, subs=next_key.n_buckets, next_key=next_key), learned


def _grids(
    map_ir: str,
    shape: str,
    source: Source,
    columns: list[str],
    ranges: int,
    within: SortSplit | None,
    sample: Sampler,
) -> tuple[list, bool]:
    """The grids of the last of `columns`, and whether they were learned on an earlier run.

    A learned grid saves a pass over the input and is safe when stale: boundaries decide which
    reducer a row goes to, never the order the rows come back in (`dist/sort_boundaries.py`).
    """
    shape_key = sort_shape_key(map_ir, shape, sort_key_identity(source, columns[-1]))
    grids = load_learned_grids(shape_key, sort_grid_kind(source, columns[-1]))
    if grids is not None:
        return grids, True
    grids = sample(columns, ranges, within)
    persist_grids(shape_key, grids)
    return grids, False
