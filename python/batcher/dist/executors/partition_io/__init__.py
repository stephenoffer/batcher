"""Partitioning for the distributed operators — by *source split* and by *key range*.

`_sources` assigns a source's splits to per-worker partition files (lazily, so the driver never
materializes a splittable source) and re-applies post-breaker operators single-node. `ranges`
splits rows by key value into globally ordered buckets for the sorts.

Both were one module until the range half was re-derived, wrongly, elsewhere; they are kept
adjacent and re-exported here so the import path `batcher.dist.executors.partition_io` is
unchanged and there is exactly one place to find either.
"""

from __future__ import annotations

from batcher.dist.executors.partition_io._sources import (
    _apply_above as _apply_above,
)
from batcher.dist.executors.partition_io._sources import (
    _compacted_table_for_shipping as _compacted_table_for_shipping,
)
from batcher.dist.executors.partition_io._sources import (
    _eager_range_split as _eager_range_split,
)
from batcher.dist.executors.partition_io._sources import (
    _partition_source as _partition_source,
)
from batcher.dist.executors.partition_io._sources import (
    _projected_empty_batch as _projected_empty_batch,
)
from batcher.dist.executors.partition_io._sources import (
    _slice_rows_evenly as _slice_rows_evenly,
)
from batcher.dist.executors.partition_io._sources import (
    consumer_pushdown,
    descriptor_rows,
    empty_descriptor,
    iter_partition,
    iter_partition_descriptor,
    materialize_reduce_output,
    partition_descriptors,
    read_partition,
    read_partition_descriptor,
    source_pushdown,
    stage_pushdown,
)
from batcher.dist.executors.partition_io.assignment import (
    _balance as _balance,
)
from batcher.dist.executors.partition_io.assignment import (
    assign_splits,
    balance_with_affinity,
    has_affinity,
)
from batcher.dist.executors.partition_io.folds import (
    combine_partial_files,
    fold_partial_files,
    native_partial_aggregate,
    reduce_partial_files,
    shard_partials,
    streaming_divide,
    streaming_map_buckets,
    streaming_partial_aggregate,
    streaming_topn,
)
from batcher.dist.executors.partition_io.ranges import (
    SAMPLE_PROBS,
    bucketize,
    hot_sub_bucket,
    merge_boundaries,
    plan_hot_split,
    range_partitionable,
    sample_key_grid,
    sample_probs,
    split_hot_bucket,
)

__all__ = [
    "SAMPLE_PROBS",
    "assign_splits",
    "balance_with_affinity",
    "bucketize",
    "combine_partial_files",
    "consumer_pushdown",
    "descriptor_rows",
    "empty_descriptor",
    "fold_partial_files",
    "has_affinity",
    "hot_sub_bucket",
    "iter_partition",
    "iter_partition_descriptor",
    "materialize_reduce_output",
    "merge_boundaries",
    "native_partial_aggregate",
    "partition_descriptors",
    "plan_hot_split",
    "range_partitionable",
    "read_partition",
    "read_partition_descriptor",
    "reduce_partial_files",
    "sample_key_grid",
    "sample_probs",
    "shard_partials",
    "source_pushdown",
    "split_hot_bucket",
    "stage_pushdown",
    "streaming_divide",
    "streaming_map_buckets",
    "streaming_partial_aggregate",
    "streaming_topn",
]
