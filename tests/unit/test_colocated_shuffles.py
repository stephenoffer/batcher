"""Two shuffles in a row on one key leave its rows on the worker that already has them.

Each exchange sizes its own bucket count. Unless the counts line up, the second one sends a row
to an unrelated worker, and the whole intermediate crosses the network again.
"""

from __future__ import annotations

from collections import Counter

import pyarrow as pa
import pytest

from batcher._internal.native import engine
from batcher.config import active_config
from batcher.dist.adaptive_sizing import sizing
from batcher.dist.executors.ray_runtime.reducers import (
    bucket_host,
    colocated_buckets,
    launch_order,
)

pytestmark = pytest.mark.unit

_ROWS = 5_000
_FLEETS = [2, 3, 4, 5, 6, 8, 12, 16]


def _host_of_each_key(n_buckets: int, workers: int) -> dict[int, int]:
    """Which worker reduces each key, through the engine's own hash partitioning."""
    batch = pa.record_batch({"k": pa.array(range(_ROWS), pa.int64())})
    parts = engine().partition_batches([batch], [0], n_buckets)
    return {
        key: bucket_host(bucket, n_buckets, workers)
        for bucket, part in enumerate(parts)
        for chunk in (part if isinstance(part, list) else [part])
        if chunk is not None
        for key in chunk.column(0).to_pylist()
    }


@pytest.mark.parametrize("workers", _FLEETS)
def test_a_key_stays_on_its_worker_whatever_each_shuffle_asked_for(workers):
    asked = [workers, workers + 1, 25, 38, 100]
    counts = {colocated_buckets(n, workers) for n in asked if n >= workers}
    assert len(counts) > 1, "one count compared with itself proves nothing"
    placements = [_host_of_each_key(n, workers) for n in sorted(counts)]
    assert all(len(p) == _ROWS for p in placements)
    assert all(p == placements[0] for p in placements)


def test_counts_that_do_not_line_up_move_most_rows():
    """The control: what 38 buckets and then 25 did to the same keys."""
    first, second = (_host_of_each_key(n, 4) for n in (38, 25))
    stayed = sum(first[k] == second[k] for k in first) / _ROWS
    assert stayed < 0.5


@pytest.mark.parametrize("workers", _FLEETS)
@pytest.mark.parametrize("n_buckets", [1, 7, 8, 24, 38, 96])
def test_buckets_are_dealt_evenly_and_launched_across_the_fleet(workers, n_buckets):
    order = launch_order(n_buckets, workers)
    assert sorted(order) == list(range(n_buckets))
    hosts = [bucket_host(b, n_buckets, workers) for b in order]
    assert max(Counter(hosts).values()) == -(-n_buckets // workers)
    # Any window's first round goes to different workers, so none waits behind another.
    assert len(set(hosts[:workers])) == min(workers, n_buckets)


@pytest.mark.parametrize("workers", _FLEETS)
def test_lining_up_never_lowers_a_count_or_more_than_doubles_it(workers):
    for n in range(1, 200):
        raised = colocated_buckets(n, workers)
        assert n <= raised < 2 * max(n, 1) + workers
        if n <= workers:
            assert raised == n


def test_the_configured_cap_still_wins():
    cap = active_config().distributed.max_shuffle_partitions
    assert sizing._capped(10 * cap, 6) == cap
    assert sizing._capped(cap - 1, 6) <= cap
