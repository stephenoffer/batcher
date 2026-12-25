"""A shuffle's map output leaves the workers when its reduce is done, not when the query is.

An adaptive query keeps each stage's result on the fleet for the next one. The map buckets
behind that result stayed there too, so a five-join query held all five joins' inputs at once.
"""

from __future__ import annotations

import time

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

import batcher as bt
from _ray_cluster import ray_session_fixture
from batcher.config import Config, FlowControlConfig, config_context
from batcher.dist.fleet.eviction import fleet_actors_for_eviction

pytestmark = pytest.mark.integration

WORKERS = 4
_ray_session = ray_session_fixture(WORKERS)


def _facts() -> bt.Dataset:
    rng = np.random.default_rng(3)
    n = 40_000
    return bt.from_arrow(pa.table({"k": rng.integers(0, 500, n), "v": rng.permutation(n)}))


def _dimension() -> bt.Dataset:
    # A plain table: a side with a group-by in it is staged first and never reaches the shuffle.
    return bt.from_arrow(pa.table({"k": range(500), "n": range(500)}))


_SHAPES = {
    "aggregate": lambda ds: ds.group_by("k").agg(s=bt.col("v").sum()),
    "sort": lambda ds: ds.sort("v"),
    "join": lambda ds: ds.join(_dimension(), on="k"),
    "window": lambda ds: ds.with_columns(r=bt.col("v").rank().over("k", order_by="v")),
}


def _held() -> int:
    import ray

    return sum(ray.get([a.partition_count.remote() for a in fleet_actors_for_eviction()]))


@pytest.mark.parametrize("fan_in", [8, 2], ids=["flat", "tree"])
@pytest.mark.parametrize("shape", _SHAPES)
def test_only_the_result_is_left_on_the_fleet(shape, fan_in):
    from batcher.dist import execute_distributed
    from batcher.dist.fleet.plan_id import query_shuffle_scope

    ds = _SHAPES[shape](_facts())
    want = ds.collect(distributed=False)
    config = Config().replace(flow_control=FlowControlConfig(shuffle_fan_in=fan_in))
    with config_context(config), query_shuffle_scope():
        before = _held()
        result = execute_distributed(
            ds._plan, ds._sources, num_workers=WORKERS, transport="flight", materialize=False
        )
        try:
            handles = [s for s in result.splits() if s.rows]
            assert handles, "the stage left nothing on the fleet, so there is nothing to test"
            # The workers are told, not waited for.
            deadline = time.monotonic() + 30
            while _held() - before > len(handles) and time.monotonic() < deadline:
                time.sleep(0.1)
            assert _held() - before == len(handles)
            got = pa.Table.from_batches(result.read(), schema=result.schema())
        finally:
            result.cleanup()
    by = [(name, "ascending") for name in want.column_names]
    assert got.select(want.column_names).sort_by(by) == want.sort_by(by).combine_chunks()
