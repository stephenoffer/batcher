"""A streamed host stage that calls Python runs one producer per core, inside the same window.

`dist.streaming.pipeline.driver` sized stage 0's producer pool from `workers` and gave each
producer that many cores' worth of threads. A stage that calls a `map_batches` function holds
the GIL for however long the function stays in the interpreter, so on four eight-core GPU nodes
a PIL decode ran as 4 producers of 8 threads and lost to Ray Data's process-per-core pool
3.6x. These hold the three decisions that replaced it: who gets the wider pool, how wide, and
how the credit window is shared so the wider pool holds no more morsels than the narrow one.
"""

from __future__ import annotations

import dataclasses

import pyarrow as pa
import pytest

pytest.importorskip("ray")  # `batcher.dist.streaming` imports Ray at module level

import batcher as bt
from batcher.config import active_config, config_context
from batcher.dist.executors import map as dist_map
from batcher.dist.executors.plan_analysis import split_into_resource_stages
from batcher.dist.streaming.pipeline import driver

pytestmark = pytest.mark.unit


class _Model:
    def __call__(self, batch):
        return batch


def _decode(batch: pa.RecordBatch) -> pa.RecordBatch:
    return batch


def _stages(ds: bt.Dataset):
    return split_into_resource_stages(ds._plan, fold_leading_scan=False)


@pytest.fixture
def cores(monkeypatch):
    monkeypatch.setattr(dist_map, "_cluster_cores", lambda: 32.0)


def _source() -> bt.Dataset:
    return bt.from_pydict({"x": list(range(8))})


def test_a_python_host_stage_opens_a_producer_per_core(cores):
    stage = _stages(_source().map_batches(_decode).map_batches(_Model, num_gpus=1))[0]
    assert driver.runs_python(stage)
    assert driver.producer_fanout(stage, workers=4) == 32


def test_an_engine_only_host_stage_keeps_the_fleet_width(cores):
    ds = _source().with_columns(y=bt.col("x") + 1).map_batches(_Model, num_gpus=1)
    stage = _stages(ds)[0]
    assert not driver.runs_python(stage)
    assert driver.producer_fanout(stage, workers=4) == 4


def test_an_explicit_concurrency_still_decides(cores):
    ds = _source().map_batches(_decode, concurrency=6).map_batches(_Model, num_gpus=1)
    # The concurrency makes the decode a pool of its own; with the scan folded into it, as on
    # a fleet with no CPU-only nodes, that pool is stage 0 and its number is the fan-out.
    stage = split_into_resource_stages(ds._plan, fold_leading_scan=True)[0]
    assert driver.runs_python(stage)
    assert driver.producer_fanout(stage, workers=4) == 6


def test_a_pool_wider_than_the_fleet_shares_the_fleets_window():
    default = active_config().flow_control.default_credits
    assert driver.producer_credits(workers=4, producers=4) == default
    shared = driver.producer_credits(workers=4, producers=32)
    assert shared * 32 <= default * 4 or shared == 2
    assert shared >= 2


def test_the_window_floor_never_exceeds_the_configured_window():
    cfg = active_config()
    flow = dataclasses.replace(cfg.flow_control, default_credits=1)
    with config_context(cfg.replace(flow_control=flow)):
        assert driver.producer_credits(workers=1, producers=64) == 1
