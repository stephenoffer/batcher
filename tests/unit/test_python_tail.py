"""`iter_batches` feeds a Python stage its breaker's output as it arrives.

Collected first, `map_batches` above a window held the stage's whole result in memory before
the caller saw a row. The result was right either way, so what is asserted is *when* the
stage runs relative to the consumer.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import col
from batcher.api.terminal.stream.python_tail import split_python_tail
from batcher.dist import requires_staging

pytestmark = pytest.mark.unit


def _identity(batch: pa.RecordBatch) -> pa.RecordBatch:
    return batch


@pytest.fixture
def readings(tmp_path) -> bt.Dataset:
    pq.write_table(pa.table({"v": list(range(200_000, 0, -1))}), tmp_path / "r.parquet")
    return bt.read.parquet(str(tmp_path / "r.parquet"))


def test_the_stage_does_not_run_ahead_of_the_consumer(readings):
    seen: list[int] = []

    def record(batch: pa.RecordBatch) -> pa.RecordBatch:
        seen.append(batch.num_rows)
        return batch

    batches = readings.sort("v").map_batches(record, output_columns=["v"]).iter_batches()
    first = next(batches)
    assert sum(seen) < 200_000, "the stage ran over the whole result before the first batch"
    rest = list(batches)
    got = pa.Table.from_batches([first, *rest]).column("v").to_pylist()
    assert got == list(range(1, 200_001))
    assert sum(seen) == 200_000


def test_a_python_stage_over_nothing_yields_nothing(readings):
    ds = readings.filter(col("v") < 0).sort("v").map_batches(_identity, output_columns=["v"])
    assert sum(b.num_rows for b in ds.iter_batches()) == 0


def test_the_split_takes_every_per_batch_operator_above_the_breaker(readings):
    plan = (
        readings.sort("v")
        .filter(col("v") > 3)
        .map_batches(_identity, output_columns=["v"])
        .select(w=col("v") + 1)
        ._plan
    )
    tail, below = split_python_tail(plan)
    assert [type(node).__name__ for node in tail] == ["Project", "MapBatches", "Filter"]
    assert type(below).__name__ == "Sort"


@pytest.mark.parametrize(
    "build",
    [
        lambda ds: ds.map_batches(_identity),  # no breaker
        lambda ds: ds.map_batches(_identity).sort("v"),  # the breaker is on top
        lambda ds: ds.sort("v").select(w=col("v") + 1),  # no Python
    ],
)
def test_other_shapes_are_left_to_their_own_routes(readings, build):
    assert split_python_tail(build(readings)._plan) is None


def test_only_a_breaker_below_the_stage_needs_staging(readings):
    assert requires_staging(readings.sort("v").map_batches(_identity)._plan) is True
    assert requires_staging(readings.map_batches(_identity)._plan) is False
    assert requires_staging(readings.map_batches(_identity).sort("v")._plan) is False
