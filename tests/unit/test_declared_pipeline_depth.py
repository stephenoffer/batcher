"""A GPU stage that declares `batcher_pipeline_depth` gets that many calls in flight.

`core.udf.stream` keeps two calls of a lone GPU stage in flight, which is right for a call that
is all forward pass. A stage that does real work around a serialized forward, such as the image
decode `ml.decode.device_stage` runs ahead of the model, overlaps that work across its calls and
needs more of them. These hold both GPU paths to the declared number, and the default to its own.
"""

from __future__ import annotations

import threading
import time

import pyarrow as pa
import pytest

import batcher as bt

pytestmark = pytest.mark.unit


def _concurrency_probe(depth: int | None):
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    class Stage:
        def __call__(self, batch):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            time.sleep(0.03)
            with lock:
                state["active"] -= 1
            return batch

    if depth is not None:
        Stage.batcher_pipeline_depth = depth
    return Stage, state


_ROWS = 4_000


def _source() -> bt.Dataset:
    """Enough rows that the autobatch path, which regroups to its own batch size of a few
    hundred rows, still has more batches than calls to keep in flight."""
    table = pa.table({"x": pa.array(range(_ROWS), pa.int64())})
    return bt.from_arrow(pa.Table.from_batches(table.to_batches(max_chunksize=200)))


@pytest.mark.parametrize("batch_size", [100, None], ids=["streamed", "autobatch"])
def test_a_declared_depth_is_the_number_of_calls_in_flight(batch_size):
    stage, state = _concurrency_probe(4)
    out = _source().map_batches(stage, num_gpus=1, batch_size=batch_size).to_arrow()
    assert out.num_rows == _ROWS
    assert state["peak"] == 4


def test_a_stage_that_declares_nothing_keeps_the_default():
    stage, state = _concurrency_probe(None)
    _source().map_batches(stage, num_gpus=1, batch_size=100).to_arrow()
    assert state["peak"] == 2
