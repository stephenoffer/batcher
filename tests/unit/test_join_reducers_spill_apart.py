"""Reducers spilling at once over one shuffle directory keep their sub-buckets apart.

The disk shuffle gives every reducer the same directory. Sub-bucket files used to be named by
sub-bucket alone, so two reducers short of memory at the same time overwrote each other's rows
and the join returned a wrong answer or failed on a missing file.
"""

from __future__ import annotations

import json

import pyarrow as pa
import pytest

from batcher.config import active_config
from batcher.dist.shuffle_io import write_ipc
from batcher.dist.spill_breakers import iter_join_paths_spilling

pytestmark = pytest.mark.unit

_JOIN = {
    "op": "hash_join",
    "left": {"op": "scan", "source_id": 0},
    "right": {"op": "scan", "source_id": 1},
    "left_keys": ["k"],
    "right_keys": ["k"],
    "join_type": "inner",
    "output": [
        {"side": "left", "name": "k", "alias": "k"},
        {"side": "right", "name": "v", "alias": "v"},
    ],
}


def _reducer(work_dir, reducer: int):
    keys = range(reducer * 1000, reducer * 1000 + 1000)
    left, right = (
        write_ipc(
            pa.table({"k": list(keys), "v": list(keys)}).to_batches(),
            str(work_dir / f"{side}_m0_r{reducer}.arrow"),
        )
        for side in "LR"
    )
    config = active_config().engine_config_json()
    return iter_join_paths_spilling(
        json.dumps(_JOIN), ["k"], ["k"], [left], [right], str(work_dir), 4, config
    )


def test_two_reducers_spilling_together_each_return_their_own_rows(tmp_path):
    reducers = [_reducer(tmp_path, r) for r in range(2)]
    # Interleaved: each has written its sub-buckets before either has read them all back.
    rows = [[next(reducer)] for reducer in reducers]
    for got, reducer in zip(rows, reducers, strict=True):
        got.extend(reducer)
    for r, got in enumerate(rows):
        assert sorted(pa.Table.from_batches(got)["k"].to_pylist()) == list(
            range(r * 1000, r * 1000 + 1000)
        )
    assert len(list(tmp_path.iterdir())) == 4, "the sub-buckets were left behind"
