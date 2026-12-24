"""A disk-shuffle join whose reducers all go out of core returns the single-node answer."""

from __future__ import annotations

import json

import pytest

import batcher as bt
from batcher import col
from batcher.dist.executors import join

pytest.importorskip("ray", reason="distributed path requires ray")

pytestmark = pytest.mark.integration


def test_reducers_spilling_together_lose_and_repeat_no_row(tmp_path, monkeypatch):
    rows = bt.range(400_000).select(k=col("value") % 50_000, v=(col("value") * 7919) % 100_003)
    for part in range(4):
        rows.write.parquet(str(tmp_path / f"part-{part}.parquet"))
    ds = bt.read.parquet(str(tmp_path / "*.parquet"))
    totals = ds.group_by("k").agg(s=col("v").sum())
    # Over a union, which the co-partitioned join declines, so both sides are shuffled.
    joined = ds.union(ds).join(totals, on="k")
    answer = joined.agg(n=col("s").count(), s=col("s").sum(), v=col("v").sum())
    expected = answer.collect(distributed=False).to_pylist()

    shipped = join.engine_config_json
    monkeypatch.setattr(
        join,
        "engine_config_json",
        lambda: json.dumps({**json.loads(shipped()), "memory_budget_bytes": 1 << 20}),
    )
    # The totals are small enough to broadcast, which shuffles nothing.
    monkeypatch.setattr(join, "_broadcast_join", lambda *_args, **_kwargs: None)
    submitted = []
    shuffle_join = join._shuffle_join
    monkeypatch.setattr(
        join, "_shuffle_join", lambda *a, **k: submitted.append(1) or shuffle_join(*a, **k)
    )
    for _ in range(3):
        got = joined.collect(distributed=True, num_workers=4, transport="disk")
        summary = bt.from_arrow(got).agg(n=col("s").count(), s=col("s").sum(), v=col("v").sum())
        assert summary.collect(distributed=False).to_pylist() == expected
    assert len(submitted) == 3, "the join did not take the disk shuffle"
