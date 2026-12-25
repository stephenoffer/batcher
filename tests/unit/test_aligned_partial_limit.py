"""The aligned route leaves a query to the shuffle when its groups swamp the driver.

A by-file cut that aggregates returns every unit's partial groups to the driver. Counting 200M
rows by a 20M-value key and joining the counts back returned nearly the whole table that way:
6.1 s on four nodes, against 2.4 s shuffled.
"""

from __future__ import annotations

import types

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher import kyber
from batcher.dist.executors.aligned import overrun, route
from batcher.dist.executors.ray_runtime import scaling

pytestmark = pytest.mark.unit


@pytest.fixture
def table(tmp_path, monkeypatch):
    monkeypatch.setattr(scaling, "alive_node_count", lambda: 4)
    monkeypatch.setattr(overrun, "_FREE_PARTIAL_BYTES", 0)
    ids = list(range(20_000))
    pq.write_table(pa.table({"k": [i % 2_000 for i in ids], "p": ids, "q": ids}), tmp_path / "f")
    pq.write_table(pa.table({"k": ids[:2_000], "a": ids[:2_000]}), tmp_path / "d")
    return bt.read.parquet(str(tmp_path / "f")), bt.read.parquet(str(tmp_path / "d"))


def _limit(ds, workers=4):
    plan = kyber.optimize_logical(ds._plan, sources=ds._sources)
    return overrun.partial_limit(plan, ds._sources, workers)


def test_the_limit_grows_with_what_the_shuffle_would_move(table):
    fact, dim = table
    counts = fact.group_by("k").agg(m=bt.count())
    one_join = fact.select("k", "p").join(counts, on="k").agg(s=bt.col("m").sum())
    two_joins = fact.join(dim, on="k").join(counts, on="k").agg(s=(bt.col("m") + bt.col("a")).sum())
    assert 0 < _limit(one_join) < _limit(two_joins)
    # More nodes share a shuffle, so the driver's one link loses sooner.
    assert _limit(one_join, 2) > _limit(one_join, 4)


def test_one_worker_has_no_faster_route_to_fall_back_to(table):
    fact, _dim = table
    assert _limit(fact.join(fact.group_by("k").agg(m=bt.count()), on="k"), 1) is None


def test_a_query_that_swamped_the_driver_is_shuffled_from_then_on(monkeypatch):
    chosen = []

    def choose(*_args, **_kwargs):
        chosen.append(1)
        return types.SimpleNamespace(cuts=(types.SimpleNamespace(aggregate=object()),))

    def run(found, sources, workers, hub, metrics_out, oversized, limit):
        assert limit == 7
        oversized.add(overrun.DRIVER)

    monkeypatch.setattr(route, "choose_plan", choose)
    monkeypatch.setattr(route, "_run_found", run)
    monkeypatch.setattr(route, "partial_limit", lambda *_args: 7)
    monkeypatch.setattr(overrun, "OVERRAN", {})
    monkeypatch.setattr(route, "OVERRAN", overrun.OVERRAN)
    monkeypatch.setattr(route, "overran_key", lambda plan, sources: ("plan",))
    assert route.aligned_route(None, []) is True
    assert route.try_aligned(None, [], 4) is None
    before = len(chosen)
    assert route.try_aligned(None, [], 4) is None
    assert route.aligned_route(None, []) is False
    assert len(chosen) == before, "a plan known to swamp the driver was chosen again"
