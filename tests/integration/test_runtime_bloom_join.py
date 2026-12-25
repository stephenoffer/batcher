"""A Flight shuffle join prunes its probe side by the build side's keys, and answers the same.

`test_distributed.py` covers the disk shuffle's version. Here every case also proves the filter
was built: a join that quietly shuffled unpruned would match single-node too.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from _ray_cluster import ray_session_fixture

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration

_ray_session = ray_session_fixture(4)


@pytest.fixture
def blooms(monkeypatch):
    """Force the filter on and broadcast off; yields what each join's filter came to."""
    from batcher.dist import flight_join

    built = []
    real = flight_join.build_side_bloom

    def spy(*args):
        built.append(real(*args))
        return built[-1]

    monkeypatch.setattr(flight_join, "build_side_bloom", spy)
    cfg = bt.Config()
    cfg = cfg.replace(
        distributed=dataclasses.replace(cfg.distributed, runtime_bloom_join=True),
        optimizer=dataclasses.replace(cfg.optimizer, broadcast_max_bytes=1),
    )
    with bt.config_context(cfg):
        yield built


def _rows(table: pa.Table) -> list[str]:
    return sorted(repr(tuple(row.values())) for row in table.to_pylist())


def _numbers():
    """Duplicate and null keys on both sides, -0.0 against 0.0, and most probe keys unmatched."""
    rng = np.random.default_rng(5)
    n = 40_000
    keys = rng.integers(0, 4_000, n).astype("float64")
    keys[keys == 0.0] = -0.0
    probe = pa.table({"k": pa.array(keys, mask=rng.random(n) < 0.05), "v": np.arange(n)})
    build = pa.table({"k": [0.0, 1.0, 1.0, 7.0, None, 3_999.0], "w": list(range(6))})
    return bt.from_arrow(probe), bt.from_arrow(build), {"on": "k"}


def _composite():
    """A string and an integer key, where each column alone matches far more than the pair."""
    n = 30_000
    probe = pa.table({"a": [f"s{i % 50}" for i in range(n)], "b": [i % 70 for i in range(n)]})
    build = pa.table({"c": ["s1", "s2", "s3"], "d": [1, 2, 60], "w": [10, 20, 30]})
    return (
        bt.from_arrow(probe),
        bt.from_arrow(build),
        {"left_on": ["a", "b"], "right_on": ["c", "d"]},
    )


@pytest.mark.parametrize("how", ["inner", "semi"])
@pytest.mark.parametrize("tables", [_numbers, _composite])
def test_a_pruned_flight_join_matches_single_node(blooms, tables, how):
    from batcher.dist.flight_join import execute_join_flight

    left, right, on = tables()
    ds = left.join(right, how=how, **on)
    expected = _rows(ds.collect(distributed=False))
    assert expected
    assert _rows(execute_join_flight([], ds._plan, ds._sources, workers=4)) == expected
    assert blooms and blooms[0] is not None


@pytest.mark.parametrize("hook", ["_fault_inject", "_fault_inject_map"])
def test_a_pruned_join_survives_worker_loss(blooms, hook):
    from batcher.dist.flight_join import execute_join_flight

    left, right, on = _numbers()
    ds = left.join(right, **on)
    expected = _rows(ds.collect(distributed=False))
    got = execute_join_flight([], ds._plan, ds._sources, workers=4, **{hook: {1, 3}})
    assert _rows(got) == expected
    # Killed before the map barrier, the workers are gone before the filter is built, and the join
    # runs without one. Killed after it, the filter exists and the recovered map must apply it.
    assert [bloom is None for bloom in blooms] == [hook == "_fault_inject_map"]


@pytest.mark.parametrize("how", ["left", "anti"])
def test_a_join_that_keeps_unmatched_rows_is_not_pruned(blooms, how):
    from batcher.dist.flight_join import execute_join_flight

    left, right, on = _numbers()
    ds = left.join(right, how=how, **on)
    expected = _rows(ds.collect(distributed=False))
    assert _rows(execute_join_flight([], ds._plan, ds._sources, workers=4)) == expected
    assert blooms == [None]
