"""One seed is one order, whatever ran the query: `Dataset.shuffle` compared position by position.

The control is that a different seed gives a different order, and that the unshuffled input
really does arrive in a different order on a cluster.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from itertools import pairwise

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col

pytestmark = pytest.mark.integration

ROWS = 60_000
ONE = {"distributed": False}
needs_ray = pytest.mark.skipif(importlib.util.find_spec("ray") is None, reason="ray not installed")


@pytest.fixture
def source(tmp_path):
    path = str(tmp_path / "t")
    ids = bt.from_arrow(pa.table({"i": pa.array(range(ROWS))}))
    ids.with_columns(g=col("i") % 5_000).write.parquet(
        path, max_rows_per_file=ROWS // 6, distributed=False
    )
    return path


def _scan(path):
    return bt.read.parquet(path).with_columns(v=col("i") * 2)


def _groups(path):
    return bt.read.parquet(path).group_by("g").agg(n=col("i").sum())


def _joined(path):
    left = bt.read.parquet(path)
    return left.join(left.filter(col("i") % 3 == 0).select("i", h=col("g")), on="i")


def _equal_rows(path):
    both = bt.read.parquet(path).group_by("g").agg(n=col("i").count())
    return both.select("n", k=col("g") % 7)


def _structs(path):
    pairs = _groups(path)
    return pairs.select("g", s=bt.struct(a=col("n"), b=col("g") % 3))


SHAPES = {f.__name__.strip("_"): f for f in (_scan, _groups, _joined, _equal_rows, _structs)}


@needs_ray
@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_seed_gives_one_order_on_any_number_of_workers(source, shape):
    ds = SHAPES[shape](source)
    expected = ds.shuffle(seed=3).collect(**ONE).to_pylist()
    for workers in (2, 2, 3):
        got = ds.shuffle(seed=3).collect(distributed=True, num_workers=workers).to_pylist()
        assert got == expected, f"{shape} on {workers} workers"


@needs_ray
def test_a_worker_that_dies_reading_the_source_does_not_change_the_order(source, tmp_path):
    marker = str(tmp_path / "died")

    def dies_once(batch):
        try:
            os.close(os.open(marker, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return batch
        os._exit(1)

    plain = bt.read.parquet(source).map_batches(lambda b: b, batch_format="pyarrow")
    expected = plain.shuffle(seed=3).collect(**ONE).to_pylist()
    dying = bt.read.parquet(source).map_batches(dies_once, batch_format="pyarrow")
    got = dying.shuffle(seed=3).collect(distributed=True, num_workers=2).to_pylist()
    assert os.path.exists(marker), "no worker died, so nothing was retried"
    assert got == expected


@needs_ray
@pytest.mark.parametrize("fault", ["_fault_inject", "_fault_inject_map"])
@pytest.mark.parametrize("stage", ["aggregate", "window"])
def test_a_worker_lost_between_stages_does_not_change_the_order(source, monkeypatch, stage, fault):
    """Lost in the group-by whose rows are shuffled, or in the count of equal rows."""
    module = importlib.import_module(f"batcher.dist.flight_{stage}")
    name = f"execute_{stage}_flight"
    run, lost = getattr(module, name), []

    def losing_worker_one(*args, **kwargs):
        lost.append(stage)
        return run(*args, **{**kwargs, fault: {1}})

    ds = _groups(source)
    expected = ds.shuffle(seed=3).collect(**ONE).to_pylist()
    monkeypatch.setattr(module, name, losing_worker_one)
    shuffled = ds.shuffle(seed=3)
    got = shuffled.collect(distributed=True, num_workers=3, transport="flight").to_pylist()
    assert lost, f"the shuffle never ran a distributed {stage}"
    assert got == expected


@needs_ray
def test_the_unshuffled_groups_do_arrive_in_another_order(source):
    ds = _groups(source)
    assert ds.collect(**ONE).to_pylist() != ds.collect(distributed=True, num_workers=2).to_pylist()


@pytest.mark.parametrize("shape", sorted(SHAPES))
def test_a_shuffle_moves_rows_keeps_them_all_and_follows_its_seed(source, shape):
    ds = SHAPES[shape](source)
    before = ds.collect(**ONE).to_pylist()
    three, four = (ds.shuffle(seed=s).collect(**ONE).to_pylist() for s in (3, 4))
    assert three != before and three != four
    assert sorted(map(repr, three)) == sorted(map(repr, before)) == sorted(map(repr, four))


def test_equal_rows_are_spread_out_rather_than_left_together(source):
    values = [r["k"] for r in _equal_rows(source).shuffle(seed=3).collect(**ONE).to_pylist()]
    runs = sum(a != b for a, b in pairwise(values))
    # Seven equally common values in random order change six times out of seven.
    assert 0.82 < runs / len(values) < 0.90
