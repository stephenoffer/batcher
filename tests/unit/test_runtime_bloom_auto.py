"""The runtime bloom join: when it engages, how it is sized, and what it may drop.

The reduction is result-invariant (no false negatives), so the `"auto"` policy is a pure
performance decision: engage when the build side was filtered, the probe is much larger, and the
filter would not be overfull.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.native import engine
from batcher.config import active_config, config_context
from batcher.dist.executors.partition_io import key_bloom
from batcher.dist.executors.partition_io.key_bloom import (
    _AUTO_MIN_PROBE_ROWS,
    _MAX_KEYS,
    _MIN_KEYS,
    expected_build_keys,
    fleet_key_bloom,
    partition_key_bloom,
)
from batcher.plan.logical import Join
from batcher.plan.visitor import walk

pytestmark = pytest.mark.unit


def _join(*, filtered: bool = True, how: str = "inner"):
    """A real join and its sources; the build side is the right one."""
    fact = bt.from_pydict({"k": [1, 2, 3], "v": [1.0, 2.0, 3.0]})
    dim = bt.from_pydict({"k": [1, 2, 3], "x": [5, 50, 500]})
    ds = fact.join(dim.filter(bt.col("x") < 100) if filtered else dim, on="k", how=how)
    return next(n for n in walk(ds._plan) if isinstance(n, Join)), ds._sources


def _estimates(monkeypatch, join, *, probe: int, build: int) -> None:
    """Make the estimator report fixed left (probe) and right (build) row counts."""
    sizes = {id(join.left): probe, id(join.right): build}

    class _FakeEstimator:
        def __init__(self, *_a, **_k):
            pass

        def estimate(self, node):
            return types.SimpleNamespace(rows=sizes[id(node)])

    monkeypatch.setattr("batcher.kyber.cardinality.CardinalityEstimator", _FakeEstimator)


def _policy(value):
    cfg = active_config()
    return config_context(
        cfg.replace(distributed=dataclasses.replace(cfg.distributed, runtime_bloom_join=value))
    )


def test_force_true_and_false_ignore_estimate():
    join, sources = _join(filtered=False)
    with _policy(True):
        assert expected_build_keys(join, sources) == _MIN_KEYS
    with _policy(False):
        assert expected_build_keys(join, sources) is None


def test_auto_engages_for_selective_large_join(monkeypatch):
    join, sources = _join()
    _estimates(monkeypatch, join, probe=100 * _AUTO_MIN_PROBE_ROWS, build=1000)
    assert expected_build_keys(join, sources) == _MIN_KEYS


def test_auto_skips_a_whole_dimension(monkeypatch):
    """Every row of a fact table matches an unfiltered dimension, however lopsided the sizes."""
    join, sources = _join(filtered=False)
    _estimates(monkeypatch, join, probe=100 * _AUTO_MIN_PROBE_ROWS, build=1000)
    assert expected_build_keys(join, sources) is None


def _filtered_scan(tmp_path, keep):
    """A probe joined to a Parquet build whose files each span the whole filtered column."""
    n = 40_000
    ids = bt.from_pydict({"i": list(range(n))})
    ids.select(k=bt.col("i"), g=(bt.col("i") * 7) % 1000).write.parquet(
        str(tmp_path / "dim"), max_rows_per_file=n // 4
    )
    dim = bt.read.parquet(str(tmp_path / "dim")).filter(bt.col("g") < keep)
    ds = ids.select(k=bt.col("i")).join(dim, on="k")
    return next(n for n in walk(ds._plan) if isinstance(n, Join)), ds._sources


@pytest.mark.parametrize(("keep", "engages"), [(100, True), (990, False)])
def test_auto_reads_a_range_filter_against_the_files_bounds(tmp_path, monkeypatch, keep, engages):
    """`g < 100` over files that each hold 0 to 999 keeps a tenth. Every file overlaps it, which
    was taken for a filter that keeps everything, so scattered data never got its bloom."""
    monkeypatch.setattr(key_bloom, "_AUTO_MIN_PROBE_ROWS", 1)
    monkeypatch.setattr(key_bloom, "_MIN_KEYS", 1)
    join, sources = _filtered_scan(tmp_path, keep)
    expected = expected_build_keys(join, sources)
    assert (expected is not None) is engages
    if engages:  # sized by the bounds, not by a guess of a third (13,333)
        assert 3_900 <= expected <= 4_100


def test_auto_skips_balanced_join(monkeypatch):
    # Probe only ~1.1x the build: below the ratio floor, so keep the plain shuffle.
    join, sources = _join()
    _estimates(
        monkeypatch, join, probe=10 * _AUTO_MIN_PROBE_ROWS, build=int(9.1 * _AUTO_MIN_PROBE_ROWS)
    )
    assert expected_build_keys(join, sources) is None


def test_auto_skips_small_probe(monkeypatch):
    # Very selective ratio but a tiny probe: not worth building the bloom.
    join, sources = _join()
    _estimates(monkeypatch, join, probe=_AUTO_MIN_PROBE_ROWS // 4, build=10)
    assert expected_build_keys(join, sources) is None


def test_auto_unknown_estimate_is_safe(monkeypatch):
    # A build estimate of 0 (unknown) must not divide-engage; keep the plain shuffle.
    join, sources = _join()
    _estimates(monkeypatch, join, probe=10 * _AUTO_MIN_PROBE_ROWS, build=0)
    assert expected_build_keys(join, sources) is None


def test_the_filter_is_sized_for_the_build_and_declined_past_its_ceiling(monkeypatch):
    """A build too large to broadcast usually holds more than a million keys. Sized for one
    million whatever the build, the filter was full and dropped nothing."""
    join, sources = _join()
    _estimates(monkeypatch, join, probe=1 << 32, build=5_000_000)
    assert expected_build_keys(join, sources) == 5_000_000
    _estimates(monkeypatch, join, probe=1 << 32, build=_MAX_KEYS * 3)
    assert expected_build_keys(join, sources) is None


@pytest.mark.parametrize("how", ["left", "anti", "full"])
def test_a_join_that_keeps_unmatched_probe_rows_is_never_pruned(how):
    join, sources = _join(how=how)
    with _policy(True):
        assert expected_build_keys(join, sources) is None


class _InProcessFleet:
    """`key_bloom` answered in this process, one partition to a call."""

    def __init__(self, fail: bool = False):
        self.key_bloom = self
        self._fail = fail

    def remote(self, keys_ir, key_names, part, expected, _plan_id):
        if self._fail:
            return RuntimeError("worker lost")
        return partition_key_bloom(engine(), keys_ir, key_names, iter(part), expected, "")


@pytest.fixture
def fake_ray(monkeypatch):
    def get(ref):
        if isinstance(ref, Exception):
            raise ref
        return ref

    ray = types.SimpleNamespace(
        get=get, wait=lambda refs: (refs[:1], refs[1:]), cancel=lambda ref: None
    )
    monkeypatch.setitem(sys.modules, "ray", ray)
    monkeypatch.setitem(
        sys.modules,
        "batcher.dist.flight_worker",
        types.SimpleNamespace(current_plan_id=lambda: None),
    )


def _parts(values_by_part):
    return [
        [pa.RecordBatch.from_pydict({"k": pa.array(v, pa.float64())})] if v else []
        for v in values_by_part
    ]


_KEYS_IR = json.dumps({"op": "scan", "source_id": 0})


def _kept(bloom, values):
    probe = pa.RecordBatch.from_pydict({"k": pa.array(values, pa.float64())})
    out = engine().bloom_filter_batches([probe], [0], bloom)
    return [v for b in out for v in b.column(0).to_pylist()]


def test_the_merged_filter_keeps_every_key_of_every_partition(fake_ray):
    parts = _parts([[1.0, 2.0], [], [0.0, float("nan")], [3.0]])
    bloom = fleet_key_bloom(engine(), [_InProcessFleet()] * 2, _KEYS_IR, ["k"], parts, 1000)
    # -0.0 equals 0.0 and every NaN equals every other as a join key, so both must survive.
    kept = _kept(bloom, [1.0, 2.0, 3.0, -0.0, float("nan"), *range(1000, 2000)])
    assert kept[:3] == [1.0, 2.0, 3.0] and kept[3] == 0.0 and kept[4] != kept[4]
    assert len(kept) < 5 + 1000 * 0.1


def test_an_empty_build_prunes_the_whole_probe(fake_ray):
    bloom = fleet_key_bloom(engine(), [_InProcessFleet()], _KEYS_IR, ["k"], _parts([[], []]), 1000)
    assert _kept(bloom, [1.0, 2.0]) == []


def test_an_overfull_filter_is_dropped(fake_ray):
    parts = _parts([[float(i) for i in range(100)]] * 3)
    fleet = [_InProcessFleet()]
    assert fleet_key_bloom(engine(), fleet, _KEYS_IR, ["k"], parts, 100) is None
    assert fleet_key_bloom(engine(), fleet, _KEYS_IR, ["k"], parts, 200) is not None


def test_a_lost_worker_costs_the_filter_and_not_the_join(fake_ray):
    fleet = [_InProcessFleet(), _InProcessFleet(fail=True)]
    assert fleet_key_bloom(engine(), fleet, _KEYS_IR, ["k"], _parts([[1.0], [2.0]]), 100) is None


def test_pruned_batches_come_back_in_order_with_every_match():
    """The batches are filtered on many threads, and each must stay where it was."""
    keys = [pa.array(range(i * 100, i * 100 + 100), pa.int64()) for i in range(200)]
    probe = [
        pa.record_batch({"k": k, "s": pa.array([str(v) for v in k.to_pylist()])}) for k in keys
    ]
    probe.insert(50, probe[0].slice(0, 0))
    build = [pa.record_batch({"k": pa.array(range(i, 20_000, 40), pa.int64())}) for i in (0, 7)]
    wanted = {v for b in build for v in b.column("k").to_pylist()}
    out = engine().bloom_filter_batches(probe, [0], engine().build_key_bloom(build, [0], 1000))
    assert [b.num_rows for b in out][50] == 0 and len(out) == len(probe)
    kept = [v for b in out for v in b.column("k").to_pylist()]
    assert kept == sorted(kept)
    assert wanted <= set(kept)
    assert len(kept) < 1.1 * len(wanted)  # the 1% it lets through by chance, and no more
    assert [s for b in out for s in b.column("s").to_pylist()] == [str(v) for v in kept]
