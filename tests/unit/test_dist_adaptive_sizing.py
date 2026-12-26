"""Learned execution-time sizing for the distributed executor.

Each decision reads a small EMA the executor folds, keyed by the source or the UDF it is about, and
seeds a scheduling parameter: the partition count or the per-task CPU share. On a cold store every
reader returns `None`, so a first run is unchanged.

None of these change a result — partition count only shards, CPU share only packs — so the
checks here assert that the *decision* moves with the signal. That the result does not is proven
by the distributed-equivalence suite.
"""

from __future__ import annotations

import pytest

from batcher.dist.adaptive_sizing import sizing as az
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend
from batcher.metadata.hardware_scope import planning_for

pytestmark = pytest.mark.unit


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


# --- partition rows (EMA, folded by the executor) ----------------------------------------


def test_partition_rows_cold_then_learned():
    hub = _hub()
    assert az.learned_partition_rows(hub, "src") is None  # cold
    for _ in range(az._MIN_SAMPLES):
        az.record_partition_rows(hub, "src", 5_000_000)
    assert az.learned_partition_rows(hub, "src") == 5_000_000


def test_partition_rows_describe_the_source_not_the_machine():
    """A table has as many rows whichever fleet scanned it."""
    hub = _hub()
    with planning_for("one-class"):
        for _ in range(az._MIN_SAMPLES):
            az.record_partition_rows(hub, "src", 1_000)
    with planning_for("another-class"):
        assert az.learned_partition_rows(hub, "src") == 1_000


def test_partition_rows_needs_min_samples():
    hub = _hub()
    az.record_partition_rows(hub, "src", 1_000)
    assert az.learned_partition_rows(hub, "src") is None  # one sample < the confidence gate


# --- a UDF's CPU share (from its own tasks' busy cores) -----------------------------------


def _task(*, busy_cores: float, planned: float = 4.0, wall_s: float = 1.0, **load):
    """One finished map task: what `task_cost` reports of it, and the cores planned for it."""
    wall = int(wall_s * 1e9)
    query = {"cpu_ns": int(busy_cores * wall), "wall_ns": wall}
    return {"ops": [], "query": query, "task": load}, planned


def _learn(key: str = "udf", *, hub=None, runs: int = az._MIN_SAMPLES, tasks=None, **task):
    hub = hub or _hub()
    for _ in range(runs):
        az.record_task_load(hub, key, tasks or [_task(**task)])
    return hub


def test_a_udf_that_waits_reserves_what_it_uses():
    hub = _learn(busy_cores=2.0)
    assert az.learned_cpu_weight_factor(hub, "udf") == pytest.approx(0.5 / az._CPU_TARGET_UTIL)


def test_a_udf_that_fills_its_share_keeps_it():
    assert az.learned_cpu_weight_factor(_learn(busy_cores=3.9), "udf") == 1.0


def test_the_reservation_has_a_floor():
    assert az.learned_cpu_weight_factor(_learn(busy_cores=0.01), "udf") == az._CPU_FACTOR_LO


def test_one_udf_says_nothing_about_another():
    hub = _learn("downloader", busy_cores=0.4)
    assert az.learned_cpu_weight_factor(hub, "tokenizer") is None
    _learn("tokenizer", hub=hub, busy_cores=4.0)
    assert az.learned_cpu_weight_factor(hub, "tokenizer") == 1.0
    assert az.learned_cpu_weight_factor(hub, "downloader") == az._CPU_FACTOR_LO


def test_a_long_task_counts_for_more_than_a_short_one():
    tasks = [_task(busy_cores=4.0, wall_s=9.0), _task(busy_cores=0.0, wall_s=1.0)]
    assert az.learned_cpu_weight_factor(_learn(tasks=tasks), "udf") == 1.0


@pytest.mark.parametrize(
    "load",
    [
        {"invol_ctx_switches": 100_000},
        {"major_faults": 100_000},
        {"cpu_throttled_ratio": 0.9},
        {"child_processes": True},
    ],
    ids=["preempted", "paging", "throttled", "runs in child processes"],
)
def test_a_low_reading_that_is_not_the_udf_s_own_teaches_nothing(load):
    assert az.learned_cpu_weight_factor(_learn(busy_cores=0.4, **load), "udf") is None


def test_a_cold_or_nameless_udf_keeps_its_planned_share():
    assert az.learned_cpu_weight_factor(_hub(), "udf") is None
    assert (
        az.learned_cpu_weight_factor(_learn(runs=az._MIN_SAMPLES - 1, busy_cores=1), "udf") is None
    )
    assert az.learned_cpu_weight_factor(_learn(None, busy_cores=1.0), None) is None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
