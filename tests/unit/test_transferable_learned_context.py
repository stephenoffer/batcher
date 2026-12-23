"""A learned timing follows the context that produced it; an exact source fact does not (F3).

The GPU route runs on the driver process and recorded every device timing under that process's
machine class. On a cluster whose driver runs on a head node without a GPU, that class names no
accelerator driver, so an upgrade on every GPU worker changed nothing the timings were keyed by
and the device kept being planned from timings taken under the old driver. The route now
records and reads them under the GPU workers' own class, which carries their driver.

What a driver change must leave alone is everything that describes the data, such as a source's
exact row count at a given version, because the data is the same whatever reads it.
"""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.hardware.profile import HardwareProfile
from batcher.api.terminal.gpu_backend import route
from batcher.api.tuning import record_join_outcomes
from batcher.config import active_config
from batcher.dist.executors.ray_runtime import accelerators, hardware_probe
from batcher.kyber.gpu.adaptive import (
    _MIN_TP_SAMPLES,
    learned_device_throughput,
    learned_gpu_min_rows,
    record_backend_timing,
)
from batcher.kyber.gpu.policy import GpuDecision
from batcher.kyber.learned_tuning import (
    JOIN_ARMS,
    learned_join_strategy,
    learned_sort_merge_min_rows,
    record_join_strategy,
    record_sort_merge_timing,
)
from batcher.kyber.learned_tuning.bandit import _NS_ARM
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.rules.selection import BuildSideDecision, build_side_rule
from batcher.kyber.stats.estimator import StatsEstimator
from batcher.metadata import outcome_context
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hardware_scope import planning_for, scoped
from batcher.metadata.hub import MetadataHub
from batcher.metadata.outcome_context import OutcomeContext, outcome_keys, residency_of
from batcher.metadata.source_stats_store import load_source_stats, save_source_stats
from batcher.plan.source_stats import SourceStatistics

pytestmark = pytest.mark.unit

_BASE = {
    "logical_cpus": 16,
    "physical_cores": 8,
    "numa_nodes": 1,
    "memory_bytes": 64 << 30,
    "caches": {"l2": 1 << 20, "l3": 32 << 20},
    "simd_bits": 256,
    "vendor": "GenuineIntel",
    "model": "Xeon 8375C",
    "page_bytes": 4096,
    "storage_class": "nvme",
    "platform_system": "Linux",
}
_CPU_WORKER = HardwareProfile(**{**_BASE, "model": "Xeon 8488C"}).to_dict()
_SOURCE = "id:/data/events.parquet"


def _gpu_worker(driver: str, model: str = "NVIDIA A10G") -> dict:
    return HardwareProfile(**_BASE, accelerators=(model,), driver=driver).to_dict()


@pytest.fixture
def fleet(monkeypatch):
    """The workers the probe reports, set by each test."""
    state = SimpleNamespace(profiles=())
    monkeypatch.setattr(hardware_probe, "cluster_hardware_profiles", lambda: state.profiles)
    return state


@pytest.fixture
def device(monkeypatch):
    """A one-GPU route whose fan-out records the device rate it would deal shards by."""
    state = SimpleNamespace(rates=[], hub=MetadataHub(InProcessBackend()))

    def translated(*_args, **_kwargs):
        # Where `dist.gpu.aggregate` reads the learned rate: inside the device leg.
        state.rates.append(learned_device_throughput(state.hub, None))
        return pa.table({"k": [1, 2], "s": [3.0, 3.0]})

    # `route` rather than the package: `try_gpu_collect` resolves these from its own module.
    monkeypatch.setattr(route, "_cluster_gpu_count", lambda: 1)
    # The recorder tags each run with the live cluster's device model, and a Ray cluster an
    # earlier test left running names one, which this read (`None`) would never see.
    monkeypatch.setattr(accelerators, "cluster_accelerator_type", lambda: None)
    monkeypatch.setattr(route, "_warm_fleet", lambda: None)
    monkeypatch.setattr(route, "_translated", translated)
    monkeypatch.setattr(
        "batcher.kyber.gpu.policy.decide_gpu_backend",
        lambda *_a, **_k: GpuDecision(True, False, "test", 3, 1),
    )
    return state


@pytest.fixture
def query():
    return (
        bt.from_pydict({"k": [1, 1, 2], "v": [1.0, 2.0, 3.0]})
        .group_by("k")
        .agg(s=bt.col("v").sum())
    )


def _runs(query, device, n: int = 1) -> float:
    """Run the device route `n` times; the rate the last run's fan-out read."""
    for _ in range(n):
        assert route.try_gpu_collect(query._plan, query._sources, device.hub) is not None
    return device.rates[-1]


def test_a_gpu_driver_change_invalidates_device_timings_without_erasing_source_facts(
    query, device, fleet
):
    save_source_stats(device.hub, _SOURCE, SourceStatistics(row_count=1_000), version="v7")
    fleet.profiles = (_CPU_WORKER, _gpu_worker("615"))
    # The control: enough runs under one driver, and the fan-out reads a learned rate.
    assert _runs(query, device, _MIN_TP_SAMPLES + 1) > 0.0

    fleet.profiles = (_CPU_WORKER, _gpu_worker("620"))
    assert _runs(query, device) == 0.0
    facts = load_source_stats(device.hub, _SOURCE, require_version="v7")
    assert facts is not None and (facts.row_count, facts.exact_rows) == (1_000, True)

    # Invalidated, not erased: the old driver's timings are still there for it.
    fleet.profiles = (_CPU_WORKER, _gpu_worker("615"))
    assert _runs(query, device) > 0.0


def test_a_cpu_worker_joining_the_fleet_keeps_the_device_timings(query, device, fleet):
    """The device class names only the nodes a device stage can run on."""
    fleet.profiles = (_gpu_worker("615"),)
    _runs(query, device, _MIN_TP_SAMPLES + 1)
    fleet.profiles = (_CPU_WORKER, _gpu_worker("615"))
    assert _runs(query, device) > 0.0


def test_a_cold_fleet_s_timings_are_kept_apart_from_a_warm_one_s(query, device, fleet, monkeypatch):
    """The query that starts the workers' set-up waits for it; later ones do not."""
    fleet.profiles = (_gpu_worker("615"),)
    monkeypatch.setattr(route, "_warm_fleet", lambda: True)
    assert _runs(query, device, _MIN_TP_SAMPLES + 1) > 0.0  # cold reads cold
    monkeypatch.setattr(route, "_warm_fleet", lambda: False)
    assert _runs(query, device) == 0.0  # warm reads none of it
    assert _runs(query, device, _MIN_TP_SAMPLES) > 0.0  # and learns its own


def test_the_device_class_is_the_gpu_workers_their_mix_or_nothing(fleet):
    gpu = _gpu_worker("615")
    fleet.profiles = (_CPU_WORKER, gpu)
    assert hardware_probe.cluster_device_fingerprint() == gpu["fingerprint"]
    fleet.profiles = (gpu, _gpu_worker("615", model="NVIDIA L4"))
    mixed = hardware_probe.cluster_device_fingerprint()
    assert mixed not in ("", gpu["fingerprint"])
    fleet.profiles = (_CPU_WORKER,)
    assert hardware_probe.cluster_device_fingerprint() == ""


def test_the_gpu_cpu_crossover_reads_each_line_from_the_machine_that_drew_it(fleet):
    """The CPU line is drawn here and the device line on the workers; the two still pair."""
    hub = MetadataHub(InProcessBackend())
    fleet.profiles = (_gpu_worker("615"),)
    xs = [10_000.0 * (i + 1) for i in range(10)]
    for x in xs:  # a single-node CPU run, outside any device scope
        record_backend_timing(hub, "cpu", int(x), 1.0 + x * 1e-3)
    with planning_for(hardware_probe.cluster_device_fingerprint()):
        assert learned_gpu_min_rows(hub) is None  # the control: no device line yet
        for x in xs:
            record_backend_timing(hub, "gpu", int(x), 50.0 + x * 1e-4)
        assert learned_gpu_min_rows(hub) is not None


# --- Join outcomes: keyed by their conditions, backed off, never across a release -----------
_AT_MILLIONS = OutcomeContext.measure(rows=2e6, row_bytes=64.0)
_AT_BILLIONS = OutcomeContext.measure(rows=2e9, row_bytes=64.0)


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


def _train(hub: MetadataHub, context: OutcomeContext, fastest: str) -> None:
    """Every arm measured often under `context`, `fastest` by a wide margin."""
    for _ in range(40):
        for arm in JOIN_ARMS:
            record_join_strategy(hub, "sig", arm, 1.0 if arm == fastest else 50.0, 1e6, context)


def test_two_scales_of_one_join_shape_are_ranked_apart():
    hub = _hub()
    _train(hub, _AT_MILLIONS, "sort_merge")
    _train(hub, _AT_BILLIONS, "hash")
    assert learned_join_strategy(hub, "sig", context=_AT_MILLIONS) == "sort_merge"
    assert learned_join_strategy(hub, "sig", context=_AT_BILLIONS) == "hash"


def test_a_join_at_a_new_scale_reads_what_its_width_learned():
    hub = _hub()
    _train(hub, _AT_MILLIONS, "sort_merge")
    assert learned_join_strategy(hub, "sig", context=_AT_BILLIONS) == "sort_merge"


def test_an_engine_release_reads_none_of_the_previous_one_s_timings(monkeypatch):
    hub = _hub()
    _train(hub, _AT_MILLIONS, "sort_merge")
    assert learned_join_strategy(hub, "sig", context=_AT_MILLIONS) == "sort_merge"
    monkeypatch.setattr(outcome_context, "_algorithm_version", lambda: "the-next-release")
    assert learned_join_strategy(hub, "sig", context=_AT_MILLIONS) is None
    assert learned_join_strategy(hub, "sig") is None


def _hash_and_merge(hub: MetadataHub, context: OutcomeContext, fixed: float) -> None:
    """Two crossing lines: hash cheaper below `10 * fixed / 0.009` build rows, merge above."""
    for i in range(10):
        x = 1_000.0 * (i + 1)
        record_sort_merge_timing(hub, "hash", x, fixed + 1e-3 * x, context)
        record_sort_merge_timing(hub, "sort_merge", x, 10.0 * fixed + 1e-4 * x, context)


def test_the_sort_merge_crossover_is_learned_per_residency():
    """A read moves every run's fixed cost; a line through both populations fits neither."""
    hub = _hub()
    resident, read = OutcomeContext(residency="resident"), OutcomeContext(residency="read")
    _hash_and_merge(hub, resident, fixed=1.0)
    _hash_and_merge(hub, read, fixed=10.0)
    assert learned_sort_merge_min_rows(hub, 40_000.0, resident) == pytest.approx(10_000.0)
    assert learned_sort_merge_min_rows(hub, 40_000.0, read) == pytest.approx(100_000.0)


def test_a_residency_with_no_line_of_its_own_reads_the_pooled_one():
    hub = _hub()
    _hash_and_merge(hub, OutcomeContext(residency="resident"), fixed=1.0)
    read = OutcomeContext(residency="read")
    assert learned_sort_merge_min_rows(hub, 40_000.0, read) == pytest.approx(10_000.0)


def _join_evidence(hub: MetadataHub) -> float:
    """Every observation the join bandit holds, under any key."""
    stored = hub.load_keyed_params(scoped(_NS_ARM))
    return sum(
        float(arm.get("n", 0.0))
        for arms in stored.values()
        if isinstance(arms, dict)
        for arm in arms.values()
        if isinstance(arm, dict)
    )


def test_a_join_shape_s_first_run_is_not_a_strategy_sample():
    """Its wall time is mostly sketching and planning, which no strategy pays twice."""
    left = bt.from_pydict({"k": [1, 2, 3], "v": [1, 2, 3]})
    joined = left.join(bt.from_pydict({"k": [1, 2], "w": [9, 8]}), on="k")
    decision = BuildSideDecision(left_rows=3.0, right_rows=2.0, swapped=False, provenance="exact")
    hub = _hub()
    record_join_outcomes(hub, joined._plan, [decision], wall_ms=500.0)
    assert _join_evidence(hub) == 0.0
    record_join_outcomes(hub, joined._plan, [decision], wall_ms=12.0)
    assert _join_evidence(hub) > 0.0  # the control: a warm run is recorded


def test_selection_stamps_each_join_with_the_conditions_it_read_under():
    left = bt.from_pydict({"k": list(range(100)), "v": list(range(100))})
    joined = left.join(bt.from_pydict({"k": [1, 2], "w": [9, 8]}), on="k")
    ctx = OptimizerContext(
        config=active_config(),
        sources=joined._sources,
        hub=_hub(),
        estimator=StatsEstimator(joined._sources),
    )
    build_side_rule(joined._plan, ctx)
    (decision,) = ctx.notes["build_side_decisions"]
    assert decision.context is not None
    assert decision.context.residency == residency_of(joined._sources) == "resident"
    assert decision.context.scale == 2  # 102 rows in all


def test_the_key_space_is_bounded_and_every_key_a_digest():
    huge = OutcomeContext.measure(residency="read", rows=1e30, row_bytes=1e30)
    assert (huge.width, huge.scale) == (20, 12)
    assert OutcomeContext.measure(rows=0.0, row_bytes=float("nan")) == OutcomeContext()
    keys = outcome_keys("broadcast", huge)
    assert len(keys) == 4 and len(set(keys)) == 4
    assert all(len(k) == 16 and int(k, 16) >= 0 for k in keys)
    assert outcome_keys("broadcast") == keys[-1:]


def test_no_learned_key_carries_a_path_a_column_or_a_value(tmp_path):
    """A shared store holds what a workload learned, never what the workload was about."""
    from batcher import core

    secret = tmp_path / "patient_records"
    secret.mkdir()
    ssns = [f"123-45-{i:04d}" for i in range(2_000)]
    pq.write_table(
        pa.table({"patient_ssn": ssns, "amount": list(range(2_000))}), secret / "v.parquet"
    )
    flagged = {"patient_ssn": ssns[::7], "diagnosis_code": ["HIV-POSITIVE"] * len(ssns[::7])}
    query = (
        bt.read.parquet(str(secret / "v.parquet"))
        .join(bt.from_pydict(flagged), on="patient_ssn")
        .filter(bt.col("diagnosis_code") == "HIV-POSITIVE")
    )
    for _ in range(3):
        query.collect()
    hub = core.default_hub()
    raw = ("patient", "ssn", "diagnosis", "HIV", "123-45", str(tmp_path))
    names = [str(part) for key in hub._backend.keys("learned_params") for part in key]
    assert any(n.startswith("tuning.join_arm") for n in names)  # the control: it learned
    assert not [n for n in names if any(r in n for r in raw)]
