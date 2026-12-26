"""Metadata-driven distributed scheduling (Pillar B), tested without a cluster.

Covers the derivation chain end to end as pure/local logic: Kyber fills the
parallelism/credit axes from estimated rows (`annotate_ops`); Carbonite clamps
those into a per-task `SchedulingEnvelope`; the executor turns the envelope into Ray
`.options(...)` kwargs; the GPU tag flows and adapts from measured utilization; and
the AIMD credit window evolves from a congestion signal.
"""

from __future__ import annotations

import pytest

from batcher.carbonite import ResourceManager
from batcher.carbonite.policies import DefaultSchedulingPolicy
from batcher.config import active_config
from batcher.dist.executors.ray_runtime import task_options
from batcher.plan.ids import OpId
from batcher.plan.physical import PhysicalOp, PhysicalPlan
from batcher.plan.resource import ResourceBounds, SchedulingEnvelope

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _job_ships_batcher():
    """Pin the package-shipping decision, which is a process global this file must not read.

    `task_options` appends a `runtime_env` when the Ray *job* does not already ship batcher
    to its workers. That decision is a module global set by `_ensure_ray`, so whether it is
    set depends on whether some *earlier test in the session* brought Ray up — and these
    tests are documented as covering the envelope derivation "without a cluster". Left
    ambient, the five `task_options` assertions below pass alone and fail in the full suite,
    which is an order dependence rather than a behaviour anyone intended to assert.
    """
    from batcher.dist.executors.ray_runtime import scheduling

    before = (scheduling._JOB_SHIPS_BATCHER, scheduling._JOB_SHIPS_SESSION)
    scheduling.set_job_ships_batcher(True)
    try:
        yield
    finally:
        scheduling._JOB_SHIPS_BATCHER, scheduling._JOB_SHIPS_SESSION = before


def _plan(ops: list[PhysicalOp]) -> PhysicalPlan:
    return PhysicalPlan(ir={}, output_schema=None, ops=tuple(ops))


def _op(op_id: int, kind: str, mem: int, credits: int, par: int) -> PhysicalOp:
    return PhysicalOp(
        op_id=OpId(op_id),
        kind=kind,
        backend="native",
        algorithm="",
        bounds=ResourceBounds(m_max_bytes=mem, c_max_credits=credits, n_max_parallelism=par),
        inputs=(),
    )


# --- Kyber fills the parallelism / credit axes (B1) -----------------------------


def test_annotate_ops_scales_parallelism_with_rows():
    import batcher as bt
    from batcher.kyber.annotate import annotate_ops
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.kyber.cost import CostModel

    class _Source:
        """Source stub that reports a huge row count to the estimator."""

        def __init__(self, rows: int) -> None:
            self._rows = rows

        def row_count(self) -> int:
            return self._rows

    cfg = active_config()
    big = cfg.optimizer.target_rows_per_task * 5  # a breaker over this wants ~5 tasks
    ds = bt.from_pydict({"k": [1, 2], "v": [3, 4]}).group_by("k").agg(s=bt.col("v").sum())
    est = CardinalityEstimator([_Source(big)])
    ops = annotate_ops(ds._plan, est, cfg, CostModel(est))
    agg_op = next(op for op in ops if op.kind == "Aggregate")
    # A breaker over ~5×target rows wants multiple tasks and a positive credit window.
    assert agg_op.bounds.n_max_parallelism >= 2
    assert agg_op.bounds.c_max_credits >= 1


# --- Carbonite turns bounds into a per-task grant (B2) --------------------------


def test_scheduling_envelope_tracks_parallelism_and_clamps_memory():
    # Breaker wants 8 tasks and 64 MiB; available budget is tiny so per-task memory
    # is clamped to a fair share.
    plan = _plan([_op(0, "Aggregate", mem=64 << 20, credits=10, par=8)])
    rm = ResourceManager()
    env = rm.scheduling_envelope(plan)
    assert env.n_tasks >= 1
    assert env.num_cpus == active_config().execution.cpus_per_task
    assert env.credits >= 1  # granted from c_max_credits, never a stale 0
    assert env.memory_bytes > 0


def test_scheduling_envelope_honors_requested_workers():
    plan = _plan([_op(0, "Aggregate", mem=1 << 20, credits=4, par=99)])
    env = ResourceManager().scheduling_envelope(plan, requested_workers=3)
    assert env.n_tasks == 3  # an explicit request wins over the estimate


def test_scheduling_policy_passes_through_data_driven_fanout():
    # N11: the data-driven desired fan-out is NOT clamped to the driver's core
    # count — that would cap a large cluster job at the driver's cores. The
    # cluster-aware `clamp_workers` (in the dist layer) owns the real cap, so the
    # envelope reports the full data-driven want.
    from batcher.carbonite.base import ResourceContext

    cfg = active_config()
    ctx = ResourceContext(config=cfg)
    plan = _plan([_op(0, "Aggregate", mem=1 << 30, credits=4, par=10_000)])
    env = DefaultSchedulingPolicy().envelope(
        plan, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.n_tasks == 10_000


def test_scheduling_policy_unsized_falls_back_to_local_budget():
    # With no data-driven fan-out the policy falls back to the local cpu budget
    # (the best local guess); clamp_workers still caps it to the cluster.
    from batcher.carbonite.base import ResourceContext

    cfg = active_config()
    ctx = ResourceContext(config=cfg)
    plan = _plan([_op(0, "Scan", mem=0, credits=0, par=0)])
    env = DefaultSchedulingPolicy().envelope(
        plan, ctx, requested_workers=None, available_bytes=1 << 40
    )
    # The local budget is the *usable* CPU count (cgroup/affinity aware), not the host
    # core count — a throttled container fans out to what it may actually run on.
    from batcher._internal.hardware import available_cpu_count

    budget = cfg.execution.parallelism or available_cpu_count()
    assert env.n_tasks == max(1, budget)


def test_unsized_plan_gets_a_safe_spill_budget_not_unbounded():
    # No Kyber size estimate must NOT leave the worker unbounded (a 0 budget makes the
    # engine build no memory pool → OOM on large unknown data). Carbonite grants a
    # conservative fair-share spill budget so the query "just works" (spills) with no
    # user config. Fan-out still falls back to the cpu budget.
    plan = _plan([_op(0, "Scan", mem=0, credits=0, par=0)])
    env = ResourceManager().scheduling_envelope(plan)
    assert env.memory_bytes > 0  # a safe spill budget, never unbounded
    assert env.n_tasks >= 1


def test_unsized_plan_safe_budget_is_a_capped_fair_share():
    # The unsized-plan spill budget is a *soft fair share* of the budget per task —
    # never 0 (unbounded → OOM) and never the whole budget — and degrades to the old
    # "no hint" (0) only when the budget itself is unknown (a test stub).
    from batcher.carbonite.base import ResourceContext

    cfg = active_config()
    ctx = ResourceContext(config=cfg)
    plan = _plan([_op(0, "Scan", mem=0, credits=0, par=0)])
    avail = 8 << 30
    env = DefaultSchedulingPolicy().envelope(plan, ctx, requested_workers=4, available_bytes=avail)
    assert 0 < env.memory_bytes <= int(avail * cfg.memory.soft_limit) // 4
    env0 = DefaultSchedulingPolicy().envelope(plan, ctx, requested_workers=4, available_bytes=0)
    assert env0.memory_bytes == 0  # unknown budget → preserves the old no-hint behavior


# --- "Just works" for the regular user: no knobs → a complete, safe Ray config ---


def test_regular_user_query_auto_configures_every_ray_knob_with_no_input():
    # The contract: a regular user writes a query and sets NO Ray knobs (no num_workers,
    # num_cpus, memory, gpus, placement). The real optimize → scheduling_envelope chain
    # must derive a COMPLETE, valid Ray configuration on its own, for a challenging shape
    # (a filter + group-by breaker), and lower it to valid `.options()` kwargs.
    import batcher as bt
    from batcher.dist.executors.ray_runtime import task_options
    from batcher.kyber import optimize

    ds = (
        bt.from_pydict({"k": [i % 9 for i in range(900)], "v": [float(i) for i in range(900)]})
        .filter(bt.col("v") > 5)
        .group_by("k")
        .agg(s=bt.col("v").sum())
    )
    phys = optimize(ds._plan, sources=ds._sources)
    env = ResourceManager().scheduling_envelope(phys)  # requested_workers=None → user set nothing

    # Every Ray knob is populated and sane without any user input.
    assert env.n_tasks >= 1
    assert env.num_cpus > 0
    assert env.credits >= 1
    assert env.memory_bytes > 0  # spill-safe, never unbounded
    assert env.num_gpus == 0.0  # no GPU requested → none reserved (runs on CPU)
    assert env.placement_strategy in {"PACK", "SPREAD", "STRICT_PACK", "STRICT_SPREAD"}
    # It lowers to valid Ray `.options()` kwargs — no missing/None required fields.
    opts = task_options(env)
    assert opts["num_cpus"] > 0
    assert opts.get("memory", 1) > 0


def test_unestimable_plan_still_auto_configures_safely_no_oom():
    # The hardest case for "just works": Kyber's estimator abstains entirely (empty
    # bounds — an unbounded source or a shape it cannot size). The regular user still
    # gets a COMPLETE, spill-safe Ray config — no OOM, no manual num_workers/max-memory
    # rescue.
    env = ResourceManager().scheduling_envelope(_plan([]))  # abstain → no per-op bounds
    assert env.n_tasks >= 1
    assert env.num_cpus > 0
    assert env.credits >= 1
    assert env.memory_bytes > 0  # the OOM fix: a spill budget even with zero estimates


# --- Placement strategy: Kyber preference → Carbonite veto → dist resolve --------


def _breaker(par: int, prefers_local: bool) -> PhysicalOp:
    return PhysicalOp(
        op_id=OpId(0),
        kind="Aggregate",
        backend="native",
        algorithm="",
        bounds=ResourceBounds(
            m_max_bytes=1 << 20,
            c_max_credits=4,
            n_max_parallelism=par,
            prefers_locality=prefers_local,
        ),
        inputs=(),
    )


def test_envelope_picks_pack_only_for_a_small_local_shuffle_that_fits_a_node():
    from batcher.carbonite.base import ResourceContext

    cfg = active_config()
    ctx = ResourceContext(config=cfg)
    budget = cfg.execution.parallelism or __import__("os").cpu_count() or 4
    # Small breaker that prefers locality and fits one node → PACK (no cross-node shuffle).
    small = _plan([_breaker(par=2, prefers_local=True)])
    env = DefaultSchedulingPolicy().envelope(
        small, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.placement_strategy == "PACK"
    # Same locality preference, but a fan-out wider than a node's cores can't PACK → SPREAD.
    wide = _plan([_breaker(par=budget * 100, prefers_local=True)])
    env = DefaultSchedulingPolicy().envelope(
        wide, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.placement_strategy == "SPREAD"
    # A large shuffle (no locality preference) → SPREAD (distribute the network load).
    big = _plan([_breaker(par=2, prefers_local=False)])
    env = DefaultSchedulingPolicy().envelope(
        big, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.placement_strategy == "SPREAD"


def test_resolve_placement_strategy_against_live_nodes(monkeypatch):
    ray = pytest.importorskip("ray")
    from batcher.dist.executors.ray_runtime import scaling, scheduling

    pack = SchedulingEnvelope(placement_strategy="PACK")
    spread = SchedulingEnvelope(placement_strategy="SPREAD")
    # PACK preference is honored regardless of node count.
    monkeypatch.setattr(ray, "nodes", lambda: [{"Alive": True}, {"Alive": True}])
    assert scheduling._resolve_placement_strategy(pack) == "PACK"
    # SPREAD over >1 node → SPREAD; no envelope → SPREAD default.
    assert scheduling._resolve_placement_strategy(spread) == "SPREAD"
    assert scheduling._resolve_placement_strategy(None) == "SPREAD"
    # SPREAD on a single node buys nothing → degrade to PACK. The node list is read through
    # the `_LIVE_TTL_S` window, so drop it after shrinking the cluster mid-test.
    monkeypatch.setattr(ray, "nodes", lambda: [{"Alive": True}])
    scaling._reset_topology_cache()
    assert scheduling._resolve_placement_strategy(spread) == "PACK"


def test_annotate_ops_sets_locality_for_small_shuffle_only():
    import batcher as bt
    from batcher.kyber.annotate import annotate_ops
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.kyber.cost import CostModel

    class _Source:
        def __init__(self, rows: int) -> None:
            self._rows = rows

        def row_count(self) -> int:
            return self._rows

    cfg = active_config()
    ds = bt.from_pydict({"k": [1, 2], "v": [3, 4]}).group_by("k").agg(s=bt.col("v").sum())
    # A tiny shuffle (few rows × width) is below the locality threshold → prefers locality.
    small_est = CardinalityEstimator([_Source(10)])
    small = annotate_ops(ds._plan, small_est, cfg, CostModel(small_est))
    assert next(op for op in small if op.kind == "Aggregate").bounds.prefers_locality is True
    # A shuffle of ~locality_max_bytes *rows* (× width ≫ threshold) → no locality preference.
    # (This is the network PACK/SPREAD knob, split from the cache-sized broadcast threshold.)
    big_est = CardinalityEstimator([_Source(cfg.optimizer.locality_max_bytes)])
    big = annotate_ops(ds._plan, big_est, cfg, CostModel(big_est))
    assert next(op for op in big if op.kind == "Aggregate").bounds.prefers_locality is False


# --- Heterogeneous CPU+GPU cluster model (Phase 2) ------------------------------


def test_relational_envelope_prefers_cpu_only_nodes():
    # The relational (CPU shuffle) grant records the intent to keep its fleet off GPU
    # nodes; dist enforces it only when CPU-only capacity exists (a no-op otherwise).
    plan = _plan([_breaker(par=4, prefers_local=False)])
    env = ResourceManager().scheduling_envelope(plan)
    assert env.prefer_cpu_only_nodes is True
    assert env.num_gpus == 0.0  # relational path never asks for a GPU here


def test_node_classes_and_cpu_only_can_host(monkeypatch):
    ray = pytest.importorskip("ray")
    from batcher.dist.executors.ray_runtime import scaling

    # A mixed cluster: two 8-core CPU-only nodes and one 16-core A100 GPU node.
    mixed = [
        {"Alive": True, "Resources": {"CPU": 8.0}},
        {"Alive": True, "Resources": {"CPU": 8.0}},
        {
            "Alive": True,
            "Resources": {"CPU": 16.0, "GPU": 4.0},
            "Labels": {"ray.io/accelerator-type": "A100"},
        },
        {"Alive": False, "Resources": {"CPU": 99.0}},  # dead node ignored
    ]
    monkeypatch.setattr(ray, "nodes", lambda: mixed)
    classes = scaling.node_classes()
    assert len(classes) == 3  # the dead node is dropped
    assert sum(1 for c in classes if c["gpus"] > 0) == 1
    assert any(c["accelerator_type"] == "A100" for c in classes)
    # 16 CPU-only cores can host 8 one-core workers, but not 32.
    assert scaling.cpu_only_can_host(8, 1.0) is True
    assert scaling.cpu_only_can_host(32, 1.0) is False

    # A homogeneous CPU cluster → no GPU nodes to avoid ⇒ no restriction (False).
    # The live reads are windowed for `_LIVE_TTL_S`, so a cluster swapped *within* one test is
    # invisible until the window drops; production never changes shape that fast, tests do.
    monkeypatch.setattr(ray, "nodes", lambda: [{"Alive": True, "Resources": {"CPU": 8.0}}])
    scaling._reset_topology_cache()
    assert scaling.cpu_only_can_host(4, 1.0) is False


# --- Worker engine config inherits the per-task envelope budget (OOM survival) --


def test_engine_config_json_folds_envelope_budget():
    # With an ambient envelope, the per-task memory grant is folded into the
    # worker engine config's `memory_budget_bytes`, so each distributed worker's
    # `execute_plan` spills its reducer bucket within its share instead of OOMing.
    import json

    from batcher.config import MemoryConfig
    from batcher.dist.executors.ray_runtime import (
        capacity,
        engine_config_json,
        reset_scheduling_envelope,
        set_scheduling_envelope,
    )

    # No envelope → the single-node default budget. That is the static
    # `default_total_bytes` envelope, never 0: a 0 would mean "unbounded" to the data
    # plane and disarm its spill machinery on every worker.
    default_budget = int(MemoryConfig().default_total_bytes * MemoryConfig().hard_limit)
    base = json.loads(engine_config_json())
    assert base["memory_budget_bytes"] == default_budget

    env = SchedulingEnvelope(num_cpus=1.0, memory_bytes=4 << 20, num_gpus=0.0, n_tasks=4, credits=4)
    token = set_scheduling_envelope(env)
    try:
        cfg = json.loads(engine_config_json())
        # The grant enables spill, with headroom above it: the grant is Ray's *reservation*
        # and a point estimate, so making it the spill threshold too meant any under-estimate
        # spilled. `SPILL_HEADROOM` lifts the threshold and leaves the reservation alone.
        assert cfg["memory_budget_bytes"] >= 4 << 20
        assert cfg["memory_budget_bytes"] == capacity.spill_budget(4 << 20, 4)
        assert cfg["memory_budget_bytes"] < default_budget  # still bounded, still spills
        # The other knobs are still the driver's config (not lost in the merge).
        assert cfg["morsel_rows"] == base["morsel_rows"]
    finally:
        reset_scheduling_envelope(token)

    # A zero-memory (unsized) envelope leaves the config untouched — it falls back to
    # the driver's default budget rather than to an unbounded data plane.
    zero_env = SchedulingEnvelope(num_cpus=1.0, memory_bytes=0, num_gpus=0.0, n_tasks=2, credits=4)
    token = set_scheduling_envelope(zero_env)
    try:
        assert json.loads(engine_config_json())["memory_budget_bytes"] == default_budget
    finally:
        reset_scheduling_envelope(token)


def test_engine_config_json_takes_tighter_of_envelope_and_global_cap():
    # When the user has also set a global memory cap, the worker honors whichever
    # is tighter: a reducer must not exceed the smaller of its per-task grant and
    # the global spill cap.
    import json

    from batcher.config import Config, MemoryConfig, config_context
    from batcher.dist.executors.ray_runtime import (
        capacity,
        engine_config_json,
        reset_scheduling_envelope,
        set_scheduling_envelope,
    )

    with config_context(Config().replace(memory=MemoryConfig(max_memory_bytes=8 << 20))):
        global_cap = json.loads(engine_config_json())["memory_budget_bytes"]
        assert global_cap > 0  # cap is active even with no envelope

        # Envelope grant smaller than the global cap → envelope wins.
        small = SchedulingEnvelope(
            num_cpus=1.0, memory_bytes=1 << 20, num_gpus=0.0, n_tasks=4, credits=4
        )
        token = set_scheduling_envelope(small)
        try:
            budget = json.loads(engine_config_json())["memory_budget_bytes"]
            assert budget == min(global_cap, capacity.spill_budget(1 << 20, 4))
            assert budget <= global_cap  # the cap is never exceeded by the headroom
        finally:
            reset_scheduling_envelope(token)

        # Envelope grant larger than the global cap → the global cap wins.
        large = SchedulingEnvelope(
            num_cpus=1.0, memory_bytes=64 << 20, num_gpus=0.0, n_tasks=4, credits=4
        )
        token = set_scheduling_envelope(large)
        try:
            assert json.loads(engine_config_json())["memory_budget_bytes"] == global_cap
        finally:
            reset_scheduling_envelope(token)


# --- Executor turns the envelope into Ray .options() (B3) -----------------------


def test_task_options_builds_ray_kwargs():
    env = SchedulingEnvelope(num_cpus=2.0, memory_bytes=1000, num_gpus=1.0, n_tasks=4, credits=8)
    assert task_options(env) == {"num_cpus": 2.0, "memory": 1000, "num_gpus": 1.0}


def test_task_options_omits_gpu_when_zero():
    # A CPU-only task must never request a GPU (unschedulable on GPU-less clusters).
    env = SchedulingEnvelope(num_cpus=1.0, memory_bytes=0, num_gpus=0.0, n_tasks=2, credits=4)
    opts = task_options(env)
    assert "num_gpus" not in opts
    assert "memory" not in opts  # unsized → no soft hint
    assert opts == {"num_cpus": 1.0}


def test_task_options_none_envelope_is_empty():
    assert task_options(None) == {}


def test_task_options_carries_fractional_cpu():
    # A CPU-light stage asks for <1 CPU so Ray packs more than one per core.
    env = SchedulingEnvelope(num_cpus=0.5, memory_bytes=0, num_gpus=0.0, n_tasks=4, credits=4)
    assert task_options(env) == {"num_cpus": 0.5}


# --- Fractional CPU: per-operator share → envelope → clamp ----------------------


def _cpu_op(op_id: int, kind: str, cpu: float) -> PhysicalOp:
    return PhysicalOp(
        op_id=OpId(op_id),
        kind=kind,
        backend="native",
        algorithm="",
        bounds=ResourceBounds(
            m_max_bytes=0, c_max_credits=0, n_max_parallelism=0, c_cpu_shares=cpu
        ),
        inputs=(),
    )


def test_envelope_cpu_is_dominant_operator_share():
    from batcher.carbonite.base import ResourceContext

    cfg = active_config()
    ctx = ResourceContext(config=cfg)
    # A pure scan→filter plan asks for the CPU-light fraction (packs tighter).
    light = _plan([_cpu_op(0, "Scan", 0.5), _cpu_op(1, "Filter", 0.5)])
    env = DefaultSchedulingPolicy().envelope(
        light, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.num_cpus == 0.5
    # Add a breaker (full core) and the dominant share pulls back to 1.0.
    heavy = _plan([_cpu_op(0, "Scan", 0.5), _cpu_op(1, "Aggregate", 1.0)])
    env = DefaultSchedulingPolicy().envelope(
        heavy, ctx, requested_workers=None, available_bytes=1 << 40
    )
    assert env.num_cpus == 1.0


def test_kyber_annotates_cpu_light_with_fraction():
    import batcher as bt
    from batcher.kyber.annotate import annotate_ops
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.kyber.cost import CostModel

    cfg = active_config()
    ds = bt.from_pydict({"k": [1, 2], "v": [3, 4]}).filter(bt.col("v") > 0)
    est = CardinalityEstimator([])
    ops = annotate_ops(ds._plan, est, cfg, CostModel(est))
    filt = next(op for op in ops if op.kind == "Filter")
    scan = next(op for op in ops if op.kind == "Scan")
    assert filt.bounds.c_cpu_shares == cfg.execution.cpu_share_io
    assert scan.bounds.c_cpu_shares == cfg.execution.cpu_share_io


def test_recommend_num_cpus_adapts_to_utilization():
    from batcher.kyber.cpu_shares import recommend_num_cpus

    # No measurement → keep the static prior.
    assert recommend_num_cpus(None, 0.5) == 0.5
    assert recommend_num_cpus(0.0, 0.5) == 0.5
    # CPU-bound family → near a whole core (overrides a light prior).
    assert recommend_num_cpus(0.95, 0.5) == 0.95
    # IO-bound family → floored at cpu_share_min (never an unschedulable sliver).
    assert recommend_num_cpus(0.05, 1.0) == active_config().execution.cpu_share_min
    # Never exceeds a whole core.
    assert recommend_num_cpus(1.5, 0.5) == active_config().execution.cpus_per_task


def test_load_cpu_utilization_medians_by_kind():
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend
    from batcher.plan.feedback import OperatorFeedback
    from batcher.plan.ids import OpId

    hub = MetadataHub(InProcessBackend())
    n = active_config().optimizer.cost_calibration_min_samples
    for _ in range(n):
        hub.record(
            OperatorFeedback(
                op_id=OpId(0),
                kind="filter",
                n_actual=100,
                t_op_ms=1.0,
                m_peak_bytes=0,
                selectivity=1.0,
                batch_size=1,
                cpu_utilization=0.9,
            )
        )
    # An unmeasured (0.0) row must not pull the learned value down.
    hub.record(
        OperatorFeedback(
            op_id=OpId(1),
            kind="filter",
            n_actual=1,
            t_op_ms=1.0,
            m_peak_bytes=0,
            selectivity=1.0,
            batch_size=1,
            cpu_utilization=0.0,
        )
    )
    from batcher.kyber.cpu_shares import load_cpu_utilization

    util = load_cpu_utilization(hub)
    assert util["filter"] == 0.9
    # A kind with too few samples is absent (keeps its static prior).
    assert "scan" not in util


def test_annotate_ops_overrides_static_cpu_with_learned():
    import batcher as bt
    from batcher.kyber.annotate import annotate_ops
    from batcher.kyber.cardinality import CardinalityEstimator
    from batcher.kyber.cost import CostModel

    cfg = active_config()
    ds = bt.from_pydict({"k": [1, 2], "v": [3, 4]}).filter(bt.col("v") > 0)
    # Cold start: Filter keeps the CPU-light prior.
    est = CardinalityEstimator([])
    cold = annotate_ops(ds._plan, est, cfg, CostModel(est))
    filt_cold = next(op for op in cold if op.kind == "Filter")
    assert filt_cold.bounds.c_cpu_shares == cfg.execution.cpu_share_io
    # Learned: a CPU-bound filter (regex-heavy) measured at 0.95 → near a whole core.
    warm = annotate_ops(ds._plan, est, cfg, CostModel(est), {"filter": 0.95})
    filt_warm = next(op for op in warm if op.kind == "Filter")
    assert filt_warm.bounds.c_cpu_shares == 0.95


def test_learned_cpu_flows_through_optimizer_into_envelope():
    # The whole adaptive CPU loop, end to end through the *real* Optimizer and
    # ResourceManager: recorded utilization → load_cpu_utilization (inside optimize)
    # → annotate_ops c_cpu_shares → envelope.num_cpus. Proves the class→IR-tag bridge
    # and the wiring actually fire (not just the pieces in isolation).
    import batcher as bt
    from batcher.carbonite import ResourceManager
    from batcher.kyber import optimize
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend
    from batcher.plan.feedback import OperatorFeedback
    from batcher.plan.ids import OpId

    cfg = active_config()
    hub = MetadataHub(InProcessBackend())
    # A CPU-bound filter family, measured well above its static 0.5 prior.
    for _ in range(cfg.optimizer.cost_calibration_min_samples):
        hub.record(
            OperatorFeedback(
                op_id=OpId(0),
                kind="filter",
                n_actual=1,
                t_op_ms=1.0,
                m_peak_bytes=0,
                selectivity=1.0,
                batch_size=1,
                cpu_utilization=0.9,
            )
        )
    ds = bt.from_pydict({"k": [1, 2, 3], "v": [4, 5, 6]}).filter(bt.col("v") > 0)
    phys = optimize(ds._plan, sources=ds._sources, hub=hub)
    filt = next(op for op in phys.ops if op.kind == "Filter")
    assert filt.bounds.c_cpu_shares == 0.9, "learned utilization overrode the static prior"
    # And it reaches the per-task grant Carbonite hands the distributed executor.
    env = ResourceManager().scheduling_envelope(phys)
    assert env.num_cpus >= 0.9


def test_record_exec_metrics_computes_cpu_utilization():
    import json

    from batcher.core import record_exec_metrics
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend

    hub = MetadataHub(InProcessBackend())
    elapsed = 1_000_000  # 1 ms wall
    threads = 8  # the engine's reported live pool size — NOT a guessed host count
    cpu = int(0.5 * elapsed * threads)  # half the allocated cores kept busy
    doc = {
        "ops": [
            {
                "op_id": 0,
                "kind": "filter",
                "rows_in": 10,
                "rows_out": 5,
                "elapsed_ns": elapsed,
                "cpu_ns": cpu,
                "threads": threads,
                "peak_bytes": 0,
                "spilled": False,
                "backend": "interp",
            }
        ]
    }
    record_exec_metrics(hub, json.dumps(doc), batch_size=16384)
    row = hub.op_stats_by_kind()["filter"][0]
    assert abs(row["cpu_utilization"] - 0.5) < 1e-9
    # A document without cpu_ns (older engine) records 0.0 (unmeasured), never crashes.
    doc["ops"][0].pop("cpu_ns")
    record_exec_metrics(hub, json.dumps(doc), batch_size=16384)
    assert hub.op_stats_by_kind()["filter"][1]["cpu_utilization"] == 0.0


# --- Fractional GPU rides the same float plumbing as CPU ------------------------


def test_fractional_gpu_round_trips_through_options_and_bundle():
    from batcher.dist.executors.ray_runtime.scheduling import _bundle

    env = SchedulingEnvelope(num_cpus=0.5, memory_bytes=0, num_gpus=0.25, n_tasks=2, credits=4)
    # Ray scheduling kwargs carry the fractional GPU verbatim (so 4 actors pack a GPU).
    assert task_options(env) == {"num_cpus": 0.5, "num_gpus": 0.25}
    # The placement-group bundle reserves the same fractional GPU + CPU.
    assert _bundle(env) == {"CPU": 0.5, "GPU": 0.25}


def test_clamp_workers_packs_fractional_cpu(monkeypatch):
    ray = pytest.importorskip("ray")
    from batcher.dist.executors import ray_runtime
    from batcher.dist.executors.ray_runtime import capacity, scaling

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    # clamp_workers reads cluster_topology from its own module (scaling), so patch it there —
    # patching only the ray_runtime re-export would not reach the in-module lookup.
    monkeypatch.setattr(scaling, "cluster_topology", lambda: {"nodes": 1, "cpus": 8.0, "gpus": 0.0})
    # The per-node bound reads the live census, which a Ray cluster an earlier test started
    # answers with the real machine (4 cores on CI: 8 workers, not 16). Unreadable is the
    # state this test models, and it is what `placeable_workers` returns with no cluster.
    monkeypatch.setattr(capacity, "placeable_workers", lambda *a, **k: None)
    # 0.5 CPU/task → 16 tasks fit on 8 cores; 1.0 reproduces today's count; 2.0 → 4.
    assert ray_runtime.clamp_workers(16, 0.5) == 16
    assert ray_runtime.clamp_workers(20, 0.5) == 16  # over-subscribed → clamp to 16
    assert ray_runtime.clamp_workers(8, 1.0) == 8
    assert ray_runtime.clamp_workers(10, 1.0) == 8  # the pre-existing 1-CPU behavior
    assert ray_runtime.clamp_workers(8, 2.0) == 4


def test_object_store_memory_only_on_local_start(monkeypatch):
    # The object-store knob is applied only when batcher starts a *local* Ray; attaching
    # to an existing cluster must not pass it (Ray rejects `object_store_memory` there).
    from batcher.config import Config, DistributedConfig, config_context
    from batcher.dist.executors.ray_runtime.lifecycle import _ray_init_kwargs

    # Clear address + managed-cluster signals so this exercises the genuine local-start
    # path (a managed signal would route to attach, which drops these local-only knobs).
    for _var in ("RAY_ADDRESS", "ANYSCALE_SESSION_ID", "ANYSCALE_CLUSTER_ID"):
        monkeypatch.delenv(_var, raising=False)
    with config_context(
        Config().replace(distributed=DistributedConfig(object_store_memory_bytes=2 << 30))
    ):
        kw = _ray_init_kwargs(4)
        assert kw["object_store_memory"] == 2 << 30
        assert kw["num_cpus"] == 4
    with config_context(
        Config().replace(
            distributed=DistributedConfig(
                ray_address="auto", trust_cluster_image=True, object_store_memory_bytes=2 << 30
            )
        )
    ):
        kw = _ray_init_kwargs(4)
        assert "object_store_memory" not in kw  # never sent when attaching to a cluster
        assert "num_cpus" not in kw


def test_fault_options_from_config():
    """Task retries come from config; `retry_on_transient` toggles retry_exceptions."""
    from batcher.config import Config, DistributedConfig, config_context
    from batcher.dist.executors.ray_runtime import actor_fault_options, fault_options

    with config_context(
        Config().replace(
            distributed=DistributedConfig(
                task_max_retries=4,
                retry_on_transient=True,
                actor_max_restarts=3,
                actor_max_task_retries=2,
            )
        )
    ):
        opts = fault_options()
        assert opts["max_retries"] == 4
        # An **allowlist**, not `True`. `True` retries every application exception, so a
        # deterministic UDF bug runs `max_retries + 1` times across the fleet before anything
        # here sees it — the exact failure the recovery loop exists to avoid.
        assert isinstance(opts["retry_exceptions"], list)
        assert actor_fault_options() == {"max_restarts": 3, "max_task_retries": 2}

    with config_context(
        Config().replace(
            distributed=DistributedConfig(task_max_retries=0, retry_on_transient=False)
        )
    ):
        # retry_exceptions omitted when transient retries are off.
        assert fault_options() == {"max_retries": 0}


def test_ray_retries_only_the_transient_exception_types():
    """The allowlist is the retryable half of the shared taxonomy, restricted to what Ray can
    match — a class, by `isinstance`.

    Asserted in both directions. A deterministic bug must be absent, or the narrowing bought
    nothing; a transient must be present, or Ray stops retrying what it used to. Narrowing
    cannot lose a retry either way, because anything Ray declines still reaches
    `gather_map_results`, which applies the full classifier (messages and cause chains, not
    just types) — but it can only be *checked* here."""
    from batcher.dist.executors.ray_runtime.policies import transient_exception_allowlist

    allow = transient_exception_allowlist()
    assert all(isinstance(t, type) and issubclass(t, BaseException) for t in allow)

    # Present: the transient conditions a rerun genuinely clears.
    assert MemoryError in allow
    assert TimeoutError in allow
    # By base class, since Ray matches instances: the four socket errors are subclasses.
    assert ConnectionError in allow
    for sub in (ConnectionResetError, ConnectionRefusedError, BrokenPipeError):
        assert any(issubclass(sub, t) for t in allow), sub

    # Absent: a deterministic bug fails identically on every worker.
    for bug in (KeyError, TypeError, ValueError, ZeroDivisionError, AttributeError):
        assert not any(issubclass(bug, t) for t in allow), bug


def test_the_allowlist_agrees_with_the_shared_failure_taxonomy():
    """`classify` is the one taxonomy the single-node executor and the scheduler share, so an
    allowlist that disagreed with it would be the second, different retry rule its docstring
    warns about. Every entry must classify as retryable."""
    from batcher.carbonite.resilience import is_retryable
    from batcher.dist.executors.ray_runtime.policies import transient_exception_allowlist

    for exc_type in transient_exception_allowlist():
        try:
            instance = exc_type("probe")
        except Exception:  # a type this test cannot construct is not one to assert about
            continue
        assert is_retryable(instance), f"{exc_type.__name__} is allowlisted but not retryable"


def test_ray_accepts_the_allowlist():
    """The positive control: Ray's `retry_exceptions` took only a bool for a long time, and a
    rejected value would fail every task submission — while both assertions above still pass."""
    import pytest

    ray = pytest.importorskip("ray")
    from batcher.dist.executors.ray_runtime.policies import fault_options

    ray.remote(lambda: None).options(**fault_options())


# --- GPU tag + utilization feedback loop (B4) -----------------------------------


def test_recommend_num_gpus_adapts_to_utilization():
    from batcher.ml.gpu import recommend_num_gpus

    assert recommend_num_gpus(None, 1.0) == 1.0  # no measurement → keep
    assert recommend_num_gpus(0.2, 1.0) == 0.25  # idle whole GPU → pack onto a fraction
    assert recommend_num_gpus(0.95, 0.5) == 1.0  # saturated fraction → whole GPU
    assert recommend_num_gpus(0.7, 1.0) == 1.0  # mid-range → keep


def test_gpu_utilization_round_trips_through_hub():
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends import InProcessBackend
    from batcher.ml.gpu import load_gpu_utilization, record_gpu_utilization

    hub = MetadataHub(InProcessBackend())
    record_gpu_utilization(hub, "pipe", 0.4)
    record_gpu_utilization(hub, "pipe", 0.6)  # exp-smoothed
    util = load_gpu_utilization(hub, "pipe")
    assert util is not None and 0.4 <= util <= 0.6


# --- AIMD credit window (B5) ----------------------------------------------------


def test_aimd_window_grows_and_shrinks():
    aimd = ResourceManager().adaptive_flow_control()
    start = aimd.window
    shrunk = aimd.observe(congested=True)
    grown = aimd.observe(congested=False)
    assert shrunk < start  # multiplicative decrease on congestion
    assert grown > shrunk  # additive increase when clear


def test_shuffle_session_adaptive_window_consumes_pressure():
    # The session's window follows the AIMD controller, which consumes a congestion
    # signal — tested directly without a live Flight transfer.
    from batcher.carbonite.policies import AIMDFlowControl
    from batcher.carbonite.transfer.session import ShuffleSession

    fc = AIMDFlowControl()
    session = ShuffleSession(flow_control=fc)
    assert session._window() == fc.window
    fc.observe(congested=True)
    assert session._window() == fc.window  # window tracks the controller


@pytest.fixture
def worker_nodes(monkeypatch):
    """Four 64 GB worker nodes of one worker each, scheduled from a driver short of memory."""
    from batcher.carbonite.memory import probe
    from batcher.dist import executor
    from batcher.dist.executors.ray_runtime import capacity

    monkeypatch.setattr(probe, "available_bytes", lambda: 4 << 30)
    monkeypatch.setattr(capacity, "worker_node_memory_bytes", lambda: 64 << 30)
    monkeypatch.setattr(executor, "_worker_node_cpus", lambda: [16.0] * 4)
    return capacity


def test_the_spill_headroom_survives_the_calls_a_worker_overlaps(worker_nodes):
    """Headroom divided among four calls left each one the bare estimate, so every join spilled."""
    from batcher.dist.executors.ray_runtime.scheduling import FLEET_CONCURRENCY

    estimate = 150 << 20
    each = worker_nodes.spill_budget(estimate, 4, 15.0) // FLEET_CONCURRENCY
    assert each == worker_nodes.SPILL_HEADROOM * estimate


def test_a_larger_fleet_does_not_shrink_what_each_worker_may_hold(worker_nodes):
    budgets = {worker_nodes.spill_budget(150 << 20, n, 15.0) for n in (4, 100)}
    assert len(budgets) == 1


def test_the_spill_headroom_stops_at_the_workers_share_of_its_node(worker_nodes):
    from batcher.config import active_config

    usable = int((64 << 30) * active_config().memory.soft_limit)
    assert worker_nodes.spill_budget(8 << 30, 4, 15.0) == usable
    # Sixteen one-core tasks to a node share it.
    assert worker_nodes.spill_budget(3 << 30, 64, 1.0) == usable // 16
