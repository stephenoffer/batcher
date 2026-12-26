"""Unit tests for the conductor's adaptive-tuning decisions (`batcher.api` wiring).

Each decision is checked twice: **cold** (an empty hub → the conductor keeps its static
default, so a first run is unchanged) and **warm** (seeded measured signals → the decision
moves to the learned value). These pin the *decision*; result-invariance (tuning on/off →
identical results) is proven in `tests/differential/test_diff_conductor_tuning.py`.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher.kyber.signature import plan_signature
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend

pytestmark = pytest.mark.unit


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


# --- 1 + 2. resolve_adaptive learned router ⇄ record_adaptive_route ---------------------------
def test_resolve_adaptive_learned_router_cold_and_warm(monkeypatch):
    from batcher.api.adaptive import gating, resolve_adaptive
    from batcher.kyber.learned_tuning import record_adaptive_route

    left = bt.from_arrow(pa.table({"k": list(range(20)), "x": list(range(20))}))
    right = bt.from_arrow(pa.table({"k": [1, 2], "w": [9, 8]}))
    third = bt.from_arrow(pa.table({"k": [1, 2], "z": [5, 6]}))
    # Three tables, so the top join has a *breaker-produced* operand whose size is only an
    # estimate — the precondition for staging to be a candidate at all (see below).
    ds = left.join(right, on="k").join(third, on="k")
    hub = _hub()
    # Small inputs: the size floor refuses staging outright, before anything learned.
    assert resolve_adaptive("auto", ds._plan, ds._sources, hub) is False

    # Above the floor, a history where staging measured far cheaper turns it on.
    monkeypatch.setattr(gating, "_ADAPTIVE_MIN_ROWS_PER_STAGE", 1)
    sig = plan_signature(ds._plan)
    for _ in range(4):
        record_adaptive_route(hub, sig, "staged", 10.0)
        record_adaptive_route(hub, sig, "one_shot", 1000.0)
    assert resolve_adaptive("auto", ds._plan, ds._sources, hub) is True


def test_the_staged_arm_is_not_offered_when_it_could_only_lose(monkeypatch):
    """A route bandit may only range over arms that could win.

    Staging exists to replace a *guessed* operand size with a measured one. When every join
    operand is already confidently sized, staging measures nothing the optimizer does not
    already know and can only add its own materialization — so it is withheld, exactly as
    `sort_merge` is withheld from a join whose build fits memory. Without this, UCB1 keeps
    giving the arm a turn and re-paying a cost it can never recover: measured on
    `lineitem ⋈ orders` at TPC-H sf10 (both scans EXACT-sized), the converged one-shot route
    runs 132 ms and the periodic staged exploration 283-470 ms.
    """
    from batcher.api.adaptive import gating, resolve_adaptive
    from batcher.kyber.learned_tuning import record_adaptive_route

    left = bt.from_arrow(pa.table({"k": list(range(20)), "x": list(range(20))}))
    right = bt.from_arrow(pa.table({"k": [1, 2], "w": [9, 8]}))
    ds = left.join(right, on="k")  # both operands are scans: exact sizes, nothing to learn
    hub = _hub()
    monkeypatch.setattr(gating, "_ADAPTIVE_MIN_ROWS_PER_STAGE", 1)
    sig = plan_signature(ds._plan)
    # A history that would otherwise be decisive for staging.
    for _ in range(4):
        record_adaptive_route(hub, sig, "staged", 10.0)
        record_adaptive_route(hub, sig, "one_shot", 1000.0)
    assert resolve_adaptive("auto", ds._plan, ds._sources, hub) is False


def test_the_size_floor_binds_the_learned_router_too(monkeypatch):
    """A plan signature is scale-blind, so a route learned at scale must not replay below it.

    `plan_signature` normalizes literals so statistics generalize across runs; the same query
    over sf1 and sf10 therefore shares a signature. Consulting the router before the size floor
    replayed sf10's routes at interactive scale and took TPC-H q8 from 18.8 ms to 181.9 ms.
    """
    from batcher.api.adaptive import gating, resolve_adaptive
    from batcher.kyber.learned_tuning import record_adaptive_route

    left = bt.from_arrow(pa.table({"k": list(range(20)), "x": list(range(20))}))
    right = bt.from_arrow(pa.table({"k": [1, 2], "w": [9, 8]}))
    third = bt.from_arrow(pa.table({"k": [1, 2], "z": [5, 6]}))
    # Three tables, so staging is a candidate at all and the floor is the only thing under
    # test here (see `test_the_staged_arm_is_not_offered_when_it_could_only_lose`).
    ds = left.join(right, on="k").join(third, on="k")
    hub = _hub()
    sig = plan_signature(ds._plan)
    for _ in range(4):
        record_adaptive_route(hub, sig, "staged", 10.0)
        record_adaptive_route(hub, sig, "one_shot", 1000.0)

    # The very same history that turns staging on above the floor is ignored below it.
    monkeypatch.setattr(gating, "_ADAPTIVE_MIN_ROWS_PER_STAGE", 1)
    assert resolve_adaptive("auto", ds._plan, ds._sources, hub) is True
    monkeypatch.setattr(gating, "_ADAPTIVE_MIN_ROWS_PER_STAGE", 20_000_000)
    assert resolve_adaptive("auto", ds._plan, ds._sources, hub) is False


def test_resolve_adaptive_explicit_flag_ignores_learning():
    from batcher.api.adaptive import resolve_adaptive
    from batcher.kyber.learned_tuning import record_adaptive_route

    ds = bt.from_arrow(pa.table({"x": [1, 2, 3]})).filter(col("x") > 0)
    hub = _hub()
    for _ in range(4):
        record_adaptive_route(hub, plan_signature(ds._plan), "staged", 10.0)
        record_adaptive_route(hub, plan_signature(ds._plan), "one_shot", 1000.0)
    assert resolve_adaptive(False, ds._plan, ds._sources, hub) is False
    assert resolve_adaptive(True, ds._plan, ds._sources, hub) is True


# --- 3. auto_num_partitions seeded from measured shuffle rows --------------------------------
def test_auto_num_partitions_prefers_learned_count():
    from batcher.api.orchestration import auto_num_partitions
    from batcher.config import active_config
    from batcher.kyber.learned_tuning import record_partition_rows

    ds = (
        bt.from_arrow(pa.table({"k": [1, 2, 1, 2], "v": [1, 2, 3, 4]}))
        .group_by("k")
        .agg(s=col("v").sum())
    )
    hub = _hub()
    cold = auto_num_partitions(ds._plan, ds._sources, hub)

    target = active_config().optimizer.target_rows_per_task
    record_partition_rows(hub, plan_signature(ds._plan), float(target * 10))
    warm = auto_num_partitions(ds._plan, ds._sources, hub)
    assert warm == 10  # ceil(10*target / target), clamped into [4, 4096]
    assert cold != warm


# --- 8. resolve_distributed uses the learned per-signature size ------------------------------
@pytest.fixture
def _multinode(monkeypatch):
    class _Ray:
        @staticmethod
        def is_initialized():
            return True

    monkeypatch.setitem(__import__("sys").modules, "ray", _Ray)
    monkeypatch.setattr("batcher.dist.cluster_topology", lambda: {"nodes": 4}, raising=False)


class _UnknownSizeSource:
    """A source that cannot cheaply report a row count (→ distribute, absent other signal)."""

    def row_count(self) -> int | None:
        return None


def test_resolve_distributed_learned_small_stays_single_node(_multinode):
    from batcher import core, kyber
    from batcher.api.terminal.routing import resolve_distributed

    ds = bt.from_arrow(pa.table({"x": [1, 2, 3]})).filter(col("x") > 0)
    # Unknown source size → cold "auto" distributes (safe for large/unknown data).
    assert resolve_distributed("auto", ds._plan, [_UnknownSizeSource()]) is True
    # But once we've MEASURED this shape as tiny, it stays single-node (dodge the fan-out tax).
    kyber.record_execution(core.default_hub(), ds._plan, 100)
    assert resolve_distributed("auto", ds._plan, [_UnknownSizeSource()]) is False


def test_resolve_distributed_learned_large_distributes(_multinode):
    from batcher import core, kyber
    from batcher.api.terminal.routing import resolve_distributed
    from batcher.config import active_config

    ds = bt.from_arrow(pa.table({"x": [1, 2, 3]})).filter(col("x") > 0)
    big = active_config().distributed.distribute_min_rows * 5
    kyber.record_execution(core.default_hub(), ds._plan, big)
    assert resolve_distributed("auto", ds._plan, [_UnknownSizeSource()]) is True


# --- 9. learned_num_workers ------------------------------------------------------------------
def test_learned_num_workers_cold_and_warm():
    from batcher.api.tuning import learned_num_workers
    from batcher.config import active_config

    ds = bt.from_arrow(pa.table({"k": [1, 2], "v": [1, 2]})).group_by("k").agg(s=col("v").sum())
    hub = _hub()
    # No hub → the scheduler keeps its own default.
    assert learned_num_workers(None, ds._plan, ds._sources, 8) is None

    target = active_config().optimizer.target_rows_per_task
    from batcher import kyber

    kyber.record_execution(hub, ds._plan, target * 10)  # measured 10 workers' worth of data
    assert learned_num_workers(hub, ds._plan, ds._sources, 20) == 10
    assert learned_num_workers(hub, ds._plan, ds._sources, 4) == 4  # clamped to the cluster


@pytest.mark.parametrize(
    ("topology", "rows", "workers"),
    [
        ({"nodes": 1, "cpus": 16}, 1_000_000_000, 4),  # a lone node is divided among workers
        ({"nodes": 1, "cpus": 16}, 1_000, 1),  # little data still needs only one
        ({"nodes": 1, "cpus": 2}, 1_000_000_000, 1),
        ({"nodes": 8, "cpus": 128}, 1_000_000_000, 8),  # one worker a node
        ({"nodes": 0, "cpus": 0}, 1_000_000_000, None),  # Ray is not up: the plan's own size
    ],
)
def test_distributed_grant_sizes_a_lone_node_by_its_cores(monkeypatch, topology, rows, workers):
    from types import SimpleNamespace

    from batcher import dist
    from batcher.api.tuning import decisions

    monkeypatch.setattr(dist, "cluster_topology", lambda: topology)
    monkeypatch.setattr(decisions, "total_source_rows", lambda _sources: rows)
    asked: list[int | None] = []
    rm = SimpleNamespace(scheduling_envelope=lambda _opt, n: asked.append(n))
    ds = bt.from_pydict({"a": [1]})
    ctx = SimpleNamespace(num_workers=None, hub=_hub())
    explicit, _ = decisions.distributed_grant(
        rm, SimpleNamespace(ops=[]), ds._plan, ds._sources, ctx
    )
    assert (explicit, asked) == (None, [workers])


# --- 5 + 6 + 7. join-outcome recording closes the bandit / crossover loops -------------------
def test_record_join_outcomes_feeds_the_bandit():
    from batcher.api.tuning import record_join_outcomes
    from batcher.kyber.learned_tuning import learned_join_strategy
    from batcher.kyber.rules.selection import BuildSideDecision

    left = bt.from_arrow(pa.table({"k": [1, 2, 3], "v": [1, 2, 3]}))
    right = bt.from_arrow(pa.table({"k": [1, 2], "w": [9, 8]}))
    joined = left.join(right, on="k")
    hub = _hub()
    dec = BuildSideDecision(left_rows=3.0, right_rows=2.0, swapped=False, provenance="exact")

    # Find the Join signature the reader keys on.
    from batcher.api.tuning.decisions import _all_joins

    join = _all_joins(joined._plan)[0]
    sig = plan_signature(join)

    assert learned_join_strategy(hub, sig) is None  # cold
    # Five: the shape's first run is not a strategy sample (`first_join_run`), and the bandit
    # ranks from three discounted observations, which four warm runs reach.
    for _ in range(5):
        record_join_outcomes(hub, joined._plan, [dec], wall_ms=12.0)
    assert learned_join_strategy(hub, sig) is not None  # the bandit now has an arm


def test_record_join_outcomes_skips_multi_join_ambiguity():
    from batcher.api.tuning import record_join_outcomes
    from batcher.kyber.rules.selection import BuildSideDecision

    hub = _hub()
    a = bt.from_arrow(pa.table({"k": [1], "v": [1]}))
    b = bt.from_arrow(pa.table({"k": [1], "w": [2]}))
    c = bt.from_arrow(pa.table({"k": [1], "z": [3]}))
    multi = a.join(b, on="k").join(c, on="k")
    dec = BuildSideDecision(1.0, 1.0, False, "exact")
    # Two joins but a single (mismatched) decision list → recorded nothing (no mis-attribution).
    record_join_outcomes(hub, multi._plan, [dec], wall_ms=5.0)
    assert hub.load_keyed_params("tuning.join_arm") == {}


# --- 13. group-reduction recording feeds learned pre-aggregation -----------------------------
def test_record_run_feedback_records_group_reduction():
    from batcher.api.tuning import record_run_feedback
    from batcher.kyber.learned_tuning import learned_partial_agg

    tbl = pa.table({"k": [1, 1, 2], "v": [1, 2, 3]})
    ds = bt.from_arrow(tbl).group_by("k").agg(s=col("v").sum())
    hub = _hub()
    sig = plan_signature(ds._plan)
    assert learned_partial_agg(hub, sig) is None  # cold
    # 5 groups out of 1000 input rows → a strong collapse → pre-aggregation pays.
    record_run_feedback(hub, ds._plan, ds._plan, [], out_rows=5, input_rows=1000, wall_ms=3.0)
    assert learned_partial_agg(hub, sig) is True


# --- 4. spill-compression scope ---------------------------------------------------------------
class _StubRM:
    def __init__(self, verdict: bool | None):
        self._v = verdict

    def recommend_spill_compression(self, _plan):
        return self._v


def test_spill_compression_scope_applies_learned_codec():
    from batcher.api.tuning import spill_compression_scope
    from batcher.config import active_config

    base = active_config().memory.spill_compression
    with spill_compression_scope(_StubRM(True), None):
        assert active_config().memory.spill_compression == "zstd"
    with spill_compression_scope(_StubRM(False), None):
        assert active_config().memory.spill_compression is None
    with spill_compression_scope(_StubRM(None), None):
        assert active_config().memory.spill_compression == base  # un-sized → default kept


def test_a_one_shot_run_that_derived_a_plan_teaches_the_route_bandit_nothing():
    """Only a one-shot run that replayed every plan it asked for is a steady-state sample.

    While a plan is still converging its runs time the learning: TPC-H q10 at sf10 ran one-shot
    at 183, 149, 143 ms before settling at 105, against 125 staged, and a bandit fed those
    settled on staging in roughly half its processes. The control is the recorded case: the
    same call with no plan derived in between does reach the bandit's arm state.
    """
    from batcher.api.adaptive import gating
    from batcher.kyber import learned_tuning as lt
    from batcher.kyber import plan_cache

    ds = bt.from_pydict({"k": [1, 2]}).join(bt.from_pydict({"k": [1, 2]}), on="k")
    hub = _hub()
    sig = plan_signature(ds._plan)
    arms = []
    real = lt.record_adaptive_route
    try:
        lt.record_adaptive_route = lambda h, s, route, ms: arms.append((s, route, ms))
        before = plan_cache.misses()
        plan_cache.lookup("L0:|an-exact-key-nothing-stored")  # a derived plan, mid-run
        gating.record_adaptive_route(hub, ds._plan, False, 150.0, before)
        assert arms == [], "a run that derived a plan reached the route bandit"

        gating.record_adaptive_route(hub, ds._plan, False, 105.0, plan_cache.misses())
        assert arms == [(sig, "one_shot", 105.0)]

        # The staged arm is the explored one, and is recorded whatever the run cost: held to
        # the one-shot rule, its converging stage plans kept exploration going for four runs.
        before = plan_cache.misses()
        plan_cache.lookup("L0:|another-exact-key-nothing-stored")
        gating.record_adaptive_route(hub, ds._plan, True, 280.0, before)
        assert arms[-1] == (sig, "staged", 280.0)
    finally:
        lt.record_adaptive_route = real


def _one_shot_recorded(monkeypatch, plan_elsewhere) -> bool:
    """Whether a warm one-shot run is recorded after `plan_elsewhere` derives a plan."""
    from batcher.api.adaptive import gating
    from batcher.kyber import learned_tuning as lt
    from batcher.kyber import plan_cache

    arms: list[str] = []
    monkeypatch.setattr(lt, "record_adaptive_route", lambda h, s, route, ms: arms.append(route))
    ds = bt.from_pydict({"k": [1, 2]}).join(bt.from_pydict({"k": [1, 2]}), on="k")
    before = plan_cache.misses()
    plan_elsewhere(lambda: plan_cache.lookup("L0:|f2-a-key-nothing-stored"))
    gating.record_adaptive_route(_hub(), ds._plan, False, 105.0, before)
    return arms == ["one_shot"]


def test_another_threads_derived_plan_does_not_discard_a_warm_run(monkeypatch):
    """The miss count was per process, so a plan any other thread derived made this query's
    warm run read as cold, and its sample was dropped (F2)."""
    import threading

    def unrelated(derive):
        thread = threading.Thread(target=derive)
        thread.start()
        thread.join()

    assert _one_shot_recorded(monkeypatch, unrelated)


def test_a_plan_derived_on_the_querys_own_helper_thread_still_counts(monkeypatch):
    """The other direction: work a query hands to a thread carrying its context is its own,
    and a run that derived a plan there is cold however it was split across threads."""
    from batcher._internal.concurrency.context import start_context_thread

    def helper(derive):
        start_context_thread(derive).join()

    assert not _one_shot_recorded(monkeypatch, helper)
