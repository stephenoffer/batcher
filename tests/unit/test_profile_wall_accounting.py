"""A profile names where its wall clock went, and reports what it cannot name.

Review action OB01. The engine's `wall_ns` bracketed only the executor, so the plan parse,
the input normalization, the output assembly and the FFI crossing sat outside every
measured window, and `explain(analyze=True)` folded them, with the control plane's
planning, optimization and admission, into one "elsewhere" figure. A slow query could not
say which of them it was spending. The engine now reports its setup and output assembly
(`setup_ns`/`finish_ns`), the caller times the call to leave the FFI crossing, and each
control-plane phase lands in the profile, so what no phase covers is reported as
`uncovered` instead of being inferred.
"""

from __future__ import annotations

import pytest

import batcher as bt
from batcher.api.terminal.profile import run_profiled
from batcher.plan.profile import OpProfile, QueryProfile, QueryUsage
from batcher.plan.profile.render import render_profile

pytestmark = pytest.mark.unit


def _profile(**kw) -> QueryProfile:
    op = OpProfile(op_id=0, kind="scan", depth=0, measured=True, rows_out=10, elapsed_ms=20.0)
    fields = {"ops": (op,), "total_ms": 100.0, "rows": 10, "measured": True, **kw}
    return QueryProfile(**fields)


def test_the_ffi_crossing_is_what_the_call_spent_outside_the_engine():
    usage = QueryUsage.from_metrics(
        {"wall_ns": 30e6, "setup_ns": 4e6, "finish_ns": 1e6, "call_ns": 40e6}
    )
    assert (usage.wall_ms, usage.setup_ms, usage.finish_ms) == (30.0, 4.0, 1.0)
    assert usage.ffi_ms == pytest.approx(5.0)
    # Untimed by the caller: unmeasured, not a crossing of minus 35 ms.
    assert QueryUsage.from_metrics({"wall_ns": 30e6, "setup_ns": 4e6}).ffi_ms == 0.0


def test_each_part_of_the_clock_is_named_and_the_remainder_is_uncovered():
    usage = QueryUsage(wall_ms=30.0, setup_ms=4.0, finish_ms=1.0, ffi_ms=5.0)
    phases = (
        ("collect_source_stats", "reading stats", 2.0),
        ("kyber.optimize_full", "optimizing", 15.0),
        ("carbonite.validate", "admission", 1.0),
        ("kyber.optimize_full", "optimizing", 5.0),  # a phase that ran twice is one line
        ("core.execute", "executing", 70.0),
    )
    profile = _profile(usage=usage, phases=phases)
    assert profile.uncovered_ms == pytest.approx(7.0)
    text = render_profile(profile, analyze=True)
    section = text.split("where the time went", 1)[1].split("\n\n", 1)[0]
    for name, share in [
        ("operators", "20%"),
        ("engine, other", "10%"),  # 30 ms executor, 20 ms of it in operators
        ("engine setup", "4%"),
        ("result output", "1%"),
        ("FFI crossing", "5%"),
        ("optimizing", "20%"),
        ("executing, other", "30%"),  # 70 ms phase, 40 ms of it the engine call
        ("uncovered", "7%"),
    ]:
        [line] = [ln for ln in section.splitlines() if ln.strip().startswith(name)]
        assert share in line, f"{name}: {line}"
    assert "elsewhere" not in section


def test_a_profile_without_phases_keeps_the_single_remainder():
    """The control: a distributed or older profile has nothing to split it with."""
    text = render_profile(_profile(), analyze=True)
    assert "elsewhere" in text and "uncovered" not in text


def test_a_shared_subtree_is_not_counted_twice():
    """Reuse runs a shared subtree through the relational run, whose phases join the profile.

    So the reuse phase records only what it spent besides them. Counted whole, it contained
    those phases and the profile summed past its own wall clock: on TPC-DS q5 at sf10 the
    phases came to roughly twice the run, and "uncovered" read a false zero.
    """
    n = 400_000
    t = bt.from_pydict({"k": [i % 5000 for i in range(n)], "v": [i / n for i in range(n)]})
    shared = t.filter(bt.col("v") > 0.2).group_by("k").agg(s=bt.col("v").sum())
    query = shared.union(shared)
    profile = run_profiled(query._plan, query._sources, query.columns)
    names = [name for name, _, _ in profile.phases]
    assert names.count("kyber.optimize_full") >= 2, "the shared subtree ran no phases of its own"
    assert "subplan_reuse" in names
    assert sum(ms for _, _, ms in profile.phases) <= profile.total_ms


def test_a_profiled_query_records_its_phases_and_the_engine_brackets():
    t = bt.from_pydict({"k": list(range(2000)), "v": [float(i) for i in range(2000)]})
    profile = run_profiled(
        t.filter(bt.col("v") > 10.0).group_by("k").agg(s=bt.col("v").sum())._plan,
        t._sources,
        ["k", "s"],
    )
    names = [name for name, _, _ in profile.phases]
    assert {"subplan_reuse", "kyber.optimize_full", "carbonite.validate"} <= set(names)
    assert any(name.startswith("core.execute") for name in names)
    assert profile.usage.setup_ms > 0, "the engine did not report its setup"
    assert profile.usage.ffi_ms > 0, "the call was not timed around the engine"
    assert profile.uncovered_ms == pytest.approx(
        max(0.0, profile.total_ms - sum(ms for _, _, ms in profile.phases))
    )
    assert "uncovered" in profile.render(analyze=True)
    document = profile.to_dict()
    assert [p["name"] for p in document["phases"]] == names
    assert document["usage"]["setup_ms"] == profile.usage.setup_ms
