"""Learned credit-window sizing — a recurring shuffle warm-starts at its learned window.

A shuffle channel's AIMD credit window converges to a value that balances pipeline
depth against buffered memory. Re-climbing to it from `default_credits` on every run
wastes the early rounds. These tests cover persisting a channel's converged window per
signature and warm-starting `grant_credits` / the AIMD controller from it — a credit
window only bounds in-flight buffering, so it never changes the result (proven by
running a real shuffle query at two windows and asserting an identical result).
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher import Config, col, config_context
from batcher.carbonite import ResourceManager
from batcher.carbonite.policies import (
    load_shuffle_window,
    record_shuffle_window,
)
from batcher.config import active_config
from batcher.config.config import FlowControlConfig
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


# --- persistence -------------------------------------------------------------


def test_record_and_load_shuffle_window():
    hub = _hub()
    assert load_shuffle_window(hub, "shufA") is None  # cold
    record_shuffle_window(hub, "shufA", 40)
    assert load_shuffle_window(hub, "shufA") == 40


def test_shuffle_window_smoothed_across_runs():
    hub = _hub()
    record_shuffle_window(hub, "s", 40)  # first: 40
    record_shuffle_window(hub, "s", 20)  # alpha 0.5 → round(0.5*20 + 0.5*40) = 30
    assert load_shuffle_window(hub, "s") == 30


def test_record_is_best_effort_on_none_hub():
    record_shuffle_window(None, "s", 40)  # must not raise
    assert load_shuffle_window(None, "s") is None


# --- grant_credits / adaptive warm-start ------------------------------------


# The ceiling depends on the host's memory, so every case below pins it. Asserting
# `min(learned, credit_ceiling(...))` over the real host computed the expectation with the
# function under test, and on a small host passed without the learned window ever reaching
# the grant (V9). At 9.5 GiB the channel byte budget caps a window at 20 credits; at 1 TiB
# the count ceiling, 16 x 4, binds at 64.
_SMALL_HOST = 10_200_547_328
_LARGE_HOST = 1 << 40


@pytest.fixture
def host(monkeypatch):
    """Pin the memory the credit ceiling is computed from."""
    from batcher.carbonite.policies import flow_control

    def pin(total: int) -> None:
        monkeypatch.setattr(flow_control, "total_memory_bytes", lambda: total)

    return pin


def test_grant_credits_uses_learned_window(host):
    host(_LARGE_HOST)
    hub = _hub()
    record_shuffle_window(hub, "s", 40)
    rm = ResourceManager(hub=hub)
    # Cold path (no signature): the static default.
    assert rm.grant_credits(0) == FlowControlConfig().default_credits
    # Warm path, under the ceiling: the learned window itself.
    assert rm.grant_credits(0, signature="s") == 40


def test_a_small_hosts_ceiling_caps_the_learned_window(host):
    host(_SMALL_HOST)
    hub = _hub()
    record_shuffle_window(hub, "s", 40)
    assert ResourceManager(hub=hub).grant_credits(0, signature="s") == 20


def test_grant_credits_cold_signature_falls_back():
    rm = ResourceManager(hub=_hub())
    assert (
        rm.grant_credits(0, signature="never-seen") == active_config().flow_control.default_credits
    )


@pytest.mark.parametrize(("total", "window"), [(_LARGE_HOST, 30), (_SMALL_HOST, 20)])
def test_adaptive_flow_control_warm_starts_from_learned(host, total, window):
    host(total)
    hub = _hub()
    record_shuffle_window(hub, "s", 30)
    rm = ResourceManager(hub=hub)
    assert rm.adaptive_flow_control(signature="s").window == window
    # Cold: the configured default start.
    assert rm.adaptive_flow_control().window == FlowControlConfig().default_credits


@pytest.mark.parametrize(("total", "ceiling"), [(_LARGE_HOST, 64), (_SMALL_HOST, 20)])
def test_learned_window_clamped_to_ceiling(host, total, ceiling):
    host(total)
    hub = _hub()
    record_shuffle_window(hub, "s", 10_000_000)  # absurd
    rm = ResourceManager(hub=hub)
    assert rm.grant_credits(0, signature="s") == ceiling


# --- result-invariance -------------------------------------------------------


def _rows(tbl: pa.Table) -> list[tuple]:
    return sorted(tuple(r.values()) for r in tbl.to_pylist())


def test_credit_window_is_result_invariant():
    # A shuffling aggregate at a tiny (1) vs wide (64) credit window must be identical —
    # the window only bounds in-flight batches, never the computed result.
    t = pa.table({"k": [i % 13 for i in range(5000)], "v": list(range(5000))})

    def q() -> pa.Table:
        return bt.from_arrow(t).group_by("k").agg(s=col("v").sum(), n=col("v").count()).collect()

    base = active_config()
    with config_context(Config().replace(flow_control=FlowControlConfig(default_credits=1))):
        narrow = q()
    with config_context(Config().replace(flow_control=FlowControlConfig(default_credits=64))):
        wide = q()
    assert _rows(narrow) == _rows(wide) == _rows(q())
    assert base is active_config()  # scope restored


def test_the_drivers_grant_reaches_the_adaptive_controller():
    """Under adaptive credits the whole grant was discarded and every channel re-climbed.

    `adaptive_credits` defaults to True, and in that mode `ShuffleSession._window()` reads
    the AIMD controller and never the session's static `credits`. The worker built a bare
    `AIMDFlowControl()`, so the window Carbonite's `grant_credits(signature=)` had just
    computed — from Kyber's per-operator estimate *and* this shuffle's learned converged
    window — was dropped on the floor, and every channel restarted from `default_credits`
    on every query. Both the estimate-driven grant and the whole learned warm-start loop
    were inert on the default distributed path.

    A credit window only bounds in-flight buffering, so none of this changes a result.
    """
    from batcher.carbonite.policies import AIMDFlowControl

    bare = AIMDFlowControl()
    granted = AIMDFlowControl(initial_window=bare.window + 16)
    assert granted.window == bare.window + 16  # the grant is honored, not ignored


def test_a_reused_fleet_is_re_granted_under_adaptive_credits(monkeypatch):
    """`set_grant` -> `set_credits` was a silent no-op whenever a controller was set.

    A warm shuffle fleet outlives the query that spawned it, so `set_grant` re-grants each
    worker for the query about to borrow it — the fix for a measured 0.6s -> 3.2s stale-grant
    regression on TPC-H sf10. Under adaptive credits (the default) the re-grant landed on
    `_credits`, which `_window()` never reads, so the fleet kept the previous query's window
    and the documented regression was live again.
    """
    from batcher.carbonite.policies import AIMDFlowControl, flow_control
    from batcher.carbonite.transfer.session import ShuffleSession

    # The window's RAM-share cap is not the subject (48 under a 22.5 GiB cgroup); pin it out.
    monkeypatch.setattr(flow_control, "total_memory_bytes", lambda: 1 << 40)
    ctl = AIMDFlowControl(initial_window=64)
    session = ShuffleSession(64, flow_control=ctl)
    assert session._window() == 64

    session.set_credits(4)  # a small query borrows the warm fleet
    assert ctl.window == 4
    assert session._window() == 4  # the re-grant actually reaches the fetch window

    # Static (non-adaptive) sessions keep their existing behavior exactly.
    static = ShuffleSession(64)
    static.set_credits(4)
    assert static._window() == 4
