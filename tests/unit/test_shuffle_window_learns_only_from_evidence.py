"""A distributed run learns its shuffle window from what the channels did, not from the grant.

With an opening grant of eight, the congestion controller moved the window 8, 4, 2, 1, and the
distributed completion then recorded eight as the learned window: the caller handed the
recorder the envelope's *grant*. The grant is the warm start read back and clamped, so the
loop only ever echoed its own starting point, and under congestion it taught the next run the
very window that had congested (D1).

The workers now report each query's channel evidence (D2): per receiver, the bytes its rounds
delivered and where each round's own turn of the control law left the window. The completion
learns that window weighted by the bytes, so it moves toward what the channels asked for
rather than back to the grant. The next run's grant caps it for that run's receivers, and a
trace too short or still searching teaches nothing.
"""

from __future__ import annotations

import collections
import dataclasses
import threading

import pyarrow as pa
import pytest

import batcher as bt
from batcher.api.tuning import record_distributed
from batcher.carbonite.manager import ResourceManager
from batcher.carbonite.policies import (
    AIMDFlowControl,
    CongestionSignal,
    load_shuffle_window,
    record_shuffle_window,
)
from batcher.carbonite.transfer.server import ShuffleTicket
from batcher.carbonite.transfer.session import ShuffleSession, _ChannelEvidence
from batcher.kyber.signature import plan_signature
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hub import MetadataHub

pytestmark = pytest.mark.unit


def _plan():
    table = pa.table({"k": [1, 2, 1], "v": [1, 2, 3]})
    return bt.from_arrow(table).group_by("k").agg(s=bt.col("v").sum())._plan


def _congested_from(grant: int) -> list[int]:
    """The window an AIMD controller takes from `grant` under four congested rounds."""
    controller = AIMDFlowControl(initial_window=grant, ceiling=grant)
    trace = [controller.window]
    for _ in range(4):
        trace.append(controller.observe_signal(CongestionSignal.CONGESTED))
    return trace


def test_an_8_to_1_congestion_trace_never_learns_the_grant():
    trace = _congested_from(8)
    assert trace[0] == 8 and trace[-1] == 1, f"not the audit's trace: {trace}"

    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0)
    assert load_shuffle_window(hub, plan_signature(plan)) is None, "learned from no evidence"


def test_a_completion_without_evidence_leaves_the_prior_as_it_was():
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_shuffle_window(hub, plan_signature(plan), 3)
    record_distributed(hub, plan, [], wall_ms=12.0)
    assert load_shuffle_window(hub, plan_signature(plan)) == 3


_MIB = 1 << 20


def _evidence(controller: AIMDFlowControl, rounds: list[tuple[CongestionSignal, int]]) -> dict:
    """One receiver's evidence for `rounds` of `(verdict, bytes carried)` on `controller`.

    The bookkeeping `ShuffleSession._settle_round` does per round: the window just before the
    round's turn, the turn, and the window it left.
    """
    evidence = _ChannelEvidence()
    for signal, carried in rounds:
        before, searching = controller.window, controller.in_slow_start
        controller.observe_signal(signal)
        evidence.round(carried, before, controller.window, signal, searching=searching)
    return {**dataclasses.asdict(evidence), "window": controller.window}


def test_an_8_to_1_congestion_trace_learns_where_the_channel_settled():
    controller = AIMDFlowControl(initial_window=8, ceiling=8)
    congested = [(CongestionSignal.CONGESTED, _MIB)] * 4
    held = [(CongestionSignal.SATURATED, _MIB)] * 12
    channel = _evidence(controller, congested + held)
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[channel])
    # Where the rounds left the window, never the grant of 8: three backoffs to 4, 2 and 1, a
    # congested round held at the floor, then twelve holds at 1, weigh to 1.25.
    assert load_shuffle_window(hub, plan_signature(plan)) == 1


def test_the_window_that_carried_the_bytes_is_the_one_learned():
    big = _evidence(
        AIMDFlowControl(initial_window=4, ceiling=4, initial_window_stable=True),
        [(CongestionSignal.SATURATED, 1024 * _MIB)] * 10,
    )
    small = _evidence(
        AIMDFlowControl(initial_window=32, ceiling=32, initial_window_stable=True),
        [(CongestionSignal.SATURATED, _MIB)] * 10,
    )
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[big, small])
    assert load_shuffle_window(hub, plan_signature(plan)) == 4


def test_a_short_unresolved_trace_teaches_nothing():
    """Three rounds still in slow start say where the search had got to, not where it ends."""
    channel = _evidence(
        AIMDFlowControl(initial_window=2, ceiling=64, initial_window_stable=False),
        [(CongestionSignal.STARVED, 64 * _MIB)] * 3,
    )
    assert channel["rounds"] == 3 and channel["counted_rounds"] == 0
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_shuffle_window(hub, plan_signature(plan), 3)
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[channel])
    assert load_shuffle_window(hub, plan_signature(plan)) == 3


def test_a_long_trace_that_never_settled_teaches_nothing():
    """A channel that grew every round to its ceiling never found where it belongs."""
    channel = _evidence(
        AIMDFlowControl(initial_window=1, ceiling=1 << 20, initial_window_stable=False),
        [(CongestionSignal.STARVED, _MIB)] * 16,
    )
    assert channel["counted_rounds"] == 0
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[channel])
    assert load_shuffle_window(hub, plan_signature(plan)) is None


def test_a_starved_channel_teaches_a_wider_window():
    """Every round asked for more: the next run starts wider, where the rounds were heading."""
    channel = _evidence(
        AIMDFlowControl(initial_window=4, ceiling=64),
        [(CongestionSignal.STARVED, _MIB)] * 16,
    )
    assert channel["grows"] == 16 and channel["counted_rounds"] == 16
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[channel])
    assert 4 < load_shuffle_window(hub, plan_signature(plan)) <= 64


@pytest.mark.parametrize(("rounds", "learned"), [(7, None), (8, 6)])
def test_a_trace_too_short_to_trust_teaches_nothing(rounds, learned):
    """Seven held rounds are not enough to learn from; eight are, the control."""
    channel = _evidence(
        AIMDFlowControl(initial_window=6, ceiling=6),
        [(CongestionSignal.SATURATED, _MIB)] * rounds,
    )
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_distributed(hub, plan, [], wall_ms=12.0, plan=plan, channels=[channel])
    assert load_shuffle_window(hub, plan_signature(plan)) == learned


def test_the_learned_window_is_capped_for_the_next_receiver():
    plan = _plan()
    hub = MetadataHub(InProcessBackend())
    record_shuffle_window(hub, plan_signature(plan), 10_000)
    manager = ResourceManager(hub=hub)
    ceiling = manager.grant_credits(10_000, channels=64)
    assert ceiling < 10_000, "the control: this receiver's budget must bind"
    assert manager.grant_credits(1, signature=plan_signature(plan), channels=64) == ceiling


def _session(verdicts: list[CongestionSignal]) -> ShuffleSession:
    """A session's round bookkeeping with no Flight server, its verdicts scripted in order."""
    session = object.__new__(ShuffleSession)
    session._flow_control = AIMDFlowControl(initial_window=16, ceiling=16)
    session._stats_lock = threading.Lock()
    session._evidence = collections.OrderedDict()
    session._evidence_poisoned = collections.deque(maxlen=64)
    scripted = iter(verdicts)

    def observe() -> CongestionSignal:
        signal = next(scripted)
        session._flow_control.observe_signal(signal)
        return signal

    session._observe_backpressure = observe
    return session


def _sources(plan: int) -> list[tuple[str, ShuffleTicket]]:
    return [("peer:1", ShuffleTicket(plan, 0, 0, 0))]


def test_a_round_is_judged_by_its_own_turn_when_gathers_overlap():
    """A join reducer gathers both sides at once: one side's backoff is not the other's."""
    session = _session([CongestionSignal.CONGESTED, CongestionSignal.SATURATED])
    with session._stats_lock:
        session._settle_round(_sources(7), _MIB)  # the left side's turn: backs off, 16 to 8
        session._settle_round(_sources(7), _MIB)  # the right side's turn: holds at 8
    evidence = session.channel_evidence(7)
    assert (evidence["backoffs"], evidence["holds"]) == (1, 1)


def test_a_failed_querys_late_rounds_are_refused():
    session = _session([CongestionSignal.SATURATED] * 3)
    with session._stats_lock:
        session._settle_round(_sources(7), _MIB)
    assert session.channel_evidence(7, poison=True)["rounds"] == 1
    with session._stats_lock:
        session._settle_round(_sources(7), _MIB)  # finished after the failed stage drained
        session._settle_round(_sources(8), _MIB)  # another query on the same fleet
    assert session.channel_evidence(7) is None
    assert session.channel_evidence(8)["rounds"] == 1
