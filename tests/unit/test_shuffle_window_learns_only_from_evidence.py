"""A distributed run learns its shuffle window from what the channels did, not from the grant (D1).

With an opening grant of eight, the congestion controller moved the window 8, 4, 2, 1, and the
distributed completion then recorded eight as the learned window: the caller handed the
recorder the envelope's *grant*. The grant is the warm start read back and clamped, so the
loop only ever echoed its own starting point, and under congestion it taught the next run the
very window that had congested.

The converged window lives on the workers and nothing reports it to the driver yet (D2). Until
something does, the completion records no window at all, and the stored prior stays as it was.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

import batcher as bt
from batcher.api.tuning import record_distributed
from batcher.carbonite.policies import (
    AIMDFlowControl,
    CongestionSignal,
    load_shuffle_window,
    record_shuffle_window,
)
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
