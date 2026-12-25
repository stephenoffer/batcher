"""A distributed shuffle learns its credit window from what its receivers reported (audit D2).

The workers' channels report each query's evidence whether or not the query is profiled: per
receiver, the bytes its rounds delivered and where each round's own turn of the control law
left the window. The conductor learns that window, weighted by the bytes, under the signature
the next run's grant reads. That a trace too short to trust teaches nothing, and that the
learned value is not the grant, are pinned on exact traces by
`tests/unit/test_shuffle_window_learns_only_from_evidence.py`: here the pinned channel's
window is the grant by construction.

Before this, nothing reached the driver unless the query was profiled, and since D1 stopped
the driver recording its own grant, a distributed shuffle learned no window at all.
"""

from __future__ import annotations

import dataclasses

import pyarrow as pa
import pytest

import batcher as bt
from batcher import Config, config_context
from batcher.carbonite import policies
from batcher.carbonite.policies import load_shuffle_window
from batcher.kyber.signature import plan_signature

pytest.importorskip("ray", reason="distributed path requires ray")
pytest.importorskip("batcher._native", reason="native engine not built")

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def _isolate_metadata_hub():
    """Reset the process-wide hub so an earlier test's window can't satisfy an assertion."""
    from batcher.core import reset_default_hub

    reset_default_hub()
    yield
    reset_default_hub()


def _join() -> bt.Dataset:
    n = 200_000
    left = pa.table({"k": [i % 5000 for i in range(n)], "v": [float(i) for i in range(n)]})
    right = pa.table({"k": list(range(5000)), "w": [float(i) for i in range(5000)]})
    return bt.from_arrow(left).join(bt.from_arrow(right), on="k")


def _pinned() -> Config:
    """A co-partition shuffle join whose every channel is held at a one-credit ceiling.

    A pinned channel holds every round, so the window its rounds leave is known by
    construction: on a free one, where a short local run moves the window is up to the machine.
    """
    base = Config()
    return dataclasses.replace(
        base,
        optimizer=dataclasses.replace(base.optimizer, broadcast_max_bytes=1),
        flow_control=dataclasses.replace(
            base.flow_control, default_credits=1, credit_ceiling_factor=1
        ),
    )


def _spy(monkeypatch) -> list[tuple[list[dict], str, int | None]]:
    """What the conductor learned from: the channel records, the signature, the window it kept.

    The window is read back where it was recorded. It is filed under the machine class the run
    was planned for, and that is the driver's own until the cluster answers, then the workers'.
    """
    seen: list[tuple[list[dict], str, int | None]] = []
    real = policies.record_shuffle_evidence

    def spy(hub, signature, channels, config=None):
        channels = list(channels)
        real(hub, signature, channels, config)
        seen.append((channels, signature, load_shuffle_window(hub, signature)))

    monkeypatch.setattr(policies, "record_shuffle_evidence", spy)
    return seen


def test_an_unprofiled_shuffle_learns_the_window_its_receivers_reported(monkeypatch):
    seen = _spy(monkeypatch)
    query = _join()
    with config_context(_pinned()):
        got = query.collect(distributed=True, num_workers=4, transport="flight")
    assert got.num_rows == 200_000
    assert seen and seen[0][0], "no receiver reported its channel to the conductor"
    channels = seen[0][0]
    assert all(c["rounds"] > 0 for c in channels)
    # Every round of a channel pinned at its ceiling holds: the trace is resolved.
    assert sum(c["holds"] for c in channels) == sum(c["rounds"] for c in channels)
    signature, learned = seen[0][1:]
    assert signature == plan_signature(query._plan)
    assert learned == 1, "the window every receiver held at was not learned"
