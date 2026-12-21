"""A device stage placed on fewer workers than its devices hold says why, unasked (A6).

One healthy device of four ran the stage on one worker, which is right (H4), and said so only in
the fan-out trace, at INFO: below the default log level, so with profiling off nothing told the
user why three of four devices sat idle. The shortfall is now a WARNING, and a decision on the
event bus, naming how many slots each cause removed and the setting that governs it.
"""

from __future__ import annotations

import logging

import pytest

from batcher._internal import events

pytestmark = pytest.mark.unit


def _node(cpus: float, gpus: float = 0.0, *, healthy: float | None = None) -> dict:
    row = {"cpus": cpus, "gpus": gpus, "accelerator_type": None}
    if healthy is not None:
        row["healthy_gpus"] = healthy
    return row


@pytest.fixture
def executor(monkeypatch):
    import batcher.dist.executors.ray_runtime.scaling as scaling
    from batcher.dist import executor as module

    census: list[dict] = []
    monkeypatch.setattr(scaling, "node_classes", lambda: census)
    module.census = census
    return module


def _fill(executor, caplog) -> tuple[tuple, list[str], list[events.Event]]:
    seen: list[events.Event] = []
    unsubscribe = events.subscribe(seen.append)
    try:
        with caplog.at_level(logging.WARNING, logger="batcher.dist"):
            fill = executor._accelerator_fill_workers(1.0)
    finally:
        unsubscribe()
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    shortfalls = [
        e
        for e in seen
        if e.kind == events.DECISION and e.fields.get("category") == "device_shortfall"
    ]
    return fill, warned, shortfalls


def test_one_healthy_device_of_four_is_explained(executor, caplog):
    executor.census[:] = [_node(32.0, 4.0, healthy=1.0), _node(32.0)]
    fill, warned, shortfalls = _fill(executor, caplog)
    assert fill[0] == 1
    assert len(warned) == 1, warned
    assert "1 worker(s) where the fleet's devices hold 4" in warned[0]
    assert "3 failed the health checks (accelerator.health)" in warned[0]
    assert "accelerator.health.enabled=False" in warned[0]
    assert len(shortfalls) == 1 and shortfalls[0].fields["detail"]["unhealthy"] == 3


def test_a_power_clamp_is_named_as_the_cause(executor, caplog, monkeypatch):
    executor.census[:] = [_node(32.0, 4.0, healthy=4.0)]
    monkeypatch.setattr(executor, "_within_power_budget", lambda workers, num_gpus, classes: 2)
    fill, warned, _ = _fill(executor, caplog)
    assert fill[0] == 2
    assert len(warned) == 1, warned
    assert "2 were held back by the power budget (energy.power_budget_watts)" in warned[0]
    assert "health" not in warned[0]


def test_a_fleet_used_in_full_raises_nothing(executor, caplog):
    # The control: every device healthy and placed, so there is no shortfall to report.
    executor.census[:] = [_node(32.0, 4.0, healthy=4.0)]
    fill, warned, shortfalls = _fill(executor, caplog)
    assert fill[0] == 4
    assert warned == [] and shortfalls == []
