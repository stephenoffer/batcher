"""A query's resource managers share one pressure monitor (M6).

The single-node conductor builds two resource managers: one before the run's adapted config
is applied, which computes that config, and one in admission, which must read it. Each built
its own pressure monitor, with its own hysteresis state and flap count, so whichever one the
end-of-run persistence read had seen only part of the readings. The audit counted two
monitors for a three-row sort, both with no advancing samples.

The resolver that senses the auto memory envelope builds a monitor too, once, only to read
the envelope. It never samples, holds no hysteresis, and is not counted here.
"""

from __future__ import annotations

import pytest

import batcher as bt
from batcher import carbonite
from batcher.carbonite.memory.pressure import PressureLevel, PressureMonitor

pytestmark = pytest.mark.unit


def _managers_during(monkeypatch, query) -> list:
    built: list = []
    init = carbonite.ResourceManager.__init__

    def recorded(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(carbonite.ResourceManager, "__init__", recorded)
    query()
    return built


def test_a_small_sorts_managers_share_one_pressure_monitor(monkeypatch):
    sort = bt.from_pydict({"x": [3, 1, 2]}).sort("x")
    managers = _managers_during(monkeypatch, lambda: sort.collect(distributed=False))
    assert len(managers) >= 2, "the run built one manager, so sharing was not exercised"
    assert len({id(m._pressure) for m in managers}) == 1


def test_a_manager_built_for_an_owner_reads_the_owners_hysteresis(monkeypatch):
    # Shared state, not a copy: a level sampled through one is the history of the other.
    monkeypatch.setattr(PressureMonitor, "_engine_used_fraction", staticmethod(lambda: 0.99))
    owner = carbonite.ResourceManager()
    shared = carbonite.ResourceManager(owner=owner)
    assert shared._pressure is owner._pressure
    assert owner._pressure.level() >= PressureLevel.SPILL
    monkeypatch.setattr(PressureMonitor, "_engine_used_fraction", staticmethod(lambda: 0.0))
    # The falling edge is held up by the hysteresis the owner's sample left behind.
    assert shared._pressure.level() >= PressureLevel.SPILL
