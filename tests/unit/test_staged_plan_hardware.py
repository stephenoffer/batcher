"""A staged distributed query is planned for the workers, not for the driver.

The staged loop settles the join order of the whole query before its first stage. It did so with
the driver's own cores and memory, where the one-shot path plans against the cluster.
"""

from __future__ import annotations

import pytest

import batcher as bt
from batcher import core, kyber
from batcher.api.adaptive import staging
from batcher.api.orchestration import sizing
from batcher.plan.resource import HardwareProfile

pytestmark = pytest.mark.unit


class _Stop(Exception):
    """Ends the run once the whole-query plan has been asked for."""


@pytest.mark.parametrize("distributed", [True, False])
def test_the_whole_query_is_planned_for_the_machines_it_runs_on(monkeypatch, distributed):
    workers = HardwareProfile.local()
    asked = []

    def planned(*_args, hardware=None, **_kwargs):
        asked.append(hardware)
        raise _Stop

    monkeypatch.setattr(sizing, "distributed_hardware", lambda **_: workers)
    monkeypatch.setattr(kyber, "optimize_logical", planned)
    ds = bt.from_pydict({"k": [1, 2]}).group_by("k").agg(n=bt.count())
    with pytest.raises(_Stop):
        staging.execute_adaptive(ds._plan, ds._sources, core.default_hub(), distributed=distributed)
    assert asked == [workers if distributed else None]


def test_plans_for_different_machines_are_cached_apart():
    """The driver's plan must not be served to the workers from the plan cache."""
    from batcher.config import active_config
    from batcher.kyber import plan_cache

    ds = bt.from_pydict({"k": [1, 2]})
    small = HardwareProfile.for_cluster(cpu_cores=2, memory_bytes=1 << 30, worker_count=4)
    keys = {
        plan_cache.cache_key(
            ds._plan.content_key(), ds._sources, active_config(), None, "logical", None, hw
        )
        for hw in (None, small)
    }
    assert len(keys) == 2
