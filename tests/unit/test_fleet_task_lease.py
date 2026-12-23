"""A stage running inside the warm fleet's reservation keeps that reservation until it is done.

When a warm fleet holds the cluster and cannot be handed back, a stage of plain Ray tasks is
scheduled *into* the fleet's placement group (`dist.executors.map._placeable_scheduling`). A
task bound to a placement group can only run there, and nothing leased the fleet for the
stage: its idle timer, or the barrier's own stall relief, could remove the group under the
running tasks, which were then killed and resubmitted into a group that no longer existed.
On dist8 that was `test_map_then_distinct_matches_duckdb` waiting 15 minutes with every
placement group removed and every worker's 16 CPUs free.
"""

from __future__ import annotations

import pytest

from batcher.dist.executors import map as dist_map
from batcher.dist.executors.ray_runtime import scheduling
from batcher.dist.fleet import _fleet

pytestmark = pytest.mark.unit

_OPTS = {"scheduling_strategy": "inside-the-fleet"}


@pytest.fixture
def warm(monkeypatch):
    """A warm session fleet of this Ray session, unleased, with no timer and no cluster."""
    monkeypatch.setattr(scheduling, "ray_session_key", lambda: "01000000@node-a")
    fleet = _fleet.ShuffleFleet([object()], object(), [""], 1, "{}", 1, session="01000000@node-a")
    monkeypatch.setattr(_fleet, "_SESSION", fleet)
    monkeypatch.setattr(_fleet, "_SESSION_LEASES", 0)
    monkeypatch.setattr(_fleet, "_SESSION_QUERY_LEASES", 0)
    monkeypatch.setattr(_fleet, "_SESSION_TIMER", None)
    monkeypatch.setattr(_fleet, "_arm_idle_release", lambda idle_s: None)
    return fleet


def test_the_fleet_is_held_while_tasks_run_inside_it(warm):
    assert _fleet._session_fleet_resizable(), "positive control: unleased, it may be released"
    with _fleet.lease_for_tasks(warm.pg):
        assert _fleet._SESSION_LEASES == 1
        assert not _fleet._session_fleet_resizable()
    assert _fleet._SESSION_LEASES == 0


def test_a_stall_relief_cannot_release_it_from_under_the_stage(warm, monkeypatch):
    monkeypatch.setattr(_fleet, "_free_cluster_cpus", lambda: 0.0)
    with _fleet.lease_for_tasks(warm.pg):
        assert _fleet.yield_session_fleet(1.0) is False
    assert _fleet._SESSION is warm


def test_a_group_that_is_not_the_session_fleets_is_not_leased(warm):
    with _fleet.lease_for_tasks(object()):
        assert _fleet._SESSION_LEASES == 0


def _inside(monkeypatch, held):
    """Drive `_placeable_scheduling` to its second answer: the fleet stays, run inside it."""
    import batcher.dist.executors.ray_runtime as ray_runtime
    import batcher.dist.fleet as fleet_pkg

    monkeypatch.setattr(fleet_pkg, "yield_session_fleet", lambda needed: False)
    monkeypatch.setattr(fleet_pkg, "held_placement_group", held)
    monkeypatch.setattr(ray_runtime, "fleet_task_options", lambda pg: dict(_OPTS))


def test_the_map_stage_holds_the_fleet_until_its_tasks_are_gathered(warm, monkeypatch):
    _inside(monkeypatch, lambda: warm.pg)
    with dist_map._placeable_scheduling(1.0) as opts:
        assert opts == _OPTS
        assert _fleet._SESSION_LEASES == 1
    assert _fleet._SESSION_LEASES == 0


def test_a_fleet_gone_before_the_lease_sends_the_stage_to_the_open_cluster(warm, monkeypatch):
    answers = iter([warm.pg, None])  # held when chosen, gone by the time it is leased
    _inside(monkeypatch, lambda: next(answers))
    with dist_map._placeable_scheduling(1.0) as opts:
        assert opts == {}
