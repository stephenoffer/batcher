"""What recovery does when the first worker lost is not the last.

`test_bucket_reduce_recovery.py` pins recovery from one loss. A preempted node is seldom alone,
so these pin the rest: a worker that dies while regenerating another's output is one more loss
rather than the end of the query, the displaced work is spread over the survivors, a failed
regeneration changes nothing the reducers read, and a stage that gives up takes its tasks along.
"""

from __future__ import annotations

import sys

import pytest

from _fake_ray import install_fake_ray
from batcher.carbonite.resilience import RecoveryPolicy, SourcePlacement

pytestmark = pytest.mark.unit


@pytest.fixture
def fake_ray(monkeypatch):
    """The shared fake, plus the actor-death type and a record of what was cancelled."""
    install_fake_ray(monkeypatch)
    ray = sys.modules["ray"]

    class RayActorError(ray.exceptions.RayError):
        pass

    ray.exceptions.RayActorError = RayActorError
    ray.cancelled = []
    ray.cancel = lambda ref, **kw: ray.cancelled.append(ref)
    return ray


def _raises(exc: BaseException):
    def ref():
        raise exc

    return ref


def _regenerate(sources, launch, addrs, *, workers, lost, placement=None, **kw):
    from batcher.dist.executors.ray_runtime.reduce import regenerate_sources

    placement = placement or SourcePlacement(workers)
    regenerate_sources(
        sources, launch, addrs, kind="join", workers=workers, lost=lost, placement=placement, **kw
    )
    return placement


def test_a_target_that_dies_regenerating_is_one_more_loss(fake_ray):
    """Worker 0 is gone; the survivor given its output dies too, with an output of its own."""
    addrs = [f"addr-{i}" for i in range(4)]
    lost = {0}
    died: list[int] = []

    def launch(target, src):
        if not died:
            died.append(target)
            return _raises(fake_ray.exceptions.RayActorError("preempted too"))
        return lambda: f"addr-{target}"

    placement = _regenerate({0}, launch, addrs, workers=4, lost=lost)

    second = died[0]
    assert lost == {0, second}
    for src in (0, second):  # what the first held, and what the second held
        host = placement.host_of(src)
        assert host not in lost
        assert addrs[src] == f"addr-{host}"


def test_losing_every_worker_ends_in_an_error_not_a_loop(fake_ray):
    from batcher._internal.errors import ResourceError

    lost = {0}
    with pytest.raises(ResourceError, match="no surviving worker"):
        _regenerate(
            {0},
            lambda t, s: _raises(fake_ray.exceptions.RayActorError("gone")),
            ["a", "b", "c"],
            workers=3,
            lost=lost,
        )
    assert lost == {0, 1, 2}


def test_lost_sources_are_spread_and_launched_together(fake_ray):
    """All of them went to the first survivor, one blocking call after another."""
    events: list[str] = []
    targets: list[int] = []

    def launch(target, src):
        events.append("launch")
        targets.append(target)

        def ref():
            events.append("collect")
            return f"addr-{target}"

        return ref

    # Worker 0 held four sources of an eight-source, five-worker shuffle.
    placement = SourcePlacement(5, hosts=[0, 0, 0, 0, 1, 2, 3, 4])
    _regenerate({0, 1, 2, 3}, launch, [""] * 8, workers=5, lost={0}, placement=placement)

    assert sorted(targets) == [1, 2, 3, 4]
    assert events == ["launch"] * 4 + ["collect"] * 4


def test_a_failed_regeneration_leaves_the_source_where_it_was(fake_ray):
    """Reducers must go on reading the old copy, so nothing about it may have changed.

    `on_moved` is where the aggregate advances the epoch its reducers ask for. Advanced at
    launch instead, a failed migration had them ask the old address for an epoch it never
    published, which the transport answers with an empty bucket rather than an error.
    """
    addrs = ["addr-0", "addr-1", "addr-2"]
    placement = SourcePlacement(3)
    moved: list[int] = []
    bug = fake_ray.exceptions.RayTaskError("the map itself failed")

    with pytest.raises(type(bug)):
        _regenerate(
            {0, 1},
            lambda t, s: _raises(bug),
            addrs,
            workers=3,
            lost=set(),
            placement=placement,
            on_moved=moved.append,
        )

    assert addrs == ["addr-0", "addr-1", "addr-2"]
    assert [placement.host_of(s) for s in (0, 1)] == [0, 1]
    assert moved == []
    assert len(fake_ray.cancelled) == 1, "the other regeneration was left running"


def test_on_moved_follows_the_address(fake_ray):
    """The control for the test above: a success does move the source."""
    addrs = ["addr-0", "addr-1", "addr-2"]
    seen: list[tuple[int, str]] = []
    _regenerate(
        {0},
        lambda t, s: lambda: f"addr-{t}",
        addrs,
        workers=3,
        lost={0},
        on_moved=lambda src: seen.append((src, addrs[src])),
    )
    assert seen == [(0, addrs[0])]
    assert addrs[0] != "addr-0"


def test_a_worker_about_to_leave_is_the_last_choice(fake_ray):
    targets: list[int] = []

    def launch(target, src):
        targets.append(target)
        return lambda: f"addr-{target}"

    _regenerate({0}, launch, ["a", "b", "c"], workers=3, lost={0}, leaving={1})
    assert targets == [2]
    # ... but is still chosen over failing the query.
    _regenerate({0}, launch, ["a", "b", "c"], workers=3, lost={0, 2}, leaving={1})
    assert targets == [2, 1]


def test_a_losing_reducer_call_is_cancelled():
    """Ray refuses to force-cancel an actor call, and every shuffle reducer is one."""

    from batcher.carbonite.resilience.speculative import _cancel_loser

    soft: list[str] = []

    class _Ray:
        def cancel(self, ref, force=False):
            if force:
                raise ValueError("force=True is not supported for actor tasks")
            soft.append(ref)

    _cancel_loser(_Ray(), "loser")
    assert soft == ["loser"]


def test_a_failed_map_stage_cancels_its_other_tasks(fake_ray):
    from batcher.dist.executors.ray_runtime import gather_map_results

    refs = [_raises(fake_ray.exceptions.RayTaskError("a bug")), lambda: 1, lambda: 2]
    with pytest.raises(fake_ray.exceptions.RayTaskError):
        gather_map_results(lambda i: refs[i], 3, RecoveryPolicy(max_attempts=2))
    assert fake_ray.cancelled == refs[1:]


def test_a_throttled_partition_waits_and_does_not_hold_up_the_rest(fake_ray, monkeypatch):
    """The retry is spaced out; the partitions behind it run meanwhile."""
    from batcher.dist.executors.ray_runtime.policies import _barrier

    monkeypatch.setattr(_barrier, "_is_transient_udf_error", lambda exc: True)
    monkeypatch.setattr(_barrier, "check_results_trusted", lambda exc: None)
    order: list[int] = []

    def submit(idx):
        order.append(idx)
        if idx == 0 and order.count(0) == 1:
            return _raises(fake_ray.exceptions.RayTaskError("503 slow down"))
        return lambda: idx

    policy = RecoveryPolicy(max_attempts=3, backoff_base_s=0.2)
    out = _barrier.gather_map_results(submit, 3, policy, max_pending=1)

    assert out == [0, 1, 2]
    assert order == [0, 1, 2, 0], "the throttled partition was retried at once"


def test_backoff_grows_and_is_off_at_zero():
    policy = RecoveryPolicy(backoff_base_s=1.0)
    for round_idx in range(4):
        assert 2**round_idx / 2 <= policy.backoff_s(round_idx) <= 2**round_idx
    assert RecoveryPolicy(backoff_base_s=0.0).backoff_s(5) == 0.0


def test_a_drain_that_starts_mid_query_is_seen(monkeypatch):
    """The query's topology snapshot was taken before the notice, and must not hide it."""
    from batcher.dist.executors.ray_runtime import scaling
    from batcher.dist.executors.ray_runtime.policies import _drain

    monkeypatch.setattr(scaling, "draining_node_ids", frozenset)  # the snapshot: nothing
    monkeypatch.setattr(scaling, "_read_draining", lambda: frozenset({"node-b"}))
    monkeypatch.setattr(_drain, "_worker_node_ids", lambda actors, n: ["node-a", "node-b"])
    assert _drain._nodes_draining([object(), object()], 2) == {1}


def _fleet_with_one_dead_actor(fake_ray):
    from batcher.dist.fleet._fleet import ShuffleFleet

    class _Actor:
        def __init__(self, alive):
            exc = fake_ray.exceptions.RayActorError("gone")
            ref = (lambda: "addr") if alive else _raises(exc)
            self.addr = type("M", (), {"remote": staticmethod(lambda: ref)})()

    # The shared fake answers `get` for one ref; the liveness ping passes a list.
    fake_ray.get = lambda r, timeout=None: [x() for x in r] if isinstance(r, list) else r()
    fake_ray.wait = lambda refs, num_returns=1, timeout=None: (list(refs), [])
    return ShuffleFleet([_Actor(True), _Actor(False)], None, ["a", "b"], 4, "{}", 7)


@pytest.mark.parametrize("leased", [True, False])
def test_one_dead_actor_does_not_tear_down_a_fleet_in_use(fake_ray, monkeypatch, leased):
    from batcher.dist.fleet import _fleet

    held = _fleet_with_one_dead_actor(fake_ray)
    fresh = _fleet.ShuffleFleet([object(), object()], None, ["c", "d"], 4, "{}", 8)
    torn_down: list[object] = []
    monkeypatch.setattr(_fleet, "_SESSION", held)
    monkeypatch.setattr(_fleet, "_SESSION_LEASES", 1 if leased else 0)
    monkeypatch.setattr(_fleet, "_SESSION_QUERY_LEASES", 0)
    monkeypatch.setattr(_fleet, "_SESSION_TIMER", None)
    monkeypatch.setattr(_fleet.ShuffleFleet, "cleanup", lambda self: torn_down.append(self))
    monkeypatch.setattr(_fleet.ShuffleFleet, "spawn", lambda *a: fresh)

    got = _fleet._acquire_session_fleet(2, 4, "{}")

    assert got is (held if leased else fresh)
    assert torn_down == ([] if leased else [held])


def test_a_new_fleet_does_not_inherit_the_last_ones_quarantine(monkeypatch):
    from batcher.dist.executors.ray_runtime.policies import node_ledger
    from batcher.dist.fleet import _fleet

    ledger = node_ledger()
    if ledger is None:
        pytest.skip("quarantine is disabled in this configuration")
    ledger.observe([str(i) for i in range(8)])
    for _ in range(20):
        ledger.record_failure("3", "worker_lost")
    assert ledger.is_blocked("3")  # the control: worker 3 of the old fleet is quarantined

    monkeypatch.setattr(_fleet, "_spawn_fleet_with_addrs", lambda *a: ([object()], None, ["a"]))
    _fleet.ShuffleFleet.spawn(1, 4, "{}")
    assert not ledger.is_blocked("3")
