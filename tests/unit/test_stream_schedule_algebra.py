"""The N-stage overlap loop's scheduling algebra, driven deterministically without Ray.

`tests/integration/test_stream_inference.py` runs this pipeline for real, and cannot run in
CI: there is no Ray there, and on a loaded box a raylet takes minutes to come up or does not.
So the properties that a distributed scheduler gets *silently* wrong had no automated cover at
all — and they are the worst class of bug in this repo, because a lost row and a duplicated
row both come back as a plausible number rather than an error.

This drives `run_streamed` against stand-in actors and a stand-in `ray`, so every property
below is checked in milliseconds with no cluster:

* every input row reaches the last stage **exactly once** — through a three-stage chain, and
  through a stage that fans one morsel out into several;
* the same holds after a **middle stage is preempted**, which is the case the "hold a morsel
  until its subtree is done" rule exists for: its input is still on the stage below, so the
  replay is local. A replay that minted *new* morsel names would leave the results it had
  already recorded behind as duplicates, which is exactly the failure no exception reports;
* the same holds after a **producer is preempted**, where the whole partition replays;
* an actor never holds more published-but-unreleased morsels than the credit window allows;
* a stage that loses every actor and cannot replace one **raises** rather than returning a
  partial answer that looks complete.
"""

from __future__ import annotations

import pytest

from batcher.carbonite.transfer import ShuffleTicket

pytestmark = pytest.mark.unit


# --- a stand-in for Ray ----------------------------------------------------------------


class _Ref:
    """One completed call. `get` returns its value or re-raises its error.

    The call runs when it is *issued*, not when it is waited on, because that is what
    `.remote()` does: it starts the work. The loop also issues `release` fire-and-forget and
    never waits on it, so a ref that only ran on `wait` would leave every morsel published
    forever — and the credit-window bound below would read as broken when it is not.
    """

    __slots__ = ("error", "name", "value")

    def __init__(self, bound, args) -> None:
        self.name = getattr(bound, "__name__", "")
        self.value = None
        self.error: BaseException | None = None
        try:
            self.value = bound(*args)
        except BaseException as exc:
            self.error = exc


class _Method:
    def __init__(self, bound) -> None:
        self._bound = bound

    def remote(self, *args):
        return _Ref(self._bound, args)


class _Handle:
    """An actor handle: `handle.method.remote(...)` returns a `_Ref` the loop later waits on."""

    def __init__(self, impl) -> None:
        object.__setattr__(self, "_impl", impl)

    def __getattr__(self, name: str) -> _Method:
        if name == "__ray_ready__":  # Ray adds this one to every actor
            return _Method(getattr(self.impl, "ready", lambda: True))
        return _Method(getattr(object.__getattribute__(self, "_impl"), name))

    @property
    def impl(self):
        return object.__getattribute__(self, "_impl")


class _FakeRay:
    """`wait` completes the *oldest* outstanding call, so a run is reproducible."""

    class exceptions:
        class RayActorError(Exception):
            pass

        class RayTaskError(Exception):
            pass

    @staticmethod
    def wait(refs, num_returns=1, timeout=None):
        """Complete the oldest `num_returns` calls, so a run is reproducible.

        `num_returns` is honored rather than ignored because the loop now drains every
        finished call in one pass (`_completed`), and a stand-in that always returned one
        would make that pass untestable while still passing every test written before it.
        """
        n = max(1, min(int(num_returns), len(refs)))
        return list(refs[:n]), list(refs[n:])

    @staticmethod
    def get(ref):
        if isinstance(ref, list):
            return [_FakeRay.get(r) for r in ref]
        if ref.error is not None:
            raise ref.error
        return ref.value


class _Preempted(_FakeRay.exceptions.RayActorError):
    """What a lost actor raises here — a `RayActorError`, which is what the loop recovers from."""


# --- stand-in stages -------------------------------------------------------------------


class _Flight:
    """The published morsels of every actor, keyed by `(addr, ticket)` — a stand-in wire."""

    def __init__(self) -> None:
        self.store: dict[tuple, list] = {}
        self.peak: dict[str, int] = {}

    def publish(self, addr: str, ticket, rows: list) -> None:
        self.store[(addr, str(ticket))] = rows
        held = sum(1 for a, _t in self.store if a == addr)
        self.peak[addr] = max(self.peak.get(addr, 0), held)

    def fetch(self, addr: str, ticket) -> list:
        return self.store[(addr, str(ticket))]

    def release(self, addr: str, ticket) -> None:
        self.store.pop((addr, str(ticket)), None)


class _Producer:
    """Publishes one morsel per row of its partition, so a small run has many morsels."""

    def __init__(self, flight: _Flight, addr: str) -> None:
        self._flight = flight
        self._addr = addr
        self._rows: list = []

    def open(self, partition) -> str:
        self._rows = list(partition["rows"])
        return self._addr

    def publish_next(self, ticket) -> bool:
        if not self._rows:
            return False
        self._flight.publish(self._addr, ticket, [self._rows.pop(0)])
        return True

    def release(self, ticket) -> None:
        self._flight.release(self._addr, ticket)


class _Relay:
    """Maps a morsel and republishes it, optionally fanning it out into `fanout` morsels."""

    def __init__(self, flight: _Flight, addr: str, *, fanout: int = 1, fail_first: int = 0) -> None:
        self._flight = flight
        self._addr = addr
        self._fanout = fanout
        self._fail_first = fail_first

    def addr(self) -> str:
        return self._addr

    def node_host(self) -> str:
        return self._addr

    def gpu_stats(self):
        return None

    def consume(self, up_addr, up_ticket, plan_id, stage_id, morsel) -> int:
        if self._fail_first > 0:
            self._fail_first -= 1
            raise _Preempted("simulated relay preemption")
        rows = self._flight.fetch(up_addr, up_ticket)
        published = 0
        for i in range(self._fanout):
            # A fan-out marks each piece, so a duplicated morsel is distinguishable from a
            # legitimate second piece of the same input.
            payload = [(value, i) for value in rows]
            self._flight.publish(self._addr, ShuffleTicket(plan_id, stage_id, morsel, i), payload)
            published += 1
        return published

    def release(self, ticket) -> None:
        self._flight.release(self._addr, ticket)


class _Consumer:
    """The last stage: returns the morsel's rows to the driver."""

    def __init__(self, flight: _Flight, *, fail_first: int = 0) -> None:
        self._flight = flight
        self._fail_first = fail_first

    def node_host(self) -> str:
        return "consumer"

    def gpu_stats(self):
        return None

    def run_split(self, addr, ticket) -> list:
        if self._fail_first > 0:
            self._fail_first -= 1
            raise _Preempted("simulated consumer preemption")
        return list(self._flight.fetch(addr, ticket))


class _DeadProducer:
    """A producer whose partition open always fails — a preempted node."""

    def open(self, partition):
        raise _Preempted("simulated producer preemption")

    def publish_next(self, ticket):
        return False

    def release(self, ticket):
        return None


@pytest.fixture
def loop(monkeypatch):
    """`run_streamed` with `ray` and the host probe replaced by stand-ins."""
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "ray", _FakeRay)
    # The loop asks the real `ray` module which exception types mean "lost actor". Here the
    # losses are simulated, so the answer has to be the simulated type — otherwise a
    # preemption escapes as an ordinary error and the recovery paths are never entered.
    monkeypatch.setattr(schedule, "_worker_loss_errors", lambda: (_Preempted,))
    # Both modules, because both call these. `recovery` owns them and `schedule` imports them
    # by name, so the two hold separate references and patching one leaves the other live --
    # which showed up as a preempted-relay test replaying through the *real* host probe.
    from batcher.dist.streaming.pipeline import recovery

    addrs = lambda pool: {a: a.impl.addr() for a in pool if hasattr(a.impl, "addr")}  # noqa: E731
    for mod in (schedule, recovery):
        monkeypatch.setattr(mod, "_probe", lambda pool: {})
        monkeypatch.setattr(mod, "_probe_addrs", addrs)
    monkeypatch.setattr(recovery, "ray", _FakeRay)
    return schedule.run_streamed


def _partitions(counts: list[int]) -> list[dict]:
    """One partition per entry, holding `count` distinct row values."""
    out, start = [], 0
    for count in counts:
        out.append({"rows": list(range(start, start + count))})
        start += count
    return out


def _values(results: dict) -> list:
    return sorted(v for out in results.values() if out for v in out)


# --- the properties ---------------------------------------------------------------------


def test_every_row_reaches_the_last_stage_exactly_once(loop):
    flight = _Flight()
    producers = [_Handle(_Producer(flight, f"p{i}")) for i in range(2)]
    relays = [_Handle(_Relay(flight, f"r{i}")) for i in range(2)]
    consumers = [_Handle(_Consumer(flight)) for _ in range(2)]
    results = loop([producers, relays, consumers], _partitions([4, 3]), 1, 2)
    assert _values(results) == [(v, 0) for v in range(7)]


def test_a_stage_that_fans_a_morsel_out_keeps_every_piece(loop):
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0", fanout=3))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop([producers, relays, consumers], _partitions([3]), 1, 2)
    assert _values(results) == sorted((v, i) for v in range(3) for i in range(3))


def test_a_preempted_relay_replays_from_the_stage_below_without_duplicating(loop):
    """The property the hold-until-settled rule buys, and the one a wrong fix would break.

    Half the morsels fail on their first pass, so the run mixes recovered and un-recovered
    work — a replay that minted fresh morsel names would leave the already-recorded results
    behind as duplicates, and the count below would be too high rather than an error.
    """
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0", fail_first=3))]
    consumers = [_Handle(_Consumer(flight))]
    spawned: list = []

    def spawn_relay():
        handle = _Handle(_Relay(flight, f"r{len(spawned) + 1}"))
        spawned.append(handle)
        return handle

    results = loop(
        [producers, relays, consumers],
        _partitions([6]),
        1,
        2,
        spawn=[None, spawn_relay, None],
    )
    assert _values(results) == [(v, 0) for v in range(6)]
    assert spawned, "a lost relay must be replaced, not merely dropped"


def test_a_preempted_consumer_redispatches_its_morsel(loop):
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0"))]
    consumers = [_Handle(_Consumer(flight, fail_first=2))]
    results = loop(
        [producers, relays, consumers],
        _partitions([5]),
        1,
        2,
        spawn=[None, None, lambda: _Handle(_Consumer(flight))],
    )
    assert _values(results) == [(v, 0) for v in range(5)]


def test_a_call_that_raised_is_not_replayed_as_a_lost_actor(loop, monkeypatch):
    """A `RayTaskError` is also how an actor's call reports that it *raised*.

    Read as a lost actor, a UDF's deterministic error replaced the actor (a model reload) and
    replayed the morsel -- and every side effect it has -- until the attempts ran out. Only a
    task error carrying lost data or a transient fault is replayed now, as in the map barrier;
    `test_a_preempted_consumer_redispatches_its_morsel` is the control that a loss still is.
    """
    from ray.exceptions import RayTaskError

    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "_worker_loss_errors", lambda: (_Preempted, RayTaskError))
    bug = RayTaskError("run_split", "Traceback", ZeroDivisionError("division by zero"))

    class _Buggy(_Consumer):
        def run_split(self, addr, ticket) -> list:
            raise bug

    flight = _Flight()
    spawned: list[int] = []
    with pytest.raises(RayTaskError):
        loop(
            [[_Handle(_Producer(flight, "p0"))], [_Handle(_Buggy(flight))]],
            _partitions([3]),
            1,
            2,
            spawn=[None, lambda: spawned.append(1) or _Handle(_Buggy(flight))],
        )
    assert spawned == [], "a task's own error was taken for a dead actor and replaced"


def test_a_preempted_producer_replays_its_whole_partition(loop):
    flight = _Flight()
    dead = _Handle(_DeadProducer())
    relays = [_Handle(_Relay(flight, "r0"))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop(
        [[dead], relays, consumers],
        _partitions([4]),
        1,
        2,
        spawn=[lambda: _Handle(_Producer(flight, "p1")), None, None],
    )
    assert _values(results) == [(v, 0) for v in range(4)]


def test_no_actor_ever_holds_more_than_the_credit_window(loop):
    """The bound the pipeline advertises, checked at the relay hop and not only at the first.

    A fan-out of 2 with a window of 2 is the shape that catches a relay left unwindowed: it
    publishes twice per call, so an unbounded relay races ahead of its consumer immediately.
    """
    flight = _Flight()
    credits = 2
    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0", fanout=2))]
    consumers = [_Handle(_Consumer(flight))]
    loop([producers, relays, consumers], _partitions([12]), 1, credits)
    assert flight.peak["p0"] <= credits
    # A single `consume` publishes its whole fan-out, so the relay's peak is bounded by the
    # window plus what one call adds — never by the partition size, which is the point.
    assert flight.peak["r0"] <= credits + 2


def test_a_stage_that_loses_every_actor_raises_instead_of_returning_partial_rows(loop):
    """Returning would hand back an answer that looks complete and is missing rows."""
    from batcher._internal.errors import ResourceError

    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0"))]
    consumers = [_Handle(_Consumer(flight, fail_first=99))]
    with pytest.raises((ResourceError, _Preempted)):
        loop([producers, relays, consumers], _partitions([4]), 1, 2)


def test_two_stages_still_work_as_the_degenerate_case(loop):
    """The N-stage loop is the only loop, so the pipeline it replaced has to be an N of 2."""
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop([producers, consumers], _partitions([5]), 1, 2)
    assert _values(results) == list(range(5))


# --- per-stage autoscaling ---------------------------------------------------------------


def test_a_backlogged_stage_grows_toward_its_ceiling(loop):
    """`concurrency=(min, max)` is documented as autoscaling, so a starved stage must widen.

    The pipeline's slowest stage decides the whole query: a consumer pool that cannot keep
    up leaves morsels queued while the cluster has room for more actors. Pool sizes were
    fixed at construction, so a stage that fell behind stayed behind for the entire run.
    """
    flight = _Flight()
    spawned: list = []

    def _spawn_consumer():
        handle = _Handle(_Consumer(flight))
        spawned.append(handle)
        return handle

    producers = [_Handle(_Producer(flight, f"p{i}")) for i in range(3)]
    consumers = [_Handle(_Consumer(flight))]
    pools = [producers, consumers]
    results = loop(
        pools,
        _partitions([4, 4, 4]),
        1,
        3,
        spawn=[None, _spawn_consumer],
        ceilings=[3, 4],
    )
    assert _values(results) == list(range(12))
    assert spawned, "a stage with queued morsels and headroom should have grown"
    assert len(pools[1]) <= 4, "growth must stop at the ceiling"


def test_growth_never_exceeds_the_ceiling(loop):
    """The ceiling is the `max` the user wrote, and nothing may push past it."""
    flight = _Flight()
    producers = [_Handle(_Producer(flight, f"p{i}")) for i in range(4)]
    consumers = [_Handle(_Consumer(flight))]
    pools = [producers, consumers]
    loop(
        pools,
        _partitions([6, 6, 6, 6]),
        1,
        4,
        spawn=[None, lambda: _Handle(_Consumer(flight))],
        ceilings=[4, 2],
    )
    assert len(pools[1]) == 2


def test_a_fixed_size_stage_is_left_alone(loop):
    """A plain-int or absent `concurrency` must schedule exactly as it did before.

    `ceilings` equal to the pool it was given is how a stage says "do not scale"; if that
    read as headroom, every existing pipeline would silently start spawning actors.
    """
    flight = _Flight()
    spawned: list = []

    def _spawn_consumer():
        handle = _Handle(_Consumer(flight))
        spawned.append(handle)
        return handle

    producers = [_Handle(_Producer(flight, f"p{i}")) for i in range(2)]
    consumers = [_Handle(_Consumer(flight))]
    results = loop(
        [producers, consumers],
        _partitions([5, 5]),
        1,
        2,
        spawn=[None, _spawn_consumer],
        ceilings=[2, 1],
    )
    assert _values(results) == list(range(10))
    assert spawned == []


def test_omitting_ceilings_keeps_every_stage_fixed(loop):
    """The default is today's behaviour: no `ceilings` argument, no growth anywhere."""
    flight = _Flight()
    spawned: list = []

    def _spawn_relay():
        handle = _Handle(_Relay(flight, f"extra{len(spawned)}"))
        spawned.append(handle)
        return handle

    producers = [_Handle(_Producer(flight, "p0"))]
    relays = [_Handle(_Relay(flight, "r0"))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop(
        [producers, relays, consumers],
        _partitions([6]),
        1,
        2,
        spawn=[None, _spawn_relay, None],
    )
    assert _values(results) == [(v, 0) for v in range(6)]
    assert spawned == []


def test_a_grown_stage_still_delivers_every_row_exactly_once(loop):
    """Growth is a scheduling change, so the multiset of rows must be untouched by it.

    Run the same input through a fixed pool and a growing one and compare: a new actor that
    replayed or dropped a morsel would show up here and nowhere else.
    """
    flight_fixed = _Flight()
    fixed = loop(
        [
            [_Handle(_Producer(flight_fixed, "p0"))],
            [_Handle(_Relay(flight_fixed, "r0"))],
            [_Handle(_Consumer(flight_fixed))],
        ],
        _partitions([9]),
        1,
        2,
    )
    flight_grown = _Flight()
    counter = [0]

    def _spawn_consumer():
        counter[0] += 1
        return _Handle(_Consumer(flight_grown))

    grown = loop(
        [
            [_Handle(_Producer(flight_grown, "p0"))],
            [_Handle(_Relay(flight_grown, "r0"))],
            [_Handle(_Consumer(flight_grown))],
        ],
        _partitions([9]),
        1,
        2,
        spawn=[None, None, _spawn_consumer],
        ceilings=[1, 1, 4],
    )
    assert _values(grown) == _values(fixed)


# --- the pipelined publish window --------------------------------------------------------


def _max_inflight(monkeypatch, name: str) -> list[int]:
    """Record the size of the loop's inflight dict each time a completion is handled."""
    from batcher.dist.streaming.pipeline import schedule

    seen: list[int] = []
    real = getattr(schedule, name)

    def spy(ctx, inflight, ref, loss_errors):
        seen.append(len(inflight))
        return real(ctx, inflight, ref, loss_errors)

    monkeypatch.setattr(schedule, name, spy)
    return seen


def test_a_producer_is_asked_for_its_whole_window_not_one_morsel_at_a_time(loop, monkeypatch):
    """The window is filled with queued calls, so the actor never waits on the driver.

    One `publish_next` at a time made the producer idle for a whole pass of the loop between
    every morsel it produced. The observable is the depth of the issue queue: more than one
    call outstanding on the same producer at once.
    """
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    seen = _max_inflight(monkeypatch, "_on_publish")
    results = loop([producers, consumers], _partitions([8]), "plan", 4)
    assert _values(results) == list(range(8))
    assert max(seen) > 1, f"publishes were issued one at a time: {seen}"


def test_the_window_bounds_issued_calls_as_well_as_published_morsels(loop, monkeypatch):
    """`credits` bounds issued-plus-published, not published alone.

    A queued call is as resident as a published morsel -- its output exists the moment the
    actor runs it -- so counting only the published half would let a producer hold twice the
    window this pipeline advertises.
    """
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    seen = _max_inflight(monkeypatch, "_on_publish")
    loop([producers, consumers], _partitions([20]), "plan", 3)
    assert max(seen) <= 3, f"issued more than the credit window: {seen}"


def test_a_producer_does_not_take_the_next_partition_while_a_publish_is_queued(loop):
    """Two partitions through one producer, every row exactly once -- the in-order guard."""
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop([producers, consumers], _partitions([5, 5]), "plan", 4)
    assert _values(results) == list(range(10))
    assert len(results) == 10, f"paths collided across partitions: {sorted(results)}"


class _LifoRay(_FakeRay):
    """`wait` completes the **newest** call first, so a queued window returns out of order.

    Queueing a whole window makes completion order a thing the loop must survive, and the
    order that matters is the one where the call that ends the partition (`publish_next` ->
    `False`) is seen while earlier morsels of the same partition are still outstanding. Ray
    gives no ordering guarantee across calls, and this is the arrangement that turns the
    recycle rule from a detail into rows.
    """

    @staticmethod
    def wait(refs, num_returns=1, timeout=None):
        n = max(1, min(int(num_returns), len(refs)))
        return list(reversed(refs))[:n], list(reversed(refs))[n:]


def test_a_straggling_publish_is_not_dropped_when_its_partition_ends_first(loop, monkeypatch):
    """A producer recycled with calls still queued loses their morsels silently.

    `_recycle` pops the producer's state, and a completion that finds no state returns without
    filing its morsel -- so the rows it published are on the wire, held, and never dispatched.
    Nothing raises: the query returns a short answer that looks complete, which is the failure
    mode this whole module exists for. Under LIFO completion the end-of-partition `False`
    arrives while earlier morsels are outstanding, which is exactly that shape.
    """
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "ray", _LifoRay)
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    results = loop([producers, consumers], _partitions([6, 6]), "plan", 8)
    assert _values(results) == list(range(12))


# --- consumer submit-ahead ---------------------------------------------------------------


def test_a_consumer_holds_more_than_one_morsel_at_depth_two(loop, monkeypatch):
    """The terminal stage double-buffers, so a device is not idle across a Flight fetch."""
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 2)
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    seen = _max_inflight(monkeypatch, "_on_work")
    results = loop([producers, consumers], _partitions([8]), "plan", 4)
    assert _values(results) == list(range(8))
    assert max(seen) > 1, f"the consumer took one morsel at a time: {seen}"


def test_depth_one_keeps_one_morsel_per_consumer(loop, monkeypatch):
    """The control for the test above: at depth 1 nothing about dispatch changes."""
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 1)
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight))]
    seen = _max_inflight(monkeypatch, "_on_work")
    results = loop([producers, consumers], _partitions([8]), "plan", 4)
    assert _values(results) == list(range(8))
    assert max(seen) == 1, f"depth 1 double-buffered: {seen}"


def test_every_row_still_arrives_once_with_a_double_buffered_consumer(loop, monkeypatch):
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 3)
    flight = _Flight()
    producers = [_Handle(_Producer(flight, f"p{i}")) for i in range(2)]
    relays = [_Handle(_Relay(flight, f"r{i}")) for i in range(2)]
    consumers = [_Handle(_Consumer(flight)) for _ in range(2)]
    results = loop([producers, relays, consumers], _partitions([6, 7]), "plan", 4)
    assert sorted(v for out in results.values() if out for v, _i in out) == list(range(13))


def test_a_preempted_double_buffered_consumer_loses_no_morsel(loop, monkeypatch):
    """Every slot of a lost actor is dropped, not just the first one in the free list."""
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 2)
    flight = _Flight()
    producers = [_Handle(_Producer(flight, "p0"))]
    consumers = [_Handle(_Consumer(flight, fail_first=2))]
    spawn = [None, lambda: _Handle(_Consumer(flight))]
    results = loop([producers, consumers], _partitions([9]), "plan", 4, spawn=spawn)
    assert _values(results) == list(range(9))


# --- the autoscaler's backlog signal ------------------------------------------------------


def _backlog_ctx(ready: int, pool: list, free: list):
    from batcher.dist.streaming.pipeline import schedule

    return schedule._Context(ready=[[], list(range(ready))], pools=[[], pool], free=[[], free])


def test_the_backlog_counts_morsels_queued_on_an_actor_not_only_on_the_driver():
    """Submit-ahead moves backlog from the driver's queue into the actors' queues.

    Measured against the reverted first attempt at this: with the signal reading only the
    driver's queue, a stage at depth 2 absorbed everything, read as keeping up, and never grew
    -- four of eight devices idle. A morsel in an actor's second slot is waiting behind the
    call that is running, which is what being behind means.
    """
    from batcher.dist.streaming.pipeline import schedule

    a, b = object(), object()
    # `a` is running one call with its second slot still open; `b` has both slots occupied,
    # so one of `b`'s two morsels has not started.
    ctx = _backlog_ctx(ready=1, pool=[a, b], free=[a])
    assert schedule._stage_backlog(ctx, 1, 2) == 2
    assert schedule._stage_backlog(ctx, 1, 1) == 1  # depth 1: exactly the driver's queue


def test_an_idle_stage_reads_as_having_no_backlog():
    """The control: every slot free and nothing queued is not a stage that is behind."""
    from batcher.dist.streaming.pipeline import schedule

    a, b = object(), object()
    ctx = _backlog_ctx(ready=0, pool=[a, b], free=[a, a, b, b])
    assert schedule._stage_backlog(ctx, 1, 2) == 0


# --- draining the completion set ----------------------------------------------------------


def test_a_pass_handles_every_call_that_has_already_finished(monkeypatch):
    """One event per pass was the loop's own throughput ceiling; a pass takes all the news."""
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "ray", _FakeRay)
    refs = [_Ref(lambda v=i: v, ()) for i in range(5)]
    assert schedule._completed(refs) == refs


def test_a_pass_with_one_call_outstanding_returns_that_one(monkeypatch):
    from batcher.dist.streaming.pipeline import schedule

    monkeypatch.setattr(schedule, "ray", _FakeRay)
    refs = [_Ref(lambda: 1, ())]
    assert schedule._completed(refs) == refs


# --- losing an actor, as opposed to a call ------------------------------------------------


def _lost_fetch() -> Exception:
    """What a reader's call raises when the server it fetches from is gone."""
    from ray.exceptions import RayTaskError

    from batcher._internal.errors import RetryableShuffleError

    return RayTaskError("run_split", "Traceback", RetryableShuffleError("connection refused"))


class _MortalFlight(_Flight):
    """A wire whose servers can die: what they published goes with them."""

    def __init__(self) -> None:
        super().__init__()
        self.dead: set[str] = set()

    def kill(self, addr: str) -> None:
        self.dead.add(addr)
        self.store = {key: rows for key, rows in self.store.items() if key[0] != addr}

    def check(self, addr: str) -> None:
        if addr in self.dead:
            raise _Preempted(f"{addr} is dead")

    def fetch(self, addr: str, ticket) -> list:
        if addr in self.dead:
            raise _lost_fetch()
        return super().fetch(addr, ticket)


class _MortalProducer(_Producer):
    def ready(self) -> None:
        self._flight.check(self._addr)

    def publish_next(self, ticket) -> bool:
        self.ready()
        return super().publish_next(ticket)


class _MortalRelay(_Relay):
    def ready(self) -> None:
        self._flight.check(self._addr)

    def consume(self, *args) -> int:
        self.ready()
        return super().consume(*args)


def _killing(cls, victim: str, at: int):
    """`cls`, whose call number `at` finds that `victim` has just died."""

    class _Killing(cls):
        calls = 0

        def _strike(self) -> None:
            self.calls += 1
            if self.calls == at:
                self._flight.kill(victim)

        def consume(self, *args) -> int:
            self._strike()
            return super().consume(*args)

        def run_split(self, *args) -> list:
            self._strike()
            return super().run_split(*args)

    return _Killing


@pytest.fixture
def losing(loop, monkeypatch):
    """`loop` where a call can also fail as a task error; returns it and the actors killed."""
    from ray.exceptions import RayTaskError

    from batcher.dist.streaming.pipeline import recovery, schedule

    monkeypatch.setattr(schedule, "_worker_loss_errors", lambda: (_Preempted, RayTaskError))
    killed: list = []
    monkeypatch.setattr(
        recovery, "ray", type("_Ray", (_FakeRay,), {"kill": staticmethod(killed.append)})
    )
    return loop, killed


def test_a_producer_lost_after_its_last_publish_is_recovered(losing):
    """Nothing is in flight on it, so only its reader's failed fetch says it is gone.

    The fetch was charged to the reader: a healthy consumer was replaced, the morsel was sent
    to the dead address again, and the query failed once the attempts ran out.
    """
    run, _ = losing
    flight = _MortalFlight()
    consumer = _Handle(_killing(_Consumer, "p0", at=2)(flight))
    replaced: list = []
    results = run(
        [[_Handle(_MortalProducer(flight, "p0"))], [consumer]],
        _partitions([5]),
        1,
        8,
        spawn=[
            lambda: _Handle(_MortalProducer(flight, "p1")),
            lambda: replaced.append(1) or _Handle(_Consumer(flight)),
        ],
    )
    assert _values(results) == list(range(5))
    assert replaced == [], "the reader was replaced for its upstream's death"


def test_a_relay_lost_after_publishing_replays_only_through_its_parents(losing):
    """Its children had partly moved up, so the replay must supersede those as well.

    Left alone, a grandchild's record was overwritten by the replay's under the same path. Its
    morsel was never released, and it kept a slot of its holder's window for the whole run.
    """
    run, _ = losing
    flight = _MortalFlight()
    second = _killing(_MortalRelay, "r0", at=2)(flight, "s0", fanout=2)
    results = run(
        [
            [_Handle(_MortalProducer(flight, "p0"))],
            [_Handle(_MortalRelay(flight, "r0", fanout=2))],
            [_Handle(second)],
            [_Handle(_Consumer(flight))],
        ],
        _partitions([6]),
        1,
        4,
        spawn=[None, lambda: _Handle(_MortalRelay(flight, "r1", fanout=2)), None, None],
    )
    assert _values(results) == sorted(
        ((v, i), j) for v in range(6) for i in range(2) for j in range(2)
    )
    assert flight.store == {}, "a superseded morsel was never released"


def test_a_call_that_raised_keeps_its_actor(losing):
    """A transient fault is the call's, not the actor's: a replacement would reload the model
    and, on a full cluster, wait forever for the device the first one is still holding."""
    run, killed = losing
    flight = _MortalFlight()

    class _Blips(_Consumer):
        blips = 1

        def run_split(self, addr, ticket) -> list:
            if self.blips:
                self.blips -= 1
                raise _lost_fetch()
            return super().run_split(addr, ticket)

    replaced: list = []
    results = run(
        [[_Handle(_MortalProducer(flight, "p0"))], [_Handle(_Blips(flight))]],
        _partitions([4]),
        1,
        2,
        spawn=[None, lambda: replaced.append(1) or _Handle(_Consumer(flight))],
    )
    assert _values(results) == list(range(4))
    assert (replaced, killed) == ([], [])


def test_a_lost_actor_is_killed_before_its_replacement_asks_for_the_same_device(losing):
    """Ray reports an actor it cannot reach for now with the error a dead one gives."""
    run, killed = losing
    flight = _Flight()
    lost = _Handle(_Consumer(flight, fail_first=1))
    held_at_spawn: list = []

    def spawn_consumer():
        held_at_spawn.append(lost not in killed)
        return _Handle(_Consumer(flight))

    results = run(
        [[_Handle(_Producer(flight, "p0"))], [lost]],
        _partitions([3]),
        1,
        2,
        spawn=[None, spawn_consumer],
    )
    assert _values(results) == list(range(3))
    assert held_at_spawn == [False]


def test_a_result_that_arrives_after_its_partition_was_replayed_is_discarded(losing, monkeypatch):
    """A slow call can outlive the producer it read from, and finish on the replay's watch.

    It settled the replay's morsel, which released it before anyone had read it. The real
    server answers a released ticket with an empty stream, so the morsel's rows were replaced
    by nothing and the query returned short.
    """
    from batcher.dist.streaming.pipeline import schedule

    run, _ = losing

    class _SlowFirstWork(_FakeRay):
        held = None

        @classmethod
        def wait(cls, refs, num_returns=1, timeout=None):
            cls.held = cls.held or next((r for r in refs if r.name == "run_split"), None)
            ready = [r for r in refs if r is not cls.held] or refs
            return ready, [r for r in refs if r not in ready]

    class _DiesMidway(_MortalProducer):
        def publish_next(self, ticket) -> bool:
            if len(self._rows) == 2:
                self._flight.kill(self._addr)
            return super().publish_next(ticket)

    monkeypatch.setattr(schedule, "ray", _SlowFirstWork)
    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 1)
    flight = _MortalFlight()
    results = run(
        [[_Handle(_DiesMidway(flight, "p0"))], [_Handle(_Consumer(flight))]],
        _partitions([4]),
        1,
        8,
        spawn=[lambda: _Handle(_MortalProducer(flight, "p1")), None],
    )
    assert _values(results) == list(range(4))
    assert flight.store == {}


def test_output_published_by_a_relay_that_then_died_is_produced_again(losing, monkeypatch):
    """Its last answer can be read after its death is: what it announced is already gone."""
    from batcher.dist.streaming.pipeline import schedule

    run, _ = losing

    class _DiesOnSecondCall(_MortalRelay):
        calls = 0

        def consume(self, *args) -> int:
            self.calls += 1
            if self.calls == 2:
                self._flight.kill(self._addr)
            return super().consume(*args)

    monkeypatch.setattr(schedule, "ray", _LifoRay)
    monkeypatch.setattr(schedule, "_consumer_depth", lambda: 2)
    flight = _MortalFlight()
    results = run(
        [
            [_Handle(_MortalProducer(flight, "p0"))],
            [_Handle(_DiesOnSecondCall(flight, "r0"))],
            [_Handle(_Consumer(flight))],
        ],
        _partitions([5]),
        1,
        4,
        spawn=[None, lambda: _Handle(_MortalRelay(flight, "r1")), None],
    )
    assert _values(results) == [(v, 0) for v in range(5)]
