"""Bounding how many queries run at once, and how wide each one gets.

# The measurement this exists for

`BENCHMARK_RESULTS.md` records the worst result in the file: going from 1 concurrent
client to 16, throughput *fell* from 124 QPS to 88 while p50 latency rose from 7.6 ms to
178 ms. Not "failed to scale" — actively worse.

A ~3-4 ms fixed control-plane cost per query explains a *ceiling* on throughput. It does
not explain a **decline**, and the 23x p50 blow-up is the tell. That shape is
oversubscription: each concurrent query asks the Rust executor for a rayon pool sized to
every core, so sixteen of them on a fifteen-core box put ~240 runnable threads on 15 cores.
They then spend their time context-switching and evicting each other's cache lines.

Two knobs fix it, and both are Carbonite's job — this is the "protects" verb:

- **Admit fewer at once.** A bounded slot count with a FIFO queue, so query seventeen waits
  rather than joining the scrum.
- **Give each one less.** `width_for` divides the cores among the queries actually running,
  so N concurrent queries request N-way-narrower pools instead of N full ones.

# Why both

Either alone is half a fix. Slots without width still oversubscribe within the admitted
set. Width without slots leaves an unbounded queue of 1-core queries, which is fair but
starves everyone equally.

# The third knob: memory

Cores were divided; memory was not. Every admitted query sized its spill decision against
the *whole* envelope, so sixteen concurrent queries each concluded that a plan needing 60%
of RAM fit — and all sixteen took the in-memory path into a collective OOM. That is the
same oversubscription failure one level down, and `query_memory_share` is the same fix:
divide the envelope by the queries actually running, exactly as `width_for` divides the
cores. It is Spark's `ExecutionMemoryPool` rule (each of N active consumers is entitled to
`1/N` of the pool) applied at query granularity.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

from batcher._internal.errors import ResourceError

__all__ = [
    "AdmissionTimeout",
    "ConcurrencyLimiter",
    "ExecutionGrant",
    "execution_slot",
    "process_limiter",
    "query_memory_share",
    "reset_process_limiter",
]


def query_memory_share(active: int, slots: int) -> float:
    """The share of the process memory envelope one query may plan against.

    The memory counterpart to `ConcurrencyLimiter.width_for`, and it exists for the same
    reason. A query's spill decision compares its estimated peak against the envelope; when
    N queries run at once and each compares against the *whole* envelope, N plans that each
    need most of RAM all read as fitting, and every one of them takes the in-memory path.
    Dividing by the live occupancy is Spark's `ExecutionMemoryPool` rule (each of N active
    consumers is entitled to `1/N` of the pool) at query granularity.

    This is the *proactive* half of cross-query memory safety. The reactive half already
    existed in two places and is unchanged: `BudgetingAdmission` subtracts what concurrent
    queries have already reserved from the shared buffer pool, and a `reserve` that does not
    fit routes the query out-of-core. Both only see reservations that have *happened*, so
    neither helps when several queries admit at the same moment — which is exactly the
    16-client case this module was written for.

    A share only moves the spill threshold, and spilling is result-invariant, so the cost of
    being wrong here is latency in one direction and the process in the other.

    Args:
        active: Queries holding a slot, including this one.
        slots: The configured slot count; `0` or less means unbounded.

    Returns:
        The fraction of the envelope this query may plan against, in ``(0, 1]``. Exactly
        `1.0` when concurrency is unbounded or this is the only query — so an unconfigured
        deployment (`execution.max_concurrent_queries = 0`, the default) is byte-identical.
    """
    if slots <= 0 or active <= 1:
        return 1.0
    # Held under `slots` as well as `active`: the limiter admits at most `slots` at once, so
    # a transiently larger `active` (a limiter rebuilt under load) must not shrink a real
    # query's budget below the share it is actually guaranteed.
    return 1.0 / min(active, slots)


class AdmissionTimeout(ResourceError):
    """A query waited for an execution slot longer than the configured deadline."""


@dataclass(frozen=True, slots=True)
class ExecutionGrant:
    """Permission to execute, and how much of the machine to use while doing it."""

    #: Rayon pool width this query should request. 0 means "unbounded", i.e. all cores —
    #: which is the historical behavior and what a single concurrent query still gets.
    workers: int
    #: How many queries (including this one) held a slot when it was granted. Carried for
    #: observability: a rising number is what an operator needs to see before latency does.
    concurrent: int
    #: Seconds this query spent waiting for a slot. The number that separates "the engine
    #: is slow" from "the engine was never running" — a p99 dominated by queueing needs
    #: capacity, while one dominated by execution needs a faster plan, and from outside
    #: the two are the same wall-clock reading.
    queued_s: float = 0.0


class ConcurrencyLimiter:
    """A bounded, FIFO-fair slot pool with a queue cap and an acquire deadline.

    One instance per process. `acquire` blocks until a slot frees, then hands back an
    `ExecutionGrant` sized to the number of queries actually running.

    **Re-entrancy is the trap here, and it is handled explicitly.** A `map_batches` UDF may
    call `collect()` on another `Dataset`; that inner query would ask for a slot while the
    outer one holds it, and with every slot taken the process deadlocks against itself
    forever. The limiter tracks depth per thread and lets a nested acquire through without
    consuming a slot — the outer query already paid for the machine, and the inner one is
    part of its work, not competition for it.
    """

    def __init__(self, slots: int, *, queue_depth: int = 1000, cores: int = 0) -> None:
        """Build a limiter.

        Args:
            slots: Maximum queries executing at once. 0 or less means unbounded.
            queue_depth: Maximum queries waiting. A further arrival raises rather than
                joining an unbounded queue, because a queue nobody drains is an outage
                that looks like slowness.
            cores: Cores to divide among running queries; 0 reads the machine.
        """
        self._slots = max(0, slots)
        self._queue_depth = max(1, queue_depth)
        self._cores = cores
        self._lock = threading.Condition()
        self._active = 0
        self._waiting = 0
        self._depth = threading.local()
        # Lifetime counters for the two things an operator needs to know about admission:
        # how often it made a query wait at all, and how often it shed one.
        self._queued = 0
        self._rejected = 0

    @property
    def active(self) -> int:
        """Queries currently holding a slot."""
        return self._active

    @property
    def waiting(self) -> int:
        """Queries currently queued for a slot."""
        return self._waiting

    def stats(self) -> dict[str, int | float]:
        """Admission counters: live occupancy, and the lifetime queue/shed totals.

        Returns:
            `slots`/`active`/`waiting` for the live picture, `memory_share` for the fraction
            of the envelope a query admitted right now would plan against, plus `queued`
            (queries that had to wait) and `rejected` (queries turned away by a full queue
            or a deadline).
        """
        return {
            "slots": self._slots,
            "active": self._active,
            "waiting": self._waiting,
            "memory_share": self.memory_share(),
            "queued": self._queued,
            "rejected": self._rejected,
        }

    def width_for(self, active: int) -> int:
        """Rayon pool width for one query when `active` are running.

        Cores divided by concurrency, floored at 1: with one query running this is every
        core (unchanged from today), and with sixteen it is a sixteenth each instead of
        sixteen full pools fighting over the same silicon.

        Args:
            active: How many queries are running, including this one.

        Returns:
            The worker count to request, or 0 for "unbounded" when nothing is contended.
        """
        if self._slots <= 0 or active <= 1:
            return 0  # unbounded: the historical single-query behavior
        return max(1, self._core_count() // active)

    def memory_share(self) -> float:
        """This query's share of the memory envelope, from the live occupancy.

        Reads the limiter rather than taking an `active` argument because the caller that
        needs it — the `ResourceManager`, at construction — is not the caller that acquired
        the slot. A manager built *before* admission sees an occupancy that excludes its own
        query and so plans against a slightly larger share; that is the conservative
        direction, and the manager that makes the spill decision is built while the slot is
        held.

        Returns:
            The fraction in ``(0, 1]``; `1.0` when concurrency is unbounded.
        """
        return query_memory_share(max(1, self._active), self._slots)

    def _core_count(self) -> int:
        """Cores to divide among running queries, memoized after the first probe.

        `available_cpu_count` parses the cgroup CPU quota, and the core count of a running
        process does not change. It was being re-derived on every admission, on the path
        whose entire reason to exist is that the machine is already contended.
        """
        if self._cores <= 0:
            from batcher._internal.hardware import available_cpu_count

            self._cores = max(1, available_cpu_count())
        return self._cores

    def acquire(self, timeout: float = 0.0) -> ExecutionGrant:
        """Wait for a slot and return the grant. Releases via `release`.

        Args:
            timeout: Seconds to wait before raising. 0 waits indefinitely.

        Returns:
            The `ExecutionGrant` for this query.

        Raises:
            AdmissionTimeout: If the queue is full, or the deadline passes.
        """
        if self._slots <= 0:
            return ExecutionGrant(workers=0, concurrent=1)

        # A nested acquire (a `collect()` inside a UDF) must not take a second slot. The
        # outer query already holds the machine; making the inner one queue behind it
        # deadlocks the process against itself.
        depth = getattr(self._depth, "value", 0)
        if depth > 0:
            self._depth.value = depth + 1
            with self._lock:
                active = self._active
            return ExecutionGrant(workers=self.width_for(active), concurrent=active)

        started = time.monotonic()
        deadline = (started + timeout) if timeout > 0 else None
        with self._lock:
            if self._waiting >= self._queue_depth:
                self._rejected += 1
                raise AdmissionTimeout(
                    f"{self._waiting} queries are already queued for an execution slot "
                    f"(cap {self._queue_depth}).",
                    hint=(
                        "Raise `execution.admission_queue_depth`, raise "
                        "`execution.max_concurrent_queries`, or shed load upstream."
                    ),
                )
            self._waiting += 1
            if self._active >= self._slots:
                self._queued += 1
            try:
                while self._active >= self._slots:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        self._rejected += 1
                        raise AdmissionTimeout(
                            f"waited {timeout:.1f}s for an execution slot "
                            f"({self._active} of {self._slots} in use).",
                            hint="Raise `execution.admission_timeout_s`, or add capacity.",
                        )
                    self._lock.wait(remaining)
            finally:
                self._waiting -= 1
            self._active += 1
            active = self._active
        self._depth.value = 1
        return ExecutionGrant(
            workers=self.width_for(active),
            concurrent=active,
            queued_s=time.monotonic() - started,
        )

    def release(self) -> None:
        """Give the slot back. Safe to call for a nested acquire, which held none.

        A release with no matching acquire on this thread is ignored. Freeing a slot anyway
        would let one unbalanced call (an `admit()` whose acquire raised, a caller releasing
        twice) permanently inflate the pool: `_active` would fall below the number of queries
        actually running and the limiter would admit that many extra forever — the
        oversubscription it exists to prevent, caused by the mechanism preventing it.
        """
        if self._slots <= 0:
            return
        depth = getattr(self._depth, "value", 0)
        if depth <= 0:
            return  # never acquired on this thread — not ours to give back
        if depth > 1:
            self._depth.value = depth - 1
            return
        self._depth.value = 0
        with self._lock:
            if self._active > 0:
                self._active -= 1
            # `notify` rather than `notify_all`: exactly one slot freed, so waking every
            # waiter to have all but one go back to sleep is a thundering herd on precisely
            # the path that is already contended.
            self._lock.notify()


# One limiter per process, because the resource it protects — the machine's cores — is
# per-process. Rebuilt when the configured slot count changes, mirroring how
# `memory.pool.process_pool` reconciles its budget, so a `config_context` that raises the
# limit takes effect rather than being silently ignored.
_LIMITER: ConcurrencyLimiter | None = None
# The `(slots, queue_depth)` the live limiter was built from. Both, not just the slot
# count: keying on slots alone meant a changed `admission_queue_depth` was silently
# ignored for the life of the process, so raising it — the fix the `AdmissionTimeout`
# message itself recommends — did nothing unless the slot count happened to change too.
_LIMITER_KEY: tuple[int, int] = (-1, -1)
_LIMITER_LOCK = threading.Lock()


@contextlib.contextmanager
def execution_slot(config) -> Iterator[ExecutionGrant]:
    """Hold one of `execution.max_concurrent_queries` slots for the block.

    The one place a query takes its slot, whichever route then answers it. Re-entrant on a
    thread: work already holding a slot nests inside it rather than taking a second.

    Args:
        config: The active `Config`.

    Yields:
        The `ExecutionGrant` for this query.

    Raises:
        AdmissionTimeout: If the queue is full, or the wait deadline passes.
    """
    limiter = process_limiter(config)
    grant = limiter.acquire(timeout=max(0.0, config.execution.admission_timeout_s))
    try:
        yield grant
    finally:
        limiter.release()


def process_limiter(config) -> ConcurrencyLimiter:
    """The process-wide concurrency limiter, sized from `config.execution`.

    Args:
        config: The active `Config`.

    Returns:
        The shared `ConcurrencyLimiter`.
    """
    global _LIMITER, _LIMITER_KEY

    execution = config.execution
    key = (
        int(getattr(execution, "max_concurrent_queries", 0) or 0),
        int(getattr(execution, "admission_queue_depth", 1000) or 1000),
    )
    if _LIMITER is not None and key == _LIMITER_KEY:
        return _LIMITER
    with _LIMITER_LOCK:
        if _LIMITER is None or key != _LIMITER_KEY:
            # Rebuilding drops the old limiter's in-flight accounting. That is acceptable
            # only because the slot count is deployment configuration, changed at startup
            # — not something a running workload flips. A rebuild under load would
            # briefly over-admit, never deadlock.
            _LIMITER = ConcurrencyLimiter(key[0], queue_depth=key[1])
            _LIMITER_KEY = key
        return _LIMITER


def reset_process_limiter() -> None:
    """Drop the process limiter, so the next call rebuilds it. For tests."""
    global _LIMITER, _LIMITER_KEY
    with _LIMITER_LOCK:
        _LIMITER = None
        _LIMITER_KEY = (-1, -1)
