"""Config-driven fault-tolerance, recovery, and skew policies for the distributed
executor.

These are pure ``active_config()`` → policy/option builders plus the map-stage
resilience helpers (``gather_map_results``, ``map_barrier``, ``draining_workers``). They
hold no Ray lifecycle state, so they import nothing from the rest of the package.

The *classification* they build on lives in `carbonite.resilience.classify`, not here: the
single-node executor and this scheduler have to agree about what a failure means, and a
retry rule that two subsystems each keep their own copy of is a retry rule that behaves
differently depending on which path a failure took to reach it. What stays here is the part
that is genuinely about Ray — which of its own exception types are deaths and which are not.
"""

from __future__ import annotations

import threading
from collections import OrderedDict

from batcher._internal.logging import note_suppressed
from batcher.config import active_config

# Fallback in-flight cap for the map submission window when the live cluster size is
# unreadable (Ray down / test stubs) — bounds a high-fan-out job without a topology read.
_DEFAULT_PENDING_WINDOW = 1024

# `RayError` subclasses that are NOT worker loss and that a retry cannot fix. A recovery
# loop that reads these as a dead worker blames a perfectly healthy host, marks the whole
# fleet dead one retry at a time, and finally reports "no surviving worker" instead of the
# real cause. Deliberately narrow: an `OutOfMemoryError` (Ray's memory monitor killing a
# task under node pressure) stays retryable, because rescheduling it onto a less-loaded
# node genuinely can succeed. Matched by name so a Ray version lacking one — or a test's
# stub `ray.exceptions` — degrades to the old catch-all instead of failing at import.
_FATAL_RAY_ERROR_NAMES = (
    "RuntimeEnvSetupError",  # the worker environment is broken — every retry re-breaks it
    "TaskCancelledError",  # we cancelled it (e.g. a speculation loser); not a death
    "GetTimeoutError",  # a caller-imposed deadline, not a death
)


def is_recoverable_task_failure(exc: BaseException) -> bool:
    """Whether a `RayTaskError` reports lost data rather than a deterministic bug.

    `gather_map_results` can re-raise every `RayTaskError` outright, because a map task
    that fails reports worker loss as a *Ray* error. The combiner tree cannot: a combine
    fetches from its upstreams inside the task, so a genuinely-lost peer surfaces as a
    `RetryableShuffleError` **wrapped in** a `RayTaskError` — indistinguishable, by type
    alone, from a user's UDF raising `ZeroDivisionError`.

    Treating them alike in either direction is a real failure. Retrying everything makes a
    deterministic bug burn the whole recovery budget and then surface as
    `ResourceError("shuffle did not recover...")` with the original traceback gone — a
    resource error for a Python bug. Re-raising everything would abort a query whose only
    problem was a preempted peer, which is exactly what recovery exists to survive.

    So the transport's own classification decides. `RetryableShuffleError` (the Rust
    `FetchFault::Retryable`, i.e. an unreachable peer) and `ResourceError` (a spill file
    that vanished with an ephemeral disk) are recoverable; `FatalShuffleError` and every
    application exception are not. Ray fuses the original type into the raised class, so
    the instance check usually matches directly; `cause` covers the versions where it does
    not.
    """
    from batcher._internal.errors import ResourceError, RetryableShuffleError

    recoverable = (RetryableShuffleError, ResourceError)
    return isinstance(exc, recoverable) or isinstance(getattr(exc, "cause", None), recoverable)


def blame_host_for_reduce_failure(exc: BaseException, host: int | None) -> int | None:
    """The worker to blame for a failed bucket reduce, or re-raise if nothing is to blame.

    A bucket reduce is gathered through `gather_with_backups`, whose `on_failure` hook turns a
    failed slot into a result instead of raising — that is what lets the recovery loop treat a
    preempted host as a recompute rather than a dead query. The hook sees an exception, though,
    and only *some* exceptions mean a host was lost. A reducer fetches from its upstreams
    inside the task, so a genuinely-lost peer arrives as a `RetryableShuffleError`; a schema
    mismatch, a bad cast, or any other deterministic bug arrives as the very same
    `RayTaskError` wrapper.

    Absorbing the second kind is how a bug becomes a fleet outage. Each round blames the host
    that ran it, recomputes, hits the identical error on the next host, and blames that one
    too — until every worker is marked lost and the query fails as
    `shuffle did not recover after 3 attempts (still unreachable: {0, 1, 2, 3})` on a cluster
    where all four workers are healthy, with the real traceback discarded three frames down.
    Five of the twenty-two TPC-H queries failed exactly that way, all of them multi-way joins.

    The taxonomy is `gather_map_results`': a `RayError` that is *not* a `RayTaskError` is the
    death of an actor, a worker, or a node — the loss this whole path exists to survive — while
    a `RayTaskError` carries whatever the task itself raised and has to be classified. The two
    are kept in step deliberately: the map stage and the reduce stage disagreeing about what a
    failure means is how a fleet ends up half-recovering.

    Args:
        exc: The failure that finished off every live copy of the slot.
        host: The worker the last-failed copy ran on, or `None` when it is unknown.

    Returns:
        `host`, unchanged, when the failure means lost data and a recompute can fix it.

    Raises:
        BaseException: `exc` itself, when it is deterministic and a retry would only re-run it.
    """
    if not is_worker_loss(exc):
        raise exc
    return host


def kill_workers(actors, ids, timeout_s: float = 30.0) -> None:
    """Kill workers `ids` for a fault-injection hook, returning only once each is dead.

    `ray.kill` is asynchronous, and treating it as instant made the hooks inject no fault at
    all. Measured on one node: the killed actor's Flight port still accepted connections
    ~30 ms after the call, which is long enough for a reducer launched straight afterwards
    to fetch every bucket from the dying worker. The loss the test asked for never happened,
    nothing was recomputed, and every "the replica served it" / "unreplicated loss
    recomputes" assertion was then decided by that race rather than by the code it names.

    What is awaited is the thing the hooks promise — the worker's published buckets being
    unreachable — so it is read off the worker's shuffle address refusing connections. A
    Ray-level signal is not enough and was tried first: a call on the killed handle raises
    almost at once, while the process and its Flight server are still up, and with that as
    the wait the reducer still read every bucket from the "dead" worker. Bounded by
    `timeout_s` so a hook can never hang a test on a slow teardown.

    Args:
        actors: The worker actor handles, indexed by worker id.
        ids: The worker ids to kill.
        timeout_s: Upper bound on the total wait for every worker's address to close.
    """
    import socket
    import time

    import ray

    ids = list(ids)
    addrs = ray.get([actors[i].addr.remote() for i in ids])  # read while they can answer
    for i in ids:
        ray.kill(actors[i])
    deadline = time.monotonic() + timeout_s
    for addr in addrs:
        host, _, port = str(addr).rpartition("://")[2].rpartition(":")
        while time.monotonic() < deadline:
            try:
                socket.create_connection((host, int(port)), timeout=0.5).close()
            except OSError:  # refused: the Flight server, and every bucket on it, is gone
                break
            time.sleep(0.01)


def is_worker_loss(exc: BaseException) -> bool:
    """Whether a distributed failure lost a host or its data, rather than hit a deterministic bug.

    The one answer to "would re-running this fix it?" for a whole failed stage or query, as
    `gather_map_results` answers it per task: a bucket reduce, a top-N fold, and the staged
    loop's whole-query retry (`api.adaptive.staging`) all ask it, so a UDF that raises is
    never re-run -- with whatever side effects it has -- as though a worker had died.
    """
    if _is_fatal_ray_error(exc):
        return False  # a broken environment, a cancellation, a caller's deadline — not a death
    try:
        from ray.exceptions import RayError, RayTaskError
    except Exception:  # pragma: no cover - ray optional
        return is_recoverable_task_failure(exc)
    if isinstance(exc, RayError) and not isinstance(exc, RayTaskError):
        return True  # actor / worker / node death: exactly what a recompute is for
    return is_recoverable_task_failure(exc)


def _is_fatal_ray_error(exc: BaseException) -> bool:
    """Whether `exc` is a Ray error that a worker-loss retry must NOT absorb."""
    try:
        import ray.exceptions as ray_exc
    except Exception:  # pragma: no cover - ray optional
        return False
    fatal = tuple(
        t for t in (getattr(ray_exc, n, None) for n in _FATAL_RAY_ERROR_NAMES) if t is not None
    )
    return bool(fatal) and isinstance(exc, fatal)


def _is_transient_udf_error(exc: BaseException) -> bool:
    """Whether a `RayTaskError` looks like a retryable resource/remote condition.

    A deterministic UDF bug fails identically on every worker, so retrying it only burns
    the budget and delays the error. A transient one — CUDA OOM under a concurrency spike,
    a throttled model endpoint — usually succeeds on the next attempt, and failing the whole
    job on it throws away hours of completed inference.

    The classification itself lives in `carbonite.resilience.classify`, which is the one
    taxonomy the single-node executor and this scheduler share, because a retry rule that
    two subsystems disagree about is a retry rule that behaves differently depending on which
    path a failure took to reach it. The classifier also answers the question this predicate
    structurally cannot: *where* the retry should land. See `must_move`.
    """
    from batcher.carbonite.resilience import is_retryable

    return is_retryable(exc)


def runs_elsewhere(exc: BaseException) -> bool:
    """Whether work that failed with `exc` could succeed if it were run again elsewhere.

    Ray raises a task's own error as a `RayError`, the same family as a dead actor, so a caller
    with a second way to run the work must ask before it takes the first way to be broken.

    Args:
        exc: The failure.

    Returns:
        True for a lost worker or a passing condition; False for a failure it would repeat.
    """
    return is_worker_loss(exc) or _is_transient_udf_error(exc)


def check_results_trusted(exc: BaseException) -> None:
    """Raise instead of retrying when a failure means data already computed is wrong.

    Almost every failure loses work, and losing work is what a retry is for. A handful do
    something else: an uncontained ECC fault, a double-bit ECC error, a device that kept
    running and answered incorrectly. Those do not lose a result, they *replace* it with a
    wrong one, and the tasks that already completed on that device are as suspect as the one
    that failed.

    Retrying past one of those produces a job that finishes successfully and writes out
    corruption, which is strictly worse than the crash it avoided — and, because nothing in
    the output says otherwise, it is discovered downstream by whoever trusted the numbers.
    So this is the one failure class the recovery loop refuses to absorb.

    Governed by `fault_tolerance.fail_on_untrusted_results`, which a deployment can turn off
    where the workload is itself tolerant (a resumable job that re-derives everything, a
    checksum downstream). It is not a performance knob and is on by default.

    Args:
        exc: The failure about to be retried.

    Raises:
        ExecutionError: When the failure indicates the device returned corrupted data.
    """
    from batcher.carbonite.resilience import results_untrusted

    if not active_config().fault_tolerance.fail_on_untrusted_results:
        return
    if not results_untrusted(exc):
        return
    from batcher._internal.errors import ExecutionError

    raise ExecutionError(
        "an accelerator reported a fault that corrupts data already computed on it, so this "
        "run is not being retried past it: results produced on that device cannot be trusted. "
        "Reset or replace the device and re-run. Set "
        "fault_tolerance.fail_on_untrusted_results=False to retry anyway."
    ) from exc


# The budget each running query draws its retries from, keyed by the query's shuffle plan id.
# Bounded rather than freed at query end, because the scope that ends a query lives in
# `dist.fleet.plan_id` and this module is a leaf: a few dozen live queries is far past any
# real driver, and evicting the oldest only ever hands a query a fresh budget, which is what
# every barrier got before budgets were shared at all.
_QUERY_BUDGETS: OrderedDict[int, object] = OrderedDict()
_QUERY_BUDGETS_MAX = 64
_QUERY_BUDGETS_LOCK = threading.Lock()


def retry_budget():
    """The job-wide retry budget: one per distributed query, built from the active config.

    Per-task retry limits do not bound a job: `task_max_retries=2` over a hundred thousand
    partitions authorizes two hundred thousand retries, and a fleet broken in a way no probe
    catches will use every one of them. What an operator then sees is hours at a fraction of
    the rate followed by whatever error happened to be last, long after the first one said
    exactly what was wrong.

    One per *query*, not per call. Building a fresh budget per call gave every barrier its own
    floor, so a query with K map and write barriers on a flapping fleet got K times the
    retries the budget promises, and "fail on the first clear error" was multiplied by the
    stage count. Inside a query's shuffle scope every caller now draws on the same budget
    (each barrier still adds its own partitions to the attempts it is sized against);
    outside one there is no query to share with, and the budget is fresh.

    Returns:
        A `RetryBudget` sized from `fault_tolerance.retry_budget_*`.
    """
    from batcher.carbonite.resilience import RetryBudget
    from batcher.dist.fleet.plan_id import query_plan_id

    ft = active_config().fault_tolerance

    def build() -> RetryBudget:
        return RetryBudget(
            fraction=ft.retry_budget_fraction, floor=ft.retry_budget_floor, label="map"
        )

    plan_id = query_plan_id()
    if plan_id is None:
        return build()
    with _QUERY_BUDGETS_LOCK:
        budget = _QUERY_BUDGETS.get(plan_id)
        if budget is None:
            budget = _QUERY_BUDGETS[plan_id] = build()
            while len(_QUERY_BUDGETS) > _QUERY_BUDGETS_MAX:
                _QUERY_BUDGETS.popitem(last=False)
        return budget


def node_ledger():
    """The process-wide ledger of which workers have been failing, or `None` when disabled.

    Returns:
        The shared `FaultLedger`, or `None` when `fault_tolerance.quarantine.enabled` is off —
        in which case every caller keeps the placement behavior it had before the ledger
        existed, rather than consulting a ledger that records nothing.
    """
    if not active_config().fault_tolerance.quarantine.enabled:
        return None
    from batcher.carbonite.resilience import default_ledger

    return default_ledger("worker")


def speculation_policy():
    """Build the straggler-speculation policy from the active config.

    `max_backups` defaults to 1 (`DistributedConfig.speculation_max_backups`), so one
    straggler per barrier gets a duplicate. Setting it to 0 turns speculation off and makes
    the barrier a plain `ray.get`. Either way distributed *results* are unchanged: a backup
    is a duplicate of a deterministic task and the barrier keeps whichever copy finishes
    first.

    The straggler *factor* (how many multiples of the median task time before a backup fires) is
    tuned from the measured task-time spread of prior shuffle stages (`_learned_straggler_factor`):
    a stage whose tasks finish uniformly gets a higher factor (rarely back up), a heavy-tailed one
    a lower factor (back up sooner). A cold store keeps the config default. Speculation only
    duplicates a slow task and keeps whichever copy finishes first, so the result is unchanged
    regardless of the factor.
    """
    from batcher.carbonite.resilience import SpeculationPolicy

    d = active_config().distributed
    return SpeculationPolicy(
        straggler_factor=_learned_straggler_factor(d.speculation_straggler_factor),
        min_finished_frac=d.speculation_min_finished_frac,
        max_backups=d.speculation_max_backups,
    )


def _learned_straggler_factor(default: float) -> float:
    """The learned straggler factor from measured shuffle-family task-time variance, else
    `default`. Best-effort read of the process-wide MetadataHub; any failure returns `default`."""
    try:
        from batcher.core import default_hub
        from batcher.dist.adaptive_sizing import learned_straggler_factor

        for family in ("aggregate", "hash_join", "sort", "window"):
            learned = learned_straggler_factor(default_hub(), family)
            if learned is not None:
                return learned
    except Exception as exc:  # pragma: no cover - learning is best-effort
        note_suppressed("dist", "read learned straggler factor", exc)
    return default


def skew_join_salt() -> tuple[int, float]:
    """Return ``(salt_buckets, hot_fraction)`` for skew-aware join salting.

    ``salt_buckets == 0`` (default) means salting is off → the shuffle join is the
    plain co-partition, so single-node==distributed is bit-identical.
    """
    d = active_config().distributed
    return int(d.skew_join_salt), float(d.skew_join_fraction)


def runtime_bloom_join() -> bool | str:
    """The runtime bloom-filter join policy: ``True``/``False``/``"auto"``.

    When engaged, a shuffle join prunes the probe side by a bloom built over the build
    side's keys before shuffling. Always correct; a network-volume optimization for
    selective joins. ``"auto"`` (the default) defers the per-join decision to a
    cardinality estimate (see `partition_io.key_bloom.expected_build_keys`); ``True``/
    ``False`` force it on/off (see `DistributedConfig.runtime_bloom_join`)."""
    return active_config().distributed.runtime_bloom_join


def recovery_policy():
    """Build the shuffle recompute-on-worker-loss recovery policy from the config.

    Bounds the recompute→retry rounds and the exponential backoff between them, so a
    larger cluster's failure rate is tunable rather than a hardcoded 3 attempts.
    """
    from batcher.carbonite.resilience import RecoveryPolicy

    d = active_config().distributed
    return RecoveryPolicy(
        max_attempts=d.recovery_max_attempts,
        backoff_base_s=d.recovery_backoff_base_s,
    )


def transient_exception_allowlist() -> list[type[BaseException]]:
    """The application exception types Ray may retry on its own, narrowest first.

    Ray's `retry_exceptions` takes an **allowlist of classes**, not just a boolean, and the
    difference matters here. `True` means *every* application exception is retried, so a
    deterministic UDF bug — a `KeyError`, a bad cast — runs `max_retries + 1` times across
    the fleet before anything in Batcher sees it. That is exactly the failure this engine's
    own recovery loop is built to avoid, described in `classify`'s docstring as "a
    deterministic bug retried across the fleet, burning the recovery budget and surfacing
    minutes later as a resource error with the real traceback gone".

    So the allowlist is the *retryable* half of `classify._BY_TYPE`, restricted to what Ray
    can match: a class, by `isinstance`. `ConnectionError` is listed rather than its four
    subclasses because matching is by instance, and the worker-death categories are absent
    because those are `RayError`s that `max_retries` already covers without this option.

    `ResourceError` is deliberately **not** here, and the omission is worth stating because
    the barrier's *other* predicate disagrees: `is_recoverable_task_failure` calls it
    recoverable, for the narrow case of a spill file that went with an ephemeral disk, while
    `classify` puts it in `application` — not retryable. Both are defensible in their own
    context and Ray's match is by class, with no context at all: `ResourceError` is also what
    "shuffle did not recover after N attempts" raises, and retrying *that* underneath the loop
    that just gave up is the retry storm this whole file exists to prevent. Where the two
    predicates disagree, the shared taxonomy wins, which is what
    `test_the_allowlist_agrees_with_the_shared_failure_taxonomy` pins.

    **Narrowing this can never lose a retry.** Anything Ray declines still arrives at
    `gather_map_results`, which applies the full classifier (`_is_transient_udf_error`, which
    reads messages and cause chains, not just types) and retries there. What it removes is
    Ray silently retrying a deterministic bug underneath the layer that would have surfaced
    it immediately.

    This completes a deferral the config comment for `retry_on_transient` states outright —
    "gated to transport-classified transient errors once that classification lands" — which
    it now has.

    Returns:
        Exception classes for `.options(retry_exceptions=...)`. Never empty: the builtins are
        always importable, so the caller's empty-list fallback is unreachable in practice.
    """
    allow: list[type[BaseException]] = [
        MemoryError,  # host and device OOM, including what a UDF raises directly
        TimeoutError,
        ConnectionError,  # base of Reset / Refused / Aborted / BrokenPipe
    ]
    try:
        from ray.exceptions import OutOfMemoryError

        allow.append(OutOfMemoryError)  # Ray's memory monitor killing a task under pressure
    except Exception as exc:  # pragma: no cover - a Ray without the type keeps the builtins
        note_suppressed("dist", "add Ray's OOM type to the retry allowlist", exc)
    try:
        from batcher._internal.errors import RetryableShuffleError

        allow.append(RetryableShuffleError)  # the transport's own word for a lost peer
    except Exception as exc:  # pragma: no cover
        note_suppressed("dist", "add the engine's retryable types to the allowlist", exc)
    return allow


def fault_options() -> dict:
    """Ray task fault-tolerance kwargs from config — the first line of defense.

    `max_retries` reruns a failed shuffle task (deterministic, recomputed from a
    durable source, so a rerun is safe) so a transient node/connection failure
    self-heals before the heavier app-level recompute loop engages. With
    `retry_on_transient`, retries also cover application exceptions, not just worker
    death — but only the ones `transient_exception_allowlist` names, so a deterministic
    failure surfaces on its first attempt instead of after `max_retries` reruns.
    """
    d = active_config().distributed
    opts: dict = {"max_retries": int(d.task_max_retries)}
    if d.retry_on_transient:
        allow = transient_exception_allowlist()
        opts["retry_exceptions"] = allow or True
    return opts


def task_event_options(n_tasks: int) -> dict:
    """`{"enable_task_events": False}` for a stage too wide for per-task reporting, else `{}`.

    Ray emits a running and a finished event per task to the GCS, which is what makes a task
    visible to `ray list tasks`, the Dashboard, and the State API. At ordinary fan-out that is
    worth its cost. At the fan-out this engine reaches it is not: a hundred-thousand-partition
    stage puts a hundred thousand events onto a control plane shared by every driver in the
    fleet, to fill a table nobody can read at that size.

    Purely an observability trade — the tasks run identically either way — so it is gated on
    `distributed.task_events` and engages by default only above
    `distributed.task_events_fanout_cap`, where the table has already stopped being useful.
    Batcher's own progress reporting is unaffected: `observe/` reads the engine's event bus,
    not Ray's.

    Args:
        n_tasks: How many tasks this stage will submit.

    Returns:
        A `.options(...)` fragment, empty when the events should stay on.
    """
    dc = active_config().distributed
    if dc.task_events == "always":
        return {}
    if dc.task_events == "never" or n_tasks > dc.task_events_fanout_cap:
        return {"enable_task_events": False}
    return {}


def actor_fault_options() -> dict:
    """Ray actor fault-tolerance kwargs from config for compute actors (the map /
    inference pool): respawn a crashed actor (`max_restarts`) and rerun its in-flight
    call on the respawned actor (`max_task_retries`).

    Not applied to the Flight shuffle-server actors — their loss is recovered by the
    lineage recompute loop, and letting Ray restart them out from under it would race
    that recovery.

    **`max_task_retries > 0` is safe here specifically because Batcher does not use Ray's
    `ActorPool`.** The field guidance is emphatic that the two must not be combined — a retry
    loses the actor's `client_address_` inside `ActorPool` and the driver then waits forever
    (`../optimization-guides`, `foundations/core/tasks-and-actors.md`) — and its prescribed
    alternative is "handle retries at the application level", which is what
    `map._drive_actor_pool` and `policies._barrier` are. `ActorPool` appears nowhere in this
    codebase except in the comments naming what those two replaced. Anyone reconsidering that
    replacement has to move this option back to `0` in the same change.
    """
    d = active_config().distributed
    return {
        "max_restarts": int(d.actor_max_restarts),
        "max_task_retries": int(d.actor_max_task_retries),
    }
