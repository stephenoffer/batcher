"""Distributed `map_batches` (batch inference) — the Ray Data competitor path.

A linear scan / filter / project / map_batches chain is embarrassingly parallel:
each worker reads its partition (a split-manifest it reads directly from storage, or
a shipped batch list) and runs the full chain (preprocessing + model UDF) locally —
no shared filesystem required, so it runs unchanged on a real multi-node cluster.

Two scheduling shapes:

* **Stateless tasks** (default): one Ray task per partition, optionally reserving
  GPUs (`num_gpus`). Best when the UDF holds no expensive state.
* **Stateful actor pool**: when the pipeline asks for `concurrency` actors or uses
  a class (factory) UDF, a fixed pool of long-lived actors each build the model
  *once* and stream partitions through it — the GPU-inference pattern (load the
  model once, reuse across many batches), with `num_gpus` reserved per actor. This
  is the heterogeneous CPU+GPU pipeline Ray Data specializes in.
"""

from __future__ import annotations

import atexit
import contextlib
import contextvars
import functools
import heapq
import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import pyarrow as pa

from batcher._internal.hardware import INFERENCE_INFLIGHT_DEPTH_MAX, available_cpu_count
from batcher._internal.logging import get_logger, log_kv, note_suppressed
from batcher._internal.native import engine
from batcher.config.env import env_float, env_int
from batcher.dist.executors.partition_io import (
    descriptor_rows,
    partition_descriptors,
    source_pushdown,
)
from batcher.dist.executors.plan_analysis import _relabel_single_source
from batcher.dist.executors.ray_runtime import (
    _ensure_ray,
    cluster_topology,
    create_worker_placement,
    current_envelope,
    engine_config_json,
    fleet_task_headroom,
    placement_actor_options,
    release_placement,
)
from batcher.dist.executors.ray_runtime.task_cost import (
    ProcessCost,
    TaskCosts,
    billed,
    collect_actor_costs,
)
from batcher.dist.fleet.endpoint import FlightEndpoint
from batcher.dist.reduction.drift import DriftingFold, partial_of_mapped
from batcher.io.source import Source
from batcher.metadata.udf_stats import udf_cost_key
from batcher.plan.ir_specs import agg_spec_json
from batcher.plan.logical import LogicalPlan, MapBatches, preserves_source_row_count
from batcher.plan.visitor import scanned_source_ids

# Smallest CPU share a task may request: a tiny partition gets a fraction of a core so
# Ray packs many such tasks per core (high parallelism over many small files) instead of
# each reserving a whole core. 1/8 core by default. Env-overridable.
_MIN_TASK_CPU = env_float("BATCHER_MIN_TASK_CPU", 0.125, floor=0.01)
# How much heavier a per-batch UDF / inference stage is per row than a plain scan/filter.
# A `map_batches` partition gets this many times the CPU a same-sized scan would — the
# plan-level compute-skew factor (data skew is handled per-partition by `descriptor_rows`).
#
# **The CPU a partition reserves, and nothing else.** It was also multiplied into the
# *partition count*, which made every task four times smaller for no gain — a task's
# intra-task `num_workers` is derived from this same share, so the wider task runs the UDF
# just as many ways, and it does so with a quarter of the per-task overhead. Measured 1.4-2.0x
# slower the other way; see `_adaptive_partition_count`. Keep it out of the count.
_MAP_COMPUTE_WEIGHT = env_float("BATCHER_MAP_COMPUTE_WEIGHT", 4.0, floor=1.0)
# Hard ceiling on the per-actor submit-ahead depth (partitions an inference actor keeps in
# flight). Single source in the neutral `_internal.hardware`, shared with the ML autobatcher
# — `dist` cannot import `ml`, so the constant lives below both rather than being pasted twice.
_MAP_INFLIGHT_MAX = INFERENCE_INFLIGHT_DEPTH_MAX
# Bound on the pool-wide liveness probe. Unchanged in value from the old per-actor
# `ray.get(timeout=10)`, but now paid ONCE for the whole pool rather than per actor (see
# `_healthy_actors`), so a 200-actor pool costs 10s of worst-case probing, not 2000s.
_POOL_PROBE_TIMEOUT_S = 10.0
# Bound on the cold-start VRAM probe, which is a *sizing* question and not a correctness one.
#
# `_cold_start_density` asks the first actor how much VRAM its loaded model took, so a second
# actor can be packed onto a device that has room. That answer cannot arrive until the actor
# is constructed, and an actor is constructed only once the cluster hands it a device — so on
# a busy fleet the probe waits for capacity, not for a measurement.
#
# So the wait is bounded. Measured unbounded (a bare `ray.get`) on a 6-GPU cluster, a
# `read.parquet(...).map_batches(cls, num_gpus=1).collect(distributed=True)` over four shards:
# **251.5s of a 267.6s query** was this single call, with the actor pool itself doing the work
# in 3.8s. The pool's own liveness probe 40 lines below is bounded for exactly this reason,
# and its docstring says why: a probe that blocks "before any work started" is the worst place
# to spend a timeout.
#
# Generous rather than tight, because a legitimate answer here waits on a real model load
# (ResNet-50-class weights to device), and falling back on a slow-but-working load would
# switch the packing off for every pipeline with a large model. Past it, `_cold_start_density`
# returns its documented fallback of 1 — the unpacked configuration — and the measured loop
# (`recommend_num_gpus`) packs the device on the next run from a real reading.
_COLD_START_VRAM_PROBE_TIMEOUT_S = 45.0

_log = get_logger("dist")

__all__ = ["release_inference_pools", "resident_inference_pools", "stream_distributed_map"]

# A query-lifetime registry of inference actor pools, keyed by pipeline signature, so a
# `map_batches`/inference pipeline's model loads ONCE per query and is reused across
# stages (and repeated terminal calls) instead of rebuilt every distributed-map call —
# the GPU-saturation win (a cold model reload between stages starves the GPU). `None`
# (the default, outside a `resident_inference_pools()` scope) keeps the per-call pool
# with its autoscaling + preemption recovery, so the default path is unchanged.
_INFERENCE_POOLS: contextvars.ContextVar[dict[tuple, list] | None] = contextvars.ContextVar(
    "batcher_inference_pools", default=None
)

# A SESSION-lifetime registry (module-global, not scoped) of warm inference pools, used
# when `distributed.warm_inference_pools` is on and no `resident_inference_pools()` scope is
# active. Keyed by pipeline signature so the same model loads once per session and is reused
# across every `collect()` — the long-lived-actor win (Ray Data respawns the pool per
# execution, paying the ~20x-first-batch cold start each time). Torn down at process exit or
# by `release_inference_pools()`; a pool whose actors died is rebuilt on next use.
_SESSION_POOLS: dict[tuple, list] = {}

# The session-warm pool for a CPU `map_batches -> aggregate` stage (`_agg_actor_pool`),
# deliberately NOT `_SESSION_POOLS`, and deliberately holding **at most one pipeline**.
#
# Two different models are legitimately resident at once — that is the whole point of the
# inference registry, and each pool holds the devices its own model needs. A CPU aggregate
# pool is the opposite case: it holds general-purpose cores that every other stage also
# wants, and it earns them only from the scan cache of the pipeline that filled it. Left to
# accumulate they starve the cluster rather than sharing it. Measured: three pipelines in one
# session put 960 of 1024 cores under reservation and the third stalled at the barrier with
# `0/256 tasks finished` — the hang `_pool_key` warns about, reached by a different road.
# So a second pipeline evicts the first, and a session that alternates pays a rebuild instead
# of deadlocking.
_AGG_POOLS: dict[tuple, list] = {}

# The intra-actor width `_AGG_POOLS`' live pool was built with. An actor fixes its width in
# `__init__`, so a fleet that grew or shrank leaves a pool running the old one; recording it is
# what lets `_agg_actor_pool` notice and rebuild rather than silently keep the stale shape.
_AGG_POOL_WIDTH: list[int] = []

# Pins the `fn` objects whose `id()` a live pool's key was built from. Without this the key
# is a bare address: once a pipeline's model callable is freed (its `Dataset` went out of
# scope while the warm pool outlived it), CPython may hand that same address to a *different*
# model, whose pipeline then matches the old key and silently runs inference on the wrong
# model. `kyber.plan_cache` pins its source objects for exactly this reason. Keyed by the
# same signature as the registries, and dropped in step with them.
_POOL_KEEPALIVE: dict[tuple, tuple] = {}


# Holds the pending idle-release timer for `_AGG_POOLS` (a list rather than a `global`, like
# `_AGG_POOL_WIDTH` above). Single-tenancy stopped the pools *accumulating*; it did not stop
# the one tenant holding the cluster. Measured on the 65-node fleet: after a `udf` query
# returned, `ray status` reported **960 of 1,024 CPU in use** for as long as the driver
# process lived -- 64 actors at 16 CPU each -- and a Ray Data run started next in the same
# process finished its 600,037,902-row map in seconds and then sat at `0/1` on a final
# aggregate it could not schedule. The cores are earned by the scan cache of the query that
# filled them, and a query that is not coming keeps earning nothing.
#
# So the pool takes the discipline the shuffle's session fleet already has
# (`dist.fleet._arm_idle_release`), including its knob: `distributed.session_fleet_idle_s`,
# 30 s. Back-to-back queries never see it -- the timer is cancelled the moment a stage asks
# for the pool -- and a session that walks away gets its cluster back without knowing
# `release_inference_pools` exists.
#
# **CPU pools only.** A GPU/model pool in `_SESSION_POOLS` is the case where residency is
# worth the hold: reloading a model costs minutes, and it holds devices whose only other
# user is another model. This one holds general-purpose cores and reloads a file cache.
_AGG_IDLE_TIMER: list = []
# Outstanding uses of `_AGG_POOLS`, for the same reason `dist.fleet` counts leases: "idle"
# has to mean *no stage is running on the pool*, not *N seconds since one started*. Without
# it a query longer than the idle window would have its own actors killed underneath it.
_AGG_IN_USE: list[int] = []


def _cancel_agg_idle_release() -> None:
    """Stop any pending release: the pool is in use, so it is not idle."""
    while _AGG_IDLE_TIMER:
        with contextlib.suppress(Exception):
            _AGG_IDLE_TIMER.pop().cancel()


def _release_agg_pool_if_idle() -> None:
    """The timer's callback. Declines while a stage holds the pool; that stage re-arms."""
    if not _AGG_IN_USE:
        _shutdown_pools(_AGG_POOLS)


def _arm_agg_idle_release() -> None:
    """(Re)start the timer that returns the warm CPU map pool's cores once it goes idle."""
    import threading

    from batcher.config import active_config

    _cancel_agg_idle_release()
    if not _AGG_POOLS:
        return
    idle_s = float(active_config().distributed.session_fleet_idle_s)
    if idle_s <= 0:
        return
    timer = threading.Timer(idle_s, _release_agg_pool_if_idle)
    timer.daemon = True
    timer.start()
    _AGG_IDLE_TIMER.append(timer)


@contextlib.contextmanager
def _agg_pool_in_use():
    """Hold the warm CPU pool for the length of a stage, then start its idle clock."""
    _cancel_agg_idle_release()
    _AGG_IN_USE.append(1)
    try:
        yield
    finally:
        _AGG_IN_USE.pop()
        _arm_agg_idle_release()


# The same discipline for the SESSION-warm *inference* pools, and for a sharper reason: those
# actors hold **devices**. A core that is reserved and idle slows a co-tenant down; a device
# that is reserved and idle stops one dead, because there is no oversubscription to fall back
# on and no second GPU to borrow. Measured with a Batcher arm and a Ray Data arm in one
# benchmark process on eight T4s: Batcher's pool finished its query, kept all eight devices for
# the life of the driver, and Ray Data's eight-actor pool then sat `pending` forever. Neither
# engine reported anything; the second one simply never ran.
#
# The window is its own knob (`distributed.warm_inference_idle_s`) rather than the fleet's,
# because what is rebuilt is not comparable — an actor respawn is ~1-2 s where a model load is
# 5-120 s — so sizing this at `session_fleet_idle_s` would discard exactly the win the warm
# pool exists for. Zero restores whole-session residency.
_INFER_IDLE_TIMER: list = []
# Outstanding uses of the warm inference registry: "idle" must mean *no stage is running on
# the pool*, not *N seconds since one started*, or a query longer than the window would have
# its own actors killed underneath it.
_INFER_IN_USE: list[int] = []


def _cancel_inference_idle_release() -> None:
    """Stop any pending release: the pool is in use, so it is not idle."""
    while _INFER_IDLE_TIMER:
        with contextlib.suppress(Exception):
            _INFER_IDLE_TIMER.pop().cancel()


def _release_inference_pools_if_idle() -> None:
    """The timer's callback. Declines while a stage holds the pool; that stage re-arms."""
    if not _INFER_IN_USE:
        _shutdown_pools(_SESSION_POOLS)


def _arm_inference_idle_release() -> None:
    """(Re)start the timer that returns an idle warm inference pool's devices."""
    import threading

    from batcher.config import active_config

    _cancel_inference_idle_release()
    if not _SESSION_POOLS:
        return
    idle_s = float(active_config().distributed.warm_inference_idle_s)
    if idle_s <= 0:
        return
    timer = threading.Timer(idle_s, _release_inference_pools_if_idle)
    timer.daemon = True
    timer.start()
    _INFER_IDLE_TIMER.append(timer)


@contextlib.contextmanager
def _inference_pool_in_use():
    """Hold the warm inference pool for the length of a stage, then start its idle clock."""
    _cancel_inference_idle_release()
    _INFER_IN_USE.append(1)
    try:
        yield
    finally:
        _INFER_IN_USE.pop()
        _arm_inference_idle_release()


def release_foreign_agg_pools(plan0, needed_cpus: float) -> bool:
    """Kill warm CPU pools belonging to *other* pipelines when this one cannot place.

    The warm map/aggregate pool keeps a pipeline's actors alive for
    `distributed.session_fleet_idle_s` so a back-to-back query reuses their scan cache, and a
    timer returns the cores when the session goes quiet. That is right for a pipeline running
    again; it is wrong for a **different** pipeline that needs those cores now, and the failure
    it produced is a self-deadlock rather than a slowdown.

    The shape, measured on six 8-core nodes. An ordinary CPU query returns and leaves its pool
    holding **42 of 48 cores**. The next query — a different pipeline — enters this route,
    takes the in-use lease, and tries to build its own pool and submit its map tasks at
    **6.144 CPU each against 6.0 free**. Not one can be placed. And the lease it is holding is
    exactly what stops the stale pool being reclaimed, so the query waits on cores that only it
    could release: `0/6 tasks finished`, indefinitely, with every GPU idle. A pipeline that
    reads with the CPU engine and then infers hit this every time.

    Keyed on the pipeline signature, so a pool this plan would actually reuse is never touched
    — the lease still protects the current pipeline's own pool, which is what it is for. What a
    foreign pool loses is a scan cache its next run rebuilds.

    Gated on the cluster genuinely being short, so a query that fits alongside a warm pool
    leaves it warm and the optimization survives for the case it was written for.

    Args:
        plan0: The pipeline about to acquire a pool; its own pools are kept.
        needed_cpus: What this stage needs free before it can place.

    Returns:
        True when a pool was killed, so the caller can note that it made room.
    """
    if not _AGG_POOLS or _AGG_IN_USE:  # another thread's stage is running on them
        return False
    sig = _pipeline_signature(plan0)
    foreign = [k for k in _AGG_POOLS if k[0] != sig]
    if not foreign:
        return False
    try:
        import ray

        if float(ray.available_resources().get("CPU", 0.0)) >= float(needed_cpus):
            return False
    except Exception as exc:  # a scheduling courtesy, never a failure
        note_suppressed("dist", "read free CPU before releasing a foreign pool", exc)
        return False
    _kill_pool_keys(foreign, _AGG_POOLS)
    log_kv(
        get_logger("dist"),
        logging.INFO,
        "released another pipeline's idle CPU map pool to place this stage",
        reason="its cores were held for a scan cache this pipeline cannot use",
        needed_cpus=needed_cpus,
        pools=len(foreign),
    )
    return True


def release_inference_pools() -> None:
    """Tear down every session-warm actor pool and free the GPUs and cores they hold.

    Warm pools (``distributed.warm_inference_pools``, on by default) keep a model's actors
    alive across ``collect()`` calls so it loads once per session, and keep a CPU
    ``map_batches`` + aggregate stage's workers alive so their scan cache survives the query.
    Call this to release those resources before other work, or when done; it also runs
    automatically at process exit. A no-op when no pools are warm. The next `collect()`
    rebuilds the pool it needs (paying the one-time load again)."""
    _cancel_agg_idle_release()
    _cancel_inference_idle_release()
    _shutdown_pools(_SESSION_POOLS)
    _shutdown_pools(_AGG_POOLS)


# Free any session-warm GPU actors at process exit so a finished batch job never leaves GPUs
# held on the cluster (best-effort — Ray may already be shutting down).
atexit.register(release_inference_pools)


@contextlib.contextmanager
def resident_inference_pools():
    """Keep inference actor pools resident for the duration of the block.

    A `map_batches` pipeline run more than once inside the block (across adaptive stages
    or repeated terminals) reuses the same model-loaded actors instead of rebuilding the
    model each time — so the GPU stays fed. All pools are torn down on exit. An idle pool that
    holds cores goes earlier if another stage in the block cannot be placed without them.
    """
    token = _INFERENCE_POOLS.set({})
    try:
        yield
    finally:
        registry = _INFERENCE_POOLS.get() or {}
        _shutdown_pools(registry)
        _INFERENCE_POOLS.reset(token)


def _shutdown_pools(registry: dict[tuple, list]) -> None:
    # An empty registry never touched Ray, and this runs at exit for every process that
    # imported the module: importing `ray` first printed a traceback on installs without it.
    if not registry:
        return
    for actors in registry.values():
        _release_and_kill(actors)
    _unpin_pool_keys(registry)
    registry.clear()


#: How long a pool shutdown waits for its actors' `release()` before killing them anyway. A
#: model's `close()` frees a GPU allocation or an HTTP session; one that hangs must not wedge
#: the driver, so the wait is bounded and the kill follows regardless.
_RELEASE_TIMEOUT_S = 10.0


def _release_and_kill(actors: list) -> None:
    """Give each `_MapActor` the chance to `close()` its models, then kill it.

    `ray.kill` ends the process without running anything in it, so a class UDF's `close()`
    -- which the local paths always call -- never ran on a cluster, though the user guide
    says Batcher calls it. Asking first (`_MapActor.release`) and killing second keeps the
    kill as the guarantee and makes the teardown the normal case. Best-effort throughout:
    a dead actor or a failing release must not fail the query whose rows are already made.
    """
    if not actors:
        return
    import ray

    refs = []
    for actor in actors:
        with contextlib.suppress(Exception):
            refs.append(actor.release.remote())
    if refs:
        with contextlib.suppress(Exception):
            ray.wait(refs, num_returns=len(refs), timeout=_RELEASE_TIMEOUT_S)
    for actor in actors:
        with contextlib.suppress(Exception):
            ray.kill(actor)


def _pipeline_functions(plan0: LogicalPlan) -> tuple:
    """`plan0`'s `map_batches` callables, outermost first (a class factory is one object)."""
    fns: list[object] = []
    node: LogicalPlan | None = plan0
    while node is not None:
        if isinstance(node, MapBatches):
            fns.append(node.fn)
        node = getattr(node, "input", None)
    return tuple(fns)


def _pipeline_signature(plan0: LogicalPlan) -> tuple:
    """A reuse key for `plan0`'s inference pool: the identities of its `map_batches`
    functions (a class factory is one stable object), so the same model maps to the same
    resident pool and a different model gets its own.

    The key is only as stable as those addresses, so whoever stores a pool under it must
    also pin the callables in `_POOL_KEEPALIVE` — see `_pin_pool_key`."""
    return tuple(id(fn) for fn in _pipeline_functions(plan0))


def _pin_pool_key(sig: tuple, plan0: LogicalPlan) -> None:
    """Hold `plan0`'s callables alive for as long as a pool is cached under `sig`."""
    _POOL_KEEPALIVE[sig] = _pipeline_functions(plan0)


def _unpin_pool_keys(sigs) -> None:
    """Release the callables pinned for `sigs` (their pools are gone)."""
    for sig in list(sigs):
        _POOL_KEEPALIVE.pop(sig, None)


def _new_map_actor(plan0: LogicalPlan, opts: dict, cpu_workers: int | None = None):
    """Spawn one model-loaded `_MapActor` (the single actor-creation point, so residency
    reuse and tests can account for every build).

    `cpu_workers` overrides the actor's intra-actor width; `None` keeps
    `_INFERENCE_CPU_WORKERS`, which is what every inference caller wants."""
    cls = _MapActor.options(**opts) if opts else _MapActor
    return cls.remote(plan0, None, cpu_workers)


def _pool_key(plan0: LogicalPlan, opts: dict) -> tuple:
    """The registry key for a resident pool: its pipeline **and its resource request**.

    Keying on the pipeline alone makes two actors interchangeable when they are not. The
    adaptive loop re-sizes `num_gpus` between runs, and a pool keyed only by UDF identity
    then *grows* to the new replica count instead of being replaced — so four whole-GPU
    actors from the previous run stay alive holding every device while the eight half-GPU
    actors that replaced them wait for a GPU that will never come free. The query does not
    fail; it hangs, with the cluster fully reserved and nothing running.

    The request is the actor's whole grant (`_actor_grant`), not only the stage `opts`: a
    CPU pool's `opts` is empty and its cores come from the class-level wrap. Keyed on `opts`
    alone, `collect(distributed=True, num_workers=4)` left four 12-CPU actors holding all
    48 cores and a following default-width run grew the same pool by 42 one-CPU actors that
    could never place — the same hang, on cores instead of devices.

    Except the class-level `num_cpus` and `memory`: the envelope sizes those from the capacity
    that is free *now*, and a resident or warm pool is itself what holds that capacity, so
    the second run of a pipeline is sized smaller than the first (measured: 12 CPUs then 6)
    and never found its own pool -- `_evict_stale_configurations` killed it and the model was
    rebuilt, which is the one thing `resident_inference_pools()` exists to prevent. What they
    guarded against is growth that cannot place, and `_room_for_actors` now clamps that
    directly. A `num_cpus` or `memory` the stage asked for explicitly stays in the key.
    """
    explicit = opts or {}
    resources = tuple(
        sorted(
            (k, repr(v))
            for k, v in _actor_grant(opts).items()
            if k in explicit or k not in _ENVELOPE_SIZED
        )
    )
    return (_pipeline_signature(plan0), resources)


#: Grant keys the scheduling envelope derives from the cluster's *free* capacity at the
#: moment a stage starts, so they drift between runs of one pipeline (see `_pool_key`).
_ENVELOPE_SIZED = frozenset({"num_cpus", "memory"})


#: The `ray.remote`/`.options` kwargs that reserve something on the cluster.
_GRANT_KEYS = ("num_cpus", "num_gpus", "memory", "resources", "accelerator_type")


def _actor_grant(opts: dict) -> dict:
    """What one `_MapActor` spawned with `opts` reserves: `_ensure_ray`'s class-level wrap
    (`task_options` of the envelope in force) overlaid by `opts`, as `.options` overlays it."""
    from batcher.dist.executors.ray_runtime import current_envelope, task_options

    merged = {**task_options(current_envelope()), **(opts or {})}
    return {k: merged[k] for k in _GRANT_KEYS if k in merged}


def _kill_pool_keys(keys: list[tuple], registry: dict) -> None:
    """Kill and forget every pool `registry` holds under `keys` — the one eviction path.

    Three call sites want this loop with three different predicates (a stale resource
    request, a whole pipeline, every *other* tenant), and the difference between them is the
    key list, never the teardown. The copy that had drifted omitted `_unpin_pool_keys`, so it
    left a `_POOL_KEEPALIVE` entry pinning the callables of every pool it removed.
    """
    for key in keys:
        _release_and_kill(registry.pop(key, []))
    _unpin_pool_keys(keys)


def _evict_stale_configurations(key: tuple, registry: dict) -> None:
    """Kill any pool for the same pipeline built against a *different* resource request.

    Its actors cannot serve this run — they were placed against the old fraction — and they
    hold exactly the devices the new pool needs, so leaving them warm is a deadlock rather
    than a wasted reservation.
    """
    _kill_pool_keys([k for k in registry if k[0] == key[0] and k != key], registry)


#: How long a short pool waits for just-killed actors' reservations to come back. `ray.kill`
#: returns before the raylet frees the resources, so a count taken right after an eviction
#: reads the evicted pool as still resident.
_EVICTION_SETTLE_S = 10.0

#: The same lag, for a stage of tasks: long enough for cores just given up to be read as free,
#: short enough that a stage which does need a pool gone is not held up by finding out.
_TASK_SETTLE_S = 1.0


def _free_actor_slots(grant: dict, want: int, settle_s: float = 0.0) -> int | None:
    """Actors of `grant` the cluster's *free* resources host now (summed per node), polled
    for up to `settle_s` until `want` fit; `None` when unreadable or the grant asks nothing."""
    asks = {"CPU": grant.get("num_cpus", 0), "GPU": grant.get("num_gpus", 0)}
    asks |= {"memory": grant.get("memory", 0), **(grant.get("resources") or {})}
    asks = {k: float(v) for k, v in asks.items() if v and float(v) > 0}
    if not asks:
        return None
    deadline = time.monotonic() + settle_s
    while True:
        try:
            from ray._private.state import available_resources_per_node

            nodes = available_resources_per_node().values()
        except Exception as exc:  # a private Ray API: degrade to the unclamped pool
            note_suppressed("dist", "read free resources for a warm actor pool", exc)
            return None
        fits = sum(min(int(n.get(k, 0.0) // a) for k, a in asks.items()) for n in nodes)
        if fits >= want or time.monotonic() >= deadline:
            return fits
        time.sleep(0.25)


def _evict_foreign_pools(plan0, key: tuple, registry: dict, grant: dict) -> bool:
    """Kill *other* pipelines' idle warm pools so this one can place; True if any went.

    A warm pool holds its reservation between queries, so a second pipeline sized against
    the cluster would otherwise wait on cores or devices only an idle neighbour holds. The
    session registry is left alone while another stage runs on it (its actors may be
    mid-call); the CPU map/aggregate pools go by `release_foreign_agg_pools`' own rule.
    """
    killed = False
    session_busy = len(_INFER_IN_USE) - (registry is _SESSION_POOLS) > 0
    for reg in {id(r): r for r in (registry, _SESSION_POOLS)}.values():
        foreign = [k for k in reg if k[0] != key[0]]
        if foreign and not (reg is _SESSION_POOLS and session_busy):
            _kill_pool_keys(foreign, reg)
            killed = True
    return release_foreign_agg_pools(plan0, float(grant.get("num_cpus", 0.0))) or killed


def release_pools_blocking_tasks(task_cpus: float, tasks: int = 1) -> None:
    """Release idle warm pools when `tasks` tasks of `task_cpus` cores do not fit beside them.

    A stage of tasks asks for no pool, so nothing on its way evicted the one an earlier query
    left warm, and it waited out `distributed.warm_inference_idle_s`: on a 12-core machine a
    plain `map_batches` after a load-once one took 120 s instead of one. A pool some stage is
    running on is left alone, as is every pool while the tasks still fit.

    A shuffle asks for all its workers, because its fleet is placed whole or not at all: a
    sort after a map-then-aggregate waited 30 s for that stage's idle pool.
    """
    if task_cpus <= 0:  # an accelerator's actors wait on devices, never on cores
        return
    grant = {"num_cpus": task_cpus}

    def short() -> bool:
        fits = _free_actor_slots(grant, tasks, _TASK_SETTLE_S)
        return fits is not None and fits < tasks  # `None`: cannot be read

    # An accelerator pool reserves no core (`_gpu_options`), so killing it would cost a model
    # load and free nothing.
    # The pools of a `resident_inference_pools` scope count too: a reload costs less than a
    # stage that waits for the scope to end while the scope waits for the stage.
    held = [] if _INFER_IN_USE else [_SESSION_POOLS, _INFERENCE_POOLS.get() or {}]
    models = [(reg, k) for reg in held for k in reg if ("num_cpus", "0") not in k[1]]
    scans = [] if _AGG_IN_USE else list(_AGG_POOLS)
    if not (models or scans) or not short():
        return
    # The scan caches first: a model is the dearer of the two to load again.
    _kill_pool_keys(scans, _AGG_POOLS)
    if models and (not scans or short()):
        for registry, key in models:
            _kill_pool_keys([key], registry)


def _may_get_devices(demand) -> bool:
    """Whether the autoscaler may still bring the devices one actor needs.

    A device group that scales from zero has no node to host an actor until one is asked for.
    """
    from batcher.dist.executors.ray_runtime.autoscale_request import cluster_limit
    from batcher.dist.executors.ray_runtime.scaling import cluster_topology

    limit = cluster_limit()
    return (
        limit is not None
        and 0 < demand.num_gpus <= limit[1]
        and float(cluster_topology()["gpus"]) < limit[1]
    )


def _room_for_actors(plan0, key: tuple, registry: dict, grant: dict, want: int, have: int) -> int:
    """How many of `want` new pool actors to spawn: never more than the cluster can place.

    When short, hands back an idle shuffle fleet, then evicts idle foreign pools. A pool that
    already has actors runs narrower rather than waiting on replicas that cannot place — pool
    width is parallelism, so the result is identical. An empty pool that no node could ever
    host fails fast; one that is merely short of free capacity (a co-tenant, an autoscaler)
    queues a single actor.

    Raises:
        PlanError: When no node's nameplate can host one actor of `grant`. The same refusal
            `require_placeable_accelerators` makes before submission on a fixed cluster; on an
            autoscaling one that check defers to the autoscaler, and this is where a request
            no node class could ever meet surfaces, so it carries the same type and remedy.
    """
    from batcher.dist.fleet import yield_session_fleet

    fits = _free_actor_slots(grant, want)
    if fits is not None and fits < want:
        # An idle shuffle fleet reserves whole nodes and costs one spawn to rebuild, so it goes
        # before any pool holding a loaded model.
        yield_session_fleet(float(grant.get("num_cpus", 0.0)))
        fits = _free_actor_slots(grant, want, _EVICTION_SETTLE_S)
    if fits is None or fits >= want:
        return want
    if _evict_foreign_pools(plan0, key, registry, grant):
        fits = _free_actor_slots(grant, want, _EVICTION_SETTLE_S) or 0
    if fits >= want:
        return want
    from batcher.dist.executors.ray_runtime.capacity import Demand, describe_pending_demand

    demand = Demand(
        num_cpus=float(grant.get("num_cpus", 0.0)),
        num_gpus=float(grant.get("num_gpus", 0.0)),
        memory_bytes=int(grant.get("memory", 0)),
        resources=tuple((grant.get("resources") or {}).items()),
        count=want,
    )
    why = describe_pending_demand(demand) or "the cluster's free capacity is held elsewhere"
    if have + fits == 0 and why.startswith("no node") and not _may_get_devices(demand):
        from batcher._internal.errors import PlanError

        raise PlanError(
            f"cannot place a map_batches actor pool: {why}. Drop the device request to run "
            "the fn on CPU, or collect with distributed=False to run it in this process."
        )
    spawn = max(fits, 0 if have else 1)
    _log.warning(
        "warm actor pool placing %d of %d requested new actors (%d already live): %s",
        spawn,
        want,
        have,
        why,
    )
    return spawn


def _resident_pool_for(
    plan0: LogicalPlan,
    opts: dict,
    size: int,
    registry: dict,
    devices: int = 0,
    cpu_workers: int | None = None,
) -> list:
    """The resident actor pool for `plan0` in `registry` (built once, reused after).

    The model is built in each actor's `__init__`, so reuse means it loads once per
    registry lifetime (a query scope, or the whole session for the warm registry). A pool
    whose actors have died (preemption between reuses) is healed — dead actors are dropped
    and respawned to the requested size — so a session-warm pool survives node churn.

    `devices` (non-zero only on a *first*, unmeasured run) asks for the cold-start fill: the
    pool starts at one actor per device, and once the models have loaded their footprint is
    read and a second actor per device is added if the device shows room. That is what gives
    run 0 the packing the measured loop would otherwise only reach on run 1 — and it cannot
    over-pack, because it grows on a measurement rather than on a guess.
    """
    sig = _pool_key(plan0, opts)
    grant = _actor_grant(opts)
    _evict_stale_configurations(sig, registry)
    pool = registry.get(sig)
    pool = _healthy_actors(pool) if pool else []
    if len(pool) < max(1, size):
        grow = _room_for_actors(plan0, sig, registry, grant, max(1, size) - len(pool), len(pool))
        pool = pool + [_new_map_actor(plan0, opts, cpu_workers) for _ in range(grow)]
    if devices > 0:
        want = devices * _cold_start_density(pool)
        if want > len(pool):
            grow = _room_for_actors(plan0, sig, registry, grant, want - len(pool), len(pool))
            pool = pool + [_new_map_actor(plan0, opts, cpu_workers) for _ in range(grow)]
    registry[sig] = pool
    _pin_pool_key(sig, plan0)
    return pool


#: A partition ceiling high enough that `gpu_aware_pool_default`'s "never more actors than
#: partitions" clamp cannot bind while we are asking it how many actors the devices want.
_UNCLAMPED_PARTITIONS = 1 << 30


def _explicit_pool_ceiling(concurrency: object) -> int | None:
    """The largest pool an explicit `concurrency` asks for, or `None` when it is unset.

    `map_batches(concurrency=...)` is either an `int` (a fixed pool) or a `(min, max)` tuple
    (the autoscaling contract), and the *ceiling* is what the partition count has to cover:
    a pool that may grow to `max` needs `max` partitions to grow into.
    """
    if concurrency is None:
        return None
    if isinstance(concurrency, tuple):
        vals = [int(v) for v in concurrency if isinstance(v, int | float)]
        return max(vals) if vals else None
    if isinstance(concurrency, int | float):
        return int(concurrency)
    return None


def _pool_partition_count(
    workers: int,
    num_gpus: float,
    accelerator_type: str | None,
    resources: dict[str, float] | None,
    concurrency: object,
) -> int:
    """Partitions for an accelerator actor pool: at least one per actor the devices want.

    The pool is sized by devices and then clamped to the partition count so no actor sits
    idle — which inverts the causality, because the partition count is sized from *data*. A
    2.4 GB image corpus is under one `target_bytes_per_task`, so it took the four-partition
    floor, and four partitions is what decided that a twelve-actor pool would run four
    actors. The data was choosing how many accelerators were allowed to work.

    One partition per actor, not more: an inference partition carries its own dispatch, lazy
    source and result gather, so over-sharding costs real time — sizing these at
    `replicas x submit-depth` instead measured **1,287 img/s against 2,576** for the same
    work. The aim is that no device is idle, not that every device is oversubscribed.

    Never below the caller's `workers`, and a partition count only shards, so the merged
    result is identical for any value.

    **An explicit `concurrency` needs the same floor, for the same reason.** Not
    second-guessing the caller's *pool size* is right; returning `workers` as the *partition*
    count is not, because `_drive_actor_pool` then clamps the pool to
    `min(max_size, len(partitions))` and the caller's number is silently reduced to the
    worker count. Measured on this cluster: `concurrency=6, num_gpus=1` over a 200-shard
    corpus with `workers=3` produced 3 partitions, so 3 of 6 GPUs ran and the other three sat
    idle for the whole query — the same causality inversion the paragraph above describes,
    reached by the one path that had opted out of the fix for it.
    """
    explicit = _explicit_pool_ceiling(concurrency)
    if explicit is not None:  # the caller sized their own pool; give it enough to fill
        return max(workers, explicit)
    from batcher.ml.gpu import gpu_aware_pool_default

    replicas = gpu_aware_pool_default(
        num_gpus, workers, _UNCLAMPED_PARTITIONS, accelerator_type, resources=resources
    )
    return max(workers, replicas)


def _cold_start_devices(hub, plan: LogicalPlan, concurrency: object, num_gpus: float) -> int:
    """Accelerators to fill on a first, unmeasured run — 0 when the cold fill does not apply.

    Applies only when every one of these holds: the stage asked for an accelerator, it left
    `concurrency` to the engine, and nothing has been measured for this pipeline yet. The
    last is what keeps this a *cold start* rather than a competing policy: from the first
    recorded utilization onward, `recommend_num_gpus` owns the density and this returns 0.
    """
    if concurrency is not None or num_gpus <= 0:
        return 0
    try:
        import ray

        from batcher.ml.gpu import gpu_feedback_key, load_gpu_utilization

        if load_gpu_utilization(_learning_hub(hub), gpu_feedback_key(plan)) is not None:
            return 0
        return int(float(ray.cluster_resources().get("GPU", 0.0)))
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("dist", "size the cold-start accelerator fill", exc)
        return 0


def _cold_start_density(pool: list) -> int:
    """Actors per device this pool's *measured* model footprint leaves room for.

    Reads one loaded actor rather than all of them: they run the same model on the same
    device class, so the first answer is the answer. Falls back to 1 — unpacked, the previous
    behaviour — if nothing can be measured, so a device is never packed on a guess.
    """
    import ray

    from batcher.ml.gpu import cold_start_actors_per_device

    if not pool:
        return 1
    try:
        ref = pool[0].loaded_vram.remote()
        # Bounded: see `_COLD_START_VRAM_PROBE_TIMEOUT_S`. An unbounded wait here does not
        # make the packing better, it makes the query wait for cluster capacity before any
        # work is dispatched — and the fallback below is exactly what the measured loop
        # would have chosen anyway.
        ready, _ = ray.wait([ref], num_returns=1, timeout=_COLD_START_VRAM_PROBE_TIMEOUT_S)
        if not ready:
            _log.debug(
                "cold-start VRAM probe did not answer within %.0fs; leaving the pool "
                "unpacked (one actor per device) and letting the measured loop size it",
                _COLD_START_VRAM_PROBE_TIMEOUT_S,
            )
            return 1
        return cold_start_actors_per_device(ray.get(ready[0]))
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("dist", "probe the loaded model's VRAM for cold-start packing", exc)
        return 1


def _healthy_actors(pool: list) -> list:
    """Drop actors that are no longer alive (a cheap liveness ping), keeping the survivors —
    so a warm pool reused after a preemption doesn't dispatch to a dead actor.

    The probes are issued together and awaited in **one** bounded `ray.wait`, not one
    blocking `ray.get(timeout=...)` per actor. Serially, a pool that lost a node paid the
    full timeout for every dead actor before any work started — 200 actors x 10s = up to
    2000s of dead time on exactly the recovery path that most needs to be fast. Concurrently
    it is one timeout for the whole pool regardless of size. An actor whose probe is still
    unresolved when the wait expires is treated as dead, which is the same verdict the serial
    version reached, just reached once.
    """
    import ray

    if not pool:
        return []
    probes = {a: a.gpu_stats.remote() for a in pool}
    refs = list(probes.values())
    ready, _ = ray.wait(refs, num_returns=len(refs), timeout=_POOL_PROBE_TIMEOUT_S)
    resolved = set(map(id, ready))
    alive = []
    for actor, ref in probes.items():
        try:
            if id(ref) not in resolved:
                raise TimeoutError("liveness probe did not resolve")
            ray.get(ref)  # already resolved — surfaces a dead-actor error without blocking
            alive.append(actor)
        except Exception:  # dead / unreachable — drop it (a replacement is spawned to size)
            with contextlib.suppress(Exception):
                ray.kill(actor)
    return alive


def _actor_inflight_depth() -> int:
    """Per-actor submit-ahead depth for the inference actor pool.

    The envelope's adapted depth (raised from measured GPU utilization by the conductor)
    when a scheduling envelope is in force, else the config floor. Always in
    ``[1, _MAP_INFLIGHT_MAX]``. Depth 1 is the historical one-partition-at-a-time behavior.
    """
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime import current_envelope

    env = current_envelope()
    depth = env.inflight_depth if env is not None and env.inflight_depth > 0 else None
    if depth is None:
        depth = active_config().distributed.map_inflight_depth
    return max(1, min(_MAP_INFLIGHT_MAX, int(depth)))


def _emptiest_actor(actors, slots: dict):
    """The actor with the most free in-flight slots, or `None` when the pool is full.

    Taking "the first actor with a free slot" instead would fill actor 0 to its submit
    depth before actor 1 receives anything. Whenever the partition
    count is at or below ``len(actors) x depth`` — the ordinary case for an inference stage,
    whose partitions are few and wide — the tail of the pool never runs at all.

    The deeper the submit-ahead, the worse it gets, and the depth is raised by exactly the
    signal that means "this GPU is starved" (`recommend_inflight_depth`). So the lever meant
    to keep one device fed took work away from the others: measured on four T4s with four
    partitions, two GPUs sat at 0% at depth 2, and at depth 4 a single actor ran the whole
    stage while three GPUs idled — at a throughput high enough to look healthy.

    `max` returns the first of equal keys, so an idle pool fills round-robin (every actor
    gets its first partition before any gets its second) and the depth still stacks once
    every actor is busy, which is what it is for.
    """
    if not actors:
        return None
    actor = max(actors, key=lambda a: slots[a])
    return actor if slots[actor] > 0 else None


def _run_partition(actor, partition, idx: int, cfg_json: str | None = None):
    """Dispatch one partition to `actor` and return its `ObjectRef` — the pool's default.

    The pool drivers take this as a parameter rather than calling `actor.run` directly so a
    `map_batches -> aggregate` stage can dispatch `run_agg` through exactly the same pool,
    scheduling, autoscaling and preemption recovery. Without the seam that route had no way
    to reach an actor pool at all, so an accelerator stage under an aggregate fell back to
    stateless tasks that reserve no device and rebuild the model once per partition.

    `cfg_json` is the driver's engine config. It travels with the call and not with the actor,
    because a warm actor outlives the query, and the settings, it was built under.
    """
    return actor.run.remote(partition, idx, cfg_json)


def _next_finished(inflight: dict):
    """The next of a pool's calls to finish, raising instead if the query is cancelled."""
    import ray

    from batcher.core.runtime import check_cancelled
    from batcher.dist.executors.ray_runtime.policies._barrier import _CANCEL_POLL_S

    while True:
        check_cancelled("inference stage")
        ready, _ = ray.wait(list(inflight), num_returns=1, timeout=_CANCEL_POLL_S)
        if ready:
            return ready[0]


def _pipeline_actor_pool(actors, partitions, depth: int, launch=_run_partition) -> list:
    """Run `partitions` through a FIXED pool of `actors`, up to `depth` in flight per actor,
    preserving partition order.

    No spawn / heal / autoscale — the caller owns the pool lifetime (the resident / warm
    path, whose actors are health-checked before reuse). At `depth == 1` this is one
    partition per actor at a time (the `ActorPool.map` behavior it replaces); a higher depth
    keeps each actor fed across the dispatch/gather round-trip. Results are index-addressed,
    so the output is identical to depth 1 for any depth. Returns results in partition order.
    """
    import ray

    parts = list(partitions)
    n = len(parts)
    results: list = [None] * n
    if not actors or n == 0:
        return results
    from batcher.dist.executors.ray_runtime.policies._stall import _cancel_inflight

    slots = {a: max(1, depth) for a in actors}
    inflight: dict = {}  # ref -> (actor, idx)
    pending = deque(range(n))

    def _assign() -> None:
        while pending:
            actor = _emptiest_actor(actors, slots)
            if actor is None:
                break
            idx = pending.popleft()
            inflight[launch(actor, parts[idx], idx)] = (actor, idx)
            slots[actor] -= 1

    try:
        _assign()
        while inflight:
            ref = _next_finished(inflight)
            actor, idx = inflight.pop(ref)
            results[idx] = ray.get(ref)
            slots[actor] += 1
            _assign()
    except BaseException:
        # These actors outlive the stage, so what it had queued would run ahead of the next
        # query's work for nobody.
        _cancel_inflight(ray, inflight)
        raise
    return results


def _run_resident_pool(
    plan0, partitions, opts, size, registry, devices: int = 0, launch=_run_partition
):
    """Map `partitions` through the resident pool for `plan0` in `registry` (model loaded
    once), preserving submission order.

    Returns ``(ordered_results, gpu_util, peak_vram)``. The utilization is the *most loaded*
    actor's **sustained** figure: packing keyed on the fleet mean would oversubscribe a device
    that is already busy while its idle neighbours pull the average down, so the binding
    device decides. VRAM stays the peak across actors, for the same capacity reason.
    """
    import ray

    actors = _resident_pool_for(plan0, opts, size, registry, devices)
    try:
        results = _pipeline_actor_pool(actors, partitions, _actor_inflight_depth(), launch)
    finally:
        collect_actor_costs(actors)
    samples = [s for s in ray.get([a.gpu_stats.remote() for a in actors]) if s is not None]
    vram = [v for v in (_drain_gpu_vram(a) for a in actors) if v is not None]
    return results, (max(samples) if samples else None), (max(vram) if vram else None)


def _run_scoped_pool(
    plan0, partitions, opts, lo, hi, scope, devices: int = 0, launch=_run_partition
):
    """Run `partitions` through the query-resident pool for `plan0`, healing a lost pool.

    The `resident_inference_pools()` scope reuses one model-loaded pool across a query's
    stages and repeated terminals. That pool had no preemption recovery: a GPU node lost
    mid-run (after the pool was cached, so past any liveness check) raised `RayError` and
    failed the whole query — exactly the multi-hour inference job the scope exists to keep
    fed. On a loss, evict the dead pool from the scope and re-run on a fresh recovering
    per-call pool; the scope rebuilds its resident pool on the next call. Symmetric to
    `_run_warm_pool` for the session-warm registry. Returns
    ``(ordered_results, peak_gpu_util, peak_vram)``."""
    from ray.exceptions import RayError

    from batcher.dist.executors.ray_runtime import recovery_policy
    from batcher.dist.executors.ray_runtime.policies._faults import runs_elsewhere

    try:
        with _inference_pool_in_use():
            return _run_resident_pool(plan0, partitions, opts, hi, scope, devices, launch)
    except RayError as exc:
        if not runs_elsewhere(exc):  # the function's own error, not a lost pool
            raise
        _evict_scoped_pool(plan0, scope)
        return _drive_actor_pool(plan0, partitions, opts, lo, hi, recovery_policy(), launch=launch)


def _evict_scoped_pool(plan0, scope) -> None:
    """Drop (and kill) the resident pool for `plan0` from a `resident_inference_pools` scope."""
    _evict_pipeline_pools(plan0, scope)


def _run_warm_pool(plan0, partitions, opts, lo, hi, devices: int = 0, launch=_run_partition):
    """Run `partitions` through the SESSION-warm pool for `plan0`, healing a lost pool.

    On the rare case the warm pool loses actors mid-run (a node preempted after the liveness
    check), it evicts the pool and re-runs on a fresh recovering per-call pool, so a warm
    pool never turns a preemption into a failed query. The next inference call rebuilds the
    warm pool. Returns ``(ordered_results, peak_gpu_util, peak_vram)``."""
    from ray.exceptions import RayError

    from batcher.dist.executors.ray_runtime import recovery_policy
    from batcher.dist.executors.ray_runtime.policies._faults import runs_elsewhere

    with _inference_pool_in_use():
        try:
            return _run_resident_pool(plan0, partitions, opts, hi, _SESSION_POOLS, devices, launch)
        except RayError as exc:
            if not runs_elsewhere(exc):  # the function's own error, not a lost pool
                raise
            _evict_session_pool(plan0)
            return _drive_actor_pool(
                plan0, partitions, opts, lo, hi, recovery_policy(), launch=launch
            )


def _evict_session_pool(plan0) -> None:
    """Drop (and kill) the session-warm pool for `plan0` — after a preemption or on demand."""
    _evict_pipeline_pools(plan0, _SESSION_POOLS)


def _evict_pipeline_pools(plan0, registry: dict) -> None:
    """Kill every pool `registry` holds for `plan0`, whatever resource request built it.

    A pipeline can have more than one entry, because the key carries the resource request
    (`_pool_key`) — so an eviction that matched only one exact key would leave the other
    configuration's actors alive holding their devices.
    """
    sig = _pipeline_signature(plan0)
    _kill_pool_keys([k for k in registry if k[0] == sig], registry)


def _map_resources(
    plan: LogicalPlan,
) -> tuple[float, bool, object, str | None, dict[str, float]]:
    """GPU reservation, whether an actor pool is needed, its size spec, the accelerator type
    to pin GPU actors/tasks to, and the custom Ray resources the fused stages ask for.

    The size spec is an `int` (fixed pool), a ``(min, max)`` tuple (autoscale to the
    workload), or `None` (default to the worker count)."""
    num_gpus = 0.0
    wants_pool = False
    concurrency: object = None
    #: The concurrency named by stages that ask for an accelerator, tracked apart from the
    #: merge across all stages -- see the note where it is applied.
    accel_concurrency: object = None
    accelerator_type: str | None = None
    resources: dict[str, float] = {}
    node: LogicalPlan | None = plan
    while node is not None:
        if isinstance(node, MapBatches):
            num_gpus = max(num_gpus, node.num_gpus)
            if node.accelerator_type is not None:
                accelerator_type = node.accelerator_type
            # Stacked map stages fuse into one task, so their accelerator needs combine:
            # take the max per resource name, matching how `num_gpus` merges above. A
            # stage asking for 4 TPU chips and one asking for 2 must get 4, not 2.
            for name, amount in node.resources:
                resources[name] = max(resources.get(name, 0.0), amount)
            # An explicit concurrency, or a class (factory) UDF that must build the
            # model once per worker, both require long-lived actors.
            if node.concurrency is not None or isinstance(node.fn, type):
                wants_pool = True
                if node.concurrency is not None:
                    concurrency = _merge_concurrency(concurrency, node.concurrency)
                    if node.num_gpus > 0 or node.resources:
                        accel_concurrency = _merge_concurrency(accel_concurrency, node.concurrency)
        node = getattr(node, "input", None)
    # Taking the widest concurrency across stacked stages is right while they share a resource
    # class and catastrophic the moment they do not. These stages fuse into ONE actor, so a CPU
    # stage's width becomes the number of actors that each hold a **device** -- and the
    # canonical two-stage batch-inference pipeline names both:
    # `map_batches(Decode, concurrency=32).map_batches(Model, num_gpus=1, concurrency=8)`
    # asked for 32 actors with a GPU apiece on an 8-GPU cluster. Unsatisfiable by construction,
    # and it does not fail: the gang never places, the pool thrashes spawning and killing
    # replacements (measured: 10 `PENDING_CREATION`, 1 alive, 136 dead) and the query hangs.
    # When the fused stage holds an accelerator, the accelerator stage's own concurrency is the
    # one that can be honoured, so it wins.
    if (num_gpus > 0 or resources) and accel_concurrency is not None:
        concurrency = accel_concurrency
    return num_gpus, wants_pool, concurrency, accelerator_type, resources


def _merge_concurrency(a: object, b: object) -> object:
    """Combine two actor-pool size specs from stacked map stages (take the larger)."""
    if a is None:
        return b
    if b is None:
        return a
    ta = a if isinstance(a, tuple) else (a, a)
    tb = b if isinstance(b, tuple) else (b, b)
    return (max(ta[0], tb[0]), max(ta[1], tb[1]))


def _resolve_pool_size(spec: object, num_partitions: int, default: int) -> int:
    """Resolve a size spec to a concrete actor count.

    `None` → `default`; an `int` → itself; a ``(min, max)`` tuple → the workload size
    (partition count) clamped into ``[min, max]`` (the autoscaling-to-demand rule)."""
    if spec is None:
        return default
    if isinstance(spec, tuple):
        lo, hi = spec
        return max(lo, min(hi, num_partitions))
    return int(spec)


def _clamped_to_fleet_bundles(shares: list[float], sched: dict) -> list[float]:
    """`shares`, each capped at what one bundle of the held fleet keeps free for a task.

    Only used on `_placeable_scheduling`'s second answer -- running inside the shuffle
    fleet's own reservation, which is the shape a staged query's final scan is forced into
    because its intermediate is published on those actors. The bundles were sized from the
    query's envelope, not from a node, and each actor claims all but `fleet_task_headroom`
    of its own, so that headroom is the largest request Ray can place there.

    Returns `shares` unchanged when the group is unreadable, which leaves the stage exactly
    where it was rather than shrinking it on a guess.
    """
    pg = getattr(sched.get("scheduling_strategy"), "placement_group", None)
    cpus = [float(b.get("CPU", 0.0)) for b in (getattr(pg, "bundle_specs", None) or ())]
    cpus = [c for c in cpus if c > 0]
    if not cpus:
        return shares
    ceiling = max(_MIN_TASK_CPU, min(fleet_task_headroom(c) for c in cpus))
    return [min(s, ceiling) for s in shares]


def _fit_together(shares: list[float], free: list[float]) -> bool:
    """Whether tasks of `shares` cores all run at once on nodes with `free` cores each."""
    room = [-cores for cores in free]
    heapq.heapify(room)
    for share in sorted(shares, reverse=True):
        if not room or -room[0] < share:
            return False
        heapq.heapreplace(room, room[0] + share)
    return True


def _free_cores_by_node() -> list[float] | None:
    """The cores each node has free, or `None` when a private Ray API does not say."""
    try:
        from ray._private.state import available_resources_per_node

        return [float(n.get("CPU", 0.0)) for n in available_resources_per_node().values()]
    except Exception as exc:
        note_suppressed("dist", "read the free cores of each node", exc)
        return None


def _planned_beside_a_fleet(planned: list[float], learned: float) -> list[float]:
    """`planned`, cut so that the part of it the tasks reserve fits beside a held fleet."""
    reserved = _shared_beside_a_fleet([p * learned for p in planned])
    # Rounded: 3 x 0.346 / 0.346 is just under 3, and a task's threads are its whole cores.
    return [round(r / learned, 6) for r in reserved]


def _reserved_shares(planned: list[float], learned: float) -> list[float]:
    """The cores each task reserves: what its UDF was measured to use of its planned share.

    How many threads it runs stays the planned share's. A stage waiting on a network needs its
    threads and not their cores.
    """
    return [round(max(_MIN_TASK_CPU, p * learned), 3) for p in planned]


def _shared_beside_a_fleet(shares: list[float]) -> list[float]:
    """`shares`, capped so the tasks run together on the cores a held fleet leaves free.

    A share is sized to a node. A fleet spawned while something else held cores takes only
    part of one, and the tasks then ran one at a time in the rest: three asking for 3.9
    cores each, with six of twelve free. Only the largest are cut, and never below one core,
    where more tasks than cores queue as they always do. Unchanged when no fleet is held.
    """
    from batcher.dist.fleet import held_placement_group

    cap = max(shares, default=0.0)
    if cap <= 1.0 or held_placement_group() is None:
        return shares
    free = _free_cores_by_node()
    if free is None:
        return shares
    while cap > 1.0 and not _fit_together([min(s, cap) for s in shares], free):
        cap = max(1.0, cap / 2)
    return [min(s, cap) for s in shares]


@contextlib.contextmanager
def _placeable_scheduling(needed_cpus: float) -> Iterator[dict]:
    """Make room for this stage's tasks against a fleet holding the whole cluster.

    A shuffle fleet reserves every schedulable core (one worker per node, holding that
    node's cores), and these are plain Ray tasks submitted *outside* that reservation. So
    the fleet does not slow them down, it makes them unplaceable — measured as
    `{'CPU': 0.125}: 1+ pending` against `384.0/384.0`, indefinitely, with no error and no
    timeout.

    Two answers, in order of preference:

    1. **Hand the fleet back** (`yield_session_fleet`) and take the whole cluster. Available
       whenever nothing is mid-shuffle and no intermediate is published on the actors; the
       next Flight stage respawns the fleet for the price of one spawn.
    2. **Run inside the reservation.** A staged query's final scan reads an intermediate
       *published on those very actors*, so the fleet cannot be released — and that is the
       shape the deadlock was found on. The bundles keep `fleet_task_headroom` unclaimed for
       exactly this, so the tasks run beside the actors, on the nodes holding their data.

    With no fleet up, what holds the cores may be an idle warm actor pool, which is released
    (`release_pools_blocking_tasks`).

    Never raises: a stage that cannot be helped is left exactly where it was, and the
    barrier's own stall reporting says so.

    The second answer binds the tasks to the fleet's placement group for as long as they
    run, so the fleet is leased for that long (`lease_for_tasks`): a task bound to a group
    the fleet's idle timer or a stall relief has since removed is never placed, and the
    barrier waits on it forever. A context manager for that reason, held around the stage's
    submissions and its gather.

    Args:
        needed_cpus: The largest single CPU ask among the tasks about to be submitted.

    Yields:
        Ray `.options(...)` scheduling kwargs, empty when the open cluster can place them.
    """
    from batcher.dist.fleet import (
        cluster_can_place,
        held_placement_group,
        lease_for_tasks,
        yield_session_fleet,
    )

    pg, opts = None, {}
    try:
        # Room on the open cluster first: the fleet's reservation is the last resort, never a
        # place to send a stage the cluster could have run (`cluster_can_place`).
        if not cluster_can_place(needed_cpus) and not yield_session_fleet(needed_cpus):
            pg = held_placement_group()
            if pg is not None:
                from batcher.dist.executors.ray_runtime import fleet_task_options

                opts = fleet_task_options(pg)
            else:
                release_pools_blocking_tasks(needed_cpus)
        if opts:
            log_kv(
                get_logger("dist"),
                logging.INFO,
                "running this stage inside the shuffle fleet's reservation",
                reason="the cluster's CPU is held by a fleet carrying a published intermediate",
                needed_cpus=needed_cpus,
            )
    except Exception as exc:  # a scheduling courtesy, never a failure
        note_suppressed("dist", "make room for a task stage beside the fleet", exc)
        opts = {}
    if not opts:
        yield {}
        return
    with lease_for_tasks(pg):
        # Re-read under the lease, which nothing can tear down: a fleet released between the
        # choice above and the lease leaves the open cluster, not a group nothing can join.
        yield opts if held_placement_group() is pg else {}


def overlap_blocked_by_fleet(stages: list[LogicalPlan]) -> bool:
    """Whether the overlapped pipeline's later pools would wait on a held fleet's cores.

    Its pools are placed on the open cluster, and one that asks for devices alone still is.
    One that asks for cores is not, so such a chain runs as a single pool, which is.

    Any fleet that must stay counts, however much it leaves free: every pool here is up at
    once, sized to a node, and one that did not fit in the remainder waited forever.
    """

    def wants_cores(stage: LogicalPlan) -> bool:
        gpus, _pool, _concurrency, _type, resources = _map_resources(stage)
        return not (gpus or resources)

    return any(wants_cores(stage) for stage in stages[1:]) and _fleet_in_the_way(math.inf)


def _cores_to_find(cpus: float, actors: int) -> float:
    """What to ask a held fleet for so that a pool of `actors`, each of `cpus` cores, can start.

    One actor's cores when the free ones hold them all, since the fleet is then in nobody's
    way. Otherwise more than any node has. Asking after a single actor found room for it in the
    one core a fleet left free, and a pool of two then waited out two 30 s placement timeouts.
    """
    free = _free_cores_by_node()
    return cpus if free is None or _fit_together([cpus] * actors, free) else math.inf


def _fleet_in_the_way(needed_cpus: float) -> bool:
    """Whether a shuffle fleet that cannot be released holds the cores one actor needs.

    A known gap: a fleet of several workers whose placement group timed out has no group, and
    reads as no fleet. If its workers were then given every core anyway, a stage reading what
    they published still waits forever.
    """
    from batcher.dist.fleet import cluster_can_place, held_placement_group, yield_session_fleet

    return (
        held_placement_group() is not None
        and not cluster_can_place(needed_cpus)
        and not yield_session_fleet(needed_cpus)
    )


@contextlib.contextmanager
def _pool_beside_fleet(
    plan0, opts: dict, actors: int, keeps_actors: bool
) -> Iterator[tuple[dict | None, int]]:
    """Where a pool goes while a shuffle fleet is held, and how many actors fit there.

    A stage that reads what a sort left on the shuffle fleet needs that fleet alive, and the
    fleet holds the cores the stage's actors would ask for: both waited forever. The bundles
    keep `fleet_task_headroom` free for the query's own later stages, so the actors go there,
    as a stage of tasks does (`_placeable_scheduling`).

    Args:
        plan0: The pipeline the pool runs.
        opts: The stage's actor options.
        actors: The most actors the stage would run.
        keeps_actors: Whether its pool outlives the stage. One left by an earlier query has
            its cores already, and a new one starts only the actors that fit. A pool for one
            call reserves all of them, so one core left free was not enough for two.

    Yields:
        The options to spawn each actor with, `None` to place the pool as usual, and the
        width to run it at.
    """
    from batcher.dist.fleet import held_placement_group

    # Ray schedules an actor that states no cores as if it had asked for one.
    cpus = float(_actor_grant(opts).get("num_cpus", 1.0))
    key = _pool_key(plan0, opts)
    ready = keeps_actors and any(
        _healthy_actors(reg.get(key, [])) for reg in (_SESSION_POOLS, _INFERENCE_POOLS.get() or {})
    )
    fits = actors
    if cpus > 0 and not keeps_actors and held_placement_group() is not None:
        slots = _free_actor_slots(_actor_grant(opts) | {"num_cpus": cpus}, actors)
        fits = actors if slots is None else min(actors, slots)
    needed = cpus if fits == actors else math.inf
    if ready or not _fleet_in_the_way(needed):
        yield None, actors
        return
    with _placeable_scheduling(needed) as room:
        # One actor to a bundle, which is all its headroom holds.
        bundles = room["scheduling_strategy"].placement_group.bundle_count if room else 0
        if not room or (needed == math.inf and fits > bundles):
            yield None, max(1, fits)
            return
        inside = {**opts, **room, "num_cpus": _clamped_to_fleet_bundles([cpus], room)[0]}
        yield inside, min(actors, bundles)


def _run_pool_stage(
    plan,
    plan0,
    partitions,
    opts: dict,
    workers: int,
    hub,
    *,
    num_gpus: float,
    accelerator_type: str | None,
    resources: dict[str, float] | None,
    concurrency: object,
    write_spec: dict | None = None,
    launch=_run_partition,
) -> list:
    """Run `partitions` through this pipeline's load-once / accelerator actor pool.

    Sizes the pool, picks its lifetime, drives it and records the device feedback — the whole
    of what makes an inference stage load its model once and keep a device reserved while it
    runs. Shared by the two routes that need it, `_distributed_map` (a map-terminal pipeline)
    and `_distributed_map_aggregate` (one under an aggregate), which differ only in the actor
    method `launch` dispatches; sharing it is what stops the second route drifting into a
    second, worse copy of the first, which is exactly what it was before it had one.

    Args:
        plan: The stage's plan, for the learned-feedback key.
        plan0: The same plan, single-source relabelled — what the actors run.
        partitions: The partition descriptors to map.
        opts: The accelerator Ray options (`_gpu_options`).
        workers: The stage's fan-out.
        hub: The metadata hub the device measurements are recorded into.
        num_gpus: Devices per actor, as adapted by the scheduling envelope.
        accelerator_type: A device-model pin, or `None`.
        resources: Custom accelerator resources, or `None`.
        concurrency: The caller's explicit pool size / range, or `None`.
        write_spec: A sink bound into the actors, which forces the per-call pool.
        launch: Dispatches one partition to one actor (see `_run_partition`).

    Returns:
        One result per partition, in partition order.
    """
    from batcher.config import active_config

    if isinstance(concurrency, tuple):
        lo, hi = concurrency
    else:
        from batcher.ml.gpu import gpu_aware_pool_default

        default_pool = gpu_aware_pool_default(
            num_gpus, workers, len(partitions), accelerator_type, resources=resources
        )
        lo = hi = _resolve_pool_size(concurrency, len(partitions), default_pool)
        # Never more actors than partitions to feed them: each is a full model load. Only an
        # auto-resolved size, never an explicit `concurrency`.
        if concurrency is None:
            lo = hi = max(1, min(hi, len(partitions)))
    # A first, unmeasured run starts at one actor per device and fills the devices from
    # the model's measured footprint once it has loaded (`_resident_pool_for`). Without
    # this, run 0 of every new pipeline is the unpacked configuration the measured loop
    # exists to replace — which for a single-shot job is the only configuration it ever
    # gets. Zero (no cold fill) as soon as anything has been measured, and for an
    # explicit `concurrency`, which is the caller sizing their own pool.
    cold_devices = _cold_start_devices(hub, plan, concurrency, num_gpus)
    if cold_devices:
        lo = hi = max(1, cold_devices)
    # An actor reserves no core (`_gpu_options`), so its grant says nothing about its width:
    # the pool's actors divide the fleet between them, as a CPU aggregate pool's do.
    launch = functools.partial(launch, cfg_json=engine_config_json(_agg_actor_width(hi)))
    keeps_actors = write_spec is None and (
        active_config().distributed.warm_inference_pools or _INFERENCE_POOLS.get() is not None
    )
    with _pool_beside_fleet(plan0, opts, hi, keeps_actors) as (inside, width):
        lo, hi = min(lo, width), min(hi, width)
        results, gpu_util, gpu_vram = _run_sized_pool(
            plan0, partitions, opts, lo, hi, cold_devices, write_spec, launch, inside
        )
    _record_gpu_feedback(hub, plan, gpu_util, gpu_vram, _actors_per_device(hi, num_gpus))
    return results


def _run_sized_pool(
    plan0, partitions, opts, lo, hi, cold_devices, write_spec, launch, inside: dict | None
):
    """Run `partitions` on a pool of `lo` to `hi` actors with the lifetime this stage allows.

    `inside` is `_pool_beside_fleet`'s placement. Returns what `_drive_actor_pool` does.
    """
    # Pick the pool lifetime: an explicit `resident_inference_pools()` scope (query
    # lifetime) wins; else the SESSION-warm registry when `warm_inference_pools` is on
    # (model loads once per session, reused across `collect()`s — the 2x win on repeated
    # / iterative / cold-start-bound inference); else the per-call pool with autoscaling +
    # preemption recovery (spawned and killed each call, the historical default).
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime import recovery_policy

    scope = _INFERENCE_POOLS.get()
    warm = active_config().distributed.warm_inference_pools
    if write_spec is not None or inside is not None:
        # A writing stage builds its actors with the sink bound in, so it cannot borrow a
        # pool from the session-warm / resident registries (those actors were built to
        # RETURN batches), and actors inside a fleet end with it. Use the per-call pool,
        # which also carries preemption recovery.
        with _write_attempts(write_spec) as (policy, once):
            opts = inside or opts
            once_opts = {**opts, "max_task_retries": 0} if once else opts
            return _drive_actor_pool(
                plan0, partitions, once_opts, lo, hi, policy, write_spec, launch
            )
    if scope is not None:
        return _run_scoped_pool(plan0, partitions, opts, lo, hi, scope, cold_devices, launch)
    if warm:
        return _run_warm_pool(plan0, partitions, opts, lo, hi, cold_devices, launch)
    return _drive_actor_pool(plan0, partitions, opts, lo, hi, recovery_policy(), launch=launch)


def _spec_sink(write_spec: dict):
    """The sink a `write_spec` names, built as each worker builds it."""
    from batcher.io.sink import SINKS

    return SINKS.get(write_spec["fmt"])(**(write_spec.get("sink_kwargs") or {}))


def _write_attempts(write_spec: dict | None):
    """`write.shard_attempts` for a stage that writes, the configured recovery for one that maps."""
    from batcher.dist.executors.ray_runtime import recovery_policy
    from batcher.dist.executors.write import shard_attempts

    if write_spec is None:
        return contextlib.nullcontext((recovery_policy(), False))
    return shard_attempts(_spec_sink(write_spec), write_spec["path"])


@contextlib.contextmanager
def _map_launcher(
    plan, plan0, partitions, opts: dict, env, hub=None, write_spec=None, once: bool = False
) -> Iterator[tuple[Callable[[int], Any], float]]:
    """How a stage of stateless map tasks submits each partition.

    Args:
        plan: The pipeline, which weighs how heavy a row is.
        plan0: The same pipeline over the worker's single input.
        partitions: One descriptor per task.
        opts: The stage's accelerator options (`_gpu_options`).
        env: The scheduling envelope, if any.
        hub: The metadata hub, for the learned CPU share.
        write_spec: The sink bound into each task, if the stage writes.
        once: Whether Ray must not run a task again by itself.

    Yields:
        `(launch, task_cpus)`: submit partition `idx`, and the smallest CPU share of any task.
    """
    from batcher.dist.executors.write import ONE_RUN

    # Skew-aware adaptive CPU: each stateless task requests a CPU share sized to its
    # own partition's data (x the plan's compute weight) — fractional for a tiny
    # partition (packed many-per-core), several cores for a large one. A heavier
    # (skewed) partition therefore gets proportionally more CPU than its peers.
    planned = _adaptive_task_cpus(partitions, plan)
    learned = _learned_weight_factor(plan, hub)
    # A held shuffle fleet reserves the cluster's whole CPU capacity, and these tasks
    # are submitted outside it — so they are unplaceable, not merely slow.
    # An accelerator task asks for no core (`opts`), so a fleet of cores is not in its way.
    needed = opts.get("num_cpus", learned * max(planned, default=1.0))
    with _placeable_scheduling(needed) as placeable:
        # Resolve SPREAD vs Ray's locality-aware DEFAULT against the live cluster: SPREAD
        # only where these right-sized (often sub-node) tasks would otherwise pack onto one
        # node and idle the rest, DEFAULT (restoring argument locality) when packing isn't a
        # risk or the cluster is large enough that DEFAULT's balancing suffices. On a
        # heterogeneous cluster this also keeps a CPU-only map fleet off GPU nodes.
        # `placeable` is empty unless the cluster is full, and then it *replaces* the
        # SPREAD/DEFAULT choice below: a strategy that cannot be scheduled is not a
        # placement preference to be balanced against, it is the whole question.
        if placeable:
            # Ray checks a task's WHOLE request against a SINGLE bundle, so a share sized to a
            # node does not merely queue inside an envelope-sized fleet, it raises at submit:
            # `Cannot schedule _map_udf_task ... {'CPU': 16.0} cannot fit into any bundles ...
            # [{'CPU': 8.0}, ...]`. The query fails rather than running slowly, which is the
            # opposite of what this fallback is for. `fleet_task_headroom` is the CPU those
            # bundles actually keep unclaimed for these tasks, so it is the ceiling.
            planned = _clamped_to_fleet_bundles(planned, placeable)
        elif "num_cpus" not in opts:
            planned = _planned_beside_a_fleet(planned, learned)
        shares = _reserved_shares(planned, learned)
        sched = placeable or _map_scheduling_options(env, shares)
        costs = TaskCosts()
        plan_ref = _shared_arg(plan0)
        cfg_for = _engine_config_cache()

        def _launch(idx):
            # Intra-task workers = this task's planned CPU share (>=1); cluster-wide
            # parallelism is the many tasks, not a full-width pool inside each one.
            workers = max(1, round(planned[idx]))
            # Ship the DRIVER's engine config, with the engine's rayon width pinned to this
            # task's own CPU grant. Every other distributed operator does this; the map path
            # did not, so a worker fell back to its own `active_config()` — whose
            # `parallelism: 0` means "use every core on this box". Dozens of concurrent map
            # tasks on a 16-core node each opened a 16-thread pool: hundreds of threads
            # thrashing 16 cores, and the session config (morsel size, memory budget)
            # silently ignored on every distributed scan.
            # The skew-adaptive share is the CPU-only task's grant. An *accelerator* task's
            # grant comes from `opts` instead (zero — see `_gpu_options`), so `opts` is
            # applied after it rather than before: spelling the share last overrode the
            # accelerator zero and put a custom-resource stage (a TPU/Trainium task, which
            # takes this branch because it wants no actor pool) back behind the CPU
            # reservation the zero exists to escape.
            retries = ONE_RUN if once else {}
            task = {"num_cpus": shares[idx], **opts, **sched, **retries}
            return costs.submit(
                lambda: _map_udf_task.options(**task).remote(
                    plan_ref, partitions[idx], workers, cfg_for(planned[idx]), write_spec, idx
                ),
                planned[idx],
            )

        # `task_cpus` is the smallest share any of these tasks asks for, so the
        # submit-ahead window counts tasks rather than cores. A stage of many small
        # partitions runs several tasks per core, and a cores-derived window would cap
        # its concurrency at a fraction of what the cluster can hold.
        yield _launch, min(shares) if shares else 1.0
        # Reached only when the stage finished: a failed one's survivors are the easy tasks.
        _record_task_load(hub, plan, costs)


def _distributed_map(
    plan: LogicalPlan,
    sources: list[Source],
    workers: int,
    hub=None,
    *,
    preserve_order: bool = False,
    write_spec: dict | None = None,
    cluster_by: tuple[str, ...] | None = None,
):
    """Run a linear map/inference pipeline across Ray workers, one partition each.

    With `write_spec` each worker writes its own output shard to the sink and returns only
    `WrittenFile` locators, so the function returns a merged `WriteManifest` instead of a
    `pa.Table` and the post-inference result never lands on the driver. Without it the
    per-partition batches are gathered and concatenated as before.

    When a `hub` is supplied and the pipeline used a GPU actor pool, the measured
    GPU utilization is recorded so the next run's `num_gpus` request can adapt.

    `preserve_order` partitions the source into contiguous source-ordered runs so the
    partition-index-assembled output reproduces the source's global row order. Callers that
    slice or number that output (distributed `LIMIT`, `with_row_index`) require it; the
    default load-balanced assignment is fine for every order-independent map/scan.

    `cluster_by` assigns whole clustering groups, so no two splits sharing a value in those
    columns land on different partitions. That is what lets `plan` be a **breaker** -- an
    `Aggregate`, a `Distinct`, a partitioned `Window` -- rather than only a map: with every
    group whole inside one partition, running the breaker per partition and concatenating is
    the complete result, and no exchange is needed. See
    `dist/executor.py::_partition_aligned_aggregate`."""
    _ensure_ray(workers)
    plan0, sid = _relabel_single_source(plan)
    # The stage below may have been a sort, and its order is part of the answer.
    preserve_order = preserve_order or getattr(sources[sid], "ephemeral", False)
    num_gpus, wants_pool, concurrency, accelerator_type, resources = _map_resources(plan)
    # Carbonite's scheduling envelope carries the *adapted* GPU request (the raw
    # `map_batches(num_gpus=...)` tag tuned by measured utilization). When present it
    # is authoritative, so the per-task `.options(num_gpus=...)` uses the adapted value.
    from batcher.dist.executors.ray_runtime import current_envelope, gather_map_results

    env = current_envelope()
    if env is not None and num_gpus > 0:
        num_gpus = env.num_gpus
    if env is not None and env.accelerator_type is not None:
        accelerator_type = env.accelerator_type

    # Data/compute-driven task count: a tiny source → a few tasks; a large one → ~one task
    # per core; a (single-threaded) UDF → more tasks (the way to parallelize it). The GPU
    # actor-pool path keeps the worker count (its pool size, not the CPU task count) —
    # `partition_descriptors` row-balances those partitions across every worker, so a source
    # arriving as one large batch fans out evenly (one balanced slice per GPU actor) instead
    # of landing whole on worker 0.
    n_parts = (
        _pool_partition_count(workers, num_gpus, accelerator_type, resources, concurrency)
        if wants_pool
        else _adaptive_partition_count(sources[sid], plan, workers, hub)
    )
    proj, pred = _scan_pushdown(plan0)

    # The partition count goes in as `max_partitions`, NOT as the worker count, and the two
    # are not interchangeable: `_scan_splits` coalesces adjacent row-groups to
    # `_SPLIT_TARGET_BYTES` only while the result still holds `workers x _SCAN_PREFETCH`
    # splits, so passing a compute-derived partition count there sets a floor no large read
    # can meet and silently disables coalescing. Measured on TPC-H sf100 `lineitem`: this
    # route planned **4,902** splits where `flight_aggregate` — same query, same projected
    # column, and this same idiom — planned **2,494**, i.e. twice the object-store requests
    # for the same bytes. `partition_descriptors` takes `max(workers, min(max_partitions,
    # len(splits)))`, so the descriptor count is unchanged; only the split *shape* is.
    def _partition(fanout: int, most: int | None) -> list[dict]:
        return partition_descriptors(
            sources[sid],
            fanout,
            projection=proj,
            predicate=pred,
            preserve_order=preserve_order,
            cluster_by=cluster_by,
            max_partitions=most,
        )

    from batcher.dist.executors.write import plan_write_shards

    if write_spec is None:
        partitions = _partition(workers, n_parts)
    else:
        partitions = plan_write_shards(
            _partition,
            workers,
            n_parts,
            sink=_spec_sink(write_spec),
            path=write_spec["path"],
            partition_by=write_spec.get("partition_by"),
            layout=write_spec.get("layout"),
            resume=bool(write_spec.get("resume")),
        )
        # A `num_files` layout names a total across the whole write, so each shard needs to
        # know how many shards it is one of before it can take its share of that budget.
        # Only knowable here, where the partition count is decided.
        write_spec = {**write_spec, "shards": len(partitions)}

    opts = _gpu_options(num_gpus, accelerator_type, resources)
    if wants_pool:
        results = _run_pool_stage(
            plan,
            plan0,
            partitions,
            opts,
            workers,
            hub,
            num_gpus=num_gpus,
            accelerator_type=accelerator_type,
            resources=resources,
            concurrency=concurrency,
            write_spec=write_spec,
        )
    else:
        with (
            _write_attempts(write_spec) as (policy, once),
            _map_launcher(plan, plan0, partitions, opts, env, hub, write_spec, once) as (
                launch,
                task_cpus,
            ),
        ):
            results = gather_map_results(
                launch, len(partitions), policy=policy, task_cpus=task_cpus, stage="map"
            )

    if write_spec is not None:
        # Only locators and each shard's schema came back. Merging the locators is a
        # commutative concat, so partition order does not matter and a recomputed shard
        # replaces its own deterministic file. The schema is the plan's output type, identical
        # across shards, so the first one that reported is the answer — and it is what saves
        # the driver from re-deriving it by running the UDF on itself (`_write_udf_output`).
        from batcher.io.manifest import WriteManifest

        written: list = []
        out_schema = None
        for shard in results:
            if not shard:
                continue
            files, schema = shard
            written.extend(files)
            if out_schema is None:
                out_schema = schema
        return WriteManifest(tuple(written), schema=out_schema)

    batches: list[pa.RecordBatch] = []
    for r in results:
        if r:
            batches.extend(r)
    _record_source_rows(hub, sources[sid], plan, sum(b.num_rows for b in batches))
    # A task whose rows all filtered away returns one zero-row batch, not nothing, because
    # that batch is the only record of what the UDF emits (`_udf_output`). It holds no
    # value, so once any task returned rows it is dropped rather than reconciled, and the
    # union below sees exactly the batches that carry data.
    carriers, batches = batches[:1], [b for b in batches if b.num_rows]
    if not batches:
        # A pipeline whose filter matched nothing still has a schema, and the single-node
        # path returns it. Returning a *column-less* table here made `distributed ==
        # single-node` false for every empty result — and broke any caller that went on to
        # select a column or concat with a non-empty batch. The plan states it where it
        # can; a UDF's output type is known only once it has run, so its first task's
        # zero-row output answers instead, which is the schema single-node returns too.
        schema = plan.available_schema()
        if schema is not None:
            return pa.Table.from_batches([], schema=schema.arrow)
        return pa.Table.from_batches([], schema=carriers[0].schema) if carriers else pa.table({})
    # Reconcile a UDF whose output schema drifts across partitions (e.g. one partition's
    # rows carry extra fields) to one union schema, so the gather concatenates instead of
    # failing — the same schema-drift tolerance the single-node path gives.
    from batcher.io.schema.evolution import note_dropped_columns, reconcile_batches

    note_dropped_columns(batches, context="map_batches (distributed)")
    return pa.Table.from_batches(reconcile_batches(batches))


def _shared_arg(value):
    """`value` as one object-store entry every task of this stage shares, not per-task bytes.

    A Ray task argument is serialized **once per `.remote()` call**. The map plan is the same
    object for every partition and it is not small — it carries the cloudpickled UDF, which for
    an ML stage closes over a tokenizer, a config, or a model handle. So the driver paid a full
    pickle of it per partition, on the one thread that also has to submit every task: measured
    at 128 partitions on this cluster, 233 ms of a 2,244 ms query (10%) went into submission
    alone, and that term is linear in the fan-out. The byte-bounded partitioning above
    deliberately produces *thousands* of partitions on a large scan, where the same term would
    dominate the query outright.

    Putting it once hands every task a reference instead: one serialization, one object-store
    copy fetched at most once per node, and Ray dereferences it into the task's argument so no
    task body changes. Falls back to the value itself if `ray.put` is unavailable (a stubbed
    Ray in a unit test), which is exactly the previous behaviour.

    **The size of the payload is the whole justification, so do not extend this to the shuffle
    map barrier**, which passes a JSON `map_ir` per source rather than a pickled UDF. Measured
    on this cluster at 512 submissions of a 210-byte argument: by-value 95 / 123 / 69 ms
    against by-reference 87 / 124 / 91 ms over three alternating rounds — indistinguishable.
    A first, unrepeated measurement showed 201 ms against 71 ms and looked like a 2.8x win; it
    was the first batch of submissions paying one-time costs, and running the two orders
    alternately is what showed it. The win here is real because a cloudpickled tokenizer is
    orders of magnitude larger, not because `.remote()` dislikes arguments.
    """
    try:
        import ray

        return ray.put(value)
    except Exception as exc:  # an optimization, never a requirement
        note_suppressed("dist", "share the map plan through the object store", exc)
        return value


def _engine_config_cache():
    """A memoized `engine_config_json(share)` for one stage's task submissions.

    The map path sizes each task's CPU grant from its own partition, so the config has to be
    rebuilt per *distinct share* — but not per *task*. `engine_config_json` re-serializes the
    active config and round-trips it through `json.loads`/`json.dumps` on every call, and the
    shares repeat heavily (every same-sized partition asks for the same grant; on a balanced
    scan they are all identical). Caching within the stage keeps the config exactly as
    per-task-correct as before while paying for it once per distinct value.
    """
    cache: dict[float, str] = {}

    def cfg_for(share: float) -> str:
        cached = cache.get(share)
        if cached is None:
            cached = cache[share] = engine_config_json(share)
        return cached

    return cfg_for


def _record_source_rows(hub, source, plan: LogicalPlan, rows: int) -> None:
    """Persist a run's measured total rows for `source` so the next run's partition count can
    seed from it when the footer count is unknown. Best-effort; never breaks a query.

    **Only when `plan` emits one row per source row.** What is measured here is the plan's
    output, and writing that down under the *source's* identity claims it is the source's
    size — true for a projection or a sort, false for everything that resizes. The executor
    runs plenty that does: a filtered scan, a per-partition `Limit`, a fixed-count `Sample`,
    a per-partition `Distinct(limit=k)`. Each recorded a number far below the source's real
    row count, and `_adaptive_partition_count` seeds the *next* run from it — so a
    billion-row table that once answered a `distinct().limit(10)` came back sized for forty
    rows, ran on one worker, and recorded a smaller number again. The dispatcher withholds
    the hub by hand at six call sites to avoid exactly this; `preserves_source_row_count` is
    that rule stated once, so a call site that forgets is no longer a silent perf cliff.

    Noted rather than suppressed: a failed write is indistinguishable from a source that has
    never run, so the partition count silently keeps falling back to the blunt cluster-fill
    worker count on every future run, forever, with nothing saying why."""
    if not preserves_source_row_count(plan):
        return
    try:
        from batcher.dist.adaptive_sizing import record_partition_rows

        record_partition_rows(_learning_hub(hub), source.identity(), rows)
    except Exception as exc:  # a learned write must never break a query
        note_suppressed("dist", "record measured source rows", exc)


def _record_task_load(hub, plan: LogicalPlan, costs: TaskCosts) -> None:
    """Learn how much of its planned CPU this stage's UDF used. Never breaks a query."""
    key = _udf_key(plan)
    if key is None:
        return
    from batcher.dist.adaptive_sizing import record_task_load

    try:
        record_task_load(_learning_hub(hub), key, costs.finished())
    except Exception as exc:
        note_suppressed("dist", "record a map stage's CPU use", exc)


def _spread_helps(shares: list[float]) -> bool:
    """Whether SPREAD genuinely beats Ray's locality-aware DEFAULT for these map tasks.

    True only when packing is a real risk on a modest cluster: below `map_spread_node_cap`
    nodes (past it SPREAD's per-node scan is itself the scheduler bottleneck, and DEFAULT's
    utilization balancing already spreads load), more tasks than nodes (so stacking would
    actually idle nodes), and a mean per-task CPU share small enough
    (< `map_spread_pack_share`) that DEFAULT would pack many onto one node. A single-node
    cluster returns False (SPREAD == DEFAULT there — skip the spread bookkeeping). Falls
    back to True on an unreadable topology, preserving the prior unconditional-SPREAD
    behavior when the cluster shape can't be read.
    """
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime.scaling import alive_node_count

    dc = active_config().distributed
    nodes = alive_node_count()  # snapshot-aware; 0 on unreadable topology
    if nodes == 0:
        return True  # topology unreadable → keep the old SPREAD behavior
    if nodes <= 1 or nodes >= dc.map_spread_node_cap:
        return False
    n_tasks = len(shares)
    if n_tasks <= nodes:
        return False  # at most one task per node under DEFAULT anyway — no packing risk
    mean_share = sum(shares) / n_tasks if shares else 1.0
    return mean_share < dc.map_spread_pack_share


def _map_scheduling_options(env, shares: list[float]) -> dict:
    """Ray `.options(...)` scheduling-strategy fragment for stateless map/agg tasks.

    Resolves SPREAD vs Ray's locality-aware DEFAULT against the live cluster (config
    `map_spread`): ``"always"`` forces SPREAD (the historical unconditional behavior),
    ``"never"`` forces DEFAULT, ``"auto"`` (default) keeps SPREAD only where
    `_spread_helps` finds packing to be a real risk and otherwise uses DEFAULT
    (locality-aware: prefers nodes already holding the task's args, then low utilization).
    An explicit ``STRICT_SPREAD`` envelope preference always forces SPREAD. When the
    envelope asks to stay off GPU nodes, a hard CPU-only node selector is merged in (a
    no-op unless the cluster opts in and can host the fleet), and a spot-capacity label
    selector is merged in on a mixed fleet that opted into capacity-aware placement (a
    no-op otherwise) — these tasks recompute from their partition descriptor, so a
    reclamation costs a resubmission rather than the stage. Returns `{}` for DEFAULT
    with no selector. Placement never changes which rows a partition holds, so the result
    is identical for any choice.
    """
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime import node_class_selector, task_event_options
    from batcher.dist.executors.ray_runtime.fabric.market import capacity_selector
    from batcher.plan.resource import CAPACITY_SPOT

    mode = active_config().distributed.map_spread
    if env is not None and env.placement_strategy == "STRICT_SPREAD":
        opts: dict = {"scheduling_strategy": "SPREAD"}
    elif mode == "always":
        opts = {"scheduling_strategy": "SPREAD"}
    elif mode == "never":
        opts = {}
    else:
        opts = {"scheduling_strategy": "SPREAD"} if _spread_helps(shares) else {}
    if env is not None and shares:
        mean_share = sum(shares) / len(shares)
        sel = node_class_selector(env.prefer_cpu_only_nodes, len(shares), mean_share)
        if sel:
            opts["resources"] = {**opts.get("resources", {}), **sel["resources"]}
        # These tasks are stateless and idempotent — `gather_map_results` resubmits one whose
        # worker died, from the same durable partition descriptor — so they are exactly the
        # work spot capacity is for, whatever the fleet-level envelope says. Asked for by name
        # rather than read off the envelope, which carries the *shuffle* fleet's preference.
        opts.update(capacity_selector(CAPACITY_SPOT, workers=len(shares), num_cpus=mean_share))
    # The widest stage in the engine, and the one whose per-task Ray events cost most. A
    # no-op below the configured fan-out cap, which ordinary queries never reach.
    opts.update(task_event_options(len(shares)))
    return opts


def _placeable_node_cores() -> float:
    """Max CPUs a single task may request and still be placeable on every node — the
    smallest *worker* node's core count (so a multi-CPU task fits anywhere). Falls back to
    the driver's cpu count when topology is unavailable.

    Read from the shared topology snapshot rather than from `ray.nodes()` here, which is a
    correction as well as a saving. The local read counted the Ray head and the nodes Ray is
    draining, neither of which a map task is placed on, so a head narrower than the fleet
    capped every task at the head's width — and it went to the GCS on every call, outside the
    snapshot (`topology_scope`) and the 50 ms window every other topology reader shares.
    """
    try:
        cores = int(cluster_topology().get("min_node_cpus", 0.0))
    except Exception as exc:
        note_suppressed("dist", "read cluster node CPU counts", exc)
        cores = 0
    return float(cores) or float(available_cpu_count())


def _cluster_cores() -> float:
    """Total schedulable CPUs across alive nodes (the cap on useful task parallelism).

    Worker-eligible and snapshot-aware, for the reasons on `_placeable_node_cores`: the head's
    cores are not parallelism this stage can use, and the count is asked for three times per
    query (the fan-out cap, the fleet fill, the actor width).
    """
    try:
        cores = int(cluster_topology().get("cpus", 0.0))
    except Exception as exc:
        note_suppressed("dist", "read cluster CPU capacity", exc)
        cores = 0
    return float(cores) or float(available_cpu_count())


def _learning_hub(hub=None):
    """The MetadataHub to read learned sizing from: the one threaded in, else the
    process-wide default (the same store Core records feedback to).

    `default_hub` does not raise: a metadata backend that cannot be opened degrades to an
    in-process store inside it, so there is nothing to catch here."""
    if hub is not None:
        return hub
    from batcher.core import default_hub

    return default_hub()


def _udf_key(plan: LogicalPlan) -> str | None:
    """The identity a map pipeline's CPU use is learned under, or `None` when it has none.

    Its `map_batches` functions by their cross-run names (`udf_cost_key`), because they are
    what the stage's cores are spent on. `None` for a plain scan, whose busy cores say how
    fast its storage answered, and for a function with no stable name.
    """
    keys = [udf_cost_key(fn) for fn in _pipeline_functions(plan)]
    return "|".join(keys) if keys and None not in keys else None


def _learned_weight_factor(plan: LogicalPlan, hub=None) -> float:
    """The share of its planned cores `plan`'s UDFs were measured to need, or 1.0 when cold."""
    from batcher.dist.adaptive_sizing import learned_cpu_weight_factor

    return learned_cpu_weight_factor(_learning_hub(hub), _udf_key(plan)) or 1.0


def _source_total_rows(source) -> int | None:
    """Total rows of a splittable source from footer-derived split counts (no data I/O),
    or `None` when it can't be known cheaply (an in-memory/iterator source)."""
    try:
        splits = source.splits()
    except Exception as exc:
        note_suppressed("dist", "read a source's splits for its row count", exc)
        return None
    total = 0
    for s in splits:
        rows = getattr(s, "rows", None)
        if rows is None:
            return None  # a split with no cheap count → don't guess
        total += rows
    return total if splits else None


def _scan_pushdown(plan0: LogicalPlan) -> tuple[list[str] | None, dict | None]:
    """The projection + predicate a relabeled map plan's scan can read straight from storage.

    `_relabel_single_source` rewrites the sub-plan's scan to source 0, so the analysis is
    keyed on 0. The shuffle operators (join, aggregate, sort) have always pushed this down;
    the map/UDF path did not, so every task read **every column** of its partition and let the
    plan's `Project` throw the rest away. For the pipeline the ML/inference path is built on —
    a UDF over one or two columns of a wide table — that is the whole table pulled from object
    storage, per task: on TPC-H sf10 `lineitem`, 16 columns fetched to use 1.

    `(None, None)` (the analysis can't run) keeps the read-everything behavior, which is
    always correct — this only ever narrows what is read, never what is computed.
    """
    return source_pushdown(plan0, 0)


# When a shuffle-free plan is worth the parallelism it gives up. Grouping a partition's splits
# into one assignable unit is the only thing the aligned plan costs, and it costs nothing at all
# for a reader that already splits one-per-partition; it bites for a file-per-split reader
# (Delta, Iceberg), where a partition is many files and the group is one.
#
# **Two conditions, because one is not enough**, and the second was found by measuring rather
# than reasoning. `benchmarks/internals/partition_aligned.py --sweep` varies the partition count
# against a fixed 8-worker fleet, forcing the aligned path so the losing cases are visible.
# Writing `A` for the aligned plan's tasks, `min(groups, workers)`, and `S` for what the shuffle
# would have had, `min(splits, workers)`:
#
#     reader                parts=1        2        4        8       16
#     Hive tree (S == A)      0.95x    1.33x    2.35x    4.44x    4.10x
#     Delta, 4 files/part     0.62x    1.30x    2.44x    2.69x    2.64x
#
# The two losses are the two rows where **A is 1**: the whole query runs on one worker. And a
# ratio cannot see that, which is the trap. Delta at one partition has `A/S = 1/4` and loses
# 1.6x; Delta at two has `A/S = 2/8`, the *same* quarter, and wins 1.3x. A rule written on the
# ratio alone accepts the regression.
#
# So: at least two tasks, and at least a quarter of what the shuffle would have run. The first
# rules out the serial plan; the second keeps a two-partition table off a five-hundred-worker
# fleet, which the sweep's fixed width cannot reach but arithmetic can. Every measured point
# above is decided correctly by the pair. (An earlier rule demanded full retention, `A >= S`,
# which threw away the measured 2.35x and every Hive case; the one before that was the ratio
# alone, which accepted the 0.62x.)
_MIN_ALIGNED_TASKS = 2
_MIN_PARALLELISM_RETENTION = 4


def _source_clustering_columns(source) -> tuple[str, ...]:
    """What `source` says its splits will hold constant, without planning a read.

    The source-level form of the split protocol's `clustering_columns`, and deliberately the
    same name: a source answers what its own splits will declare. Note this is *not*
    `SourceStatistics.partition_keys`, which reports every partition column a table has —
    a nested ``year=/month=`` tree answers ``(year, month)`` there and ``(year,)`` here,
    because the year is what a split holds constant.

    Duck-typed rather than required of `Source`: a connector that cannot answer cheaply simply
    does not declare the method, and is treated as unclustered — which costs a missed
    optimization, never a wrong answer.
    """
    fn = getattr(source, "clustering_columns", None)
    if not callable(fn):
        return ()
    try:
        return tuple(fn())
    except Exception as exc:  # a source that cannot answer declares nothing
        note_suppressed("dist", "read the source's declared clustering", exc)
        return ()


def scan_clustering_for(plan: LogicalPlan, sources, workers: int, hub=None) -> tuple[str, ...]:
    """The columns the split set a `_distributed_map(plan, ...)` read would use is exactly
    value-partitioned by — the storage layout's own answer to "what is this already
    partitioned on".

    A partitioned table — a Hive directory tree, a Delta or Iceberg table — reads splits that
    each hold their partition columns constant. Grouping those splits by value and assigning
    whole groups (`cluster_by`) puts every row with a given value on one worker, which is
    exactly what a shuffle by those columns would have arranged. This function reports the
    columns for which that holds; `io.splits.declared_clustering` is what checks that every
    split in the set agrees on them, because the failure mode of over-claiming is a group
    reported twice as two partial finals — a wrong answer at cluster scale and green on one
    node.

    The split set is planned with the **same** arguments `_distributed_map` will use — the
    same partition count from `_adaptive_partition_count`, the same pushed projection and
    predicate — so the set inspected here is the set the read will get, not a lookalike. That
    is what makes this a fact rather than a forecast; do not simplify it to a fixed count.

    Args:
        plan: The single-source sub-plan the map stage would run per partition.
        sources: The query's bound sources.
        workers: The fleet width. Bounds both plans' parallelism, so it is what the
            retention test is measured against.
        hub: The metadata hub, only so the partition count matches the executor's.
        min_splits: Report no clustering below this many splits. A caller skipping an
            exchange trades the shuffle away for the read's own parallelism, and a table
            whose whole content sits in three directories has three tasks' worth of it — so
            a fleet wider than the layout is better served by shuffling. One (the default)
            means "any layout will do"; a scheduler passes its fleet width.

    Returns:
        The clustering columns, or an empty tuple when the read guarantees none.
    """
    from batcher.dist.executors.partition_io._sources import _scan_splits
    from batcher.io.splits import declared_clustering, group_by_clustering

    ids = scanned_source_ids(plan)
    if len(ids) != 1:
        return ()
    sid = next(iter(ids))
    if sid >= len(sources):
        return ()
    # Ask the source whether a layout exists at all, BEFORE planning a read to find out. A
    # split plan over a large dataset is real driver time -- measured at 25 ms for 500 flat
    # Parquet files, and it scales with the file count -- and on a source that is not
    # partitioned every millisecond of it is thrown away. Every source answers this from
    # metadata it has already loaded: one memoized directory listing, the replayed Delta log,
    # the Iceberg table's own spec. A necessary condition only; the split set is still checked.
    if not _source_clustering_columns(sources[sid]):
        return ()
    plan0, _ = _relabel_single_source(plan)
    proj, pred = _scan_pushdown(plan0)
    n_parts = _adaptive_partition_count(sources[sid], plan, workers, hub)
    try:
        splits = _scan_splits(sources[sid], n_parts, pred, proj)
    except Exception as exc:  # a source that cannot plan splits guarantees no clustering
        note_suppressed("dist", "read the source's split layout", exc)
        return ()
    groups = group_by_clustering(splits)
    if groups is None:
        return ()
    # The GROUP count, not the split count, is the parallelism a clustered read can supply: a
    # value cannot be in two places, so however many files a partition holds, it is one task's
    # worth of assignment. Weigh what that gives up against what the shuffle would have had --
    # both capped by the fleet, since neither plan can use more workers than exist -- and
    # decline when too much of it goes. See `_MIN_PARALLELISM_RETENTION` for the measurements.
    fleet = max(1, workers)
    aligned_tasks = min(len(groups), fleet)
    shuffled_tasks = min(len(splits), fleet)
    if aligned_tasks < min(_MIN_ALIGNED_TASKS, shuffled_tasks):
        return ()  # a serial plan, where the shuffle had more than one task to spend
    if aligned_tasks * _MIN_PARALLELISM_RETENTION < shuffled_tasks:
        return ()
    return declared_clustering(splits)


#: How many cores a map task should be, when there is enough data to choose. The parallelism
#: term is clamped to `cluster_cores / this` rather than to the core count itself, because a
#: task is not a core: `_map_udf_task` sets its intra-task `num_workers` from its CPU share,
#: so N tasks of 4 cores and 4N tasks of 1 core buy the same threads — and the first buys them
#: with a quarter of the dispatch, descriptor decoding, engine setup and worker acquisition.
#: The table in `_adaptive_partition_count` measured that on a 128-core fleet (32 tasks x 4 CPU
#: won at every UDF weight, i.e. cores/4), and it reproduces on this 1,024-core one: forcing
#: 256 partitions (= 1,024/4) against the 301 the unclamped term asks for runs the sf100 heavy
#: UDF pipeline in 1,345/1,382 ms against 1,662/1,758 ms.
_TARGET_TASK_CPUS = env_int("BATCHER_TARGET_TASK_CPUS", 4, floor=1)


def _widest_useful_fan_out(task_cpus: float | None = None) -> int:
    """The most units worth cutting the *rows* into — the fleet at one unit's width.

    `task_cpus` is how wide one working unit actually is, defaulting to `_TARGET_TASK_CPUS`
    because a stateless map task reserves about that. **An actor pool is not that width.**
    `_agg_actor_width` gives a CPU map/aggregate actor `cluster cores / pool size` threads
    (16 here), so sizing its row fan-out at 4 cuts four times more partitions than there are
    working units and pays the per-partition dispatch, transfer and fold four times over —
    measured at 70-79 ms on a sweep whose whole remaining gap to 10x was ~68 ms.

    Only the parallelism term is clamped by this. The byte term is a **memory bound** and
    must stay free to ask for more (see `_byte_partition_count`): a source that needs 4,096
    tasks to keep one task's input under budget still gets them, because the alternative is
    an OOM rather than a slow query. That is what makes widening this safe where forcing the
    count outright was not: the earlier arm that set the count to the worker width bypassed
    the bound and quadrupled per-partition memory, and this cannot, because the bound is
    applied as a `max` after it.
    """
    return max(1, int(_cluster_cores() // max(1.0, float(task_cpus or _TARGET_TASK_CPUS))))


def _adaptive_partition_count(source, plan, fallback: int, hub=None, task_cpus=None) -> int:
    """How many tasks to split a map/scan source into — data- and compute-driven.

    Two independent terms, taken as a **maximum**, because they answer different questions
    and only one of them may be traded away for the other:

    * *Parallelism* — `ceil(total_rows / rows_per_cpu)`, clamped to the cluster's core count.
      A tiny source runs as a few (even one) tasks; a large one fans out until a task holds
      about `rows_per_cpu` rows. More tasks than cores buys nothing, so the clamp is right.
    * *Memory* — `_byte_partition_count`, the count that holds one task's input to
      `target_bytes_per_task`. This one is a **bound, not a preference**, and the core clamp
      must not apply to it: `min(max(rows_term, bytes_term), cluster_cores)` would discard
      the byte term for any source bigger than `cores x target_bytes_per_task`,
      which is precisely the range it exists for. A 1 TB scan on this 128-core cluster asked
      for 4,096 partitions and got 128 — **8 GiB per task against a 256 MiB budget, growing
      linearly with the data**. That is not a slow query; it is an OOM, and it arrives exactly
      when the shape the byte term was added for (a wide multimodal scan) gets large.

    `min(n, len(splits))` still caps both: a task with no split to read is not a task.

    **Neither compute weight belongs in this count** — not `_MAP_COMPUTE_WEIGHT` and not the
    learned CPU factor. Both describe how *heavy* a row is, which decides how much CPU a task
    should reserve (`_adaptive_task_cpus`), not how many tasks there are. Multiplying the count
    by them instead made every task correspondingly *smaller*, and the two errors compounded:
    the learned factor's [0.25, 1.0] range cancelled the fixed 4.0 outright, so a map measured
    as IO-bound quietly ran a quarter of the tasks next run.

    Fewer, wider tasks are also simply faster here, which is the part that is easy to get
    backwards. The old docstring justified the multiplier by claiming a per-batch UDF is
    "single-threaded per task" — but `_map_udf_task` sets its intra-task `num_workers` from
    the very CPU share this weight inflates, so a 4-core task runs the UDF four ways. The two
    arrangements buy the same total threads; one buys them with a quarter of the dispatch,
    descriptor decoding, engine setup and worker acquisition. Measured on this cluster over
    64 M rows, best of three, wall-clock:

    | UDF cost/row | 32 tasks x 4 CPU | 64 x 2 | 128 x 1 |
    |---|--:|--:|--:|
    | light   |   **532 ms** |   884 ms |  524 ms |
    | medium  |   **642 ms** | 1,158 ms | 1,215 ms |
    | heavy   | **1,554 ms** | 2,157 ms | 2,047 ms |

    and a GIL-bound pure-Python UDF — the case where intra-task *threads* cannot help and the
    multiplier looked most justified — preferred fewer tasks hardest of all (730 ms at 8 tasks
    against 1,787 ms at 32), because a wider task also gets a wider `map_batches` process pool.
    Dropping the multiplier lands this workload on 32 tasks of 4 CPUs, which is the winning
    column at every weight.

    When the source's row total isn't cheaply known from a footer, a *measured* total row
    count learned from a prior run of the same source (`learned_partition_rows`) seeds the
    fan-out instead of the blunt `fallback` worker count; a genuinely-cold source still
    falls back. Partition count only shards rows, so any count is result-identical."""
    import math

    from batcher.config import active_config
    from batcher.dist.adaptive_sizing import learned_partition_rows

    total = _source_total_rows(source)
    if total is None:
        try:
            total = learned_partition_rows(_learning_hub(hub), source.identity())
        except Exception as exc:  # a learned read must never break a query
            # The read half of the same loop. `None` here is "never measured", which is what a
            # broken read also produces — and the caller then takes the `fallback`, so a
            # persistently failing read looks exactly like a source nothing has learned about.
            note_suppressed("dist", "read the learned source row count", exc)
    if total is None:
        return fallback
    rows_per_cpu = max(1, active_config().optimizer.target_rows_per_task // 2)
    by_rows = math.ceil(total / rows_per_cpu)
    n = max(1, min(by_rows, _widest_useful_fan_out(task_cpus)))
    n = max(n, _byte_partition_count(source, plan, total, hub))
    with contextlib.suppress(Exception):
        n = min(n, max(1, len(source.splits())))  # never more tasks than splits
    return n


def _minus_pruned_columns(source, plan, total_rows: int, total_bytes: float) -> float:
    """`total_bytes` less the columns the pushed projection means nobody reads.

    A source's own byte total is the whole relation — every column, whatever the query
    asked for — and the byte term is a bound on what **one task holds**, which is the
    *projected* read. Sizing it on the unprojected total shards a narrow query over a wide
    table as if it read the wide table. Measured on TPC-H sf100 `lineitem`, one `float64`
    column of sixteen: the source reports 124.8 GB, the read is 4.8 GB, and the byte term
    came out at 465 partitions against the row term's 301 — so the term that is supposed to
    be a memory *bound* was setting the fan-out, 55% above what the rows asked for. At 465
    partitions that pipeline runs in 2,257 ms; at 256 it runs in 1,438 ms.

    Only the **pruned** columns are modelled, and never the retained ones — that is what
    makes this safe in the one direction that matters. A variable-length column's width is a
    prior (`plan.types.widths`), and a media column's real bytes can exceed it by orders of
    magnitude. Subtracting a prior that is too small removes too little, so the result
    over-states the projected bytes and asks for *more* partitions, which is the direction
    an OOM guard should fail in. The retained columns are never estimated at all: they keep
    whatever share of the source's authoritative total is left.

    Args:
        source: The source being sized, for its schema.
        plan: The plan being run, for the projection its scan pushes down.
        total_rows: The source's row count.
        total_bytes: The source's own reported byte total, all columns.

    Returns:
        The bytes the projected read is estimated to move, never above the source's own
        reported total.
    """
    from batcher.plan.types.widths import projected_row_bytes, schema_row_bytes

    projection, _predicate = _scan_pushdown(plan)
    if not projection:
        return total_bytes
    try:
        schema = source.schema()
    except Exception as exc:  # sizing must never break a query
        note_suppressed("dist", "read the source schema for byte sizing", exc)
        return total_bytes
    full = schema_row_bytes(schema)
    if full <= 0:
        return total_bytes
    kept = projected_row_bytes(schema, projection)
    pruned = max(0.0, full - kept)
    # Two readings of the same projection, and the larger wins, because each is wrong in a
    # direction the other covers.
    #
    # *Subtracting* the pruned columns is what keeps a media source honest: its retained
    # column is never modelled, so a `binary` blob whose real bytes dwarf its 36-byte prior
    # keeps whatever share of the authoritative total is left. But it assumes `total_bytes`
    # and the width model share a unit, and they do not always — `Source.statistics()`
    # reports *compressed on-disk* bytes for some formats and decoded logical bytes for
    # others, so the subtraction can run past zero on a well-compressed table.
    #
    # *Scaling* by `kept / full` is a dimensionless ratio, so it is right in either unit —
    # and it is the one that under-counts a media column, because the ratio is computed from
    # the same priors that under-model it.
    #
    # Neither can exceed `total_bytes` (`kept <= full`, `pruned >= 0`), so the max only ever
    # takes back an over-subtraction. It never asks for fewer partitions than the source's
    # own total would have.
    return max(total_bytes * (kept / full), total_bytes - total_rows * pruned)


def _byte_partition_count(source, plan, total_rows: int, hub=None) -> int:
    """Task count implied by the source's *bytes*, not its rows.

    Row count alone is the wrong unit whenever rows are wide: 4M rows of 4 KB thumbnails
    and 4M rows of 200 MB videos size to the same fan-out, and the second lands ~800 GB on
    one task. This is the ordinary shape of a multimodal scan, not an edge case.

    `auto_num_partitions` (`api/tuning/decisions.py`) already shards *shuffle* partitions
    this way, on the same `target_bytes_per_task` budget and the same estimator; the
    map/scan fan-out simply never adopted it. Taking the larger of the row- and
    byte-derived counts means a narrow source is unaffected and a wide one fans out.

    Returns 1 — i.e. defers entirely to the row-derived count — when the width cannot be
    estimated, since a task count only shards rows and is result-identical either way.
    """
    try:
        import math

        from batcher.config import active_config

        opt = active_config().optimizer
        total_bytes = _source_total_bytes(source)
        if total_bytes is not None:
            total_bytes = _minus_pruned_columns(source, plan, total_rows, total_bytes)
        if total_bytes is None:
            from batcher.kyber import load_learned_stats
            from batcher.kyber.cardinality import CardinalityEstimator

            learned = load_learned_stats(_learning_hub(hub))
            width = CardinalityEstimator(sources=[source], learned=learned).row_width(
                plan, opt.row_bytes
            )
            total_bytes = total_rows * width
        return max(1, math.ceil(total_bytes / max(1, opt.target_bytes_per_task)))
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("dist", "size the byte-based partition count", exc)
        return 1


def _source_total_bytes(source) -> float | None:
    """The source's own byte total, when its statistics report one.

    Preferred over `rows x estimated width` because the estimator's width for a
    variable-length column is a *type prior* — 36 bytes for `binary`, whatever the column
    actually holds. On a media corpus that prior is wrong by four orders of magnitude, and
    it is exactly the case where byte-based sizing matters, so a source that knows its real
    size (a listing gives it for free) must be believed over the prior.
    """
    try:
        stats = source.statistics()
    except Exception as exc:
        note_suppressed("dist", "read a source's statistics for its size", exc)
        return None
    return float(stats.byte_size) if stats is not None and stats.byte_size else None


def _adaptive_task_cpus(partitions, plan) -> list[float]:
    """A per-task CPU share for each partition, sized to its data x the plan's compute
    weight (see `_MIN_TASK_CPU` / `_MAP_COMPUTE_WEIGHT`).

    Small partition → a fraction of a core (Ray packs many such tasks per core, so many
    small files run with high parallelism instead of each grabbing a whole core); large
    partition → multiple cores (up to one node). Because the share is per-partition, a
    skewed (heavier) partition is given more CPU than its lighter peers — adaptive to
    both data skew (row count) and plan-level compute skew (a `map_batches`/UDF stage is
    weighted heavier per row than a plain scan).

    This is the *planned* share. `_map_launcher` runs a task on that many threads and reserves
    the part of it the UDF was measured to use (`_learned_weight_factor`).

    **A UDF stage's shares are then scaled up to fill the fleet**, and without that the ask is
    a function of the *data alone*. `want` sums to `total_rows x weight / rows_per_cpu` however
    many partitions the source is cut into — the count and the per-task share move inversely —
    so a stage asks for the same cores on a four-node cluster and on a sixty-four-node one.
    Measured on the 64 x 16-core fleet, a 300-pass NumPy UDF over sf100 `orders` (150M rows):
    the ask is `150M x 4 / 2M` = **300 of 1,024 cores**, the cluster ran at 16.2% busy, and the
    query took 3,375 ms. Raising only this term to fill the fleet: **2,382 ms at 48.6% busy**,
    1.42x, with every node active either way. Raising it to *twice* the fleet is worse again
    (2,963 ms at 57.2%), which is what fixes the cap at the cluster's own cores rather than at
    a bigger constant — the point is to stop leaving cores idle, not to oversubscribe.

    Three things bound it, and each is load-bearing:

    * **Only a `map_batches` stage**, and that is measured rather than argued. A UDF task
      splits its partition across `num_workers = round(share)` (see `_launch`), so the cores
      it is given are cores it can use; a scan or filter task's work is the read. Filling
      every stage instead was tried on the same fleet and moved nothing outside noise —
      `filter-count` 184 -> 184 ms, `scan-agg` 213 -> 208, `group-by` 1,194 -> 1,167, and the
      hash join 2,289 -> 2,344 (its probe does not come through this sizing at all; it runs on
      the shuffle fleet). So the gate costs no throughput and keeps the reservation off a
      shared cluster's cores where nothing would use them.
    * **Never below the data-derived want.** This only ever scales *up*; a stage whose own
      sizing already meets or exceeds the fleet keeps it.
    * **Never past a node.** `node_cores` still caps each task, so a fill cannot ask for a
      bundle no node can host.

    The three sizing terms now answer three separate questions, which is why none of them
    subsumes another: `_adaptive_partition_count` decides how the *rows* are divided, the
    per-partition `want` keeps the division *skew-proportional*, and the fill decides how much
    of the *machine* the stage may occupy."""
    from batcher.config import active_config
    from batcher.core.udf import has_map_batches

    node_cores = _placeable_node_cores()
    # Rows one core processes in a reasonable slice — half the breaker target (which sizes
    # a whole multi-core task), so a full target-sized partition asks for ~2 cores.
    rows_per_cpu = max(1, active_config().optimizer.target_rows_per_task // 2)
    is_udf = has_map_batches(plan)
    weight = _MAP_COMPUTE_WEIGHT if is_udf else 1.0
    wants = [(descriptor_rows(p) * weight) / rows_per_cpu for p in partitions]
    if is_udf:
        wants = _filled_to_the_fleet(wants, node_cores)
    return [round(max(_MIN_TASK_CPU, min(node_cores, w)), 3) for w in wants]


def _filled_to_the_fleet(wants: list[float], node_cores: float) -> list[float]:
    """`wants`, scaled up so the stage occupies the cluster rather than a slice of it.

    Proportional, so the skew the per-partition sizing encodes survives: a partition with
    twice its neighbour's rows keeps twice its neighbour's share. The scale is capped by what
    a node can host, because a share past `node_cores` is a bundle nothing can place — and
    that cap is also what keeps the fill honest on a fleet with fewer, fatter nodes.

    Returns `wants` unchanged when it already meets that target, when the cluster is
    unreadable, or when there is nothing to scale.
    """
    total = sum(wants)
    if total <= 0.0:
        return wants
    target = _cluster_cores()
    if target <= 0.0 or total >= target:
        return wants
    # Capped at the widest a single task may become, so the scale cannot be spent entirely on
    # one heavy partition it could not use anyway.
    scale = min(target / total, node_cores * len(wants) / total)
    return [w * scale for w in wants]


def stream_distributed_map(plan: LogicalPlan, sources: list[Source], workers: int, hub=None):
    """Yield a breaker-free scan/filter/project pipeline's output one partition at a time.

    `_distributed_map`'s stateless-task path, sized and submitted the same way, except that
    each partition is yielded as it completes and no more tasks are outstanding than the
    cluster runs at once. A caller that reads slowly holds the scan back, so what waits in the
    object store is bounded by the cluster and not by the scan. Closing the generator cancels
    the rest. The caller guarantees the shape: no `map_batches`, so no actor pool.

    Args:
        plan: The pipeline.
        sources: The query's sources; `plan` scans one.
        workers: The fan-out, as `_distributed_map` takes it.
        hub: The metadata hub, for learned sizing.

    Yields:
        Record batches, in the order their partitions finish.
    """
    from batcher.dist.executors.ray_runtime import iter_map_results
    from batcher.dist.executors.ray_runtime.policies import _pending_window

    _ensure_ray(workers)
    plan0, sid = _relabel_single_source(plan)
    num_gpus, _wants_pool, _concurrency, accelerator_type, resources = _map_resources(plan)
    env = current_envelope()
    if env is not None and env.accelerator_type is not None:
        accelerator_type = env.accelerator_type

    proj, pred = _scan_pushdown(plan0)
    partitions = partition_descriptors(
        sources[sid],
        workers,
        projection=proj,
        predicate=pred,
        max_partitions=_adaptive_partition_count(sources[sid], plan, workers, hub),
    )
    opts = _gpu_options(num_gpus, accelerator_type, resources)
    with _map_launcher(plan, plan0, partitions, opts, env, hub) as (launch, task_cpus):
        at_once = max(1, int(_cluster_cores() / task_cpus))
        results = iter_map_results(
            launch,
            len(partitions),
            max_pending=min(at_once, _pending_window(task_cpus)),
            task_cpus=task_cpus,
            stage="scan",
        )
        with contextlib.closing(results):
            for _idx, out in results:
                if out:
                    yield from out


def _record_gpu_feedback(
    hub,
    plan: LogicalPlan,
    gpu_util: float | None,
    gpu_vram: float | None = None,
    actors_per_device: float | None = None,
) -> None:
    """Persist the pipeline's observed GPU utilization, peak VRAM, and packing density.

    Utilization adapts `num_gpus`; the peak VRAM fraction adapts how many inference actors
    pack onto one device (`actors_per_gpu_from_learned_vram`). `actors_per_device` is the
    density that *produced* this utilization, without which the reading cannot be acted on:
    78% means "add an actor" at one per device and "leave it alone" at two, and a loop that
    cannot tell those apart alternates between them forever. All keyed by the pipeline's
    stable identity; best-effort (each recorder no-ops on `None`)."""
    if hub is None:
        return
    from batcher.ml.gpu import (
        gpu_feedback_key,
        record_gpu_actors_per_device,
        record_gpu_peak_vram,
        record_gpu_utilization,
    )

    key = gpu_feedback_key(plan)
    record_gpu_utilization(hub, key, gpu_util)
    record_gpu_peak_vram(hub, key, gpu_vram)
    record_gpu_actors_per_device(hub, key, actors_per_device)


def _actors_per_device(pool_size: int, num_gpus: float) -> float | None:
    """How many actors of this pool shared one device, or `None` when it is not a GPU stage.

    Derived from the *request*, not from a placement probe: an actor asking for `num_gpus`
    of a device is one of `1 / num_gpus` that fit on it, and Ray honors that by construction.
    A whole-GPU request is one actor per device.
    """
    if num_gpus <= 0 or pool_size <= 0:
        return None
    return max(1.0, 1.0 / num_gpus)


def _gpu_options(
    num_gpus: float,
    accelerator_type: str | None,
    resources: dict[str, float] | None = None,
) -> dict:
    """Ray `.options(...)` accelerator kwargs: GPUs, a device-model pin, and custom
    accelerator resources.

    `num_gpus` covers every accelerator Ray reports as the ``GPU`` resource — NVIDIA, AMD,
    Intel, MetaX. The rest are *custom resources* instead (``TPU``, ``neuron_cores``,
    ``HPU``, ``NPU``, ...), which is what `resources` carries. Passing the dict straight
    through rather than enumerating vendors is deliberate: it also covers a private on-prem
    resource an operator defined on their own Ray cluster, which no vendor list could.

    `accelerator_type` is applied whenever it is set, **not** only alongside `num_gpus`.
    Gating it on GPUs silently dropped the pin on exactly the hardware that needs it most:
    a TPU or Trainium node has `num_gpus == 0`, so a job asking for a specific device model
    got no pin at all and could land on any node in the cluster.

    An accelerator stage additionally reserves **no CPU**, which is not a detail: Ray's rule
    is that an actor asking for *any* resource takes one core for its whole lifetime
    (`DEFAULT_ACTOR_CREATION_CPU_SPECIFIED`), and naming `num_gpus` is asking for one. So an
    inference pool that named only its devices still queued behind a core — and the shuffle
    fleet takes its workers in a placement group holding the cluster's whole CPU capacity, so
    on any pipeline that shuffles before it infers (a `group_by`/`join`/`sort` feeding
    `ds.map_batches`, the documented heterogeneous CPU+GPU shape) that core never comes
    free. It does not fail: the pool never places, every device sits idle, and `ray status`
    reports a fully reserved cluster, which reads as busy rather than stuck. This is the same
    deadlock `bc`'s GPU *relational* path fixed in `gpu_task_options`, on the *inference* path.

    Zero is also the honest request, for the reason it is there: the work is on the device,
    the host thread submits kernels and moves buffers, and concurrency is already bounded by
    `num_gpus` — the device share is what is being contended, not the core."""
    opts: dict = {}
    if num_gpus:
        opts["num_gpus"] = num_gpus
    if resources:
        opts["resources"] = dict(resources)
    if accelerator_type and (num_gpus or resources):
        opts["accelerator_type"] = accelerator_type
    if opts:
        opts["num_cpus"] = 0
    return opts


def _pool_placement_envelope(env, opts: dict):
    """`env` with its per-bundle CPU grant reduced to what an accelerator actor actually asks.

    A placement-group bundle reserves resources; an actor then requests them again from its
    bundle. Those two numbers have to agree, and for an inference pool they did not. The
    device-tiled fan-out grants each worker a whole accelerator node's cores divided by its
    devices (`_accelerator_fill_workers`) — on a 4-node, 8-core, 1-device-per-node cluster
    that is 8 cores per actor, so a 4-actor pool reserved all 32 cores in the cluster. The
    actors themselves now ask for none (`_gpu_options`), so the reservation was for cores
    nothing would use, and it is the reservation that fails: anything else holding a single
    core makes the gang unsatisfiable, and the pool spends the whole placement timeout before
    degrading to the default scheduling that would have worked immediately.

    Left alone for a CPU-only stage, where the core *is* the resource being reserved and the
    bundle is already honest.

    **The accelerator has to travel with it, for the same reason and in the other direction.**
    A bundle is matched by resource, so a gang reserved from an envelope carrying no device
    reserves none -- and the actor then asks its bundle for one and is refused outright:
    ``Cannot schedule _MapActor ... the resource request {'CPU': 0, 'GPU': 1} cannot fit into
    any bundles for the placement group, [{'CPU': 1.0}, ...]``. Not a stall; a `ValueError` at
    spawn. It is reachable from exactly one place, which is why it went unseen: a pool builds
    a placement group only in `_drive_actor_pool`, and an inference pool goes there rather
    than to a resident/warm registry only when it carries a **sink** -- so the shape that
    breaks is `map_batches(Model, num_gpus=1).write.parquet(...)`, scoring a corpus and
    writing the scores, which is the canonical batch-inference job.
    """
    if "num_cpus" not in opts:
        return env
    import dataclasses

    from batcher.plan.resource import SchedulingEnvelope

    # `_gpu_options` sets `num_cpus` only when it set an accelerator too, so reaching here
    # means this pool wants a device -- and a **missing** envelope is the common case, not a
    # rare one: nothing sets a scheduling envelope on the write path. `None` reserved
    # `{"CPU": 1.0}` bundles (`_bundle`'s default) for actors asking `{"CPU": 0, "GPU": 1}`,
    # which is the refusal above. Synthesize one so the reservation states what the actors
    # will ask for.
    base = env if env is not None else SchedulingEnvelope()
    resources = opts.get("resources")
    return dataclasses.replace(
        base,
        num_cpus=float(opts["num_cpus"]),
        num_gpus=float(opts.get("num_gpus", base.num_gpus)),
        resources=tuple(sorted(resources.items())) if resources else base.resources,
    )


def _autoscale_action(
    pending: int, n_actors: int, n_idle: int, min_size: int, max_size: int
) -> str:
    """Decide whether to grow/shrink the actor pool — ``"up"`` / ``"down"`` / ``"hold"``.

    Grow when there is queued work and headroom below `max_size`; shrink an idle actor
    when the backlog has drained and the pool is above `min_size`; otherwise hold. Pure
    so the policy is unit-testable without Ray."""
    if pending > 0 and n_actors < max_size:
        return "up"
    if pending == 0 and n_idle > 0 and n_actors > min_size:
        return "down"
    return "hold"


def _drive_actor_pool(
    plan0, partitions, opts, min_size, max_size, policy, write_spec=None, launch=_run_partition
):
    """Stream partitions through an actor pool that scales in ``[min_size, max_size]``
    and **replaces an actor lost to preemption**, reassigning its partition.

    Each actor builds the model once (`_MapActor`) and reserves the GPU `opts`. The
    pool starts at `min_size` (so a slow model load doesn't block every replica at
    once), grows toward `max_size` while partitions queue, and reaps idle actors once
    the backlog drains — demand-driven autoscaling (the `concurrency=(min, max)`
    contract); a fixed pool is ``min_size == max_size``.

    Each actor may keep up to `_actor_inflight_depth()` partitions in flight (submit-ahead)
    so a GPU stays fed across the dispatch/gather round-trip; an actor is free to take work
    while any of its slots is open and fully idle (all slots free) when a candidate to reap.
    Depth 1 is the historical one-at-a-time behavior.

    The fault-tolerance part: on a `RayActorError` (a preempted GPU node) the dead actor is
    dropped and **every** partition it had in flight (up to `depth`) is requeued, and the
    pool respawned toward the floor — so the stage heals instead of crashing on the first
    loss (the old `ActorPool.map` / unguarded `ray.get` raised). Bounded by
    `policy.max_attempts` per partition; a deterministic UDF error (`RayTaskError`) surfaces
    immediately. A map/inference UDF recomputes idempotently from its durable partition
    descriptor, so a reassigned partition is neither lost nor duplicated. Returns
    ``(ordered_results, peak_gpu_util)``.
    """
    import ray
    from ray.exceptions import RayError, RayTaskError

    from batcher.dist.executors.ray_runtime.policies import retry_budget

    parts = list(partitions)
    depth = max(1, min(_actor_inflight_depth(), len(parts) or 1))
    # The query's job-wide budget, shared with every barrier: the per-partition cap alone lets
    # a pool whose actors keep dying retry `max_attempts` times per partition, unbounded in
    # total, while the stateless barriers of the same query are already held to the budget.
    budget = retry_budget()
    budget.record_attempt(len(parts))
    hi = max(1, min(max_size, len(parts)))
    lo = max(1, min(min_size, hi))

    # Gang-schedule the pool. Sized to `hi` (the autoscaling ceiling) so growing the pool
    # never has to find capacity that was not reserved up front; a bundle sits idle until
    # the pool scales into it. Without this an inference pool acquired its GPUs one actor
    # at a time and could HALF-PLACE AND STALL — some actors running, the rest pending
    # forever on a cluster that will never free the remainder. It is also the only way a
    # `gpu_collective` stage reaches STRICT_PACK: the strategy is resolved inside
    # `create_worker_placement`, so a path that never called it could not express NCCL
    # co-location at all.
    env = _pool_placement_envelope(current_envelope(), opts)
    # Reserving the group is an optimization, never a correctness requirement: the pool
    # runs correctly under default scheduling. So a reservation that times out (returns
    # None) or outright fails (raises — no placement API, a Ray version without it) must
    # degrade to default scheduling rather than take the whole stage down with it.
    # A pool already placed inside a shuffle fleet's group has its reservation.
    placed = "scheduling_strategy" in opts
    if not placed:
        release_pools_blocking_tasks(float(_actor_grant(opts).get("num_cpus", 1.0)), lo)
    try:
        pg = None if placed else create_worker_placement(hi, env)
        reason = "the cluster could not satisfy the reservation in time"
    except Exception as exc:  # placement is best-effort; never fail the stage on it
        pg = None
        reason = f"placement was unavailable ({type(exc).__name__}: {exc})"
    if pg is None and hi > 1 and not placed:
        # Not fatal, but a real capacity signal, and it silently forfeits gang scheduling.
        # Degrading without a word is how a stalled or badly-placed GPU pool becomes
        # unexplainable after the fact.
        _log.warning(
            "placement group for %d inference actors was not granted (%s); falling back "
            "to default scheduling: no gang scheduling, actors may place unevenly",
            hi,
            reason,
        )
    free_bundles = deque(range(hi)) if pg is not None else deque()
    bundle_of: dict = {}

    def _spawn():
        actor_opts = opts
        bundle = free_bundles.popleft() if free_bundles else None
        if pg is not None and bundle is not None:
            actor_opts = placement_actor_options(pg, bundle, opts)
        cls = _MapActor.options(**actor_opts) if actor_opts else _MapActor
        actor = cls.remote(plan0, write_spec)
        if bundle is not None:
            bundle_of[actor] = bundle
        return actor

    def _release_bundle(actor) -> None:
        """Return a dead/reaped actor's bundle so its replacement reuses the reservation."""
        bundle = bundle_of.pop(actor, None)
        if bundle is not None:
            free_bundles.append(bundle)

    actors = [_spawn() for _ in range(lo)]
    slots = dict.fromkeys(actors, depth)  # free in-flight slots per actor
    pending = deque(range(len(parts)))  # partition indices awaiting assignment
    inflight: dict = {}  # ref -> (actor, idx)
    results: list = [None] * len(parts)
    attempts = [0] * len(parts)
    peak_util: float | None = None
    peak_vram: float | None = None

    def _assign() -> None:
        while pending:
            actor = _emptiest_actor(actors, slots)
            if actor is None:
                break
            idx = pending.popleft()
            inflight[launch(actor, parts[idx], idx)] = (actor, idx)
            slots[actor] -= 1

    try:
        while pending or inflight:
            _assign()
            # An actor is a reap candidate only when *fully* idle (no in-flight partition).
            fully_idle = [a for a in actors if slots[a] == depth]
            action = _autoscale_action(len(pending), len(actors), len(fully_idle), lo, hi)
            if action == "up":
                new = _spawn()
                actors.append(new)
                slots[new] = depth
                continue  # assign the new actor on the next loop
            if action == "down" and fully_idle:
                victim = fully_idle[-1]
                peak_util = _max_opt(peak_util, _drain_gpu_stat(victim))
                peak_vram = _max_opt(peak_vram, _drain_gpu_vram(victim))
                collect_actor_costs([victim], retiring=True)
                actors.remove(victim)
                slots.pop(victim, None)
                _release_bundle(victim)
                _release_and_kill([victim])
            if not inflight:
                continue
            ref = _next_finished(inflight)
            actor, idx = inflight.pop(ref)
            try:
                results[idx] = ray.get(ref)
                slots[actor] += 1  # the producing actor has a slot free again
            except RayTaskError as exc:
                # Deterministic UDF errors surface immediately, but a transient one (CUDA OOM
                # under a concurrency spike, a throttled model endpoint) clears on a retry —
                # and killing a multi-hour inference job on one discards every completed
                # partition. Charged to the same per-partition attempt budget as a preemption.
                from batcher.dist.executors.ray_runtime.policies import (
                    _is_transient_udf_error,
                    check_results_trusted,
                )

                if not _is_transient_udf_error(exc):
                    raise
                # A device that took an uncontained ECC fault kept running and returned a
                # wrong number, so the partitions this actor already completed are suspect
                # too. That is the one failure a retry must not absorb: it would finish the
                # job successfully and write the corruption out.
                check_results_trusted(exc)
                attempts[idx] += 1
                if attempts[idx] > policy.max_attempts or not budget.try_consume():
                    raise
                slots[actor] += 1
                pending.appendleft(idx)
            except RayError:
                # The actor was lost (preemption). Drop it and reclaim EVERY partition it
                # had in flight — with depth>1 one death orphans up to `depth` of them —
                # then respawn toward the floor so the pool heals instead of only shrinking.
                orphaned = [i for (a, i) in inflight.values() if a is actor]
                orphaned.append(idx)
                for r in [r for r, (a, _) in inflight.items() if a is actor]:
                    del inflight[r]
                if actor in actors:
                    actors.remove(actor)
                slots.pop(actor, None)
                _release_bundle(actor)
                for i in orphaned:
                    attempts[i] += 1
                    if attempts[i] > policy.max_attempts or not budget.try_consume():
                        raise
                    pending.appendleft(i)
                while len(actors) < lo:
                    new = _spawn()
                    actors.append(new)
                    slots[new] = depth
        for a in actors:
            peak_util = _max_opt(peak_util, _drain_gpu_stat(a))
            peak_vram = _max_opt(peak_vram, _drain_gpu_vram(a))
        collect_actor_costs(actors, retiring=True)
        return results, peak_util, peak_vram
    finally:
        _release_and_kill(actors)
        # The placement group is a cluster-wide reservation; leaking it strands the pool's
        # GPUs for the life of the job.
        release_placement(pg)


def _drain_gpu_stat(actor) -> float | None:
    """The actor's peak GPU utilization (best-effort; `None` if unavailable)."""
    import ray

    try:
        return ray.get(actor.gpu_stats.remote())
    except Exception as exc:
        note_suppressed("dist", "drain a GPU utilization sample", exc)
        return None


def _drain_gpu_vram(actor) -> float | None:
    """The actor's peak VRAM fraction (best-effort; `None` if the actor predates the method
    — e.g. a test double — or has no GPU)."""
    import ray

    stat = getattr(actor, "gpu_vram_stats", None)
    if stat is None:
        return None
    try:
        return ray.get(stat.remote())
    except Exception as exc:
        note_suppressed("dist", "drain a GPU VRAM sample", exc)
        return None


def _max_opt(a: float | None, b: float | None) -> float | None:
    """`max` over two optional floats, ignoring `None`."""
    vals = [v for v in (a, b) if v is not None]
    return max(vals) if vals else None


def _prebuild_factories(node: LogicalPlan) -> LogicalPlan:
    """Instantiate every class (factory) UDF in a linear plan once, so the model loads a
    single time per actor and is reused across batches. Thin alias for the shared
    `core.udf.prebuild_factories` (the streaming micro-batch loop reuses the same)."""
    from batcher.core.udf import prebuild_factories

    return prebuild_factories(node)


def _sustained_utilization():
    """A utilization window for one resident actor, sampled on a timer.

    Every resident stage actor — the terminal `_MapActor` here and the middle
    `RelayActor` in `dist.streaming.relay` — needs the same window, for the same
    reason (see `SustainedUtilization`: a post-forward reading calls a 13%-busy stage
    86% busy, which holds the packing and submit-depth levers shut).

    It is a function rather than a second `from batcher.ml.gpu import ...` at the
    relay's call site because that import is one of the six ratcheted `dist -> ml`
    exemptions in `pyproject.toml`. The class belongs in `interop`, and moving it
    there needs a GPU and a recorded `gpu_shadow_verify` run
    (`.claude/rules/device-tier.md`); until then the edge stays at the sites already
    recorded rather than growing a seventh.
    """
    from batcher.ml.gpu import SustainedUtilization

    return SustainedUtilization()


def _lazy_partition_source(partition: dict):
    """A lazy `IteratorSource` over a partition descriptor, or None if it is empty.

    Yields the descriptor's batches one at a time (`iter_partition_descriptor`) — reading a
    split manifest's row-groups from storage incrementally, or iterating a shipped batch list
    — so a streaming plan overlaps the read with downstream compute. The schema is taken from
    the manifest / first batch without a full read. The materializing path calls `.read()`,
    which still lists everything, so non-streaming execution is byte-for-byte unchanged.
    """
    from batcher.dist.executors.partition_io import iter_partition_descriptor
    from batcher.io.source import IteratorSource

    schema = _descriptor_schema(partition)
    if schema is None:
        return None
    return IteratorSource(lambda: iter_partition_descriptor(partition), schema)


def _descriptor_schema(desc: dict):
    """The Arrow schema a partition descriptor yields (projected), or None if it is empty."""
    if "splits" in desc:
        splits = desc.get("splits") or []
        if not splits:
            return None
        schema = splits[0].schema()
        projection = desc.get("projection")
        if projection is not None:
            schema = pa.schema([schema.field(c) for c in projection])
        return schema
    batches = desc.get("batches") or []
    return batches[0].schema if batches else None


class _MapActor:
    """A long-lived worker that builds its model once and maps many partitions.

    It also samples GPU utilization while running so the scheduler can adapt the
    `num_gpus` request on the next run (the feedback half of GPU scheduling)."""

    def __init__(
        self,
        plan0: LogicalPlan,
        write_spec: dict | None = None,
        cpu_workers: int | None = None,
        endpoint: FlightEndpoint | None = None,
    ) -> None:
        self._cost = ProcessCost()
        # A streamed stage's consumer fetches its morsels from the stage above (`run_split`),
        # presenting that server's secret and trusting its certificate. Set up before the
        # model loads, so a bad certificate mount is reported without waiting for one.
        self._endpoint = endpoint or FlightEndpoint()
        self._endpoint.connect()
        # Build the (class) UDFs locally, once — the model load happens here. The pool's
        # size is the parallelism, so each actor runs its UDF serially (workers=1) rather
        # than spawning a full-width intra-actor pool that would oversubscribe the node.
        with self._cost.call():
            self._plan = _with_inference_workers(_prebuild_factories(plan0), cpu_workers)
        self._write_spec = write_spec
        self._gpu_vram_max: float | None = None
        # Far enough in the past that the first call always samples.
        self._gpu_vram_at = float("-inf")
        # Sustained utilization, sampled on a timer for the actor's working window — NOT the
        # post-forward reading this used to take. See `SustainedUtilization`: sampling right
        # after a forward pass reads the device at its busiest, which reported 86% for a stage
        # whose true sustained figure was 13%, and that is above every threshold the packing
        # and submit-depth levers trigger on. The measurement held its own fix shut.
        self._util = _sustained_utilization()
        self._released = False
        # One forward at a time. A streaming consumer runs with `max_concurrency > 1` so the
        # next morsel's Flight fetch overlaps this one's compute (`_overlap_options`); the
        # compute itself stays serial, so the device holds one batch however many are queued.
        self._compute = threading.Lock()

    def release(self) -> None:
        """Close every class-UDF model this actor built, once (`core.udf.release_prebuilt`).

        Called by the pool shutdown before it kills the actor (`_release_and_kill`), so a
        model's `close()` runs under `distributed=True` as it does on the local paths.
        Idempotent: an actor asked twice -- a scale-down racing a pool shutdown -- closes
        its models once.
        """
        if self._released:
            return
        self._released = True
        from batcher.core.udf import release_prebuilt

        release_prebuilt(self._plan)

    def process_cost(self) -> str:
        """What this actor's process spent since last asked (`task_cost.collect_actor_costs`)."""
        return self._cost.take()

    @billed
    def run(self, partition: dict, idx: int = 0, cfg_json: str | None = None):
        from batcher import core
        from batcher.ml.gpu import sample_gpu_vram_fraction

        # A LAZY source over the descriptor: the scan reads its splits (storage) / iterates
        # its shipped batches incrementally, so `stream_linear_chain` overlaps reading chunk
        # k+1 with the GPU forward on chunk k instead of the device idling through an eager
        # whole-partition read (the ~60%->higher-util fix for a scan->GPU inference).
        source = _lazy_partition_source(partition)
        if source is None:
            return None
        self._util.begin_call()
        out = core.execute_with_udfs(self._plan, [source], engine_config=cfg_json)
        self._util.end_call()
        # VRAM stays a PEAK: it is a capacity constraint, and the largest footprint the run
        # ever reached is what the next run must fit. Utilization is a rate, so it is a mean.
        self._sample_gpu_vram(sample_gpu_vram_fraction)
        if not out or sum(b.num_rows for b in out) == 0:
            return _empty_write(out) if self._write_spec is not None else _udf_output(out)
        # Writing stage: this actor writes its own inference output straight to the sink and
        # returns only `WrittenFile` locators. That is what keeps a batch-inference job whose
        # RESULT is larger than the driver (a 2B-row embedding write) from OOMing the driver
        # — the post-inference rows never leave the worker that produced them.
        if self._write_spec is not None:
            return _write_udf_output(out, self._write_spec, idx)
        return out

    def node_host(self) -> str:
        """The host this actor landed on, in the same form a shuffle address carries.

        Lets the streaming driver hand a morsel to a consumer on the *producer's* node, so
        the fetch below stays on loopback instead of crossing the cluster network. Matches
        `host_of(addr)` by construction — both are `FlightEndpoint.host` — so the two sides of
        that comparison cannot drift apart.
        """
        return self._endpoint.host()

    @billed
    def run_agg(
        self,
        partition: dict,
        group_keys_json: str,
        aggregates_json: str,
        cfg_json: str | None = None,
        target: pa.Schema | None = None,
    ):
        """Map this partition through the UDF prefix and PARTIAL-aggregate it here.

        The actor-resident twin of `_map_agg_task`, and the reason it exists is the scan
        cache. A stateless task lands wherever Ray has room, so the partition it reads is
        almost never the one this process cached: instrumented over three consecutive runs of
        one query, `_map_agg_task` workers reported `hit_rate 0.0` while each held 74-186 MB
        of cached batches. An actor addressed by ``idx % n`` sees the *same* partition every
        run, and the counters then show the hit — `pid=124496 idx=36` went `hit_rate 0.0` on
        run 1 and `0.5` on run 2, across 64 actors. Measured on this route, warm on TPC-H
        sf100 `lineitem`: a light UDF 910-1,060 ms of tasks against 584 ms of actors, a
        compute-heavy one 1,422-1,687 ms against 1,017 ms.

        Only the small partial-aggregate state leaves the worker, exactly as in the task
        form, so the mergeable contract (`partial -> combine -> finalize`) is untouched and
        the driver's `combine_finalize` is unchanged.

        Unlike `_map_agg_task` this does not re-width the plan per call (`_with_map_workers`):
        an actor's plan is widened once in `__init__` by `_with_inference_workers`, which gives
        a CPU stage `_INFERENCE_CPU_WORKERS` (4) — the same width the task computed from its
        share. So the two forms differ in worker *count*, not in per-worker width.
        """
        from batcher import core

        source = _lazy_partition_source(partition)
        if source is None:
            return None
        out = core.execute_with_udfs(self._plan, [source], engine_config=cfg_json)
        return partial_of_mapped(out, group_keys_json, aggregates_json, target)

    @billed
    def run_split(self, addr: str, ticket):
        """Map one prior-stage bucket fetched in place from `(addr, ticket)`, so a
        resident inference pool is fed directly from upstream output instead of waiting
        for the driver to hand it a materialized partition.

        The fetch is Flight in every case: this actor runs no shuffle server of its own,
        so it has neither a local partition store to read from nor the shared-memory
        reader that reaching one would need. Locality is bought on the *driver* side
        instead, by handing a morsel to a consumer on the producer's node (`node_host`),
        which keeps the transfer on loopback rather than the cluster network.
        """
        from batcher import core
        from batcher.carbonite.transfer.lifecycle import process_client
        from batcher.io.source import InMemorySource
        from batcher.ml.gpu import sample_gpu_vram_fraction

        # The *pooled* client, not the one-shot `server.fetch`. This runs once per morsel
        # on the GPU consumer of the streaming pipeline — the hottest fetch in the engine —
        # and the one-shot form opens a fresh gRPC channel every time, so the stage paid a
        # full connection handshake ahead of each morsel it was supposed to be overlapping
        # with the previous one's forward pass. `server.fetch`'s own docstring names the
        # pooled client as the form for repeated fetches; this was the repeated fetch.
        # `required`: the driver only names a morsel that was published, so one that is not there
        # was lost, and reading it as empty would drop its rows.
        rows = process_client().fetch(addr, str(ticket), token=self._endpoint.token, required=True)
        if not rows:
            return None
        with self._compute:
            self._util.begin_call()
            out = core.execute_with_udfs(self._plan, [InMemorySource(rows)])
            self._util.end_call()
            self._sample_gpu_vram(sample_gpu_vram_fraction)
        if not out or sum(b.num_rows for b in out) == 0:
            return None
        return out

    def _sample_gpu_vram(self, sample) -> None:
        """Fold a VRAM reading into this actor's running peak, at most every `_VRAM_SAMPLE_S`.

        The reading is an NVML call, and NVML is not cheap: measured inside the streamed
        consumer of a GPU inference pipeline, one sample per morsel cost **12.5 ms against a
        71 ms forward pass** -- 17% of the device stage spent asking the driver how full the
        card was. What the number is *for* is packing the next run's actors by measured
        footprint (`gpu_vram_stats` -> `recommend_num_gpus`), which is a per-run decision fed
        by a running maximum. A maximum does not need every sample; it needs enough of them to
        have seen the peak, and a model's VRAM high-water mark is reached in its first batches
        and then flat.

        Rate-limiting is therefore free of information and not of time. `_observe_gpu`'s
        contract is unchanged for anything that already has a reading in hand -- it takes a
        callable instead, so a skipped sample costs the call as well as the fold."""
        now = time.monotonic()
        if now - self._gpu_vram_at < _VRAM_SAMPLE_S:
            return
        self._gpu_vram_at = now
        self._observe_gpu(sample())

    def _observe_gpu(self, vram: float | None) -> None:
        """Fold one VRAM sample into this actor's running peak."""
        self._gpu_vram_max = _max_opt(self._gpu_vram_max, vram)

    def gpu_stats(self) -> float | None:
        """This actor's **sustained** GPU utilization, or `None` if the device reports none.

        A mean over the actor's working window, not the peak — that is the quantity
        `recommend_num_gpus` and `recommend_inflight_depth` are defined against, and a peak
        reading silently keeps both of them from ever firing (see `SustainedUtilization`).

        Draining rather than reading: the window is scoped to a *run*. A warm actor outlives
        the run that used it, and a window left open keeps accumulating the idle time between
        runs — which reported 25.7% for a pool that had just held four T4s at 92.7%.

        Doubles as this pool's liveness probe (`_live_actors`), so it must stay cheap and
        must never raise: it reads two accumulated counters. The probe runs immediately
        before a run dispatches, which is exactly where the window should open.
        """
        return self._util.drain()

    def gpu_vram_stats(self) -> float | None:
        """The peak VRAM fraction this actor observed, or `None` if no GPU — the memory
        twin of `gpu_stats`, sized so the next run packs actors by measured footprint."""
        return self._gpu_vram_max

    def loaded_vram(self) -> float | None:
        """VRAM the device holds *now* — after the model load, before any batch has run.

        The one fact about an opaque model that is available without a prior execution, and
        therefore the only thing a *first* run can size its packing from. Ray queues actor
        methods behind the constructor, so simply calling this also waits for the load to
        finish, which is what makes the answer meaningful rather than a race.
        """
        from batcher.ml.gpu import sample_gpu_vram_fraction

        return sample_gpu_vram_fraction()


# Threads a CPU (preprocess/decode) stage runs inside a GPU inference actor, so it keeps a
# fast GPU stage fed (the guides' 2-4:1 CPU:GPU ratio). GPU stages always stay at 1 (one CUDA
# context). Modest so several fractional-GPU actors per node don't grossly oversubscribe the
# cores; a decode/normalize `fn` releases the GIL (PIL/cv2/NumPy/torch) so threads scale.
_INFERENCE_CPU_WORKERS = env_int("BATCHER_INFERENCE_CPU_WORKERS", 4, floor=1)

# Seconds between an actor's VRAM readings (see `_MapActor._sample_gpu_vram`). The reading
# feeds a running maximum used to pack the NEXT run's actors, and a model's footprint peaks in
# its first batches, so a second's resolution loses nothing a per-morsel NVML call was buying.
_VRAM_SAMPLE_S = 1.0


def _with_inference_workers(plan, cpu_workers: int | None = None):
    """Set each map stage's `num_workers` for a map actor: a GPU stage keeps 1 (one CUDA
    context), a CPU stage gets `cpu_workers`.

    `cpu_workers` is the caller's number when it has one — a CPU-only map/aggregate pool
    passes `_agg_actor_width`, a streamed producer passes `_producer_cpu_width`. With none the
    stage gets `_INFERENCE_CPU_WORKERS`, which is what a device actor's fused CPU prefix runs
    at.

    **A device actor's width is deliberately NOT derived from its node's core count**, which is
    the obvious change and was measured to be wrong. Eight device actors on 8-core nodes at a
    flat 4 use 32 of this fleet's 192 cores, which caps cluster CPU at 17% and reads exactly
    like an oversight. Widening to the node's 8 helps only a UDF that releases the GIL, and a
    thread pool cannot know which it has. Measured on this box, eight batches through one
    stage, 1 thread against 2/4/8:

    | stage | 2 threads | 4 threads | 8 threads |
    |---|---:|---:|---:|
    | PIL JPEG decode | 1.93x | 3.58x | **4.12x** |
    | NumPy `sort`/`tanh`/`sqrt` | 1.56x | 0.94x | **0.69x** |

    NumPy's ufuncs and `sort` hold the GIL, so the second stage gets *slower* the wider it
    goes -- 31% slower at the node's own core count. `_INFERENCE_CPU_WORKERS`'s 4 is the value
    that neither wastes a GIL-releasing stage's node nor punishes a GIL-bound one, and the
    cluster-CPU ceiling it implies is not a bug in this constant: it is the fused shape
    confining a whole pipeline to the accelerator nodes. The fix for *that* is the staged
    route, where the CPU stage runs in its own actor **processes** and the GIL is not shared."""
    import dataclasses

    from batcher.plan.logical import MapBatches
    from batcher.plan.visitor import children, with_children

    if isinstance(plan, MapBatches):
        plan = dataclasses.replace(
            plan,
            num_workers=1 if plan.num_gpus > 0 else (cpu_workers or _INFERENCE_CPU_WORKERS),
        )
    kids = children(plan)
    if kids:
        return with_children(plan, [_with_inference_workers(c, cpu_workers) for c in kids])
    return plan


def _with_map_workers(plan, n: int):
    """Return `plan` with every `map_batches` stage's `num_workers` set to `n`.

    Distributed parallelism comes from running many partition tasks across the cluster,
    so a task must run its UDF with intra-task workers sized to *its own* CPU share — not
    the driver-resolved all-local-cores count, which would make every task on every node
    spawn a full-width thread/process pool and oversubscribe the cluster many times over.
    """
    import dataclasses

    from batcher.plan.logical import MapBatches
    from batcher.plan.visitor import children, with_children

    if isinstance(plan, MapBatches):
        plan = dataclasses.replace(plan, num_workers=n)
    kids = children(plan)
    if kids:
        return with_children(plan, [_with_map_workers(c, n) for c in kids])
    return plan


def _write_udf_output(batches: list, write_spec: dict, idx: int) -> tuple[list, object]:
    """Write one worker's UDF output to the sink, returning its locators **and its schema**.

    Shared by the actor-pool path (`_MapActor.run`) and the stateless-task path
    (`_map_udf_task`) so a distributed inference write has exactly one write semantics.
    The shard name is deterministic (`part-{idx}`), so a partition recomputed after a
    preemption overwrites its own partial file rather than orphaning it.

    The spec's `layout` is resolved here, against this shard's own rows: a batch-inference
    write is the case where the driver has *never* seen the output, so the row cap behind
    `repartition(num_files=...)` / `repartition(target_size_mb=...)` can only be computed
    on the worker. `resume` likewise has to arrive here to mean anything.

    **The schema comes back for the same reason the row cap is computed here**:
    `WriteManifest.schema` is documented as attached by "the driver, which knows the plan's
    output type", and on this path the driver does not. A `map_batches` output type is only
    knowable by running the UDF, so the driver ran it -- under a zero-row limit, on itself, to
    learn the schema before writing. For a model that is a model load on the driver, which on a
    GPU-less head node is `cudaErrorInsufficientDriver` and on a 29 GiB input was an OOM kill
    at 16.7 GB, both before a row was written. The worker has just produced the rows; it can
    say what they are for the cost of returning a schema object.
    """
    from batcher.dist.executors.write import write_partitioned_shard

    table = pa.Table.from_batches(batches)
    sink = _spec_sink(write_spec)
    layout = write_spec.get("layout")
    if layout is not None:
        layout = layout.for_shard(idx, int(write_spec.get("shards", 1)))
    files = write_partitioned_shard(
        sink,
        table,
        write_spec["path"],
        write_spec.get("partition_by"),
        idx,
        layout,
        bool(write_spec.get("resume", False)),
    )
    return files, table.schema


def _stream_udf_shard(
    plan, partition: dict, write_spec: dict, idx: int, cfg_json: str | None
) -> tuple[list, pa.Schema | None] | None:
    """Write a task's shard a window at a time, or `None` where it has to be held whole.

    Held whole, a stage that decodes put a worker's share of the *decoded* result in its
    memory at once, which for camera frames is thousands of times the partition it was handed.

    Only where the plan declares its output types. Without them a column can be typed `null`
    in one window and `string` in the next, which `execute_with_udfs` reconciles over the
    whole shard and a file already being written cannot. And only with no file layout asked
    for: a size target is met from the whole shard's bytes per row, which the first window of
    a few hundred rows need not resemble.

    Args:
        plan: The task's pipeline over its single input.
        partition: The partition descriptor.
        write_spec: The sink bound into the stage.
        idx: This shard's index.
        cfg_json: The engine configuration for this task.

    Returns:
        The shard's files and schema, as `_write_udf_output` returns them.
    """
    from batcher import core
    from batcher.config import active_config
    from batcher.core.streaming.windows import output_bound_for, stream_windowed
    from batcher.dist.executors.partition_io.shard_stream import shard_streams, stream_shard
    from batcher.io.source import InMemorySource

    sink = _spec_sink(write_spec)
    layout = write_spec.get("layout")
    if layout is not None and not layout.is_default:
        return None
    if not shard_streams(sink, write_spec.get("partition_by"), None):
        return None
    declared = plan.available_schema()
    if declared is None:
        return None
    source = _lazy_partition_source(partition)
    if source is None:
        return [], None
    resident = core.prebuild_factories(plan)

    def run_window(batches: list[pa.RecordBatch]) -> list[pa.RecordBatch]:
        return core.execute_with_udfs(resident, [InMemorySource(batches)], engine_config=cfg_json)

    try:
        windows = stream_windowed(
            source,
            run_window,
            active_config().optimizer.target_rows_per_task,
            None,
            output_bound=output_bound_for(resident),
        )
        files, schema = stream_shard(
            sink, windows, write_spec["path"], idx, None, bool(write_spec.get("resume", False))
        )
        # A shard whose rows all filtered away still says what the stage emits (`_empty_write`).
        return files, declared.arrow if schema is None else schema
    finally:
        core.release_prebuilt(resident)


def _empty_write(out: list[pa.RecordBatch] | None) -> tuple[list, pa.Schema | None]:
    """A writing shard that produced no rows: no locators, but the UDF's schema if it ran.

    The write-side twin of `_udf_output`. A shard whose rows all filtered away writes no file,
    and its zero-row output is then the only record of what the UDF emits -- which the driver
    needs when *every* shard is empty, because a UDF-staged operand with no file and no schema
    had nothing to scan and the whole breaker above it was refused (`_land_map_stage`).
    """
    return [], (out[0].schema if out else None)


def _udf_output(out: list[pa.RecordBatch] | None) -> list[pa.RecordBatch] | None:
    """A task's empty result as one zero-row batch of the UDF's output schema, or None.

    A `map_batches`/`flat_map` UDF's output type is unknown until it runs, so when every
    row of a partition filtered away, this zero-row batch is the only record of the columns
    it produces. Returning nothing lost them, and a distributed read whose every partition
    came back empty returned a column-less table where single-node returned the columns.
    """
    return [out[0].slice(0, 0)] if out else None


def _map_udf_task(
    plan0,
    partition,
    workers: int = 1,
    cfg_json: str | None = None,
    write_spec: dict | None = None,
    idx: int = 0,
):
    from batcher import core
    from batcher.dist.executors.partition_io import read_partition_descriptor
    from batcher.io.source import InMemorySource

    plan = _with_map_workers(plan0, workers)
    if write_spec is not None:
        streamed = _stream_udf_shard(plan, partition, write_spec, idx, cfg_json)
        if streamed is not None:
            return streamed
    rows = read_partition_descriptor(partition)
    if not rows:
        return ([], None) if write_spec is not None else None
    out = core.execute_with_udfs(plan, [InMemorySource(rows)], engine_config=cfg_json)
    if not out or sum(b.num_rows for b in out) == 0:
        return _empty_write(out) if write_spec is not None else _udf_output(out)
    # Write in place so the post-UDF rows never travel back through the driver.
    if write_spec is not None:
        return _write_udf_output(out, write_spec, idx)
    return out


def _map_agg_task(
    plan0,
    partition,
    group_keys_json,
    aggregates_json,
    workers: int = 1,
    cfg_json: str | None = None,
    target: pa.Schema | None = None,
):
    """Run the map/UDF prefix on a partition, then PARTIAL-aggregate its output.

    The map (the expensive UDF) runs on the worker over its own partition, and only the
    small partial-aggregate state leaves the worker — the driver does the cross-partition
    `combine_finalize`. This distributes a `map_batches → aggregate` pipeline (Ray Data's
    bread and butter) instead of running the whole UDF single-node on the driver."""
    from batcher import core
    from batcher.dist.executors.partition_io import read_partition_descriptor
    from batcher.io.source import InMemorySource

    rows = read_partition_descriptor(partition)
    if not rows:
        return None
    out = core.execute_with_udfs(
        _with_map_workers(plan0, workers), [InMemorySource(rows)], engine_config=cfg_json
    )
    return partial_of_mapped(out, group_keys_json, aggregates_json, target)


def _agg_actor_width(pool_size: int) -> int:
    """Threads each actor of a CPU map/aggregate pool should run its UDF with.

    The pool is the stage's whole parallelism, so its actors should between them hold the
    fleet: `cluster cores / pool size`. Capped by the smallest alive node
    (`_placeable_node_cores`), because an actor's threads all run in one process on one node
    and a pool smaller than the node count would otherwise ask a 16-core box for 128 threads.

    This is the lever the earlier arms missed. `_MapActor.__init__` overrides whatever width
    it is handed with `_with_inference_workers`, so an experiment that widened the *plan* or
    the Ray *reservation* changed nothing and read as "width does not matter" — it was never
    varied. Measured here, same pipeline and same 64-actor pool, 4 threads against 16:
    **1,068 ms against 746 ms**, identical sums. 64 x 16 is 1,024-way on a 1,024-core fleet,
    which is what the 256-actor arm was reaching for when it stalled.

    Args:
        pool_size: Actors in the pool.

    Returns:
        Threads per actor, at least 1.
    """
    per_actor = int(_cluster_cores() // max(1, pool_size))
    return max(1, min(per_actor, int(_placeable_node_cores())))


def _agg_actor_pool(plan0: LogicalPlan, workers: int) -> list | None:
    """A session-warm actor pool for a `map_batches -> aggregate` stage, or `None`.

    `_distributed_map_aggregate` has always run stateless tasks, which is why this shape gets
    nothing from the per-process scan cache (see `_MapActor.run_agg`). Reusing the machinery
    the inference path already has — same builder, same healing, same key — gives it
    persistent workers without a second pool implementation.

    The *registry* is its own, and holds one pipeline at a time: these actors hold
    general-purpose cores rather than the devices a model needs, so a second pipeline evicts
    the first instead of joining it. See `_AGG_POOLS` for what accumulation measured.

    Declined for a GPU stage: those size and place their pool from device measurements
    (`gpu_aware_pool_default`, `_cold_start_devices`), and none of that reasoning applies to a
    CPU aggregate. Declined when `warm_inference_pools` is off, which is the switch that says
    actors must not outlive a query.

    Args:
        plan0: The map prefix, already single-source-relabelled.
        workers: The stage's fan-out — one actor per worker.

    Returns:
        The pool's actors, or `None` to keep the stateless-task path.
    """
    from batcher.config import active_config

    if not active_config().distributed.warm_inference_pools:
        return None
    try:
        num_gpus, _wants_pool, _concurrency, accelerator_type, resources = _map_resources(plan0)
        if num_gpus:
            return None
        opts = _gpu_options(num_gpus, accelerator_type, resources)
        size = max(1, workers)
        width = _agg_actor_width(size)
        sig = _pool_key(plan0, opts)
        stale = [k for k in _AGG_POOLS if k != sig]
        if _AGG_POOL_WIDTH and _AGG_POOL_WIDTH[0] != width:
            stale = list(_AGG_POOLS)  # the live pool's actors are fixed at the old width
        _kill_pool_keys(stale, _AGG_POOLS)
        _AGG_POOL_WIDTH[:] = [width]
        return _resident_pool_for(plan0, opts, size, _AGG_POOLS, cpu_workers=width) or None
    except Exception as exc:  # a pool is an optimisation; never fail the stage for one
        note_suppressed("dist", "acquire the warm pool for a map/aggregate stage", exc)
        return None


def _gather_with_pool_recovery(gather, actor_launch, task_launch, map_plan, actors):
    """Run a map/aggregate stage on `actors`, redoing it on stateless tasks if the pool dies.

    This is `_run_warm_pool`'s contract applied to the aggregate route: **a warm pool must
    never turn a preemption into a failed query**. A stateless task is rescheduled anywhere by
    Ray, so the route had that property for free before it had a pool; an actor pinned to a
    preempted node does not, and rotating the partition onto a neighbouring actor only helps
    while some actor survives.

    Redoing the whole stage is safe rather than merely convenient: a partial is a pure
    function of its durable partition descriptor, and `gather` folds into a state it creates
    itself, so the second pass cannot double-count the first pass's partials.

    Args:
        gather: Runs one full pass with the launcher it is given and returns the folded state.
        actor_launch: Launcher dispatching partition `idx` to its index-stable actor.
        task_launch: Launcher submitting partition `idx` as a stateless task.
        map_plan: The map prefix, used to evict the pool that failed.
        actors: The pool, or `None`/empty to go straight to tasks.

    Returns:
        The folded aggregate state, or `None` when every partition was empty.
    """
    if not actors:
        return gather(task_launch)
    from ray.exceptions import RayError

    from batcher.dist.executors.ray_runtime.policies._faults import runs_elsewhere

    try:
        return gather(actor_launch)
    except RayError as exc:
        if not runs_elsewhere(exc):  # the function's own error, not a lost pool
            raise
        # WARNING rather than the `note_suppressed` DEBUG the other best-effort paths use:
        # nothing was suppressed here, the stage was *recomputed*, and a user looking at why
        # one query took twice as long as the last needs that in the log.
        log_kv(
            _log,
            logging.WARNING,
            "warm map/aggregate pool lost mid-stage; redoing the stage on stateless tasks",
            pool_size=len(actors),
            exc_info=exc,
        )
        _evict_pipeline_pools(map_plan, _AGG_POOLS)
        return gather(task_launch)


def _accelerator_map_aggregate(agg, sources, sid, map_plan, gk, aj, workers):
    """Partial-aggregate an accelerator map stage on its inference actor pool.

    `map_batches(Model, num_gpus=1) -> agg(...)` is the shape every batch-inference
    benchmark has, because reducing on the workers is what stops an engine being charged a
    transfer its rivals do not pay. It nonetheless had no pool: `_agg_actor_pool` declines an
    accelerator stage, so the route fell through to `_map_agg_task`, which reserves **no
    device** and reconstructs the UDF once per partition — a model load, a CUDA context and a
    weight upload apiece. Measured on eight T4s over a 10,000-image corpus, the identical
    dense network: **0.90 s** for the read alone, **1.15 s** running the model on the host,
    and **10.50 s** on the GPUs. The devices were not slow; they were being reacquired.

    Sending it through `_run_pool_stage` gives it the same pool the map-terminal route has --
    one model load per actor, a device reserved for the actor's life, gang-scheduled
    placement, autoscaling, preemption recovery and the measured `num_gpus` feedback loop.
    Only the actor *method* differs: `run_agg` partial-aggregates in the actor, so what
    leaves the worker is still a partial state and the mergeable contract (`partial ->
    combine -> finalize`) is untouched.

    The partition count comes from `_pool_partition_count` rather than the data-driven
    `_adaptive_partition_count`, for the reason that function documents: an accelerator
    stage's unit of work is an actor, and sizing partitions from bytes lets a small corpus
    decide how many devices are allowed to run.

    Args:
        agg: The `Aggregate` node whose input is the map chain.
        sources: The query's bound sources.
        sid: Index of the single source the map chain scans.
        map_plan: The map prefix, single-source relabelled.
        gk: The aggregate's group-key JSON.
        aj: The aggregate's aggregate-spec JSON.
        workers: The stage's fan-out.

    Returns:
        The folded partial-aggregate state, or `None` when every partition was empty.
    """
    from batcher.dist.executors.ray_runtime import current_envelope

    hub = _learning_hub()
    num_gpus, _wants_pool, concurrency, accelerator_type, resources = _map_resources(map_plan)
    # Carbonite's scheduling envelope carries the *adapted* device request, exactly as it
    # does for the map-terminal route; without this the aggregate route would ignore the
    # measured loop that the same pipeline's map form obeys.
    env = current_envelope()
    if env is not None and num_gpus > 0:
        num_gpus = env.num_gpus
    if env is not None and env.accelerator_type is not None:
        accelerator_type = env.accelerator_type
    n_parts = _pool_partition_count(workers, num_gpus, accelerator_type, resources, concurrency)
    proj, pred = _scan_pushdown(map_plan)
    partitions = partition_descriptors(
        sources[sid], workers, projection=proj, predicate=pred, max_partitions=n_parts
    )

    def _run(indices, target=None):
        """The partial states of the partitions at `indices`, in that order."""

        def _launch(actor, partition, _idx, cfg_json=None):
            """Dispatch the partition to the actor's *aggregating* entry point."""
            return actor.run_agg.remote(partition, gk, aj, cfg_json, target)

        return _run_pool_stage(
            agg.input,
            map_plan,
            [partitions[i] for i in indices],
            _gpu_options(num_gpus, accelerator_type, resources),
            workers,
            hub,
            num_gpus=num_gpus,
            accelerator_type=accelerator_type,
            resources=resources,
            concurrency=concurrency,
            launch=_launch,
        )

    fold = DriftingFold(gk, aj)
    for idx, result in enumerate(_run(range(len(partitions)))):
        fold.add(idx, result)
    return fold.finish(_run)


def _finish_map_aggregate(above, agg, gk, aj, state):
    """Finalize a folded partial state into the stage's output table."""
    import pyarrow as pa

    from batcher.dist.executors.partition_io import _apply_above
    from batcher.dist.executors.plan_analysis import _empty_agg_table

    if state is None:
        table = _empty_agg_table(agg)
    else:
        out = engine().combine_finalize(gk, aj, [state])
        table = pa.Table.from_batches([out]) if out is not None else _empty_agg_table(agg)
    return table if not above else _apply_above(above, table)


def _distributed_map_aggregate(above, agg, sources, workers, hub=None):
    """Distribute an aggregate over a linear `map_batches`/UDF pipeline.

    Each worker maps its source partition through the UDF prefix and partial-aggregates
    the result; the driver `combine_finalize`s the partials (mergeable two-phase) and
    applies anything above the aggregate. The UDF — the costly part — runs across the
    cluster, not single-node on the driver."""

    from batcher.dist.executors.ray_runtime import current_envelope, gather_map_results

    _ensure_ray(workers)
    map_plan, sid = _relabel_single_source(agg.input)
    gk, aj = agg_spec_json(agg)
    # An accelerator / load-once stage has its own pool machinery and takes it — see
    # `_accelerator_map_aggregate` for why the stateless-task fallback was so much worse than
    # it looked. Everything below is the CPU aggregate route, unchanged.
    accel_gpus, wants_pool, _concurrency, accel_type, accel_res = _map_resources(map_plan)
    if wants_pool and (accel_gpus > 0 or accel_res):
        return _finish_map_aggregate(
            above,
            agg,
            gk,
            aj,
            _accelerator_map_aggregate(agg, sources, sid, map_plan, gk, aj, workers),
        )
    # The pool is acquired BEFORE the partition count because the count depends on it: a
    # partition is sized to one working unit, and this route's unit is a `_agg_actor_width`-wide
    # actor (16 here) rather than the `_TARGET_TASK_CPUS`-wide task the default assumes. When
    # the pool declines, the units really are tasks and the default is right.
    _cancel_agg_idle_release()  # about to use the pool, so it is not idle
    # Before taking the lease, hand back any *other* pipeline's warm pool if this stage cannot
    # place without its cores. The lease below is what protects a running stage's own actors,
    # and it would otherwise protect a stale pool from a previous query too — which is the
    # self-deadlock `release_foreign_agg_pools` describes.
    release_foreign_agg_pools(map_plan, _agg_actor_width(max(1, workers)))
    # A pool cannot place beside a fleet holding the rows it would read, and tasks can.
    cpus = float(_actor_grant({}).get("num_cpus", 1.0))
    key = _pool_key(map_plan, _gpu_options(accel_gpus, accel_type, accel_res))
    ready = [_agg_actor_width(max(1, workers))] == _AGG_POOL_WIDTH and bool(
        _healthy_actors(_AGG_POOLS.get(key, []))
    )
    pool = ready or not _fleet_in_the_way(_cores_to_find(cpus, max(1, workers)))
    actors = _agg_actor_pool(map_plan, workers) if pool else None
    unit_cpus = _agg_actor_width(max(1, workers)) if actors else None
    n_parts = _adaptive_partition_count(sources[sid], agg.input, workers, task_cpus=unit_cpus)
    proj, pred = _scan_pushdown(map_plan)
    # `max_partitions`, not the worker count — see `_distributed_map`'s note: a
    # compute-derived count passed as `workers` sets `_scan_splits`' coalescing floor out of
    # reach and doubles this route's object-store requests.
    partitions = partition_descriptors(
        sources[sid], workers, projection=proj, predicate=pred, max_partitions=n_parts
    )
    # Skew-aware adaptive CPU per task (sized to the partition that runs the UDF here);
    # placement resolves SPREAD vs locality-aware DEFAULT against the live cluster.
    planned = _adaptive_task_cpus(partitions, agg.input)
    learned = _learned_weight_factor(agg.input, hub)
    shares = _reserved_shares(planned, learned)
    sched = _map_scheduling_options(current_envelope(), shares)
    costs = TaskCosts()
    # A *plain function* asking for a device wants no pool (there is no model to load once),
    # so it stays on tasks — but it still has to be given the device. This route named only
    # the CPU share, so `map_batches(fn, num_gpus=1) -> agg(...)` ran with no accelerator
    # reserved: correct wherever the UDF happened to land on a node that had one, and a
    # `no CUDA-capable device` failure wherever it did not. `_distributed_map` spells the
    # same merge for the same reason — `opts` after the share, so an accelerator stage's
    # zero-CPU request (see `_gpu_options`) overrides it rather than the other way round.
    accel_opts = _gpu_options(accel_gpus, accel_type, accel_res)
    # One object-store copy of the map prefix for the whole stage — see `_shared_arg`.
    plan_ref = _shared_arg(map_plan)
    cfg_for = _engine_config_cache()

    def _task_launch(idx, target=None):
        cores = planned[idx]
        options = {"num_cpus": shares[idx], **accel_opts, **sched}
        task = _map_agg_task.options(**options)
        return costs.submit(
            lambda: task.remote(
                plan_ref, partitions[idx], gk, aj, max(1, round(cores)), cfg_for(cores), target
            ),
            cores,
        )

    def _actor_launch(idx, target=None):
        """Partition `idx` always goes to the same actor — the point of the pool."""
        return actors[idx % len(actors)].run_agg.remote(
            partitions[idx], gk, aj, cfg_for(_agg_actor_width(len(actors))), target
        )

    # Fold each partition's partial into a running state **as it lands**, rather than
    # holding all of them and folding after the barrier. `combine` is associative and
    # commutative, so the running fold is the same state; what changes is that the driver's
    # peak is one partial instead of `partitions` of them, and the Θ(partitions) fold
    # overlaps the map phase instead of forming a serial tail behind it — the term that
    # would otherwise grow as the cluster does.
    #
    # The fold is in **arrival** order, where the gathered list was in partition order, and
    # that is a deliberate trade rather than an oversight: it puts a float reduction's
    # summation order under the scheduler, so a sum can move in its last bits between two
    # runs over the same data. That is the reassociation the distributed contract already
    # allows (partition count moves it too, and `bc-runtime`'s Neumaier compensation is what
    # bounds it either way) — but elsewhere it varies only *across* configurations, and
    # here it also varies within one. Integer and min/max/count aggregates are unaffected; a caller
    # needing bit-repeatable float sums has the same recourse it always had, which is to fix
    # the partition count.
    def _gather(launch):
        """One pass over every partition, folding partials as they land. Returns the state."""
        fold = DriftingFold(gk, aj)
        # The smallest share any of these asks for, so the submit-ahead window counts units
        # rather than cores.
        cpus = min(shares) if shares else 1.0

        def _again(indices, target):
            return gather_map_results(
                lambda i: launch(indices[i], target), len(indices), task_cpus=cpus
            )

        gather_map_results(launch, len(partitions), task_cpus=cpus, sink=fold.add)
        return fold.finish(_again)

    needed = accel_opts.get("num_cpus", max(shares, default=1.0))
    with (
        contextlib.nullcontext({}) if actors else _placeable_scheduling(needed) as placeable,
        _agg_pool_in_use(),
    ):
        if placeable:
            planned, sched = _clamped_to_fleet_bundles(planned, placeable), placeable
        elif not actors and "num_cpus" not in accel_opts:
            planned = _planned_beside_a_fleet(planned, learned)
        shares = _reserved_shares(planned, learned)
        try:
            state = _gather_with_pool_recovery(
                _gather, _actor_launch, _task_launch, map_plan, actors
            )
        finally:
            collect_actor_costs(actors or ())
    _record_task_load(hub, agg.input, costs)
    return _finish_map_aggregate(above, agg, gk, aj, state)
