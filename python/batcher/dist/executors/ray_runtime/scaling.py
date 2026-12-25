"""What the live cluster is, and what of it a query may use.

Reads the cluster shape on demand (so it tracks autoscaler growth/shrink), narrows it to
the nodes a worker can actually be placed on *and kept* on — the head is excluded, and so
is anything Ray has marked for drain — and clamps a requested worker fan-out to that
schedulable capacity.

This is the *measuring* side. Asking the autoscaler for capacity lives in
`autoscale_request`, and waiting for what was asked to arrive lives in `readiness`.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
from typing import Any

from batcher._internal.accelerators import (
    binding_gpu_memory_bytes,
    is_accelerator_node,
)
from batcher._internal.logging import note_suppressed
from batcher.config import active_config
from batcher.plan.resource import HardwareProfile


class _Topology:
    """A one-shot snapshot of the live cluster shape (alive node records + resources).

    Carries the drain list too, because it is part of "what is schedulable" and is read on
    the same paths: without it here, every `_worker_eligible` call inside a scope would make
    its own GCS round trip, which is the O(workers x nodes) cost this snapshot exists to
    remove.

    And the per-node **free** CPU, for the same reason and because it was the hole in it.
    `node_classes` reads that through `capacity.free_cpus_by_node`, which went straight to the
    GCS on every call — so a scope that had carefully snapshotted `ray.nodes()` still paid one
    round trip per `node_classes()`, and the placement phase calls it from five places (the
    pack decision, the node-class selector, `placeable_workers`, the zone selector, the
    pending-demand diagnosis). `None` when the figures could not be read, which every reader
    already treats as "assume nameplate".
    """

    __slots__ = ("alive_nodes", "derived", "draining", "free_cpus", "resources")

    def __init__(
        self,
        alive_nodes: list[dict],
        resources: dict,
        draining: frozenset[str] = frozenset(),
        free_cpus: dict[str, float] | None = None,
    ) -> None:
        self.alive_nodes = alive_nodes
        self.resources = resources
        self.draining = draining
        self.free_cpus = free_cpus
        # Memoized O(nodes) projections of the records above — `node_classes()` and
        # `cluster_shape()`. Collapsing the GCS *reads* into one snapshot left the
        # *derivations* running once per caller, and there are twelve `node_classes()`
        # call sites: the pack decision, the node-class selector, `placeable_workers`,
        # the zone selector, the pending-demand diagnosis, the spot-node set, the
        # accelerator probes, and the fill-worker sizing. Each rebuilt one dict per node.
        #
        # Measured against a synthetic 50,000-node cluster, one query's placement phase
        # spent 709 ms of its 1.3 s rebuilding the same list. The snapshot fixes the
        # topology for the length of the scope by construction, so a projection of it is
        # fixed too, and memoizing changes no value any caller sees.
        self.derived: dict[str, Any] = {}  # heterogeneous memo: each key has its own shape


# The topology snapshot in force for the current scheduling phase, if any. A distributed
# query reads the cluster shape from several places (transport choice, placement strategy,
# node-class selector, spread heuristic) — each an O(nodes) `ray.nodes()` RPC. Inside a
# `topology_scope()` they share ONE read. Ambient (a ContextVar) so it reaches those helpers
# without threading a snapshot through every call. Left unset (None) → every reader reads
# live, exactly as before.
_TOPOLOGY: contextvars.ContextVar[_Topology | None] = contextvars.ContextVar(
    "batcher_topology_snapshot", default=None
)


# How long a live drain read is reused. The list is polled from two places that run at very
# different rates: fan-out sizing reads it once per query, but the shuffle barrier polls it
# every `poll_seconds` (0.5 s) for the whole barrier, and an uncached read there is a GCS
# round trip twice a second for the length of a shuffle. A couple of seconds of staleness
# costs nothing — a drain notice precedes reclamation by tens of seconds at minimum — while
# an uncached read scales GCS load with barrier duration.
_DRAIN_TTL_S = 2.0
#: `(monotonic_deadline, node_ids)` for the last live read, or `None` before the first.
_drain_cache: tuple[float, frozenset[str]] | None = None


def _read_draining() -> frozenset[str]:
    """The nodes Ray is draining as of now, whatever `topology_scope()` recorded.

    A TTL-cached read of Ray's drain list; empty on any failure. For a caller polling for a
    notice that arrives mid-query; one that is sizing a stage wants `draining_node_ids`.

    Deliberately unlocked: the worst a race does is two threads making the same GCS call and
    one overwriting the other's identical answer. A lock here would serialize every barrier
    poll in the process to protect against a benign duplicate read.
    """
    global _drain_cache
    import time

    cached = _drain_cache
    now = time.monotonic()
    if cached is not None and now < cached[0]:
        return cached[1]
    try:
        import ray._private.state as ray_state

        draining = frozenset(ray_state.state.get_draining_nodes() or ())
    except Exception as exc:
        note_suppressed("dist", "read draining nodes", exc)
        draining = frozenset()
    _drain_cache = (now + _DRAIN_TTL_S, draining)
    return draining


def _reset_drain_cache() -> None:
    """Drop the cached drain read (tests, and any caller wanting a fresh probe)."""
    global _drain_cache
    _drain_cache = None


# How long an *unscoped* cluster-shape read is reused, and the reason the number is this
# small rather than this large.
#
# `topology_scope()` collapses the placement phase's reads into one, but it deliberately
# covers only that phase — the autoscale wait and the worker clamp ahead of it must see the
# cluster grow. Everything outside the scope therefore still read live, and measured against
# a local cluster one `collect(distributed=True)` made **19 O(nodes) GCS round trips**: 12
# `ray.nodes()` (5 from `cluster_topology`, 5 from `_alive_nodes`, 2 building the snapshot)
# and 7 `available_resources_per_node`. Two of the nineteen were the snapshot the design
# intends; the other seventeen re-asked the same question inside the same few milliseconds.
#
# The comment those reads were written under says `ray.nodes()` is a cheap RPC, and on a
# cluster of tens of nodes it is. It is not a property of the call, though — it is a property
# of the cluster: the reply carries one record per node, with its resource dict, so the cost
# is O(nodes) in GCS work, network and Python deserialization. At a hundred thousand nodes
# nineteen of them per query is the whole query.
#
# **50 ms, because that is provably below the fastest poller.** The autoscale wait polls at
# `max(0.1, autoscale_poll_s)` (`readiness._await_autoscale`), so a window half that size
# cannot serve a cached answer to the one loop whose correctness depends on seeing growth;
# it is also two orders of magnitude longer than the burst of reads a single query makes.
# The window is per component, so a caller that wants only the node list does not pay for
# the free-CPU read it never asked for.
_LIVE_TTL_S = 0.05

#: `(monotonic_deadline, value)` per live read, or `None` before the first. One entry per
#: read rather than one for the cluster shape as a whole, because the readers genuinely
#: differ: `_alive_nodes` wants only the node list, and folding `cluster_resources()` into
#: the same entry would make a caller that never asked for totals fail on a Ray build (or a
#: test stub) that does not expose them.
_nodes_cache: tuple[float, list[dict]] | None = None
_resources_cache: tuple[float, dict] | None = None
_free_cpus_cache: tuple[float, dict[str, float] | None] | None = None


def _live_alive_nodes() -> list[dict]:
    """Alive node records, reused for `_LIVE_TTL_S`.

    Unlocked for the same reason `_read_draining` is: a race costs two identical GCS reads,
    and a lock would serialize every topology question in the process to prevent that.
    """
    global _nodes_cache
    import time

    import ray

    cached = _nodes_cache
    now = time.monotonic()
    if cached is not None and now < cached[0]:
        return cached[1]
    nodes = [n for n in ray.nodes() if n.get("Alive", True)]
    _nodes_cache = (now + _LIVE_TTL_S, nodes)
    return nodes


def _live_cluster_resources() -> dict:
    """Total cluster resources, reused for `_LIVE_TTL_S`."""
    global _resources_cache
    import time

    import ray

    cached = _resources_cache
    now = time.monotonic()
    if cached is not None and now < cached[0]:
        return cached[1]
    resources = ray.cluster_resources()
    _resources_cache = (now + _LIVE_TTL_S, resources)
    return resources


def _reset_topology_cache() -> None:
    """Drop the cached live reads (tests, and any caller wanting a fresh probe)."""
    global _nodes_cache, _resources_cache, _free_cpus_cache
    _nodes_cache = None
    _resources_cache = None
    _free_cpus_cache = None


def draining_node_ids() -> frozenset[str]:
    """Hex ids of nodes Ray has marked for drain, or empty when that cannot be read.

    A draining node is alive, advertises its full resources, and is going away — the
    autoscaler is scaling it in, KubeRay is evicting its pod, or a spot reclamation notice
    reached the node provider. Ray keeps reporting it as schedulable because tasks already
    on it must finish, but placing *new* work there loses that work minutes later.

    Every fan-out sizing in this module counted those nodes. On an autoscaling cluster mid
    scale-in, or a spot fleet mid churn, that means the fleet is sized to capacity already
    committed to disappearing: the placement group reserves bundles on a node being removed,
    the actors land, and the shuffle pays a recompute for output that was never going to
    survive. The drain list is the one signal separating "alive" from "alive and staying",
    and it arrives *before* the loss rather than after.

    Snapshot-aware: inside a `topology_scope()` this is the set read once for the whole
    scheduling phase, so a W-worker fleet costs one GCS round trip rather than W.

    Best-effort: `get_draining_nodes` is a private accessor, so a Ray version without it —
    or a GCS that will not answer — degrades to today's behavior (count every alive node)
    rather than failing a query over a scheduling refinement.
    """
    snap = _TOPOLOGY.get()
    if snap is not None:
        return snap.draining
    return _read_draining()


def _schedulable(nodes: list[dict]) -> list[dict]:
    """`nodes` minus those Ray is draining — unless that would leave nothing.

    A fleet must still be placeable on a cluster where *every* remaining node is draining:
    running on capacity that is going away beats not running at all, and the recovery path
    (recompute, replication, proactive migration) exists for exactly that case. So this only
    ever removes nodes when survivors remain.
    """
    draining = draining_node_ids()
    if not draining:
        return nodes
    staying = [n for n in nodes if n.get("NodeID") not in draining]
    return staying or nodes


def _read_topology() -> _Topology:
    from batcher.dist.executors.ray_runtime.capacity import _live_free_cpus_by_node

    return _Topology(
        _live_alive_nodes(), _live_cluster_resources(), _read_draining(), _live_free_cpus_by_node()
    )


@contextlib.contextmanager
def topology_scope():
    """Snapshot the live cluster shape once for the enclosed scheduling phase.

    Collapses the ~5 `ray.nodes()`/`cluster_resources()` reads a distributed query's
    placement/transport phase makes into a single one. MUST be entered only *after* the
    autoscale-wait and worker clamp have settled the cluster size — those poll the live
    topology and must never see a stale snapshot; within this scope the size is fixed, so a
    snapshot is faithful. A read failure inside falls back to live reads (the snapshot is
    best-effort). Nesting reuses the outer snapshot.
    """
    if _TOPOLOGY.get() is not None:
        yield  # already inside a scope — reuse it
        return
    try:
        snap = _read_topology()
    except Exception:
        yield  # topology unreadable → readers fall back to live
        return
    token = _TOPOLOGY.set(snap)
    try:
        yield
    finally:
        _TOPOLOGY.reset(token)


# The Ray head node's marker. Distributed WORKER actors are never placed on the head
# (it runs the GCS / dashboard / job supervisor — scheduling data operators there causes
# contention and instability), so every node-count that sizes the worker fan-out MUST
# exclude it too. When the head is the whole cluster it is kept (it has to run the work).
_HEAD_MARKER = "node:__internal_head__"


def _worker_eligible(nodes: list[dict]) -> list[dict]:
    """`nodes` minus the Ray head and minus anything Ray is draining, matching worker
    placement — unless that would leave nothing (a single-node run must keep the head; a
    fully-draining cluster must still run somewhere). Sizing the fan-out from these keeps the
    worker count at what can actually be PLACED *and kept*: counting the head made a
    data-heavy shuffle request one worker more than the schedulable node count, and the
    un-placeable actor hung the spawn (`ray.get` on its address never returned); counting a
    draining node places work that is lost when the node goes (see `_schedulable`)."""
    non_head = [n for n in nodes if _HEAD_MARKER not in n.get("Resources", {})]
    return _schedulable(non_head or nodes)


def _alive_nodes() -> list[dict]:
    """Worker-eligible alive node records (head excluded) — from the active snapshot if any,
    else a `_LIVE_TTL_S`-windowed `ray.nodes()`. Head-excluded so every fan-out sizing agrees
    with placement.

    Memoized inside a scope, because `_worker_eligible` builds two fresh lists of the whole
    fleet and this is called from the class index, the shape bridge and every node count. The
    snapshot fixes the node list for the length of the scope, so filtering it twice cannot
    give two answers.
    """
    snap = _TOPOLOGY.get()
    if snap is not None:
        cached = snap.derived.get("alive_nodes")
        if cached is None:
            cached = _worker_eligible(snap.alive_nodes)
            snap.derived["alive_nodes"] = cached
        return cached
    return _worker_eligible(_live_alive_nodes())


def alive_node_count() -> int:
    """The number of alive nodes — snapshot-aware, so a placement/spread check does not
    trigger its own `ray.nodes()` RPC when a `topology_scope()` is active. Returns 0 on an
    unreadable topology (callers treat that as 'unknown')."""
    try:
        return len(_alive_nodes())
    except Exception:
        return 0


def cluster_node_count() -> int:
    """Alive nodes in the **whole** cluster, head included — snapshot-aware like its
    worker-eligible sibling.

    Distinct from `alive_node_count`, and the distinction is load-bearing. That one answers
    "how many nodes may a worker be *sized* for", which excludes the head because a fan-out
    sized to include it asks for one more worker than can be placed. This one answers "is
    this cluster one machine", which is a property of the cluster and not of who may run on
    it: a placement group whose bundles carry no head-excluding resource lands on the head
    like any other node, so a head-plus-one-worker cluster genuinely has two nodes to spread
    across. Reading the worker-eligible count there made every such cluster look single-node
    and silently downgraded SPREAD to PACK.

    Returns:
        The alive node count, or 0 on an unreadable topology (callers treat that as unknown).
    """
    try:
        snap = _TOPOLOGY.get()
        return len(snap.alive_nodes if snap is not None else _live_alive_nodes())
    except Exception:
        return 0


def cluster_topology() -> dict:
    """Live cluster shape: alive node count + total CPUs/GPUs. Ray must be up.

    Tracks autoscaler growth and shrink: inside a `topology_scope()` (the placement/transport
    phase) every reader shares one snapshot, and outside it the read is windowed by
    `_LIVE_TTL_S` — short enough that the autoscale poll loop, which sleeps at least twice
    that long between reads, always sees a fresh cluster.
    """
    snap = _TOPOLOGY.get()
    if snap is not None:
        nodes = _worker_eligible(snap.alive_nodes)
    else:
        nodes = _worker_eligible(_live_alive_nodes())
    # CPU/GPU/memory summed over the worker-eligible nodes (head excluded), so a CPU- or
    # memory-driven fit never counts a resource no worker will run on — consistent with the
    # head-excluded `nodes`. `min_node_memory` is the smallest worker node's RAM: the
    # SPREAD-safe per-worker memory ceiling (a grant sized above it would OOM the smallest
    # node it lands on), the hardware fact Carbonite sizes the distributed spill budget from.
    mem = [float(n.get("Resources", {}).get("memory", 0.0)) for n in nodes]
    cpu = [float(n.get("Resources", {}).get("CPU", 0.0)) for n in nodes]
    return {
        "nodes": max(1, len(nodes)),
        "cpus": sum(cpu),
        "gpus": sum(float(n.get("Resources", {}).get("GPU", 0.0)) for n in nodes),
        "memory": sum(mem),
        "min_node_memory": min((m for m in mem if m > 0), default=0.0),
        # The smallest worker node's cores: the widest per-task CPU grant that can be placed.
        "min_node_cpus": min((c for c in cpu if c > 0), default=0.0),
    }


def worker_node_memory_bytes() -> int:
    """The smallest worker node's RAM in bytes — the per-worker memory ceiling for a SPREAD
    fleet — or ``0`` when unknown (Ray down / no memory resource advertised).

    This is the hardware fact the distributed memory budget must respect: the driver may be a
    large box (e.g. a 197 GiB head) while workers are small (e.g. 34 GiB), so a budget sized
    from the driver's RAM would over-commit every worker. Sizing from the *worker* node keeps
    a distributed operator's spill threshold within the machine it actually runs on."""
    try:
        return int(cluster_topology().get("min_node_memory", 0.0))
    except Exception:
        return 0


def _class_index() -> dict:
    """Node-class key -> the ids of the nodes in that class. One pass, cheap keys.

    The shared half of `node_classes`, `node_class_census` and `fabric.shape.cluster_shape`:
    the fleet is walked, and classified, exactly once per query. Two separate passes over
    every node record cost 240 ms and 170 ms of a single query against a synthetic
    100,000-node fleet, most of its placement phase.

    The classification itself lives in `fabric.census`, which is pure: it takes the node
    records and the two side tables rather than reading Ray, so this stays the only place the
    cluster is read from.

    Memoized for the length of a `topology_scope()`; outside one it is rebuilt live, so the
    autoscale wait and the worker clamp still see the fleet grow.
    """
    snapshot = _TOPOLOGY.get()
    if snapshot is not None:
        cached = snapshot.derived.get("class_index")
        if cached is not None:
            return cached
    from batcher.dist.executors.ray_runtime.capacity import free_cpus_by_node
    from batcher.dist.executors.ray_runtime.fabric.census import build_census
    from batcher.dist.executors.ray_runtime.fabric.shape import _zone_label
    from batcher.dist.executors.ray_runtime.fleet_health import unhealthy_gpus_by_node

    index = build_census(
        _alive_nodes(),
        free_cpus_by_node(),
        unhealthy_gpus_by_node(),
        shape_zone=_zone_label,
    )
    if snapshot is not None:
        snapshot.derived["class_index"] = index
    return index


def fleet_census() -> dict:
    """The fleet's classes and their node ids, for the shape bridge.

    Public within `ray_runtime` because `fabric.shape` needs the same pass this module
    memoizes, and duplicating the read is exactly what the census exists to stop. Empty when
    the topology is unreadable, which every caller already treats as "keep your defaults".
    """
    try:
        return _class_index()
    except Exception as exc:
        note_suppressed("dist", "read the fleet census", exc)
        return {}


def _class_entry(key) -> dict:
    """One node-class key rendered as the entry dict every consumer reads.

    Projects the census key down to the fields the placement path asks about — the rack,
    power domain and device health it also carries are the shape bridge's business.
    """
    return {
        "cpus": key.cpus,
        "free_cpus": key.free_cpus,
        "gpus": key.gpus,
        # Per-node RAM, so a placement check can bound by the resource a bundle reserves
        # alongside cores. `0.0` when the node advertises no `memory` resource, which callers
        # read as "do not bound by memory" rather than "this node has none".
        "memory": key.memory,
        # Non-GPU accelerators (TPU / Trainium / Gaudi / NPU) Ray doesn't count as `GPU`; lets
        # the CPU-fleet isolation treat a TPU node as an accelerator node.
        "accelerators": key.accelerators,
        "accelerator_type": key.accelerator_type,
        # The availability zone, and the label key it was read from. Both, because a fleet
        # pinned to a zone must be selected on the key that actually carries it — a managed
        # Kubernetes fleet labels `topology.kubernetes.io/zone` and a plain Ray one
        # `ray.io/availability-zone`, and selecting on the wrong one matches nothing. `("", "")`
        # on an unlabelled node, which every zone-aware decision reads as "no opinion".
        "zone_label": key.zone_label,
        "zone": key.zone,
        # Whether the node is spot capacity. A reclamation wave takes a whole instance group,
        # so this is the failure domain a shuffle replica most needs to be placed outside of —
        # a second copy on another spot node of the same group dies with the first. False on an
        # unlabelled node, which keeps an unlabelled fleet behaving exactly as it did before.
        "preemptible": key.preemptible,
        # The purchase mode and the label key it was read from. Both, for the reason the zone
        # pair states: a fleet held to on-demand capacity has to be selected on the key that
        # carries it, and a Karpenter-labelled fleet answers nothing to `ray.io/market-type`.
        # `("", "")` on an unlabelled node, which capacity-aware placement reads as "this
        # fleet cannot express the preference" and declines to emit a selector for.
        "market_label": key.market_label,
        "market_type": key.market_type,
        # Schedulable devices, after the health probe's verdicts — carried here rather than
        # left to the shape bridge because `executor._accelerator_fill_workers` sizes an
        # accelerator stage on this projection; see its docstring. Equals `gpus` when health
        # checking is off or telemetry is unreadable.
        "healthy_gpus": max(0.0, key.gpus - max(0, key.unhealthy_gpus)),
    }


def node_class_census() -> list[dict]:
    """`node_classes()` grouped: one entry per distinct class, plus a `count`.

    The same records, deduplicated. Every consumer but one asks an *aggregate* question — how
    many workers fit, is any node wide enough to pack onto, which zone is best, what device
    models are present — and none of those needs to know which machine is which. A cluster of
    a hundred thousand nodes is a handful of instance types across a handful of zones, so
    answering them over classes rather than nodes is what stops the driver's per-query cost
    growing with the fleet.

    Each entry carries the fields `node_classes()` reports minus `node_id`, plus:

    * `count` — how many nodes are in this class.

    **A consumer that ignores `count` under-counts the fleet**, which is why this is a separate
    function rather than a changed return shape: an unconverted caller keeps reading
    `node_classes()` and stays correct, merely slower, instead of silently sizing a fan-out to
    the number of instance types.

    Returns:
        One entry per class, or `[]` when the topology is unreadable (the caller then keeps
        its homogeneous defaults).
    """
    try:
        return [{**_class_entry(key), "count": len(ids)} for key, ids in _class_index().items()]
    except Exception as exc:
        note_suppressed("dist", "read the node class census", exc)
        return []


def cluster_numa_nodes() -> int:
    """NUMA domains on the cluster's *least* partitioned worker shape, at least `1`.

    How finely a node should be tiled into workers. One worker per node was the fan-out for a
    long time, on the stated grounds that "more workers than nodes can't add CPU parallelism
    since cores are the limit, but each node-worker saturates its cores via morsel
    parallelism". Measured on a 4 x 96-core / 2-NUMA cluster at TPC-H sf100, it does not: the
    profiler reports **60% core utilization** at one worker per node, and splitting each node
    in two is worth 1.24-1.39x —

    | workers | join | group-by |
    |---|---|---|
    | 4 (1/node) | 14,432 ms | 8,771 ms |
    | 8 (2/node) | **10,369** | **7,067** |
    | 16 (4/node) | 9,945 | 7,414 |

    — and past two per node it flattens, which is what makes NUMA the rule rather than a
    tuned constant. A worker is one process holding one set of hash tables and morsels; spread
    across two memory domains, half its loads are remote. One worker per domain keeps them
    local, and the measured optimum landing exactly on the domain count is the evidence for
    reading it that way rather than picking a number.

    The **minimum** across shapes, matching `cluster_l3_cache_bytes`: the grant is uniform
    across the fleet, so it must be one a less-partitioned node can also host without being
    split finer than its own topology wants.

    Best-effort, and deliberately `1` on any failure — an unprobeable fleet keeps the
    one-worker-per-node fan-out.

    Returns:
        NUMA domains per worker node, at least 1.
    """
    from batcher.dist.executors.ray_runtime.hardware_probe import cluster_hardware_profiles

    seen = [c for p in cluster_hardware_profiles() if (c := int(p.get("numa_nodes") or 0)) > 0]
    return min(seen) if seen else 1


def node_classes() -> list[dict]:
    """Per-alive-node resource class: ``{"node_id", "cpus", "free_cpus", "gpus", "memory",
    "accelerators", "accelerator_type", "zone_label", "zone", "preemptible", "market_label",
    "market_type", "healthy_gpus"}``.

    The explicit cluster-heterogeneity model the scheduler lacked: a node is a "GPU
    node" when it exposes a `GPU` resource, a "CPU-only node" otherwise. The accelerator
    type comes from Ray's default `ray.io/accelerator-type` node label when present.
    Read on demand (Ray must be up) so it tracks autoscaler growth/shrink; empty when the
    topology is unreadable (the caller then keeps its homogeneous defaults).

    `cpus` is the nameplate; `free_cpus` is what is unreserved now (`capacity.free_cpus_by_node`,
    falling back to `cpus`). Conflating "how big is this node" with "what will fit on it" is
    what made a fleet ask for a shape only a completely idle cluster could host.

    **Prefer `node_class_census()` unless you need `node_id`.** This expands the census back to
    one entry per node, which is O(nodes) in dict construction and is a cost an aggregate
    question has no reason to pay. The one caller that genuinely needs identity is the shuffle's
    spot-node set, which places a replica outside a failure domain.

    Grouped by class rather than in the cluster's own node order, which no caller depends on:
    the readers take a `min`, a `sum`, a tiling count or a set, and the one that zips two lists
    (`executor._fill_grant`) takes both from this same call.
    """
    snapshot = _TOPOLOGY.get()
    if snapshot is not None:
        cached = snapshot.derived.get("node_classes")
        if cached is not None:
            return cached
    try:
        out = [
            {**_class_entry(key), "node_id": node_id}
            for key, ids in _class_index().items()
            for node_id in ids
        ]
    except Exception as exc:
        note_suppressed("dist", "read node classes", exc)
        return []
    if snapshot is not None:
        # Memoized separately from `_class_index`: the index is the cheap shared pass, this is
        # the O(nodes) expansion of it, and a caller that needs identity should pay for it once
        # per scope rather than once per call. There are twelve call sites.
        snapshot.derived["node_classes"] = out
    return out


def cluster_hardware_profile() -> HardwareProfile | None:
    """The `HardwareProfile` Kyber should plan against for a distributed run, or `None`.

    Built from live topology so the optimizer's cache/memory-sized thresholds track the
    *workers*, not the driver — which may be a fat head node next to small workers. Every
    field is the **binding** (weakest) worker so a plan sized against it is valid on every
    node it might land on: cores from the smallest worker, RAM from `worker_node_memory_bytes`
    (already the minimum), VRAM from the smallest device model any GPU node advertises, and L3
    cache from the smallest-cache node shape (probed from the workers — Ray's topology omits it,
    so this used to be `0` and every cluster query fell back to the config broadcast threshold).

    `gpu_count` is the cluster's **device** total, not the number of GPU-bearing nodes. Those
    differ on any multi-GPU node, and the figure is consumed as a device count (a whole-cluster
    VRAM budget is `one_gpu_gb * gpu_count`), so reporting nodes under-counted an 8-GPU box
    eightfold and refused work the cluster could hold.

    `cluster` carries what the binding-node fields cannot: how those devices and cores are
    *distributed* (see `plan.resource.cluster`), and the binding device model is derived from
    it rather than restated here.

    Returns `None` when the topology is unreadable (Ray down), so the caller falls back to the
    single-node local profile rather than a fabricated one.
    """
    # One snapshot for the whole build. Assembling a profile reads the topology from four
    # places — `node_classes`, `worker_node_memory_bytes`, `cluster_shape`, and the worker
    # probe's own node list — and without a scope each is a separate GCS round trip *per
    # planned query*. They must also agree with each other: an autoscale landing between two of
    # them produced a profile whose binding core count and fleet shape described different
    # clusters. Nesting is a no-op, so a caller that already holds a scope keeps its own.
    with topology_scope():
        return _cluster_hardware_profile()


def _cluster_hardware_profile() -> HardwareProfile | None:
    """The unsnapshotted build behind `cluster_hardware_profile`."""
    classes = node_classes()
    if not classes:
        return None
    worker_count = len(classes)
    min_cores = min((int(c["cpus"]) for c in classes if c["cpus"] > 0), default=0)
    gpu_devices = int(sum(c["gpus"] for c in classes))
    from batcher.dist.executors.ray_runtime import hardware_probe as probe
    from batcher.dist.executors.ray_runtime.fabric.shape import cluster_shape

    probe.warn_once_if_fleet_is_mixed()
    measured_vram = probe.cluster_measured_gpu_memory_bytes()
    return HardwareProfile.for_cluster(
        cluster=cluster_shape(),
        cpu_cores=min_cores,
        memory_bytes=worker_node_memory_bytes(),
        worker_count=worker_count,
        gpu_count=gpu_devices,
        # What the workers *measured*, falling back to what their model label *implies*. The
        # label lookup is the only thing available on an unprobeable fleet and it is blind to
        # an unlabelled node, an unrecognized part, and a MIG instance — where it does not
        # merely report unknown but reports the whole board for a seventh of one. The probe has
        # already been paid for by the cache and fingerprint fields beside it.
        gpu_memory_bytes=measured_vram or binding_gpu_memory_bytes(classes),
        # The binding worker's L3, probed from the workers themselves — Ray's topology omits
        # cache, so this was left `0` and every cluster query fell back to the config broadcast
        # threshold. Cached per topology and best-effort, so an unprobeable cluster is unchanged.
        l3_cache_bytes=probe.cluster_l3_cache_bytes(),
        # The machine class anything learned in machine units about this fleet is keyed by.
        # Kyber runs here on the driver, which executes none of the work, so without this the
        # cost coefficients and CPU shares it reads back describe the driver's machine and every
        # worker's measurement is dropped at the reader. A mixed fleet has a class of its own.
        fingerprint=probe.cluster_worker_fingerprint(),
        # The volume the *workers* spill to. Priced from the driver's own disk, an
        # out-of-core plan on a fleet with network-attached scratch was costed as though it
        # ran on the head node's NVMe.
        storage_class=probe.cluster_storage_class(),
    )


def cpu_only_can_host(workers: int, num_cpus: float) -> bool:
    """Whether the cluster's **CPU-only** nodes alone can host `workers` x `num_cpus` cores.

    The gate for keeping a relational (CPU) fleet off accelerator nodes on a heterogeneous
    cluster: only restrict the fleet to CPU-only nodes when those nodes have the capacity
    to run it — otherwise the restriction would under-provision (or fail to place) the
    query, so the fleet is left free to use every node (today's behavior). Returns False
    on a homogeneous cluster (no accelerator nodes ⇒ nothing to keep off) or unreadable
    topology. Accelerator = GPU or custom accelerator (see `is_accelerator_node`).
    """
    classes = node_classes()
    if not classes or not any(is_accelerator_node(c) for c in classes):
        return False  # homogeneous / accelerator-less → no restriction (use all nodes)
    cpu_only_cores = sum(c["cpus"] for c in classes if not is_accelerator_node(c))
    return cpu_only_cores >= workers * max(num_cpus, 1e-9)


# A marker amount of the CPU-node custom resource — enough to *require* a labelled node
# without bounding how many tasks pack onto it (an affinity marker, not a capacity limit).
_CPU_NODE_EPS = 0.001


def node_class_selector(prefer_cpu_only: bool, workers: int, num_cpus: float) -> dict:
    """Ray resource fragment that HARD-restricts a fleet to CPU-only nodes, or ``{}``.

    Returns ``{"resources": {cpu_node_resource: _CPU_NODE_EPS}}`` — a requirement only
    nodes advertising the custom resource can satisfy — when the fleet asked to stay off
    GPU nodes (`prefer_cpu_only`), the config gate is on (`heterogeneous_node_isolation`),
    AND the live cluster's CPU-only nodes can actually host `workers x num_cpus` cores
    (`cpu_only_can_host`). Empty otherwise — a homogeneous / GPU-less cluster, an
    unreadable topology, the gate off, or CPU-only nodes too small — so the restriction
    can never make a query unschedulable (it then falls back to Ray's best-effort
    GPU-node avoidance, today's behavior).

    A custom resource is used rather than a node id / `NodeAffinitySchedulingStrategy`
    because it is a node *property* re-advertised when the autoscaler replaces a node, so
    the restriction survives spot churn; and because "GPU-absence" cannot be expressed as
    a soft node-label match. It is *additive* to Ray's soft `RAY_scheduler_avoid_gpu_nodes`
    — it makes the exclusion hard, so a CPU shuffle cannot steal an idle GPU node's cores.

    **Which** resource is read off the live cluster (`cpu_only_marker_resource`) rather than
    assumed to be the configured `cpu_node`, because a managed fleet has already labelled
    itself under its own name and selecting on an unadvertised one matches nothing.
    """
    if not prefer_cpu_only:
        return {}
    dc = active_config().distributed
    if not dc.heterogeneous_node_isolation:
        return {}
    if not cpu_only_can_host(workers, num_cpus):
        return {}
    from batcher.dist.executors.ray_runtime.node_markers import cpu_only_marker_resource

    marker = cpu_only_marker_resource(_alive_nodes(), dc.cpu_node_resource)
    return {"resources": {marker: _CPU_NODE_EPS}}


def clamp_workers(
    workers: int,
    num_cpus: float = 1.0,
    num_gpus: float = 0.0,
    *,
    memory_bytes: int = 0,
    cpu_only: bool = False,
) -> int:
    """Clamp the requested worker fan-out to what the cluster can actually schedule.

    Each worker asks for `num_cpus` cores (and, for a GPU stage, `num_gpus` GPUs), so the
    cluster fits `floor(cpus / num_cpus)` workers — bounded *also* by `floor(gpus /
    num_gpus)` when GPUs are requested, since a GPU stage cannot pack more workers than
    there are GPUs. Fractional requests pack more than one per device, whole-or-larger
    requests fewer. Creating more than fit over-subscribes the cluster (and makes the
    gang-scheduling placement group unsatisfiable). The query scope already asked the
    autoscaler to grow (`request_autoscale`); on a genuine autoscaling cluster
    (`distributed.autoscale_wait_s > 0`) we then *wait* — bounded — for the new nodes
    (CPU *and* GPU) to arrive, so the job runs on the scaled-up cluster instead of
    under-provisioned. With the wait off (the default) it clamps to current capacity.
    `memory_bytes` and `cpu_only` describe the rest of what the fleet's bundle reserves —
    the per-worker RAM grant, and whether the fleet is held to non-accelerator nodes. Both
    narrow what can host a worker, and omitting them overstates capacity in the one
    direction that hangs the job (see `capacity.placeable_workers`).

    Always leaves at least one worker; a no-op when Ray reports no CPUs (test stubs).
    """
    import ray

    if not ray.is_initialized():
        return workers
    num_cpus = max(num_cpus, 1e-9)
    topo = cluster_topology()
    avail_cpus = int(topo["cpus"])
    capacity = int(avail_cpus / num_cpus)
    if num_gpus > 0:
        capacity = min(capacity, int(topo["gpus"] / num_gpus))
    # ...and by what a single node can *host* (see `capacity.placeable_workers`).
    from batcher.dist.executors.ray_runtime.capacity import placeable_workers
    from batcher.dist.executors.ray_runtime.readiness import _await_autoscale

    fits = placeable_workers(num_cpus, num_gpus, memory_bytes=memory_bytes, cpu_only=cpu_only)
    capacity = capacity if fits is None else min(capacity, fits)
    if avail_cpus <= 0 or workers <= capacity:
        return workers
    # The query scope already asked the autoscaler for these resources
    # (`request_autoscale`); here we only wait (bounded) for them to arrive, then clamp
    # to what is schedulable. A GPU stage waits for the GPUs too, not just the cores.
    target_cpus = math.ceil(workers * num_cpus)
    target_gpus = workers * num_gpus
    topo_now = _await_autoscale(target_cpus, avail_cpus, target_gpus, float(topo["gpus"]))
    avail_now = topo_now or avail_cpus
    fit = int(avail_now / num_cpus)
    if num_gpus > 0:
        fit = min(fit, int(float(cluster_topology()["gpus"]) / num_gpus))
    # Re-read after the wait: the grown cluster's shape decides what fits, not its totals.
    fits_now = placeable_workers(num_cpus, num_gpus, memory_bytes=memory_bytes, cpu_only=cpu_only)
    fit = fit if fits_now is None else min(fit, fits_now)
    return max(1, min(workers, fit))
