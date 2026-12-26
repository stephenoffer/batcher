"""How many workers a cluster can actually *place*, as opposed to afford.

Fan-out sizing reads the cluster as totals — `floor(total_cpus / num_cpus)`. On a homogeneous
cluster that is the same number a per-node count would give, which is why the difference went
unnoticed. On a heterogeneous one it is not: four 8-core nodes total 32 cores, so the sum says
two `num_cpus=16` workers fit, while every individual node is too small to host even one. The
grant is uniform and placement is per node, so the sum is an upper bound that no arrangement
of nodes can reach.

That gap is not a rounding error. Ray schedules the fleet as a gang, so a fan-out sized above
what any node can host leaves the placement group permanently unsatisfiable — the job hangs
rather than failing, which is the failure mode `clamp_workers` exists to prevent.

Related: `dist.executor._cluster_fill_workers` slices nodes the same way when *choosing* a
fan-out. This module answers the complementary question — whether a fan-out already chosen can
be placed — and the two must keep using the same `floor(node_cores / num_cpus)` rule.

`describe_pending_demand` is that same question asked about a request Ray has *already*
refused to place, and phrased for a person: a task waiting on a busy cluster finishes
eventually, a task asking for more CPUs than any node has never runs, and `ray.wait` cannot
tell the two apart, so without this every stalled barrier would report the same "go run
`ray status`" whichever it was.
"""

from __future__ import annotations

from dataclasses import dataclass

from batcher._internal.logging import get_logger, note_suppressed
from batcher.config import active_config

from .scaling import worker_node_memory_bytes

__all__ = [
    "SPILL_HEADROOM",
    "Demand",
    "describe_pending_demand",
    "fleet_task_headroom",
    "fleet_worker_cpus",
    "free_cpus_by_node",
    "placeable_memory_grant",
    "placeable_workers",
    "preferred_fleet_zone",
    "slot_actor_options",
    "spill_budget",
    "warn_once_if_allocation_is_wider_than_ray",
    "workers_per_node",
]


def free_cpus_by_node() -> dict[str, float] | None:
    """Cores each node has *unreserved* right now, or `None` when Ray will not say.

    `node_classes` reports nameplate capacity, which is the right figure for classifying a
    node and the wrong one for deciding what can be *placed* on it. A fleet reserves one
    worker per node holding that node's cores, so a single core held by anything else — a
    co-tenant job, another pipeline, a placement group the last query has not finished
    releasing — makes that whole bundle unplaceable. The gang then pends until the placement
    timeout and the query fails with `no distributed worker became available`, on a cluster
    that is almost entirely idle.

    Measured on this four-node fleet with one core busy per node: `4 bundles x 8 CPU` is
    unsatisfiable while `28 bundles x 1 CPU` places immediately, and every distributed query
    failed after three sixty-second waits until the grant was sized from these numbers
    instead of the nameplate.

    Snapshot-aware: inside a `scaling.topology_scope()` this is the figure read once for the
    whole scheduling phase. Without that it was the hole in the snapshot — `node_classes`
    reads it on every call, and the placement phase calls `node_classes` from five places, so
    a scope that had carefully collapsed its `ray.nodes()` reads still paid five GCS round
    trips for the free-CPU half of the same question.

    Returns:
        Node id -> free CPU count, or `None` when the per-node figures cannot be read. `None`
        means "assume nameplate", which is the behaviour every caller had before.
    """
    from batcher.dist.executors.ray_runtime.scaling import _TOPOLOGY

    snap = _TOPOLOGY.get()
    if snap is not None:
        return snap.free_cpus
    return _live_free_cpus_by_node()


def _live_free_cpus_by_node() -> dict[str, float] | None:
    """The unsnapshotted read behind `free_cpus_by_node`, and what fills the snapshot.

    Windowed by `scaling._LIVE_TTL_S` like the node list, and for the same measurement: this
    was seven `available_resources_per_node` round trips per distributed query, each O(nodes)
    in GCS work and deserialization, all asking the same question within a few milliseconds.
    See that constant for why the window is 50 ms and why that is safe.
    """
    import time

    from batcher.dist.executors.ray_runtime import scaling

    cached = scaling._free_cpus_cache
    now = time.monotonic()
    if cached is not None and now < cached[0]:
        return cached[1]
    try:
        from ray._private.state import available_resources_per_node

        free: dict[str, float] | None = {
            node_id: float(res.get("CPU", 0.0))
            for node_id, res in available_resources_per_node().items()
        }
    except Exception as exc:
        # A private Ray API, so a version that moves it must degrade rather than fail: the
        # caller falls back to nameplate sizing.
        note_suppressed("dist", "read per-node free CPU", exc)
        free = None
    scaling._free_cpus_cache = (now + scaling._LIVE_TTL_S, free)
    return free


def placeable_workers(
    num_cpus: float,
    num_gpus: float = 0.0,
    *,
    memory_bytes: int = 0,
    cpu_only: bool = False,
) -> int | None:
    """Workers that fit when each is placed on a single node, or `None` if unknown.

    Sums each node's own capacity rather than dividing the cluster's total, so a node too
    small to host one worker contributes zero instead of a fraction of one.

    The count must be taken over the nodes the fleet may actually land on, and against
    every resource its bundle reserves. Ignoring either produces the same failure — a
    fan-out above what any arrangement of nodes can host, which leaves the gang-scheduling
    placement group permanently unsatisfiable and hangs the job:

    * `cpu_only` mirrors the node-class restriction (`scaling.node_class_selector`). When a
      relational fleet is held off accelerator nodes, those nodes' cores cannot host it, so
      counting them overstates capacity by exactly the GPU half of a mixed cluster.
    * `memory_bytes` is reserved by the bundle (`scheduling._bundle`), so a node with spare
      cores but no spare RAM hosts zero workers however many cores it has. On the memory
      -heavy shuffles this grant exists for, RAM binds well before cores do.

    Args:
        num_cpus: CPU shares each worker requests. Values at or below zero report unknown.
        num_gpus: GPUs each worker requests; `0` for a CPU-only fleet, which then bounds by
            cores alone.
        memory_bytes: Heap bytes each worker's bundle reserves; `0` skips the memory bound
            (the caller had no memory grant to place).
        cpu_only: Count only non-accelerator nodes, matching a fleet restricted to them.

    Returns:
        The number of placeable workers, or `None` when the topology is unreadable — the
        caller then keeps its total-based estimate rather than clamping on a guess.
    """
    if num_cpus <= 0:
        return None
    try:
        from batcher._internal.accelerators import is_accelerator_node
        from batcher.dist.executors.ray_runtime.scaling import node_class_census

        nodes = node_class_census()
    except Exception:
        return None
    if not nodes:
        return None
    if cpu_only:
        nodes = [n for n in nodes if not is_accelerator_node(n)]
        if not nodes:
            # The restriction is only ever applied when CPU-only nodes can host the fleet
            # (`cpu_only_can_host`), so an empty list here means the topology changed under
            # us. Report unknown rather than zero: zero would clamp the fan-out to one.
            return None
    demand = Demand(num_cpus=num_cpus, num_gpus=num_gpus, memory_bytes=memory_bytes)
    # Nameplate, because this answers what the cluster can host rather than what is free
    # right now — the fan-out is sized before the fleet is placed, and a co-tenant that
    # finishes in the meantime must not have shrunk it.
    return sum(workers_per_node(node, demand, nameplate=True) * node["count"] for node in nodes)


def placeable_memory_grant(
    workers: int, num_cpus: float, memory_bytes: int, *, cpu_only: bool = False
) -> int:
    """The per-worker memory grant, lowered just enough that `workers` workers still place.

    A memory grant is the worker's share of an *estimated* peak, so it grows as the fan-out
    shrinks: halving the workers doubles each one's share. Clamping the fan-out to a grant
    no node can host therefore never converges, and it collapsed whole queries onto one
    worker: on a cold run (no learned peak) TPC-H q1 at SF1000 asked 98 GB a worker of 64 GB
    nodes, `clamp_workers` placed one, and the scan took 68 s on one node where eight took 9.
    A share no node can hold is what spilling exists for, so the grant is capped at what
    the nodes hold and the fan-out stays. Unchanged when it already places, when cores rather
    than memory are what bind, or when the topology is unreadable.

    Args:
        workers: The fan-out to keep placeable.
        num_cpus: CPU shares each worker requests.
        memory_bytes: The grant as estimated.
        cpu_only: Count only non-accelerator nodes, as `placeable_workers` does.

    Returns:
        The largest grant at or below `memory_bytes` that places `workers` workers, or
        `memory_bytes` itself.
    """
    if memory_bytes <= 0 or workers <= 0:
        return memory_bytes
    fits = placeable_workers(num_cpus, memory_bytes=memory_bytes, cpu_only=cpu_only)
    if fits is None or fits >= workers:
        return memory_bytes
    by_cores = placeable_workers(num_cpus, memory_bytes=0, cpu_only=cpu_only)
    if by_cores is None or by_cores < workers:
        return memory_bytes  # cores bind: lowering the grant would not place them
    lo, hi = 0, memory_bytes  # `lo` always places, `hi` never does
    while hi - lo > (1 << 20):
        mid = (lo + hi) // 2
        placed = placeable_workers(num_cpus, memory_bytes=mid, cpu_only=cpu_only)
        lo, hi = (mid, hi) if placed is not None and placed >= workers else (lo, mid)
    return lo


@dataclass(frozen=True, slots=True)
class Demand:
    """What one pending task or placement-group bundle is asking for.

    Mirrors the fields `scheduling._bundle` reserves, so a diagnosis is made against the ask
    Ray was actually given rather than an approximation of it.

    * `num_cpus` — CPU shares one task/bundle requests.
    * `num_gpus` — GPUs one task/bundle requests; `0.0` for the CPU relational path.
    * `memory_bytes` — heap bytes reserved per task/bundle; `0` when nothing was granted.
    * `resources` — custom Ray resources (`TPU`, `neuron_cores`, an operator's own name).
    * `count` — how many are outstanding, for the message only.
    """

    num_cpus: float = 1.0
    num_gpus: float = 0.0
    memory_bytes: int = 0
    resources: tuple[tuple[str, float], ...] = ()
    count: int = 1

    @classmethod
    def from_envelope(cls, env, count: int | None = None) -> Demand:
        """The demand a `SchedulingEnvelope`'s per-task grant places on one node.

        Args:
            env: The `SchedulingEnvelope` in force, or `None` for Ray's implicit one CPU.
            count: Outstanding tasks; defaults to the envelope's fan-out.

        Returns:
            The `Demand` for one of that envelope's tasks.
        """
        if env is None:
            return cls(count=max(1, count or 1))
        return cls(
            num_cpus=float(env.num_cpus),
            num_gpus=float(env.num_gpus),
            memory_bytes=int(env.memory_bytes),
            resources=tuple(env.resources),
            count=max(1, count if count is not None else env.n_tasks),
        )


def _node_shortfall(node: dict, demand: Demand) -> str | None:
    """The resource `node`'s **nameplate** cannot cover for one `demand`, or `None` if it fits.

    Nameplate, not free: this answers "can this ever be placed", and a busy node is a
    scheduling delay rather than an impossibility. `placeable_workers` asks the
    complementary question against what is free right now.

    Returns the *binding* resource rather than a bare bool because that is the whole
    actionable content of the answer. Told only that a node cannot host the task, a reader
    compares the numbers they can see — cores against cores — and concludes the engine is
    wrong when the constraint was RAM.
    """
    if float(node.get("cpus", 0.0)) < demand.num_cpus:
        return f"CPU ({float(node.get('cpus', 0.0)):g} available, {demand.num_cpus:g} needed)"
    if demand.num_gpus > 0 and float(node.get("gpus", 0.0)) < demand.num_gpus:
        return f"GPU ({float(node.get('gpus', 0.0)):g} available, {demand.num_gpus:g} needed)"
    node_memory = float(node.get("memory", 0.0))
    # A node advertising no `memory` resource is not a node with no memory — Ray simply is
    # not tracking it — so an unreported figure cannot rule the node out. Same reading
    # `placeable_workers` takes, and for the same reason.
    if demand.memory_bytes > 0 and 0 < node_memory < demand.memory_bytes:
        return (
            f"memory ({node_memory / 1e9:.1f} GB available, "
            f"{demand.memory_bytes / 1e9:.1f} GB needed)"
        )
    return None


def _missing_custom_resources(demand: Demand) -> list[str]:
    """Custom resources the cluster advertises less of than one task needs.

    Checked against the cluster *total* rather than per node, because `node_classes`
    deliberately does not carry them — it classifies nodes, and an operator's own resource
    names are unbounded. That is the weaker test (it cannot see units spread thin across
    nodes), which is the right way to be wrong: it claims an impossibility only when the
    resource is genuinely absent.
    """
    if not demand.resources:
        return []
    try:
        import ray

        totals = dict(ray.cluster_resources())
    except Exception as exc:
        note_suppressed("dist", "read cluster resources for the demand diagnosis", exc)
        return []
    return [name for name, amount in demand.resources if totals.get(name, 0.0) < amount]


def _ask(demand: Demand) -> str:
    """The demand as a resource phrase a reader can match against `ray status`."""
    parts = [f"{demand.num_cpus:g} CPU"]
    if demand.num_gpus > 0:
        parts.append(f"{demand.num_gpus:g} GPU")
    if demand.memory_bytes > 0:
        parts.append(f"{demand.memory_bytes / 1e9:.1f} GB")
    parts.extend(f"{amount:g} {name}" for name, amount in demand.resources)
    return ", ".join(parts)


def describe_pending_demand(demand: Demand) -> str | None:
    """One sentence naming why `demand` has not been placed, or `None` if nothing is wrong.

    Three outcomes, in the order a reader needs them:

    * **Unsatisfiable** — no node in the cluster is large enough to host one of these, so
      waiting cannot help. Names what was asked and what the widest node holds, because the
      fix is always to change one of the two.
    * **Short** — the nodes that could host it do not have enough free capacity for what is
      outstanding. Reported as the three numbers rather than as a verdict, because the same
      shape means different things to the two callers: a gang needs every bundle at once, so
      it is why the group will not form, while a barrier's tasks queue happily and it is
      merely why nothing has started. Both callers ask only after a stall, and at that point
      the numbers are what a reader needs either way.
    * **`None`** — there is room for what is outstanding and the topology has no complaint.
      The wait is a slow task, not a scheduling problem, and manufacturing a diagnosis for it
      would train readers to skip the ones that mean something.

    Args:
        demand: The per-task or per-bundle ask that is pending.

    Returns:
        The diagnosis, or `None` when the topology reports nothing actionable.
    """
    from batcher.dist.executors.ray_runtime.scaling import node_class_census

    try:
        nodes = node_class_census()
    except Exception as exc:  # a diagnosis never fails its caller
        note_suppressed("dist", "read node classes for the demand diagnosis", exc)
        return None
    if not nodes:
        return None

    missing = _missing_custom_resources(demand)
    if missing:
        return (
            f"no node advertises {', '.join(missing)}: this stage asks for {_ask(demand)} per "
            f"task and the cluster has none of that resource, so waiting cannot schedule it"
        )

    shortfalls = {id(n): _node_shortfall(n, demand) for n in nodes}
    hosts = [n for n in nodes if shortfalls[id(n)] is None]
    if not hosts:
        # Report against the widest node rather than an arbitrary one: it is the node a
        # reader would compare the ask to, and the one whose shape has to change.
        widest = max(nodes, key=lambda n: float(n.get("cpus", 0.0)))
        total = sum(n["count"] for n in nodes)
        return (
            f"no node can host one task: this stage asks for {_ask(demand)} per task and the "
            f"widest of {total} node(s) is short on {shortfalls[id(widest)]}, so waiting "
            f"cannot schedule it"
        )

    free = sum(float(n.get("free_cpus", n.get("cpus", 0.0))) for n in hosts)
    if free < demand.num_cpus * demand.count:
        return (
            f"the cluster is short of free capacity: {demand.count} outstanding at "
            f"{_ask(demand)} each, and {len(hosts)} candidate node(s) have {free:g} CPU free "
            f"between them — another job, or an earlier stage's placement group, is holding "
            f"the rest"
        )
    return None


def preferred_fleet_zone(workers: int, demand: Demand) -> dict[str, str]:
    """A one-zone label selector for a shuffle fleet, or `{}` to place it anywhere.

    A shuffle moves nearly all of its bytes worker to worker, and on every cloud those bytes
    are billed and delayed differently depending on whether the two workers sit in the same
    availability zone. AWS charges $0.01/GB in *each* direction across zones and adds a
    round-trip; a fleet spread evenly over three zones sends roughly two thirds of its
    shuffle across that boundary. Nothing about the query requires it: the bundles are
    interchangeable, so a fleet that fits inside one zone can simply be placed inside one.

    The zone chosen is the one with the most free capacity among those that can host the
    *whole* fleet, so pinning never trades a cost saving for a placement that will not form.
    Everything else returns `{}` and the fleet is placed exactly as it was before:

    * a cluster in one zone, or one whose nodes carry no zone label — nothing to choose;
    * a fleet no single zone can host — spreading it is the only arrangement available;
    * an unreadable topology — a cost optimization must not act on a guess.

    Placement-only, so the result is identical either way. And it is applied to the bundles
    rather than to the tasks, which is what keeps the failure mode benign: a group that does
    not form within the timeout is abandoned and the stage falls back to default scheduling,
    where a zone pin on the tasks themselves would instead leave them pending forever.

    Args:
        workers: Bundles being reserved.
        demand: What one bundle asks for.

    Returns:
        `{label_key: zone}` to pin the fleet, or `{}` to leave placement unconstrained.
    """
    from batcher.dist.executors.ray_runtime.scaling import node_class_census

    try:
        nodes = node_class_census()
    except Exception as exc:  # a cost hint never fails a placement
        note_suppressed("dist", "read node classes for zone-aware placement", exc)
        return {}
    zoned = [n for n in nodes if n.get("zone")]
    if sum(n["count"] for n in zoned) < 2 or len({n["zone"] for n in zoned}) < 2:
        return {}
    best: tuple[float, str, str] | None = None
    for zone in {n["zone"] for n in zoned}:
        members = [n for n in zoned if n["zone"] == zone]
        fits = sum(workers_per_node(n, demand) * n["count"] for n in members)
        if fits < workers:
            continue
        free = sum(float(n.get("free_cpus", n.get("cpus", 0.0))) * n["count"] for n in members)
        key = members[0].get("zone_label") or ""
        if key and (best is None or free > best[0]):
            best = (free, key, zone)
    return {best[1]: best[2]} if best is not None else {}


def workers_per_node(node: dict, demand: Demand, *, nameplate: bool = False) -> int:
    """How many workers of `demand` one node can host — the single per-node placement rule.

    Every question this module answers reduces to it: how wide a fan-out the cluster can
    place, which zone can hold a fleet, and whether the widest node can host one task at all.
    Stated three times it drifted three ways, and a per-node rule that disagrees with itself
    produces a fan-out no arrangement of nodes can satisfy — which hangs the job rather than
    failing it.

    Args:
        node: One `scaling.node_classes` record.
        demand: What one worker asks for.
        nameplate: Size against the node's full capacity rather than what is unreserved now.
            True when sizing a fan-out, which happens before the fleet is placed and must not
            shrink because a co-tenant was momentarily busy. False when deciding where a
            reservation can actually form.

    Returns:
        The worker count, never negative.
    """
    cpus = float(node.get("cpus", 0.0))
    if not nameplate:
        cpus = float(node.get("free_cpus", cpus))
    fits = int(cpus // max(demand.num_cpus, 1e-9))
    if demand.num_gpus > 0:
        fits = min(fits, int(float(node.get("gpus", 0.0)) // demand.num_gpus))
    node_memory = float(node.get("memory", 0.0))
    # Only bound by memory where the node actually reports it. A node advertising no `memory`
    # resource is not a node with no memory — Ray simply is not tracking it — and reading the
    # absent value as zero would place zero workers everywhere and collapse the fan-out to one.
    if demand.memory_bytes > 0 and node_memory > 0:
        fits = min(fits, int(node_memory // demand.memory_bytes))
    return max(0, fits)


# Set once the allocation-width notice has been given. The shape of a job does not change
# under it, and repeating the notice per query trains the reader to skip it.
_ALLOCATION_WARNED = False


def warn_once_if_allocation_is_wider_than_ray() -> None:
    """Say so, once, when a batch allocation spans more nodes than Ray is using.

    The silent failure this exists for: `srun -N 4 python job.py` — or the PBS and LSF
    equivalents — gives the job four nodes, and a bare `ray.init()` starts a *local*
    single-node Ray on whichever one the script happens to be on. The job runs, returns the
    right answer, and uses a quarter of the hardware it was billed for — with nothing anywhere
    to say so, because from Batcher's side
    a one-node cluster is a perfectly ordinary cluster.

    Batcher cannot fix it from here: bringing up Ray across a batch allocation is the
    launcher's job (`ray start` on each node, then `RAY_ADDRESS`). So this reports rather
    than acts, and reports only where the two figures actually disagree — a single-node
    allocation, an unscheduled process, and a Ray cluster that already spans the allocation
    all say nothing.
    """
    global _ALLOCATION_WARNED
    if _ALLOCATION_WARNED:
        return
    from batcher._internal.site import scheduler_job

    job = scheduler_job()
    if not job.multi_node:
        return
    try:
        import ray

        if not ray.is_initialized():
            return
        ray_nodes = len([n for n in ray.nodes() if n.get("Alive", True)])
    except Exception as exc:
        note_suppressed("dist", "compare the Ray cluster against the allocation", exc)
        return
    if ray_nodes >= job.node_count:
        return
    _ALLOCATION_WARNED = True
    get_logger("dist").warning(
        "this %s job holds %d nodes but Ray sees %d: the run will use one node's worth of "
        "the allocation. Start Ray across the allocation (`ray start --head` on one node, "
        "`ray start --address` on the rest) and point %s at it.",
        job.kind,
        job.node_count,
        ray_nodes,
        "RAY_ADDRESS",
    )


#: Fraction of a fleet worker's grant left unclaimed inside its placement-group bundle.
#:
#: A fleet bundle reserves a whole node's cores, and the fleet spans every node, so a fleet
#: holds **100% of the cluster's schedulable CPU**. Anything the same query then runs as
#: plain Ray tasks is submitted outside that reservation and can never be placed: measured on
#: a 4x96 cluster as `{'CPU': 0.125}: 1+ pending` against `384.0/384.0`, forever, from a
#: three-table join whose final stage scans the intermediate the fleet is holding.
#:
#: `yield_session_fleet` answers that by handing the fleet back — but it cannot when an
#: intermediate is *published* on the actors, which is exactly the staged-query case. So the
#: bundle keeps a sliver the actor does not claim, and a stage that cannot be placed anywhere
#: else runs there (`fleet_task_options`), co-located with the buckets it is fetching.
#:
#: **This is the second half of `dist.executor._headroom_grant`, not a duplicate of it.** That
#: one thins the *auto* fan-out's grant so each node keeps a core free **outside** the group,
#: and it is the right answer where it applies. It cannot apply here: an explicit
#: `num_workers=N` skips `_cluster_fill_workers` entirely and sizes the grant from
#: `_even_cpu_share`, which tiles the node exactly — the bundles in the reproduction above read
#: `{'CPU': 96.0}` on 96-core nodes, so the thinning never ran. Every benchmark and integration
#: test in this repo pins `num_workers`, so that is not a corner. Reserving inside the bundle
#: instead is reachable from every path and puts the tasks on the data's own nodes.
#:
#: An eighth, capped at one core: 1.0 of 96 is a percent of the fleet's nominal grant and
#: buys a hard bound on a hang. It costs the actor nothing measurable — Ray's CPU figure is a
#: *reservation*, and the worker's real width comes from the `EngineConfig` it is granted,
#: not from this number.
_FLEET_TASK_HEADROOM_MAX = 1.0
_FLEET_TASK_HEADROOM_SHARE = 8.0


def fleet_task_headroom(num_cpus: float) -> float:
    """CPU left unclaimed in each fleet bundle so the query's own task stages can run.

    One-core workers leave an eighth too, which is what the smallest task asks for: four of
    them hold a four-core machine whole, and a staged query's scan of what they had published
    waited there forever. A smaller grant leaves nothing a task could use.

    Args:
        num_cpus: The per-worker CPU grant the bundle reserves.

    Returns:
        The CPU to leave unclaimed.
    """
    if num_cpus < 1.0:
        return 0.0
    return min(_FLEET_TASK_HEADROOM_MAX, num_cpus / _FLEET_TASK_HEADROOM_SHARE)


def slot_actor_options(base: dict, env, index: int, in_group: bool) -> dict:
    """`base`, with worker `index`'s own CPU grant when the fleet's nodes are unequal.

    The fleet-uniform options are still resolved once — the node-class selector reads the live
    topology, and it is the same answer for every worker. Only the grant varies, and only on a
    fleet that has per-worker grants to vary it by, so a homogeneous fleet returns `base`
    itself and allocates nothing.

    The in-bundle headroom is re-applied per slot rather than carried over from the uniform
    figure: it is a fraction of the grant (`fleet_task_headroom`), so a 24-core worker and a
    4-core one leave different slivers, and taking the small one's would let the fat actor
    claim its whole bundle.

    **With no placement group the per-worker grant is dropped entirely**, and that is the
    point of `in_group` rather than a detail of it. A per-node grant describes the machine its
    bundle pins it to; with no bundle there is no such machine, and the figure becomes a bare
    demand for 24 cores that Ray's default scheduler has to satisfy somewhere. Measured on the
    27-node fleet: when the group timed out, every one of the sixteen large actors stayed
    `PENDING_CREATION` and the fleet came up at half width after a two-minute wait, while the
    uniform fleet the same fallback produces — small, interchangeable actors — placed
    immediately. The uniform grant is the only figure that is still true once the pinning
    is gone.

    Args:
        base: The fleet-uniform actor options.
        env: The active `SchedulingEnvelope`, or `None`.
        index: The worker's position in the fleet.
        in_group: Whether the fleet holds a placement group. `False` drops the per-worker
            grant, because nothing then pins the worker to the node it was sized for.

    Returns:
        `base` unchanged for a uniform fleet or a group-less one, else a copy carrying this
        worker's grant.
    """
    if env is None or not env.worker_cpus or not in_group:
        return base
    grant = env.slot_cpus(index)
    return {**base, "num_cpus": grant - fleet_task_headroom(grant)}


def fleet_worker_cpus(workers: int) -> list[float] | None:
    """Per-worker core grants for the fleet about to be given `workers` groups of work.

    The assignment side of `plan.resource.fleet_plan`. A split assignment that balances by row
    count alone is right only when every worker computes at the same rate; on a fleet of
    unequal machines it paces the whole stage by the smallest one, because the 4-core worker
    and the 24-core worker are handed the same number of rows.

    Returns `None` — "weigh every worker equally", which is what every caller did before this
    existed — for a uniform fleet, for no ambient envelope, and whenever the group count does
    not match the fleet's width. That last case is the over-partitioned read (`max_partitions`),
    where groups are dealt to workers dynamically rather than one apiece, so a positional
    capacity list would be attributing a grant to the wrong worker.

    Args:
        workers: How many groups the assignment will produce.

    Returns:
        One core grant per worker, or `None` to weigh them equally.
    """
    from batcher.dist.executors.ray_runtime.scheduling import current_envelope

    try:
        env = current_envelope()
    except Exception as exc:  # a sizing hint never fails an assignment
        note_suppressed("dist", "read the fleet's per-worker grants", exc)
        return None
    if env is None or len(env.worker_cpus) != workers:
        return None
    return list(env.worker_cpus)


#: How much of an estimate a worker may exceed before it starts spilling.
#:
#: `SchedulingEnvelope.memory_bytes` is doing two jobs. It is Ray's `memory=` **reservation**,
#: where it must be the honest expected footprint or the scheduler over-packs the node; and it
#: is the engine's **spill threshold**, where being the honest expected footprint means any
#: under-estimate spills. Those want different numbers, and using one for both makes a
#: too-low estimate cost a disk round trip rather than a little over-packing.
#:
#: A too-low estimate is the ordinary case, not the exception: the grant is
#: `learned_plan_peak // n_tasks`, a *point* estimate from a cardinality model, and a join's
#: build side is exactly what such a model gets wrong. Measured on TPC-H sf1
#: `lineitem ⋈ orders` grouped by `o_orderpriority`, distributed on one node: Kyber sized the
#: peak at **31 MB**, the worker spilled its way through the join, and the query took
#: **19.9 s**. The identical run with the spill threshold lifted took **11.5 s** — 1.73x, for
#: memory that was there the whole time (the box has 184 GiB).
#:
#: The factor is where that query's curve flattens, not a round number. Sweeping the
#: per-worker budget on it, best of two each:
#:
#: | budget | 31 MiB | 125 MiB | **512 MiB** | 2 GiB | 8 GiB | 32 GiB |
#: |---|---:|---:|---:|---:|---:|---:|
#: | wall | 23.6 s | 19.3 s | **11.2 s** | 11.7 s | 11.6 s | 12.6 s |
#:
#: 512 MiB is 16x the estimate and is the whole of the win; past it the curve is flat and the
#: 32 GiB point is *slower*, which is why this is a bounded multiple rather than "give the
#: worker the node".
#:
#: Only the *threshold* is lifted. The reservation Ray packs against is untouched, so
#: placement still reflects what the task is expected to need, and the ceiling below keeps
#: the headroom inside one task's share of one node — so a worker still spills rather than
#: taking the node down, which is the invariant this number exists to serve.
SPILL_HEADROOM = 16.0


def spill_budget(granted: int, n_tasks: int, num_cpus: float = 1.0) -> int:
    """The engine's spill threshold for a worker granted `granted` bytes.

    `SPILL_HEADROOM` times the grant for each call a fleet actor runs at once, capped at the
    worker's share of its node (`_node_share`). The actor divides its threshold by that many
    calls, so headroom for the worker as a whole was divided away again: four workers of four
    calls each left every reduce exactly the estimate, and a join of 200M rows staged all of its
    660 MB buckets to disk on nodes with 64 GB. A budget that cannot be bounded (no node or
    cgroup reading, a test stub) keeps the grant unchanged rather than guessing.
    """
    from .scheduling import FLEET_CONCURRENCY  # which imports this module

    try:
        share = _node_share(n_tasks, num_cpus)
    except Exception as exc:  # a probe that cannot read the hosts
        note_suppressed("dist", "read a worker's share of its node's memory", exc)
        return granted
    if share <= 0:
        return granted
    return max(granted, min(int(granted * SPILL_HEADROOM * FLEET_CONCURRENCY), share))


def _node_share(n_tasks: int, num_cpus: float) -> int:
    """The usable memory of the smallest worker node, over the tasks one node may host.

    Read from the workers, and not from the driver this runs on: its free memory over the
    cluster-wide fan-out shrank as the fleet grew, whatever the workers had. That is still the
    answer when the cluster advertises no memory, being the safe direction for a ceiling.
    """
    usable = active_config().memory.soft_limit
    node = worker_node_memory_bytes()
    if node > 0:
        from batcher.dist.executor import _max_workers_per_node

        return int(node * usable) // max(1, min(n_tasks, _max_workers_per_node(n_tasks, num_cpus)))
    from batcher.carbonite.memory.probe import available_bytes

    return int(int(available_bytes() or 0) * usable) // max(1, n_tasks)
