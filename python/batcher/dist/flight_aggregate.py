"""Distributed aggregation over an Arrow Flight shuffle (object store bypassed).

The disk-shuffle path (`executor._distributed_aggregate`) routes partial state
through Arrow-IPC files. This path instead runs long-lived Ray actors that each
host a node-local Flight server: mappers PUBLISH their hash-partitioned partials
on their own server and only advertise their `addr`; reducers FETCH their bucket
from every mapper over credit-bounded Flight streaming. Only addresses + tickets
(and the small finalized results) ever transit Ray — no `RecordBatch` becomes a
Ray object, and the heavy shuffle never touches the object store. This is the
true multi-node data plane the architecture calls for; it runs cross-process on
one host (Ray local mode) exactly as it would cross-node.

The map side takes one sub-plan per *branch* (`shuffle_branches`), as the disk path does: an
aggregate over a `UNION ALL` maps every branch into this one shuffle, so each map partition
carries its own sub-plan (`_map_stage`).
"""

from __future__ import annotations

import contextlib
import json

import pyarrow as pa

from batcher._internal.logging import note_suppressed
from batcher.carbonite import ResourceManager
from batcher.carbonite.resilience import SourcePlacement
from batcher.dist.adaptive_sizing import aggregate_reducer_count, record_aggregate_cardinality
from batcher.dist.executor import (
    _apply_above,
    _empty_agg_table,
    _ensure_ray,
    _relabel_single_source,
)
from batcher.dist.executors.partition_io import consumer_pushdown, partition_descriptors
from batcher.dist.executors.plan_analysis import aggregate_branches
from batcher.dist.executors.ray_runtime import (
    bucket_host,
    engine_config_json,
    gather_in_windows,
    kill_workers,
    map_barrier,
    map_partitions,
    release_placement,
    shuffle_partitions,
)
from batcher.dist.fleet.eviction import evict_stages
from batcher.dist.fleet.plan_id import next_result_stage, next_stage_base
from batcher.dist.flight_worker import _ticket, current_plan_id
from batcher.dist.reduction import chunks, fold_width
from batcher.dist.shuffle_replication import (
    placement_probe,
    replicate_interior_outputs,
    replicate_shuffle_output,
    retire_replicas,
)
from batcher.io.source import Source
from batcher.plan.ir_specs import agg_spec_json
from batcher.plan.logical import Aggregate, LogicalPlan

__all__ = ["execute_aggregate_flight"]

#: Ticket stages one aggregate reserves: its map buckets plus room for the combiner tree's
#: interior levels. The tree halves (fan_in-ways) its frontier each round, so 16 levels covers
#: `fan_in ** 16` leaves — far past any real fleet — while costing nothing but stage numbers.
_TREE_STAGE_BLOCK = 17


def _shuffle_credits(requested: int = 0) -> int:
    """The credit window Carbonite grants for this shuffle's reducer<-mapper channels.

    One credit = one in-flight `RecordBatch`, so the window bounds each channel's
    buffered memory. Decided once on the driver (control plane) and shipped to the
    actors as a plain int — no per-row work crosses Ray.

    When the execution carries a `SchedulingEnvelope`, its `credits` field is the
    window Carbonite already granted from the operator's measured/estimated
    `c_max_credits` — so the shuffle starts metadata-driven instead of from a blind
    default. Otherwise fall back to a fresh grant of `requested`.
    """
    from batcher.dist.executors.ray_runtime import current_envelope

    env = current_envelope()
    if env is not None and env.credits > 0:
        return env.credits
    return ResourceManager().grant_credits(requested)


def _shuffle_fan_in() -> int:
    """Carbonite's bound on how many upstreams a shuffle node fans in.

    A reduce over more than this many partials becomes a tree of combiner stages so
    no node ever reads from more than `shuffle_fan_in` upstreams at once. A floor of
    2 (a binary tree) is enforced here so a misconfigured value can't make the tree
    degenerate or fail to converge — it is a hard minimum, not a separate knob.
    """
    from batcher.config import active_config

    return max(2, active_config().flow_control.shuffle_fan_in)


def execute_aggregate_flight(
    above: list[LogicalPlan],
    agg: Aggregate,
    sources: list[Source],
    workers: int,
    _fault_inject: set[int] | None = None,
    *,
    materialize: bool = True,
    _fault_inject_map: set[int] | None = None,
    hub=None,
    metrics_out=None,
):
    """Distributed aggregation over a Flight shuffle, resilient to worker loss.

    A lost worker's shuffle output is recomputed from its source partition (still on
    disk) on a surviving worker and the reducers retry — Spark-style lineage recovery.
    Worker loss is survived in *both* phases: `map_barrier` relocates a source whose
    worker dies while mapping, `ShuffleRecovery` one whose worker dies before the reduce
    fetches it. `_fault_inject` / `_fault_inject_map` are test-only hooks: the worker ids
    to kill after / before the map barrier.

    `materialize=False` (with no post-aggregate operators, on the flat-reduce path)
    keeps the result on the worker actors and returns a `FlightMaterializedSource`:
    each reducer publishes its finalized bucket on its own Flight server and the
    driver gets only `(addr, ticket, rows)` handles, so the next adaptive stage fetches
    the intermediate shared-nothing instead of collecting it through the driver. The
    actors stay alive (the source owns them) until its `cleanup()`. The wide
    tree-reduce path still collects (returns a table); the caller handles either.
    """
    import ray

    from batcher.dist.executors.ray_runtime.metering import drain_worker_metrics
    from batcher.dist.fleet import acquire_fleet, borrows_session_fleet, release_session_lease

    _ensure_ray(workers)

    gk, aj = agg_spec_json(agg)
    branches = aggregate_branches(agg)  # refuse a bad shape before taking a fleet
    n_keys = len(agg.group_keys)

    # Carbonite grants the credit window once on the driver and the locality-aware
    # ShuffleSession on each actor uses it (and skips the network for same-process
    # buckets); both are decided here in the control plane. Only consulted when this
    # call spawns its own fleet — a borrowed fleet carries the grant it was spawned with.
    credits = _shuffle_credits()
    cfg_json = engine_config_json()  # driver config → shipped to worker actors

    # Borrow the query-lifetime fleet if the adaptive loop installed one (pins the
    # worker count to the fleet's, so every stage shuffles over the same actors);
    # otherwise spawn one we tear down. `owns` gates teardown.
    # Which of `acquire_fleet`'s three branches ran, decided **here** rather than re-derived at
    # teardown. `owns` distinguishes a self-spawned fleet, but not the two borrowed ones — and
    # they need opposite teardowns: borrowing the *session* fleet takes a lease that must be
    # handed back, borrowing the adaptive loop's *query* fleet takes none. `current_fleet()`
    # tells them apart only before the acquire; asking again afterwards is how a lease meant
    # for one path gets released on the other.
    borrows_session = borrows_session_fleet()
    actors, pg, fleet_addrs, workers, owns = acquire_fleet(workers, credits, cfg_json)
    # `workers` is the floor: a bucket is reduced by one worker, so fewer buckets than
    # workers idles the rest for the whole reduce phase (see `aggregate_reducer_count`).
    n_reducers = (
        1
        if n_keys == 0
        else aggregate_reducer_count(agg, shuffle_partitions(workers), workers, sources)
    )

    keep_actors = failed = False  # a FlightMaterializedSource owns them / the stage raised
    try:
        map_irs, partitions = _map_stage(agg, branches, sources, workers, fleet_addrs)
        n_sources = len(partitions)
        # Filled in by the barrier: with the assignment dynamic, which sources a worker's
        # death loses is no longer "the one with its id".
        placement = SourcePlacement(workers)

        if _fault_inject_map:  # test hook: kill before the barrier, so nothing publishes
            kill_workers(actors, _fault_inject_map)

        # MAP barrier: every mapper publishes ALL its buckets on its own Flight server,
        # under worker-loss recovery. A spot preemption *here* — the map phase reads the
        # source from object storage and is usually the longest part of the query — would
        # fail the whole query on a bare `ray.get`; instead the lost worker's source is
        # republished on a survivor under the same `src`, so the reducers' tickets still
        # resolve, and `dead` keeps the reduce off a worker that is gone.
        # Ticket stages for THIS aggregate: one for its map buckets, plus one per level the
        # combiner tree may add. Every aggregate published under the fixed stage 0, so a query
        # with two of them (a decorrelated subquery beside its outer aggregate) had two sets of
        # map buckets at identical coordinates on the same worker — see
        # `fleet.plan_id.next_stage_base`.
        #
        # The block has to cover the tree's *interior* levels too. When the aggregate moved off
        # stage 0, `_tree_reduce` was left addressing its leaves at the literal stage 0 and
        # numbering its interior levels 1, 2, 3 — so past `shuffle_fan_in` reducers it fetched
        # tickets nobody had published and every bucket came back empty. That is a silent wrong
        # answer, not an error: TPC-H q1 returned **zero rows** at 12 workers and the correct
        # four at 8, on the same data.
        stage_base = next_stage_base(_TREE_STAGE_BLOCK)
        addrs, dead = map_barrier(
            n_sources,
            lambda host, src: actors[host].map_publish.remote(
                map_irs[src],
                gk,
                aj,
                partitions[src],
                n_keys,
                n_reducers,
                src,
                0,
                current_plan_id(),
                stage_base,
            ),
            workers=workers,
            placement=placement,
        )

        # Placed HERE, as soon as the buckets exist and before anything can take a worker
        # away — replicating after a loss would be probing a corpse. `None` (the default
        # factor of 1) leaves the reduce byte-identical to the unreplicated path.
        replicas = replicate_shuffle_output(
            actors, addrs, n_reducers, workers, dead, stages=(stage_base,)
        )

        # Simulate worker loss after the map barrier (test hook): the killed workers'
        # published buckets vanish, so the reduce must recompute them — or, with
        # replication on, re-fetch them from the survivor holding the copy.
        if _fault_inject:
            kill_workers(actors, _fault_inject)

        # A wide shuffle (more upstreams than the fan-in bound) reduces through a
        # combiner tree so no node fans in more than `fan_in` streams; a small one
        # uses the flat reduce. Both carry lineage recompute on worker loss.
        fan_in = _shuffle_fan_in()
        # Locality-aware reducer placement (opt-in): host each reducer where its bucket
        # concentrates, so its fetches become same-node hits. None ⇒ default round-robin.
        reducer_hosts = _locality_reducer_hosts(actors, n_reducers, workers, fleet_addrs)
        reduce_args = (actors, addrs, partitions, map_irs, gk, aj, n_keys, n_reducers, workers)
        # Keyed on WORKERS, not on the leaf count, and that distinction only became visible
        # when the map stage was allowed to over-partition. What the tree bounds is how many
        # *peers* a node reads from, and several sources on one worker are one peer serving
        # one Flight server; the flat reduce is already bounded in the other two senses that
        # matter, holding one merged partial and at most `shuffle_fetch_fan_in` fetches in
        # flight however many mappers there are. Keying it on sources instead reads as the
        # more literal choice and is a bad trade: at a 4x multiplier every fleet past two
        # workers would cross a fan-in of 8, so nearly every aggregate would take the tree —
        # and the tree cannot leave its result on the actors, so the adaptive path would lose
        # the `FlightMaterializedSource` hand-off and collect through the driver instead.
        # `on_actors`: keep the result on the workers — each reducer publishes its bucket
        # and the driver gets only handles, so the next adaptive stage reads the intermediate
        # in place. Otherwise the reducers return their batches. Decided once, for **both**
        # reduce shapes: asked only inside the flat branch, a fleet wider than `fan_in` —
        # every fleet past 8 workers — would collect its whole aggregate through the driver
        # however large the result was.
        on_actors = materialize is False and not above
        if workers > fan_in:
            out = _tree_reduce_with_recovery(
                actors,
                addrs,
                partitions,
                map_irs,
                gk,
                aj,
                n_keys,
                n_reducers,
                fan_in,
                workers,
                dead,
                replicas,
                stage_base,
                placement,
                materialize=on_actors,
            )
        else:
            out = _reduce_with_recovery(
                *reduce_args,
                materialize=on_actors,
                reducer_hosts=reducer_hosts,
                dead=dead,
                replicas=replicas,
                stage_base=stage_base,
                placement=placement,
            )
        if on_actors:
            from batcher.dist.fleet import FlightMaterializedSource

            evict_stages(actors, current_plan_id(), stage_base, _TREE_STAGE_BLOCK)
            schema = out[0][3] if out else _empty_agg_table(agg).schema
            keep_actors = True  # the source owns them now
            # A borrowed fleet outlives this stage and is freed once by the adaptive
            # loop, so the source must NOT own the actors/pg (its `cleanup()` no-ops);
            # only a self-spawned fleet is handed to the source to tear down.
            src_actors, src_pg = (actors, pg) if owns else (None, None)
            handles = [(a, t, n) for a, t, n, _s in out]
            return FlightMaterializedSource(
                handles,
                schema,
                src_actors,
                src_pg,
                session_lease=borrows_session and not owns,
            )
        batches = out
    except BaseException:
        failed = True  # what the survivors measured is not learned; see the drain
        raise
    finally:
        drain_worker_metrics(actors, hub, metrics_out, failed=failed)
        # The teardown `acquire_fleet` deserves, on the branch it actually took.
        #
        # Hand-rolling it covered only the fleet this call *spawned*, so the lease it took on
        # the warm session fleet was never given back: the counter never reached zero, the idle
        # timer was never armed, and the fleet held every core in the cluster for the life of
        # the process — after which any query running plain Ray tasks pended forever (ClickBench
        # stalling on q19 with `CPU 32/32 in use`).
        #
        # Calling `release_fleet` for *every* borrowed fleet is the opposite error and a worse
        # one. `release_fleet` infers the branch from `current_fleet()` at teardown, which is
        # not necessarily what it was at acquire — and when the buckets stay on the fleet as a
        # `FlightMaterializedSource`, dropping the last lease arms the idle timer against an
        # intermediate the next stage has not read yet. Measured: TPC-H q1 returned **zero
        # rows** at `num_workers >= 12` and the right four below it.
        #
        # So: kill what we spawned (unless a source took it over), hand back a lease only if we
        # took one, and hold it while our output still lives on those actors.
        if owns:
            if not keep_actors:
                for a in actors:
                    with contextlib.suppress(Exception):
                        ray.kill(a)
                release_placement(pg)
        elif borrows_session and not keep_actors:
            release_session_lease()

    table = pa.Table.from_batches(batches) if batches else _empty_agg_table(agg)
    record_aggregate_cardinality(agg, table.num_rows)
    return table if not above else _apply_above(above, table)


def _map_stage(
    agg: Aggregate,
    branches: list[LogicalPlan],
    sources: list[Source],
    workers: int,
    fleet_addrs: list[str] | None,
) -> tuple[list[str], list[dict]]:
    """The map stage of `agg`: each partition's sub-plan IR, and the partition, index-aligned.

    A plain aggregate has one branch, so every partition carries the same IR. A `UNION ALL`
    contributes each branch's partitions of that branch's own source, under that branch's IR.

    More partitions than workers when a source has the splits to fill them, so the task unit is
    a fraction of a node's share: a slow worker takes fewer and a dead one loses less. The
    returned length, not `workers`, is the shuffle's source count.
    """
    map_irs: list[str] = []
    partitions: list[dict] = []
    for branch in branches:
        map_plan, sid = _relabel_single_source(branch)
        # Push the prefix's projection + predicate into each worker's read. Un-pushed, a worker
        # reads every column and `map_ir` discards the surplus after paying to fetch it (TPC-H
        # sf10 map barrier: 18 s, against ~4 s pushed). `consumer_pushdown` asks about the
        # aggregate *over* the prefix, because a bare-`Scan` prefix requires every column. The
        # scan was relabeled to source 0, which is what the analysis is keyed on, and `map_ir`
        # re-checks the filter, so pushdown is safe.
        projection, predicate = consumer_pushdown(agg, map_plan)
        parts = partition_descriptors(
            sources[sid],
            workers,
            projection=projection,
            predicate=predicate,
            worker_addrs=fleet_addrs,
            max_partitions=map_partitions(workers),
        )
        map_irs.extend([json.dumps(map_plan.to_ir())] * len(parts))
        partitions.extend(parts)
    return map_irs, partitions


def _locality_reducer_hosts(actors, n_reducers, workers, fleet_addrs=None):
    """Host-actor index per reducer, placing each where its bucket's bytes concentrate
    (locality-aware scheduling), or ``None`` to keep the default round-robin.

    ``None`` when the feature is off, when the whole fleet is on one node (every fetch is
    already same-node, so placement has nothing to win), when nothing is concentrated (an
    evenly-spread shuffle), or on any error — so the reduce path is unchanged in the
    common case. Result-preserving: which actor hosts a reducer never changes the output.

    **Except on a fleet of unequal workers, where there is no such thing as a neutral
    default.** A bucket is reduced by one worker and the buckets are hash-balanced, so the
    round-robin the ``None`` stands for hands a 4-core worker as many buckets as a 24-core
    one and the reduce phase runs at the small machine's rate. Every ``None`` below therefore
    becomes a capacity-proportional deal when the fleet has per-worker grants, and stays
    ``None`` — byte for byte — when it does not.

    Node identity comes from the workers' advertised shuffle addresses when the caller has
    them, which costs nothing (the driver holds them already) and is the *same* identity
    `select_mode` routes on — so placement and transport agree on what "same node" means.
    Falling back to a `node_id` probe costs a round-trip per worker, and paid it even to
    discover a single-node fleet where the answer was always `None`.
    """
    from batcher.carbonite.transfer.placement import default_reducer_hosts
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime.capacity import fleet_worker_cpus

    caps = fleet_worker_cpus(workers)
    if caps and len(set(caps)) <= 1:
        caps = None  # a uniform fleet: the weighted deal is the round-robin anyway

    def _default():
        return None if caps is None else default_reducer_hosts(n_reducers, caps, workers)

    if not active_config().distributed.locality_aware_scheduling:
        return _default()

    import ray

    from batcher.carbonite.transfer.lifecycle import host_of
    from batcher.carbonite.transfer.placement import assign_reducer_hosts, reducer_affinity
    from batcher.dist.fleet.liveness import PROBE_TIMEOUT_S

    try:
        if fleet_addrs and len(fleet_addrs) >= workers and all(fleet_addrs[:workers]):
            nodes = [host_of(a) for a in fleet_addrs[:workers]]
        else:
            asked = [actors[i].node_id.remote() for i in range(workers)]
            nodes = ray.get(asked, timeout=PROBE_TIMEOUT_S)
        if len(set(nodes)) <= 1:
            return _default()  # one node: every fetch is same-node already
        asked = [actors[i].published_bucket_bytes.remote() for i in range(workers)]
        per_mapper = ray.get(asked, timeout=PROBE_TIMEOUT_S)
    except Exception as exc:  # locality is best-effort; a probe failure keeps default placement
        note_suppressed("dist", "probe reducer host locality", exc)
        return _default()
    bucket_node_bytes: dict[int, dict[str, int]] = {}
    for i, sizes in enumerate(per_mapper):
        node = nodes[i]
        for r, nbytes in sizes.items():
            bucket_node_bytes.setdefault(r, {})[node] = (
                bucket_node_bytes.setdefault(r, {}).get(node, 0) + nbytes
            )
    affinity = reducer_affinity(bucket_node_bytes)
    if not affinity:
        return _default()  # nothing concentrated ⇒ default placement is as good
    return assign_reducer_hosts(n_reducers, nodes, affinity, caps)


def _reduce_with_recovery(
    actors,
    mapper_addrs,
    partitions,
    map_irs,
    gk,
    aj,
    n_keys,
    n_reducers,
    workers,
    *,
    materialize=False,
    reducer_hosts=None,
    dead=None,
    replicas=None,
    stage_base=0,
    placement=None,
):
    """Run the reduce stage under Carbonite recompute-on-worker-loss recovery.

    Reducers are hosted on live workers; a reducer that reports an unreachable
    mapper (or whose host actor has died) drives a recompute of the lost source
    partition on a surviving worker, then a retry. Returns the finalized batches, or —
    when `materialize` — the `(addr, ticket, rows, schema)` handles of each reducer's
    bucket left published on its host actor's Flight server. `dead` seeds the workers the
    map barrier already lost, so no reducer is scheduled onto an actor that is gone.
    """
    from batcher._internal.errors import ResourceError
    from batcher.carbonite.resilience import (
        ShuffleLineage,
        ShuffleRecovery,
        SourcePlacement,
    )
    from batcher.dist.executors.ray_runtime import (
        blame_host_for_reduce_failure,
        draining_workers,
        gather_with_backups,
        recovery_policy,
        speculation_policy,
    )
    from batcher.dist.executors.ray_runtime.reduce import (
        RELAUNCH,
        check_complete,
        live_picker,
        regenerate_sources,
    )

    dead: set[int] = set(dead or ())
    # Per-source lineage: a recompute `reincarnate()`s the source to the next epoch,
    # so the regenerated partition is published *and* fetched under a fresh ticket and
    # a zombie worker's stale partial can never be read. Epoch 0 (no recompute) keeps
    # the tickets — and the clean-run behavior — bit-identical.
    lineage: dict[int, ShuffleLineage] = {}

    def _epochs() -> dict[int, int]:
        return {src: lin.epoch for src, lin in lineage.items()}

    _pick_live = live_picker("aggregate", workers, dead)

    # Where each source's latest map output lives. Identity until a recompute relocates a
    # source, after which the source id and its host are different numbers — and it is the
    # HOST that dies. `map_barrier` keeps the same mapping for the same reason
    # (`ray_runtime/policies.py::_on_lost`), and hands the map stage's own assignment over
    # in `placement`: with more sources than workers the identity never held to begin with.
    placement = SourcePlacement(workers) if placement is None else placement

    # A reducer that returns "ok" fetched *all* its sources completely, so its result
    # is final and deterministic — cache it across recovery rounds (keyed by reducer
    # id) and never re-run it. Only pending (failed / not-yet-run) reducers re-launch,
    # so one lost mapper costs one recompute + the re-fetch of the affected reducers,
    # not a re-run of the whole reduce stage (the amplification that hurt most on a
    # churning spot/autoscaling cluster).
    done: dict[int, object] = {}

    def _host_for(r: int, avoid: set[int]) -> int:
        # The locality-aware host when given (a reducer placed near its data), else the
        # default `bucket_host`; a dead/avoided host falls
        # back to any survivor. `avoid` lets a straggler's backup land on a *different*
        # live worker than the slow original (so the backup can actually win the race).
        #
        # Hosting several buckets a worker is what lets a shuffle have MORE of them. Indexing
        # `actors[r]` directly capped the reducer count at the worker count, which is what
        # made every bucket's skew a straggler with no way to average it out — see
        # `shuffle_partitions`. `assign_reducer_hosts` already round-robins the same way,
        # so the locality branch needed no change.
        h = reducer_hosts[r] if reducer_hosts is not None else bucket_host(r, n_reducers, workers)
        return h if h not in dead and h not in avoid else _pick_live(avoid)

    def attempt():
        failed = set()
        # Launch every *pending* reducer concurrently across the fleet, then collect via
        # `gather_with_backups`: a reducer that runs far slower than its peers (a
        # degraded-but-alive node — common on heterogeneous/spot clusters) gets a backup
        # copy on a different live worker, and the barrier takes whichever finishes first.
        # Deterministic reducers ⇒ the backup is byte-identical, so speculation changes
        # only *when* a bucket arrives, never *what* it holds. A reducer whose host dies
        # is classified as a lost host (recompute), exactly as the serial path did.
        epochs = _epochs()
        method = "reduce_fetch_publish" if materialize else "reduce_fetch"
        # One stage id for every bucket of THIS published result, so two materialized
        # intermediates of the same query cannot share a ticket (`next_result_stage`).
        result_stage = next_result_stage() if materialize else 0
        ref_host: dict[object, int] = {}

        def _launch(r: int, avoid: set[int]):
            host = _host_for(r, avoid)
            extra = (result_stage, stage_base) if materialize else (stage_base,)
            ref = getattr(actors[host], method).remote(
                gk, aj, mapper_addrs, r, epochs, replicas, current_plan_id(), *extra
            )
            ref_host[ref] = host
            return ref

        pending = [r for r in range(n_reducers) if r not in done]
        refs = [_launch(r, set()) for r in pending]

        def _relaunch(idx: int):
            # Back the straggler up on a *different* live worker; if it is the only
            # survivor, fall back to relaunching anywhere live (correct, just not faster).
            try:
                return _launch(pending[idx], {ref_host[refs[idx]]})
            except ResourceError:
                return _launch(pending[idx], set())

        def _on_failure(_idx: int, ref: object, exc: Exception):
            # The host of the last-failed copy — but only when the failure means lost data.
            # A deterministic one re-raises rather than condemning a healthy worker; see
            # `blame_host_for_reduce_failure`.
            return ("__dead__", blame_host_for_reduce_failure(exc, ref_host.get(ref)))

        def _doomed() -> frozenset[int]:
            # Reducers on a worker being reclaimed: back them up now, not once they look slow.
            hosts = draining_workers(actors, workers)
            return frozenset(i for i, ref in enumerate(refs) if ref_host.get(ref) in hosts)

        results = gather_with_backups(
            refs,
            _relaunch,
            speculation_policy(),
            on_failure=_on_failure,
            doomed_slots=_doomed,
            stage="shuffle.reduce",
        )
        for r, (status, payload) in zip(pending, results, strict=True):
            if status == "ok":
                done[r] = payload  # complete + deterministic → cache, never re-run
            elif status == "__dead__":
                if payload is not None:  # the reducer's host died — its mapper data too
                    dead.add(payload)
                    # `payload` is a HOST id; `failed` carries SOURCE ids (the other branch
                    # reports unreachable sources). Translate through the current placement
                    # so a relocated source is recomputed and an unrelated one is not —
                    # on a clean run this is `{payload}`, exactly as before.
                    failed.update(placement.sources_on(payload))
            else:
                failed.update(payload)
        if not failed and len(done) < n_reducers:
            # A reducer neither finished nor named a source to recompute (its host held no
            # map output, or the failure had no host to blame). An empty `failed` is the
            # loop's "complete" signal, so relaunch rather than return without its groups.
            failed.add(RELAUNCH)
        finished = [p for p in done.values() if p is not None]
        # A published bucket is one handle, a fetched one the batches it came to.
        return finished if materialize else [b for bucket in finished for b in bucket], failed

    # The epoch a source is being regenerated at, until that copy is served. Reducers ask for
    # `lineage`'s epoch, and a ticket nobody published reads back as an EMPTY bucket: advanced
    # at launch, a migration that then failed left them asking the old address for the new
    # epoch, and the source's rows were dropped without an error.
    upcoming: dict[int, ShuffleLineage] = {}

    def regenerate(target: int, src: int):
        # Retire this source's replicas BEFORE reincarnating it: a stale replica holds the
        # old epoch's ticket, which reads back as an EMPTY bucket rather than an error, so
        # falling back to it would silently drop this mapper's rows. See the epoch invariant
        # in `dist/shuffle_replication.py`.
        retire_replicas(replicas, src, placement.host_of(src), "aggregate")
        latest = upcoming.get(src) or lineage.get(src) or ShuffleLineage(0, src)
        upcoming[src] = latest.reincarnate()
        return actors[target].map_publish.remote(
            map_irs[src],
            gk,
            aj,
            partitions[src],
            n_keys,
            n_reducers,
            src,
            upcoming[src].epoch,
            current_plan_id(),
            stage_base,
        )

    def recompute(failed_srcs):
        # `RELAUNCH` names no source: the next attempt just relaunches the reducer.
        srcs = {src for src in failed_srcs if src != RELAUNCH}
        # The HOST holding a source is what died, and that is the source's own number only
        # until it has been relocated once. Marking the source id would re-mark an
        # already-dead worker and leave the real one live for `_host_for` to hand out again.
        dead.update(placement.host_of(src) for src in srcs)
        regenerate_sources(
            srcs,
            regenerate,
            mapper_addrs,
            kind="aggregate",
            workers=workers,
            lost=dead,
            placement=placement,
            leaving=draining_workers(actors, workers),
            on_moved=lambda src: lineage.__setitem__(src, upcoming[src]),
        )

    # Proactive spot-preemption migration: move any draining worker's mapper output to
    # a survivor *before* it is reclaimed, so a known-imminent loss costs no recovery
    # round (and no idle-timeout stall on a hung-but-draining peer). Best-effort — a
    # failure here just falls through to the reactive recompute the loop already does.
    # `draining_workers` names WORKERS; `recompute` takes SOURCES. Equal numbers only while
    # each worker holds exactly the source with its own id, so translate through the
    # placement rather than through the coincidence.
    proactive = draining_workers(actors, workers)
    if proactive:
        with contextlib.suppress(Exception):
            recompute({src for host in proactive for src in placement.sources_on(host)})

    finals = ShuffleRecovery(recovery_policy(), label="aggregate").run(attempt, recompute)
    check_complete("aggregate", n_reducers, done)
    if materialize:
        # Handles: (addr, ticket, rows, schema); empty buckets returned None (dropped).
        return [h for h in finals if h is not None]
    return [b for b in finals if b is not None and b.num_rows > 0]


def _tree_reduce(
    actors,
    leaf_addrs,
    n_reducers,
    gk,
    aj,
    fan_in,
    workers,
    dead=None,
    replicas=None,
    stage_base=0,
    materialize=False,
):
    """Combine each bucket's leaf partials — one per map source — into one via a combiner tree.

    Each round groups a bucket's current partials into chunks of `fan_in`, and a
    *live* worker combines each chunk (at most `fan_in` fetches) and republishes the
    merged partial. After log_fan_in(sources) rounds one partial per bucket remains,
    which is finalized. No node ever reads from more than `fan_in` upstreams, so
    per-node fan-in stays bounded as the cluster grows to many thousands. Workers in
    `dead` are never assigned combine work (their leaf inputs are expected to have
    been recomputed onto a live worker's address in `leaf_addrs`). Raises if a combine
    touches a lost worker, so the caller's recovery loop can recompute and retry.

    Returns the finalized batches, or — when `materialize` — the
    `(addr, ticket, rows, schema)` handles of each bucket left published on the worker that
    finalized it, exactly as the flat reduce's `materialize` does. Without it the tree root
    is the one point in a distributed aggregate that has to funnel through the driver, and
    the tree is taken by **every** aggregate on a fleet wider than `shuffle_fan_in` — so the
    wider the cluster, the more certain the funnel. Measured on a 150M-group `GROUP BY` at
    TPC-H sf100: the query flattens at ~7.5 s from 16 workers to 64, which is where the flat
    reduce stops being eligible.
    """
    dead = dead or set()
    live = [i for i in range(workers) if i not in dead]
    # Leaves are per SOURCE; combiners are per WORKER. The two counts are equal only when
    # the map stage runs one partition per worker.
    n_sources = len(leaf_addrs)
    # The arity the tree FOLDS at, which is not the arity that selected it. `fan_in` stays the
    # trigger the caller tested (`workers > fan_in`); widening it here shortens the tree
    # without moving that decision. See `reduction.fold_width` for why the two must not be the
    # same number.
    width = fold_width(fan_in, n_sources)

    # frontier[r]: the (addr, ticket) sources currently holding bucket r's partials.
    frontier = {
        r: [(leaf_addrs[src], _ticket(stage_base, src, r)) for src in range(n_sources)]
        for r in range(n_reducers)
    }
    # fallbacks[r][i]: replica addresses for frontier[r][i], carried POSITIONALLY alongside
    # the frontier because `gather_combine` indexes replicas by source position, not by
    # worker id. Every level has them — the leaves from the map stage's replication, the
    # interior ones placed per level below.
    fallbacks = {
        r: [
            list(replicas[src]) if replicas and src < len(replicas) else []
            for src in range(n_sources)
        ]
        for r in range(n_reducers)
    }
    # Interior levels live *inside* this aggregate's reserved block, above its map stage.
    stage = stage_base + 1
    # Probed once and reused for every level: the fleet's node map and quarantine list do
    # not move inside one attempt, and re-probing would charge two driver fan-outs per level
    # to learn the same thing.
    probe = placement_probe(actors, workers)
    while any(len(srcs) > width for srcs in frontier.values()):
        tasks, next_frontier, assign = [], {r: [] for r in range(n_reducers)}, 0
        next_fallbacks: dict[int, list[list[str]]] = {r: [] for r in range(n_reducers)}
        for r in range(n_reducers):
            # `chunks` rather than an inline stride: the bracketing of a mergeable reduce is
            # the disk shuffle's arithmetic too (`executors.aggregate._tree_combine_buckets`),
            # and the two transports must chunk a frontier the same way or a level's fan-out
            # means something different depending on how the bytes happen to move.
            #
            # The *width* they chunk at now differs, and that part is deliberate. `width` is
            # `fold_width`'s derived arity, measured on this transport; the disk tree still
            # chunks at the configured `shuffle_fan_in`, because its own tests state that
            # value as a hard per-task bound and there is no disk-path measurement to justify
            # moving it. `test_the_disk_tree_keeps_the_configured_fan_in_as_a_hard_bound`
            # pins the divergence so it stays a decision rather than becoming drift.
            for chunk, chunk_reps in zip(
                chunks(frontier[r], width), chunks(fallbacks[r], width), strict=True
            ):
                if len(chunk) == 1:
                    next_frontier[r].append(chunk[0])  # nothing to combine yet
                    next_fallbacks[r].append(chunk_reps[0])  # its replicas carry forward
                    continue
                tasks.append(
                    (
                        r,
                        live[assign % len(live)],
                        list(chunk),
                        _ticket(stage, assign, r),
                        list(chunk_reps),
                    )
                )
                assign += 1
        # Windowed rather than launched whole: this level is `n_reducers x
        # ceil(sources / fan_in)` tasks, a product of two fan-outs, so at the reducer ceiling
        # it is six figures of simultaneously-pending tasks for one level of one aggregate.
        new_addrs = gather_in_windows(
            lambda t: actors[t[1]].combine_publish.remote(gk, aj, t[2], t[3], t[4]),
            tasks,
            workers,
        )
        # Copy this level's merged partials off-node before building the next level on top
        # of them. Without it the tree's interior was single-copy at any replication factor,
        # so one lost combiner discarded every level built so far — the recompute the leaf
        # replicas exist to avoid, one level up. `None` (replication off, or nothing placed)
        # leaves each output with an empty fallback list, which is the previous behavior.
        level = [
            (addr, out_ticket)
            for (_r, _c, _chunk, out_ticket, _reps), addr in zip(tasks, new_addrs, strict=True)
        ]
        level_reps = replicate_interior_outputs(actors, level, workers, dead, probe)
        for i, ((r, _combiner, _chunk, out_ticket, _reps), addr) in enumerate(
            zip(tasks, new_addrs, strict=True)
        ):
            next_frontier[r].append((addr, out_ticket))
            next_fallbacks[r].append(list(level_reps[i]) if level_reps else [])
        frontier, fallbacks, stage = next_frontier, next_fallbacks, stage + 1

    # Final level: each bucket has <= width sources — one combine+finalize per bucket.
    if materialize:
        # One stage id for every bucket of THIS published result, exactly as the flat reduce
        # mints one (`next_result_stage`). Leaving it at `combine_finalize_publish`'s default
        # published every tree-reduced intermediate in the process at the same literal stage
        # 100, so two of them in one query were byte-identical tickets on the same worker and
        # the second overwrote the first. `left.join(right)` over two `group_by` aggregates
        # reproduced it at 12 workers and not at 8 — the fan-in threshold is what selects the
        # tree — surfacing three frames away as `KeyError: Field "a" does not exist in schema`
        # when the join projected the surviving bucket's columns.
        result_stage = next_result_stage()
        finals = gather_in_windows(
            lambda r: actors[live[r % len(live)]].combine_finalize_publish.remote(
                gk, aj, frontier[r], fallbacks[r], r, result_stage
            ),
            list(range(n_reducers)),
            workers,
        )
        # `_publish_result` yields no handle for an empty bucket, on purpose — see its
        # docstring; a published zero-row partition hangs its reader rather than reading
        # empty. The status is always "ok" here because a lost peer reaches the driver as a
        # raised `RayTaskError`, which is what the recovery loop above catches.
        return [h for _status, h in finals if h is not None]
    finals = gather_in_windows(
        lambda r: actors[live[r % len(live)]].combine_finalize_fetch.remote(
            gk, aj, frontier[r], fallbacks[r]
        ),
        list(range(n_reducers)),
        workers,
    )
    return [b for batches in finals for b in batches if b.num_rows > 0]


def _tree_reduce_with_recovery(
    actors,
    leaf_addrs,
    partitions,
    map_irs,
    gk,
    aj,
    n_keys,
    n_reducers,
    fan_in,
    workers,
    dead=None,
    replicas=None,
    stage_base=0,
    placement=None,
    materialize=False,
):
    """Run the tree reduce under Carbonite recompute-on-worker-loss recovery.

    A lost worker takes its leaf partials (and any interior partials it held) with
    it. Recovery regenerates the lost leaf partitions from their sources (still on disk)
    onto a surviving worker and restarts the tree, which rebuilds every interior
    partial fresh — so a single bounded-fan-in mechanism is also fault-tolerant. `dead`
    seeds the workers the map barrier already lost, so the tree never assigns them work.

    `placement` says which sources a dead worker was holding. Recovery is driven by worker
    death, and the two are the same number only when the map stage ran one partition per
    worker — with several per worker, recomputing "the source with the dead worker's id"
    regenerates one arbitrary partition and leaves the rest of that worker's leaves
    unreachable, which the retry then rediscovers until the budget runs out.
    """
    import ray

    from batcher.carbonite.resilience import ShuffleRecovery, SourcePlacement
    from batcher.dist.executors.ray_runtime import (
        draining_workers,
        is_recoverable_task_failure,
        recovery_policy,
    )
    from batcher.dist.executors.ray_runtime.reduce import RELAUNCH, regenerate_sources

    dead: set[int] = set(dead or ())
    placement = SourcePlacement(workers) if placement is None else placement

    def _detect_dead():
        # Ping every live actor *concurrently* (one ray.get over all refs), not one
        # at a time — O(workers) serial RPCs each recovery round is slow on a big
        # cluster. A ref that raises marks its actor dead.
        candidates = [i for i in range(workers) if i not in dead]
        refs = [actors[i].addr.remote() for i in candidates]
        for i, ref in zip(candidates, refs, strict=True):
            try:
                ray.get(ref)
            except ray.exceptions.RayActorError:
                dead.add(i)  # actor i is gone; its leaf partition (i) must be remade

    def _sources_lost(exc) -> set[int]:
        """The sources to regenerate before the next attempt, or `{RELAUNCH}` for none.

        Two losses look alike from the driver. A dead worker took every leaf it held. A
        worker that is alive but cannot serve one bucket (an unreadable spill file) lost only
        what the failing combiner named, and pinging finds nobody dead: retrying without
        regenerating those leaves asked for the same bucket until the attempts ran out.
        """
        before = set(dead)
        _detect_dead()
        lost = {src for host in dead - before for src in placement.sources_on(host)}
        # A lost interior partial needs nothing: the next attempt rebuilds every level.
        for ticket in getattr(getattr(exc, "cause", None), "tickets", ()):
            _plan, stage, src, _dst, _epoch = str(ticket).split("/")
            if int(stage) == stage_base:
                lost.add(int(src))
        return lost or {RELAUNCH}

    def attempt():
        try:
            return _tree_reduce(
                actors,
                leaf_addrs,
                n_reducers,
                gk,
                aj,
                fan_in,
                workers,
                dead,
                replicas,
                stage_base,
                materialize,
            ), set()
        except ray.exceptions.RayTaskError as exc:
            # A combine fetches inside its task, so a lost peer arrives here as a
            # `RetryableShuffleError` wrapped in a `RayTaskError` — the same type a user's
            # failing UDF produces. Only the transport-classified ones are recoverable;
            # anything else is deterministic, and retrying it would spend the whole recovery
            # budget re-running a bug and then bury the real traceback under
            # `ResourceError("shuffle did not recover...")`. Re-raise so the user sees the
            # actual exception. Mirrors `gather_map_results`, which re-raises `RayTaskError`
            # outright on the flat path.
            if not is_recoverable_task_failure(exc):
                raise
            return None, _sources_lost(exc)
        except ray.exceptions.RayActorError as exc:
            return None, _sources_lost(exc)

    def regenerate(target: int, src: int):
        # Retire this source's replicas before republishing it — the same epoch invariant the
        # flat path enforces (see `dist/shuffle_replication.py`): a stale replica's ticket
        # reads back as an EMPTY bucket, not an error, so falling back to it would silently
        # drop this mapper's rows. The tree republishes at the leaf, so the recomputed
        # primary is the only valid copy.
        retire_replicas(replicas, src, placement.host_of(src), "aggregate")
        return actors[target].map_publish.remote(
            map_irs[src],
            gk,
            aj,
            partitions[src],
            n_keys,
            n_reducers,
            src,
            0,
            current_plan_id(),
            stage_base,
        )

    def recompute(failed):
        regenerate_sources(
            {src for src in failed if src != RELAUNCH},
            regenerate,
            leaf_addrs,
            kind="aggregate",
            workers=workers,
            lost=dead,
            placement=placement,
            leaving=draining_workers(actors, workers),
        )

    return ShuffleRecovery(recovery_policy(), label="aggregate").run(attempt, recompute)
