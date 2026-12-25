"""The shared Arrow Flight shuffle worker actor.

`_FlightWorker` is one Ray actor per worker slot, hosting a Carbonite
`ShuffleSession` (its node-local Flight server). Every Flight-shuffle operator —
aggregate, join, window, sort — drives this *same* actor: mappers PUBLISH their
hash- or range-partitioned output on their own server and advertise only their
`addr`; reducers FETCH their bucket from every mapper over credit-bounded Flight.
Only `(addr, ticket)` strings (and the small finalized results) transit Ray — no
`RecordBatch` becomes a Ray object, and the heavy shuffle never touches the object
store.

The actor is operator-agnostic: each method supplies the opaque IR / partition
function for its operator, and the session moves bytes under the Carbonite-granted
credit window (reading co-located buckets straight from the local store, no
loopback). Keeping it in one module lets every `flight_*` operator share the actor
and its lineage-recovery contract without a circular import.
"""

from __future__ import annotations

import contextvars
import json
import logging
import threading
from concurrent import futures
from typing import TYPE_CHECKING

from batcher._internal.errors import ConfigError
from batcher._internal.hardware.cpu import available_cpu_count
from batcher._internal.logging import get_logger, log_kv, note_suppressed
from batcher._internal.native import engine
from batcher.carbonite.transfer import ShuffleTicket
from batcher.carbonite.transfer.codec import resolve_codec
from batcher.kyber.cost.fabric import measured_fabric_gbps

if TYPE_CHECKING:
    from batcher.config import Config
    from batcher.config.config import ShuffleTlsConfig
    from batcher.dist.executors.ray_runtime.stage_cpu import StageCpu

__all__ = [
    "_FlightWorker",
    "_combine_sources",
    "_ticket",
    "current_plan_id",
    "new_plan_id",
    "set_current_plan_id",
    "spawn_flight_workers",
]

# The shuffle plan id for the query in flight in THIS context (driver thread or worker
# task). Set once per query on the driver and re-asserted per call on every worker, so
# all of a query's tickets carry the same id. Fences a query's published partitions from
# another query's — and from a crashed prior query's leftovers when a fleet actor is
# reused.
#
# A `ContextVar`, not a module global: several pipelines share one warm session fleet
# (`dist.fleet`) precisely so they need not each reserve the cluster's whole CPU
# capacity, and they run concurrently in separate driver threads. Under a plain global
# the later query's `set_current_plan_id` retroactively changed the tickets the earlier
# query's driver was still building. A fresh thread starts from the default rather than
# inheriting, which is the isolation we want here.
_DEFAULT_PLAN_ID = 1

#: `ExecMetrics` documents one worker holds between drains. A fleet actor outlives the query
#: that spawned it, so an undrained buffer would grow for the actor's whole life; the cap
#: bounds it at a few hundred kilobytes. Calibration wants a *sample* of observations, so
#: dropping the oldest past the cap costs nothing a fitted coefficient can notice.
_METRICS_BUFFER = 256
_current_plan_id: contextvars.ContextVar[int] = contextvars.ContextVar(
    "batcher_shuffle_plan_id", default=_DEFAULT_PLAN_ID
)
# The cancel registration this worker call's native work polls (`_plan_cancel_key`), or None
# for a call that carried no plan id. Per context for the reason `_current_plan_id` is.
_cancel_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "batcher_shuffle_cancel_key", default=None
)
# The plans this process holds a cancel registration for; `clear_plan` closes each one.
_PLAN_KEYS: set[int] = set()
_PLAN_KEYS_LOCK = threading.Lock()
# Default ticket stage for a stage's *finalized* result (kept on the actor). Every publish
# should pass its own `result_stage` from `fleet.plan_id.next_result_stage` — two results
# sharing one stage are byte-identical tickets on the same worker, and the second overwrites
# the first. This constant remains only so an older caller keeps working.
_RESULT_STAGE = 100
# Sub-buckets a memory-bounded join reduce re-partitions each staged side into on disk, so
# it joins one sub-bucket pair at a time rather than the whole bucket. Matches the
# single-node spilling join's default fan-out (`execute_spilling_join`).
_JOIN_REDUCE_SUBBUCKETS = 16


def _reduce_spill_opts(engine_config: str) -> tuple[int, str | None, str | None]:
    """`(memory_budget_bytes, spill_dir, spill_compression)` from a worker's engine config.

    The disk transport's reducers read the same three terms from the same shipped config
    (`shuffle_io.reduce_envelope`), so they are read in one place: the two transports are
    the same mergeable algebra with a different sink, and an envelope that meant different
    things on each would be exactly the kind of divergence that never shows up in a result.

    A positive budget routes the flight aggregate reduce through its memory-bounded path
    (`_bounded_reduce`): stage each mapper's partial to disk, then merge in memory if the
    bucket fits the budget or grace-partition out of core if not — so a high-cardinality
    bucket never assembles whole in RAM. `(0, ...)` means unbounded (the in-memory fold).
    """
    from batcher.dist.shuffle_io import reduce_envelope

    return tuple(reduce_envelope(engine_config))


def _reduce_work_dir(prefix: str, spill_dir: str | None) -> str:
    """A scratch directory for a bounded reduce, on the fastest disk this worker actually has.

    The configured `spill_dir` wins, because an operator who named one has already decided.
    With none, this prefers the node's measured local volume over a bare tempdir: on a GPU
    node the tempdir is an overlay on the container root — commonly under 100 GB and shared
    with the image — while the terabytes of NVMe the node ships with sit under a
    provider-specific mount. A reduce that spills to the overlay fails with `ENOSPC` beside
    unused storage, and the failure reads as an undersized query rather than a misplaced
    directory.

    Args:
        prefix: The temporary directory's name prefix.
        spill_dir: The configured scratch root, or `None`.

    Returns:
        A fresh directory the caller owns and removes.
    """
    import glob
    import os
    import shutil
    import tempfile

    from batcher._internal.site import local_scratch_root

    root = spill_dir or local_scratch_root() or tempfile.gettempdir()
    # The configured root is the driver's, shipped here, and need not exist on this node;
    # the single-node path (`carbonite.spill.scratch.scratch_dir`) creates it the same way.
    os.makedirs(root, exist_ok=True)
    # Named for the owning process, so a directory whose owner is gone can be recognized.
    # A reducer killed mid-query (a fleet teardown, a lost node) never runs the cleanup
    # that removes its directory, and on the SF1000 TPC-H suite those orphans, with the
    # shuffle store's, filled a 145 GB worker disk until no task could start on it.
    for stale in glob.glob(os.path.join(root, f"{prefix}*_*")):
        owner = os.path.basename(stale)[len(prefix) :].split("_", 1)[0]
        if owner.isdigit() and not os.path.exists(f"/proc/{owner}") and os.path.isdir("/proc"):
            shutil.rmtree(stale, ignore_errors=True)
    return tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}_", dir=root)


def new_plan_id() -> int:
    """A fresh, process-unique-enough shuffle plan id (63-bit, fits the ticket field).

    Generated once per query at fleet spawn. Two queries — or a crashed query and its
    replacement reusing the same fleet actor — get different ids, so a stale partition
    left at the same stage/src/dst/epoch under the old id can never be fetched (the
    cross-query / cross-restart analogue of the per-recompute `epoch` fence)."""
    import uuid

    return uuid.uuid4().int & ((1 << 63) - 1)


def set_current_plan_id(plan_id: int) -> None:
    """Set this context's shuffle plan id so `_ticket` fences this query.

    Called once per query on the driver (which builds the tree-combine tickets), and
    re-asserted per call inside every `_FlightWorker` (which builds publish/fetch
    tickets) from the id the driver sent, so the whole shuffle agrees. Scoped to the
    calling context, so a second pipeline sharing the same fleet cannot retarget the
    tickets this one is still building."""
    _current_plan_id.set(plan_id)


def current_plan_id() -> int:
    """The shuffle plan id fencing the query in flight in this context."""
    return _current_plan_id.get()


def _use_plan(plan_id: int | None) -> None:
    """Adopt the driver-sent plan id for the duration of this actor call.

    A fleet actor is shared by every query in the session — including, once several
    pipelines run at once, by two queries interleaving calls on it. So the fence cannot
    live in the actor's own state the way it did when a worker served one query at a
    time: each call carries the id of the query making it. `None` means a caller that
    predates the plumbing — keep the actor's spawn-time id.

    Setting it at method entry is sufficient, and the reason is the `ContextVar` rather
    than Ray's scheduling. This used to rest on "Ray runs an actor's tasks one at a time",
    which stopped being true when the fleet took a `max_concurrency`
    (`scheduling.FLEET_CONCURRENCY`) — several calls now run in different threads of the
    actor's executor. A `ContextVar` is per-context, so each of those threads carries its
    own value and one query's id cannot retarget another's tickets. A plain module global
    here would have become a silent cross-query corruption the moment the concurrency rose.
    """
    if plan_id is not None:
        set_current_plan_id(plan_id)
        _stage_cpu().open(plan_id)
    _cancel_key.set(None if plan_id is None else _plan_cancel_key(plan_id))


def _stage_cpu() -> StageCpu:
    """This worker's CPU accounting, imported late: `ray_runtime` imports this module."""
    from batcher.dist.executors.ray_runtime.stage_cpu import stage_cpu

    return stage_cpu()


def _plan_cancel_key(plan_id: int) -> str:
    """This process's cancel registration for `plan_id`, opened the first time it is asked for.

    The driver cannot stop a worker's native work through the query's own id: the engine's
    cancel registry is per process, and the query is registered only in the driver's. So a
    worker registers each plan it serves under a key of its own, and the driver's cancel
    reaches it through `cancel_plan`. Whichever comes first opens it, the work or the cancel,
    so a cancel that overtakes a queued call still stops that call when it starts.
    """
    key = f"shuffle-plan-{plan_id}"
    with _PLAN_KEYS_LOCK:
        if plan_id not in _PLAN_KEYS:
            engine().register_query(key)
            _PLAN_KEYS.add(plan_id)
    return key


def _call_cancel_key() -> str | None:
    """The cancel registration this worker call's engine work polls, as `_use_plan` set it.

    A function rather than a read of `_cancel_key` inside the actor's methods: Ray pickles
    those by value, with the globals they name, and a `ContextVar` cannot be pickled, so the
    fleet failed to start. A module function is pickled by reference.
    """
    return _cancel_key.get()


def _forget_plan(plan_id: int) -> None:
    """Close `plan_id`'s registrations, once the query that owned them is over."""
    _stage_cpu().end(plan_id)
    with _PLAN_KEYS_LOCK:
        if plan_id in _PLAN_KEYS:
            _PLAN_KEYS.discard(plan_id)
            engine().unregister_query(f"shuffle-plan-{plan_id}")


_worker_log = get_logger("dist.shuffle")


def _ticket(stage: int, src: int, dst: int, epoch: int = 0) -> ShuffleTicket:
    """A shuffle ticket for this query: `plan/stage/src(mapper)/dst(reducer)/epoch`.

    `plan` is the per-query id (`set_current_plan_id`) fencing this query from another.
    `epoch` (default 0) fences a recomputed partition from the stale one a lost worker
    published: a fresh recompute bumps the source's epoch, so the partition is
    published *and* fetched under a new ticket and a zombie worker's old-epoch partial
    can never be read — defense in depth atop the address-redirect the recovery loop
    already does.
    """
    return ShuffleTicket(_current_plan_id.get(), stage, src, dst, epoch)


def _lost(unreachable: list[tuple[int, str]]) -> list[int]:
    """The source indices from a gather's `(index, fault)` pairs, with the faults logged.

    The driver's recovery loop speaks in indices — it recomputes a source and retries — so
    that is what a reducer returns. But an index on its own is what let a deterministic bug
    masquerade as worker loss: a ticket collision here surfaced as
    `shuffle did not recover after 3 attempts`, three frames and one wrong noun from its
    cause. The transport's own words for *why* a source was unreachable go to the log, on
    the worker that saw them, before the index is all that is left.
    """
    for src, why in unreachable:
        log_kv(_worker_log, logging.WARNING, "shuffle source unreachable", source=src, fault=why)
    return sorted({src for src, _ in unreachable})


def _combine_sources(session, gk, aj, sources, replicas=None):
    """Fetch each `(addr, ticket)` concurrently and merge into one running partial.

    The bounded-memory merge: hold one combined partial, never the whole source
    list. `sources` is at most `fan_in` long in the tree shuffle, so a combiner
    node's fan-in (and memory) is bounded regardless of cluster size. A lost source
    surfaces as a `RetryableShuffleError` (the tree node's task fails → driver
    recompute), preserving the propagate-on-fault contract of the serial path.

    `replicas[i]` are fallback addresses holding a copy of `sources[i]` — positional,
    so it must be built alongside `sources` rather than indexed by worker id. A lost
    source served from a replica costs a re-fetch instead of a recompute round; only
    when every copy is gone does it raise.
    """
    nat = engine()
    running, unreachable = session.gather_combine(
        gk, aj, list(sources), finalize=False, replicas=replicas
    )
    if unreachable:
        raise nat.RetryableShuffleError(f"combiner lost sources {_lost(unreachable)}")
    return running


try:
    import ray

    #: Threads reserved for the worker's control-plane methods, kept out of the pool the
    #: shuffle's data methods share. Two rather than one so a probe cannot queue behind the
    #: single other probe already running; far below `FLEET_CONCURRENCY`, because none of
    #: them does any work worth parallelizing.
    _CONTROL_THREADS = 2

    @ray.remote(concurrency_groups={"control": _CONTROL_THREADS})
    class _FlightWorker:
        """A Ray actor hosting a Carbonite `ShuffleSession` for one worker slot.

        The session owns this worker's Flight server, moves buckets under the
        Carbonite-granted credit window, and reads co-located buckets straight from
        the local store (no loopback). Map/reduce supply opaque partials/partition
        functions; the session is operator-agnostic.

        **The control-plane methods run in their own threads.** A worker takes
        `max_concurrency = FLEET_CONCURRENCY` and its data methods hold a thread for as long
        as a shuffle stage takes, so with the whole actor sharing one pool a one-line
        question queued behind minutes of `map_publish`. That is not a latency nuisance, it
        is a correctness hazard, because three callers read a slow answer as a *dead worker*
        or a *missed deadline*:

        * `fleet._fleet` probes every actor's `addr` under a 10-second timeout to decide the
          warm fleet is still healthy — a saturated worker times out and is discarded.
        * The drain loop asks `is_draining` at each stage boundary to move a spot worker's
          output before reclamation. An answer that arrives after the reclamation window has
          closed is the same as no answer.
        * The map barrier reads `published_bucket_bytes` to size the reduce against measured
          skew, on the critical path between the two phases.

        Ray's concurrency groups give those methods their own threads, so the answer is
        never behind the work it is asking about. Only *reads* are moved, plus `set_grant`,
        which is two attribute writes on a session already reached from several threads —
        the split changes which thread touches `self`, never how many, since the actor has
        been concurrent since it took a `max_concurrency` (see `_use_plan`).

        `concurrency_groups` cannot be passed through `.options()`, so it is stated here
        rather than in `fleet_actor_options` beside the rest of the actor's grant.
        """

        def __init__(
            self,
            worker_id: int,
            credits: int,
            engine_config: str = "",
            adaptive: bool = False,
            token: str = "",
            idle_timeout_ms: int = 0,
            keepalive_ms: int = 0,
            connections_per_peer: int = 0,
            compression: int = 1,
            plan_id: int = _DEFAULT_PLAN_ID,
            shm: bool = False,
            preemption: bool = False,
            tls_config: ShuffleTlsConfig | None = None,
            port_range: tuple[int, int] | None = None,
            credit_ceiling: int = 0,
            prefer_fabric: bool = False,
            concurrency: int = 1,
            config: Config | None = None,
        ) -> None:
            nat = engine()
            from batcher.carbonite.transfer import ShuffleSession
            from batcher.config import active_config

            # The driver's `Config`, shipped whole. This actor's process sees neither the
            # driver's `config_context` nor its profile, so every tunable read below — the
            # shuffle store cap, the gather's stream count and byte bound, the AIMD gains and
            # the memory-pressure limits — comes from this object rather than from
            # `active_config()`, which here would answer with the worker's own defaults.
            # `None` only for a direct construction outside `spawn_flight_workers`.
            cfg = config if config is not None else active_config()

            # Fence this worker's tickets to the query it was spawned for, so a
            # reused fleet actor cannot serve a prior (crashed) query's stale buckets.
            set_current_plan_id(plan_id)

            # Under the spot profile, watch for a preemption notice (SIGTERM / cloud
            # metadata) so the driver can migrate this worker's shuffle output to a
            # survivor *before* it is reclaimed — turning a reactive recompute into a
            # zero-loss proactive migration. Started only here (one poller per worker
            # process); a stable on-demand cluster never starts it and pays nothing.
            if preemption:
                from batcher.carbonite.resilience import preemption_monitor

                preemption_monitor().start()

            # Apply the driver's Flight transport timeouts in this worker process
            # (it can't see the driver's config_context): bound the fetch idle gap so
            # a dead peer is detected, and set keepalive to catch a dropped connection
            # promptly. A long GC pause under a generous idle window is not misread as
            # death. 0 keeps the process default.
            # The cap on this worker's *published* shuffle output — the one large
            # footprint Carbonite's buffer pool cannot see, since a bucket is held for a
            # reducer rather than reserved by anyone. Above it the store spills its
            # largest buckets to local disk and reads them back on fetch, which is
            # result-preserving. Set before the server is created: each store captures the
            # cap at construction so its bound cannot shift mid-query.
            # Its spills land on the same scratch every other spill path uses — the
            # configured `spill_dir`, else the node's measured local volume — rather than a
            # tempdir that may be a small RAM-backed tmpfs.
            from batcher._internal.site import local_scratch_root
            from batcher.carbonite.policies import shuffle_store_cap

            # The gather's shape and its memory bound: how many concurrent Flight streams
            # this reducer runs across its peers, and the decoded bytes they may hold
            # between them. Set here rather than left to the engine default so an operator
            # can trade the two off in one place, as with every other transport tunable.
            nat.set_flight_transport_config(
                idle_timeout_ms,
                keepalive_ms,
                connections_per_peer,
                compression,
                shuffle_store_cap(cfg),
                cfg.flow_control.gather_streams,
                cfg.flow_control.gather_inflight_bytes,
                cfg.memory.spill_dir or local_scratch_root(),
            )

            # Shuffle TLS (off unless the operator mounted certs and enabled it). Read
            # this node's mounted PEM files, install the process-wide *client* TLS for
            # outbound fetches, and keep the *server* material to hand to the session's
            # Flight server below. A misconfigured deployment raises here, at worker
            # startup, rather than at the first cross-node fetch.
            shuffle_tls = None
            if tls_config is not None and tls_config.enabled:
                from batcher.carbonite.transfer.tls import load_shuffle_tls

                shuffle_tls = load_shuffle_tls(tls_config)
                nat.set_flight_client_tls(
                    shuffle_tls.ca_pem,
                    shuffle_tls.server_name,
                    shuffle_tls.client_cert_pem,
                    shuffle_tls.client_key_pem,
                )

            self.id = worker_id
            # The node's routable IP, so this worker's Flight server advertises a
            # cross-node-reachable address instead of loopback (which a reducer on
            # another host could never dial). On a single-host cluster this is the
            # local IP and behaves like before.
            #
            # `BATCHER_ADVERTISE_HOST` overrides it for a topology where Ray's view of
            # the node is not the address peers must dial: a multi-homed host whose
            # shuffle traffic belongs on a second NIC, or a NAT'd / VPC-peered network
            # where the reachable address is not the local one. It is read *here*, in the
            # worker, rather than shipped from the driver, because the right value differs
            # per node — a single driver-side setting would hand every worker one host and
            # be wrong everywhere but one. Set it per node (pod spec, node env) and each
            # worker advertises its own address.
            #
            # `prefer_fabric` is the same fix expressed once for the cluster instead of once
            # per node: each worker resolves *its own* fabric interface address, so one
            # setting covers a fleet whose nodes each need a different value. It is shipped
            # from the driver rather than read from config here, because a Ray actor cannot
            # see the driver's `config_context`. A node with no IPoIB address configured
            # finds nothing and keeps its Ray address, so a partially-configured fleet
            # degrades one node at a time instead of advertising an address nobody can dial.
            import os

            from batcher._internal.hardware.fabric import fabric_interface_address

            advertise_host = os.environ.get("BATCHER_ADVERTISE_HOST") or ""
            if not advertise_host and prefer_fabric:
                advertise_host = fabric_interface_address()
            advertise_host = advertise_host or ray.util.get_node_ip_address()
            shuffle_token = token or None
            # Opt-in AIMD adaptive credits: the window adjusts to this worker's memory
            # pressure per fetch. Decided on the driver (the worker can't see the
            # driver's config_context) and passed in, so it reaches every worker.
            if adaptive:
                from batcher.carbonite.memory.pressure import PressureMonitor
                from batcher.carbonite.policies import AIMDFlowControl

                self.session = ShuffleSession(
                    credits,
                    # Warm-start AIMD at the driver's grant. `credits` is what Carbonite's
                    # `grant_credits(signature=)` computed from Kyber's per-operator estimate
                    # *and* this shuffle's learned converged window, and under adaptive
                    # credits `_window()` reads the controller, never the session's static
                    # `credits` — so a controller started anywhere else would discard that
                    # and re-climb from `default_credits` on every query.
                    # The ceiling comes from the driver, not from this process. A Ray actor
                    # cannot see the metadata hub the learned row width is fit from, so every
                    # input `credit_ceiling` needs is missing here — and AIMD *grows toward*
                    # its ceiling, so a wrong one is the window the controller settles at and
                    # the memory it buffers there. A wide-row shuffle (embeddings, blobs) is
                    # the case that matters: its learned per-batch width is what holds the
                    # window under `credit_byte_budget`, and it is invisible from here.
                    flow_control=AIMDFlowControl(
                        cfg, initial_window=credits, ceiling=credit_ceiling or None
                    ),
                    pressure=PressureMonitor(cfg),
                    advertise_host=advertise_host,
                    token=shuffle_token,
                    shm=shm,
                    tls=shuffle_tls,
                    port_range=port_range,
                )
            else:
                self.session = ShuffleSession(
                    credits,
                    advertise_host=advertise_host,
                    token=shuffle_token,
                    shm=shm,
                    tls=shuffle_tls,
                    port_range=port_range,
                )
            # The driver's EngineConfig (this worker process can't see the driver's
            # config_context), used for every local execute_plan on this actor.
            # How many of this actor's methods may run at once (`fleet_actor_options` sets
            # the matching `max_concurrency`). It is set before the grant below because it
            # *divides this worker's memory*: the shipped spill threshold is what one
            # operation may hold, and this many of them can be resident together. See
            # `_reduce_budget` and `_share_of_envelope`.
            self._concurrency = max(1, int(concurrency))
            self._set_grant_config(engine_config)
            # Bytes this mapper published per reducer bucket, so the driver can place
            # each reducer where its bucket is concentrated (locality-aware scheduling).
            #
            # Accumulated across **every** map call of the current plan, not overwritten by
            # the last one. A worker maps more than one partition whenever the shuffle asks
            # for more of them than there are workers (`map_partitions`), which is the
            # ordinary case, so overwriting reported one partition's bytes as the whole
            # worker's and the placement was decided on a fraction of the data. Keyed by
            # plan id so a warm fleet does not carry one query's figures into the next.
            self._bucket_bytes: dict[int, int] = {}
            self._bucket_bytes_plan: int | None = None
            self._bucket_lock = threading.Lock()
            # `ExecMetrics` documents from the sub-plans this worker has run, waiting for
            # the driver to drain them (`drain_metrics`). Bounded, and kept per query so a
            # failed one's late reports can be refused: see `MetricsBuffer`.
            from batcher.dist.executors.ray_runtime.metering import MetricsBuffer

            self._metrics = MetricsBuffer(_METRICS_BUFFER)

        @ray.method(concurrency_group="control")
        def addr(self) -> str:
            return self.session.addr

        def _run(self, plan_ir: str, sources: list) -> list:
            """Execute a sub-plan here, keeping its measurements for the driver to collect.

            The drop-in every worker-side execution of a real stage should use instead of
            `nat.execute_plan`. `Core measures, Kyber decides` is a contract rather than a
            single-node convenience, and this transport was the hole in it: the Flight
            worker called the unmetered entry point everywhere, so a distributed sort, join
            or window taught the cost model and the memory model nothing at all — while
            being the path that runs the largest inputs and the one that spills.

            Deliberately *not* used for the sampling passes (heavy hitters, quantile grids).
            Those run a plan over a partition to look at its key distribution, not to
            produce the stage's rows; feeding their partial scans to a per-kind cost
            calibration would teach it a shape no query actually runs.

            Args:
                plan_ir: The lowered sub-plan IR, already JSON-encoded.
                sources: Input relations, one list of batches per source id.

            Returns:
                The sub-plan's result batches, exactly as `nat.execute_plan` returns them.
            """
            from batcher.dist.executors.ray_runtime.metering import execute_metered

            report = self._metrics.sink(current_plan_id())  # the calling query's own id
            batches, metrics_json = execute_metered(
                plan_ir, sources, self._engine_config, _call_cancel_key()
            )
            report(metrics_json)
            return batches

        @ray.method(concurrency_group="control")
        def drain_metrics(self, plan: int | None = None, poison: bool = False) -> list[str]:
            """Hand the driver every `ExecMetrics` document collected since the last drain.

            Drained rather than pushed because nothing subscribes to the event bus inside a
            Ray worker: a measurement published here would be delivered to no one. The
            driver holds the actor handles, so it pulls after its barrier — one extra round
            trip per stage carrying a few kilobytes of JSON, against a shuffle that has just
            moved the data itself.

            Clearing on read is what makes a reused fleet actor's next stage report its own
            work rather than the previous stage's again.

            Args:
                plan: The draining query's plan id; `None` takes every query's documents.
                poison: That query's stage failed: refuse whatever its calls report here
                    later (`MetricsBuffer`).

            Returns:
                The documents, oldest first, then one with no operators holding the CPU the
                stage used outside them (`StageCpu`). Empty when this worker did nothing.
            """
            documents = self._metrics.drain(plan, poison)
            if plan is not None:
                rest = _stage_cpu().unreported(plan, documents)
                if rest:
                    documents.append(rest)
            return documents

        @ray.method(concurrency_group="control")
        def channel_evidence(self, plan: int, poison: bool = False) -> dict | None:
            """What query `plan`'s rounds here did to the credit window, then forgotten.

            Read after every stage of a query that learns, profiled or not, because it is
            what the next run's warm start learns from (`ShuffleSession.channel_evidence`).

            Args:
                plan: The query's plan id.
                poison: Its stage failed: refuse the rounds it finishes here later.

            Returns:
                The evidence, or `None` when this worker ran no round for it.
            """
            return self.session.channel_evidence(plan, poison)

        @ray.method(concurrency_group="control")
        def set_grant(self, credits: int, engine_config: str) -> None:
            """Re-grant this worker for the query about to borrow it.

            A worker is built from the grant of whichever query *spawned* it: its credit
            window (1 credit = 1 in-flight batch) and the `EngineConfig` every local
            `execute_plan` runs under (memory budget, morsel size, parallelism). A reused
            session fleet therefore ran every later query under the first query's grant —
            so a global `COUNT(*)` (granted 1 credit and a 1 MB budget, which is all it
            needs) left the 8-node join after it shuffling one batch at a time against a
            1 MB budget: measured 0.6 s -> 3.2 s on TPC-H sf10, same plan, same data.

            Re-granting in place is what makes the warm fleet *correct* to reuse. It is two
            attribute writes on the worker — no respawn, so it costs neither the placement
            group nor the Flight server bind, and it cannot fail to place (a fleet asks for
            the cluster's whole CPU capacity, so a respawn is exactly what one cannot do
            reliably while the fleet it replaces is still being reaped).
            """
            self.session.set_credits(credits)
            self._set_grant_config(engine_config)

        @ray.method(concurrency_group="control")
        def is_draining(self) -> bool:
            """Whether this worker has seen a spot-preemption notice (reclamation
            imminent). The driver consults this at a stage boundary to migrate the
            worker's shuffle output before it dies. Always `False` when the monitor
            was not started (the non-spot path), so the query is safe to call anywhere."""
            from batcher.carbonite.resilience import preemption_monitor

            return preemption_monitor().is_draining()

        def _set_grant_config(self, engine_config: str) -> None:
            """Install `engine_config` and derive the per-operation share once.

            Both figures change together and only on a (re-)grant, so `_map_config` is
            computed here rather than per map call: a shuffle's map stage is
            `workers x map_partition_multiplier` calls, and re-parsing the config in each of
            them is work on the hot path for a value that cannot have moved.
            """
            self._engine_config = engine_config
            self._map_config = self._share_of_envelope(engine_config)

        def _share_of_envelope(self, engine_config: str) -> str:
            """The engine config a **map** call runs under: the envelope, divided by concurrency.

            `_reduce_budget` below divides the shipped spill threshold for exactly this
            reason, and states it: the envelope is what *one* operation may hold, so a worker
            running several at once has to give each a share or the fleet's peak memory is
            multiplied by the concurrency. The map side was outside that argument only
            because it was not concurrent — `map_barrier` dealt one partition per actor at a
            time. It now deals `map_slots_per_worker()`, so a mapper's streaming partial
            state is as multiplied as a reducer's bucket, and gets the same share.

            The reduce reads the *shipped* config and divides the budget it takes out of it,
            so the two never divide the same number twice.

            Args:
                engine_config: The grant's engine config JSON, as shipped by the driver.

            Returns:
                The engine config JSON with `memory_budget_bytes` cut to this operation's
                share, or the config unchanged when there is nothing to divide (an unbounded
                budget, or a single-slot actor).
            """
            if self._concurrency <= 1:
                return engine_config
            budget, _sdir, _codec = _reduce_spill_opts(engine_config)
            if budget <= 0:
                return engine_config
            cfg = json.loads(engine_config)
            cfg["memory_budget_bytes"] = max(1, budget // self._concurrency)
            return json.dumps(cfg)

        def _reduce_budget(self) -> tuple[int, str | None, str | None]:
            """This worker's spill envelope, divided by the operations it runs at once.

            The shipped `memory_budget_bytes` is what **one** reduce may hold before it
            starts spilling, sized by the driver from the worker's share of its node's RAM.
            A worker that overlaps several reduces holds that many buckets at the same time,
            so the per-operation threshold has to be the worker's share divided by them —
            otherwise raising the concurrency quietly multiplies the fleet's peak memory by
            it, which is an OOM on the busiest node rather than a slower query.

            Dividing here rather than in `engine_config_json` keeps the two figures doing
            their own jobs: the envelope stays the honest per-worker *reservation* Ray packs
            nodes with, and only the spill threshold — the one thing the concurrency
            actually changes — is scaled. An unbounded budget (`0`) stays unbounded, since
            there is nothing to divide.
            """
            budget, sdir, codec = _reduce_spill_opts(self._engine_config)
            if budget > 0 and self._concurrency > 1:
                budget = max(1, budget // self._concurrency)
            return budget, sdir, codec

        def _node_output_share(self) -> int:
            """Half this worker's share of its node's RAM, divided by the calls it runs at once.

            The floor under a broadcast probe's output bound. `_reduce_budget` is the *spill*
            threshold, and the envelope sizes that from Carbonite's estimate of the query's
            footprint: a threshold an estimate under-shoots costs a spill, which is cheap. The
            output bound is not a spill threshold -- crossing it abandons the broadcast and
            re-runs the join as a co-partition shuffle of the probe side. On TPC-H sf1000 over
            eight 64 GB nodes it came out at a few megabytes (a 2.4 GB estimate divided by the
            actor's concurrency), every broadcast was abandoned, and q9 shuffled all of
            `lineitem` for 27 minutes before failing in the transport.

            The worker's share is its core grant over the node's cores, so several workers on
            one node do not each claim the node.
            """
            try:
                import psutil

                total = psutil.virtual_memory().total
            except Exception as exc:  # pragma: no cover - optional host probe
                note_suppressed("dist", "read node memory for a broadcast output floor", exc)
                return 0
            cores = max(1, int(available_cpu_count()))
            grant = json.loads(self._engine_config).get("parallelism") or cores
            share = min(1.0, float(grant) / cores)
            return int(total * 0.5 * share / max(1, self._concurrency))

        def _record_bucket_bytes(self, sizes: dict[int, int]) -> None:
            """Fold one map call's per-bucket byte counts into this plan's running totals.

            Locked because a worker may map several partitions at once, and a read-modify-
            write of a shared dict is not atomic under a threaded actor executor. The lock
            is held for a dict update per bucket, never across the publish itself.
            """
            with self._bucket_lock:
                plan = current_plan_id()
                if plan != self._bucket_bytes_plan:
                    self._bucket_bytes = {}
                    self._bucket_bytes_plan = plan
                for r, nbytes in sizes.items():
                    self._bucket_bytes[r] = self._bucket_bytes.get(r, 0) + nbytes

        @ray.method(concurrency_group="control")
        def published_bucket_bytes(self) -> dict[int, int]:
            """Bytes this mapper published per reducer bucket, over the whole map phase.

            Summed across every partition this worker mapped for the current plan — see
            `__init__` for why the last one alone is the wrong figure. Read by the driver
            after the map barrier, so every contributing call has already returned.
            """
            with self._bucket_lock:
                return dict(self._bucket_bytes)

        @ray.method(concurrency_group="control")
        def set_shm_peers(self, has_peer: bool) -> None:
            """Record whether another worker process shares this worker's node.

            Only the driver can know this: it is the one holding every worker's advertised
            address, and two workers share a node exactly when those addresses' hosts match.
            Set once per fleet, right after the addresses are collected. See
            `ShuffleSession._shm_mirror_ok` for what it turns off and what that is worth.
            """
            self.session.set_shm_peers(has_peer)

        def aligned_units(
            self, calls: list, held: dict, empties: dict, plan_id: int | None = None
        ) -> list:
            """Run key-range units in this worker: the aligned executor's work, leaseless.

            The body is `aligned.run.run_units_here`; see `_run_units` there for why a warm
            fleet runs it instead of plain tasks.
            """
            from batcher.dist.executors.aligned.run import run_units_here

            _use_plan(plan_id)
            return run_units_here(calls, held, empties)

        @ray.method(concurrency_group="control")
        def node_id(self) -> str:
            """The Ray node this worker's actor landed on — for locality routing and
            observing how well the placement group spread the fleet."""
            import ray

            return ray.get_runtime_context().get_node_id()

        def clear_plan(self, plan_id: int) -> None:
            """Evict every bucket this worker published for `plan_id`.

            The shuffle store is append-only until something evicts it, and until this was
            wired the *batch* path evicted nothing: `ShuffleSession.clear_plan` existed and
            was bound all the way through to Rust, with exactly one caller — a test. So a
            session-scoped fleet (`reuse_session_fleet`, on by default) accumulated every
            bucket of every stage of every query it ever served, until the node ran out of
            memory. Only the streaming pipeline released anything.
            """
            try:
                self.session.clear_plan(plan_id)
            finally:
                _forget_plan(plan_id)

        @ray.method(concurrency_group="control")
        def cancel_plan(self, plan_id: int) -> bool:
            """Stop this worker's native work for `plan_id` at its next morsel boundary.

            The driver's barrier stops waiting on a cancelled query, but `ray.cancel` does not
            interrupt an actor call already running, so a map fold or a reduce ran to its end
            and held its worker. The control group runs this beside the data calls it stops.

            Returns:
                Whether the plan's registration was there to cancel, which it always is: a
                cancel that arrives first opens it.
            """
            return engine().cancel_query(_plan_cancel_key(plan_id))

        def release_ticket(self, ticket: str) -> None:
            """Evict one published bucket, once the stage that reads it has finished.

            The finer-grained half of `clear_plan`: an adaptive query's stage `k` holds its
            buckets resident through stages `k+1..n` otherwise, which is the leak that
            exhausts memory *inside a single query* rather than across a session.
            """
            from batcher.carbonite.transfer.server import ShuffleTicket

            parts = [int(p) for p in str(ticket).split("/")]
            self.session.release(ShuffleTicket(*parts))

        @ray.method(concurrency_group="control")
        def partition_count(self) -> int:
            """How many buckets this worker still holds.

            The leak oracle, and the reason this is a permanent method rather than a test
            helper: a bucket leak has no symptom until the node dies, so the only way to
            test for it is to ask a live worker what it is still holding.
            """
            return self.session.partition_count

        def map_publish(
            self,
            map_ir,
            gk,
            aj,
            partition,
            n_keys,
            n_reducers,
            src=None,
            epoch=0,
            plan_id=None,
            stage_base=0,
        ) -> str:
            _use_plan(plan_id)
            nat = engine()
            from batcher.dist.executors.partition_io import (
                iter_partition_descriptor,
                native_partial_aggregate,
                streaming_partial_aggregate,
            )

            # `src` overrides the mapper id on recompute: a surviving worker
            # regenerates a lost worker's output, so it publishes under the
            # *original* src and the reducers' tickets still resolve. `epoch` rises on
            # each recompute so the fresh partition can't be confused with the stale
            # one a lost worker left under the previous epoch.
            src = self.id if src is None else src
            # Stream the partition through the map prefix + partial-aggregate one chunk at
            # a time, so the map side never materializes the whole partition or its whole
            # mapped output — the #1 distributed memory peak. Mergeable: the folded
            # per-chunk partials equal one partial over the whole partition.
            # A Parquet partition is read and folded by the engine's own workers in one call;
            # anything else, or a prefix the engine cannot stream, takes the chunked fold.
            partial = native_partial_aggregate(
                nat,
                map_ir,
                gk,
                aj,
                partition,
                self._map_config,
                on_metrics=self._metrics.sink(current_plan_id()),
                query_id=_call_cancel_key(),
            )
            if partial is None:
                partial = streaming_partial_aggregate(
                    nat,
                    map_ir,
                    gk,
                    aj,
                    iter_partition_descriptor(partition),
                    self._map_config,
                    # The buffer the driver drains after its barrier. Without it this map side
                    # measured every chunk and discarded all of it.
                    on_metrics=self._metrics.sink(current_plan_id()),
                    query_id=_call_cancel_key(),
                )
            if n_keys == 0:
                buckets = [[partial]]
            else:
                buckets = nat.partition_batches([partial], list(range(n_keys)), n_reducers)
            # Publish EVERY bucket, empty included: then a reducer's failed fetch can
            # only mean a lost worker, never a legitimately empty bucket — the clean
            # signal the recompute loop keys on. Record each bucket's bytes for
            # locality-aware reducer placement.
            sizes: dict[int, int] = {}
            for r in range(n_reducers):
                bucket = buckets[r] if r < len(buckets) else []
                # `publish` returns the byte count it had to compute anyway; asking
                # `total_logical_bytes` again here walked every bucket a **second** time,
                # under the GIL, on a worker running several map calls at once. Sampled on a
                # worker mid-query, that walk was 8.4% of the process's Python time.
                #
                # It is the *logical* size, deliberately, where the memory guards nearby use
                # `plan.types.retained_bytes`: this figure predicts what a reducer will
                # *pull over the wire*, and Arrow IPC writes only the rows a batch
                # addresses. A window's pinned parent costs this worker memory (which the
                # store's own cap governs) but costs the transfer nothing.
                sizes[r] = self.session.publish(_ticket(stage_base, src, r, epoch), bucket)
            self._record_bucket_bytes(sizes)
            return self.session.addr

        def replicate_buckets(
            self, primary_addr, src, n_buckets, stage=0, epoch=0, plan_id=None
        ) -> str:
            """Pull every bucket source `src` published on `primary_addr` and re-publish it
            here, under the *same* ticket — a second copy of that mapper's shuffle output.

            This is the core of recompute-free recovery. A reducer whose mapper is gone
            fetches the byte-identical copy from this worker instead of forcing the driver
            to re-read the source partition and re-run the map. It is also the spot-drain
            hand-off: a survivor pulls a doomed-but-still-alive worker's buckets, so a
            preemption notice costs one copy of (small, pre-aggregated) partial state
            rather than a full recompute of it.

            Returns this worker's address once **every** bucket is registered, and raises if
            any fetch failed. That all-or-nothing ack is load-bearing: an unregistered ticket
            reads back as an *empty* bucket rather than an error, so a reducer allowed to
            fall back to a half-filled replica would silently drop that mapper's rows. The
            driver therefore only advertises a replica whose ack it has in hand.
            """
            _use_plan(plan_id)
            return self.replicate_tickets(
                primary_addr, [_ticket(stage, src, r, epoch) for r in range(n_buckets)], plan_id
            )

        def replicate_tickets(self, primary_addr, tickets, plan_id=None) -> str:
            """Copy an explicit list of tickets from `primary_addr` onto this worker.

            The general form of `replicate_buckets`, which addresses a mapper's whole
            `(stage, src, *)` row. A combiner-tree node does not have one: an interior level
            publishes a *single* merged partial per task, at a `(stage, task, bucket)`
            coordinate that says nothing about the coordinates of the other tasks on the same
            worker. Naming the tickets is what lets an interior output be replicated at all,
            and it is the only thing the two callers differ on — the fetch, the republish and
            the all-or-nothing ack below are shared, which is why they live here.

            Returns this worker's address once **every** ticket is registered, and raises if
            any fetch failed, for the reason spelled out in `replicate_buckets`: an
            unregistered ticket reads back as an *empty* bucket rather than an error, so a
            half-filled replica would be a silent wrong answer rather than a failure.
            """
            _use_plan(plan_id)
            for ticket in tickets:
                # `required`: the primary published this ticket, so an absent one is lost
                # data, and copying it leniently would publish an *empty* replica that every
                # later reducer would trust as the bucket.
                self.session.publish(
                    ticket, self.session.fetch(primary_addr, ticket, required=True)
                )
            return self.session.addr

        def reduce_fetch(
            self,
            gk,
            aj,
            mapper_addrs,
            reducer_id,
            epochs=None,
            replicas=None,
            plan_id=None,
            stage_base=0,
        ):
            _use_plan(plan_id)
            # Fetch every mapper's partial *concurrently* and fold them into one running
            # merged state in Rust (bounded by the session's fan-in), instead of one
            # blocking round-trip per mapper. The reducer holds one merged partial (sized
            # by the group count) plus at most `fan_in` in-flight fetches — memory
            # independent of the mapper count, so the shuffle scales to a wide cluster.
            # `combine` is associative, so the concurrent fold equals a serial one.
            # `epochs` maps a recomputed source to its current epoch (default 0) so the
            # fetch resolves the fresh partition, never a lost worker's stale one.
            # `replicas[src]` are the peers holding a copy of that mapper's bucket: the
            # gather falls over to one when the primary is unreachable, so a lost worker
            # costs a re-fetch and no recovery round at all. Only when *every* copy is gone
            # is the source reported retryable, and the driver recomputes + retries; a fatal
            # fault propagates and fails the query fast.
            epochs = epochs or {}
            sources = [
                (addr, _ticket(stage_base, src, reducer_id, epochs.get(src, 0)))
                for src, addr in enumerate(mapper_addrs)
            ]
            budget, _sdir, _codec = self._reduce_budget()
            if budget > 0:
                # Bounded reduce: never assemble the whole bucket in RAM (a high-cardinality
                # bucket would OOM the in-memory fold). Stage each mapper's partial to disk
                # (fan-in-bounded) and merge in memory when it fits the envelope, else
                # grace-partition out of core — the flight arm of "spill, never crash".
                return self._bounded_reduce(gk, aj, sources, replicas)
            payload, unreachable = self.session.gather_combine(
                gk, aj, sources, finalize=True, replicas=replicas
            )
            if unreachable:
                return ("retry", _lost(unreachable))
            return ("ok", payload)

        def _bounded_reduce(self, gk, aj, sources, replicas):
            """Memory-bounded aggregate reduce: spill each mapper's partial to disk (never
            holding the whole assembled bucket), then merge in memory if it fits the budget
            or grace-partition out of core if not. Result-identical to `gather_combine`."""
            import os
            import shutil

            from batcher.dist.shuffle_io import read_ipc

            nat = engine()
            budget, sdir, codec = self._reduce_budget()
            work = _reduce_work_dir("bc_flight_reduce_", sdir)
            try:
                paths, unreachable = self.session.gather_to_files(sources, work, replicas=replicas)
                if unreachable:
                    return ("retry", _lost(unreachable))
                if not paths:
                    return ("ok", None)
                # On-disk IPC is uncompressed here, so its size ≈ the in-memory partials: when
                # the whole bucket fits the envelope, fold it in memory (bounded, one file at a
                # time); otherwise grace-partition the merge out of core.
                on_disk = sum(os.path.getsize(p) for p in paths if os.path.exists(p))
                if on_disk <= budget:
                    running = None
                    for p in paths:
                        # Drop 0-row partials, not just absent files. An empty bucket is the
                        # identity for `combine` (mergeable algebra), so folding one in cannot
                        # change the answer -- but it does put a 0-row batch into the
                        # concatenation `combine` performs, and a staged empty batch read back
                        # from `gather_to_files` reaches the bulk string-concat path with an
                        # offset window it cannot honor:
                        #
                        #     panicked at bc-runtime/src/gather.rs:147
                        #     range start index 18446744073520397944 out of range for slice of
                        #     length 0
                        #
                        # (that index is a negative `i32` offset widened to `usize`.) The
                        # guard was invisible while a keyed aggregate ran one reducer per
                        # measured 4M groups, because a shuffle that coarse rarely produces an
                        # empty bucket at all; flooring the reducer count at the worker count
                        # makes empty buckets ordinary. Skipping them is right on its own
                        # terms -- an empty partial is pure work -- and it is not a fix for
                        # the concat itself, which should not accept the array either.
                        batch = [b for b in read_ipc(p) if b.num_rows]
                        if not batch:
                            continue
                        merged = batch if running is None else [running, *batch]
                        running = nat.combine(gk, aj, merged)
                    result = (
                        nat.combine_finalize(gk, aj, [running]) if running is not None else None
                    )
                else:
                    result = nat.combine_finalize_spilling(gk, aj, paths, budget, work, codec)
                return ("ok", result if (result is not None and result.num_rows) else None)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        def reduce_fetch_publish(
            self,
            gk,
            aj,
            mapper_addrs,
            reducer_id,
            epochs=None,
            replicas=None,
            plan_id=None,
            result_stage=_RESULT_STAGE,
            stage_base=0,
        ):
            """Like `reduce_fetch`, but PUBLISH the finalized result on this worker's own
            Flight server and return only a `(addr, ticket, rows, schema)` handle.

            This keeps the stage's output partitioned on the workers — the adaptive
            executor scans it in place for the next stage instead of pulling every
            reducer's result back to the driver. The status protocol is unchanged
            (`"retry"` on a lost mapper), so it composes with the recovery loop.
            """
            _use_plan(plan_id)
            status, payload = self.reduce_fetch(
                gk, aj, mapper_addrs, reducer_id, epochs, replicas, None, stage_base
            )
            if status != "ok":
                return (status, payload)  # retry: `payload` carries the unreachable mappers
            return self._publish_result(
                status, None if payload is None else [payload], reducer_id, result_stage
            )

        def combine_publish(self, gk, aj, sources, out_ticket, replicas=None):
            # One interior node of the combiner tree: merge <= fan_in upstream
            # partials and republish the result for the next level to fetch.
            # `replicas` is positional over `sources` (see `_combine_sources`); it is
            # populated only at the leaf level, since a combiner's own output is
            # published on one node and never replicated.
            running = _combine_sources(self.session, gk, aj, sources, replicas)
            self.session.publish(out_ticket, [running] if running is not None else [])
            return self.session.addr

        def combine_finalize_fetch(self, gk, aj, sources, replicas=None):
            # The tree root for one bucket: merge the last <= fan_in partials and
            # finalize to output rows.
            nat = engine()
            running = _combine_sources(self.session, gk, aj, sources, replicas)
            return None if running is None else nat.combine_finalize(gk, aj, [running])

        def combine_finalize_publish(
            self, gk, aj, sources, replicas=None, reducer_id=0, result_stage=_RESULT_STAGE
        ):
            """Like `combine_finalize_fetch`, but PUBLISH the bucket and return a handle.

            The tree root's twin of `reduce_fetch_publish`, and the reason the two now exist
            in parallel is that the flat reduce could keep its output on the workers and the
            tree could not — so an aggregate wide enough to need a combiner tree, which is
            every aggregate on a fleet past `shuffle_fan_in` workers, pulled its whole result
            back through the driver. On a group-by whose output is large that is a serial
            single-node stage in the middle of a distributed query, and it does not shrink as
            workers are added: measured on a 150M-group `GROUP BY` at TPC-H sf100, the query
            flattened at ~7.5s from 16 workers to 64 while the flat-reduce arm below it was
            still scaling.

            Returns `("ok", handle)` so it composes with `_publish_result`'s empty-bucket
            rule — an empty bucket publishes nothing and yields no handle, which is a hang
            rather than a wrong answer if it is ever skipped.
            """
            out = self.combine_finalize_fetch(gk, aj, sources, replicas)
            return self._publish_result(
                "ok", None if out is None else [out], reducer_id, result_stage
            )

        def _gather_and_run(self, plan_ir, addrs, reducer_id, epochs, replicas, stage):
            """Fetch this reducer's bucket from every mapper, concatenate, run `plan_ir`.

            The shape every *row-preserving* reduce has: the operator needs its bucket's raw
            rows whole (a window partition must be ranked complete, a key range must be
            sorted complete), so the reducer holds the bucket — which shrinks as workers are
            added — and the only thing that varies between them is the IR it then runs.

            A mapper that is gone is served from a replica; a source whose every copy is lost
            comes back as `("retry", lost)` for the driver to recompute and retry.
            """
            epochs = epochs or {}
            sources = [
                (addr, _ticket(stage, src, reducer_id, epochs.get(src, 0)))
                for src, addr in enumerate(addrs)
            ]
            rows, unreachable = self.session.gather_concat(sources, replicas=replicas)
            if unreachable:
                return ("retry", _lost(unreachable))
            if not rows:
                return ("ok", None)
            return ("ok", self._run(plan_ir, [rows]))

        def _publish_result(self, status, batches, reducer_id, result_stage):
            """Turn a reduce's `("ok", batches)` into `("ok", handle)`, published here.

            Every `*_publish` variant ends this way, and the one subtle line is the same in
            all of them: **an empty bucket publishes nothing and yields no handle.** It
            contributes no rows to the relation, and a zero-row partition is not merely
            pointless to serve — the Flight encoder emits no data message for it, so a reader
            blocks until the fetch idle timeout (60s) and then reports the perfectly healthy
            worker holding it as unreachable. Stating that rule once is the point of this
            helper; it was written out four times, and it is a *hang*, not a wrong answer.

            A non-"ok" status passes straight through, so the caller composes with the same
            recovery loop as the non-publishing reduce.
            """
            if status != "ok":
                return (status, batches)  # retry: `batches` carries the unreachable mappers
            live = [b for b in (batches or []) if b.num_rows > 0]
            if not live:
                return ("ok", None)
            ticket = _ticket(result_stage, self.id, reducer_id)
            self.session.publish(ticket, live)
            rows = sum(b.num_rows for b in live)
            return ("ok", (self.session.addr, ticket, rows, live[0].schema))

        def map_publish_raw(
            self,
            sub_ir,
            key_names,
            partition,
            n_buckets,
            stage,
            src=None,
            epoch=0,
            plan_id=None,
            skew=None,
        ) -> str:
            _use_plan(plan_id)
            nat = engine()
            from batcher.dist.executors.partition_io import (
                iter_partition_descriptor,
                streaming_map_buckets,
            )

            # `src` overrides the mapper id on recompute (a survivor regenerates a
            # lost worker's side). `epoch` rises on each recompute so the fresh partition
            # is published under a new ticket and a zombie worker's stale one can never be
            # read — the same fence the aggregate's `map_publish` carries. Publish EVERY
            # bucket, empty included, so a reducer's failed fetch means a lost worker, not
            # an empty bucket.
            src = self.id if src is None else src
            # Stream the partition through the map prefix and the hash a chunk at a time, as
            # the aggregate's `map_publish` does. Reading it whole held three things at once —
            # the partition, its entire mapped output, and the second full copy
            # `partition_batches` gathers into — and this is the path the memory envelope does
            # not cover: `memory_budget_bytes` bounds allocations inside `execute_plan`, not
            # what the worker keeps afterwards. That gap is what OOM-kills a shuffle worker
            # (BENCHMARK_RESULTS.md, sf10 q5), and at sf100 it killed two of them on TPC-H q9.
            #
            # `skew` is `(hot_keys, salt_count, replicate)` when the driver measured a hot join
            # key, spreading that key across sub-buckets instead of piling it on one reducer.
            # `None` (the default, and every non-join shuffle) hashes exactly as before.
            hot, salt, replicate = skew or ((), 0, False)
            buckets = streaming_map_buckets(
                nat,
                sub_ir,
                key_names,
                iter_partition_descriptor(partition),
                n_buckets,
                self._engine_config,
                hot_keys=hot,
                salt_count=salt,
                replicate=replicate,
                query_id=_call_cancel_key(),
            )
            for r in range(n_buckets):
                self.session.publish(
                    _ticket(stage, src, r, epoch), buckets[r] if r < len(buckets) else []
                )
                # `publish` is synchronous and moves the batches into the store's own
                # `Vec<RecordBatch>`, so the mapper's reference is redundant the moment it
                # returns. Dropping it here means the peak is one bucket past what the
                # store already holds, instead of every bucket until the last is sent.
                if r < len(buckets):
                    buckets[r] = []
            return self.session.addr

        def heavy_hitters(self, sub_ir, key_name, partition, fraction, plan_id=None):
            """This split's heavy-hitter values of `key_name`, with its row count.

            The join-skew detection pre-pass: each worker runs Misra-Gries over its **own**
            split (the data is never read on the driver) and the driver sums the local counts
            to decide which values clear `fraction` of the side globally. Approximate: a
            Misra-Gries count is a lower bound, over a bounded sample of the split
            (`skew.sample_heavy_hitters`), and salting is result-preserving either way, so a
            miss costs a hot reducer and an extra key a little fan-out, never a row.
            """
            _use_plan(plan_id)
            from batcher.dist.executors.partition_io import iter_partition_descriptor
            from batcher.dist.skew import sample_heavy_hitters

            # A bounded, streamed sample, never the whole split held at once.
            return sample_heavy_hitters(
                engine(),
                sub_ir,
                key_name,
                iter_partition_descriptor(partition),
                fraction,
                self._engine_config,
            )

        def map_publish_join(
            self,
            left,
            right,
            n_buckets,
            src=None,
            epoch=0,
            plan_id=None,
            stage_base=0,
            skew=None,
        ) -> str:
            """Publish BOTH sides of one join source partition in a single actor call.

            `left`/`right` are each `(sub_ir, key_names, partition)`.

            `skew` is `(hot_keys, salt_count)` when the driver measured a hot join key. The
            two sides take it with opposite `replicate`: the probe (left) side sends each hot
            row to ONE of the key's sub-buckets, the build (right) side sends every hot row to
            ALL of them, so each salted reducer holds the whole build side for that key and
            its local join is complete. That asymmetry is the whole mechanism, which is why it
            is applied here — where both sides are published together — rather than left to
            two independent call sites to keep consistent.

            A join mapper must land its left (stage 0) *and* right (stage 1) buckets before
            any reducer fetches them. Issuing the two `map_publish_raw` calls separately and
            awaiting only the second one silently swallowed a left-side failure: the barrier
            saw the right side's address come back, declared the mapper healthy, and then every
            reducer failed to fetch its stage-0 ticket — so a deterministic application error
            surfaced, three retries later, as a phantom "unreachable worker". One call means
            one `ObjectRef`, so either side's exception propagates to the barrier as the error
            it actually is.
            """
            _use_plan(plan_id)
            hot, salt = skew or ((), 0)
            self.map_publish_raw(
                left[0],
                left[1],
                left[2],
                n_buckets,
                stage_base,
                src,
                epoch,
                plan_id,
                (hot, salt, False),
            )
            return self.map_publish_raw(
                right[0],
                right[1],
                right[2],
                n_buckets,
                stage_base + 1,
                src,
                epoch,
                plan_id,
                (hot, salt, True),
            )

        def reduce_window(
            self, win_ir, addrs, reducer_id, epochs=None, replicas=None, plan_id=None, stage=0
        ):
            _use_plan(plan_id)
            return self._gather_and_run(win_ir, addrs, reducer_id, epochs, replicas, stage)

        def reduce_window_publish(
            self,
            win_ir,
            addrs,
            reducer_id,
            epochs=None,
            replicas=None,
            plan_id=None,
            stage=0,
            result_stage=_RESULT_STAGE,
        ):
            """Like `reduce_window`, but PUBLISH this bucket's rows on the worker's own
            Flight server and hand back only an `(addr, ticket, rows, schema)` handle.

            Serves both operators that ride the keyed row shuffle — a partitioned window and
            a keyed dedup — and both are (near-)row-preserving, so what the collect it
            replaces costs is the size of the relation on one node rather than the size of a
            summary. Bucket order is irrelevant to either result, which is a multiset.

            The status protocol is `reduce_window`'s, so it composes with the same recovery
            loop: `("retry", unreachable)` on a lost mapper, `("ok", None)` for an empty
            bucket (nothing to publish, and a zero-row Flight partition would hang a reader
            until the fetch idle timeout — see `reduce_join_publish`).
            """
            _use_plan(plan_id)
            status, batches = self.reduce_window(
                win_ir, addrs, reducer_id, epochs, replicas, plan_id, stage
            )
            return self._publish_result(status, batches, reducer_id, result_stage)

        def reduce_join(
            self,
            join_ir,
            addrs,
            reducer_id,
            left_empty,
            right_empty,
            gk=None,
            aj=None,
            finalize=True,
            epochs=None,
            replicas=None,
            plan_id=None,
            stage_base=0,
        ):
            import functools

            _use_plan(plan_id)
            nat = engine()
            # `left_empty`/`right_empty` are 0-row RecordBatches, not schemas — the driver's
            # `probe()` runs each side's sub-plan over an empty input and sends the batch it
            # gets back, so a bucket missing one side still has something schema-bearing to
            # null-extend from. They were once called `*_schema`, and the spilling branch
            # below duly handed them to a parameter typed `pa.Schema`: every multi-way join
            # whose reduce spilled died on `Schema must be an instance of pyarrow.Schema`,
            # and the recovery loop reported it as four unreachable workers.
            # A join needs its bucket's whole left and right side, so it holds them
            # both (memory = the bucket's data, which shrinks as workers grow). Fetch
            # every mapper's left (stage 0) and right (stage 1) side concurrently, falling
            # over to a replica of any mapper that is gone and tracking the sources whose
            # every copy is lost, so the driver can recompute and retry. Both sides of a
            # source live on the same worker, so one `replicas` list covers them both.
            epochs = epochs or {}
            left_sources = [
                (addr, _ticket(stage_base, src, reducer_id, epochs.get(src, 0)))
                for src, addr in enumerate(addrs)
            ]
            right_sources = [
                (addr, _ticket(stage_base + 1, src, reducer_id, epochs.get(src, 0)))
                for src, addr in enumerate(addrs)
            ]
            budget, _sdir, _codec = self._reduce_budget()
            if budget > 0:
                # Bounded join reduce: never assemble both whole sides in RAM. A skewed or
                # high-cardinality bucket would OOM the in-memory gather + build (the flight
                # arm of the sf10 q5 worker death). Stage each side to disk (fan-in bounded)
                # and join co-partitioned sub-bucket pairs one at a time — symmetric with the
                # aggregate reduce's `_bounded_reduce`, the flight arm of "spill, never crash".
                return self._bounded_reduce_join(
                    join_ir,
                    left_sources,
                    right_sources,
                    left_empty,
                    right_empty,
                    gk,
                    aj,
                    finalize,
                    replicas,
                )
            # The two sides are independent streams from the same peers, so fetch them at
            # the same time rather than draining the left before dialing the right. Each
            # `gather_concat` drops the GIL and blocks on the shared Rust runtime, so two
            # Python threads genuinely overlap the transfers; serially, the right side's
            # round-trips were dead time on a link the left side had already finished with.
            gather = functools.partial(self.session.gather_concat, replicas=replicas)
            with futures.ThreadPoolExecutor(max_workers=2) as pool:
                l_fut = pool.submit(gather, left_sources)
                r_fut = pool.submit(gather, right_sources)
                left, lost_left = l_fut.result()
                right, lost_right = r_fut.result()
            unreachable = sorted(set(lost_left) | set(lost_right))
            if unreachable:
                return ("retry", _lost(unreachable))
            if not left and not right:
                return ("ok", None)
            # Schema-bearing empties so an outer join can null-extend the missing side.
            relations = [left or [left_empty], right or [right_empty]]
            if gk is not None:
                # Fused post-join aggregate (only a small bucket leaves the worker — the
                # full join never reaches the driver). `finalize=True` when group keys ⊇
                # join key (each group is whole in this bucket, so finalize here; driver
                # concatenates disjoint groups); `finalize=False` otherwise (a group spans
                # buckets, so emit PARTIAL state and let the driver `combine_finalize`).
                #
                # Run the join and the fold in ONE native call: the join's output is the
                # reducer's largest object by far (TPC-H sf10: 3.75M rows / ~106 MB) and is
                # consumed immediately by the aggregate, so handing it back to Python only
                # to pass it straight into the next FFI call built a Python mirror of it for
                # nothing. Same plan, same fold — a bit-identical partial.
                out = nat.execute_plan_aggregated(
                    join_ir, relations, gk, aj, self._engine_config, finalize, _call_cancel_key()
                )
                return ("ok", [out] if out is not None else [])
            joined = self._run(join_ir, relations)
            return ("ok", joined)

        def _bounded_reduce_join(
            self,
            join_ir,
            left_sources,
            right_sources,
            left_empty,
            right_empty,
            gk,
            aj,
            finalize,
            replicas,
        ):
            """Memory-bounded join reduce: stage each mapper's left and right bucket to disk
            (never holding the whole assembled bucket), then join co-partitioned sub-bucket
            pairs one pair at a time. Peak memory is one sub-bucket pair, not the whole
            (possibly skewed) bucket — result-identical to `gather_concat` + `execute_plan`.

            The join analogue of `_bounded_reduce`: it wires the two out-of-core primitives
            that already exist — `session.gather_to_files` (never assembles the bucket in RAM)
            and `reduce_join_paths_spilling` (re-partitions on disk, joins one pair at a
            time) — which the flight join path had left unconnected, so its reducer built the
            whole bucket in RAM regardless of the memory envelope."""
            import functools
            import json
            import os
            import shutil

            from batcher.dist.spill_breakers.join import reduce_join_paths_spilling

            nat = engine()
            budget, sdir, _codec = self._reduce_budget()
            spec = json.loads(join_ir)
            left_keys = list(spec.get("left_keys", []))
            right_keys = list(spec.get("right_keys", []))
            work = _reduce_work_dir("bc_flight_joinreduce_", sdir)
            try:
                # Stage the two sides concurrently, each into its own subdir so the two
                # `gather_to_files` waves cannot collide on a ticket-named file, and each
                # dropping the GIL on the shared Rust runtime so the transfers overlap.
                left_dir = os.path.join(work, "L")
                right_dir = os.path.join(work, "R")
                os.mkdir(left_dir)
                os.mkdir(right_dir)
                l_gather = functools.partial(
                    self.session.gather_to_files, spill_dir=left_dir, replicas=replicas
                )
                r_gather = functools.partial(
                    self.session.gather_to_files, spill_dir=right_dir, replicas=replicas
                )
                with futures.ThreadPoolExecutor(max_workers=2) as pool:
                    l_fut = pool.submit(l_gather, left_sources)
                    r_fut = pool.submit(r_gather, right_sources)
                    left_paths, lost_left = l_fut.result()
                    right_paths, lost_right = r_fut.result()
                unreachable = sorted(set(lost_left) | set(lost_right))
                if unreachable:
                    return ("retry", _lost(unreachable))
                if not left_paths and not right_paths:
                    return ("ok", None)
                # Join in memory when the staged bucket fits the envelope, exactly as the
                # aggregate's `_bounded_reduce` folds in memory when its partials do. Without
                # this the bounded path grace-partitioned *every* bucket: fetch to disk, read
                # it back, re-partition it to disk, read that back, then join — three disk
                # passes for a bucket that fitted memory all along. On TPC-H sf100 q3 that is
                # a ten-second plateau in the middle of a twenty-three-second query, sitting at
                # one core per node with the network carrying 2 MB/s. Neither CPU-bound nor
                # network-bound: waiting on a disk round trip it did not need.
                #
                # Staging first and deciding after is deliberate, and is what the aggregate
                # does too — the size is not known until the fetch has happened, and it is the
                # fetch that has to stay bounded.
                from batcher.dist.shuffle_io import read_ipc

                on_disk = sum(
                    os.path.getsize(p) for p in (*left_paths, *right_paths) if os.path.exists(p)
                )
                if on_disk <= budget:
                    left = [b for p in left_paths for b in read_ipc(p)]
                    right = [b for p in right_paths for b in read_ipc(p)]
                    # Schema-bearing empties so an outer join still null-extends, as the
                    # unbounded path's `relations` does.
                    joined = self._run(join_ir, [left or [left_empty], right or [right_empty]])
                else:
                    joined = reduce_join_paths_spilling(
                        join_ir,
                        left_keys,
                        right_keys,
                        left_paths,
                        right_paths,
                        work,
                        _JOIN_REDUCE_SUBBUCKETS,
                        self._engine_config,
                        left_empty.schema,
                        right_empty.schema,
                    )
                if gk is not None:
                    # Fused post-join aggregate: fold the bounded join output into partial
                    # state (finalize only when each group is whole in this bucket), so only
                    # the small aggregate — never the join output — leaves the worker.
                    # Bit-identical to `execute_plan_aggregated` (join → partial → finalize?).
                    if not joined:
                        return ("ok", [])
                    partial = nat.partial_aggregate(gk, aj, joined)
                    out = nat.combine_finalize(gk, aj, [partial]) if finalize else partial
                    return ("ok", [out] if out is not None else [])
                return ("ok", joined)
            finally:
                shutil.rmtree(work, ignore_errors=True)

        def reduce_join_publish(
            self,
            join_ir,
            addrs,
            reducer_id,
            left_empty,
            right_empty,
            epochs=None,
            replicas=None,
            plan_id=None,
            result_stage=_RESULT_STAGE,
            stage_base=0,
        ):
            """Like `reduce_join`, but PUBLISH this bucket's joined rows on the worker's own
            Flight server and hand back only an `(addr, ticket, rows, schema)` handle.

            The join analogue of `reduce_fetch_publish`, and what lets a *multi-join* query
            run without a driver round-trip per join. Previously every intermediate join
            collected its whole output to the driver, which then re-partitioned it back out
            to the workers for the next join — so a 6-table query moved every intermediate
            twice through one process (TPC-H q5 sf1 pushed 12M then 18M rows through the
            driver for a 5-row answer, and at sf10 it OOM-killed the node). Keeping the
            bucket where it was computed means the next stage's mappers fetch it
            shared-nothing, straight from the holding actor.

            The status protocol is `reduce_join`'s, so it composes with the same recovery
            loop: `("retry", unreachable)` on a lost mapper, `("ok", None)` for an empty
            bucket (nothing to publish).
            """
            _use_plan(plan_id)
            status, batches = self.reduce_join(
                join_ir,
                addrs,
                reducer_id,
                left_empty,
                right_empty,
                None,
                None,
                True,
                epochs,
                replicas,
                plan_id,
                stage_base,
            )
            # An empty bucket yields no handle (see `_publish_result`); the join's probe
            # schema, not an empty bucket, is what carries the schema downstream.
            return self._publish_result(status, batches, reducer_id, result_stage)

        def broadcast_probe_join(
            self,
            probe_ir,
            join_ir,
            partition,
            build_side,
            gk=None,
            aj=None,
            plan_id=None,
            publish=False,
            result_stage=_RESULT_STAGE,
            probe_id=0,
        ):
            """Join this worker's own probe split against a **replicated** build side.

            The map-only counterpart of `reduce_join`, and the reason it exists: a join whose
            build side fits the broadcast budget needs no exchange at all. `reduce_join` moves
            *both* sides across the network to co-partition them, which for a fact table joined
            to a dimension means shuffling the fact — the very thing the broadcast strategy is
            chosen to avoid. Here the small side arrives once per worker and the large side
            never moves.

            Correct for exactly `plan.distribution.BROADCAST_SAFE_JOINS`: every probe row lands
            on one worker and sees the *whole* build side, so its match set is complete and the
            union over workers is the join, with nothing duplicated and nothing missed. RIGHT
            and FULL are excluded because a build row's matched-ness is a global question no
            single worker can answer.

            The split is streamed a chunk at a time past the resident build side, so peak
            memory is the build side plus one chunk plus its output — never the whole split.

            `gk`/`aj` fold a **partial** aggregate into each probe task. Groups are not
            co-partitioned here (there is no shuffle to co-partition them), so this is always
            a partial the driver must `combine_finalize` — unlike `reduce_join`, which may
            finalize locally because its bucket holds whole groups.

            Returns the joined batches, or with `publish` an `(addr, ticket, rows, schema)`
            handle to the rows left on this worker.
            """
            _use_plan(plan_id)
            nat = engine()
            from batcher.dist.executors.partition_io import iter_partition_descriptor
            from batcher.dist.flight_broadcast import stream_probe_join

            out = stream_probe_join(
                nat,
                probe_ir,
                join_ir,
                iter_partition_descriptor(partition),
                build_side,
                self._engine_config,
                gk,
                aj,
                # Same buffer `_run` fills, drained by the driver after its barrier. Without
                # it this actor measured every chunk it joined and discarded all of it.
                on_metrics=self._metrics.sink(current_plan_id()),
                # This worker's own per-operation grant, so the bound tracks the fan-out and
                # the actor's concurrency -- but never below its share of the node's RAM.
                output_budget=max(self._reduce_budget()[0], self._node_output_share()),
            )
            if not publish:
                return out
            # An empty split publishes nothing: the Flight encoder emits no data message for a
            # zero-row partition, so a reader would block to its idle timeout and then report
            # this perfectly healthy worker as unreachable (see `reduce_join_publish`).
            out = [b for b in out if b.num_rows > 0]
            if not out:
                return None
            ticket = _ticket(result_stage, self.id, probe_id)
            self.session.publish(ticket, out)
            return (self.session.addr, ticket, sum(b.num_rows for b in out), out[0].schema)

        def local_topn(self, plan_ir, partition, merge_ir=None, plan_id=None):
            """Run `plan_ir` (the map prefix + sort + limit) on this worker's own split and
            return its local top-N rows — no shuffle. For a top-N (`ORDER BY ... LIMIT k`)
            the global answer is the top-N of the union of per-worker top-Ns, so each
            worker reads its split, applies the single-node top-N heap, and ships only k
            rows; the driver merges. Reads the split directly (never on the driver).

            With `merge_ir` (the same sort+limit over the projected output schema the driver
            merges with), the split is folded through the heap a **chunk at a time**, so peak
            memory is one chunk plus `k` rows instead of the whole split — the same fold the
            aggregate map side already uses. Reading the split whole made a worker hold ~125M
            rows at 1B scale just to pick 100: ~25 GB, an OOM-killed actor, and 130 s for a
            100-row answer.
            """
            _use_plan(plan_id)
            nat = engine()
            from batcher.dist.executors.partition_io import (
                iter_partition_descriptor,
                read_partition_descriptor,
                streaming_topn,
            )

            if merge_ir is None:  # legacy call: materialize (kept so an older driver still works)
                return nat.execute_plan(
                    plan_ir, [read_partition_descriptor(partition)], self._engine_config
                )
            return streaming_topn(
                nat, plan_ir, merge_ir, iter_partition_descriptor(partition), self._engine_config
            )

        def sample_quantiles(self, map_ir, key_name, probs, partition, plan_id=None):
            """Sample this split's leading-key distribution as a small quantile grid.

            Each worker samples its *own* split — the input is never read on the
            driver. The grid (a few floats) plus the row count go back; the driver
            merges them into range boundaries. Stateless w.r.t. the shuffle session.
            """
            _use_plan(plan_id)
            nat = engine()
            from batcher.dist.executors.partition_io import (
                read_partition_descriptor,
                sample_key_grid,
            )

            rows = nat.execute_plan(
                map_ir, [read_partition_descriptor(partition)], self._engine_config
            )
            n = sum(b.num_rows for b in rows)
            if n == 0:
                return ([], 0)
            return (sample_key_grid(rows, key_name, list(probs)), n)

        def range_publish(
            self,
            map_ir,
            key_name,
            boundaries,
            n_buckets,
            nulls_first,
            desc,
            partition,
            src=None,
            epoch=0,
            plan_id=None,
            stage_base=0,
            hot_bucket=-1,
            subs=0,
            n_mappers=1,
        ) -> str:
            """Range-partition this split's rows by `boundaries` and publish each bucket.

            Bucket b holds keys in `(boundaries[b-1], boundaries[b]]` so the buckets
            are globally ordered; equal keys never span a boundary (boundaries are
            deduplicated on the driver and `searchsorted(side="right")` is used), so
            the per-bucket sorts concatenate to a globally sorted result. Nulls go to
            the bucket that lands at the correct end of the *final* (post-`desc`)
            concatenation, so they sort first/last exactly as single-node would.

            `epoch` rises on each recompute, so a regenerated bucket is published under a
            fresh ticket and a zombie worker's stale one can never be read.

            `hot_bucket`/`subs` spread one dominant key value across several buckets. A range
            partition otherwise has to keep equal keys together, so that value pins its whole
            share on one reducer however wide the shuffle is — the busiest bucket simply
            stops shrinking as workers are added. Splitting is sound because those rows all
            tie, and `hot_sub_bucket` lays the pieces out by mapper id so the driver's
            ordered concatenation still reads them in mapper order. See `plan_hot_split`.

            **Opt-in, and the global window must not opt in.** The split is sound for a
            consumer that only concatenates its buckets. A ranking window is not one: `rank`
            and `dense_rank` must give tied rows the same value, which a bucket holding
            only some of them cannot know. The window path leaves these at their defaults
            and gets the unsplit partition.
            """
            _use_plan(plan_id)
            from batcher.dist.executors.partition_io import (
                bucketize,
                hot_sub_bucket,
                read_partition_descriptor,
                split_hot_bucket,
            )

            src = self.id if src is None else src
            rows = self._run(map_ir, [read_partition_descriptor(partition)])
            buckets = bucketize(rows, key_name, boundaries, n_buckets, nulls_first, desc)
            if hot_bucket >= 0 and subs > 1:
                buckets = split_hot_bucket(
                    buckets, hot_bucket, subs, hot_sub_bucket(src, n_mappers, subs, desc)
                )
            n_buckets = len(buckets)
            # Publish EVERY bucket (empty included) so a reducer's failed fetch means
            # a lost worker, not an empty bucket — the recompute loop's clean signal.
            for r in range(n_buckets):
                self.session.publish(_ticket(stage_base, src, r, epoch), buckets[r])
            return self.session.addr

        def sort_reduce(
            self,
            sort_ir,
            addrs,
            reducer_id,
            epochs=None,
            replicas=None,
            plan_id=None,
            stage_base=0,
        ):
            # This reducer owns one contiguous key range, so its bucket is globally ordered
            # relative to the others and the driver's final concat needs no merge. The fetch
            # and recovery are `_gather_and_run`'s, shared with the window reduce.
            _use_plan(plan_id)
            return self._gather_and_run(sort_ir, addrs, reducer_id, epochs, replicas, stage_base)

        def sort_reduce_publish(
            self,
            sort_ir,
            addrs,
            reducer_id,
            epochs=None,
            replicas=None,
            plan_id=None,
            stage_base=0,
            result_stage=_RESULT_STAGE,
        ):
            """Like `sort_reduce`, but PUBLISH this range bucket's sorted rows on the
            worker's own Flight server and hand back only an `(addr, ticket, rows, schema)`
            handle.

            The sort analogue of `reduce_join_publish`. A sort is row-preserving, so
            collecting its buckets is the whole relation through one process; the driver
            instead keeps the handles **in range order**, which is the sorted order, and the
            next stage (or the caller's iteration) reads one bucket at a time.

            The status protocol is `sort_reduce`'s, so it composes with the same recovery
            loop: `("retry", unreachable)` on a lost mapper, `("ok", None)` for an empty
            range (nothing to publish).
            """
            _use_plan(plan_id)
            status, batches = self.sort_reduce(
                sort_ir, addrs, reducer_id, epochs, replicas, plan_id, stage_base
            )
            return self._publish_result(status, batches, reducer_id, result_stage)

except ImportError:  # pragma: no cover - ray optional
    _FlightWorker = None  # type: ignore


def _connections_per_peer(dc) -> int:
    """How many TCP flows a consumer opens to one peer, floored at the node's rail count.

    A striped fetch can only use as many paths as it has flows: four connections on an
    eight-rail node leave half the fabric unused however the routing hashes them, because
    there are not enough flows to hash. The configured value is a floor rather than a
    ceiling here — it was chosen against a NIC count, not against this node's rails — and a
    node with no readable rail map keeps exactly the configured number.
    """
    from batcher._internal.hardware.fabric.rails import rail_summary

    configured = int(dc.flight_connections_per_peer or 0)
    try:
        rails = int(rail_summary().get("loaded_rails", 0))
    except Exception as exc:  # a transport hint must never fail a worker's startup
        note_suppressed("dist", "read the node's rail count", exc)
        return configured
    return max(configured, rails)


def _slot_engine_configs(env, workers: int, cfg_json: str, in_group: bool = True) -> list[str]:
    """One engine config per worker, sized to the node each worker lands on.

    Returns `workers` copies of `cfg_json` for a uniform fleet — the same object, so a
    thousand-worker homogeneous fleet allocates nothing and ships byte-identical configs.

    For a fleet carrying per-worker grants (`plan.resource.fleet_plan`), each config is rebuilt
    with that worker's cores and memory. Both are *scheduling* terms: `parallelism` sets how
    many threads compute a partial and `memory_budget_bytes` sets when it spills, and the
    mergeable algebra is indifferent to both.

    Dropped with the grant itself when the fleet has no placement group: a worker that is not
    pinned to the node it was sized for did not get that node's cores either, so a config
    telling it to open a 24-thread pool and hold 43 GB describes a machine it is not on. See
    `capacity.slot_actor_options`, which drops the CPU claim for the same reason.

    Args:
        env: The active scheduling envelope, or `None`.
        workers: The fleet's width.
        cfg_json: The driver's uniform engine config.
        in_group: Whether the fleet holds a placement group pinning each worker to its node.

    Returns:
        The config each worker should be given, indexed by worker.
    """
    if env is None or not env.worker_cpus or not in_group:
        return [cfg_json] * workers
    from batcher.dist.executors.ray_runtime import engine_config_json

    return [
        engine_config_json(num_cpus=env.slot_compute_cpus(i), memory_bytes=env.slot_memory_bytes(i))
        for i in range(workers)
    ]


def spawn_flight_workers(workers: int, credits: int, cfg_json: str, plan_id: int | None = None):
    """Gang-schedule `workers` `_FlightWorker` actors in one SPREAD placement group.

    Returns `(actors, placement_group)`. The whole fleet is reserved before the
    shuffle starts (no partial-fleet deadlock) and spread across nodes for even data
    distribution and locality; pass the PG to `release_placement` when done. The PG
    is `None` when placement is unavailable or over-subscribed, and the actors then
    fall back to default scheduling — the result is identical either way.

    `plan_id` fences this query's shuffle from another's; a fresh one is minted when
    omitted. It is set on the driver here (so the driver's tree-combine tickets agree)
    and passed to every worker (so its publish/fetch tickets agree).
    """
    if plan_id is None:
        plan_id = new_plan_id()
    set_current_plan_id(plan_id)
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime import (
        create_worker_placement,
        current_envelope,
        fleet_actor_options,
    )
    from batcher.dist.executors.ray_runtime.scheduling import FLEET_CONCURRENCY

    cfg = active_config()
    dc = cfg.distributed
    adaptive = dc.adaptive_credits
    # The shuffle auth token is decided on the driver (the worker can't see the
    # driver's config_context) and shipped to every actor, so all servers expect and
    # all clients present the same secret. Never empty: with none configured it is this
    # driver's generated secret, so a fleet's Flight servers are never open by default.
    import os

    from batcher.dist.fleet.auth import shuffle_token

    token = shuffle_token(dc)
    from batcher.config.validation.distributed import require_secure_shuffle

    require_secure_shuffle(dc, token)
    # Flight transport timeouts decided on the driver and shipped to every worker
    # (which can't see the driver's config_context), in milliseconds for the native
    # setter. 0 keepalive = off.
    idle_ms = int(dc.flight_idle_timeout_s * 1000)
    keepalive_ms = int((dc.flight_keepalive_s or 0) * 1000)
    connections_per_peer = _connections_per_peer(dc)
    # `auto` decides the codec against the fabric this node actually has. A compressor that
    # cannot keep up with the wire is a ceiling below it, so the right answer on a 400 Gb/s
    # port is usually no compression at all and on a 10 Gb/s VM is the highest ratio available.
    # An explicitly named codec is never overruled by a measurement.
    compression = resolve_codec(
        dc.flight_compression, measured_fabric_gbps(), available_cpu_count()
    )
    # Same-node shared-memory transfer, decided on the driver and shipped to every
    # worker (which can't see the driver's config_context). Gated on the native probe so
    # it is never enabled where no shared directory exists (it would just churn fallbacks).
    nat = engine()
    shm = bool(dc.shared_memory_transfer) and nat.shm_available()
    # Each worker watches for a preemption notice so the driver can migrate its output
    # before reclamation (proactive, not reactive). Engaged under the spot profile —
    # which a spot deployment gets automatically: `config.profiles.detect_spot_environment`
    # auto-upgrades `resilience` to "spot" on a detected spot node, so a fresh user is
    # protected without setting it by hand.
    preemption = dc.resilience == "spot"
    # Shuffle listener port range, decided on the driver (the worker can't see the driver's
    # config_context) and shipped to every actor so the whole fleet binds inside the range
    # the operator opened in their firewall. Env var overrides config, matching the token.
    port_range = _shuffle_port_range(os.environ.get("BATCHER_SHUFFLE_PORT_RANGE")) or (
        tuple(dc.shuffle_port_range) if dc.shuffle_port_range else None
    )
    # The AIMD ceiling, computed once here where the driver's config and the metadata hub
    # are both visible, and shipped to every actor as a plain int. `workers` is the channel
    # width: in a hash shuffle every reducer fetches from every mapper. Only the adaptive
    # path reads it, so a static-credit fleet pays one cheap call and ignores the result.
    ceiling = 0
    if adaptive:
        from batcher.carbonite import ResourceManager

        ceiling = ResourceManager().credit_window_ceiling(channels=max(1, workers))

    env = current_envelope()
    pg = create_worker_placement(workers, env)
    # Resolve the fleet-uniform actor options once (they read the live topology), then vary
    # only the per-bundle index — so spawning W workers is O(W), not O(W x nodes).
    opts = fleet_actor_options(pg, workers)
    # On a fleet whose nodes are unequal, each worker computes with its OWN node's cores and
    # spills against its OWN node's RAM. `cfg_json` is the driver's uniform config, which on
    # such a fleet is the smallest node's — it would pin a 24-core worker to a 4-core rayon
    # pool and make it spill at the 4-core node's budget. A uniform fleet carries no
    # per-worker grants, so every worker gets `cfg_json` itself and nothing is rebuilt.
    cfgs = _slot_engine_configs(env, workers, cfg_json, pg is not None)
    actors = [
        _FlightWorker.options(**opts[i]).remote(
            i,
            credits,
            cfgs[i],
            adaptive,
            token,
            idle_ms,
            keepalive_ms,
            connections_per_peer,
            compression,
            plan_id,
            shm,
            preemption,
            dc.tls,
            port_range,
            ceiling,
            dc.prefer_fabric_interface,
            FLEET_CONCURRENCY,
            cfg,
        )
        for i in range(workers)
    ]
    return actors, pg


def _shuffle_port_range(raw: str | None) -> tuple[int, int] | None:
    """Parse a ``"40000-40100"`` port range, or None when unset.

    A malformed value is a deployment mistake that would otherwise degrade silently to an
    ephemeral port outside the operator's firewall rule — where the shuffle then hangs
    unreachable rather than failing. Raise instead."""
    if not raw or not raw.strip():
        return None
    lo, _, hi = raw.strip().partition("-")
    try:
        port_range = (int(lo), int(hi))
    except ValueError as e:
        raise ConfigError(
            f"BATCHER_SHUFFLE_PORT_RANGE must look like '40000-40100', got {raw!r}"
        ) from e
    if not (0 < port_range[0] <= port_range[1] <= 65535):
        raise ConfigError(
            f"BATCHER_SHUFFLE_PORT_RANGE must be an ascending range within 1-65535, got {raw!r}"
        )
    return port_range
