"""The ShuffleSession — Carbonite's operator-agnostic data-movement engine.

A session owns one node-local Flight server and moves shuffle partitions between
workers under two Carbonite governors: the credit window (flow control, bounds a
channel's memory) and the locality selector (move co-located data without a network
hop). It is *operator-agnostic* — it ships opaque `RecordBatch`es for whatever
partition/`partial`/`combine` the relational layer supplies, so aggregation, join,
and sort shuffles all reuse one engine.

It depends only on `batcher._native` and the sibling transfer modules, so it is
usable and testable on its own: spin up N sessions in one process, publish, and
`gather` — no Ray, no `dist`, no optimizer or executor. That standalone shape is
what makes Carbonite a transfer sublibrary rather than glue inside the engine.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import pyarrow as pa

from batcher._internal.errors import RetryableShuffleError
from batcher.carbonite.policies.congestion import (
    ChannelCongestion,
    CongestionSignal,
    StarvationMeter,
    occupancy_from_starvation,
    probe_pressure,
)
from batcher.carbonite.transfer.fabric_usage import fabric_baseline, fabric_usage, rail_usage
from batcher.carbonite.transfer.lifecycle import host_of, process_client, register_session
from batcher.carbonite.transfer.locality import (
    TransferMode,
    locality_ratio_counts,
    select_mode,
)
from batcher.carbonite.transfer.peers import bdp_bytes, flow_totals, straggler_peer
from batcher.carbonite.transfer.server import FlightShuffleServer, ShuffleTicket

if TYPE_CHECKING:
    from batcher.carbonite.memory.pressure import PressureMonitor
    from batcher.carbonite.policies import AIMDFlowControl
    from batcher.carbonite.transfer.tls import ClientTls, ShuffleTlsMaterial

__all__ = ["ShuffleSession"]

# Default concurrent-fetch fan-in for a reducer's gather: at most this many mapper
# fetches stream at once, bounding peak memory to ~fan_in in-flight buckets plus the
# running state. Matches the `shuffle_fan_in` config default (the same Carbonite
# fan-in governor as the combiner tree).
_DEFAULT_FAN_IN = 8

#: Queries a session keeps channel evidence for, and remembers as poisoned. A stage takes its
#: query's evidence when it drains, so entries pile up only where nothing takes them: a
#: stage with no consumer, or rounds a failed stage's tasks finish after its drain.
_EVIDENCE_QUERIES_KEPT = 64


def _file_bytes(path: str) -> int:
    """The size of a spilled bucket, `0` for one already gone."""
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


@dataclass(slots=True)
class _ChannelEvidence:
    """What one query's rounds on this session did to the credit window.

    A round is one turn of the control law: one remote fetch, or one gather of a reducer's
    sources. It *held*, *grew* or *backed off* according to its own turn, read under the lock
    immediately around it, so a turn another thread took meanwhile is that thread's. A round
    counts toward the learned window unless it grew in slow start, which is a search rather
    than a measurement. `counted_window_bytes` is the window a counted round left behind times
    the bytes it delivered, so dividing by `counted_bytes` gives where the rounds that carried
    the traffic moved the window: up when they starved, down when they congested.
    """

    fetches: int = 0
    bytes: int = 0
    rounds: int = 0
    counted_rounds: int = 0
    counted_bytes: int = 0
    counted_window_bytes: float = 0.0
    backoffs: int = 0
    holds: int = 0
    grows: int = 0
    pressured_rounds: int = 0

    def round(
        self, carried: int, before: int, after: int, signal: CongestionSignal, *, searching: bool
    ) -> None:
        """Fold one round in: it delivered `carried`, and its turn moved `before` to `after`."""
        self.rounds += 1
        self.bytes += carried
        if after < before:
            self.backoffs += 1
        elif after > before:
            self.grows += 1
        else:
            self.holds += 1
        if not (searching and after > before):
            self.counted_rounds += 1
            self.counted_bytes += carried
            self.counted_window_bytes += after * carried
        if signal is CongestionSignal.CONGESTED:
            self.pressured_rounds += 1


class ShuffleSession:
    """Moves shuffle partitions for one worker, credit-bounded and locality-aware.

    Construct one per worker process. Mappers `publish` their output buckets;
    reducers `fetch`/`gather` their bucket from every upstream. A fetch from this
    session's own server takes the `DIRECT_MEMORY` path (no socket); a remote fetch
    streams over credit-bounded Flight with the window Carbonite granted.
    """

    def __init__(
        self,
        credits: int | None = None,
        *,
        flow_control: AIMDFlowControl | None = None,
        pressure: PressureMonitor | None = None,
        advertise_host: str | None = None,
        token: str | None = None,
        shm: bool = False,
        tls: ShuffleTlsMaterial | None = None,
        port_range: tuple[int, int] | None = None,
    ) -> None:
        self._server = FlightShuffleServer(advertise_host, token, tls, port_range)
        self._credits = credits
        self._token = token
        # Same-node shared-memory transfer (opt-in): a mapper mirrors each bucket to an
        # mmap'd Arrow IPC file, and a same-node reducer in another process reads it
        # without a gRPC/loopback hop. Off by default ⇒ no shm writes, behavior
        # unchanged. A reducer detects "same node" by comparing the host of the peer's
        # advertised address to its own (the address already carries the node IP).
        self._shm = shm
        # Whether any *other* worker process shares this node, i.e. whether a mirrored
        # bucket could ever be read. Defaults True so a caller that never sets it behaves
        # exactly as before; the fleet sets it once, from the addresses it already has.
        self._shm_peers = True
        # The tmpfs mirror is a second resident copy of a bucket, charged to this worker's
        # cgroup (tmpfs pages count toward `memory.current`) but to neither the buffer pool
        # nor the shuffle store's cap. Counted so capacity planning can see it: logical
        # bytes mirrored, and buckets whose mirror the gate skipped.
        self._shm_mirrored_bytes = 0
        self._shm_mirrors_skipped = 0
        # Locality is tracked as two counters, not a per-fetch list: a long-lived
        # reducer does an unbounded number of fetches, so an append-per-fetch list
        # would grow without bound. off_network / total reconstruct the ratio.
        self._off_network = 0
        self._fetches = 0
        # Guards the read-modify-write bookkeeping (locality counters + the AIMD window)
        # against the concurrent gathers a join reducer issues for its two sides.
        self._stats_lock = threading.Lock()
        # Opt-in adaptive flow control: when a controller is supplied, the credit
        # window grows/shrinks per remote fetch from observed memory backpressure
        # (the AIMD law) instead of staying at the static grant. Off by default, so
        # the static path — and distributed==single-node equivalence — is unchanged.
        self._flow_control = flow_control
        self._pressure = pressure
        # The hysteresis state behind the three-state verdict. Constructed unconditionally
        # (it holds two floats) so the non-adaptive path is byte-identical: nothing reads it
        # unless a controller is present.
        self._congestion = ChannelCongestion()
        self._starvation = StarvationMeter()
        # Per query (the ticket's plan id), because a reused fleet's session serves every
        # query in the session, and a query's stage learns from its own channels only.
        self._evidence: OrderedDict[int, _ChannelEvidence] = OrderedDict()
        self._evidence_poisoned: deque[int] = deque(maxlen=_EVIDENCE_QUERIES_KEPT)
        # Shared memory writes a second (tmpfs) copy of each bucket, so it must be
        # pressure-aware. If shm is on but no monitor was supplied (the non-adaptive
        # path), attach one purely to gate the shm mirror — it drives no flow control
        # (that needs `flow_control`), so behavior is otherwise unchanged.
        if shm and self._pressure is None:
            from batcher.carbonite.memory.pressure import PressureMonitor

            self._pressure = PressureMonitor()
        # A baseline of the node's fabric counters, so `stats` can say what the wire actually
        # carried while this session ran. Taken only where a fabric exists — a few small file
        # reads on an RDMA node, nothing at all anywhere else.
        self._fabric_baseline, self._fabric_started = fabric_baseline()
        register_session(self)

    def set_credits(self, credits: int | None) -> None:
        """Re-grant this session's static credit window.

        The window is read per fetch (`_window`), never baked into the Flight server, so a
        session outliving one query can be re-granted for the next instead of being torn
        down. That is what lets a *reused* shuffle fleet serve a query other than the one
        that spawned it: without it, a fleet spawned by a global `COUNT(*)` (granted 1
        credit — one in-flight batch) keeps that window for every later query on it, and
        the next join's exchange serializes behind it.

        Under adaptive flow control the controller owns the window, so the re-grant is
        applied there (`rewindow`) rather than to the static `_credits` that `_window()`
        would never read. Adaptive is the default mode, so applying it anywhere else would
        leave the fleet-reuse re-grant above with no effect on a real run.

        Args:
            credits: The new credit window (1 credit = 1 in-flight batch).
        """
        if self._flow_control is None:
            self._credits = credits
        else:
            # Under the lock a round's turn holds, so a re-grant cannot land between the window
            # a round read before its turn and the one after, and be learned as that round's.
            with self._stats_lock:
                self._flow_control.rewindow(credits)

    def _window(self) -> int | None:
        """The credit window for the next fetch — adaptive when a controller is set."""
        return self._flow_control.window if self._flow_control is not None else self._credits

    def _observe_backpressure(self) -> CongestionSignal | None:
        """Feed one round's congestion verdict to the AIMD controller (if adaptive).

        Two independent facts decide a credit window, and this gathers both. Memory pressure past
        the spill threshold still cuts the window unconditionally, because a slow shuffle is
        recoverable and an OOM-killed worker is not. But on a healthy node that signal never fires,
        so without the second fact every round would read as "grow" and the window would climb to
        its ceiling whether or not the extra credits moved a byte — a ramp rather than a control
        loop, and the surest way to manufacture the very pressure it backs off on.

        The second fact is the channel's own: the transport records how long the consumer sat
        waiting for the next batch, and its complement is buffer occupancy. A saturated
        channel *holds* its window; only a starved one grows. See
        `carbonite.policies.congestion`.

        Returns:
            The round's verdict, or `None` when the window is static.
        """
        if self._flow_control is None:
            return None
        signal = self._congestion.observe(
            pressured=probe_pressure(self._pressure),
            occupancy=occupancy_from_starvation(self._starvation.sample(flow_totals())),
        )
        self._flow_control.observe_signal(signal)
        return signal

    def _query_evidence(self, plan: int) -> _ChannelEvidence | None:
        """Query `plan`'s evidence, under the stats lock; `None` once it is poisoned."""
        if plan in self._evidence_poisoned:
            return None
        evidence = self._evidence.get(plan)
        if evidence is None:
            evidence = self._evidence[plan] = _ChannelEvidence()
            while len(self._evidence) > _EVIDENCE_QUERIES_KEPT:
                self._evidence.popitem(last=False)
        return evidence

    def _settle_round(self, sources: list[tuple[str, ShuffleTicket]], carried: int) -> None:
        """One turn of the control law over `sources`, and its evidence for their query.

        Call under the stats lock. `carried` is the bytes the round delivered: exact for a
        fetch and for a gather that concatenates or spills, and the combined partials' size for
        a gather that combines as it fetches, which moved more than it returns.
        """
        control = self._flow_control
        before = None if control is None else control.window
        searching = control is not None and control.in_slow_start
        signal = self._observe_backpressure()
        if not sources or control is None or signal is None or before is None:
            return
        evidence = self._query_evidence(sources[0][1].plan_id)
        if evidence is not None:
            evidence.fetches += len(sources)
            evidence.round(carried, before, control.window, signal, searching=searching)

    @property
    def addr(self) -> str:
        """The `host:port` to advertise so reducers can fetch from this session."""
        return self._server.addr

    def publish(self, ticket: ShuffleTicket, batches: list[pa.RecordBatch]) -> int:
        """Expose `batches` under `ticket` for reducers to fetch; return their logical bytes.

        When shared memory is on, also mirror the bucket to an mmap'd file so a
        same-node reducer in another process reads it without a gRPC hop — unless the
        node is under memory pressure, where the extra tmpfs copy is skipped (the
        reducer falls back to Flight, which stays correct).
        """
        nbytes = self._server.publish(ticket, batches)
        if self._shm and batches:
            if self._shm_mirror_ok():
                self._server.publish_shared(ticket, batches)
                with self._stats_lock:
                    self._shm_mirrored_bytes += nbytes
            else:
                with self._stats_lock:
                    self._shm_mirrors_skipped += 1
        return nbytes

    def set_shm_peers(self, has_peer: bool) -> None:
        """Tell this session whether another worker process shares its node.

        Args:
            has_peer: `False` when no other worker was placed on this node, so nothing
                could ever read a mirrored bucket.
        """
        self._shm_peers = bool(has_peer)

    def _shm_mirror_ok(self) -> bool:
        """Whether to mirror this bucket to shared memory now.

        The shm file is a *second* copy of the bucket (in tmpfs = RAM) on top of the
        in-memory store Flight serves remote reducers from, so under memory pressure it
        is skipped to protect a tight node from OOM — the case that matters on churning
        spot clusters, where recompute transiently doubles live state. Without a pressure
        monitor (the non-adaptive path) it is always allowed; the ample-memory common
        case keeps the same-node fast path.

        It is also skipped when **no other worker process shares this node**, because then
        the mirror has no possible reader: a same-address fetch is served from the local
        store and every other fetch is on another machine. That is the ordinary shape of a
        fleet of small nodes — `dist.executor._numa_sliced` puts one worker on a 16-core
        node — and there the mirror is a second serialization of every bucket into tmpfs,
        plus the `unlink` at teardown, for nothing. Measured at TPC-H sf100 on 64 such
        workers, mirror off against on, best of three in each of two rounds: 1,508 against
        1,519 ms on a 150M-group `GROUP BY`, 1,361 against 1,419 on `distinct`, 471 against
        497 on scan-agg and 898 against 978 on the window dedup — the same direction on
        four shapes for a **4.5% geomean**, and one fewer copy of the shuffle in RAM.
        """
        if not self._shm_peers:
            return False
        if self._pressure is None:
            return True
        from batcher.carbonite.memory.pressure import PressureLevel

        # Pure read — `_observe_backpressure` is this session's sampler.
        return self._pressure.classify() < PressureLevel.SPILL

    def fetch(
        self,
        addr: str,
        ticket: ShuffleTicket,
        *,
        required: bool = False,
        token: str | None = None,
        tls: ClientTls | None = None,
    ) -> list[pa.RecordBatch]:
        """Fetch one partition from `addr`, choosing the cheapest transfer mode.

        Same address ⇒ `DIRECT_MEMORY` (local store, no socket). Same node, different
        process (shared memory on) ⇒ `SHARED_MEMORY` (mmap'd Arrow IPC, no gRPC), with a
        Flight fallback when the peer didn't shm the bucket. Otherwise credit-bounded
        Flight (`NETWORK`). The chosen mode is recorded for `locality_ratio`.

        `required=True` is for a ticket the caller knows was published, such as a mapper's
        bucket being copied to a replica or a stage output read through its handle. Absence
        then raises `RetryableShuffleError` on every transfer mode instead of reading as an
        empty partition, which would copy or return nothing in place of lost rows.

        `token` is the secret to present over the network instead of this session's own, for
        a bucket held by a server this session's fleet does not share a secret with. `tls` is
        likewise that server's (`tls.client_tls`), so the secret is not sent to it in clear.
        """
        # Pass node identity (the address host) only when shm is on, so the default
        # path's mode selection — and behavior — is exactly as before.
        if self._shm:
            mode = select_mode(
                addr, self.addr, source_node=host_of(addr), local_node=host_of(self.addr)
            )
        else:
            mode = select_mode(addr, self.addr)
        # Under the same lock the concurrent gathers use. A join reducer fetches its two
        # sides on two threads and both land here, so the un-guarded `+= 1` pair could lose
        # increments — under-reporting exactly the locality ratio that is supposed to prove
        # placement is working, and silently, since a slightly-low ratio reads as a
        # slightly-worse shuffle rather than as a broken counter.
        self._count_fetch(1, off_network=mode is not TransferMode.NETWORK)
        if mode is TransferMode.DIRECT_MEMORY:
            local = self._server.local_fetch(ticket)
            if local is not None:
                return local
            if required:
                raise RetryableShuffleError(f"shuffle bucket {ticket} is not published here")
            return []
        if mode is TransferMode.SHARED_MEMORY:
            shared = self._server.shm_fetch(addr, ticket)
            if shared is not None:  # a miss (empty/un-shm'd bucket) falls back to Flight
                return shared
            # The bucket was not in shared memory after all, so this fetch does cross the
            # network: take back the off-network credit the mode selection had assumed.
            self._count_fetch(0, off_network=False, correction=True)
        # NETWORK (or a shared-memory miss): stream over credit-bounded Flight. The
        # process-wide pooled client reuses one channel per peer across every session's
        # fetches. The window is adaptive when a flow controller is set.
        window = self._window()
        out = process_client().fetch(
            addr, ticket, credits=window, token=token or self._token, required=required, tls=tls
        )
        with self._stats_lock:
            self._settle_round([(addr, ticket)], sum(batch.nbytes for batch in out))
        return out

    def _count_fetch(self, n: int, *, off_network: bool, correction: bool = False) -> None:
        """Fold `n` fetches into the locality counters under the stats lock.

        `correction=True` reverses one previously-credited off-network fetch: the shared
        memory path has to guess before it knows, and a miss must not be left counted as a
        local hit.
        """
        with self._stats_lock:
            self._fetches += n
            if correction:
                self._off_network -= 1
            elif off_network:
                self._off_network += n

    def gather(self, sources: list[tuple[str, ShuffleTicket]]) -> list[pa.RecordBatch]:
        """Fetch from every `(addr, ticket)` and concatenate into one batch list.

        The reducer pattern: pull this reducer's bucket from every mapper. A mapper
        that produced no rows for this bucket never published the ticket; the
        transport resolves that *expected* empty-bucket case to an empty result, so
        it contributes nothing here. Any *other* fetch failure (an unreachable peer,
        a decode error) propagates — a real fault must not be silently swallowed into
        an empty bucket, which would yield wrong results.
        """
        out: list[pa.RecordBatch] = []
        for addr, ticket in sources:
            out += self.fetch(addr, ticket)
        return out

    def gather_combine(
        self,
        group_keys_json: str,
        aggregates_json: str,
        sources: list[tuple[str, ShuffleTicket]],
        *,
        finalize: bool,
        fan_in: int = _DEFAULT_FAN_IN,
        replicas: list[list[str]] | None = None,
    ) -> tuple[pa.RecordBatch | None, list[tuple[int, str]]]:
        """Concurrently fetch + `combine` aggregate partials from every mapper.

        The reducer's bounded-memory merge, but fetching all mappers at once (bounded by
        `fan_in`) instead of one blocking round-trip each — the dominant shuffle-reduce
        cost at scale. The combine spec (`group_keys_json`/`aggregates_json`) is supplied
        by the relational layer; the session stays operator-agnostic. Returns
        `(payload, unreachable)`, where each `unreachable` entry pairs a lost source's
        index with the transport fault that made it retryable — a non-empty list is the
        `("retry", srcs)` signal. The fault text travels with the index because the index
        alone is a lie by omission: the driver turns it into "worker lost", recomputes,
        and eventually fails a query on a cluster where every worker is alive. When
        same-node shared memory is enabled, same-node sources are read
        zero-copy from shared memory *inside* the concurrent gather (Flight fallback on a
        miss), so cross-node fetches still fan out in parallel.

        `replicas[i]` are the peers holding a copy of mapper `i`'s bucket: a lost mapper is
        then served from a survivor rather than reported unreachable, so the driver pays no
        recompute at all. A source is `unreachable` only once every copy of it is gone.
        """
        window = self._window()
        payload, unreachable = self._server.gather_combine(
            process_client(),
            group_keys_json,
            aggregates_json,
            sources,
            fan_in,
            finalize,
            credits=window,
            token=self._token,
            shm=self._shm,
            replicas=replicas,
        )
        with self._stats_lock:
            self._fetches += len(sources)
            self._settle_round(sources, payload.nbytes if payload is not None else 0)
        return payload, unreachable

    def gather_to_files(
        self,
        sources: list[tuple[str, ShuffleTicket]],
        spill_dir: str,
        *,
        fan_in: int | None = None,
        replicas: list[list[str]] | None = None,
    ) -> tuple[list[str], list[tuple[int, str]]]:
        """Concurrently fetch every mapper's bucket and spill each to an IPC file under
        `spill_dir`, returning `(paths, unreachable)` — each `unreachable` entry pairing
        a lost source's index with the fault that made it retryable.

        The out-of-core sibling of `gather_combine`: it never holds the assembled bucket
        in RAM (only `fan_in` in-flight fetches), landing each on disk so the reducer can
        run the spilling `combine_finalize_spilling` over the paths. Used when the
        in-memory fold reported `MemoryBudgetExceededError`.
        """
        if fan_in is None:
            from batcher.config import active_config

            fan_in = max(1, active_config().flow_control.shuffle_fetch_fan_in)
        fan_in = min(fan_in, max(1, len(sources)))
        window = self._window()
        paths, unreachable = self._server.gather_to_files(
            process_client(),
            sources,
            spill_dir,
            fan_in,
            credits=window,
            token=self._token,
            shm=self._shm,
            replicas=replicas,
        )
        carried = sum(_file_bytes(path) for path in paths)  # stat calls, kept out of the lock
        with self._stats_lock:
            self._fetches += len(sources)
            self._settle_round(sources, carried)
        return paths, unreachable

    def gather_concat(
        self,
        sources: list[tuple[str, ShuffleTicket]],
        *,
        fan_in: int | None = None,
        replicas: list[list[str]] | None = None,
    ) -> tuple[list[pa.RecordBatch], list[tuple[int, str]]]:
        """Concurrently fetch every mapper's raw bucket into one list (window/sort/join).

        Like `gather`, but fetches concurrently (bounded by `fan_in`) and returns the
        lost sources — each an `(index, fault)` pair — instead of raising, so the reducer
        can report `("retry", srcs)` and the fault is not lost on the way. When shared
        memory is enabled, same-node sources are read zero-copy from
        shared memory within the concurrent gather (Flight fallback on a miss).

        `fan_in` defaults to `flow_control.shuffle_fetch_fan_in` — the *flat*-gather bound,
        not the combiner tree's `shuffle_fan_in`. This gather concatenates every source, so
        the reducer holds all of it no matter how few peers stream at once: throttling to
        the tree's fan-in only idled the network. In-flight memory is still bounded by the
        per-channel credit window.

        `replicas[i]` are the peers holding a copy of mapper `i`'s bucket: a lost mapper is
        served from a survivor rather than reported unreachable, so the driver pays no
        recompute. A source is `unreachable` only once every copy of it is gone.
        """
        if fan_in is None:
            from batcher.config import active_config

            fan_in = max(1, active_config().flow_control.shuffle_fetch_fan_in)
        fan_in = min(fan_in, max(1, len(sources)))  # never dial more peers than exist
        window = self._window()
        rows, unreachable = self._server.gather_concat(
            process_client(),
            sources,
            fan_in,
            credits=window,
            token=self._token,
            shm=self._shm,
            replicas=replicas,
        )
        # A join reducer gathers its left and right sides on two threads at once (they are
        # independent streams, so serializing them idled the link), and both land here. The
        # fetch itself is outside the lock — it is the part that must overlap — but the AIMD
        # window and the locality counter are read-modify-write, so guard just the bookkeeping.
        with self._stats_lock:
            self._fetches += len(sources)
            self._settle_round(sources, sum(batch.nbytes for batch in rows))
        return rows, unreachable

    @property
    def locality_ratio(self) -> float:
        """Fraction of this session's fetches that stayed off the network so far.

        Empty (no fetches yet) reports 1.0 by the shared `locality_ratio` convention.
        """
        return locality_ratio_counts(self._off_network, self._fetches)

    def channel_evidence(self, plan: int, poison: bool = False) -> dict[str, int | float] | None:
        """What query `plan`'s rounds here did to the credit window, then forget it.

        Read whether or not the query is profiled: it is what the next run's warm start
        learns from (`carbonite.policies.record_shuffle_evidence`). Taken once per stage, so a
        later stage of the same query reports only its own rounds.

        Each round's outcome is its own turn of the control law, but the controller is shared
        with every other query on the fleet: the window a round started from is wherever their
        turns left it, so a small query beside a large one learns a window anchored on the large
        one's. The window, ceiling and slow-start state are the controller's at reading time.
        The bandwidth-delay product is the process's widest path. Round-trip time and peak
        queue depth are not measured apart from that product.

        Args:
            plan: The query's plan id, as its tickets carry it.
            poison: The query's stage failed: refuse any round it finishes here later, which
                the next stage of the same query would otherwise take as its own.

        Returns:
            The evidence, or `None` when the window is static or the query made no round here.
        """
        with self._stats_lock:
            evidence = self._evidence.pop(plan, None)
            if poison and plan not in self._evidence_poisoned:
                self._evidence_poisoned.append(plan)
        if evidence is None or self._flow_control is None or evidence.rounds == 0:
            return None
        control = self._flow_control.stats()
        return {
            **asdict(evidence),
            "window": control["window"],
            "ceiling": control["ceiling"],
            "slow_start": control["slow_start"],
            "network_limited": control["network_limited"],
            "bdp_bytes": bdp_bytes() or 0,
        }

    def stats(self) -> dict[str, int | float]:
        """Everything this session measured about its shuffle, in one reading.

        Locality was already exposed as a bare ratio, which cannot distinguish "one remote
        fetch out of two" from "a million out of two million", and said nothing about the
        *bytes* or about how the credit window behaved. Reading them together is what turns
        a slow shuffle into a diagnosis: a low locality ratio with a healthy window is a
        placement problem, and a high ratio with a high backoff rate is a memory problem.

        Returns:
            Fetch counts and the locality ratio, the server's published/local byte volumes,
            and — under adaptive flow control — the credit controller's window statistics.
        """
        out: dict[str, int | float] = {
            "fetches": self._fetches,
            "off_network_fetches": self._off_network,
            "locality_ratio": self.locality_ratio,
            "bytes_published": self._server.bytes_published,
            "bytes_served_locally": self._server.bytes_served_locally,
            # Byte-weighted, alongside the fetch-count ratio above. Nine tiny local fetches
            # and one enormous remote one score 0.9 by count while moving almost everything
            # over the wire, and that shape is exactly what placement exists to find.
            "byte_locality_ratio": self._server.locality_ratio(),
            "partitions_retained": self._server.partition_count,
            # The bytes behind that count. A worker holding four partitions says nothing
            # about its footprint; a worker holding four gigabytes does.
            "bytes_retained": self._server.retained_bytes,
            # The shared-memory mirror's volume, cumulative like `bytes_published`. It is a
            # second copy on top of `bytes_retained`, so a same-node shuffle's peak resident
            # footprint is up to their sum — the figure a node's capacity plan has to hold.
            "bytes_mirrored_shm": self._shm_mirrored_bytes,
            "shm_mirrors_skipped": self._shm_mirrors_skipped,
        }
        if self._flow_control is not None:
            out.update({f"credit_{k}": v for k, v in self._flow_control.stats().items()})
            # The verdict behind the last window decision, so `credit_hold_rate` can be read
            # as convergence rather than guessed at. A window pinned at its ceiling with the
            # signal reading STARVED is a channel the ceiling is throttling; the same window
            # reading SATURATED is a channel that found its bandwidth-delay product.
            out["credit_signal"] = int(self._congestion.signal)
        elif self._credits is not None:
            out["credit_window"] = self._credits
        out.update(fabric_usage(self._fabric_baseline, self._fabric_started))
        # Per rail as well as summed, on a node with more than one. The summed figure cannot
        # distinguish a shuffle that used an eighth of the fabric from one that used one rail
        # of eight at capacity, and those have opposite fixes.
        straggler = straggler_peer()
        if straggler is not None:
            # One peer well below the fleet's median is a node to drain, and it is invisible
            # in every other figure here: a fleet with one slow member reads exactly like a
            # fleet that is uniformly busy.
            out["straggler_peer_gbps"] = round(straggler.gbps, 3)
        rails = rail_usage(self._fabric_baseline, self._fabric_started)
        if rails:
            out["rail_busiest_gbps"] = rails["busiest_gbps"]
            out["rails_idle"] = rails["idle_rails"]
            out["rail_spread"] = rails["spread"]
        return out

    def release(self, ticket: ShuffleTicket) -> None:
        """Evict one published partition once its reducers have fetched it."""
        self._server.release(ticket)

    def clear_plan(self, plan_id: int) -> None:
        """Evict every partition for `plan_id` at plan teardown (C8/C9)."""
        self._server.clear_plan(plan_id)

    def clear_stage(self, plan_id: int, stage: int) -> None:
        """Evict one shuffle's map output, once its reduce has finished."""
        self._server.clear_stage(plan_id, stage)

    def clear(self) -> None:
        """Evict every published partition on this session's server."""
        self._server.clear()
        if self._shm:
            self._server.clear_shared()

    @property
    def partition_count(self) -> int:
        """Partitions currently retained by this session's server (leak tests)."""
        return self._server.partition_count

    def max_inflight(self, ticket: ShuffleTicket) -> int | None:
        """Peak in-flight batches for a locally published `ticket` (test hook)."""
        return self._server.max_inflight(ticket)

    def __enter__(self) -> ShuffleSession:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """Evict everything this session published on the way out.

        A session holds its buckets as zero-copy views of pyarrow arrays, so an
        un-cleared one keeps that memory resident for as long as the session object
        lives — and the exit hook that catches the leftovers runs at *interpreter* exit,
        which on a long-lived worker actor is far too late to be the only answer.
        """
        self.clear()
