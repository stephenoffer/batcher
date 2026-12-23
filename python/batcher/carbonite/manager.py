"""The Carbonite resource manager entry point.

Validates plans for feasibility, hands out credit windows and memory reservations,
and decides when a query must spill. It is a thin orchestrator: it composes one policy
of each of the four kinds `carbonite.base` declares (admission, flow control, memory
estimation, scheduling), the `SpillAdvisor` that owns every out-of-core decision, and
the memory subsystem (buffer pool + pressure monitor), and delegates to them.

`validate` returns real counter-offers Kyber re-plans around; `reserve` accounts against
the process-wide buffer pool; `should_spill` — and `spill_reason`, which says *why* —
compare a plan's estimated envelope and live memory so a large query goes out-of-core
instead of OOMing; `stats` reads all of it back in one snapshot. An alternate policy plugs
in by being passed to the constructor, and every delegation goes through it, including the
learned-warm-start paths.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

from batcher.carbonite.base import (
    AdmissionPolicy,
    FlowControlPolicy,
    MemoryEstimator,
    ResourceContext,
    SchedulingPolicy,
)
from batcher.carbonite.memory import OperatorMemoryEstimator, PressureMonitor, process_pool
from batcher.carbonite.memory.learned import LearnedMemoryModel, learned_memory_model
from batcher.carbonite.memory.pool import current_process_pool
from batcher.carbonite.memory.pressure import (
    hysteresis_alpha_from_flap,
    load_flap_rate,
)
from batcher.carbonite.policies import (
    AIMDFlowControl,
    BudgetingAdmission,
    DefaultSchedulingPolicy,
    StaticCreditFlowControl,
    credit_ceiling,
    learned_channel_morsel_bytes,
    load_shuffle_window,
    measured_bdp_window,
    shuffle_window_is_stable,
)
from batcher.carbonite.policies.cpu_budget import oversubscription_note, reduced_core_budget
from batcher.carbonite.policies.morsel import (
    MIN_MORSEL_BYTES,
    MIN_MORSEL_ROWS,
    PRESSURE_FACTORS,
    morsel_target,
)
from batcher.carbonite.policies.spill_advice import SpillAdvisor
from batcher.carbonite.policies.spill_shape import (
    MAX_SPILL_PARTITIONS,
    MIN_SPILL_PARTITIONS,
    SPILL_BYTES_PER_PARTITION,
    SPILL_COMPRESS_ABOVE,
)
from batcher.config import Config, active_config
from batcher.metadata import MetadataHub
from batcher.plan.physical import PhysicalPlan
from batcher.plan.resource import FeasibilityVerdict, ResourceBounds, SchedulingEnvelope

__all__ = ["ResourceManager", "reserve_resident"]

# Re-exported under their historical private names: the morsel-sizing rules moved to
# `policies.morsel` and the spill sizing to `policies.spill_shape`, but callers and tests
# still name both from here.
_MORSEL_PRESSURE_FACTORS = PRESSURE_FACTORS
_MIN_MORSEL_ROWS = MIN_MORSEL_ROWS
_MIN_MORSEL_BYTES = MIN_MORSEL_BYTES
_SPILL_BYTES_PER_PARTITION = SPILL_BYTES_PER_PARTITION
_MIN_SPILL_PARTITIONS = MIN_SPILL_PARTITIONS
_MAX_SPILL_PARTITIONS = MAX_SPILL_PARTITIONS
_SPILL_COMPRESS_ABOVE = SPILL_COMPRESS_ABOVE


def _memory_share(config: Config) -> float:
    """This query's entitlement to the memory envelope, from live admission occupancy.

    Read through the process limiter rather than passed in, because the manager is built at
    several points in a run and only one of them holds the slot. `1.0` — and so no change
    to any budget — whenever `execution.max_concurrent_queries` is 0, which is the default.
    """
    from batcher.carbonite.policies.concurrency import process_limiter

    return process_limiter(config).memory_share()


class ResourceManager:
    """Validates feasibility and allocates resources for execution.

    Composes one policy of each kind and delegates. Pass an alternate policy to
    the constructor to swap the bootstrap default — that is the only seam; there
    is no registry (one policy of each kind exists today).
    """

    def __init__(
        self,
        config: Config | None = None,
        *,
        hub: MetadataHub | None = None,
        admission: AdmissionPolicy | None = None,
        flow_control: FlowControlPolicy | None = None,
        memory: MemoryEstimator | None = None,
        scheduling: SchedulingPolicy | None = None,
        owner: ResourceManager | None = None,
    ) -> None:
        self._config = config or active_config()
        self._hub = hub
        # The learned per-family memory model (fit from measured `m_peak_bytes`). Empty /
        # pass-through on a cold store, so every sizing decision below defaults to the plan
        # estimate until the hub has absorbed real peaks. NOTE for the orchestrator: pass
        # `ctx.hub` here (as `collect_source_stats`/`optimize_full` already receive it) to
        # activate learned sizing end-to-end; without it the manager is byte-for-byte the
        # plan-only behavior.
        self._mem_model: LearnedMemoryModel = learned_memory_model(hub, self._config)
        # De-escalation hysteresis adapted from the measured flap rate (stickier level for
        # a channel that has been observed to oscillate); the static default on a cold store.
        # A manager built for the same query as `owner` shares its monitor rather than
        # starting a second sampler with its own hysteresis and flap count.
        #
        # The envelope is the query's memory grant, sampled ONCE so sizing, admission, spill
        # and reserve all reason about one figure. A manager built for the same query copies
        # the owner's grant and its revision rather than sampling again: each manager taking
        # its own reading sized a query against one figure and admitted it against another.
        if owner is not None:
            self._pressure = owner._pressure
            self._envelope, self._revision = owner._envelope, owner._revision
        else:
            alpha = hysteresis_alpha_from_flap(load_flap_rate(hub))
            self._pressure = PressureMonitor(self._config, hysteresis_alpha=alpha)
            self._envelope, self._revision = self._pressure.envelope_bytes(), 0
        # And divide it by the queries actually running, the way the concurrency limiter
        # already divides the cores. Without this, N concurrent queries each size their
        # spill decision against the whole envelope and all N take the in-memory path.
        # `1.0` — and therefore no change at all — whenever concurrency is unbounded, which
        # is the default. See `policies.concurrency.query_memory_share`.
        self._share = _memory_share(self._config)
        self._admission = admission or BudgetingAdmission()
        self._flow_control = flow_control or StaticCreditFlowControl()
        self._memory = memory or OperatorMemoryEstimator()
        self._scheduling = scheduling or DefaultSchedulingPolicy()
        self._size_to_grant()

    def _size_to_grant(self) -> None:
        """Derive every budget from the current grant, `_envelope`."""
        self._query_envelope = int(self._envelope * self._share)
        self._ctx = ResourceContext(
            config=self._config, envelope_bytes=self._query_envelope, memory_model=self._mem_model
        )
        # Every out-of-core decision, sized off one peak (cached per plan) and one budget.
        self._spill = SpillAdvisor(
            self._config,
            self._ctx,
            self._memory,
            self._mem_model,
            self._pressure,
            self._envelope,
            self._share,
        )

    @property
    def revision(self) -> int:
        """The revision of this query's memory grant: bumped each time `revalidate` narrows it."""
        return self._revision

    def revalidate(self) -> int:
        """Re-read the envelope once the query holds its execution slot, narrowing the grant.

        A query sized against memory read before it queued for a slot was sized against what
        the box had then. Called when the slot is granted, this narrows the grant to what is
        there now and bumps its revision. It never widens it: memory that came back while the
        query waited may be gone again before it runs, and a grant only ever shrinks.

        Returns:
            The grant revision now in force.
        """
        now = self._pressure.envelope_bytes()
        if now < self._envelope:
            self._envelope, self._revision = now, self._revision + 1
            self._size_to_grant()
        return self._revision

    def validate(self, plan: PhysicalPlan) -> FeasibilityVerdict:
        """Check whether `plan` can run within available resources.

        The default `BudgetingAdmission` compares each operator's estimated memory
        (Kyber's per-operator `ResourceBounds`) against a soft fraction of physical
        RAM and returns a spill-friendly counter-offer when the dominant breaker
        would not fit. Conservative: unknown-size operators are not budgeted, so a
        legitimate query is never failed on a guess.
        """
        return self._admission.validate(plan, self._ctx)

    def grant_credits(
        self, requested: int, *, signature: str | None = None, channels: int | None = None
    ) -> int:
        """Grant a credit window (in-flight `RecordBatch` slots) for a data channel.

        One credit = one buffered batch, so the returned window bounds a shuffle
        channel's memory. The default `StaticCreditFlowControl` clamps `requested`
        (typically an operator's `ResourceBounds.c_max_credits`) into a memory-safe
        band derived from `FlowControlConfig`; this is the single authority that
        replaces the engine's hardcoded `DEFAULT_CREDITS`. Always returns >= 1 so a
        channel never stalls at zero credits.

        When `signature` names a shuffle channel that past runs converged on (a learned
        window recorded via `record_shuffle_window`), that window is granted instead of
        the plan request — clamped to the same memory-safe band — so a recurring shuffle
        starts near its measured sweet spot. A credit window only bounds in-flight
        buffering; it never changes the result. Cold signature → the plan-request path.
        """
        if signature is not None:
            learned = load_shuffle_window(self._hub, signature)
            if learned is not None and learned > 0:
                requested = learned
        # Always through the policy, including the learned path. Clamping the learned window
        # here instead — which is what this did — reproduced `StaticCreditFlowControl`'s band
        # inline and so silently bypassed whichever policy the manager was actually
        # constructed with: a deployment that supplied its own flow control got it for every
        # cold channel and lost it for exactly the recurring ones it had tuned for. The
        # static policy applies the identical clamp, so the default path is unchanged.
        #
        # `channels` is how many channels will actually fetch at once. The per-channel byte
        # budget is divided by it rather than by the configured `shuffle_fetch_fan_in`,
        # which caps concurrency without measuring it — a reducer with three upstreams was
        # being handed a budget sized for eight, so its three channels could together
        # buffer nearly three times the intended share. `None` keeps the configured fan-in,
        # which is what a caller that cannot know its width gets.
        ctx = self._ctx
        if channels is not None and channels > 0:
            ctx = dataclasses.replace(ctx, shuffle_channels=channels)
        return self._flow_control.grant(requested, ctx)

    def scheduling_envelope(
        self, plan: PhysicalPlan, requested_workers: int | None = None
    ) -> SchedulingEnvelope:
        """Per-Ray-task scheduling grant for `plan` (num_cpus/memory/n_tasks/credits).

        Carbonite protects: it turns Kyber's *desired* parallelism/credits into a
        grant clamped to the live machine. `n_tasks` tracks estimated data size
        (replacing a blind `os.cpu_count()`), `memory_bytes` is the dominant breaker
        split across tasks within a fair share of the budget, and `credits` is the
        flow-control authority's clamp of the plan's widest credit request — so the
        distributed shuffle starts with a metadata-derived window, not a hardcoded 0.
        """
        env = self._scheduling.envelope(
            plan,
            self._ctx,
            requested_workers=requested_workers,
            available_bytes=self._hard_budget(),
        )
        # The plan's widest credit request, taken from the memory estimator's envelope so
        # this and every other consumer of "what does this plan want" read one derivation
        # rather than each re-scanning `plan.ops` with its own default.
        max_credits = self._memory.envelope(plan, self._ctx).c_max_credits
        return dataclasses.replace(
            env, credits=self.grant_credits(max_credits), grant_revision=self._revision
        )

    def credit_window_ceiling(self, *, channels: int | None = None) -> int:
        """The maximum credit window a shuffle channel may hold, in batch slots.

        The bound `grant_credits` clamps into, exposed because it has to travel. An AIMD
        controller running in a Ray worker cannot derive it: the worker sees neither the
        driver's `config_context` nor the metadata hub the learned row width comes from, so
        every input to the calculation is wrong or absent there. The driver computes it once
        and ships the integer.

        Args:
            channels: Channels actually fetching at once, or `None` for the configured cap.

        Returns:
            The ceiling in credits, at least 1.
        """
        return credit_ceiling(
            self._config, learned_channel_morsel_bytes(self._ctx), channels=channels
        )

    def adaptive_flow_control(self, *, signature: str | None = None) -> AIMDFlowControl:
        """Vend an AIMD credit controller for an adaptive shuffle channel.

        The driver-side `grant_credits` sets the *initial* window from the operator's
        estimate; a long-lived channel can instead hold one of these and grow/shrink
        the window per round from observed backpressure (the `ShuffleSession`'s
        opt-in adaptive mode). Stateful — one controller per channel.

        When `signature` names a recurring shuffle with a learned converged window, the
        controller warm-starts there instead of re-climbing from `default_credits`; the
        AIMD law governs from that point on, so the window it actually uses (and thus the
        result) is unchanged — only its starting point moves. Cold signature → the default
        start."""
        initial = load_shuffle_window(self._hub, signature) if signature is not None else None
        # Thread the learned wide-row width so AIMD's ceiling keeps the same byte bound the
        # static grant enforces — a wide-row channel must not grow its window past
        # `credit_byte_budget` just because it took the adaptive path.
        #
        # The bandwidth-delay product is the measured answer to the question slow start
        # searches for, so a process that has already moved bytes hands it over instead of
        # making the next channel re-discover it. `None` on a cold process leaves the search in
        # place. Only the *starting* window moves; the control law and the ceiling are
        # unchanged, so this cannot alter a result.
        return AIMDFlowControl(
            self._config,
            initial_window=initial,
            # A window past runs disagreed about is still the best guess available, but it has
            # not earned the right to switch slow start off. See `shuffle_window_is_stable`.
            initial_window_stable=signature is None
            or shuffle_window_is_stable(self._hub, signature),
            effective_morsel_bytes=learned_channel_morsel_bytes(self._ctx),
            bdp_window=measured_bdp_window(self._config),
        )

    def recommend_morsel_target(
        self,
        families: Iterable[str] | None = None,
        plan: object | None = None,
        carried: frozenset[str] | None = None,
    ) -> tuple[int, int] | None:
        """Scale the per-morsel ``(rows, bytes)`` target down under memory pressure.

        Returns the recommended target, or ``None`` to keep the configured one (the
        common, unpressured case). A morsel only *batches* data — it never changes the
        result — so shrinking it is always safe; under pressure a smaller morsel just
        keeps the streaming working set tighter so the engine stays in memory longer
        before it must spill (the "size blocks to memory" lever). The reduction tracks
        the live `PressureMonitor` level and is floored so a morsel never degrades into
        an inefficiently tiny batch.

        Beyond pressure, the *row* count is also capped so the morsel's real byte working
        set — its rows times the widest LEARNED per-row footprint (`m_peak_bytes / rows`,
        measured, not the assumed `optimizer.row_bytes`) — stays within the byte budget.
        A workload whose rows proved far wider than assumed (embeddings, blobs) thus gets a
        row-count that keeps its true working set bounded even before RAM is pressured. A
        morsel only batches data, so this never changes the result; a cold store learns
        nothing and leaves the count at the pressure-only value (``None`` when unpressured).
        """
        # `classify()`, a pure read: the AIMD round is the one component that *samples* the
        # monitor (advancing its de-escalation average). Sizing a morsel must not.
        return morsel_target(
            self._config, self._pressure.classify(), self._mem_model, families, plan, carried
        )

    def recommend_parallelism(self) -> int | None:
        """Cores to fan out across when the machine is measurably oversubscribed, else `None`.

        The CPU counterpart to `recommend_morsel_target`. Memory has a pressure monitor, a
        budget, and a spill path; CPU had only the permitted core count, which says what the
        cgroup allows and nothing about what the scheduler delivers. When two workers share a
        node, a quota is binding, or a co-tenant has half the box, fanning out to the permitted
        count adds context switches and cache pressure without adding throughput — the query
        gets slower the harder the engine tries.

        `None` on a quiet machine (the common case), so the engine keeps its own default and
        nothing changes. See `policies.cpu_budget` for the deadband and the floor.

        Returns:
            The reduced core budget, or `None` to leave parallelism alone.
        """
        if self._config.execution.parallelism > 0:
            return None  # an explicit setting is an instruction, not an estimate
        return reduced_core_budget()

    def recommended_config(
        self,
        families: Iterable[str] | None = None,
        plan: object | None = None,
        carried: frozenset[str] | None = None,
    ) -> Config | None:
        """A `Config` with the pressure-scaled morsel target and contention-scaled fan-out,
        or ``None`` to keep the current one. The conductor activates it for the execution
        scope so the adaptation reaches both the in-process engine and the shipped worker
        config. `families` (the plan's operator kinds) narrows the learned width to this
        plan's own data, and `carried` (the columns that can actually flow) narrows the
        *planned* width to this query's own columns rather than its table's."""
        target = self.recommend_morsel_target(families, plan, carried)
        parallelism = self.recommend_parallelism()
        if target is None and parallelism is None:
            return None
        changes: dict[str, object] = {}
        if target is not None:
            changes["morsel_rows"], changes["morsel_bytes"] = target
        if parallelism is not None:
            changes["parallelism"], changes["parallelism_sensed"] = parallelism, True
            _report_reduced_parallelism()
        return _adapted(self._config, tuple(sorted(changes.items())))

    def estimated_bytes(self, plan: PhysicalPlan) -> int:
        """Estimated peak in-memory bytes for `plan` — its learned-blended dominant breaker.

        The figure `reserve` accounts and the spill gate compares against the budget.
        `0` when Kyber emitted no sizes. See `policies.spill_advice.SpillAdvisor`.
        """
        return self._spill.peak_bytes(plan)

    def estimate_is_advisory(self, plan: PhysicalPlan) -> bool:
        """Whether `estimated_bytes(plan)` rests on a guess, so no refusal may be based on it.

        Admission's rule (`policies.admission._rests_on_a_guess`), asked of the estimate the
        reservation charges. A guess routes a plan out-of-core but never fails a legitimate
        query; an estimate sized from measured or exact cardinalities is an enforced budget,
        and a denial of it is a real one. True when nothing was sized at all.
        """
        from batcher.carbonite.memory import binding_operator
        from batcher.carbonite.policies.admission import _rests_on_a_guess

        return _rests_on_a_guess(plan, binding_operator(plan))

    def denial_report(self, plan: PhysicalPlan, needed: int) -> str:
        """Why the shared pool refused `plan`'s reservation, in terms a user can act on.

        What the plan needs, the operator that binds that figure and the statistics it was
        sized from, and the budget it was refused against with what other work held of it.
        Read when the refusal happens, so a user has the facts without a profile running.

        Args:
            plan: The plan whose reservation `reserve` just refused.
            needed: The bytes that reservation asked for.

        Returns:
            A clause for the refusal's message.
        """
        from batcher.carbonite.memory import binding_operator

        text = f"it needs an estimated {needed:,} bytes"
        binding = binding_operator(plan)
        if binding is not None:
            evidence = binding.properties.provenance.name.lower()
            text += (
                f", the largest share at {binding.kind}#{int(binding.op_id)}, "
                f"sized from {evidence} statistics"
            )
        pool = current_process_pool()
        limit = pool.limit if pool is not None else self._pool_budget()
        held = pool.used if pool is not None else 0
        return (
            text + f"; the process-wide budget is {limit:,} bytes, "
            f"of which {held:,} were held by other work"
        )

    def should_spill(self, plan: PhysicalPlan) -> bool:
        """Whether `plan` should run out-of-core rather than in memory.

        The boolean form of `spill_reason`, which documents the two signals behind it.
        """
        return self._spill.spill_reason(plan) is not None

    def spill_reason(self, plan: PhysicalPlan) -> str | None:
        """*Why* `plan` must go out-of-core, or `None` when it need not.

        An estimate over budget is fixed by reshaping the plan; live pressure is fixed by
        finding what else holds memory. See `policies.spill_advice.SpillAdvisor`.
        """
        return self._spill.spill_reason(plan)

    def going_out_of_core(self) -> int:
        """Hand the allocator's retained pages back, at the moment a query starts spilling.

        Called by the executor once it has committed to the out-of-core path, not by the gate
        that decides it — the decision has three independent routes (admission's counter-offer,
        the spill estimate, and the resident input size) and only one of them passes through a
        live pressure reading, so trimming inside that reading covered a third of the spills and
        missed the two most common ones.

        Result-invariant, and never raises: it changes the process's resident set, never what a
        query computes and never whether it spills. Self-limiting through
        `memory.reclaim`'s backoff, so the shapes with no out-of-core path — which reach here and
        then fall back to memory — do not pay for it repeatedly.

        Two out-of-core entry points do not call it yet: an explicit `collect(spill=True)`, which
        routes in `api.terminal.core` before the resource manager is consulted, and the
        reservation-denied fallback in `api.orchestration.run`. Both reach `dist.spill`'s
        `spill_collect` directly, which is the one chokepoint all three share and so the place
        this belongs; moving it there is a change to a file another session is mid-edit in.

        Returns:
            Bytes the allocator reported releasing; `0` when the attempt was skipped by the
            cooldown, freed nothing, or the engine cannot report. The caller does not act on it.
        """
        from batcher.carbonite.memory.reclaim import reclaim_before_spill

        return reclaim_before_spill()

    def stats(self) -> dict[str, object]:
        """One reading of every resource Carbonite governs, for telemetry and `explain`.

        The buffer pool, the result cache, the concurrency limiter, and the pressure
        monitor each measure their own corner, and each was readable only by reaching for
        the object that owns it. Reading them together is what makes them a diagnosis: a
        query that spilled with an empty pool and a full cache was starved by *storage*,
        and one that spilled with a full pool and no cache was simply too big.

        Returns:
            A nested dict keyed by subsystem. Corners that were never created (no pool, no
            cache) are omitted rather than reported as zero, which would be a lie about a
            thing that does not exist.
        """
        from batcher._internal.hardware import swap_configured
        from batcher.carbonite.cache import current_result_cache
        from batcher.carbonite.memory.kernel import kernel_stats
        from batcher.carbonite.memory.ledger import memory_ledger
        from batcher.carbonite.memory.pool import current_process_pool, engine_pool_stats
        from batcher.carbonite.memory.reclaim import reclaim_stats
        from batcher.carbonite.policies.concurrency import process_limiter
        from batcher.carbonite.spill.disk import scratch_disk_stats

        level = self._pressure.classify()
        out: dict[str, object] = {
            "pressure_level": level.name,
            "envelope_bytes": self._envelope,
            # The two budget figures are this query's *share*, so without the share itself a
            # reader cannot tell a small envelope from a busy machine — which are opposite
            # problems with opposite fixes (add RAM, or admit fewer queries).
            "memory_share": self._share,
            "query_envelope_bytes": self._query_envelope,
            "soft_budget_bytes": self._spill.soft_budget(),
            "hard_budget_bytes": self._spill.hard_budget(),
            "headroom_bytes": self._pressure.headroom_bytes(),
            "admission": process_limiter(self._config).stats(),
            # The volume a spill would land on. Carbonite reported memory in detail and disk
            # not at all, so a query that spilled slowly — or died of ENOSPC — carried nothing
            # about the disk it spilled to. Two cached `statvfs` calls.
            "scratch_disk": scratch_disk_stats(),
            # The kernel's own verdict, which the byte accounting cannot supply: a query that
            # spilled with an empty pool and no cache was throttled at `memory.high` or is in a
            # cgroup already carrying an OOM kill. Empty off Linux.
            **kernel_stats(),
            # What the cheap alternative to spilling has achieved. A rising attempt count with
            # no released bytes is the signature of a process whose allocator arena is genuinely
            # live, which is what separates "the engine is holding memory it does not need" from
            # "the box is full" — opposite problems with opposite fixes.
            "reclaim": reclaim_stats(),
            # What overshooting the budget *means* on this node, which changes the answer and
            # which nothing else here reports. With swap it degrades: pages go out, the query
            # slows, it finishes. Without it — the default on Kubernetes and on every Ray
            # worker pod — the kernel kills the largest process, which is this one, and the
            # query is lost along with every partition it had already computed. No budget
            # reads it; it is here so a person tuning `memory.soft_limit` can see which node
            # they are on.
            "swap": swap_configured(),
            # What the pressure level's `max` collapses: each pool's reservation, the
            # resident set, and the resident bytes no pool was asked for (pyarrow, UDFs).
            "memory_ledger": memory_ledger(),
        }
        pool = current_process_pool()
        if pool is not None:
            out["pool"] = pool.stats()
        # The *other* pool. `pool` above is the one the control plane constructed and
        # charges its coarse per-query reservations to; the engine charges operator state
        # and the Flight transit buffers to a process-wide pool of its own, and on a real
        # query that is the larger footprint by far. Reported side by side because the pair
        # is the diagnosis: a query that spilled with Carbonite's pool nearly empty and the
        # engine's at its limit was bound by an estimate that was too low, not by the box.
        engine = engine_pool_stats()
        if engine is not None:
            out["engine_pool"] = engine
        cache = current_result_cache()
        if cache is not None:
            out["result_cache"] = cache.stats()
        flap = self._pressure.flap_rate()
        if flap is not None:
            out["pressure_flap_rate"] = flap
        return out

    def publish_stats(self) -> None:
        """Put this manager's reading on the event bus, so the metrics export can see it.

        `stats` answers "what did the envelope do" for one caller holding one manager.
        Every process-wide consumer — the Prometheus exposition, the dashboard, a log
        line — reaches the engine only through the bus, so without this the whole memory
        and spill picture stopped at whoever happened to hold the object.

        Published as three groups rather than one, because the reading covers three
        different concerns and a metrics backend names series by what they measure: memory
        (the envelope, its budgets, the pools, the kernel's own limits), admission (slots,
        queue depth, sheds), and the result cache. One group would name the cache's hit rate
        `batcher_memory_result_cache_hit_rate`, which is not what it measures.

        A no-op when nothing is listening, which is the default: the reading itself is not
        free (it walks the pool's accounting and consults the kernel), so a process
        exporting no metrics must not pay for it.

        Returns:
            None.
        """
        from batcher._internal import events

        if not events.listening():
            return
        stats = self.stats()
        for group in ("admission", "result_cache"):
            reading = stats.pop(group, None)
            if reading is not None:
                events.publish(events.RESOURCE, name=group, stats=reading)
        events.publish(events.RESOURCE, name="memory", stats=stats)

    def input_exceeds_budget(self, input_bytes: int) -> bool:
        """Whether reading the sources whole would not fit the memory envelope.

        The dominant term for a scan-heavy query, and the one the plan estimate never
        covered. See `policies.spill_advice.SpillAdvisor.input_exceeds_budget`.
        """
        return self._spill.input_exceeds_budget(input_bytes)

    def resident_total_exceeds_budget(
        self, input_bytes: int, plan: PhysicalPlan, *, held_bytes: int = 0
    ) -> bool:
        """Whether the resident input plus the plan's peak state overflows the envelope.

        The two terms coexist on the in-memory path and were only ever compared to the budget
        separately. See `policies.spill_advice.SpillAdvisor.resident_total_exceeds_budget`.
        """
        return self._spill.resident_total_exceeds_budget(input_bytes, plan, held_bytes=held_bytes)

    def resident_total_bytes(
        self, input_bytes: int, plan: PhysicalPlan, *, held_bytes: int = 0
    ) -> int:
        """The bytes the in-memory path holds: the figure `resident_total_exceeds_budget` weighs.

        `0` when the input is unsized. See `in_memory_charge` for what is reserved against it.
        """
        return self._spill.resident_total_bytes(input_bytes, plan, held_bytes=held_bytes)

    def in_memory_charge(self, need: int, plan: PhysicalPlan) -> int:
        """What the in-memory path reserves for a run that holds `need` bytes resident.

        `need` itself, so the bytes a query decided it could hold are the bytes it takes from
        the pool: deciding on the resident total and reserving only the plan's state let two
        queries that saw the same free bytes both read their input resident. Capped at the
        whole pool, but never below the plan's own state. A plan that needs more than the pool
        and has no out-of-core path runs resident as the last resort; capped, it still does so
        alone, and claims every byte while it runs, so concurrent work is not admitted into
        memory it is already over.

        Args:
            need: The resident total the in-memory route was chosen on.
            plan: The plan about to run.

        Returns:
            The bytes to pass to `reserve`.
        """
        return max(self.estimated_bytes(plan), min(need, self._pool_budget()))

    def recommend_spill_partitions(self, plan: PhysicalPlan) -> int | None:
        """Out-of-core buckets to shard `plan`'s spilled state into, or `None` to keep the
        caller's default. See `policies.spill_advice.SpillAdvisor.partitions`."""
        return self._spill.partitions(plan)

    def flap_rate(self) -> float | None:
        """This run's measured pressure-level flap rate, or `None` if too few samples.

        The producer side of the hysteresis loop: `__init__` reads a *past* run's rate back
        (`load_flap_rate` -> `hysteresis_alpha_from_flap`) to stiffen de-escalation for a
        workload that oscillates. Nothing measured it, so that read was always cold and the
        anti-oscillation mechanism never engaged. The conductor persists this at end of run.

        Returns:
            The fraction of sampled levels that reversed direction, or `None` when the
            monitor took fewer than two samples (nothing to conclude).
        """
        return self._pressure.flap_rate()

    def partitions_for_bounds(self, plan: PhysicalPlan, bounds: ResourceBounds | None) -> int:
        """Fewest spill buckets that make each bucket fit admission's counter-offer.

        The return leg of the Kyber-Carbonite contract; `0` when unconstrained. See
        `policies.spill_advice.SpillAdvisor.partitions_for_bounds`.
        """
        return self._spill.partitions_for_bounds(plan, bounds)

    def recommend_spill_compression(self, plan: PhysicalPlan) -> bool | None:
        """Whether spilling `plan` should compress its buckets, from the learned peak.

        `None` for an un-sized plan (keep the configured default). Lossless either way.
        See `policies.spill_advice.SpillAdvisor.compression`.
        """
        return self._spill.compression(plan)

    def _hard_budget(self) -> int:
        """Bytes *this query* may hold before it must spill — the one figure the spill gate
        and the scheduling grant share, so the two can never disagree."""
        return self._spill.hard_budget()

    def _pool_budget(self) -> int:
        """The **process-wide** envelope the shared buffer pool is sized to.

        Deliberately not `_hard_budget`, which is this query's *share* of it. The pool is
        one object serving every concurrent query and the transfer layer, so sizing it to a
        share would shrink the envelope out from under reservations Carbonite had already
        granted — and would do it differently depending on which query happened to call
        `reserve` last. The share bounds what a query plans to hold; the pool bounds what
        the process may hold, and those are different budgets.
        """
        return int(self._envelope * self._config.memory.hard_limit)

    @contextmanager
    def admit(self) -> Iterator[object]:
        """Hold an execution slot for the block, sized to what else is running.

        A context manager rather than a `validate`-style call because the slot must be
        held for the *duration* of execution, and a function that returns a verdict cannot
        bracket that — the query would be counted as running for as long as it took to
        decide, which is not the thing being bounded.

        Yields an `ExecutionGrant` whose `workers` is the rayon pool width this query
        should request. `workers=0` means unbounded, which is what a single query gets and
        what every query gets when `execution.max_concurrent_queries` is 0 (the default) —
        so an unconfigured deployment executes exactly as it did before this existed.

        Yields:
            The `ExecutionGrant` for this query.

        Raises:
            AdmissionTimeout: If the queue is full or the wait deadline passes.
        """
        from batcher.carbonite.policies.concurrency import execution_slot

        with execution_slot(self._config) as grant:
            try:
                yield grant
            finally:
                # The query is done, so whatever the allocator still holds beyond the
                # retention ceiling is pages no running query is using. Trimmed before the
                # slot is handed on, so no query admitted after it is running meanwhile. See
                # `memory.reclaim`. Against the process's reach, not `_envelope`, which
                # shrinks by everything the process holds.
                from batcher.carbonite.memory.reclaim import reclaim_if_retaining

                reclaim_if_retaining(self._pressure.reach_bytes())

    @contextmanager
    def reserve(self, m_bytes: int) -> Iterator[bool]:
        """Reserve `m_bytes` against the process-wide buffer pool for the block.

        Accounts the reservation on entry and releases it on exit (even if the
        block raises), so concurrent queries and the transfer layer see a single
        shared envelope. Yields whether the reservation fit; a `False` means the
        pool is already over budget and the caller should be on the spill path.
        The pool is sized to Carbonite's hard memory envelope — the same figure
        `should_spill` compares against, so the two decisions stay consistent.

        Storage yields to execution, in two steps — the two halves of Spark's unified
        memory model, which the cache implements but nothing used to invoke:

        1. **The pressure ladder.** `CacheStore.on_pressure` trims the cache as RSS
           climbs (three-quarters at `ELEVATED`, half at `SPILL`, everything at
           `CRITICAL`). The cache's own bytes are *not* accounted against the buffer
           pool, so without this the two budgets are disjoint and
           `result_cache_max_bytes + memory envelope` can exceed physical RAM — the
           cache silently shrinks the headroom every other Carbonite decision assumes.
           `classify()` (not `level()`) reads the level, so this does not consume the
           AIMD round's sample.
        2. **The exact deficit.** When the pool is still tighter than the request, the
           cache drops *precisely* the shortfall (lowest-value entries first) so its RAM
           goes back to the running query rather than squeezing it.

        Evicting a cache is result-invariant — it only costs a recompute — so this can
        never change an answer, only the memory the query gets to run in.
        """
        from batcher.carbonite.cache import current_result_cache

        pool = process_pool(self._pool_budget())
        cache = current_result_cache()
        if cache is not None:
            cache.on_pressure(self._pressure.classify())
            deficit = m_bytes - pool.available
            if deficit > 0:
                cache.evict_to_free(deficit)
        with pool.reserve(m_bytes) as granted:
            yield granted


#: The last adaptation `recommended_config` built: `(base, changes, adapted)`.
#:
#: Under sustained pressure or contention every query asks for the same adaptation of the
#: same base config, and handing back the *same* adapted object is what lets
#: `config_context` find it already resolved (its memo is by identity) instead of
#: re-validating an identical config on every query. Exact: the base is matched by identity
#: and is frozen, and the changes by value.
_ADAPTED: tuple[Config, tuple, Config] | None = None


def _adapted(base: Config, changes: tuple) -> Config:
    """`base` with `changes` applied to its execution section, reusing the last such object."""
    global _ADAPTED
    memo = _ADAPTED
    if memo is not None and memo[0] is base and memo[1] == changes:
        return memo[2]
    execution = dataclasses.replace(base.execution, **dict(changes))
    adapted = dataclasses.replace(base, execution=execution)
    _ADAPTED = (base, changes, adapted)
    return adapted


def _report_reduced_parallelism() -> None:
    """Say on the bus that contention, not the plan, narrowed the fan-out.

    Without this the reduction is invisible, and a narrowed fan-out is indistinguishable from
    an engine that failed to parallelize — two symptoms with opposite fixes (move the
    workload, or fix the plan). `oversubscription_note` was written for exactly this and had
    no caller, so the engine has been quietly asking for fewer cores and explaining it nowhere.

    Called only once a reduction has been decided, which keeps the note's second CPU probe off
    the quiet-machine path: `policies.cpu_budget._measure` exists because those probes were
    108 us of a 1.3 ms query, and a machine with no contention never reaches this.

    Never raises: this describes a decision that has already been taken.
    """
    try:
        from batcher._internal import events
        from batcher.plan.profile import Decision

        # `publish` drops the event with nobody listening, so building the note -- a second
        # full CPU probe -- for it was the cost of a contended query with no consumer.
        if not events.listening():
            return
        note = oversubscription_note()
        if not note:
            return
        events.publish(
            events.DECISION,
            **Decision(
                subsystem="carbonite",
                category="parallelism",
                summary=note,
            ).to_dict(),
        )
    except Exception as exc:  # pragma: no cover - observation must never fail a query
        from batcher._internal.logging import note_suppressed

        note_suppressed("carbonite", "report the reduced cpu fan-out", exc)


#: How long a read kept from both memory and the over-budget slot waits before it fails. Long,
#: because the slot's holder is one bucket's compute away from giving it back, and failing
#: early would turn two concurrent out-of-core queries into one failed one.
_READ_WAIT_S = 300.0


@contextmanager
def reserve_resident(n_bytes: int) -> Iterator[str]:
    """Hold `n_bytes` of data read back into memory against the process pool for the block.

    The pool is created at this process's envelope when nothing has created it yet. Most
    out-of-core work starts before anything does: an explicit `collect(spill=True)` and the
    automatic spill route both run ahead of the query's own reservation, and a Ray worker
    reducing a shuffle never makes one. A read that reserved only against an existing pool
    therefore reserved nothing on exactly the paths that read spilled state back.

    Always charged. A read that does not fit used to proceed with nothing reserved, so the
    next reservation sized itself against memory this one already held. It now waits briefly
    for capacity when it could fit, or goes over the envelope as the one read allowed past it,
    charged; `BufferPool.admit` says how. Refusing outright would strand a query that is
    already out of core with no way to make progress.

    Args:
        n_bytes: Bytes to hold for the duration of the block.

    Yields:
        ``"granted"``, or ``"emergency"`` for the read let past the envelope.

    Raises:
        MemoryBudgetExceededError: Another read held the over-budget slot for `_READ_WAIT_S`,
            or the machine itself is short of memory.
    """
    pool = current_process_pool()
    if pool is None:
        pool = process_pool(ResourceManager()._pool_budget())
    with pool.admit(n_bytes, wait_s=_READ_WAIT_S) as decision:
        yield decision
