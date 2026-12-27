"""The relational conductor: Kyber optimizes, Carbonite admits, Core executes, metadata flows back.

`run_relational` is the one sequence every relational terminal goes through, single-node,
distributed or an adaptive stage. It holds the query's admission slot and scoped config,
then routes the plan in-memory, out-of-core or across the cluster.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from typing import TYPE_CHECKING

import pyarrow as pa

from batcher._internal.errors import PlanError
from batcher.api.adaptive.gating import note_one_shot_ops
from batcher.api.orchestration import chunked as _chunked
from batcher.api.orchestration import phases
from batcher.api.orchestration.chunked import run_chunked
from batcher.api.orchestration.run.execute import _as_declared, _execute_in_memory
from batcher.api.orchestration.run.learning_loops import (
    _close_learning_loops,
    _close_resident_free_loops,
)
from batcher.api.orchestration.run.planning import _admit, _optimize
from batcher.api.orchestration.sizing import (
    DEFAULT_PARTITIONS,
    carried_columns,
    partitions_from_physical,
    projected_input_bytes,
    proven_empty_table,
    resident_input_bytes,
    run_scope,
)
from batcher.api.orchestration.stages import (
    execute_distributed,
    measured_spill_collect,
    resolve_sources,
    spill_to_disk,
)
from batcher.api.orchestration.topn_seeding import run_seeded_topn
from batcher.config import active_config, config_context
from batcher.core.runtime import query_scope

if TYPE_CHECKING:
    from batcher.core import ExecutionContext
    from batcher.io.source import Source
    from batcher.kyber.rules.selection import BuildSideDecision
    from batcher.plan.logical import LogicalPlan


def run_relational(
    plan: LogicalPlan,
    sources: list[Source],
    ctx: ExecutionContext,
    *,
    distributed: bool = False,
    materialize: bool = True,
) -> tuple[pa.Table | Source, list[BuildSideDecision]]:
    """Run one relational (non-UDF) plan through Kyber → Carbonite → Core.

    `distributed` fans the plan out across Ray workers using Carbonite's scheduling
    envelope. The distributed executor makes its own shape and partition decisions, so the
    *logical* plan is shipped and single-node rewrites are not overlaid; the mergeable
    algebra is what guarantees the result equals single-node.

    When `execution.adaptive_morsel_sizing` is on (the default) and memory is under
    pressure, Carbonite's pressure-scaled morsel target is activated for the execution
    scope, reaching both the in-process engine and the shipped worker config. That is a
    smaller streaming working set when memory is tight, and a no-op when it is not, so an
    unpressured query stays byte-identical on every path.

    Args:
        plan: The logical plan to run.
        sources: The plan's bound sources, in scan order.
        ctx: The execution context: metadata hub, transport, profile, requested columns.
        distributed: Run across the Ray cluster rather than on this machine.
        materialize: Return a table rather than a streaming source.

    Returns:
        The result and the optimizer's per-join build-side decisions — telemetry the
        adaptive executor reports and the one-shot executors ignore.

    Raises:
        PlanError: Carbonite's admission policy rejected the plan.
    """
    # Outermost, because the resource manager below already reads what past runs learned.
    with run_scope(distributed, ctx.num_workers) as hardware:
        return _run_admitted(
            plan, sources, ctx, hardware, distributed=distributed, materialize=materialize
        )


def _run_admitted(
    plan: LogicalPlan,
    sources: list[Source],
    ctx: ExecutionContext,
    hardware,
    *,
    distributed: bool,
    materialize: bool,
) -> tuple[pa.Table | Source, list[BuildSideDecision]]:
    """`run_relational` inside the run's machine scope: admission, sizing, then the plan."""
    from batcher import carbonite

    # One manager for the whole query, not one per question. It carries a `PressureMonitor`
    # whose hysteresis average is documented as "per-`ResourceManager` and therefore
    # per-query" — constructing a second one here to ask a second question gave that monitor
    # a fresh, immediately-discarded average, which is the opposite of what the smoothing is
    # for. Sharing it is both the cheaper and the more faithful reading. It also holds the
    # query's memory grant, which every manager the run builds copies.
    rm = carbonite.ResourceManager(hub=ctx.hub)
    # Hold an execution slot for the whole run, and narrow this query's pool to its share
    # of the machine. Both are no-ops when `execution.max_concurrent_queries` is 0, which
    # is the default — so an unconfigured deployment executes exactly as before.
    #
    # The grant is threaded through the SAME `config_context` the adaptive morsel sizing
    # already uses rather than a second mechanism: one scoped-config path means one place
    # where "what does this query think the machine looks like" is answered.
    #
    # `query_scope` wraps the whole thing so the execution has a cancellable id and Ctrl-C
    # reaches it. It is outermost of the three because a query queued for an admission slot
    # should be interruptible too — a user waiting on a full queue is exactly who reaches
    # for Ctrl-C, and a scope inside `admit()` would not have been entered yet.
    #
    # The memory grant is revalidated once the slot is granted, and the query is sized only
    # then: sized before it queued, it ran against memory read before the wait.
    with query_scope(), rm.admit() as grant:
        rm.revalidate()
        with _with_grant(_adapted_sizing(rm, plan), grant):
            return run_seeded_topn(
                plan,
                sources,
                ctx,
                lambda target: _run_relational(
                    target,
                    sources,
                    ctx,
                    rm,
                    hardware,
                    distributed=distributed,
                    materialize=materialize,
                ),
                materialize=materialize,
            )


def _adapted_sizing(rm, plan: LogicalPlan) -> contextlib.AbstractContextManager:
    """The config scope that applies Carbonite's morsel sizing for this plan, or a no-op."""
    if active_config().execution.adaptive_morsel_sizing:
        # Pass the hub so the morsel target reflects the *learned* per-family peak memory
        # (Carbonite's `LearnedMemoryModel` over recorded `m_peak_bytes`), not just live
        # pressure. Restricting the learned width to *this plan's* operator families keeps a
        # narrow plan from being throttled by a wide aggregate measured in an earlier query.
        from batcher.plan.visitor import walk

        families = {type(node).__name__ for node in walk(plan)}
        # The plan goes with them so a **cold** store can still size the morsel (the learned
        # width exists only after a run of this shape, and the first run of a multimodal
        # pipeline is the one that OOMs); `carried_columns` goes with it because a node's
        # `available_schema` over-states what flows — see that function.
        adapted = rm.recommended_config(families, plan, carried_columns(plan))
        if adapted is not None:
            return config_context(adapted)
    return contextlib.nullcontext()


@contextlib.contextmanager
def _with_grant(scope, grant):
    """Apply `grant.workers` to the active config for the block, inside `scope`.

    Nested inside the adaptive-sizing scope rather than replacing it: that scope may have
    adjusted the morsel target from learned statistics, and narrowing the pool must not
    discard it.
    """
    with scope, narrowed_to_grant(grant):
        yield


@contextlib.contextmanager
def narrowed_to_grant(grant):
    """Run the block with the engine's pool width set to what admission granted.

    Split out of `_with_grant` so the `map_batches` executor can apply the same narrowing.
    That path holds an admission slot too (`api.executors.UdfExecutor`), and it runs
    relational operators on the engine between its Python stages -- so without this it
    would take a slot sized against the other running queries and then ask for a
    full-width rayon pool anyway, which is the oversubscription the grant exists to
    prevent. The relational path reaches it through `_with_grant`, which also carries the
    adaptive-sizing scope; there is no such scope on the UDF path, which is the only
    difference between the two callers.

    A falsy `workers` means unbounded -- the single-query case, and the default when
    `execution.max_concurrent_queries` is 0 -- and yields with the config untouched.
    """
    workers = getattr(grant, "workers", 0)
    if not workers:
        yield
        return
    current = active_config()
    execution = current.execution
    # The slot is a share of this host's cores, so it binds this process's engine and no
    # distributed worker -- unless the width it narrows was the user's own instruction.
    sensed = execution.parallelism == 0 or execution.parallelism_sensed
    narrowed = current.replace(
        execution=dataclasses.replace(execution, parallelism=workers, parallelism_sensed=sensed)
    )
    with config_context(narrowed):
        yield


def _run_relational(
    plan: LogicalPlan,
    sources: list[Source],
    ctx: ExecutionContext,
    owner,
    hardware,
    *,
    distributed: bool = False,
    materialize: bool = True,
) -> tuple[pa.Table | Source, list[BuildSideDecision]]:
    """The Kyber → Carbonite → Core body, run under the (possibly adapted) config.

    `owner` is the query's resource manager, whose pressure monitor every manager this run
    builds shares (`carbonite.ResourceManager(owner=...)`).
    """
    from batcher._internal.logging import ensure_configured

    ensure_configured()
    started = time.perf_counter()  # the join-strategy bandit's per-run reward clock

    # `hardware` is what Kyber plans for. Distributed runs plan against the cluster's *binding*
    # worker (smallest cores and RAM), so a cache- or memory-sized threshold tracks the
    # workers rather than a possibly-fat driver.
    #
    # Resolved once, by `run_scope`, because it does two jobs: it sizes the plan, and it names
    # the machine class every machine-unit learned value in this run is keyed by. The bandit's
    # arm, the broadcast crossover and the build-side priors are all written after the run
    # and read while planning the next one, and both halves run on this driver about work
    # done on those workers. Keyed by the driver they name the wrong machine; keyed by two
    # independent lookups they can disagree across an autoscale, which files a value under a
    # key nothing ever reads. One resolution, one ambient scope, both halves inside it.
    planned: list[tuple[LogicalPlan, list[BuildSideDecision]]] = []
    try:
        table, decisions = _run_relational_planned(
            plan,
            sources,
            ctx,
            hardware,
            started,
            owner,
            planned,
            distributed=distributed,
            materialize=materialize,
        )
    except BaseException as exc:
        # The success closers run only when the body returns, so without this a run that
        # ran out of memory left no trace and the next plan repeated it. Kept apart from
        # every success statistic, inside the same machine scope they are written in.
        from batcher.api.tuning import record_failed_run

        wall_ms = (time.perf_counter() - started) * 1000.0
        record_failed_run(ctx.hub, plan, planned, exc, wall_ms)
        raise
    return _as_declared(plan, table), decisions


def _run_relational_planned(
    plan: LogicalPlan,
    sources: list[Source],
    ctx: ExecutionContext,
    hardware,
    started: float,
    owner,
    planned: list[tuple[LogicalPlan, list[BuildSideDecision]]],
    *,
    distributed: bool,
    materialize: bool,
) -> tuple[pa.Table | Source, list[BuildSideDecision]]:
    """The body of `_run_relational`.

    Appends the optimized plan and its join decisions to `planned` once they exist, so a
    failure after that point is charged to the strategies that ran.
    """
    from batcher import kyber

    opt, logical_opt, decisions = _optimize(plan, sources, ctx, hardware=hardware)
    planned.append((logical_opt, decisions))
    if ctx.profile is not None:
        from batcher.api.terminal.profile import record_plan

        record_plan(ctx.profile, opt, plan, distributed, decisions, sources)

    # Kyber's zone-map rules can *prove* a plan empty and record that by rewriting the root
    # to `Limit(x, 0)`. Executing it would read every source in full and throw every row
    # away — worse than not having proved it, since the proof drops the `Filter` and with it
    # the predicate the source would have used to skip files. The proof only exists after
    # optimization, which is why the raw-plan pre-gate in `metadata_answer` cannot see it.
    if materialize:
        empty = proven_empty_table(logical_opt, plan)
        if empty is not None:
            kyber.record_execution(ctx.hub, plan, 0)
            return empty, decisions

    phases.begin("carbonite.validate")
    mark = time.perf_counter()
    rm, verdict, must_spill = _admit(opt, decisions, ctx, owner, distributed=distributed)
    phases.record("carbonite.validate", time.perf_counter() - mark, profile=ctx.profile)

    if distributed:
        result = execute_distributed(
            logical_opt,
            plan,
            sources,
            ctx,
            rm,
            opt,
            decisions,
            materialize=materialize,
            phase=phases.record,
            started=started,
        )
        return result, decisions

    # Three signals route a single-node plan out-of-core: admission's counter-offer, the
    # spill estimate, and the input size. The input is the dominant one on a scan-heavy
    # query, because the in-memory path resolves every source to Arrow *before* the engine
    # runs — a 600M-row scan is resident in full even when the query returns four rows.
    input_bytes = projected_input_bytes(sources, opt.source_projections, opt.scanned_source_ids())
    # `resident_total_exceeds_budget` subsumes the input-only check: the input and the plan's
    # peak state are concurrent here, less what the process already holds (`resident_input_bytes`).
    held = resident_input_bytes(sources, opt.source_projections, opt.scanned_source_ids())
    over = rm.resident_total_exceeds_budget(input_bytes, opt, held_bytes=held)
    spill = must_spill or rm.should_spill(opt) or over
    # Before either path reads the whole input, stream the largest source into the engine when
    # the plan's shape allows it (`orchestration.chunked`).
    streamed = run_chunked(plan, opt, ctx, sources, input_bytes=input_bytes, spill=spill)
    if streamed is not None:
        _close_resident_free_loops(
            plan, logical_opt, ctx, rm, sources, streamed.num_rows, decisions, started=started
        )
        return streamed, decisions
    refused = _chunked.refused_for_memory()  # never answered by reading every source in
    spill = spill or refused
    if spill:
        phases.begin("core.execute.spilled")
        mark = time.perf_counter()
        spilled = spill_to_disk(logical_opt, sources, ctx, rm, opt, verdict)
        phases.record("core.execute.spilled", time.perf_counter() - mark, profile=ctx.profile)
        if spilled is not None:
            _close_resident_free_loops(
                plan, logical_opt, ctx, rm, sources, spilled.num_rows, decisions, started=started
            )
            return spilled, decisions
        # An *advisory* infeasibility rests on a `Provenance.DEFAULT` guess: worth routing
        # out-of-core, but a guess must never fail a legitimate query (the admission
        # contract), so fall through to the in-memory path instead of raising.
        if refused:
            raise _chunked.memory_refusal_error()
        if must_spill and not verdict.advisory:
            raise PlanError(
                "plan does not fit the memory envelope and has no out-of-core path "
                f"(binding constraint: {verdict.binding_constraint}"
                + (f" at {verdict.binding_op}" if verdict.binding_op else "")
                + ")"
            )

    # Reserve the estimated envelope against the process-wide buffer pool for the duration
    # of execution, so concurrent queries draw on one budget. When the reservation does not
    # fit, prefer the out-of-core path over racing them into an OOM — reserve-before-allocate
    # is only real if a `False` actually changes behavior. The sources are read only once the
    # reservation is decided: resolving them first held every one in memory before the
    # budget had been asked.
    #
    # The charge is the total the in-memory route was chosen on, the resident input with the
    # plan's working state, not the state alone: deciding on one figure and reserving another
    # let two queries that saw the same free bytes both read their input resident.
    need = max(rm.estimated_bytes(opt), rm.resident_total_bytes(input_bytes, opt, held_bytes=held))
    with rm.reserve(rm.in_memory_charge(need, opt)) as granted:
        if not granted:
            from batcher.plan.profile.usage import UsageStopwatch

            parts = partitions_from_physical(opt) or DEFAULT_PARTITIONS
            # As in `spill_to_disk`: this path runs unmetered engine dispatches, so the
            # whole-phase reading and the spill meter are the only account of what it did.
            watch = UsageStopwatch()
            phases.begin("core.execute.spilled")
            mark = time.perf_counter()
            spilled = measured_spill_collect(logical_opt, sources, parts, ctx, watch)
            phases.record("core.execute.spilled", time.perf_counter() - mark, profile=ctx.profile)
            if spilled is not None:
                rows = spilled.num_rows
                _close_resident_free_loops(
                    plan, logical_opt, ctx, rm, sources, rows, decisions, started=started
                )
                return spilled, decisions
            # Out-of-core is unavailable, and running resident here is running without the
            # lease the pool just refused. A spill that cannot happen does not turn the
            # denial into permission; only an estimate that rests on a guess does, by the
            # admission contract.
            if not rm.estimate_is_advisory(opt):
                raise _reservation_denied(rm.denial_report(opt, need))
        resolved = resolve_sources(sources, opt, ctx)
        # The phase a reader came for: everything above it is planning (`orchestration.phases`).
        phases.begin("core.execute")
        mark = time.perf_counter()
        table = _execute_in_memory(logical_opt, plan, opt, ctx, resolved)
        phases.record("core.execute", elapsed := time.perf_counter() - mark, profile=ctx.profile)
        kyber.plan_cache.record_outcome(opt, elapsed * 1e3)  # the memo's regret guard
        note_one_shot_ops(opt)  # what the run had to guess, for the staging gate

    _close_learning_loops(
        plan, logical_opt, ctx, rm, sources, resolved, table, decisions, started=started
    )
    if ctx.profile is not None:
        # Recorded *after* execution, not at admission: the interesting figures are the
        # envelope's high-water mark and the cache's hit rate, and at admission neither has
        # happened yet. Without it a profile shows the plan and the timings but not the
        # memory conditions, and the same plan reads as fast with headroom and slow at the
        # edge of the budget.
        from batcher.api.terminal.profile import resource_decision

        ctx.profile.decisions.append(resource_decision(rm))
    return table, decisions


def _reservation_denied(why: str) -> Exception:
    """The refusal for a denied reservation whose plan has no out-of-core path to take."""
    from batcher._internal.errors import MemoryBudgetExceededError

    return MemoryBudgetExceededError(
        f"the memory reservation for this plan was denied: {why}. The plan has no out-of-core "
        "path; raise memory.max_memory_bytes, wait for concurrent queries to finish, or run it "
        "distributed"
    )
