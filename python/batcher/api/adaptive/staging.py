"""The adaptive stage loop: execute one breaker, re-optimize the rest (control plane, `api`).

The seam: this module is the *engine* of adaptivity — it owns the loop that runs one
pipeline breaker at a time, splices its exact-sized result back into the plan, and
manages the resources a staged query holds (the query-lifetime shuffle fleet, on-disk
intermediates, the worker-loss retry). It asks `gating` whether an estimate held and
`plan_surgery` where to cut; it makes no decisions of its own about *whether* to be
adaptive. That split keeps the resource-owning code (which needs a live cluster to
exercise) apart from the pure decision code.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import logging

import pyarrow as pa

from batcher._internal.logging import get_logger, log_kv, note_suppressed
from batcher.api.adaptive.gating import _estimate_accurate, _estimate_rows
from batcher.api.adaptive.plan_surgery import (
    BREAKERS,
    STRUCTURAL_BREAKERS,
    lowest_breaker,
    replace,
)
from batcher.io.source import InMemorySource, Source
from batcher.plan.logical import LogicalPlan, Scan, empty_result_schema
from batcher.plan.schema import SchemaRef
from batcher.plan.source_stats import derivation_key

_log = get_logger("api.adaptive")


__all__ = ["AdaptiveResult", "execute_adaptive"]


@dataclasses.dataclass(frozen=True, slots=True)
class AdaptiveResult:
    table: pa.Table
    decisions: list  # BuildSideDecision per join, across all re-optimized stages
    stages: int


#: How many staged loops this call is nested inside, so nothing re-enters the loop without
#: bound.
#:
#: The staged loop executes each stage through `run_relational`, which routes a distributed
#: plan through `orchestration.stages.execute_distributed` — the very place that decides
#: "this optimized plan needs staging". Unbounded, that decision is reachable from *inside*
#: staging, and its final stage is the whole residual plan, so a plan the loop could not cut
#: re-entered the loop on itself: `RecursionError`, not a `PlanError`, on
#: `test_diff_exists_mixed_correlation`. A `ContextVar` rather than a module global so
#: concurrent queries in one process (the `concurrency/` benchmarks' shape) do not see each
#: other's flag.
#:
#: A **depth** rather than a boolean, because one re-entry is not the pathology — unbounded
#: re-entry is, and forbidding the first also forbids the one case that makes progress. The
#: loop chooses its cuts from the plan the caller wrote; Kyber then re-optimizes each stage,
#: and eager aggregation rewrites a final stage `Aggregate(Join(a, b))` into
#: `Aggregate(Join(b, Aggregate(a)))` — a breaker beneath a join that the loop had already
#: decided it did not need to cut, and that `dist._dispatch` has no one-shot path for. That
#: is a *new* breaker, strictly below the root, so staging it materializes something and the
#: residual shrinks; re-entering on it terminates. Measured on a four-table star join with an
#: aggregate over it (`test_distributed_multi_table_join_matches_single_node[disk]`), which
#: raised `PlanError` on the disk transport while the same query ran on Flight.
#:
#: The bound is what keeps the recorded failure impossible rather than merely unlikely: even
#: an optimizer rewrite that did *not* make progress can only spend this budget and then get
#: the `PlanError` the caller would have got anyway.
_STAGED_RUN_DEPTH: contextvars.ContextVar[int] = contextvars.ContextVar(
    "batcher_staged_run_depth", default=0
)

#: Staged loops one query may nest. One outer loop plus one re-entry for an optimizer-
#: introduced breaker is the whole shape that occurs; anything deeper is a rewrite loop.
_MAX_STAGED_DEPTH = 2


def staged_depth_exhausted() -> bool:
    """Whether re-entering the staged loop is no longer allowed for this call."""
    return _STAGED_RUN_DEPTH.get() >= _MAX_STAGED_DEPTH


def execute_adaptive(
    plan: LogicalPlan,
    sources: list[Source],
    hub,
    *,
    distributed: bool = False,
    num_workers: int | None = None,
    transport: str = "auto",
    force_structural: bool = False,
) -> AdaptiveResult:
    """Run a plan with stage-boundary re-optimization.

    When `distributed`, each breaker stage fans out across Ray workers and its
    *exact* output cardinality feeds the next stage's optimizer — so even at scale
    join build-side and broadcast choices use measured sizes, not estimates. The
    mergeable algebra guarantees the result equals single-node.

    That is **the same mechanism and the same granularity as Spark AQE**, not a finer
    one: both re-plan the remainder of a query at a pipeline breaker, on the sizes the
    completed part measured. AQE also runs on one machine, in Spark's local mode, so
    what differs is where the loop runs — inside the Python process rather than in a JVM
    beside it — and what survives the query, which is the cross-run learned statistics and
    the bandit in `kyber.learning`. Do not
    restate this as re-planning *within* a stage; nothing here does that.

    Intermediate distributed stages keep their result *partitioned on disk* (a
    `MaterializedSource`) or on a persistent Flight fleet rather than collecting it
    to the driver, so a large multi-stage query never funnels every breaker's output
    through driver memory. Those intermediates are cleaned up once the query finishes.

    Fault tolerance: a worker that dies *within* a stage is recovered by the shuffle's
    lineage recompute. A persistent-fleet worker that dies holding an *already
    materialized* intermediate has no fine-grained recompute yet, so on that loss the
    whole query is retried (bounded) on a **fresh** fleet — the failed attempt tore the
    dead fleet down, and a new fleet on the surviving workers re-runs the deterministic
    query to the same result. The retry stays on the Flight path (a fresh single fleet),
    which avoids the cross-stage placement-group deadlock that *disabling* the fleet
    would reintroduce for a multi-stage query. So the persistent fleet is never *less*
    fault-tolerant than the default path it optimizes.
    """
    from batcher.config import active_config

    if not (distributed and active_config().distributed.persistent_fleet):
        return _execute_adaptive(
            plan,
            sources,
            hub,
            distributed=distributed,
            num_workers=num_workers,
            transport=transport,
            force_structural=force_structural,
        )

    from batcher._internal.logging import get_logger

    log = get_logger("api")
    # Bounded so a *persistent* failure (e.g. a real cluster shrink) surfaces instead of
    # looping; config-driven so a churning spot cluster (the `spot` profile) can ride out
    # more preemptions than the conservative default of 2.
    max_attempts = active_config().distributed.fleet_max_attempts
    last: BaseException | None = None
    for attempt in range(max_attempts):
        try:
            return _execute_adaptive(
                plan,
                sources,
                hub,
                distributed=distributed,
                num_workers=num_workers,
                transport=transport,
                force_structural=force_structural,
            )
        except _worker_loss_errors() as exc:
            # The fleet lost a worker holding a cross-stage intermediate. The failed
            # attempt already freed the dead fleet (its `finally`); retry on a fresh one.
            # A task that *raised* arrives as the same `RayTaskError` type, and re-running
            # the whole query for it repeats every side effect it had (a UDF, an LLM call)
            # only to fail the same way, so the fault taxonomy decides, not the type.
            from batcher.dist.executors.ray_runtime import is_worker_loss

            if not is_worker_loss(exc):
                raise
            last = exc
            log.warning(
                "persistent-fleet worker loss (%s); retry %d/%d on a fresh fleet",
                type(exc).__name__,
                attempt + 1,
                max_attempts,
            )
    # `last` is set by the loop above, which config validation guarantees runs at least once
    # (`distributed.fleet_max_attempts >= 1`). A config built past that validation would
    # otherwise reach `raise None`, which is a `TypeError` about `NoneType` in place of the
    # real problem — and, worse, would silently never run the query at all.
    if last is None:
        from batcher._internal.errors import ConfigError

        raise ConfigError(
            f"distributed.fleet_max_attempts must be at least 1, but is {max_attempts}, "
            f"so the staged query was never attempted.",
            hint="Set distributed.fleet_max_attempts to 1 or more.",
        )
    raise last  # exhausted retries — surface the last worker-loss error


def _worker_loss_errors() -> tuple[type[BaseException], ...]:
    """Exception types that *can* signal a lost worker; `is_worker_loss` decides which do.

    A `RayTaskError` also carries a task's own deterministic failure, so the type alone
    never licenses a retry. Built lazily so `ray` stays an optional import."""
    from batcher._internal.errors import ResourceError

    errs: tuple[type[BaseException], ...] = (ResourceError,)
    try:
        import ray

        errs = (*errs, ray.exceptions.RayActorError, ray.exceptions.RayTaskError)
    except (ImportError, AttributeError):  # pragma: no cover - ray absent, or too old
        pass
    return errs


def _execute_adaptive(
    plan: LogicalPlan,
    sources: list[Source],
    hub,
    *,
    distributed: bool = False,
    num_workers: int | None = None,
    transport: str = "auto",
    force_structural: bool = False,
    _fault_inject_stage=None,
) -> AdaptiveResult:
    """The adaptive stage loop (one attempt). `_fault_inject_stage` is a test hook
    invoked with the live fleet after each intermediate stage, to exercise cross-stage
    worker loss."""
    token = _STAGED_RUN_DEPTH.set(_STAGED_RUN_DEPTH.get() + 1)
    try:
        return _staged_loop(
            plan,
            sources,
            hub,
            force_structural=force_structural,
            distributed=distributed,
            num_workers=num_workers,
            transport=transport,
            _fault_inject_stage=_fault_inject_stage,
        )
    finally:
        _STAGED_RUN_DEPTH.reset(token)


def _staged_loop(
    plan: LogicalPlan,
    sources: list[Source],
    hub,
    *,
    distributed: bool = False,
    num_workers: int | None = None,
    transport: str = "auto",
    force_structural: bool = False,
    _fault_inject_stage=None,
) -> AdaptiveResult:
    """The loop itself, with `_STAGED_RUN_DEPTH` already raised by `_execute_adaptive`.

    `force_structural` says staging is the *only* execution route for this plan, so every
    breaker qualifies rather than only the ones `_worth_staging` judges informative. It is
    set by `orchestration.stages._stage_if_optimization_requires_it`, which knows something
    this loop cannot see: the plan **Kyber produced** from these sources has no one-shot
    distributed path even though the plan handed in here does. Without it that re-entry
    would ask `_worth_staging`, which reads the hub — so whether the query ran would depend
    on what previous runs had learned, which is the cross-run flakiness this whole path
    exists to remove.
    """
    from batcher import kyber

    srcs = list(sources)
    # Re-optimize each stage starting from the *optimized* logical structure, not the
    # raw plan. A stage is a subtree rooted at a pipeline breaker; in the raw plan a
    # join's condition can live in a `Filter` *above* that breaker (a comma/cross join
    # whose `WHERE` equality has not yet been folded into the join keys), so splitting
    # there would execute the join as a cartesian product. Folding keys, pushing
    # predicates, and reordering joins over the whole plan first makes every breaker
    # subtree self-contained — the per-stage loop then only refines cost-based choices
    # with measured cardinalities. Holds for single-node and distributed alike.
    #
    # But a `map_batches` operator is opaque to the IR (`to_ir` raises by design), and this
    # whole-plan optimize lowers to IR to run the rule engine — so skip it for a UDF plan
    # (the one-shot path never lowers one whole either; `_run_stage` dispatches every
    # map-carrying stage to `core.execute_with_udfs`, which walks it operator-by-operator).
    # Each self-contained relational stage is still optimized on its own by `run_relational`,
    # so the result matches the non-adaptive run instead of raising `NotImplementedError`.
    from batcher import core

    if not core.has_map_batches(plan):
        # Seed distinct counts BEFORE this optimize, exactly as the one-shot path does in
        # `orchestration.run.planning._optimize`. No file footer carries an `ndv`, and without
        # one the join estimator falls back to the PK-FK assumption `max(|L|, |R|)` — which is right
        # for a fact-to-dimension join and catastrophically wrong for a many-to-many key.
        # This call fixes the join order for the WHOLE query (and therefore which breaker
        # becomes stage 0), so planning it blind is not a refinement the per-stage loop can
        # recover: the stage it picks has already been chosen. TPC-H q5 at sf10 ordered
        # `customer ⋈ supplier` on `nationkey` here, estimated at 1.5M rows against an actual
        # 6.0 BILLION, and materializing that stage took the query past 100 GB resident.
        # Seeded, the same plan joins `lineitem ⋈ supplier` first and closes on the composite
        # `(o_custkey, s_nationkey) = (c_custkey, c_nationkey)` key.
        #
        # Idempotent and shared with the per-stage `run_relational`: a column measured here
        # lands in the hub and is never re-sketched, so this replaces the first stage's blind
        # pass rather than adding one.
        from batcher.api.terminal._metadata import seed_column_ndv

        seed_column_ndv(hub, srcs, plan)
        plan = kyber.optimize_logical(plan, sources=srcs, hub=hub)
    decisions: list = []
    stages = 0
    intermediates: list = []  # partitioned-on-disk/Flight sources, cleaned up at the end

    # A persistent shuffle fleet (when enabled) lets the distributed Flight path keep
    # each stage's result on the workers instead of collecting it to the driver: one
    # placement group + fleet is reserved for the whole query and every stage borrows
    # it, so there is no per-stage placement churn to deadlock against. Owned here and
    # freed once, in the `finally`. `None` (the default, or single-node/disk) leaves
    # each operator to spawn its own fleet — bit-identical to before.
    fleet = None
    fleet_token = None
    stack = contextlib.ExitStack()
    if distributed:
        from batcher.dist.fleet import maybe_spawn_query_fleet, session_fleet_lease, set_fleet

        # Hold the warm *session* fleet for the whole staged query. Each stage's operator
        # takes its own short lease, but between stages nothing would — and an intermediate
        # left partitioned on the workers is read in place by the next stage, so a teardown
        # in that gap destroys it. (The per-operator lease alone also let the idle timer
        # kill the fleet under any single stage running longer than it.)
        stack.enter_context(session_fleet_lease())
        fleet = maybe_spawn_query_fleet(num_workers, transport)
        if fleet is not None:
            fleet_token = set_fleet(fleet)

    from batcher.config import active_config

    reopt_error = active_config().optimizer.reoptimize_error
    from batcher.dist import fused_union_ids, requires_staging  # lazy: ray is optional

    try:
        while True:
            # Stage a breaker only when running it *separately* can teach the optimizer
            # something. A breaker whose output size is already known exactly costs a
            # materialization and returns a number the planner had: measured over the 22
            # TPC-H shapes, 17 of 51 staged breakers were in that state, so a third of
            # the loop's materializations bought nothing. Those now run inline, fused
            # into whatever subplan is staged above them.
            #
            # The exception is a distributed plan the one-shot dispatcher cannot route at
            # all, where staging is the only execution path rather than an optimization.
            # There every breaker qualifies, exact or not.
            structural = distributed and (force_structural or requires_staging(plan))
            # A union the aggregate above it maps into one shuffle must not be staged, at
            # either setting: staging it concatenates every branch on the driver — the exact
            # materialization the fused path exists to avoid — and leaves the aggregate
            # reading one already-merged source, so the fusion never happens.
            fused = fused_union_ids(plan) if distributed else set()
            accept = _stage_filter(fused, None if structural else _worth_staging(srcs, hub))
            target = lowest_breaker(plan, accept, STRUCTURAL_BREAKERS if structural else BREAKERS)
            if target is None:
                break
            final = target is plan
            # Pre-execution row estimate for this stage — gauges, after it runs,
            # whether the optimizer's cardinalities are proving trustworthy.
            est_rows = 0 if final else _estimate_rows(target, srcs, hub)
            # Intermediate stages may stay partitioned (materialize=False); the final
            # stage must collect a table to return.
            import time as _t

            _t0 = _t.perf_counter()
            log_kv(
                _log,
                logging.DEBUG,
                "stage start",
                stage=stages,
                op=type(target).__name__,
                final=final,
                est_rows=round(est_rows),
            )
            result, decs = _run_stage(
                target, srcs, hub, distributed, num_workers, transport, materialize=final
            )
            log_kv(
                _log,
                logging.DEBUG,
                "stage done",
                stage=stages,
                op=type(result).__name__,
                rows=getattr(result, "num_rows", None),
                seconds=round(_t.perf_counter() - _t0, 3),
            )
            decisions.extend(decs)
            stages += 1
            if final:
                return AdaptiveResult(_as_table(result, target), decisions, stages)
            # Splice a Scan over the breaker's result (exact-size) for the rest of the
            # plan. A `MaterializedSource` is scanned in place; a collected table is
            # re-wrapped as an in-memory source (the single-node / fallback path).
            src, schema = _stage_source(result, derivation_key(target, srcs))
            # A partitioned intermediate (disk `MaterializedSource` or
            # `FlightMaterializedSource`) owns resources (files / worker actors) freed
            # after the final result; duck-type on `cleanup` so both are tracked.
            if callable(getattr(src, "cleanup", None)):
                intermediates.append(src)
            # Test hook: simulate a cross-stage worker loss once this stage's result is
            # parked on the fleet but before the next stage reads it.
            if fleet is not None and _fault_inject_stage is not None:
                _fault_inject_stage(fleet)
            sid = len(srcs)
            srcs.append(src)
            plan = replace(plan, target, Scan(sid, schema))
            # `reoptimize_error` gate: if this stage's measured size matched its estimate
            # within tolerance, the optimizer's cardinalities are accurate — the rest
            # would re-plan to the same shape, so finish in one shot and stop breaking the
            # pipeline. Single-node (collected-table) path only; a distributed partitioned
            # intermediate stays adaptive and keeps measuring each stage.
            #
            # Never shortcut while the *residual* plan still has no one-shot distributed
            # path (a 4+-table bushy join) — the dispatcher would refuse it. The early exit
            # may skip re-optimization, never the staging the plan structurally requires.
            if (
                isinstance(result, pa.Table)
                and _estimate_accurate(result.num_rows, est_rows, reopt_error)
                and not (distributed and requires_staging(plan))
            ):
                break

        result, decs = _run_stage(
            plan, srcs, hub, distributed, num_workers, transport, materialize=True
        )
        decisions.extend(decs)
        return AdaptiveResult(_as_table(result, plan), decisions, stages + 1)
    finally:
        # Every release below is isolated, because they are ordered by dependency and the
        # expensive ones are last. An intermediate's `cleanup` reaches a Ray actor or a
        # filesystem, so it can fail for reasons that have nothing to do with the query —
        # and one raising here used to skip every remaining intermediate, the fleet
        # teardown, and the session lease. That leaks a whole placement group and its
        # worker actors for the life of the session, on a path whose only job is to give
        # resources back. "Best-effort" has to mean per release, not per block.
        for m in intermediates:
            _release("drop a staged intermediate", m.cleanup)
        # Free the query-lifetime fleet once, after every intermediate that borrowed
        # it has been read (the final stage already collected its result to a table).
        if fleet is not None:
            from batcher.dist.fleet import reset_fleet

            _release("unbind the query fleet", reset_fleet, fleet_token)
            _release("tear down the query fleet", fleet.cleanup)
        # Drop the query-scoped session-fleet lease last: every intermediate that read
        # from the warm fleet is gone, so it may now go idle (and time out) safely.
        _release("drop the session-fleet lease", stack.close)


def _release(what: str, release, *args) -> None:
    """Run one resource release, logging rather than raising.

    A release that raises inside a `finally` both replaces whatever the query was already
    raising and skips every release queued behind it, which is the opposite of what a
    teardown path is for.
    """
    try:
        release(*args)
    except Exception as exc:  # a teardown must not mask the real error
        note_suppressed("api", what, exc)


def _run_stage(
    node: LogicalPlan,
    sources: list[Source],
    hub,
    distributed: bool = False,
    num_workers: int | None = None,
    transport: str = "auto",
    *,
    materialize: bool = True,
) -> tuple[pa.Table | Source, list]:
    """Optimize + execute one stage, returning its result and join decisions.

    Each stage runs through the shared `run_relational` orchestrator — the same
    Kyber → Carbonite → Core contract loop the one-shot executors use — so an
    adaptive stage gets the full rule set, resource admission, spill, and the
    metadata feedback loop. Its inputs are already materialized sources with exact
    `row_count`, so the optimizer's estimator reads *measured* sizes for its
    build-side/broadcast/join-order choices, not guesses. With ``materialize=False``
    a distributed stage may return a `MaterializedSource` (result kept on disk).

    A stage carrying `map_batches` is opaque to Kyber, so it bypasses `run_relational` — but
    it still honours `distributed`: the `DistributedExecutor` fans the UDF/inference chain out
    across the workers (`dist.executors.map`), exactly as the one-shot path does. Running it
    through the single-node UDF orchestrator regardless — which is what this did — pinned every
    distributed `map_batches` pipeline (the batch-inference hot path, and Ray Data's home turf)
    to the **driver alone**, using one node of the cluster while the other fifteen sat idle.
    """
    from batcher import core

    ctx = core.ExecutionContext(
        columns=node.available_columns(),
        hub=hub,
        num_workers=num_workers,
        transport=transport,
    )

    if core.has_map_batches(node):
        if distributed:
            from batcher.api import executors

            return executors.select(node, distributed=True).execute(node, sources, ctx), []
        batches = core.execute_with_udfs(node, sources)
        return _table(batches, node), []

    from batcher.api.orchestration import run_relational

    return run_relational(node, sources, ctx, distributed=distributed, materialize=materialize)


def _as_table(result: pa.Table | Source, node: LogicalPlan) -> pa.Table:
    """The stage result as a table — reading a `MaterializedSource` back if needed."""
    if isinstance(result, pa.Table):
        return result
    return _table(list(result.iter_batches()), node)


def _stage_source(
    result: pa.Table | Source, derivation: str | None = None
) -> tuple[Source, SchemaRef]:
    """A source + schema to splice in for the next stage's scan over `result`.

    A `MaterializedSource` is passed through (scanned in place, shared-nothing); a
    collected table is wrapped as an `InMemorySource` (its exact `row_count` still
    feeds the optimizer).

    The wrap asks for no zone maps: this relation lives for one stage, so an O(rows)
    min/max pass over it would be recomputed and discarded on every run of the query —
    at sf10 that was 130-200 ms per collect, 13-17% of TPC-H Q9. The measured
    `row_count`, which is what re-optimization actually reads, costs nothing.

    It is also `ephemeral`, which is the same fact stated about the relation's *identity*
    rather than its bounds, and it has to be said separately because the distinct-count
    sketch is keyed by identity rather than gated on `zone_maps`. See
    `api.terminal._metadata.seed_column_ndv`.

    `derivation` (`plan.source_stats.derivation_key` of the stage's subplan) names the relation
    by how it was computed, so the plan built over it by the next stage is memoized like any
    other; without it that re-optimization missed the plan cache on every run of the query.
    Every statistics path still skips the source, on `ephemeral` alone.
    """
    if isinstance(result, pa.Table):
        batches = result.to_batches() or [pa.RecordBatch.from_pylist([], schema=result.schema)]
        return (
            InMemorySource(batches, zone_maps=False, ephemeral=True, derivation=derivation),
            SchemaRef.from_arrow(result.schema),
        )
    return result, SchemaRef.from_arrow(result.schema())


def _table(batches, node) -> pa.Table:
    if batches:
        return pa.Table.from_batches(batches, schema=batches[0].schema)
    # An empty stage result still has to carry the types a matching run would produce.
    # This used to be `pa.table({c: [] for c in ...})`, which types every column `null`
    # — so an adaptive re-plan that staged zero rows handed the next stage a schema the
    # non-adaptive path would have typed `int64`. Share the one neutral spelling.
    names = node.available_columns()
    return pa.Table.from_batches([], schema=empty_result_schema(node, names))


def _stage_filter(fused: set[int], worth):
    """`lowest_breaker`'s accept predicate: never stage a `fused` node, else defer to `worth`.

    `worth` is `None` when the plan structurally *must* stage (the dispatcher has no one-shot
    route), where every breaker qualifies. Even there a fused union is excluded — staging it
    is not an execution path the plan needs, it is the driver concatenation the fusion
    replaces. Returns `None` when there is nothing to exclude and no `worth`, so
    `lowest_breaker` keeps its own "accept everything" fast path.
    """
    if not fused:
        return worth
    if worth is None:
        return lambda node: id(node) not in fused
    return lambda node: id(node) not in fused and worth(node)


def _worth_staging(srcs: list[Source], hub):
    """A predicate for `lowest_breaker`: is this breaker's size still worth measuring?

    Staging trades a materialization for a measurement. When the optimizer already knows
    a breaker's output size exactly, that trade returns nothing, so the breaker is better
    executed inside a larger fused subplan. Anything less than exact still qualifies: an
    estimate the loop can correct is the whole reason the loop exists.

    Best-effort. If the estimate cannot be built or read, the breaker qualifies, which is
    the pre-existing behavior and never loses a measurement the loop would have taken.
    """
    from batcher.api.adaptive.gating import build_estimator
    from batcher.plan.stats import Provenance

    # Built **once per stage**, not once per candidate breaker. `build_estimator` re-reads the
    # learned bundle and re-collects every source's statistics, and it carries the memo that
    # makes estimating a plan cheap — so constructing one inside the predicate paid both costs
    # per node walked and then threw the memo away, on a walk that visits every breaker of the
    # plan on every iteration of the stage loop.
    try:
        estimator = build_estimator(srcs, hub)
    except Exception as exc:  # an estimate must never break staging
        note_suppressed("api", "build the estimator for staging", exc)
        estimator = None

    def accept(node: LogicalPlan) -> bool:
        if estimator is None:
            return True
        try:
            # `Provenance` is ordered strongest-trust *first* (EXACT=0 … DEFAULT=4), so the
            # test for "less than exact" is `> EXACT`. Comparing `>= DEFAULT` instead — as
            # this did — accepted only the pure Selinger guess and rejected HISTOGRAM,
            # SKETCH and LEARNED, which is nearly every breaker in a warmed-up process.
            # The loop then staged almost nothing: the join above a `learned`-sized
            # aggregate chose its build side from that estimate rather than from the
            # measured size, and adaptive re-optimization got quietly *weaker* the more the
            # learning loop knew.
            return estimator.estimate(node).provenance > Provenance.EXACT
        except Exception as exc:  # pragma: no cover - an estimate must never break staging
            note_suppressed("api", "read breaker provenance for staging", exc)
            return True

    return accept
