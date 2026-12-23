"""Plan and admit: one Kyber run over the plan, then one Carbonite verdict on the result.

The first two steps of the contract loop that `run_relational` sequences. `_optimize` reads
source statistics and the learned state and calls Kyber once; `_admit` asks Carbonite whether
the physical plan fits and turns a memory-binding refusal into a spill counter-offer. Both are
reused by `fast_path` and `prepared`, which skip the rest of the orchestration.
"""

from __future__ import annotations

import logging
import time

from batcher._internal.errors import PlanError
from batcher._internal.logging import get_logger, log_kv
from batcher.api.orchestration import phases
from batcher.api.source_stats import planning_source_stats

_log = get_logger("api.run")


def _log_decisions(opt, decisions, verdict, *, distributed: bool) -> None:
    """Record the plan verdict at INFO and each join's build-side choice beside it.

    This is what makes ``verbosity="verbose"`` mean what it says: the optimizer's choices
    exist as `Decision` objects on the profile, but the profile is an artifact you read
    afterwards. INFO rather than DEBUG, because a join order flipping or an admission
    verdict turning infeasible is what an operator wants to see without opting into
    per-phase timing noise.
    """
    log_kv(
        _log,
        logging.INFO,
        "plan admitted" if verdict.feasible else "plan infeasible",
        ops=len(opt.ops),
        feasible=verdict.feasible,
        binding=verdict.binding_constraint or "none",
        binding_op=verdict.binding_op or "none",
        distributed=distributed,
    )
    for i, decision in enumerate(decisions):
        log_kv(
            _log,
            logging.INFO,
            "join build side",
            join=i,
            build=("right" if decision.swapped else "left"),
            broadcast=decision.broadcast,
            left_rows=round(decision.left_rows),
            right_rows=round(decision.right_rows),
            why=decision.provenance,
        )


def _optimize(plan, sources, ctx, *, hardware=None):
    """Collect source statistics, seed the learner, and run Kyber once.

    One optimizer run yields both the physical plan (for admission and costing) and the
    optimized *logical* plan, which the distributed and out-of-core executors read their
    derived join keys and pushed predicates from. Computing both here is what keeps those
    paths from re-running the whole pipeline.
    """
    from batcher import kyber
    from batcher.api.terminal._metadata import seed_column_ndv

    phases.begin("collect_source_stats")
    mark = time.perf_counter()
    # Reuse the conductor's already-collected stats when present: the metadata-answer
    # attempt for a missed count()/is_empty() collected them, so a terminal op reads each
    # source's footer once across both passes.
    source_stats = planning_source_stats(sources, ctx.hub, plan, ctx.source_stats)
    phases.record("collect_source_stats", time.perf_counter() - mark, profile=ctx.profile)

    phases.begin("kyber.optimize_full")
    mark = time.perf_counter()
    # No file footer carries a distinct count, so without this seeding a query's *first*
    # run orders its joins blind.
    seed_column_ndv(ctx.hub, sources, plan)
    # The hardware Kyber plans for, resolved once by the caller: it also keys the machine-
    # scoped learned state (`planning_for`), and resolving it twice across an autoscale is
    # how a read and a write come to disagree.
    result = kyber.optimize_full(
        plan, sources=sources, hub=ctx.hub, source_stats=source_stats, hardware=hardware
    )
    phases.record("kyber.optimize_full", time.perf_counter() - mark, profile=ctx.profile)
    return result


def _admit(opt, decisions, ctx, owner, *, distributed: bool):
    """Ask Carbonite whether the plan fits, and record what it decided.

    The manager it builds reads the run's adapted and narrowed config, which `owner`, built
    before that config was applied, does not. It shares `owner`'s pressure monitor, so the
    query keeps one: two monitors per run left each with its own hysteresis state and flap
    count, so whichever one the end-of-run persistence read had seen only half the readings
    (the audit's M6).

    A memory-binding "infeasible" verdict is a spill-friendly counter-offer rather than a
    hard stop: the plan will not fit memory, so it routes out-of-core. Any *other* binding
    constraint has no spill remedy, so it is a real failure.

    Returns:
        The resource manager, the verdict, and whether the plan must spill.

    Raises:
        PlanError: The plan is infeasible for a reason spilling cannot fix.
    """
    from batcher import carbonite

    # Hub-backed so admission, spill, and reservation size from the learned per-family peak
    # memory (measured `m_peak_bytes`) rather than the plan estimate alone. Result-invariant:
    # a spill or reservation choice only changes where data lives.
    rm = carbonite.ResourceManager(hub=ctx.hub, owner=owner)
    verdict = rm.validate(opt)
    _log_decisions(opt, decisions, verdict, distributed=distributed)
    if ctx.profile is not None:
        from batcher.api.terminal.profile import admission_decision, verdict_summary

        ctx.profile.carbonite_summary = verdict_summary(verdict)
        ctx.profile.decisions.append(admission_decision(verdict))

    must_spill = not verdict.feasible and verdict.binding_constraint == "memory"
    if not verdict.feasible and not must_spill:
        raise PlanError(
            f"plan is infeasible (binding constraint: {verdict.binding_constraint}"
            + (f" at {verdict.binding_op}" if verdict.binding_op else "")
            + ")"
        )
    return rm, verdict, must_spill
