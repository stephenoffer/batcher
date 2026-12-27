"""Conductor-level adaptive-tuning decisions — activate the learned choices, close the loops.

`api` is the only layer allowed to import `kyber`, `carbonite`, `core`, `metadata`, `dist`,
`config` and `plan` together, so it is where the learned decisions each subsystem *exposed but
left dormant* get ACTIVATED, and where the measured outcomes get RECORDED back so the learning
actually happens. Kyber ships the read side of a decision (e.g. ``learned_join_strategy``); this
module supplies the missing write side (``record_join_strategy`` after the join runs) and the
few conductor-only decisions (learned worker fan-out, learned distribute size, the learned spill
codec / partition seed).

Everything here is **best-effort** (a malformed hub, a cold store, or any read/write error yields
the default and never raises into the hot path) and **result-invariant**: it tunes performance
and scheduling only — a partition count only shards, a credit window only buffers, a compression
codec is lossless, a strategy arm picks a semantically-equivalent algorithm, a distribute / worker
choice only decides *where* the identical result is produced. A first run over a cold hub is
byte-for-byte the pre-tuning behavior.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import TYPE_CHECKING, Any

from batcher._internal.logging import note_suppressed
from batcher.config import active_config, config_context
from batcher.plan.logical import Aggregate, Distinct, Join, Sort, Union, Window

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from batcher.core import ExecutionContext
    from batcher.io.source import Source
    from batcher.kyber.rules.selection import BuildSideDecision
    from batcher.metadata.hub import MetadataHub
    from batcher.plan.logical import LogicalPlan
    from batcher.plan.physical import PhysicalPlan
    from batcher.plan.resource import SchedulingEnvelope

__all__ = [
    "auto_num_partitions",
    "distributed_grant",
    "learned_num_workers",
    "learned_output_rows",
    "record_distributed",
    "record_failed_run",
    "record_join_outcomes",
    "record_run_feedback",
    "spill_compression_scope",
    "total_source_rows",
]

# A stateful pipeline breaker whose measured output volume is worth learning for spill /
# shuffle partition sizing (and whose presence means partition sizing even applies).
_BREAKERS = (Aggregate, Sort, Distinct, Window, Join, Union)

#: Cores each worker holds when a one-node cluster runs several. A lone worker shuffles a join
#: through one task a side: TPC-H q13 at SF100 on 16 cores took 68 s with one worker, 26 s with
#: four or eight and 38 s with sixteen, while q3 and q18 hardly moved.
_ONE_NODE_WORKER_CORES = 4


# --- learned reads (conductor decisions) -----------------------------------------------------
def learned_output_rows(hub: MetadataHub | None, plan: LogicalPlan) -> float | None:
    """The measured output-row size learned for `plan`'s signature, or `None` cold.

    Reads the same ``kyber.stats`` feedback ``record_execution`` writes, so a recurring query's
    routing decision can start from what it *actually* produced last time rather than a first-run
    estimate. Size-only — it steers a where-to-run choice, never a result.
    """
    if hub is None:
        return None
    try:
        from batcher.kyber.learned_tuning import learned_signature_rows
        from batcher.kyber.signature import plan_signature

        return learned_signature_rows(hub, plan_signature(plan))
    except Exception as exc:  # pragma: no cover - learning must never break routing
        note_suppressed("api", "read learned output-row estimate", exc)
        return None


def learned_num_workers(
    hub: MetadataHub | None, plan: LogicalPlan, sources: list[Source], most: int
) -> int | None:
    """Worker fan-out sized from the learned/estimated data volume, or `None` cold.

    Targets ``target_rows_per_task`` rows per worker over the volume the workers actually
    **process**, clamped to ``[1, most]`` so it never over-asks the cluster. Returns
    ``None`` when nothing is known, so the caller keeps its own default. Worker count only shards
    the work — the mergeable algebra makes the result identical for any count.

    The sizing volume is ``max(input rows, learned output rows)``, not the output rows alone. A
    worker's cost is dominated by the rows it *scans and shuffles*, not by the rows the query
    emits: sizing a 7.5M-row TPC-H join from the 5 rows its ``GROUP BY`` returns asked for one
    worker and stranded the scan on a single node. The learned output count still participates via
    the ``max`` so a row-*expanding* plan (a fan-out join, an ``unnest``) — which does more work
    than its input implies — is sized up rather than down.
    """
    if hub is None or most <= 0:
        return None
    try:
        # The scan/shuffle volume the workers must chew through...
        rows = total_source_rows(sources)
        # ...but never less than what this shape is known to *emit* (a row-expanding plan).
        emitted = learned_output_rows(hub, plan)
        if emitted is not None and (rows is None or emitted > rows):
            rows = emitted
        if rows is None or rows <= 0:
            return None
        target = active_config().optimizer.target_rows_per_task
        if target <= 0:
            return None
        return min(max(1, math.ceil(rows / target)), most)
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("api", "size worker count", exc)
        return None


def auto_num_partitions(plan: LogicalPlan, sources: list[Source], hub: MetadataHub | None) -> int:
    """Data-sized spill/shuffle partition count for `plan` (used when the user gives none).

    Targets ~``target_rows_per_task`` rows and ``target_bytes_per_task`` bytes per partition,
    taking the larger count — the same sizing rule Kyber uses for breaker parallelism — over
    the rows this breaker was *measured* shuffling last time (``learned_shuffle_rows``), else
    over Kyber's estimate of them. The measurement replaces the estimate inside the rule, not
    the rule: seeding the count from rows alone skipped the byte half, and a wide relation
    sized to 16 partitions cold sized to 4 once its rows were learned (M4). Falls back to
    ``DEFAULT_PARTITIONS`` when the size is unknown. A partition count only shards — the merged
    result is identical.
    """
    from batcher.api.orchestration import DEFAULT_PARTITIONS, _clamp_partitions
    from batcher.kyber import load_learned_stats
    from batcher.kyber.cardinality import CardinalityEstimator

    measured = _learned_shuffle_rows(hub, plan)
    try:
        learned = load_learned_stats(hub) if hub is not None else None
        est = CardinalityEstimator(sources=sources, learned=learned)
        rows = measured if measured is not None else est.estimate(plan).rows
        opt = active_config().optimizer
        target = opt.target_rows_per_task
        if rows <= 0 or target <= 0:
            return DEFAULT_PARTITIONS
        row_parts = math.ceil(rows / target)
        # Also shard by bytes so a few wide rows (GB blobs/embeddings) don't land a huge
        # partition on one task: take the larger of the row- and byte-derived counts.
        width = est.row_width(plan, opt.row_bytes)
        byte_parts = math.ceil(rows * width / max(1, opt.target_bytes_per_task))
        return _clamp_partitions(max(row_parts, byte_parts))
    except Exception as exc:  # sizing must never break a query
        note_suppressed("api", "size partitions", exc)
        return DEFAULT_PARTITIONS


def _learned_shuffle_rows(hub: MetadataHub | None, plan: LogicalPlan) -> float | None:
    """The rows this breaker was measured shuffling last time (``record_run_feedback``), or None.

    Lets a recurring stage shard to fit memory on its first re-run instead of from a cold
    estimate. A partition count only shards — any value yields the identical result.
    """
    if hub is None:
        return None
    try:
        from batcher.kyber.learned_tuning import learned_shuffle_rows
        from batcher.kyber.signature import plan_signature

        return learned_shuffle_rows(hub, plan_signature(plan))
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("api", "read learned shuffle rows", exc)
        return None


def spill_compression_scope(rm, opt: PhysicalPlan):
    """Config scope forcing the learned spill codec for `opt`, or a no-op when unlearned.

    Carbonite's ``recommend_spill_compression`` reads the LEARNED peak memory: a large, IO-bound
    out-of-core state compresses (trade CPU for less disk/network), a small one does not. IPC
    self-describes its codec, so the un-spilled result is byte-identical whichever way this falls —
    a pure throughput lever. `None` (un-sized plan) keeps the configured default.
    """
    try:
        compress = rm.recommend_spill_compression(opt)
    except Exception as exc:  # pragma: no cover - a learned read must never break spilling
        note_suppressed("api", "read learned spill-compression scope", exc)
        return contextlib.nullcontext()
    if compress is None:
        return contextlib.nullcontext()
    cfg = active_config()
    codec = "zstd" if compress else None
    if cfg.memory.spill_compression == codec:
        return contextlib.nullcontext()
    memory = dataclasses.replace(cfg.memory, spill_compression=codec)
    return config_context(dataclasses.replace(cfg, memory=memory))


def _most_workers(topology: Mapping[str, Any]) -> int:
    """The widest fan-out to derive for a cluster: one worker a node, or several on a lone node.

    `execute_distributed` replaces the derived count with its own fill on a multi-node cluster
    and takes it as given on one node, where capping it at the node count left one worker.
    """
    nodes = int(topology.get("nodes", 0))
    if nodes != 1:
        return nodes
    return max(1, int(topology.get("cpus", 0)) // _ONE_NODE_WORKER_CORES)


def distributed_grant(
    rm, opt: PhysicalPlan, plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext
) -> tuple[int | None, SchedulingEnvelope]:
    """Resolve the distributed run's worker fan-out and shuffle-credit envelope from learning.

    Sizes the envelope's ``n_tasks`` from the measured data volume (when the user gave none) and
    warm-starts the shuffle credit window from the window this signature converged on last time.
    Both are pure scheduling levers — AIMD still governs the window actually used and the mergeable
    algebra keeps the result identical for any worker count — so a cold hub reproduces the default
    grant exactly.

    The returned worker count is the user's **explicit** ``num_workers`` (or ``None``), never the
    derived one: ``execute_distributed`` reads a non-``None`` value as a user override and skips its
    cluster-filling fan-out (one worker per node). Handing it a *derived* count therefore stranded
    every non-explicit query on however many workers the data-volume heuristic guessed — a 7.5M-row
    join sized from its 5-row GROUP BY output ran on 2 of 16 nodes. The derived count still travels
    in ``envelope.n_tasks``, which is exactly where ``execute_distributed`` looks for it before
    applying the cluster fill.
    """
    from batcher import dist
    from batcher.kyber.signature import plan_signature

    workers = ctx.num_workers
    derived = workers
    if derived is None:
        try:
            most = _most_workers(dist.cluster_topology())
        except Exception as exc:  # topology probe must never break a query
            note_suppressed("api", "read cluster topology for the distributed grant", exc)
            most = 0
        derived = learned_num_workers(ctx.hub, plan, sources, most)
    envelope = rm.scheduling_envelope(opt, derived)
    max_credits = max((op.bounds.c_max_credits for op in opt.ops), default=0)
    if max_credits > 0:
        # `derived` is the worker count, and in a hash shuffle every reducer fetches from
        # every mapper — so it is also the number of channels one reducer has open at once.
        # This is the measurement `credit_ceiling(channels=)` was written for and, until
        # now, never received from anything that runs.
        window = rm.grant_credits(max_credits, signature=plan_signature(plan), channels=derived)
        envelope = dataclasses.replace(envelope, credits=window)
    return workers, envelope


# --- feedback writes (close the learning loops) ----------------------------------------------
def record_run_feedback(
    hub: MetadataHub | None,
    plan: LogicalPlan,
    logical_opt: LogicalPlan,
    decisions: list[BuildSideDecision],
    *,
    out_rows: int,
    input_rows: int | None,
    wall_ms: float,
) -> None:
    """Fold one relational run's measured outcomes into the learned-decision stores.

    Closes three loops the read side already consumes: the breaker's shuffled volume
    (``learned_shuffle_rows`` → spill/shuffle fan-out), a group-by's cardinality reduction
    (``learned_partial_agg``), and — for an unambiguous single-join plan — the join-strategy bandit
    and the hash-vs-sort-merge crossover (``learned_join_strategy`` /
    ``learned_sort_merge_min_rows``). Every write is
    best-effort; each recorded signal only steers a later *performance* choice, never a result.
    """
    if hub is None:
        return
    try:
        from batcher.kyber.learned_tuning import record_group_reduction, record_partition_rows
        from batcher.kyber.signature import plan_signature

        if isinstance(plan, _BREAKERS):
            record_partition_rows(hub, plan_signature(plan), float(out_rows))
        if isinstance(plan, Aggregate) and plan.group_keys and input_rows:
            record_group_reduction(hub, plan_signature(plan), float(out_rows), float(input_rows))
        record_join_outcomes(hub, logical_opt, decisions, wall_ms)
    except Exception as exc:  # pragma: no cover - recording must never break a query
        note_suppressed("api", "record run feedback", exc)


def record_join_outcomes(
    hub: MetadataHub | None,
    logical_opt: LogicalPlan,
    decisions: list[BuildSideDecision],
    wall_ms: float,
    *,
    distributed: bool = False,
) -> None:
    """Record an executed join's strategy and timing so the bandit learns.

    Handled only for a plan with exactly one join (so the whole-query wall time is unambiguously
    that join's, and the single decision maps to the single join). The executed strategy (``None``
    → the engine's default hash) and the measured wall time feed the UCB1 strategy bandit and the
    hash-vs-sort-merge crossover. Each is a choice among equivalent algorithms, so the learning
    changes throughput only.

    A shape's first completed run is not recorded (``first_join_run``): its wall time is mostly
    sketching and planning, which no strategy pays twice. Each record is keyed by the
    conditions SELECTION stamped on the decision, the ones the learners were read under.
    """
    if hub is None or wall_ms <= 0.0:
        return
    try:
        from batcher.kyber.learned_tuning import (
            first_join_run,
            record_broadcast_timing,
            record_join_strategy,
            record_sort_merge_timing,
        )
        from batcher.kyber.signature import plan_signature

        joins = _all_joins(logical_opt)
        if len(joins) != 1 or len(decisions) != 1:
            return
        join, dec = joins[0], decisions[0]
        # Key the reward on the signature SELECTION actually looked the arm up under. The
        # ENFORCE phase runs after SELECTION and may rewrite the join's inputs (a runtime
        # filter lands on them), so `plan_signature` of the *finished* plan is a different
        # key than the one the bandit read — recording under it would teach an arm that is
        # never consulted. `BuildSideDecision.signature` carries the right one; the fallback
        # keeps a decision from an older shape working.
        sig = dec.signature or plan_signature(join)
        if first_join_run(hub, sig):
            return
        strategy = join.strategy or "hash"
        # The bandit's reward must not depend on how much data this particular run saw: the
        # same signature runs over 1M rows today and 50M tomorrow, and a raw wall-time reward
        # would permanently condemn whichever arm drew the large input. Hand it the join's
        # total input size so it can price the arms per row.
        rows = float(dec.left_rows + dec.right_rows)
        record_join_strategy(hub, sig, strategy, wall_ms, rows, dec.context)
        if strategy in ("hash", "sort_merge"):
            # `BuildSideDecision` records the *pre-swap* orientation, so a swap moves the
            # left side into the build position. This is the x-axis of the hash-vs-sort_merge
            # crossover fit; feeding it `min(l, r)` mislabels every byte-driven swap.
            build_rows = dec.left_rows if dec.swapped else dec.right_rows
            record_sort_merge_timing(hub, strategy, float(build_rows), wall_ms, dec.context)
        # Feed the broadcast-vs-shuffle crossover, whose recorder had no caller at all —
        # so `learned_broadcast_max_bytes` always returned `None` and the threshold never
        # moved off its static default. Only on the distributed path: broadcasting is
        # replication *across workers*, so a single-node hash join is not a "shuffle" and
        # would poison the fit.
        if distributed and dec.build_bytes > 0.0:
            arm = "broadcast" if dec.broadcast else "shuffle"
            record_broadcast_timing(hub, arm, float(dec.build_bytes), wall_ms, dec.context)
    except Exception as exc:  # pragma: no cover - recording must never break a query
        note_suppressed("api", "record join outcomes", exc)


def record_distributed(
    hub: MetadataHub | None,
    logical_opt: LogicalPlan,
    decisions: list[BuildSideDecision],
    wall_ms: float,
    *,
    plan: LogicalPlan | None = None,
    channels: Sequence[Mapping[str, Any]] = (),
) -> None:
    """Close a distributed run's learning loops: the join bandit, and the shuffle window.

    The window is learned from what the workers' channels measured, never from the driver's
    grant. The grant is the warm start read back and clamped, and recording it taught the next
    run its own starting point: after a congested run took an opening 8 down to 1, the store
    learned 8. `carbonite.policies.record_shuffle_evidence` learns where the receivers' rounds
    moved the window, weighted by the bytes each delivered, and nothing from a trace too short
    to trust.

    Args:
        hub: The metadata hub, or `None` when learning is off.
        logical_opt: The optimized plan that ran.
        decisions: Kyber's join decisions for it.
        wall_ms: The run's wall time.
        plan: The plan as written, which the shuffle window is keyed by, as the grant reads
            it (`distributed_grant`); `None` learns no window.
        channels: One evidence record per receiving worker and stage.
    """
    record_join_outcomes(hub, logical_opt, decisions, wall_ms, distributed=True)
    if hub is None or plan is None or not channels:
        return
    from batcher.carbonite.policies import record_shuffle_evidence
    from batcher.kyber.signature import plan_signature

    try:
        record_shuffle_evidence(hub, plan_signature(plan), channels)
    except Exception as exc:  # learning must never fail a query that finished
        note_suppressed("api", "record the shuffle window the channels moved to", exc)


def record_failed_run(
    hub: MetadataHub | None,
    plan: LogicalPlan,
    planned: list[tuple[LogicalPlan, list[BuildSideDecision]]],
    exc: BaseException,
    wall_ms: float,
) -> None:
    """Keep a run that raised as failure evidence, apart from what successful runs teach.

    The closers above run only after a run returns, so a run that ran out of memory left
    nothing behind and the next plan repeated it. This keeps it under the shape (`"query"`)
    and, for a plan with one join, under the strategy that join ran (`"join"`), keyed as the
    join bandit keys its arms. Nothing is folded into a success statistic.

    Args:
        hub: The metadata hub, or `None` when learning is off.
        plan: The plan as written, which the success statistics key the shape by.
        planned: The optimized plan and its join decisions, once optimization finished; empty
            when the run failed before that.
        exc: The exception the run raised.
        wall_ms: Wall time from the run's start to the failure.
    """
    if hub is None:
        return
    try:
        from batcher.kyber.signature import plan_signature
        from batcher.metadata.failure_evidence import failure_kind, record_failure

        kind = failure_kind(exc)
        record_failure(hub, "query", plan_signature(plan), kind, wall_ms)
        for logical_opt, decisions in planned:
            joins = _all_joins(logical_opt)
            if len(joins) != 1 or len(decisions) != 1:
                continue
            join, dec = joins[0], decisions[0]
            # The bandit drops residency from its keys; so does this, or the evidence lands
            # under a key its reader never asks for.
            context = dataclasses.replace(dec.context, residency=None) if dec.context else None
            record_failure(
                hub,
                "join",
                dec.signature or plan_signature(join),
                kind,
                wall_ms,
                arm=join.strategy or "hash",
                context=context,
            )
    except Exception as err:  # pragma: no cover - recording must never mask the failure
        note_suppressed("api", "record a failed run", err)


# --- small shared helpers --------------------------------------------------------------------
def _all_joins(node: LogicalPlan) -> list[LogicalPlan]:
    """Every `Join` node in `node` (pre-order)."""
    from batcher.plan.visitor import children

    out: list[LogicalPlan] = [node] if isinstance(node, Join) else []
    for child in children(node):
        out.extend(_all_joins(child))
    return out


def total_source_rows(sources: list[Source]) -> int | None:
    """Total row count across `sources` (cheap footer reads), or `None` if any is unknown.

    Feeds the group-reduction learner an input size without touching a single row.
    """
    total = 0
    for s in sources:
        rc = s.row_count() if hasattr(s, "row_count") else None
        if rc is None:
            return None
        total += rc
    return total
