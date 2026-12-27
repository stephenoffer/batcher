"""SELECTION-phase rules — cost-based physical algorithm choice.

Today this is adaptive join build-side selection. The runtime hash join builds its
hash table on the *right* input and probes with the left. Building the smaller input
is faster and uses less memory, so this rule compares the **cost** of each orientation
of every inner join and swaps the sides when the swapped orientation is cheaper
(semantics-preserving for inner joins — the output columns carry the same values, just
sourced from the swapped side). The cost model folds the build-vs-probe asymmetry
(`hash_build_row` ≠ `hash_probe_row`) and the memory axis, and is calibrated from
measured `op_stats`, so this decision reflects the real engine and *learns* across
executions (its cardinalities sharpen via the MetadataHub).

`adaptive_build_side` is the pure rewrite (returning its decisions for telemetry);
`build_side_rule` is the `plan_rule` body that pulls the estimator/cost model from the
`OptimizerContext` and records its decisions on `ctx.notes`. It is registered as the
`adaptive_build_side` rule in `Phase.SELECTION` (see
`kyber.registry.register_builtin_rules`).
"""

from __future__ import annotations

import dataclasses

from batcher.kyber.cardinality import CardinalityEstimator
from batcher.kyber.cost import CostModel
from batcher.kyber.learned_tuning import (
    JOIN_ARMS,
    learned_broadcast_max_bytes,
    learned_join_strategy,
    learned_sort_merge_min_rows,
)
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.signature import plan_signature
from batcher.kyber.stats.distribution import overlap_fraction
from batcher.kyber.stats.estimator import _ordinal_range
from batcher.metadata.outcome_context import OutcomeContext, residency_of
from batcher.plan.logical import (
    Join,
    JoinOutputCol,
    LogicalPlan,
    Scan,
    Union,
)
from batcher.plan.stats import RelStats
from batcher.plan.visitor import children, with_children

__all__ = ["BuildSideDecision", "adaptive_build_side", "build_side_rule"]


# The build-side broadcast byte threshold lives in `OptimizerConfig.broadcast_max_bytes`
# (the single source of truth shared with the distributed executor's runtime guard):
# below it, replicating the build side is cheaper than shuffling the probe side
# (cf. Spark's autoBroadcastJoinThreshold). Byte-based, not row-based, so a few rows
# of wide payloads (embeddings, blobs) aren't mistakenly broadcast. The choice only
# affects data movement, never the result — a performance knob, not a correctness one.

# When neither side is broadcast-small but both exceed this, prefer a sort-merge
# join (no hash table over a huge build side). Also a performance knob — every
# strategy yields the same relation.
# Build-side row floor above which a hash table is large enough that sort-merge's
# bounded-memory merge is worth its encoding cost. Set high because hash beats SMJ
# until the build genuinely strains memory: a build of this many narrow-key rows is a
# multi-GB hash table. Below it (the common case, including selective joins whose small
# side is still > 1M rows) a hash join over the smaller side wins.
SORT_MERGE_MIN_ROWS = 50_000_000.0

# ...and the same floor stated in the units the gate is actually about. Sort-merge is
# chosen for one reason — the hash table over the build side would not comfortably fit
# memory — and a row count is a poor proxy for that, because it says nothing about the
# machine or about how wide the rows are. Measured on TPC-H sf10, `lineitem ⋈ orders`
# on `orderkey`: the cost model put the build on the 57M-row `lineitem` side, which
# cleared the row floor, and the resulting sort-merge join ran **10.4 s at 2.3x
# parallelism against 1.5 s at 20x** for the hash join the bandit later replaced it with
# — a 7x penalty on the first several executions of every large join, on a 184 GB machine
# where that build is under a gigabyte.
#
# So the gate now also asks whether the hash table would actually strain the machine. A
# hash build costs roughly three times the build side's bytes resident (keys, payload,
# and the table itself), and past the point where that would occupy half of memory the
# bounded-memory merge is the right answer. Hence `bytes > memory / 6`.
#
# **The byte test only overrules the row floor when the build size is *bounded*, not merely
# estimated**, and that qualifier is the whole safety argument. A byte figure is
# `rows x width`, so it is only as good as the row count behind it. For a join-free build —
# a scan under filters and projections — that count has a hard ceiling: the scan's own EXACT
# row count, which no filter can exceed. For a build that is itself a *join output* it has
# none, because the size is a product of guesses that compound.
#
# TPC-H q5 is the case that proves it. Its `customer ⋈ supplier` edge on `nationkey` is
# many-to-many, its build side is a join output, and relaxing the gate on that estimate took
# the query from 880 ms to **OOM-killed at 134 GB resident**. Sort-merge is a memory guard; it
# may be stood down on a bound, never on a guess.
#
# `memory_bytes` is `0` when the probe cannot answer, which disables the byte half and
# leaves the row floor exactly as it was.
_SORT_MERGE_MEMORY_SHARE = 6.0

#: How far over the replication budget a *bounded* build side must be before the bandit
#: stops offering the broadcast arm at all (see `_admissible_arms`).
#:
#: Not 1.0, deliberately. At the budget itself the byte estimate and the executor's
#: measurement routinely disagree in both directions, and being wrong there is cheap — the
#: decline costs about a budget's worth of driver reading. The arm is only withheld where
#: the estimate would have to be off by more than this factor for broadcast to be viable,
#: which is the range where exploring it buys nothing and costs a full driver-side read of
#: the build relation.
_BROADCAST_ARM_MARGIN = 4.0


@dataclasses.dataclass(frozen=True, slots=True)
class BuildSideDecision:
    left_rows: float
    right_rows: float
    swapped: bool
    provenance: str
    broadcast: bool = False
    cost_delta: float = 0.0  # cost(current) − cost(swapped); > 0 means the swap saves
    # Bytes of the side that ends up hashed/replicated. The broadcast-vs-shuffle crossover
    # is a *byte* threshold (`broadcast_max_bytes`), so its learned fit needs bytes, not
    # rows — and only Kyber, which has the row widths, can supply them.
    build_bytes: float = 0.0
    # Whether the build side's size is measured rather than guessed. The sort-merge memory
    # guard may only be stood down on a measurement (see `_SORT_MERGE_MEMORY_SHARE`), and the
    # bandit's arm set honours the same qualifier.
    build_measured: bool = False
    # The plan signature SELECTION used to look up this join's learned strategy arm.
    #
    # It must be carried, not recomputed from the finished plan, because the two are not the
    # same key. The ENFORCE phase runs *after* SELECTION and legitimately rewrites a join's
    # inputs — a runtime/sideways filter lands directly on them — which changes the join's
    # structural signature. The bandit then *read* under the pre-ENFORCE signature and the
    # conductor *wrote* the reward under the post-ENFORCE one, so the arm it learned could
    # never be found again and the loop silently never closed. Stamping the key here makes
    # read and write the same key by construction, whatever ENFORCE does afterwards.
    signature: str = ""
    # The conditions this join's learned outcomes are keyed by (`metadata.outcome_context`),
    # stamped for the reason `signature` is: the conductor records the run under exactly the
    # conditions the bandit read under, rather than recomputing them from a finished plan.
    context: OutcomeContext | None = None


def adaptive_build_side(
    plan: LogicalPlan,
    estimator: CardinalityEstimator,
    cost_model: CostModel | None = None,
    *,
    broadcast_max_bytes: int | None = None,
    sort_merge_min_rows: float | None = None,
    sort_merge_min_bytes: float = 0.0,
) -> tuple[LogicalPlan, list[BuildSideDecision]]:
    """Rewrite inner joins so the cheaper-to-build input is the build side.

    `cost_model` defaults to a model over the same estimator with the configured
    coefficients, so cost always drives the decision even when called outside the
    optimizer context (e.g. the adaptive re-optimization loop).

    `broadcast_max_bytes` / `sort_merge_min_rows` override the strategy thresholds —
    `build_side_rule` passes the values *learned* from measured timings (see
    `kyber.learned_tuning`); when `None` the static config default and module floor
    stand, so every existing caller is unchanged. `sort_merge_min_bytes` is the build-side
    byte floor the row floor is ANDed with (see `_SORT_MERGE_MEMORY_SHARE`); `0.0` — the
    default, and what a caller with no hardware profile passes — disables that half and
    leaves the row floor alone. Thresholds only pick among equivalent physical algorithms,
    so learning them never changes the result."""
    decisions: list[BuildSideDecision] = []
    cost = cost_model or CostModel(estimator)
    max_bytes = broadcast_max_bytes if broadcast_max_bytes is not None else _broadcast_max_bytes()
    smr = sort_merge_min_rows if sort_merge_min_rows is not None else SORT_MERGE_MIN_ROWS
    return (
        _rewrite(plan, estimator, cost, decisions, max_bytes, smr, sort_merge_min_bytes),
        decisions,
    )


def _broadcast_max_bytes(l3_cache_bytes: int = 0, workers: int = 1) -> int:
    """Build-side broadcast threshold in bytes, resolved against the cache or the cluster.

    Delegates to `OptimizerConfig.resolved_broadcast_max_bytes`, so a pinned value wins and an
    auto (`0`) value is sized to what the strategy actually depends on: L3 residency on one
    node, and the network trade against a `workers`-wide shuffle on a cluster. The single
    source of truth shared with the distributed executor's runtime guard; a function (not an
    inlined read) so tests can patch the planner's threshold.
    """
    from batcher.config import active_config

    return active_config().optimizer.resolved_broadcast_max_bytes(l3_cache_bytes, workers)


def build_side_rule(plan: LogicalPlan, ctx: OptimizerContext) -> LogicalPlan:
    """Cost-based join build-side selection. Needs estimated input sizes (sources),
    and records its decisions on the context for explain/telemetry.

    The broadcast byte threshold and the sort-merge row floor are taken from what the
    hub has *learned* from measured broadcast-vs-shuffle and hash-vs-sort-merge timings
    (falling back to the static defaults cold); then any per-signature learned
    join-strategy arm overrides the cost-model choice. All three are choices among
    equivalent physical algorithms, so the result is invariant."""
    if not ctx.sources:
        return plan
    # Sized to the fan-out this plan targets. `worker_count > 1` means the join will be run
    # across a cluster, where broadcast-vs-shuffle is a network trade rather than a cache one
    # and the crossover is orders of magnitude higher — see `resolved_broadcast_max_bytes`.
    # Without this the planner declined every dimension table larger than a quarter of one
    # L3, so the distributed broadcast path was reachable only for the very smallest joins.
    cache_default = _broadcast_max_bytes(ctx.hardware.l3_cache_bytes, ctx.hardware.worker_count)
    # Whether the inputs are already in memory. It moves the fixed cost of every run that the
    # crossovers fit, so they are learned and read per residency.
    residency = residency_of(ctx.sources)
    read_as = OutcomeContext(residency=residency)
    learned_bmax = learned_broadcast_max_bytes(ctx.hub, default=cache_default, context=read_as)
    max_bytes = learned_bmax if learned_bmax is not None else cache_default
    learned_smr = learned_sort_merge_min_rows(ctx.hub, SORT_MERGE_MIN_ROWS, context=read_as)
    smr = learned_smr if learned_smr is not None else SORT_MERGE_MIN_ROWS
    # Both sort-merge floors are per-*task* quantities compared against whole-relation
    # estimates, so on a cluster they have to be scaled by the fan-out the join will actually
    # be cut into. A co-partition shuffle hashes one bucket per reducer, so a reducer's build
    # is `build_bytes / workers` — but the guard reads the *whole* build against *one node's*
    # memory. On a sixteen-worker cluster that declares a build sixteen times larger than it
    # is, and steers a join whose real per-reducer hash table fits comfortably into the
    # bounded-memory merge instead: the same 7x penalty `_SORT_MERGE_MEMORY_SHARE` was
    # written to prevent, arrived at from the other direction.
    #
    # This is the same correction `_broadcast_max_bytes` already applies to the other
    # threshold on this rule, and for the same reason — a threshold sized to one machine is
    # not the threshold for a cluster. It cannot mis-steer a broadcast join, which decides
    # above this and never reaches the sort-merge branch.
    fanout = max(1, ctx.hardware.worker_count)
    smr *= fanout
    smb = ctx.hardware.memory_bytes * fanout / _SORT_MERGE_MEMORY_SHARE
    plan, decisions = adaptive_build_side(
        plan,
        ctx.estimator,
        ctx.costs(),
        broadcast_max_bytes=max_bytes,
        sort_merge_min_rows=smr,
        sort_merge_min_bytes=smb,
    )
    decisions = [_with_context(d, residency) for d in decisions]
    # Arms the bandit may range over, per join. Sort-merge is withheld from any join whose
    # build side comfortably fits memory, and broadcast from any whose build side is far
    # over the replication budget — see `_admissible_arms`.
    admissible = {
        d.signature: _admissible_arms(d, smb, max_bytes) for d in decisions if d.signature
    }
    contexts = {d.signature: d.context for d in decisions if d.signature}
    plan = _apply_learned_strategies(plan, ctx.hub, admissible, contexts)
    ctx.notes["build_side_decisions"] = decisions
    return plan


def _with_context(decision: BuildSideDecision, residency: str) -> BuildSideDecision:
    """`decision` stamped with its join's conditions: residency, build width, input scale."""
    build_rows = decision.left_rows if decision.swapped else decision.right_rows
    row_bytes = decision.build_bytes / build_rows if build_rows > 0 else None
    context = OutcomeContext.measure(
        residency=residency,
        rows=decision.left_rows + decision.right_rows,
        row_bytes=row_bytes,
    )
    return dataclasses.replace(decision, context=context)


def _admissible_arms(
    decision: BuildSideDecision,
    sort_merge_min_bytes: float,
    broadcast_max_bytes: float = 0.0,
) -> tuple[str, ...]:
    """The strategy arms the bandit may explore for this join.

    All three arms emit the identical relation, so admissibility is never about
    correctness — it is about which experiments are worth running. Sort-merge is not one
    of them when the build side comfortably fits memory: it exists to bound memory on a
    build too large to hash, and where that does not apply it is not a plausible winner
    but a *measured* 7x-to-10x loss (TPC-H sf10 `lineitem ⋈ orders`: 12.8 s at 2.5x
    parallelism against 1.2 s at 21x).

    That distinction matters because UCB1 gives every untried arm a turn, and the
    discounted evidence expires, so an arm is re-explored roughly every
    `1/(1-_ARM_DISCOUNT)` runs. Paying a 10x run that often to re-confirm what the memory
    gate already establishes structurally is regret the bandit cannot recover — exploring
    is only free when the arm might win.

    **Broadcast is withheld by the same rule, from the other end.** It cannot win on a
    build side far over `broadcast_max_bytes`: the executor's own measured re-check
    (`dist.flight_broadcast.materialize_build_side`) declines the strategy and the join
    falls back to the co-partition shuffle, so the arm's whole contribution is the driver
    work spent finding that out. Measured on TPC-H sf100 `lineitem ⋈ orders` over 8
    workers, where the build is ~3 GB against a 140 MiB budget: the exploring run took
    **23.5 s against 11.7 s** on the hash arm, and 10.2 s of that was the driver reading
    the build side single-node before declining.

    The margin (`_BROADCAST_ARM_MARGIN`) is what keeps this an admissibility rule rather
    than a second copy of the decision. A build *near* the budget is exactly the case the
    static byte estimate gets wrong in both directions, and it is cheap to be wrong about,
    so the bandit keeps it. What is withheld is only the range where the estimate would
    have to be wrong by more than `_BROADCAST_ARM_MARGIN` for the arm to be viable.

    Args:
        decision: The build-side decision this join's arms are being chosen for.
        sort_merge_min_bytes: Build bytes above which a hash table strains memory.
        broadcast_max_bytes: The replication budget the executor will re-check against.
            `0` (the default, for callers outside the rule) withholds nothing.

    Returns:
        The arms the bandit may range over for this join.
    """
    arms = JOIN_ARMS
    if not (decision.build_bytes > sort_merge_min_bytes or not decision.build_measured):
        arms = tuple(a for a in arms if a != "sort_merge")
    if (
        broadcast_max_bytes > 0
        and decision.build_measured
        and decision.build_bytes > broadcast_max_bytes * _BROADCAST_ARM_MARGIN
    ):
        arms = tuple(a for a in arms if a != "broadcast")
    return arms


def _apply_learned_strategies(
    node: LogicalPlan,
    hub,
    admissible: dict[str, tuple[str, ...]] | None = None,
    contexts: dict[str, OutcomeContext | None] | None = None,
) -> LogicalPlan:
    """Override each join's strategy with the per-signature bandit arm the hub learned.

    A regret-minimizing bandit over `{hash, broadcast, sort_merge}` converges to the
    algorithm measured fastest for a join of this shape on *this* hardware, correcting a
    mis-ranked static cost guess. Every arm emits the identical relation (the engine
    falls back to hash for any it cannot honor), so this is a pure performance override.
    A cold signature yields `None` and the cost-model choice stands, so the plan is
    unchanged until there is evidence.

    `admissible` narrows the arm set per join signature (see `_admissible_arms`); a
    signature it does not name — or a `None` map, which is what a caller outside the rule
    passes — keeps all three. `contexts` names each signature's conditions the same way, and
    one it does not name is read by signature alone."""
    if hub is None:  # no learned store → skip the per-join signature work entirely
        return node
    node = with_children(
        node, [_apply_learned_strategies(c, hub, admissible, contexts) for c in children(node)]
    )
    if isinstance(node, Join):
        sig = plan_signature(node)
        arms = (admissible or {}).get(sig, JOIN_ARMS)
        arm = learned_join_strategy(hub, sig, arms, (contexts or {}).get(sig))
        if arm is not None and arm != node.strategy:
            return dataclasses.replace(node, strategy=arm)
    return node


def _rewrite(
    node: LogicalPlan,
    est: CardinalityEstimator,
    cost: CostModel,
    decisions: list,
    max_bytes: int,
    smr: float,
    smb: float,
) -> LogicalPlan:
    if isinstance(node, Scan):
        return node
    if isinstance(node, Union):
        rewritten = tuple(
            _rewrite(i, est, cost, decisions, max_bytes, smr, smb) for i in node.inputs
        )
        if all(a is b for a, b in zip(rewritten, node.inputs, strict=True)):
            return node  # structural sharing — see the note on the `Join` arm below
        return Union(rewritten, node.distinct)
    if isinstance(node, Join):
        left = _rewrite(node.left, est, cost, decisions, max_bytes, smr, smb)
        right = _rewrite(node.right, est, cost, decisions, max_bytes, smr, smb)
        # Rebuild only when a child actually moved. This used to construct a new `Join`
        # unconditionally, which made the rule report "I changed the plan" on every single
        # invocation even when it re-derived the identical orientation and strategy.
        #
        # That is not just wasted allocation. Plan nodes memoize `to_ir`, `available_columns`
        # and `available_schema` in their instance `__dict__`, so rebuilding the whole join
        # tree discards all of it every time the rule runs. And the optimizer driver detects a
        # fixpoint by object *identity* first (`updated is plan`), so a rule that always
        # returns a new tree can never converge on that cheap path -- which is what made this
        # phase impossible to iterate, and in turn why the empty-relation rules that share it
        # cannot see each other's output. Structural sharing here is the precondition for
        # fixing that.
        if left is not node.left or right is not node.right:
            node = Join(
                left,
                right,
                node.left_keys,
                node.right_keys,
                node.join_type,
                node.output,
                node.strategy,
            )
        l_est, r_est = est.estimate(node.left), est.estimate(node.right)
        # Build-side swap is only valid for inner joins (associative/commutative).
        # Compare the cost of this orientation against the swapped one; children are
        # identical between them, so the per-join `op_cost` is the deciding term.
        # An outer join is deliberately NOT given the same treatment through its own
        # equivalence, `A LEFT JOIN B == B RIGHT JOIN A`, which would move the hash table to
        # the other input exactly as the swap does. See the note on the non-inner arm below.
        cost_delta = 0.0
        swap = False
        broadcast = False
        # Size *both* sides in bytes (rows × measured per-row width) up front, so wide
        # payloads aren't broadcast on a misleadingly small row count.
        left_bytes = l_est.rows * cost.row_bytes(node.left)
        right_bytes = r_est.rows * cost.row_bytes(node.right)
        if node.join_type == "inner" and len(node.left_keys) == 1:
            left_bytes *= _range_kept(l_est, node.left_keys[0], r_est, node.right_keys[0])
            right_bytes *= _range_kept(r_est, node.right_keys[0], l_est, node.left_keys[0])
        if node.join_type == "inner":
            # Broadcast-first: replicating the *smaller* side as the build and probing
            # the larger in parallel (no shuffle of the big side) is the dominant
            # strategy whenever the small side fits the byte threshold — what DuckDB /
            # Spark do. Decide it from the two sides' bytes directly, independent of the
            # marginal cpu-delta swap below: a mis-ranked cost delta must never forfeit a
            # clearly-beneficial broadcast. The old code only ever checked the *right*
            # side, so when the cost model failed to swap and the small side was the
            # left/probe, broadcast was missed and the join fell back to shuffling the
            # 6M-row build (TPC-H Q5's orders⋈lineitem: 419 ms shuffle vs 78 ms broadcast).
            if min(left_bytes, right_bytes) <= max_bytes:
                # Build the smaller side (the runtime builds the right); swap when it is
                # the left. Inner joins are associative/commutative, so this is safe.
                swap = left_bytes < right_bytes
                if swap:
                    node = _swap(node)
                broadcast = True
            else:
                # Neither side is broadcast-small: pick the cheaper build orientation by
                # cost (build the smaller of two large sides; shuffle either way).
                swapped = _swap(node)
                here = cost.op_cost(node).total()
                there = cost.op_cost(swapped).total()
                cost_delta = here - there
                swap = there < here
                if swap:
                    node = swapped
        else:
            # Non-inner joins are not commutative — the build is always the right input.
            # Broadcast it when it is small enough to replicate (the engine probes left).
            #
            # The `A LEFT JOIN B == B RIGHT JOIN A` rename would give an outer join the same
            # choice of build side the inner arm has, and on the join alone it is a large win:
            # `customer LEFT JOIN orders` at TPC-H sf10 hashes the 15,000,000-row `orders` and
            # runs 225.9 ms, where the renamed `orders RIGHT JOIN customer` hashes the
            # 1,500,000-row `customer` and runs **58.8 ms**.
            #
            # It is still not taken, and the reason on record — "the scattered probe lookups
            # cost more than the larger but cache-friendlier build", blamed on an uncalibrated
            # build:probe ratio — is not the reason. The small build is faster at the shipped
            # ratio too, which this engine's own timings support (`kyber.calibration`).
            # What the rename actually costs is the **order of the join's output**: the runtime
            # probes its left input and emits in probe order, so the join as written comes out
            # clustered by `c_custkey`, and q13's next operator is `GROUP BY c_custkey`, which
            # on clustered input takes `agg::group::runs`' sorted-key short-circuit for almost
            # nothing. Renamed, that group-by sees 15 M rows in `orders` order, falls to the
            # partition path and gathers the whole wide relation:
            #
            #   | | join | + GROUP BY c_custkey | q13 end to end |
            #   |---|---:|---:|---:|
            #   | as written | 225.9 ms | 305 ms (group-by ~26 ms) | **357 ms** |
            #   | renamed    |  58.8 ms | 741 ms (group-by ~628 ms) | 725 ms |
            #
            # 167 ms off the join for 600 ms onto the aggregate. `op_cost` prices neither: an
            # output's sortedness is not one of its terms, so the rewrite cannot be decided on
            # cost until interesting-orders exists in the cost model. That is a design
            # addition, not a threshold. Recorded with the numbers so the next attempt starts
            # from the mechanism rather than from the join microbenchmark, which says
            # "obviously yes".
            broadcast = right_bytes <= max_bytes
        # After any swap, the right input is the build side — and a swap moves the
        # *original left* there. `min(l, r)` only coincides with that when the swap was
        # chosen on row counts; the cost-based swap above compares `op_cost`, which is
        # byte-aware, so it can build a row-heavier but narrower side. Naming the side
        # explicitly keeps the sort-merge gate below reading the rows it actually hashes.
        build_rows = l_est.rows if swap else r_est.rows
        build_bytes = left_bytes if swap else right_bytes
        # Whether that byte figure rests on a hard ceiling rather than a compounding guess —
        # the precondition for letting it stand down the sort-merge memory guard. Sized from
        # the build's own base scan, so a filter that the estimator mis-prices can only make
        # the real build *smaller* than what was compared against the floor.
        # `node.right`, unconditionally: `node` has already been reassigned to the swapped
        # join above, and after a swap the right input *is* the build side — which is what
        # the comment four lines up says. Reading `node.left` on a swapped node named the
        # **probe** side instead, so `_bounded_build_bytes` measured the wrong input and
        # `max(build_bytes, bounded)` below then inflated `build_bytes` to it.
        #
        # Measured on a 5,000-row left joined to a 20,000,000-row right (the ordinary
        # small-on-the-left shape): the build is the 40,000-byte left, and the decision
        # reported `build_bytes = 320,000,000` — the probe. Two consumers read that figure
        # and both were wrong. `BuildSideDecision.build_bytes` exists so the learned
        # broadcast crossover can be fitted in *bytes*, so the fit was against the wrong
        # side entirely; and the sort-merge memory guard (`build_bytes > smb`) is what
        # decides that a hash table would strain memory, so an inflated figure steers a
        # join whose real build is 40 KB toward the bounded-memory merge — the 7x penalty
        # `_SORT_MERGE_MEMORY_SHARE` was written to prevent.
        build_side = node.right
        bounded = _bounded_build_bytes(build_side, est, cost)
        build_measured = bounded is not None
        if bounded is not None:
            build_bytes = max(build_bytes, bounded)
        # Sort-merge only when the *build* side (the one hashed, after the swap) is
        # itself so large that a hash table over it is memory-prohibitive — then
        # SMJ's bounded-memory merge wins despite its RowConverter encoding cost.
        # Gating on the build side (not both inputs) is the key: a hash join builds
        # only the smaller side and streams the larger one, so a 6M ⋈ 1.5M join
        # hashes 1.5M (fits easily) and beats sorting *both* 6M and 1.5M. The old
        # "both sides large" gate mis-chose SMJ for selective joins whose small side
        # was merely over a million rows (TPC-H Q18's top join: 219ms SMJ sorting 6M
        # lineitem to emit 399 rows, where a hash probe is ~30ms).
        # NOTE: preferring SMJ for *already-ordered* inputs was tried and reverted —
        # SMJ's encoding overhead loses to hash even when its sort is skipped; only
        # the genuinely-too-big-to-hash build keeps it.
        if broadcast:
            strategy = "broadcast"
        elif build_rows >= smr and (build_bytes > smb or not build_measured):
            strategy = "sort_merge"
        else:
            strategy = node.strategy  # no strategy opinion; leave whatever is already set
        # Naming the choice and applying it once keeps the node's identity when the rule
        # re-derives the strategy it already had, which is what lets the driver see a
        # fixpoint (see the structural-sharing note on the rebuild above).
        if strategy != node.strategy:
            node = dataclasses.replace(node, strategy=strategy)
        decisions.append(
            BuildSideDecision(
                l_est.rows,
                r_est.rows,
                swap,
                _prov(l_est, r_est),
                broadcast,
                cost_delta,
                build_bytes,
                build_measured,
                plan_signature(node),
            )
        )
        return node
    # Single-input nodes: rewrite the child, and rebuild only if it moved.
    if hasattr(node, "input"):
        rewritten_input = _rewrite(node.input, est, cost, decisions, max_bytes, smr, smb)
        if rewritten_input is node.input:
            return node
        return dataclasses.replace(node, input=rewritten_input)
    return node


def _range_kept(side: RelStats, key: str, other: RelStats, other_key: str) -> float:
    """The share of `side` left once the other side's key range filters it, 1.0 when unknown.

    `runtime_join_filter` puts ``key BETWEEN min AND max`` of the other side's key on each input
    of an inner join, but it runs after this rule, so the sizes compared here are the unfiltered
    ones. A dimension the filter cuts to a sliver then reads as its whole table: TPC-DS q59's
    weekly CTE, its sales summed by store and date beneath the join to `date_dim`, compared an
    18,270-group aggregate against all 73,049 dates and built the aggregate, so `store_sales`
    was read into memory instead of streamed; the filter leaves 1,827 dates. The share is the
    fraction of the side's key range inside the other's, the same uniformity the join estimate
    assumes (`kyber.stats.distribution.overlap_fraction`).
    """
    mine, theirs = side.columns.get(key), other.columns.get(other_key)
    if mine is None or theirs is None:
        return 1.0
    share = overlap_fraction(_ordinal_range(mine), _ordinal_range(theirs))
    return 1.0 if share is None else max(share, 0.0)


def _swap(join: Join) -> Join:
    """Swap an inner join's sides so the old left becomes the (build) right side."""
    return Join(
        left=join.right,
        right=join.left,
        left_keys=join.right_keys,
        right_keys=join.left_keys,
        join_type="inner",
        output=tuple(JoinOutputCol(_flip(o.side), o.name, o.alias) for o in join.output),
    )


def _flip(side: str) -> str:
    return "right" if side == "left" else "left"


def _bounded_build_bytes(node: LogicalPlan, est: CardinalityEstimator, cost: CostModel):
    """An upper bound on the build side's bytes, or `None` when it has no hard ceiling.

    A join-free subtree — a scan under any number of filters, projections and limits — can
    never emit more rows than its scan holds, and a scan's row count is EXACT. So the scan's
    rows times the build's per-row width bounds the hash table however badly the intervening
    selectivities are estimated. Anything else (a join, a union, a set operation below the
    build) has no such ceiling: its size is a product of guesses, and the estimate can be
    orders of magnitude low. Those get `None`, which leaves the sort-merge row floor in force.

    This is deliberately a *bound* and not an estimate. It is consulted only to decide whether
    the memory guard may be stood down, and being wrong in that direction is what OOM-killed
    TPC-H q5 at 134 GB.
    """
    scan = _sole_scan(node)
    if scan is None:
        return None
    rows = est.estimate(scan).rows
    if rows <= 0.0:
        return None
    return rows * cost.row_bytes(node)


def _sole_scan(node: LogicalPlan) -> LogicalPlan | None:
    """The one `Scan` under `node`, or `None` if the subtree branches or is not join-free.

    Row-preserving-or-shrinking unary operators are walked through; a `Join`, `Union` or any
    multi-input node ends the walk with `None`, because past one the row count is no longer
    bounded by a single scan.
    """
    while True:
        if isinstance(node, Scan):
            return node
        kids = children(node)
        if len(kids) != 1:
            return None
        node = kids[0]


def _prov(l_est, r_est) -> str:
    from batcher.plan.stats import weakest

    return str(weakest(l_est.provenance, r_est.provenance))
