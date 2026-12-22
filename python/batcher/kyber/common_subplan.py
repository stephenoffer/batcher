"""Plan-level common-subplan elimination: which repeated subplans to compute once.

Kyber already eliminates a repeated *expression* inside a `Project` — `rules/extra/cse.py`
binds `regexp_extract(url, p)` to one synthetic column when three output columns each
compute it. This module is that idea one level up, on the plan itself, which is where the
same waste is far more expensive: a subtree appearing twice in a query is **executed
twice**, so a `GROUP BY` feeding both operands of a join runs twice, and a CTE referenced
three times runs three times.

It is not a hypothetical shape. It is what `agg.join(agg.filter(...))` builds, what a SQL
`WITH` clause referenced more than once builds, and what any self-join over a derived table
builds. Measured on a 4 M-row `GROUP BY` over a 200 K-key column feeding both operands of a
join, interleaved A/B, medians of six: **293 ms** without this and **150 ms** with it,
**1.95x** — against 158 ms for the shared aggregate on its own, so the rewritten query costs
about what computing the shared half once costs, which is the floor. The gap grows with the
shared subtree's cost and with how many times it appears.

**This module only decides.** It returns the subplans worth materializing and never
executes, rewrites, or measures anything; `api.subplan_reuse` runs them and splices the
results back in. That is the same split `gating` and `staging` use for the adaptive loop,
and it is here for the same reason: the policy stays pure, so it is unit-testable without
running a query, and the execution stays in the layer allowed to execute.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable

from batcher._internal.logging import note_suppressed
from batcher.plan.expr_ir import Col
from batcher.plan.logical import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    LogicalPlan,
    Project,
    Sort,
    Window,
    is_cartesian_key_pair,
)
from batcher.plan.visitor import children, walk

__all__ = ["common_subplans", "structural_key"]

# Recomputing a subtree is only worth avoiding when it is expensive, and a pipeline breaker
# is exactly what "expensive" means here: it materializes its input and reduces or reorders
# the whole relation, so running it twice does that twice.
#
# A repeated scan/filter/project pipeline is deliberately NOT a candidate. It streams, it
# fuses into whatever reads it, and materializing it would insert a full copy the fused form
# never made — turning a free repeat into a paid one. `Limit` and `Union` are breakers to the
# stage loop (they bound or concatenate) but not costly ones, so they are not on this list
# either; a subtree is a candidate when it *contains* one of these, wherever it sits.
_EXPENSIVE = (Aggregate, Join, Sort, Distinct, Window)


def common_subplans(
    plan: LogicalPlan,
    estimator: Callable[[], object],
    *,
    max_bytes: int,
    row_bytes: int,
    max_nodes: int = 400,
    normalize: Callable[[LogicalPlan], LogicalPlan] | None = None,
) -> list[LogicalPlan]:
    """The subplans in `plan` that are worth computing once instead of once per appearance.

    A candidate has to clear five bars, and each one exists because skipping it is a way to
    make a query *slower* rather than faster:

    1. **It appears at least twice.** One appearance has nothing to share.
    2. **It contains a pipeline breaker** (`_EXPENSIVE`). Recomputing a streaming
       scan/filter/project is cheaper than materializing it.
    3. **Its result fits `max_bytes`.** Reuse buys a saved execution and costs the memory to
       hold the result for the rest of the query, so an intermediate too large to hold is
       not a candidate however often it repeats.
    4. **It is not the whole plan.** Materializing the root and then scanning it back is
       pure overhead — there is no second appearance to serve.
    5. **Materializing it saves a large enough share of the plan's cost**
       (`_MIN_SAVED_SHARE`). See
       `_worth_materializing`: bars 1-4 say the subtree *can* be shared and say nothing
       about whether sharing it pays, and without this bar it frequently does not. A subtree
       whose every appearance only feeds a `DISTINCT`, and whose appearances priced as
       written cost more than the optimized plan holding them, is declined here too: the
       optimizer already reduced each one to its distinct keys.

    A relation that appears exactly twice because it is joined to its own `min` or `max` is
    not a candidate either: `rules.agg_pushdown.extreme_window` answers that join with a
    window over one appearance, which costs no stage at all.

    Candidates are returned **largest subtree first**, and one nested inside an accepted
    candidate is dropped: materializing the outer subtree already collapses every
    appearance of the inner one that lies within it. That makes the returned list
    non-overlapping, which is what lets the caller materialize them independently and in any
    order.

    Args:
        plan: The plan about to be executed.
        estimator: Builds a `CardinalityEstimator` over the plan's bound sources — the same
            one the optimizer costs with, so the size gate reads the optimizer's own
            numbers. A **factory**, not the estimator, and called at most once: building it
            collects every source's statistics, which is real work (a footerless source
            measures itself) and is pure waste on a plan with nothing repeated — which is
            almost every plan. The structural question is asked first and answers most
            calls without it.
        max_bytes: The largest materialized result worth holding for reuse.
        row_bytes: The per-row width fallback for a node whose schema gives no better one.
        max_nodes: Skip the analysis for a plan larger than this. The scan is quadratic in
            plan size (each node's structural key encodes its whole subtree), which is
            nothing at the size real plans reach and not worth risking on a generated one.
        normalize: Maps a subtree to the form the engine will actually run it as -- the
            optimized one. Bars 3 and 5 are the two that ask *how big* and *how costly*, and
            asking that of the plan as written is not a small imprecision: a `WHERE` clause
            sits **above** the join tree as written, so every join in it is estimated over
            *unfiltered* inputs and the error compounds multiplicatively across a
            multi-way join. Counted on TPC-DS q80's largest repeated subtree: as written, 3
            filters above every join and none below, with join estimates reaching 4.8e12;
            after pushdown, none above and 15 below, with the largest at 1.34e5. The
            subtree as a whole read **1.6e13 rows (1.53e9 MB)** against **687 rows
            (0.066 MB)**, so the size gate refused to hold a result that is 66 kilobytes.
            q18's read 6.1e25 against 1.51e4. The joins are keyed in both forms -- this is
            predicate *placement*, not a cross product -- which is the same trap
            `kyber.optimizer.facade.optimize_logical` documents for the adaptive loop, one
            predicate class over.

            Structure is still read from the plan as written, so the positions the caller
            rewrites are unaffected. Defaults to identity.

    Returns:
        The subplans to compute once, outermost first. Empty when nothing qualifies, which
        is the overwhelmingly common case and costs one walk of the plan.
    """
    nodes = list(walk(plan))
    # The size guard counts distinct plan *objects*, not visits. A CTE referenced more than once
    # is one subtree reachable from several parents, so the walk revisits it at every reference:
    # TPC-DS q14's six references to two CTEs walk as 1,263 nodes over 267 objects. Counting the
    # visits skipped the analysis on exactly the plan it exists for — q14 ran its CTEs six times,
    # 87 ms -> 759 ms — while the work the guard bounds (one key per object, below) scales with
    # the objects.
    if len({id(n) for n in nodes}) > max_nodes:
        return []
    # No pipeline breaker anywhere in the plan ⇒ no candidate can exist, because bar 2 below
    # requires every candidate to *contain* one. Checking it here rather than only at the
    # per-candidate filter is exact, not a heuristic: a subtree of a plan with no `_EXPENSIVE`
    # node has none either.
    #
    # It is worth doing early because the work it skips is the expensive half. `structural_key`
    # serializes a node's whole subtree IR to JSON, and the loop below calls it once per node
    # before anything has been filtered — so a plain `select` over a scan, which cannot share
    # anything, paid two whole-plan JSON encodes per query. Measured on a warm 20,000-row
    # query, `json.encoder.iterencode` was 0.045 s against 0.062 s for the entire engine call.
    if not any(isinstance(n, _EXPENSIVE) for n in nodes):
        return []
    # Keyed once per object and counted once per visit: a shared subtree's appearances are what
    # make it worth computing once, and its key is the same at every one of them.
    memo: dict[int, str | None] = {}
    keyed: list[tuple[str, LogicalPlan]] = []
    for node in nodes:
        if id(node) not in memo:
            memo[id(node)] = structural_key(node)
        key = memo[id(node)]
        if key is not None:
            keyed.append((key, node))
    appearances = Counter(k for k, _ in keyed)
    repeated = {k for k, n in appearances.items() if n >= 2}
    if not repeated:
        return []

    root_key = memo[id(plan)]
    # One representative per repeated key, largest subtree first, so an outer candidate is
    # considered before anything nested inside it.
    seen: dict[str, LogicalPlan] = {}
    for key, node in keyed:
        if key in repeated and key not in seen:
            seen[key] = node
    ordered = sorted(seen.items(), key=lambda kv: -_subtree_size(kv[1]))

    accepted: list[LogicalPlan] = []
    covered: set[str] = set()
    under_where = _under_a_where(plan)
    windowed = _answered_by_a_window(plan, memo)
    keys_only_ids: set[int] | None = None
    sized = None
    as_run = normalize or (lambda node: node)
    run_plan = None
    priced: _PlanCost | None = None
    for key, node in ordered:
        if key == root_key or key in covered:
            continue
        if appearances[key] == 2 and memo.get(id(_under_projections(node))) in windowed:
            continue
        if not any(isinstance(n, _EXPENSIVE) for n in walk(node)):
            continue
        if sized is None:
            sized = estimator()
            # Once, outside the loop: bar 5 judges every candidate against the whole plan's
            # cost, so normalizing it per candidate would optimize the same plan once per
            # candidate for the same answer.
            run_plan = as_run(plan)
        if id(node) in under_where and _pending_cartesian(node, sized):
            continue
        run_node = as_run(node)
        if not _fits(run_node, sized, max_bytes, row_bytes):
            continue
        if priced is None:
            priced = _PlanCost(sized, run_plan)
        if keys_only_ids is None:
            keys_only_ids = _feeding_a_distinct(plan)
        keys_only = all(id(n) in keys_only_ids for k, n in keyed if k == key)
        if not _worth_materializing(run_node, priced, appearances[key], keys_only=keys_only):
            continue
        accepted.append(node)
        covered.update(k for k in map(structural_key, walk(node)) if k is not None)
    return accepted


#: Share of the whole plan's cost a repeated subtree must carry before materializing it pays.
#:
#: Bars 1-4 answer "can this be shared". They do not answer "does sharing it pay", and the
#: difference is not academic: TPC-H q20 has a repeated semi-join that clears all four and is
#: **2.2x slower** materialized (measured cold, so no plan-cache effect either way; 4.3x warm).
#: The reason is that materializing is not free the way "run it once instead of twice" makes it
#: sound. It costs a *separate engine round trip* — its own plan serialization, its own FFI
#: crossing, its own Arrow table build — and it forfeits the fusion the subtree had with its
#: parent, turning a streamed branch into a scan of a materialized table. On q20 that fixed
#: cost measured ~18 ms against a ~19 ms query: about as much as everything else put together.
#:
#: So the saving has to be worth a whole extra execution, and the natural way to say that is
#: as a share of the plan. The two ends are far apart, which is why this is a threshold and
#: not a tuning knob:
#:
#: | subtree                                        | share | materialized |
#: |------------------------------------------------|------:|--------------|
#: | TPC-H q20's repeated `partsupp ⋈ part` semi-join| 13.5% | 2.2x slower  |
#: | the 4M-row `GROUP BY` feeding both join operands| 49.8% | 1.95x faster |
#:
#: A sixth sits between them with a wide margin either side, and it is where the arithmetic
#: puts it. The cost model counts a subtree once per appearance, so a subtree of share `s`
#: appearing `a` times has `(a-1)/a` of that share removed by materializing it: the *saving*
#: is `s * (a-1)/a`. At `a = 2` a sixth is the familiar "a third of the plan"; at `a = 3` it
#: asks only a quarter, which is right — three appearances save two runs for the same one
#: fixed cost, so the same fixed cost is worth clearing a lower bar for.
_MIN_SAVED_SHARE = 1.0 / 6.0

#: A saving this large, in `CostModel` work units, pays for the materialization at any share.
#:
#: The share bar prices the fixed cost of materializing -- one extra engine round trip, ~18 ms
#: on TPC-H q20 -- against the plan it sits in, which is right for a small query and wrong for a
#: large one: the fixed cost does not grow with the data and the saving does. TPC-DS q23's
#: `frequent_ss_items` aggregate is 28% of the plan's cost and appears twice, a saving of 14%
#: of it, so the share bar refused it at every scale -- while at sf10 that is 5.6e9 units, two
#: of the query's 4.3 s, against the same ~18 ms. Set well above the largest saving the share
#: bar was measured to be right to refuse (q20's semi-join, 1.6e8 at sf1 and 1.6e9 at sf10).
_MIN_SAVED_COST = 4.0e9


class _PlanCost:
    """One `CostModel` over the plan, and the plan's total cost, shared by every candidate.

    Bar 5 judges each candidate against the same whole-plan total, and the model memoizes the
    subtrees it has costed, so building a model and re-costing the plan per candidate repeated
    the same work once per repeated subtree: on TPC-DS q5 the analysis was ~37 ms of ~160.
    """

    def __init__(self, estimator, plan: LogicalPlan) -> None:
        from batcher.kyber.cost.model import CostModel

        self.model = CostModel(estimator)
        self.plan = plan
        self._total: float | None = None

    def total(self) -> float:
        """The whole plan's cost, computed on first use."""
        if self._total is None:
            self._total = self.model.cost(self.plan).total()
        return self._total


def _worth_materializing(
    node: LogicalPlan, priced: _PlanCost, appearances: int, *, keys_only: bool = False
) -> bool:
    """Whether materializing `node` saves enough of `plan`'s cost to pay for itself.

    Priced in Kyber's own currency (`CostModel`) rather than in rows, because what a subtree
    costs is not its row count: a semi-join over 800,000 rows that emits 8,508 is cheap, and
    an aggregate over four million is not, and reuse must be able to tell them apart.

    A cost the model cannot produce is not evidence for materializing, so it declines — the
    same direction `_fits` takes for a missing size estimate.

    Args:
        node: The candidate subtree.
        priced: The cost model and the whole plan's total, which the candidate is judged
            against.
        appearances: How many times `node` occurs in `plan`. Materializing replaces all but
            one of them, so this is what turns a share of the cost into a saving.
        keys_only: Every appearance only feeds a `DISTINCT` (`_feeding_a_distinct`).

    Returns:
        Whether the saved share clears `_MIN_SAVED_SHARE`, or the saved cost
        `_MIN_SAVED_COST`, unless the optimizer has reduced every appearance to its keys.
    """
    try:
        total = priced.total()
        if total <= 0 or appearances < 2:
            return False
        # `share` is every appearance's cost as a fraction of the plan, which is what the
        # formula above is written in terms of -- `model.cost(node)` prices **one**
        # appearance, and `total` already counts all of them. Multiplying by `appearances`
        # is the half that was missing, and leaving it out inverted the bar: the saving
        # came out a factor of `appearances` low, so the *more* often a subtree repeated
        # the less worth sharing it looked. Measured on a subtree that is the whole plan's
        # cost, repeated: at 2 appearances it scored 0.247 and passed, at 9 it scored
        # 0.094 and was refused -- where the true savings are half the plan and 8/9 of it.
        one = priced.model.cost(node).total()
        share = one * appearances / total
        # A share above 1 says the optimized plan computes less than the appearances as
        # written. When every appearance only feeds a `DISTINCT`, the reason is that the
        # optimizer reduced each one to its distinct keys, and materializing would compute the
        # subtree in full where the plan does not. TPC-DS q95 references a self-join of
        # `web_sales` twice, each under an `IN`; the optimizer answers each from a 600K-row
        # aggregate, while the join priced on its own is 74.8M rows and 1.32 of the plan.
        # Materialized it took 537 ms at sf10, against 65 ms declined.
        #
        # A share above 1 alone is not the signal. Across TPC-DS sf10 nine queries score above
        # it, most from filters pushed into each appearance of a CTE whose rows a join
        # consumes in full. Timed with reuse on and off, five of them were faster shared:
        # q4 358 ms against 579, q11 265 against 352, q47 229 against 602, q57 133 against
        # 324, q75 201 against 273. Declining every share above 1 also got the sf10 run
        # killed on q64, whose outer CTE was declined while a candidate inside it was kept.
        if keys_only and share > 1.0:
            return False
        saved = share * (appearances - 1) / appearances
        return saved >= _MIN_SAVED_SHARE or one * (appearances - 1) >= _MIN_SAVED_COST
    except Exception as exc:  # a cost failure must not break planning
        note_suppressed("kyber", "cost a common-subplan candidate", exc)
        return False


def _feeding_a_distinct(plan: LogicalPlan) -> set[int]:
    """The ids of nodes whose rows reach a `Distinct` through projections, filters and joins.

    Such a node is consumed only as a set, which is how an `IN (SELECT k ...)` subquery is
    planned. A join on the way changes how often a row appears, never which distinct rows
    come out: q95's second `IN` joins its CTE to `web_returns` before taking the keys.
    """
    found: set[int] = set()
    stack: list[tuple[LogicalPlan, bool]] = [(plan, False)]
    while stack:
        node, feeding = stack.pop()
        if feeding:
            found.add(id(node))
        below = isinstance(node, Distinct) or (
            feeding and isinstance(node, (Project, Filter, Join))
        )
        stack.extend((child, below) for child in children(node))
    return found


#: Nodes a query block's `FROM` list is built from: a `WHERE` above them applies to them.
_SAME_BLOCK = (Project, Join, Filter)


def _pending_cartesian(node: LogicalPlan, estimator) -> bool:
    """Whether `node` is a comma join cut away from the `WHERE` that makes it a real join.

    A comma join lowers to an equi-join on the constant `__cross_key`, with its `WHERE`
    equalities in a `Filter` over the whole `FROM` list; predicate pushdown later turns them
    into keys. A repeated subtree cut out of that `FROM` list keeps the pseudo-join and loses
    the filter, so materialized on its own it is the cartesian product the query never
    computes -- and since it is the *largest* repeat, it shadows the one that really repeats.
    TPC-DS q59 references its `wss` aggregate as `FROM wss, store, date_dim` twice: the shared
    `wss x store` cross product was chosen, came back 1.39M rows wide with every `store`
    column (605 MB), overflowed the budget and was dropped, and `wss` ran twice -- its 27.5M
    row aggregate is two thirds of the query.

    Asked only of a candidate some appearance of which sits under a `WHERE` of its own query
    block (`_under_a_where`); this checks the other half, that the pseudo-join is in the
    candidate's top block -- reachable through projections and joins alone, with no `Filter`
    on the way, since one that is there is the subtree's own `WHERE` and goes with it (`wss`
    is itself `store_sales, date_dim` under its own filter). A cross product below an
    aggregate or a union belongs to another block, and one with nothing above it at all --
    TPC-DS q77's `FROM cs, cr` -- is a product the query really computes, so neither is
    pending. Nor is one with a side of at most one row: that is a scalar broadcast, as cheap
    materialized as it is fused. Skipping a pending subtree leaves its repeated descendants
    eligible.

    Args:
        node: The candidate subtree.
        estimator: The `CardinalityEstimator` for the side sizes.

    Returns:
        Whether a pending cartesian pseudo-join with two multi-row sides tops `node`.
    """
    stack = [node]
    while stack:
        current = stack.pop()
        if isinstance(current, Join) and _is_cartesian(current):
            try:
                sides = [estimator.estimate(side).rows for side in (current.left, current.right)]
            except Exception:  # an unsizable side is not evidence of a scalar broadcast
                return True
            if min(sides) > 1:
                return True
        if isinstance(current, Project | Join):
            stack.extend(children(current))
    return False


def _answered_by_a_window(plan: LogicalPlan, memo: dict[int, str | None]) -> set[str]:
    """The keys of relations joined to their own `min`/`max`, which the optimizer reads once.

    TPC-H q15 reads its `revenue` view in the join and again under
    ``(SELECT max(total_revenue) FROM revenue)``. `rules.agg_pushdown.extreme_window` turns
    that join into ``max(...) OVER ()`` over the one appearance, so the view runs once;
    materializing it here instead costs a stage of its own, handed back through Python, before
    the rule ever sees the plan.
    """
    # Local: the rule module imports this one for `structural_key`.
    from batcher.kyber.rules.agg_pushdown.extreme_window import extreme_self_join

    def identity(node: LogicalPlan) -> str | None:
        if id(node) not in memo:
            memo[id(node)] = structural_key(node)
        return memo[id(node)]

    found = (extreme_self_join(n, identity) for n in walk(plan) if isinstance(n, Join))
    return {key for f in found if f is not None and (key := identity(f.shared)) is not None}


def _under_projections(node: LogicalPlan) -> LogicalPlan:
    """`node` below any projections of bare columns: a view's renames over what it computes."""
    while isinstance(node, Project) and all(isinstance(i.expr, Col) for i in node.items):
        node = node.input
    return node


def _under_a_where(plan: LogicalPlan) -> set[int]:
    """The ids of nodes with an appearance under a `Filter` of their own query block.

    "Their own block" is the run of projections, joins and filters a `SELECT` builds its
    `FROM` list and `WHERE` from; an aggregate, a union, a sort or a window above a node
    starts a new block, so a filter above *that* is about something else.
    """
    found: set[int] = set()
    stack: list[tuple[LogicalPlan, bool]] = [(plan, False)]
    while stack:
        node, filtered = stack.pop()
        if filtered:
            found.add(id(node))
        below = isinstance(node, Filter) or (filtered and isinstance(node, _SAME_BLOCK))
        stack.extend((child, below) for child in children(node))
    return found


def _is_cartesian(join: Join) -> bool:
    """Whether every key pair of an inner `join` is a constant pseudo-edge (or it has none)."""
    if join.join_type != "inner":
        return False
    pairs = zip(join.left_keys, join.right_keys, strict=True)
    return all(is_cartesian_key_pair(join.left, lk, join.right, rk) for lk, rk in pairs)


def _fits(node: LogicalPlan, estimator, max_bytes: int, row_bytes: int) -> bool:
    """Whether `node`'s result is small enough to hold for the rest of the query."""
    try:
        stats = estimator.estimate(node)
        width = estimator.row_width(node, row_bytes)
    except Exception:
        # An estimate this analysis cannot obtain is not a reason to guess: without a size
        # there is no way to bound what materializing would hold, so decline.
        return False
    return stats.rows * width <= max_bytes


def _subtree_size(node: LogicalPlan) -> int:
    return sum(1 for _ in walk(node))


def structural_key(node: LogicalPlan) -> str | None:
    """An exact identity for "this subtree computes the same relation as that one".

    The node's own JSON IR, which is the wire form the engine executes — so two subtrees
    with equal keys are, by construction, two requests for the identical computation over
    the identical sources (`Scan` carries its `source_id`). Deliberately **not**
    `kyber.signature.plan_signature`, which normalizes literals so statistics generalize
    across runs: that is the right key for learning and exactly the wrong one here, where
    `filter(x > 10)` and `filter(x > 99)` must not be treated as the same relation.

    `None` for a subtree that has no IR — a `MapBatches` raises by design, being opaque
    user code. That is also the answer this analysis wants: a UDF is free to be
    non-deterministic or to have side effects, so collapsing two appearances into one run
    could change the result. Its ancestors return `None` for the same reason, since their
    IR contains it.

    That is the *whole* determinism argument, and it is worth being explicit that nothing
    else is needed. Everything the IR can express is a deterministic function of its input:
    the scalar `Expr` algebra is pure (`rules/extra/cse.py::_is_hoistable` rests on the same
    fact), `current_timestamp`/`current_date` are bound to a `Lit` at plan-build time rather
    than read per row, and even `Sample` — the one node that sounds like a counterexample —
    keeps a row iff a *seeded* hash of its values falls under the fraction, with the seed in
    the node and therefore in this key. So two subtrees with equal IR return equal
    relations, and running one of them once is indistinguishable from running both.

    Delegated to `LogicalPlan.content_key`, which is the engine's one definition of "these
    two plans are the same computation" and is already what `kyber.plan_cache` keys on.
    Two things follow, and both are why this is not merely a tidy-up. It is **memoized per
    node instance**, where the raw `json.dumps` here was not — and this function is called
    once per node of a plan whose every node encodes its whole subtree, so re-serializing
    was quadratic *and* repeated on every `collect()`. Measured on TPC-H q8, `iterencode`
    was 0.103 s of the analysis's 0.132 s. And `content_key` folds in each node's
    `identity_suffix()`, so a `Scan`'s *schema* is part of the key: two sources with the
    same column names and different column types no longer read as the same relation, which
    the bare IR could not distinguish because a `Scan`'s IR is only its `source_id`.
    """
    try:
        node.to_ir()  # memoized; raises for an opaque `MapBatches` and for its ancestors
    except Exception:
        return None
    return node.content_key()
