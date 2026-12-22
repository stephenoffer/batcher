"""The sideways verdict: whether a join's build side is worth restricting to its probe side's keys.

`EngineConfig.prefer_sideways` routes a plan to the executor that evaluates a join's probe side
first and restricts its build side to the keys it holds (`bc_interp::join_par::sideways`, the
streaming executor's prepass, or the staged run on the chunked path,
`api.orchestration.chunked_sideways`). The engine can see that a plan's shape allows it, but not
whether it cuts anything; this answers that from Kyber's estimates. Split from `facade`, which
asks the question once per optimized plan.

Layer: kyber (decides). Pure: reads the plan and the estimator, changes neither.
"""

from __future__ import annotations

from batcher.kyber.pass_base import OptimizerContext
from batcher.plan.logical import Aggregate, Join, LogicalPlan
from batcher.plan.visitor import walk

__all__ = ["SIDEWAYS_MAX_KEPT", "SIDEWAYS_MIN_RATIO", "SIDEWAYS_MIN_ROWS", "prefers_sideways"]


#: How many rows a build-side aggregate must read per row of the join's probe side before
#: restricting it to the probe side's keys (`EngineConfig.prefer_sideways`) is worth evaluating
#: the probe side first. Each probe row keeps at most the rows sharing its key, so the ratio
#: bounds what the restriction removes; the engine's own run-time gate is 4x, and evaluating
#: the probe side first materializes it (`bc_interp::stream::builds`), or stages the query on
#: the chunked path (`api.orchestration.chunked_sideways`), so this asks for a margin above
#: that. TPC-H q21, whose learned plan settles at an 8.2x ratio, is the shape it is set for.
SIDEWAYS_MIN_RATIO = 8

#: The smallest aggregate input worth restricting: the engine's own floor for it.
SIDEWAYS_MIN_ROWS = 262_144


def prefers_sideways(plan: LogicalPlan, ctx: OptimizerContext) -> bool:
    """Whether some join's build side reads far more rows than its probe side can match.

    The shape the materializing executor restricts (`bc_interp::join_par::sideways`): an inner,
    left, semi or anti join on one key whose right input, through row-wise nodes, is an
    `Aggregate` — or, for a semi or anti join, any right input, since what it builds is the key
    set of every row it reads. The engine re-checks that the key traces to a scan; this half
    answers only what it cannot, whether the probe side is small enough for the restriction to
    cut what the build side reads — TPC-H q21's outer spine reaches ~5% of `lineitem`'s orders,
    while q18's probe side is `lineitem` itself.
    """
    from batcher.plan.logical import Aggregate, Filter, Join, Project

    for node in walk(plan):
        if not (
            isinstance(node, Join)
            and node.join_type in ("inner", "left", "semi", "anti")
            and len(node.right_keys) == 1
        ):
            continue
        right = node.right
        while isinstance(right, (Project, Filter)):
            right = right.input
        if isinstance(right, Aggregate) and right.group_keys:
            read = right.input
        elif node.join_type in ("semi", "anti"):
            # A semi/anti join builds its right side's key set, so the rows it reads are the
            # cost with or without an aggregate (`sideways::needs_aggregate`).
            read = node.right
        else:
            continue
        try:
            reads = ctx.estimator.estimate(read).rows
            probe = ctx.estimator.estimate(node.left).rows
        except Exception:
            continue  # no estimate is not evidence for changing the route
        if (
            reads >= SIDEWAYS_MIN_ROWS
            and reads >= probe * SIDEWAYS_MIN_RATIO
            and _probe_leaves_out_keys(node, ctx)
        ):
            return True
    return False


#: The largest share of the build side's keys a probe side may hold for restricting the build
#: side to them to be worth a staged run (`_probe_leaves_out_keys`).
SIDEWAYS_MAX_KEPT = 0.5


def _probe_leaves_out_keys(join: Join, ctx: OptimizerContext) -> bool:
    """Whether the probe side holds at most `SIDEWAYS_MAX_KEPT` of the build side's join keys.

    The row ratio bounds what a restriction can remove but cannot see a small probe side that
    holds every key the build side reads. A date dimension joined to sales summed by date is that
    shape: 73,049 dates against 28.8M rows clears the ratio, yet the sales use 1,823 dates and the
    dimension holds them all. Restricting kept 27.5M of the 28.8M rows and staged the query into
    two reads of `store_sales` (TPC-DS q59's weekly CTE at sf10, 265 to 847 ms).

    By containment, as the join estimate reads it: the probe side keeps ``min(1, d_probe /
    d_build)`` of the build side's keys. The build side's count is read where its rows are read,
    beneath the aggregate, since an aggregate's output may not carry its key's count. A count
    either side lacks leaves the verdict to the ratio.
    """
    traced = _traced_key(join.right, join.right_keys[0])
    try:
        probe = ctx.estimator.estimate(join.left).columns.get(join.left_keys[0])
        build = ctx.estimator.estimate(traced[0]).columns.get(traced[1]) if traced else None
    except Exception:
        return True
    if probe is None or build is None or not probe.ndv or not build.ndv:
        return True
    return min(1.0, probe.ndv / build.ndv) <= SIDEWAYS_MAX_KEPT


def _traced_key(plan: LogicalPlan, key: str) -> tuple[LogicalPlan, str] | None:
    """`key` followed down through filters, bare-column projections and an aggregate's group keys.

    Returns the node whose rows carry the key, the aggregate's input when there is one, and the
    key's name there; None when a projection or a group key computes it.
    """
    from batcher.plan.expr_ir import Col
    from batcher.plan.logical import Filter, Project

    node = plan
    while True:
        if isinstance(node, Filter):
            node = node.input
            continue
        if isinstance(node, Project):
            items = node.items
        elif isinstance(node, Aggregate):
            items = node.group_keys
        else:
            return node, key
        item = next((i for i in items if i.alias == key), None)
        if item is None or not isinstance(item.expr, Col):
            return None
        key = item.expr.name
        if isinstance(node, Aggregate):
            return node.input, key
        node = node.input
