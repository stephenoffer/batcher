"""Run an admitted plan through the local engine, and give the result its declared types.

`_execute_in_memory` is Core's in-process execution over already-resolved batches, metered
when a profile is attached. `_as_declared` is the boundary guarantee every relational result
passes through: the extension types the planner declared are restored on the way out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa

from batcher.api._join_helpers import _empty_result_schema

if TYPE_CHECKING:
    from batcher.io.source import Source
    from batcher.plan.logical import LogicalPlan


#: Sentinel for `_execute_in_memory(feedback=...)` meaning "use this context's hub". A plain
#: `None` default cannot express it: `None` is the meaningful value the fast path passes to
#: turn metric recording off, so the two would be indistinguishable.
_HUB = object()


def _execute_in_memory(logical_opt, plan, opt, ctx, resolved, *, feedback=_HUB):
    """Run the plan through the local engine over already-resolved batches.

    `feedback` is the sink the engine's per-operator `ExecMetrics` are recorded into, and
    defaults to the sentinel meaning "this context's hub" — the ordinary path, where Core
    measuring is the point. `fast_path` passes `None` to turn the recording off, which is a
    quarter of what that path has left to spend; see its module docstring for the trade.
    """
    from batcher import core

    if feedback is _HUB:
        feedback = ctx.hub
    prof = ctx.profile
    # A bare `Scan` is already done: the reader decoded the files and applied the pushed
    # projection, so its batches *are* the result. Handing them back to the engine only to
    # pass them through a no-op operator costs a full round trip across the FFI boundary —
    # about a quarter of the wall clock of `read_parquet(...).collect()`.
    # Profiling wants the per-operator metrics, so it takes the real path.
    table = (
        None
        if prof is not None
        else core.scan_only_result(logical_opt, resolved.batches, opt.source_predicates)
    )
    if table is not None:
        return table

    # The metered path still feeds the hub; it additionally returns the per-operator
    # `ExecMetrics` the conductor's `QueryProfile` needs. An ordinary run takes the plain
    # path and skips even the small metrics serialization.
    if prof is not None:
        batches, metric_ops, usage = core.execute_local_metered(
            opt, resolved.batches, feedback=feedback
        )
        prof.metric_ops = metric_ops
        prof.record_usage(usage)
    else:
        batches = core.execute_local(opt, resolved.batches, feedback=feedback)
    return pa.Table.from_batches(
        batches,
        schema=batches[0].schema if batches else _empty_result_schema(plan, ctx.columns),
    )


def _as_declared(plan: LogicalPlan, table: pa.Table | Source) -> pa.Table | Source:
    """Give the result the extension types the plan says it has.

    An Arrow **extension** type is a label on a storage layout, and the operators that
    rebuild a column through the hash/key machinery return the storage without it. A join
    carrying a decoded image, or a group-by keyed on one, hands back
    `fixed_size_list<uint8>[12]` where `Dataset.schema` says
    `fixed_shape_tensor(uint8, [2, 2, 3])` -- the same numbers under a type that is no
    longer a tensor. Nothing downstream complains, and a model handed it sees a flat vector.

    Restoring it here rather than per operator is deliberate: this is the one place every
    relational result passes through, so every path gets the same answer and none of them
    can disagree with another. Fixing it per operator is what made the spilled `DISTINCT`
    repair have to be scoped so narrowly -- repairing one path while its neighbours kept
    the old shape would have traded one mismatch for another.

    This is a boundary guarantee, not the engine fix. The kernels still drop the label; what
    this does is stop that being visible to a caller, using the schema the planner already
    computed and `Dataset.schema` already promises.

    Args:
        plan: The logical plan whose declared schema the result must match.
        table: The result, or a `Source` for an unmaterialized run.

    Returns:
        `table`, with any extension-typed column restored.
    """
    if not isinstance(table, pa.Table):
        return table  # an unmaterialized `Source`: nothing to re-wrap yet
    declared = plan.available_schema()
    if declared is None:
        return table  # the planner could not type this shape; leave it exactly as it is
    from batcher.dist.executors.plan_analysis import restore_declared_types

    return restore_declared_types(table, declared.arrow)
