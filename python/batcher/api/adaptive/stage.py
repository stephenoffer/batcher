"""Run one stage of the adaptive loop and add what it cost to the query (control plane, `api`).

`staging` decides where a plan is cut and owns the resources the cuts hold; this executes a
single piece and hands its result back.
"""

from __future__ import annotations

import pyarrow as pa

from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan, empty_result_schema
from batcher.plan.profile import ProfileCollector

__all__ = ["_as_table", "_run_stage", "_table"]


def _run_stage(
    node: LogicalPlan,
    sources: list[Source],
    hub,
    distributed: bool = False,
    num_workers: int | None = None,
    transport: str = "auto",
    *,
    materialize: bool = True,
    profile: ProfileCollector | None = None,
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

    # A profile of its own: operators are numbered within a stage's plan, so only what the
    # stage cost the machine adds up across stages.
    own = ProfileCollector() if profile is not None else None
    ctx = core.ExecutionContext(
        columns=node.available_columns(),
        hub=hub,
        num_workers=num_workers,
        transport=transport,
        profile=own,
    )
    try:
        if core.has_map_batches(node):
            if distributed:
                from batcher.api import executors

                return executors.select(node, distributed=True).execute(node, sources, ctx), []
            batches = core.execute_with_udfs(node, sources)
            return _table(batches, node), []

        from batcher.api.orchestration import run_relational

        return run_relational(node, sources, ctx, distributed=distributed, materialize=materialize)
    finally:
        if profile is not None and own is not None:
            for document in own.worker_metrics:
                own.record_usage(document.get("query"))
            profile.usage = profile.usage.merged(own.usage)


def _as_table(result: pa.Table | Source, node: LogicalPlan) -> pa.Table:
    """The stage result as a table — reading a `MaterializedSource` back if needed."""
    if isinstance(result, pa.Table):
        return result
    return _table(list(result.iter_batches()), node)


def _table(batches, node) -> pa.Table:
    if batches:
        return pa.Table.from_batches(batches, schema=batches[0].schema)
    # An empty stage result still has to carry the types a matching run would produce.
    # This used to be `pa.table({c: [] for c in ...})`, which types every column `null`
    # — so an adaptive re-plan that staged zero rows handed the next stage a schema the
    # non-adaptive path would have typed `int64`. Share the one neutral spelling.
    names = node.available_columns()
    return pa.Table.from_batches([], schema=empty_result_schema(node, names))
