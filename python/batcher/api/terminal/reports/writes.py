"""One report per write: what running the plan and storing its result cost.

A write may collect its plan first, stream it into the sink, or have the workers store what
they computed. Only the first reached the event bus, as a query that knew nothing of the write.
The report is opened here, around all of them, and a query the write runs on the way joins it
(`scope.report_scope`).
"""

from __future__ import annotations

import contextlib
import functools
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from batcher.api.terminal.reports.facts import public_name
from batcher.api.terminal.reports.scope import in_report_scope, report_scope
from batcher.api.terminal.routing import resolve_distributed
from batcher.plan.profile.usage import UsageStopwatch

if TYPE_CHECKING:
    from batcher.io.manifest import WriteManifest
    from batcher.io.source import Source
    from batcher.plan.logical import LogicalPlan
    from batcher.plan.profile import ProfileCollector

__all__ = ["reported_write"]


def reported_write(write: Callable[..., WriteManifest]) -> Callable[..., WriteManifest]:
    """Run `write` as one reported query. Calls straight through when nothing reads reports.

    Args:
        write: The write terminal, taking the plan and its sources first and `distributed` by
            keyword.

    Returns:
        The wrapped terminal.
    """

    @functools.wraps(write)
    def reported(
        plan: LogicalPlan, sources: list[Source], *args: Any, **kwargs: Any
    ) -> WriteManifest:
        from batcher._internal import events
        from batcher.api.terminal import event_log
        from batcher.api.terminal.lineage import emit_run_start
        from batcher.observe import ensure_sinks

        ensure_sinks()
        collector = event_log.event_log_collector()
        if collector is None or in_report_scope():
            return write(plan, sources, *args, **kwargs)
        query_id = event_log.start_query_report(
            event_log.query_label(plan), event_log.pipeline_signature(plan)
        )
        emit_run_start(query_id, plan, sources)
        started = time.perf_counter()
        try:
            # Resolved here because it decides whose cost to count; `write` takes the answer.
            distributed = resolve_distributed(kwargs.get("distributed", "auto"), plan, sources)
            kwargs["distributed"] = distributed
            cost = _workers_cost if distributed else _process_cost
            with (
                events.query_scope(query_id),
                report_scope(query_id, collector),
                cost(collector),
            ):
                manifest = write(plan, sources, *args, **kwargs)
        except BaseException as exc:
            total_ms = (time.perf_counter() - started) * 1000.0
            event_log.report_failure(
                query_id, total_ms=total_ms, exc=exc, plan=plan, sources=sources
            )
            raise
        event_log.write_event_log(
            collector,
            total_ms=(time.perf_counter() - started) * 1000.0,
            rows=manifest.total_rows,
            query_id=query_id,
            plan=plan,
            sources=sources,
            schema=manifest.schema,
            output={
                "destination": public_name(manifest.destination or ""),
                "files": manifest.num_files,
                "rows": manifest.total_rows,
                "bytes": manifest.total_bytes,
            },
        )
        return manifest

    return reported


@contextlib.contextmanager
def _workers_cost(collector: ProfileCollector) -> Iterator[None]:
    """Charge the write for the tasks and actors it runs that no query inside it reports."""
    from batcher.dist.executors.ray_runtime.task_cost import task_costs

    collector.distributed = True
    documents: list[dict] = []
    try:
        with task_costs(documents):
            yield
    finally:
        for document in documents:
            collector.record_usage(document.get("query"))


@contextlib.contextmanager
def _process_cost(collector: ProfileCollector) -> Iterator[None]:
    """Charge the write for what this process spent beyond what the engine metered."""
    watch = UsageStopwatch()
    try:
        yield
    finally:
        spent, metered = watch.finish(), collector.usage
        spent["cpu_ns"] = max(0, spent["cpu_ns"] - int(metered.cpu_ms * 1e6))
        spent["wall_ns"] = max(0, spent["wall_ns"] - int(metered.wall_ms * 1e6))
        for name in spent.keys() - {"cpu_ns", "wall_ns", "peak_rss_bytes"}:
            spent[name] = max(0, spent[name] - getattr(metered, name))
        collector.record_usage(spent)
