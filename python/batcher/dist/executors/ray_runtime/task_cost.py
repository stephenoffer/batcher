"""What a Ray task's process spent, reported beside whatever the task returns.

Most of a disk-shuffle stage is not a metered sub-plan: it reads the input, folds partial
aggregates, writes buckets and reads them back. A distributed group-by over the disk shuffle
reported 0.01 of the 20 CPU-seconds its tasks used (`benchmarks/cluster/cpu_attribution.py`).

A Ray worker runs one task at a time, so the CPU its process uses during a task is the task's.
Every task function is wrapped where it becomes a Ray task (`lifecycle._wrap_tasks`), and the
wrapped task hands that figure back as a second return value, so no task or stage has to pass it
along. An `ExecMetrics` document produced inside a task is part of the same figure; it is marked,
and the driver leaves its CPU out of the query's total (`outside_task_cost`).

Flight workers are actors serving several calls at once and are measured by `stage_cpu`.
"""

from __future__ import annotations

import contextlib
import functools
import json
import threading
import time
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from typing import Any

__all__ = [
    "MeasuredTask",
    "as_remote",
    "mark_in_task",
    "outside_task_cost",
    "query_metrics_out",
    "task_costs",
]

#: The refs of the current query's task costs, or None when nothing collects them.
_COSTS: ContextVar[list[Any] | None] = ContextVar("batcher_task_costs", default=None)

#: Where the current query's workers' documents go, for a stage that was not handed the list.
_METRICS_OUT: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "batcher_query_metrics_out", default=None
)

#: Set on the thread that runs a measured task, in the worker.
_RUNNING = threading.local()

#: On a document's `query` block: its CPU and wall clock are inside its task's own figure.
_IN_TASK = "in_task"


def in_measured_task() -> bool:
    """Whether the calling thread is running a task whose whole process is measured."""
    return getattr(_RUNNING, "active", False)


def _measured(fn: Callable) -> Callable:
    """`fn`, returning its result and an `ExecMetrics` document of what its process spent."""

    @functools.wraps(fn)
    def run(*args, **kwargs):
        # Ray ships this function by value, so the flag has to be reached through the module.
        from batcher.dist.executors.ray_runtime import task_cost

        cpu, wall = time.process_time_ns(), time.monotonic_ns()
        task_cost._RUNNING.active = True
        try:
            result = fn(*args, **kwargs)
        finally:
            task_cost._RUNNING.active = False
        query = {"cpu_ns": time.process_time_ns() - cpu, "wall_ns": time.monotonic_ns() - wall}
        return result, json.dumps({"ops": [], "query": query})

    return run


class MeasuredTask:
    """A Ray task function whose `.remote()` also reports what the task cost.

    Args:
        fn: The plain function.
        ray: The `ray` module.
        options: The `ray.remote` options the task is created with.
    """

    def __init__(self, fn: Callable, ray: Any, options: dict) -> None:
        self._task = ray.remote(**options, num_returns=2)(_measured(fn))

    def options(self, **options: Any) -> MeasuredTask:
        """This task with scheduling options overridden, as Ray's own `.options` does."""
        bound = object.__new__(MeasuredTask)
        bound._task = self._task.options(**options)
        return bound

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        """Submit the task. Returns the ref of its result alone."""
        result, cost = self._task.remote(*args, **kwargs)
        costs = _COSTS.get()
        if costs is not None:
            costs.append(cost)
        return result


def as_remote(original: Any, ray: Any, options: dict) -> Any:
    """The Ray handle for `original`: a measured task, or a plain actor class.

    An actor's process outlives its calls and serves other queries, so it has no one task
    whose cost its CPU is.
    """
    if isinstance(original, type):
        return ray.remote(**options)(original)
    return MeasuredTask(original, ray, options)


@contextlib.contextmanager
def task_costs(metrics_out: list[dict[str, Any]] | None) -> Iterator[None]:
    """Append to `metrics_out` what every task submitted inside the block cost.

    A task that failed, or a speculative copy still running when the block ends, reports
    nothing: neither is waited for.

    Args:
        metrics_out: Where the documents go; None leaves an enclosing block collecting.
    """
    if metrics_out is None:
        yield
        return
    costs: list[Any] = []
    token, out = _COSTS.set(costs), _METRICS_OUT.set(metrics_out)
    try:
        yield
    finally:
        _COSTS.reset(token)
        _METRICS_OUT.reset(out)
        if costs:
            import ray

            with contextlib.suppress(Exception):
                costs, _running = ray.wait(costs, num_returns=len(costs), timeout=0)
                for cost in costs:
                    with contextlib.suppress(Exception):  # the task failed
                        metrics_out.append(json.loads(ray.get(cost)))


def query_metrics_out() -> list[dict[str, Any]] | None:
    """The list the enclosing `task_costs` block fills, or None outside one."""
    return _METRICS_OUT.get()


def mark_in_task(document: dict[str, Any]) -> None:
    """Note on a document that the task it was produced in reports its CPU."""
    if in_measured_task() and isinstance(document.get("query"), dict):
        document["query"][_IN_TASK] = True


def outside_task_cost(document: dict[str, Any]) -> dict[str, Any]:
    """`document` for adding to a query's total: without CPU its task has already reported."""
    query = document.get("query")
    if not isinstance(query, dict) or not query.get(_IN_TASK):
        return document
    return {**document, "query": {**query, "cpu_ns": 0, "wall_ns": 0}}
