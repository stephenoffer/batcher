"""What a Ray task's process spent, reported beside whatever the task returns.

Most of a disk-shuffle stage is not a metered sub-plan: it reads the input, folds partial
aggregates, writes buckets and reads them back. A distributed group-by over the disk shuffle
reported 0.01 of the 20 CPU-seconds its tasks used (`benchmarks/cluster/cpu_attribution.py`).

A Ray worker runs one task at a time, so the CPU its process uses during a task is the task's,
and so is what the programs it starts use.
Every task function is wrapped where it becomes a Ray task (`lifecycle._wrap_tasks`), and the
wrapped task hands that figure back as a second return value, so no task or stage has to pass it
along. An `ExecMetrics` document produced inside a task is part of the same figure; it is marked,
and the driver leaves its CPU out of the query's total (`outside_task_cost`).

An actor outlives its calls, so it keeps its own account (`ProcessCost`) and the driver collects
it when a run is done with the actor (`collect_actor_costs`). Flight workers serve several
queries at once and are measured by `stage_cpu`.
"""

from __future__ import annotations

import contextlib
import functools
import json
import multiprocessing
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

__all__ = [
    "MeasuredTask",
    "ProcessCost",
    "TaskCosts",
    "as_remote",
    "billed",
    "collect_actor_costs",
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

        cpu, wall = task_cost._cpu_ns(), time.monotonic_ns()
        before = task_cost._process_usage()
        task_cost._RUNNING.active = True
        try:
            result = fn(*args, **kwargs)
        finally:
            task_cost._RUNNING.active = False
        spent = max(0, task_cost._cpu_ns() - cpu)
        query = {"cpu_ns": spent, "wall_ns": time.monotonic_ns() - wall}
        load = task_cost._machine_load(before)
        return result, json.dumps({"ops": [], "query": query, "task": load})

    return run


def _cpu_ns() -> int:
    """CPU this process and its children have used, to take differences from.

    A UDF that runs ffmpeg, or a pool of its own, spends its CPU in children. One that has ended
    and been waited for is in `os.times`; one still running is read from `/proc`. A child that
    ends between two readings only moves from the second to the first, with all it ever used, so
    a difference counts it once.
    """
    ended = os.times()
    reaped = int((ended.children_user + ended.children_system) * 1e9)
    return time.process_time_ns() + reaped + sum(_running_children_cpu_ns() or ())


def _running_children_cpu_ns() -> list[int] | None:
    """What each child still running has used, or `None` where the kernel does not list them.

    Its own ended children count with it. One of its that is still running does not.
    """
    tasks = Path("/proc/self/task")
    if not (tasks / str(os.getpid()) / "children").exists():
        return None
    lists: list[str] = []
    for task in tasks.iterdir():
        with contextlib.suppress(OSError):  # the thread has just ended
            lists.append((task / "children").read_text())
    found: list[int] = []
    tick_ns = 1_000_000_000 // os.sysconf("SC_CLK_TCK")
    for pid in " ".join(lists).split():
        with contextlib.suppress(OSError, ValueError, IndexError):  # it has just ended
            # After the name, which may hold spaces: utime, stime, cutime and cstime are the
            # 14th to 17th fields of `proc_pid_stat(5)`, and the name is the second.
            fields = Path("/proc", pid, "stat").read_text().rpartition(")")[2].split()
            found.append(sum(map(int, fields[11:15])) * tick_ns)
    return found


def _process_usage() -> list[Any]:
    """`getrusage` for this process and its ended children; empty on Windows, which has none."""
    try:
        import resource
    except ImportError:
        return []
    return [resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]


def _machine_load(before: list[Any]) -> dict[str, Any]:
    """What tells a task that wanted little CPU from one that was not given any.

    Named as `plan.feedback.oversubscribed` reads them. `child_processes` says a child is still
    running whose CPU could not be read, so a UDF run in a process pool looks idle from here.
    """
    from batcher._internal.hardware.cgroup import cgroup_throttled_ratio
    from batcher._internal.hardware.cpu import cpu_thermal_events

    used = list(zip(before, _process_usage(), strict=True))
    unread = _running_children_cpu_ns() is None
    return {
        "invol_ctx_switches": sum(after.ru_nivcsw - was.ru_nivcsw for was, after in used),
        "major_faults": sum(after.ru_majflt - was.ru_majflt for was, after in used),
        "cpu_throttled_ratio": cgroup_throttled_ratio() or 0.0,
        "cpu_thermal_events": cpu_thermal_events(),
        "child_processes": unread and bool(multiprocessing.active_children()),
    }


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


class TaskCosts:
    """The costs of one stage's own tasks, kept beside the query's total.

    `task_costs` collects for a whole query, and only when something measures it. A stage that
    learns from its tasks needs just its own, whether or not the query is profiled.
    """

    def __init__(self) -> None:
        self._refs: list[tuple[Any, float]] = []

    def submit(self, submit: Callable[[], Any], cores: float) -> Any:
        """Call `submit`, keeping the cost of the task it submits under `cores`.

        Args:
            submit: Submits one measured task and returns its ref.
            cores: What the caller planned the task on, handed back by `finished`.

        Returns:
            What `submit` returned.
        """
        enclosing, mine = _COSTS.get(), []
        token = _COSTS.set(mine)
        try:
            return submit()
        finally:
            _COSTS.reset(token)
            self._refs.extend((ref, cores) for ref in mine)
            if enclosing is not None:
                enclosing.extend(mine)

    def finished(self) -> list[tuple[dict[str, Any], float]]:
        """Each finished task's cost document and planned cores. Waits for none of them."""
        if not self._refs:
            return []
        import ray

        out = []
        done, _running = ray.wait(
            [ref for ref, _ in self._refs], num_returns=len(self._refs), timeout=0
        )
        ready = set(done)
        for ref, cores in self._refs:
            if ref in ready:
                with contextlib.suppress(Exception):  # the task failed
                    out.append((json.loads(ray.get(ref)), cores))
        return out


class ProcessCost:
    """What this actor's process has spent since it was last asked.

    The account opens at the first call after it was last settled, because a warm actor's own
    threads use CPU while it waits for a query. From then on CPU is the whole process's, so what
    a UDF's threads do between two calls counts. Wall clock covers only the calls.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._opened: int | None = None  # the process's CPU then, or None while settled
        self._busy = 0
        self._calls = 0
        self._since = 0

    @contextlib.contextmanager
    def call(self) -> Iterator[None]:
        """Count the enclosed work's wall clock; calls that overlap count it once."""
        with self._lock:
            if self._opened is None:
                self._opened = _cpu_ns()
            if self._calls == 0:
                self._since = time.monotonic_ns()
            self._calls += 1
        try:
            yield
        finally:
            with self._lock:
                self._calls -= 1
                if self._calls == 0:
                    self._busy += time.monotonic_ns() - self._since

    def take(self) -> str:
        """The spending so far as an `ExecMetrics` document, and settle it."""
        with self._lock:
            cpu, now = _cpu_ns(), time.monotonic_ns()
            if self._calls:
                self._busy += now - self._since
                self._since = now
            spent = 0 if self._opened is None else max(0, cpu - self._opened)
            query = {"cpu_ns": spent, "wall_ns": self._busy}
            self._opened, self._busy = cpu if self._calls else None, 0
        return json.dumps({"ops": [], "query": query})


def billed(method: Callable) -> Callable:
    """An actor method whose running time counts in the actor's `_cost`, a `ProcessCost`."""

    @functools.wraps(method)
    def run(self, *args, **kwargs):
        with self._cost.call():
            return method(self, *args, **kwargs)

    return run


#: How long a finished run waits for its actors' accounts. They are idle by then, so this only
#: bounds what a lost one can hold up.
_ACTOR_COST_TIMEOUT_S = 5.0


def collect_actor_costs(actors: Iterable[Any], *, retiring: bool = False) -> None:
    """Add what each actor spent since it was last asked to the current query's metrics.

    Called when a run ends, however it ends. A query nobody is measuring still asks, without
    waiting for the answer, so that its cost is not left for the pool's next query to report.

    Best effort: an actor that is gone, or has no `process_cost`, adds nothing. A pool shared by
    two queries at once bills what both spent to whichever finishes first.

    Args:
        actors: Handles of actors with a `process_cost` method.
        retiring: The caller kills them next, so they have no next query to protect. Asking one
            without waiting would only have Ray warn that the call died with it.
    """
    metrics_out = _METRICS_OUT.get()
    if metrics_out is None and retiring:
        return
    refs = []
    for actor in actors:
        with contextlib.suppress(Exception):
            refs.append(actor.process_cost.remote())
    if not refs or metrics_out is None:
        return
    import ray

    with contextlib.suppress(Exception):
        ready, _late = ray.wait(refs, num_returns=len(refs), timeout=_ACTOR_COST_TIMEOUT_S)
        for ref in ready:
            with contextlib.suppress(Exception):  # the actor died
                metrics_out.append(json.loads(ray.get(ref)))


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
