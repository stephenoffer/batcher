"""Worker-side metering — the seam that closes the Core→Kyber loop on the distributed path.

`Core measures, Kyber decides` is a *contract*, not a single-node convenience: the cost
coefficients Kyber calibrates and the memory model Carbonite fits are meant to be learned
from whatever the engine actually ran. But a distributed stage runs its sub-plan inside a
Ray worker, and the `MetadataHub` lives on the driver — so a worker that calls the plain
`execute_plan` throws its measurements away. Only the disk-aggregate map task was metered;
distributed sorts, windows, joins, distinct and writes contributed nothing.

That skew is self-reinforcing. The distributed path runs the *largest* inputs and is the
one that spills, so the operators most in need of a fitted `peak_bytes` model were exactly
the ones never feeding it. This module is the two-call fix:

* `execute_metered` replaces a worker's `nat.execute_plan(...)`, returning the sub-plan's
  `ExecMetrics` document alongside its batches;
* `record_worker_metrics` runs on the **driver**, folding the workers' documents into the
  hub (and, optionally, into the `QueryProfile`).

Calibration buckets by operator `kind`, so a worker's sub-plan-local `op_id`s need no
global correlation with the driver's tree — which is why `record_exec_metrics` is called
with no `planned` ops and the rows carry no signature. Both calls are best-effort: an
engine that predates `execute_plan_metered`, or a malformed document, degrades to the
unmetered result rather than failing the query.
"""

from __future__ import annotations

import contextlib
import json
import threading
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any

import pyarrow as pa

from batcher._internal.native import engine
from batcher.dist.executors.ray_runtime.task_cost import (
    mark_in_task,
    outside_task_cost,
    query_metrics_out,
)

__all__ = [
    "MetricsBuffer",
    "drain_worker_metrics",
    "execute_chunked_metered",
    "execute_metered",
    "metered_runner",
    "record_worker_metrics",
]


def execute_metered(
    plan_ir: str,
    sources: list[list[pa.RecordBatch]],
    engine_config: str,
    query_id: str | None = None,
) -> tuple[list[pa.RecordBatch], str]:
    """Run a sub-plan in a worker, returning its batches and its `ExecMetrics` document.

    A drop-in for `nat.execute_plan` inside a Ray task. The returned JSON string is opaque
    here — it travels back to the driver, where `record_worker_metrics` parses it. Degrades
    to `("", unmetered batches)` on an engine without the metered entry point, so a worker
    never fails a query to collect a statistic.

    Args:
        plan_ir: The lowered sub-plan IR, already JSON-encoded.
        sources: Input relations, one list of batches per source id.
        engine_config: The driver's engine config JSON, shipped to the worker.
        query_id: The cancel registration the engine polls, or None for none.

    Returns:
        A pair of the result batches and the raw `ExecMetrics` JSON (`""` if unavailable).
    """
    nat = engine()
    metered = getattr(nat, "execute_plan_metered", None)
    if metered is None:
        return nat.execute_plan(plan_ir, sources, engine_config, query_id), ""
    batches, metrics_json = metered(plan_ir, sources, engine_config, query_id)
    return batches, _stamped_with_this_worker(metrics_json)


def execute_aggregated_metered(
    plan_ir: str,
    sources: list,
    group_keys_json: str,
    aggregates_json: str,
    engine_config: str,
    finalize: bool,
    query_id: str | None = None,
) -> tuple[pa.RecordBatch, str]:
    """`execute_metered` for a plan whose rows are folded into an aggregate in the same call.

    Args:
        plan_ir: The lowered sub-plan IR, already JSON-encoded.
        sources: Input relations, one list of batches per source id.
        group_keys_json: The aggregate's group keys.
        aggregates_json: Its aggregate functions.
        engine_config: The driver's engine config JSON, shipped to the worker.
        finalize: Whether every group is whole here, so the result rows can be made now.
        query_id: The cancel registration the engine polls, or None for none.

    Returns:
        The result rows or the partial state, and the plan's raw `ExecMetrics` JSON.
    """
    out, metrics_json = engine().execute_plan_aggregated(
        plan_ir, sources, group_keys_json, aggregates_json, engine_config, finalize, query_id
    )
    return out, _stamped_with_this_worker(metrics_json)


def metered_runner(plan_ir: str, engine_config: str) -> tuple[Callable, list[str]]:
    """`execute_metered` for a plan run once per chunk of a partition.

    Returns:
        A function from one chunk's batches to the plan's output over them, and the list its
        `ExecMetrics` documents are added to, one a chunk.
    """
    documents: list[str] = []

    def run(rows: list[pa.RecordBatch]) -> list[pa.RecordBatch]:
        out, document = execute_metered(plan_ir, [rows], engine_config)
        if document:
            documents.append(document)
        return out

    return run, documents


def execute_chunked_metered(
    plan_ir: str,
    sources: list[list[pa.RecordBatch]],
    driving: int,
    chunks,
    engine_config: str,
    memory_budget: int = 0,
) -> tuple[list[pa.RecordBatch], str]:
    """`execute_metered` with `sources[driving]` streamed from `chunks` past resident builds.

    The engine prepares every build side once and folds each chunk through the plan
    (`bc_interp::execute_chunked_metered`); its metrics sum every chunk's counts, so they are
    the split's real cardinalities. Raises the engine's `MemoryBudgetExceededError` past
    `memory_budget`, and its not-chunkable error for a plan that cannot run this way (ask
    `plan_chunkable` first).

    Args:
        plan_ir: The lowered sub-plan IR, already JSON-encoded.
        sources: Input relations, one list per source id; `sources[driving]` is a zero-row
            batch carrying the driving relation's schema.
        driving: The source id the chunks feed.
        chunks: An iterator of batch lists, the driving relation in order.
        engine_config: The driver's engine config JSON, shipped to the worker.
        memory_budget: Bytes the path may hold; `0` leaves the engine config's.

    Returns:
        A pair of the result batches and the raw `ExecMetrics` JSON.
    """
    batches, metrics_json = engine().execute_plan_chunked_metered(
        plan_ir, sources, driving, chunks, engine_config, None, memory_budget
    )
    return batches, _stamped_with_this_worker(metrics_json)


def _stamped_with_this_worker(metrics_json: str) -> str:
    """Tag every op in a metrics document with the hardware state of the node that ran it.

    A worker's measurements — times, bytes, faults — describe the *worker's* hardware, but
    they are recorded into the hub on the driver, which is frequently a different machine and
    on a heterogeneous cluster is a different machine from most of the workers. Stamping here,
    where the measurement was taken, is what keeps the attribution honest across the trip: the
    driver's transcription then reads this rather than assuming its own.

    Without it, a fleet of large workers driven from a small head node teaches Kyber the head
    node's cost coefficients for work that ran on the workers, and every plan sized from them
    is wrong in the same direction. Best-effort: an unparseable document is passed through
    unchanged rather than dropping a worker's whole contribution over a tagging step.

    Args:
        metrics_json: The raw `ExecMetrics` document from this worker's engine.

    The worker's CPU *clamp* travels the same way and for the same reason. Whether a cgroup's
    quota is binding is a property of the container the work ran in, and on a cluster that is
    the worker's container, never the driver's. A driver reading its own (unthrottled) counters
    on a worker's behalf would report a quiet box for a fleet being clamped to a third of its
    quota — which is the reading that makes `plan.feedback.oversubscribed` shrink the very
    reservations that are already starved.

    Returns:
        The document with `hw_fingerprint` and `cpu_throttled_ratio` set on every op, or the
        original on any failure.
    """
    if not metrics_json:
        return metrics_json
    from batcher._internal.hardware import fingerprint
    from batcher._internal.hardware.cgroup import cgroup_throttled_ratio
    from batcher._internal.hardware.cpu import cpu_thermal_events

    try:
        doc = json.loads(metrics_json)
        here = fingerprint()
        throttled = cgroup_throttled_ratio() or 0.0
        thermal = cpu_thermal_events()
        for op in doc.get("ops", []):
            op["hw_fingerprint"] = here
            op["cpu_throttled_ratio"] = throttled
            op["cpu_thermal_events"] = thermal
        mark_in_task(doc)
        return json.dumps(doc)
    except (ValueError, TypeError, AttributeError):
        return metrics_json


def record_worker_metrics(
    hub: Any,
    metrics_jsons: Iterable[str],
    metrics_out: list[dict[str, Any]] | None = None,
) -> None:
    """Fold distributed workers' sub-plan metrics into the hub (driver side).

    Each worker measured its own shard, so the documents are recorded independently rather
    than merged: calibration wants one sample per (kind, rows) observation, and a
    W-worker stage legitimately contributes W samples. `metrics_out` is the separate
    channel the conductor's `QueryProfile` renders as the map sub-plan section — that one
    *is* merged, by `merge_metric_ops`, because it is a display of one logical stage.

    Args:
        hub: The `FeedbackSink` to record into, or `None` to only fill `metrics_out`.
        metrics_jsons: Raw `ExecMetrics` documents, one per worker task; `""` is skipped.
        metrics_out: When given, each worker's parsed `ExecMetrics` **document** is appended
            to it — not just its op-list. The document also carries the ``query`` block, the
            whole-execution CPU / memory / disk reading, and a worker's share of that is only
            recoverable here: it is measured per task, so dropping it on the driver is the
            difference between a distributed run reporting what it cost the cluster and
            reporting nothing at all.
    """
    from batcher.config import active_config

    morsel_rows = active_config().execution.morsel_rows
    for metrics_json in metrics_jsons:
        if not metrics_json:
            continue
        if hub is not None:
            from batcher import core

            core.record_exec_metrics(hub, metrics_json, morsel_rows)
        if metrics_out is not None:
            with contextlib.suppress(ValueError, TypeError):
                metrics_out.append(outside_task_cost(json.loads(metrics_json)))


class MetricsBuffer:
    """A Flight worker's measurements, held until the driver drains them.

    Bounded: a fleet actor outlives the query that spawned it, and a driver on a path that
    never drains would otherwise grow this for the actor's whole life. Dropping the oldest is
    right for a *sample*, since calibration wants observations, not all of them.

    Each document is kept under the plan id of the query whose call produced it, and a drain
    takes only its own query's: a fleet is shared by every query in the session, and one
    query's drain recording another's work credited the wrong stage with it.

    A failed stage's drain also *poisons* its query's id, dropping every later report under
    it. A failed stage leaves work behind that has not reported yet: tasks still running,
    still fetching their input, or not yet started. The plan id travels with every call the
    driver submits, so it is the one mark all of them carry. The poison outlives the stage,
    so a later stage of the same query teaches nothing from this fleet either. That matters
    only where a query carries on past a failed stage under the same id: inside a distributed
    `iter_batches` stream or write, whose one id spans a worker-loss retry and any `collect`
    run in the loop. A plain `collect` takes a fresh id for every attempt.

    What a dropped document *cost* is kept, and handed over at the drain as one document with
    no operators. The engine counts that CPU as reported (`bc_interp::unmetered_cpu_ns`), so
    nothing else would add it to the query's total.
    """

    #: Poisoned plan ids remembered per actor. A plan id is minted per query, so only the
    #: most recent failures can still have work in flight.
    _POISONED_KEPT = 64

    #: Plans whose dropped cost is held at once. A query that is over never drains its own.
    _DROPPED_KEPT = 64

    def __init__(self, maxlen: int) -> None:
        self._documents: deque[tuple[int | None, str]] = deque(maxlen=maxlen)
        self._poisoned: deque[int] = deque(maxlen=self._POISONED_KEPT)
        # Plan id -> CPU and wall nanoseconds of the documents dropped since its last drain.
        self._dropped: dict[int | None, tuple[int, int]] = {}
        self._lock = threading.Lock()

    def sink(self, plan: int | None) -> Callable[[str], None]:
        """Where one metered call reports, under the plan id of the query that made it.

        Args:
            plan: The calling query's plan id, as the call adopted it.

        Returns:
            A callable appending one `ExecMetrics` document, unless `plan` is poisoned.
        """

        def report(document: str) -> None:
            if not document:
                return
            with self._lock:
                if plan in self._poisoned:
                    self._drop(plan, document)
                    return
                if len(self._documents) == self._documents.maxlen:
                    self._drop(*self._documents.popleft())
                self._documents.append((plan, document))

        return report

    def _drop(self, plan: int | None, document: str) -> None:
        """Keep only what a document says its execution cost. Call with the lock held."""
        try:
            query = json.loads(document).get("query") or {}
            cost = int(query.get("cpu_ns") or 0), int(query.get("wall_ns") or 0)
        except (ValueError, TypeError, AttributeError):
            return
        if cost[0] <= 0:
            return
        cpu, wall = self._dropped.pop(plan, (0, 0))
        if len(self._dropped) >= self._DROPPED_KEPT:
            del self._dropped[next(iter(self._dropped))]
        self._dropped[plan] = cpu + cost[0], wall + cost[1]

    def drain(self, plan: int | None = None, poison: bool = False) -> list[str]:
        """Hand over a query's documents reported since its last drain, oldest first.

        Clearing on read is what makes a reused fleet actor's next stage report its own work
        rather than the previous stage's again.

        Args:
            plan: The draining query's plan id; `None` takes every query's documents.
            poison: The query's stage failed: also drop whatever it reports from now on.

        Returns:
            The documents, then one holding the cost of any that were dropped; empty when no
            metered call of the query has reported.
        """
        with self._lock:
            if poison and plan is not None and plan not in self._poisoned:
                self._poisoned.append(plan)
            marks = list(self._dropped) if plan is None else [plan]
            costs = [self._dropped.pop(mark) for mark in marks if mark in self._dropped]
            dropped = [
                json.dumps({"ops": [], "query": {"cpu_ns": cpu, "wall_ns": wall}})
                for cpu, wall in costs
            ]
            if plan is None:
                out = [document for _plan, document in self._documents]
                self._documents.clear()
                return out + dropped
            out = [document for mark, document in self._documents if mark == plan]
            kept = [(mark, document) for mark, document in self._documents if mark != plan]
            self._documents.clear()
            self._documents.extend(kept)
            return out + dropped


def drain_worker_metrics(
    actors: Iterable[Any],
    hub: Any,
    metrics_out: Any = None,
    *,
    failed: bool = False,
    settled: bool = False,
) -> None:
    """Pull each Flight worker's `ExecMetrics` documents and fold them in (driver side).

    The disk-shuffle routes hand their metrics back as a task result, because a task
    returns once and its value travels with it. A Flight worker is a long-lived actor
    whose methods return addresses, tickets and paths — so its measurements have to be
    *drained* instead, which is what this does after the barrier.

    Pulled rather than pushed because nothing subscribes to the event bus inside a Ray
    worker: a measurement published there is delivered to no one. One extra round trip per
    stage, carrying a few kilobytes of JSON, against a shuffle that has just moved the data.
    The Flight stages that run metered sub-plans on a fleet call this from their `finally`,
    the one point each exit passes with the actors still alive.

    A stage that **failed** teaches nothing. What its workers measured is the sub-plans that
    finished, and those are the ones that fitted: the reducer that ran out of memory left no
    document. Recording the survivors would fit the memory model below the shapes that fail.
    Its documents are still drained, even with nothing to record them into, and inside a
    query the drain poisons that query's plan id on each worker (`MetricsBuffer`): a reused
    fleet keeps a document until the next drain, and the next stage would record it as its
    own, including documents from the failed stage's tasks that report after this drain.
    A stage that waited for every task it submitted is `settled`: nothing of it can report
    late, so its query is not poisoned and the stage replacing it still learns.

    Best-effort in every direction. An actor that has died, an engine without the drain
    method, a malformed document, a hub that cannot be written — each costs its own
    contribution and nothing else. No statistic is worth failing a query for, or leaving a
    fleet unreleased behind.

    Args:
        actors: The Flight worker handles this stage ran on.
        hub: The `FeedbackSink` to record into, or `None` to only fill `metrics_out`.
        metrics_out: When given, each worker's parsed document is appended to it for the
            conductor's `QueryProfile`, and on a stage that finished, each worker's credit
            window evidence as `{"shuffle_channel": ...}` (`ShuffleSession.channel_evidence`),
            which the conductor learns the next run's window from.
        failed: The stage raised or was abandoned: drain the workers, record nothing into
            `hub`.
        settled: A failed stage's tasks have all finished or been cancelled.
    """
    # A stage nested in another (a union's branch, a join below an aggregate) is not always
    # handed the list, and what its workers spent is the query's all the same.
    documents_out = query_metrics_out() if metrics_out is None else metrics_out
    if not failed and hub is None and documents_out is None:
        return
    import ray

    from batcher.dist.fleet.plan_id import query_plan_id
    from batcher.dist.flight_worker import current_plan_id

    plan = current_plan_id()  # the id this stage's calls carried
    # Poisoning needs an id minted for this query: outside one, the id is the fleet's own,
    # and poisoning it would silence every later stage on the fleet.
    poison = failed and not settled and query_plan_id() is not None
    if failed:
        hub = None

    pending, channels = [], []
    for actor in actors:
        drain = getattr(actor, "drain_metrics", None)
        if drain is None:  # an actor from an engine that predates the drain
            continue
        with contextlib.suppress(Exception):
            pending.append(drain.remote(plan, poison))
        # Taken on a failed stage too, thrown away, and the query poisoned as its documents are:
        # left behind, a failed stage's rounds would be read by the next stage of the same
        # query as its own.
        evidence = getattr(actor, "channel_evidence", None)
        if evidence is not None and (failed or metrics_out is not None):
            with contextlib.suppress(Exception):
                channels.append(evidence.remote(plan, poison) if poison else evidence.remote(plan))
    documents: list[str] = []
    for ref in pending:
        with contextlib.suppress(Exception):  # a worker that died after its work landed
            documents.extend(ray.get(ref) or [])
    for ref in channels:
        with contextlib.suppress(Exception):
            channel = ray.get(ref)
            if channel and not failed and metrics_out is not None:
                metrics_out.append({"shuffle_channel": channel})
    try:
        record_worker_metrics(hub, documents, documents_out)
    except Exception as exc:  # the caller's `finally` still has a fleet to release
        from batcher._internal.logging import note_suppressed

        note_suppressed("dist", "record the Flight workers' measurements", exc)
