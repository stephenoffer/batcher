"""Distributed write — parallel data-file writers + one driver-side commit.

Each worker writes its own shard's data files (its own ``part-NNNNN`` files, with
Hive partitioning if requested) and returns a list of `WrittenFile` locators —
no data flows back through the driver. The driver concatenates the locators into
one `WriteManifest` (a commutative merge) and the caller performs a single
`commit`. This is the file-sink form of the two-phase write the lakehouse sinks
build on for ACID commits.

Three entry points:

* `_distributed_write` re-shards an already-collected result table — the last
  resort, for shapes that could not keep their result partitioned.
* `_distributed_write_plan` is the *streaming* path: each worker reads its own
  source partition, runs the (breaker-free) plan, and writes its output directly,
  so a result larger than the driver's memory never lands on the driver.
* `_distributed_write_partitioned` is the same streaming path over a breaker's
  result that stayed partitioned (`materialize=False`), which is what keeps an
  `ORDER BY` / `GROUP BY` / `JOIN` followed by a write off the driver too.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable, Iterator
from typing import Any

import pyarrow as pa

from batcher._internal.mathx import ceil_div
from batcher._internal.native import engine
from batcher.carbonite.resilience import RecoveryPolicy
from batcher.config import active_config
from batcher.dist.executors.partition_io import _compacted_table_for_shipping
from batcher.dist.executors.partition_io.shard_sizing import (
    collected_shards,
    shard_bytes,
    shards_within,
)
from batcher.io.base._layout import FileLayout, ShardRecord, names_files_by_shard
from batcher.io.manifest import WriteManifest, WrittenFile
from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan
from batcher.plan.types import logical_bytes, retained_bytes


def _write_task_cpus() -> float:
    """The CPU share one write-shard task should reserve.

    A write shard serializes Arrow and pushes bytes at object storage. It waits on the
    network far more than it saturates a core, which is exactly the stage
    `execution.cpu_share_io` exists for — the field's own comment names "write" in its list
    — and this path was the one that never asked for it. Every shard reserved the whole core
    the fleet envelope grants, so a 96-core cluster ran 96 concurrent uploads while nearly
    all of them sat in `send`.

    Packing more of them per core is safe here for the reason it is safe on the map path:
    `task_options` puts the per-task **memory** grant on the same task, and Ray's `memory=`
    is a reservation, so RAM — not the CPU share — is what bounds how many shards a node
    takes. Lowering the CPU ask raises concurrency only up to what the node can hold.

    Never *raises* the ask: a fleet whose envelope already grants less than the IO share
    keeps its smaller grant, because that grant was derived from the plan and this is only a
    prior. Floored at `cpu_share_min` so a shard never asks for an unschedulable sliver.

    Returns:
        Cores to request per shard task; `1.0` when there is no envelope to read.
    """
    from batcher.dist.executors.ray_runtime import current_envelope

    env = current_envelope()
    granted = float(env.num_cpus) if env is not None else 1.0
    execution = active_config().execution
    return max(execution.cpu_share_min, min(granted, execution.cpu_share_io))


@contextlib.contextmanager
def _write_task_scheduling(task_cpus: float) -> Iterator[dict]:
    """Ray `.options(...)` that let a write's shard tasks run against a full cluster.

    A distributed write submits plain Ray tasks, and it very often follows a *shuffle* in
    the same query — `sort(...).write.parquet(distributed=True)` is the canonical shape.
    The shuffle's fleet reserves every schedulable core, and these tasks are submitted
    **outside** that reservation, so the fleet does not slow them down, it makes them
    unplaceable. There is no error and no timeout: the barrier waits forever, reporting
    `0/N tasks finished, cluster CPU 384/384 in use` every two minutes.

    Reproduced on a 4 x 96-core cluster with nothing else running, from
    `bt.read.parquet(...).sort("a").write.parquet(out, distributed=True, num_workers=4)`
    alone in a fresh process — the sort's own fleet is what fills the cluster, so the write
    deadlocks against a reservation its own query made one statement earlier.

    `map._placeable_scheduling` is the answer the map path already had for exactly this,
    and the reason it belongs here too rather than being reimplemented: it hands the
    session fleet back when nothing is mid-shuffle, and otherwise schedules into the
    fleet's own placement group, where `fleet_task_headroom` keeps a sliver unclaimed for
    precisely these stages. Empty when the cluster can place the tasks as they are, which
    is the common case and leaves the ordinary path untouched.

    The IO-sized CPU share (`_write_task_cpus`) rides along, because it is part of the same
    question: `_placeable_scheduling` reserves headroom for *these* tasks, and asking it about
    a whole core when the task wants half of one reserves twice what the stage needs. Inside
    the fleet's reservation it is cut to what one bundle keeps free, which under four cores is
    less than half of one.

    Args:
        task_cpus: Cores one shard task will request.

    Held around the stage's submissions and gather, because the fleet is leased for as
    long as its shard tasks run inside the fleet's reservation (`_placeable_scheduling`).

    Yields:
        Scheduling kwargs for `.options(**kwargs)`. Never empty — the CPU share is always
        stated — so the caller no longer has to branch on an empty fragment.
    """
    from batcher.dist.executors.map import _clamped_to_fleet_bundles, _placeable_scheduling

    with _placeable_scheduling(task_cpus) as placeable:
        yield {"num_cpus": _clamped_to_fleet_bundles([task_cpus], placeable)[0], **placeable}


def _distributed_write(
    sink: Any,
    table: pa.Table,
    path: str,
    partition_by: list[str] | None,
    workers: int,
    *,
    layout: FileLayout | None = None,
    resume: bool = False,
) -> WriteManifest:
    """Write `table` as `workers` shards in parallel, returning the merged manifest.

    The result is always a directory of ``part-*`` files (one per shard), so
    shards never collide. Single-node callers use `Sink.write_partitioned`
    directly; this path is for an already-collected distributed result.

    `layout` and `resume` are the caller's file-sizing and idempotence requests, and both
    have to reach the worker: a shard resolves its own row cap (the whole table *is* here,
    but the split is by shard, so a cap resolved against the whole table would be wrong by
    a factor of `workers`), and a `resume` the workers never saw made a re-run after a
    preemption rewrite every file it had already finished.
    """
    from batcher.dist.executors.ray_runtime import _ensure_ray, gather_map_results

    _ensure_ray(workers)
    if partition_by is None:
        workers = collected_shards(sink, table, workers, layout)
    shards = _write_shards(table, partition_by, workers)
    _refuse_destructive_shards(sink, path, len(shards))
    layout = layout or FileLayout()

    # Gather with preemption recovery: a write-shard whose worker is lost is resubmitted
    # onto a survivor. Each shard writes a deterministic `part-{idx}` file, so a resubmit
    # overwrites any partial file the dead worker left — idempotent, no orphan.
    # `.options(...)` only when there is something to say: an open cluster needs no
    # accommodation, and leaving the submission untouched there keeps the ordinary path
    # exactly as it was rather than routing it through a second Ray object per shard.
    task_cpus = _write_task_cpus()
    with (
        _write_task_scheduling(task_cpus) as scheduling,
        shard_attempts(sink, path) as (policy, once),
    ):
        shard = _write_shard.options(**scheduling, **(ONE_RUN if once else {}))
        results: list[list[WrittenFile]] = gather_map_results(
            lambda idx: shard.remote(
                sink,
                shards[idx],
                path,
                partition_by,
                idx,
                layout.for_shard(idx, len(shards)),
                resume,
            ),
            len(shards),
            policy=policy,
            task_cpus=task_cpus,
        )
    return WriteManifest(tuple(f for shard_files in results for f in shard_files))


#: Ray task options for a shard Ray may not run again by itself.
ONE_RUN = {"max_retries": 0, "retry_exceptions": False}


def appends_in_place(sink: Any) -> bool:
    """Whether running one of `sink`'s shards twice could store its rows twice.

    Args:
        sink: The sink the shards write with.

    Returns:
        True for a table sink in a mode it lists in `unretryable_modes`.
    """
    return getattr(sink, "mode", None) in getattr(sink, "unretryable_modes", frozenset())


@contextlib.contextmanager
def shard_attempts(sink: Any, path: str) -> Iterator[tuple[RecoveryPolicy, bool]]:
    """How often a write's shards may run: as recovery is configured, or once each.

    A lost shard is normally run again, which is safe for a `part-<shard>` file or a keyed
    write. An append commits inside the shard, and a worker lost afterwards looks the same as
    one lost before, so running it again duplicated its rows whenever it was the former.

    Args:
        sink: The sink the shards write with.
        path: The destination, named in the error.

    Yields:
        The policy to gather the shards under, and whether Ray's own retries must be off too.

    Raises:
        BackendError: If a worker is lost while appending.
    """
    from batcher.dist.executors.ray_runtime.policies import recovery_policy

    if not appends_in_place(sink):
        yield recovery_policy(), False
        return
    from ray.exceptions import RayError, RayTaskError

    from batcher._internal.errors import BackendError

    try:
        yield RecoveryPolicy(max_attempts=0), True
    except RayTaskError:
        raise  # the shard itself failed, and says why
    except RayError as exc:
        staged = (
            " Pass staged=True to publish all shards at once." if hasattr(sink, "staged") else ""
        )
        raise BackendError(
            f"a worker was lost while appending to {path!r}, and whether its shard had already "
            "committed is unknown. It was not run again, because that could store its rows "
            "twice. Other shards may have committed too, so check the table before re-running."
            f"{staged}"
        ) from exc


def _refuse_destructive_shards(sink: Any, path: str, shards: int) -> None:
    """Refuse, before any shard runs, a multi-shard write whose mode discards other shards' rows.

    A table sink (SQL, NoSQL, vector) writes every shard into one target, so a mode such as
    ``overwrite`` would let each shard erase the ones before it. Each sink refuses it past
    shard 0 (`destructive_modes`), but only inside the shard, and shards run concurrently:
    shard 0 truncated the table and inserted its rows while the others raised, so the job
    failed *and* the table had lost its old rows and held a fraction of the new ones. Asked
    here, on the driver, nothing has been written when it raises. The per-shard check stays
    as the backstop for any path that reaches a sink without coming through here.

    Args:
        sink: The sink every shard writes with; one with no `destructive_modes` has none.
        path: The destination, named in the error.
        shards: How many shards the write dispatches.

    Raises:
        BackendError: If the sink's `mode` is destructive and there is more than one shard.
    """
    mode = getattr(sink, "mode", None)
    if shards > 1 and mode in getattr(sink, "destructive_modes", frozenset()):
        from batcher._internal.errors import BackendError

        raise BackendError(
            f"mode={mode!r} cannot be used for a distributed write of {shards} shards to "
            f"{path!r}: every shard applies it to the same target, so the shards would "
            "discard or race one another's rows. Nothing was written. Write single-node "
            "(distributed=False), or use a mode this sink can take from many shards at once "
            "(such as 'append' into a target emptied beforehand, or a keyed mode)."
        )


def _write_shards(table: pa.Table, partition_by: list[str] | None, workers: int) -> list[pa.Table]:
    """Divide a collected result into the shards the write workers each take.

    Without `partition_by` a shard is a contiguous row range — every row is equivalent, so
    equal ranges are the balanced split.

    With `partition_by` the split is **by partition key** instead, because row ranges are
    what makes the small-files problem: a key's rows are spread over every range, so each
    of the W shards writes its own file into each of the P partition directories and the
    write emits W x P files rather than P. At 8 workers and 200 daily partitions that is
    1,600 files where 200 were asked for, and each is 1/8th the size — which is the shape
    that makes the *next* query slow, since a scan then pays 1,600 footer reads. Grouping
    whole keys into a shard is Spark's ``repartition($"p").write.partitionBy("p")``, done
    without making the caller ask for it.

    Grouping by key alone would trade one problem for its mirror image: three partitions
    over a hundred workers is three shards, so ninety-seven workers idle while three write
    the entire result. So a key larger than an even share of the rows is *split* across
    shards — the same skew rule the shuffle uses, applied to the write. A key under that
    share stays whole and lands in one file; a key over it becomes as many files as it has
    even shares, which is what a caller wants anyway from a partition too big to be one
    file. Pieces are then packed largest-first onto the currently-lightest shard (LPT bin
    packing), so the residue after splitting does not pile onto one worker.

    Splitting stops at `skew_min_bucket_rows`, the same floor the join's skew detection
    uses, for the same reason: below it a "share" is smaller than the shards are worth,
    and splitting there would recreate the small-files problem out of nothing on a result
    that comfortably fits in one file per key.

    The division is deterministic — a stable sort over a deterministic run order — which
    `resume` depends on: a re-run must assign the same rows to the same part file.

    Args:
        table: The collected result to divide.
        partition_by: Hive partition columns, or None for an unpartitioned write.
        workers: The most shards to produce.

    Returns:
        One table per shard, always at least one (an empty result still writes an empty
        shard, so the output directory exists and reads back as an empty relation).
    """
    n = table.num_rows
    if not partition_by or n == 0:
        per = max(1, ceil_div(n, workers))
        shards = [table.slice(i * per, per) for i in range(workers) if i * per < n]
        return [_compacted_table_for_shipping(s) for s in shards] or [table.slice(0, 0)]

    import pyarrow.compute as pc

    from batcher.config import active_config
    from batcher.io.base._hive import hive_partition_run_starts

    keys = [(c, "ascending") for c in partition_by]
    ordered = table.take(pc.sort_indices(table, sort_keys=keys))
    starts = hive_partition_run_starts(ordered, list(partition_by), pc)
    bounds = zip(starts, [*starts[1:], ordered.num_rows], strict=True)
    share = max(ceil_div(n, workers), active_config().execution.skew_min_bucket_rows, 1)
    pieces: list[pa.Table] = []
    for begin, end in bounds:
        rows = end - begin
        if rows <= share:
            pieces.append(ordered.slice(begin, rows))
            continue
        # A key bigger than one worker's share: cut it into shares so it can run wide.
        # The length is clamped to the run's own end -- `Table.slice` clamps only to the
        # end of the *table*, so an unclamped last piece runs on into the next key and
        # those rows are then written twice.
        pieces.extend(ordered.slice(o, min(share, end - o)) for o in range(begin, end, share))
    if len(pieces) <= 1:
        return [_compacted_table_for_shipping(ordered)]
    buckets: list[list[pa.Table]] = [[] for _ in range(min(workers, len(pieces)))]
    loads = [0] * len(buckets)
    # Two pieces of one key landing in the same shard is harmless: `write_partitioned`
    # regroups a shard by key, so they rejoin into a single file there.
    for piece in sorted(pieces, key=lambda t: -t.num_rows):
        lightest = loads.index(min(loads))
        buckets[lightest].append(piece)
        loads[lightest] += piece.num_rows
    return [_compacted_table_for_shipping(pa.concat_tables(b)) for b in buckets if b]


def _write_shard(
    sink: Any,
    shard: pa.Table,
    path: str,
    partition_by: list[str] | None,
    idx: int,
    layout: FileLayout | None = None,
    resume: bool = False,
) -> list[WrittenFile]:
    return write_partitioned_shard(sink, shard, path, partition_by, idx, layout, resume)


def write_partitioned_shard(
    sink: Any,
    table: pa.Table,
    path: str,
    partition_by: list[str] | None,
    idx: int,
    layout: FileLayout | None = None,
    resume: bool = False,
) -> list[WrittenFile]:
    """Write one shard of a collected table through `sink`, in the protocol it speaks.

    A file sink (one with `write_stream_shard`) takes the file-shard options: `resume` skips
    a ``part-{idx}`` already present and `max_rows_per_file` rolls the shard into several. A
    table sink has no part file to skip or roll and implements only the narrow
    ``write_partitioned(table, path, *, partition_by, file_index)`` (see
    `_write_table_shard`), so handing it those options raised ``TypeError`` inside the
    worker on every distributed write of a collected or `map_batches` result to one.

    Args:
        sink: The sink this shard writes with.
        table: The shard's rows.
        path: The destination.
        partition_by: Hive partition columns, if any.
        idx: This shard's index.
        layout: The caller's file-sizing request, resolved against this shard.
        resume: Skip a part file a previous attempt already finished.

    Returns:
        The files (or the table write) this shard produced.
    """
    if not hasattr(sink, "write_stream_shard"):
        return sink.write_partitioned(table, path, partition_by=partition_by, file_index=idx)
    return sink.write_partitioned(
        table,
        path,
        partition_by=partition_by,
        file_index=idx,
        resume=resume,
        max_rows_per_file=_shard_rows_per_file(table, layout),
    )


def _shard_rows_per_file(table: pa.Table, layout: FileLayout | None) -> int | None:
    """Resolve `layout` against the shard the worker is holding.

    `num_files` and `target_bytes_per_file` both need the data's size, which on a
    streaming distributed write exists only on the worker — the driver deliberately never
    sees these rows. Resolving here is what makes the two layouts mean the same thing
    single-node and distributed instead of being silently dropped on a cluster.
    """
    if layout is None:
        return None
    return layout.rows_per_file(table.num_rows, logical_bytes(table))


def _distributed_write_partitioned(
    result,
    path: str,
    fmt: str,
    sink_kwargs: dict[str, Any] | None,
    partition_by: list[str] | None,
    workers: int,
    *,
    layout: FileLayout | None = None,
    resume: bool = False,
) -> WriteManifest:
    """Write a breaker's already-partitioned result from the workers that hold it.

    `result` is what a stage run with ``materialize=False`` hands back: a
    `MaterializedSource` over the reducers' Arrow-IPC buckets, or a
    `FlightMaterializedSource` over buckets still resident on the fleet. Either advertises
    one `Split` per bucket, so this is the ordinary streaming distributed write with a
    scan of that intermediate as its plan — each worker reads one bucket and writes it,
    and only `WrittenFile` locators come back. The reducer count is already sized to the
    data, so each bucket is a file, and a sort's ranges stay in order across the files.

    That is the whole point: collecting a `GROUP BY`, `ORDER BY`, `JOIN`, `DISTINCT` or
    window onto the driver in full and re-sharding it from there before a write would make
    the one terminal whose output is the size of the result also the one that funnels it
    through a single process. For the row-preserving breakers (sort,
    window) that is the entire relation.

    Args:
        result: The stage's partitioned result — any source advertising per-bucket splits.
        path: Destination path or table identifier.
        fmt: Sink format name.
        sink_kwargs: Constructor arguments for the worker-side sink.
        partition_by: Hive partition columns, or None.
        workers: Worker fan-out.
        layout: The caller's file-sizing request, resolved per shard on the worker.
        resume: Skip shards whose part file already exists.

    Returns:
        The merged `WriteManifest` over every worker's written files.
    """
    from batcher.plan.logical import Scan
    from batcher.plan.schema import SchemaRef

    scan = Scan(0, SchemaRef.from_arrow(result.schema()))
    return _distributed_write_plan(
        scan,
        [result],
        path,
        fmt,
        sink_kwargs,
        partition_by,
        workers,
        layout=layout,
        resume=resume,
        max_shards=len(result.splits()),
    )


def _distributed_write_plan(
    plan: LogicalPlan,
    sources: list[Source],
    path: str,
    fmt: str,
    sink_kwargs: dict[str, Any] | None,
    partition_by: list[str] | None,
    workers: int,
    *,
    layout: FileLayout | None = None,
    resume: bool = False,
    max_shards: int | None = None,
) -> WriteManifest:
    """Streaming distributed write for a breaker-free single-source plan.

    Each worker reads its source partition (with projection + predicate pushed),
    runs the plan, and writes its output files directly to the sink — only
    `WrittenFile` manifests return to the driver, so the full result never
    materializes there and no shared filesystem is required (the input partition is
    a split-manifest the worker reads from storage, or a shipped batch list).

    Each shard becomes a file, so shards are sized by the data (`shard_bytes`) unless
    `max_shards` states the count. They are contiguous, so the files keep the source's order.
    """
    from batcher import core
    from batcher.dist.executors.map import _distributed_map
    from batcher.dist.executors.partition_io import partition_descriptors, source_pushdown
    from batcher.dist.executors.plan_analysis import _relabel_single_source
    from batcher.dist.executors.ray_runtime import (
        _ensure_ray,
        engine_config_json,
        gather_map_results,
    )

    # A plan carrying a Python UDF (`map_batches` / batch inference) cannot be shipped as JSON
    # IR — the native engine can't run a Python callable, and `MapBatches.to_ir()` raises. Such
    # a plan goes through the UDF-aware distributed map instead, with the sink bound into each
    # worker so the post-inference rows are written where they were produced. Without this a
    # billion-row embedding write collected its whole result onto the driver first.
    if core.has_map_batches(plan):
        return _distributed_map(
            plan,
            sources,
            workers,
            write_spec={
                "fmt": fmt,
                "sink_kwargs": sink_kwargs,
                "path": path,
                "partition_by": partition_by,
                "layout": layout,
                "resume": resume,
            },
        )

    _ensure_ray(workers)
    cfg_json = engine_config_json()  # driver config → shipped to workers
    map_plan, sid = _relabel_single_source(plan)
    map_ir = json.dumps(map_plan.to_ir())
    projection, predicate = source_pushdown(map_plan, 0)

    from batcher.io.sink import SINKS

    sink = SINKS.get(fmt)(**(sink_kwargs or {}))
    parts = plan_write_shards(
        lambda n, most: partition_descriptors(
            sources[sid],
            n,
            projection=projection,
            predicate=predicate,
            max_partitions=most,
            preserve_order=True,
            shard_bytes=shard_bytes(sink, layout),
        ),
        workers,
        max_shards,
        sink=sink,
        path=path,
        partition_by=partition_by,
        layout=layout,
        resume=resume,
    )
    # Recover a preempted write-shard onto a survivor; the worker recomputes its
    # partition from the durable split descriptor and rewrites its `part-{idx}` file
    # (deterministic name ⇒ idempotent overwrite, no orphaned partial output).
    shard_layout = layout or FileLayout()
    # See `_distributed_write` above: untouched submission when nothing is in the way.
    task_cpus = _write_task_cpus()
    with (
        _write_task_scheduling(task_cpus) as scheduling,
        shard_attempts(sink, path) as (policy, once),
    ):
        shard = _write_plan_shard.options(**scheduling, **(ONE_RUN if once else {}))
        results: list[list[WrittenFile]] = gather_map_results(
            lambda idx: shard.remote(
                map_ir,
                parts[idx],
                fmt,
                sink_kwargs,
                path,
                partition_by,
                idx,
                cfg_json,
                shard_layout.for_shard(idx, len(parts)),
                resume,
            ),
            len(parts),
            policy=policy,
            task_cpus=task_cpus,
        )
    return WriteManifest(tuple(f for shard_files in results for f in shard_files))


def plan_write_shards(
    partition: Callable[[int, int | None], list[dict]],
    workers: int,
    max_partitions: int | None,
    *,
    sink: Any,
    path: str,
    partition_by: list[str] | None,
    layout: FileLayout | None,
    resume: bool,
) -> list[dict]:
    """Divide a write's input into shards, the same way again when it resumes.

    Args:
        partition: Plans the shards for a worker count and a partition ceiling.
        workers: The worker count this run would use.
        max_partitions: The partition ceiling this run would use.
        sink: The sink the shards write with. Only one naming files by shard is recorded.
        path: The write's destination.
        partition_by: Hive partition columns, which place a shard's files.
        layout: The caller's file-sizing request, which numbers them.
        resume: Whether shards whose file exists are to be skipped.

    Returns:
        One partition descriptor per shard.

    Raises:
        PlanError: If this resumes a write whose shards can no longer be reproduced.
        BackendError: If the shards of a table write would discard one another's rows.
    """
    if layout is not None and layout.num_files is not None:
        # Every shard writes at least one file, so more shards than files would overshoot.
        workers, max_partitions = min(workers, layout.num_files), layout.num_files
    if not names_files_by_shard(sink):
        parts = shards_within(layout, partition(workers, max_partitions))
        _refuse_destructive_shards(sink, path, len(parts))
        return parts
    earlier = ShardRecord.load(sink, path) if resume else None
    if earlier is not None:
        workers, max_partitions = earlier.workers, earlier.max_partitions
    parts = shards_within(layout, partition(workers, max_partitions))
    inputs = [
        [s.identity() for s in p["splits"]] if "splits" in p else [b.num_rows for b in p["batches"]]
        for p in parts
    ]
    described = repr((inputs, partition_by, layout or FileLayout(), sink.suffix))
    record = ShardRecord(workers, max_partitions, hashlib.sha256(described.encode()).hexdigest())
    if earlier is None:
        record.save(sink, path)
    elif earlier != record:
        from batcher._internal.errors import PlanError

        raise PlanError(
            f"write(resume=True): the input or the file layout has changed since the write to "
            f"{path!r} began, so its finished files no longer match this run's shards and "
            "skipping them would drop or repeat rows. Write to a fresh path without resume."
        )
    return parts


def _write_plan_shard(
    map_ir: str,
    partition: dict,
    fmt: str,
    sink_kwargs: dict[str, Any] | None,
    path: str,
    partition_by: list[str] | None,
    idx: int,
    engine_config: str,
    layout: FileLayout | None = None,
    resume: bool = False,
) -> list[WrittenFile]:
    """Read this shard's partition, run the plan over it, and write its files.

    The shard **streams** wherever it can: its rows are read, mapped and encoded a chunk at
    a time, so a worker holds one chunk rather than its whole share of the result. That is
    what makes the write scale with the data instead of with the cluster. Materializing
    made per-worker memory `rows / workers`, so doubling the input on a fixed cluster
    doubled every worker's peak — the write finished only because someone had sized the
    cluster to the answer, and a job that grew OOMed a node at a time.

    Two shapes still materialize, and both need the whole shard by definition rather than
    by omission:

    * `partition_by`, which fans rows out by key. Streaming it would emit a file per
      partition *per chunk*, turning one file per key into hundreds of small ones — the
      small-files problem `_write_shards` exists to avoid, recreated inside the shard.
    * a `num_files` share above one, which cannot be cut before the rows are counted.
      `target_bytes_per_file` is estimated from the first chunk's bytes-per-row instead,
      since it asks for a size rather than a count.

    A **table** sink materializes for a third reason, and takes an entirely different exit:
    it has no files at all. See `_write_table_shard`.
    """
    nat = engine()
    from batcher.dist.executors.partition_io import (
        iter_partition_descriptor,
        read_partition_descriptor,
    )
    from batcher.io.sink import SINKS

    sink = SINKS.get(fmt)(**(sink_kwargs or {}))
    if not hasattr(sink, "write_stream_shard"):
        return _write_table_shard(sink, nat, map_ir, partition, engine_config, path, idx)
    if partition_by or (layout is not None and (layout.num_files or 1) > 1):
        batches = read_partition_descriptor(partition)
        out = nat.execute_plan(map_ir, [batches], engine_config) if batches else []
        if not out or sum(b.num_rows for b in out) == 0:
            return []
        table = pa.Table.from_batches(out)
        return sink.write_partitioned(
            table,
            path,
            partition_by=partition_by,
            file_index=idx,
            resume=resume,
            max_rows_per_file=_shard_rows_per_file(table, layout),
        )

    mapped = _map_stream(nat, map_ir, iter_partition_descriptor(partition), engine_config)
    first = next(mapped, None)
    if first is None:
        # No rows at all. The driver writes one empty file centrally for the whole write
        # (it is the only party that knows *every* shard was empty), so a shard that
        # writes its own here would leave an extra empty part beside the real ones.
        return []
    from itertools import chain

    stream = chain([first], mapped)
    cap = _stream_rows_per_file(first, layout)
    if cap is None:
        # One file per shard, named exactly as the materializing path named it, so a
        # `resume` re-run and a reader's glob both see the same layout as before.
        return [
            sink.write_stream_shard(
                stream, path, file_index=idx, schema=first.schema, resume=resume
            )
        ]
    return sink.write_stream_parts(
        stream,
        path,
        max_rows_per_file=cap,
        schema=first.schema,
        file_index=idx,
        resume=resume,
    )


def _write_table_shard(
    sink: Any,
    nat: Any,
    map_ir: str,
    partition: dict,
    engine_config: str,
    path: str,
    idx: int,
) -> list[WrittenFile]:
    """Write one shard into a **table** sink, which has no files to lay out.

    Every other exit from `_write_plan_shard` speaks the file-shard protocol: `resume`
    skips a ``part-{idx}`` already present, `max_rows_per_file` rolls one shard into
    several, and `write_stream_shard` encodes a shard without materializing it. None of
    those means anything for a database table, a collection, or a key prefix — there is no
    part file to skip, no file to roll over, and no encoder to stream into.

    So the table sinks implement the narrow ``write_partitioned(table, path, *,
    partition_by, file_index)`` and nothing else, and every distributed write to one died
    inside a Ray worker with ``TypeError: write_partitioned() got an unexpected keyword
    argument 'resume'`` — ADBC, Snowflake and MongoDB included, since long before the rest
    of the table sinks existed. It was invisible to the gate twice over: CI installs no Ray,
    and `tests/io/test_sql_distributed_write.py` calls `write_partitioned` directly, so the
    suite that exists to pin distributed-write safety exercised a method the real path could
    never reach.

    The shard is **materialized** rather than streamed, and that is a deliberate bound
    rather than an oversight. A table sink applies whatever rows it is handed as one unit —
    for a SQL sink, one transaction — and an `overwrite` re-applied per chunk would have
    each chunk discard the one before it, which is the same defect `write_partitioned`
    refuses across shards. Per-worker memory is therefore one shard's output; raise the
    shard count to lower it.

    Args:
        sink: The table sink, already constructed on this worker.
        nat: The native engine handle.
        map_ir: The breaker-free plan to run over this shard.
        partition: This shard's durable partition descriptor.
        engine_config: The serialized engine config.
        path: The destination table / collection / prefix.
        idx: This shard's index, which the sink uses to refuse a destructive mode past the
            first shard.

    Returns:
        The `WrittenFile` records this shard produced, or empty when it had no rows.
    """
    from batcher.dist.executors.partition_io import read_partition_descriptor

    batches = read_partition_descriptor(partition)
    out = nat.execute_plan(map_ir, [batches], engine_config) if batches else []
    if not out or sum(b.num_rows for b in out) == 0:
        return []
    return sink.write_partitioned(pa.Table.from_batches(out), path, file_index=idx)


def _map_stream(nat: Any, map_ir: str, batches: Any, engine_config: str) -> Any:
    """Run `map_ir` over `batches` a chunk at a time, yielding the mapped output batches.

    The plan reaching here is breaker-free (`_distributed_write_plan` only routes those),
    so running it over a prefix of the input gives exactly the rows running it over the
    whole input would have given for that prefix — which is what lets the shard be encoded
    before the rest of it has been read.

    The chunk budget is the shuffle map side's `_FOLD_CHUNK_BYTES`, deliberately and not by
    coincidence: it is the same question (how much of a partition a worker may hold while
    folding it) with the same answer, and a second constant would drift from it.
    """
    from batcher.dist.executors.partition_io.folds import _FOLD_CHUNK_BYTES

    chunk: list = []
    size = 0
    for batch in batches:
        chunk.append(batch)
        size += retained_bytes(batch)
        if size >= _FOLD_CHUNK_BYTES:
            yield from nat.execute_plan(map_ir, [chunk], engine_config)
            chunk, size = [], 0
    if chunk:
        yield from nat.execute_plan(map_ir, [chunk], engine_config)


def _stream_rows_per_file(first: pa.RecordBatch, layout: FileLayout | None) -> int | None:
    """The row cap a streaming shard rolls files over at, or None for one file per shard.

    `target_bytes_per_file` is resolved against the *first batch's* bytes-per-row rather
    than the shard's, because a streaming shard never holds its own total. Both are
    estimates of the same ratio, and a batch of 16,384 rows is a large enough sample of it
    that the resulting files land near the target.
    """
    if layout is None or layout.is_default:
        return None
    if layout.max_rows_per_file is not None:
        return layout.max_rows_per_file
    if layout.target_bytes_per_file is not None and (width := logical_bytes(first)) > 0:
        return max(1, first.num_rows * layout.target_bytes_per_file // width)
    return None
