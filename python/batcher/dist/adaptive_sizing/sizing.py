"""Learned execution-time sizing for the distributed executor — measure once, tune next run.

The distributed map/agg/shuffle path sizes several *scheduling* parameters from plan
estimates: how many partitions to split a source into, how much CPU each task reserves, how
many shuffle reducers to fan out to. Those estimates are cold on the first run and never
improve — Ray Data has no such loop at all.

This module closes that loop the way `kyber.gpu.adaptive` closes the GPU-crossover loop: a run
**measures** what it did and the next run's sizing **consumes** it. Every reader is keyed by
what the value describes: the plan's signature, the source, or the UDF. Never by operator
family, because a family's rows and times are whatever unrelated queries last ran, split over
however many workers ran them. Output cardinalities come from the `OperatorFeedback` history
Core records; a source's total rows and a UDF's busy cores have no feedback analogue and keep
a small EMA the executor folds directly.

A cold signature returns `None` from every reader, so the caller keeps today's default and a
first run is byte-for-byte unchanged.

The one absolute rule holds throughout: every parameter here is a *scheduling* knob —
partition count only shards, CPU share only packs, reducer count only rebalances buckets (all
correct under the mergeable algebra), speculation only duplicates-then-dedupes, and readahead
only prefetches. **None of them can change a result.** Reads and writes are best-effort: a
malformed bucket or a hub error yields the default, never an exception into execution.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from batcher._internal.logging import note_suppressed
from batcher.config import active_config
from batcher.metadata.hardware_scope import scoped
from batcher.metadata.smoothed import blend
from batcher.plan.feedback import oversubscribed

if TYPE_CHECKING:
    from collections.abc import Iterable

    from batcher.metadata import MetadataHub

__all__ = [
    "learned_cpu_weight_factor",
    "learned_partition_rows",
    "record_partition_rows",
    "record_task_load",
    "row_shuffle_reducer_count",
]

# Namespaces for the two directly-folded EMAs (no per-operator feedback analogue exists).
_NS_PARTITION = "dist_partition_rows"
_NS_TASK_LOAD = "dist_task_load"

# Trust a learned value only after this many measured samples — a single distributed run is
# noisy (autoscaler warmup, cold caches, one stray straggler), so a few must agree before the
# learned value displaces the plan estimate. Matches the crossover learner's conservatism.
_MIN_SAMPLES = 3
# Target per-core busy fraction the CPU-share loop aims a UDF at: at this utilization the
# reserved cores are well spent, so the weight is kept; below it the UDF is IO/GPU-bound and
# cores sit idle, so the reservation shrinks proportionally.
_CPU_TARGET_UTIL = 0.85
# The floor also bounds memory, because a node runs more tasks at once as each reserves less:
# a UDF row is planned at four times a scan row's cores (`map._MAP_COMPUTE_WEIGHT`), so a quarter
# of that packs a node no fuller than a plain scan already does.
_CPU_FACTOR_LO = 0.25
_CPU_FACTOR_HI = 1.0


def _alpha() -> float:
    """The exp-smoothing weight for a new observation (shared learning knob)."""
    return float(active_config().optimizer.learning_smoothing_alpha)


def _ema(hub: MetadataHub, namespace: str, key: str, value: float) -> None:
    """Fold one observation into a per-signature EMA bucket ``{ema, n}``. Best-effort.

    The caller scopes `namespace` to the machine class (`metadata.hardware_scope`) when the
    value is a machine measurement, and leaves it alone when it describes the data.
    """
    # NaN *and* infinity, not just NaN. Exponential smoothing is `a*value + (1-a)*prior`, so a
    # non-finite observation does not merely produce one bad reading — it propagates into the
    # stored value and from there into every later update, and the entry is poisoned for the
    # life of the store with nothing raising. `metadata.smoothed.record_smoothed_scalar` guards
    # `math.isfinite` for exactly this reason and spells the argument out; this is a second,
    # independent EMA that had only caught half of it.
    if hub is None or not math.isfinite(value) or value < 0.0:
        return
    try:
        a = _alpha()

        def fold(s: Any) -> dict[str, float]:
            s = s or {}
            prior = s.get("ema")
            ema = float(value) if prior is None else blend(float(prior), float(value), a)
            return {"ema": ema, "n": int(s.get("n", 0)) + 1}

        hub.update_keyed_param(namespace, key, fold)
    except Exception as exc:  # pragma: no cover - learning must never break a query
        note_suppressed("dist", "fold sizing ema", exc)
        return


def _read_ema(hub: MetadataHub | None, namespace: str, key: str) -> float | None:
    """The learned EMA for a signature once it clears `_MIN_SAMPLES`, else `None`."""
    if hub is None:
        return None
    try:
        s = hub.get_keyed_param(namespace, key) or {}
    except Exception as exc:  # pragma: no cover - a learned read must never break a query
        note_suppressed("dist", f"read the learned {namespace} EMA", exc)
        return None
    if int(s.get("n", 0)) < _MIN_SAMPLES or "ema" not in s:
        return None
    ema = float(s["ema"])
    # A store outlives the build that wrote it, so the write-side guard above is not enough on
    # its own. Both consumers turn this into an integer (`int(ema)`, `round(served)`), and both
    # raise `OverflowError` on an infinity — out of distributed *planning*, which is not a path
    # prepared for it. Reading a non-finite value as "never measured" costs one cold estimate.
    return ema if math.isfinite(ema) else None


# --- Partition count (map/agg source fan-out) -------------------------------------------
def record_partition_rows(hub: MetadataHub | None, source_id: str, rows: int) -> None:
    """Fold a run's measured total input rows for `source_id` into its EMA.

    Sized once per run on the driver from the concatenated partition outputs, so a source whose
    row count is not cheaply known from a footer (an in-memory / iterator / catalog source) can
    still drive `_adaptive_partition_count` on the next run instead of falling back to the blunt
    cluster-fill worker count."""
    if hub is not None and rows > 0:
        _ema(hub, _NS_PARTITION, source_id, float(rows))


def learned_partition_rows(hub: MetadataHub | None, source_id: str) -> int | None:
    """The learned total row count for `source_id`, or `None` when not yet learnable.

    Lets the partition-count heuristic use a *measured* size for a source with no cheap footer
    count, rather than defaulting to the worker fan-out."""
    ema = _read_ema(hub, _NS_PARTITION, source_id)
    return int(ema) if ema is not None and ema >= 1.0 else None


# --- Per-task CPU share (compute weight) -------------------------------------------------
# --- CPU share of a UDF's map tasks (measured busy cores) --------------------------------
def record_task_load(
    hub: MetadataHub | None, key: str | None, tasks: Iterable[tuple[dict[str, Any], float]]
) -> None:
    """Fold how much of its planned CPU share a UDF's map stage kept busy into its EMA.

    One observation a stage: the tasks' CPU over the core-seconds planned for them, so a long
    task counts for more than a short one. Measured against the *planned* share rather than
    the one reserved, and the planned share also fixes how many threads a task runs
    (`map._map_launcher`). Both therefore stay put when the learned factor shrinks the
    reservation, and the loop has no way to feed on its own output.

    Teaches nothing when the reading would not be the UDF's own: when the tasks were fighting
    over the machine (`oversubscribed`), where a low figure means too little CPU rather than
    too much, and when a task ran its rows in child processes, whose CPU it cannot see.

    Args:
        hub: The store to fold into.
        key: The pipeline's UDFs (`map._udf_key`), or `None` when they have no stable name.
        tasks: Each finished task's cost document (`task_cost.MeasuredTask`) and planned cores.
    """
    if hub is None or key is None:
        return
    cpu_ns, planned_ns, rows = 0.0, 0.0, []
    for document, cores in tasks:
        query, load = document.get("query") or {}, document.get("task") or {}
        wall = float(query.get("wall_ns") or 0)
        if load.get("child_processes"):
            return
        if wall <= 0.0 or cores <= 0.0:
            continue
        cpu_ns += float(query.get("cpu_ns") or 0)
        planned_ns += wall * cores
        rows.append({**load, "t_op_ms": wall / 1e6, "threads": max(1, round(cores))})
    if planned_ns > 0.0 and cpu_ns > 0.0 and not oversubscribed(rows):
        _ema(hub, scoped(_NS_TASK_LOAD), key, cpu_ns / planned_ns)


def learned_cpu_weight_factor(hub: MetadataHub | None, key: str | None) -> float | None:
    """The share of its planned cores a UDF's map tasks need reserving, or `None` when cold.

    ``clamp(busy / _CPU_TARGET_UTIL)`` over what `record_task_load` measured: a UDF that kept
    its planned cores at the target busy fraction keeps the whole reservation (1.0), and one
    that waits on a network or a device reserves only what it uses, never under
    `_CPU_FACTOR_LO`. Purely a packing decision: the rows a task holds, and the threads it
    runs them on, are the same.

    Keyed per UDF, never per operator family. Averaged over a family, a downloader and a
    tokenizer would each be reserved cores for the other's work."""
    busy = _read_ema(hub, scoped(_NS_TASK_LOAD), key) if key is not None else None
    if busy is None:
        return None
    return max(_CPU_FACTOR_LO, min(_CPU_FACTOR_HI, busy / _CPU_TARGET_UTIL))


# --- Aggregate reducer count (learned output cardinality) --------------------------------
def _estimated_rows(node, sources) -> float | None:
    """Kyber's estimate of `node`'s output rows, or `None` if it cannot be had.

    The cold-start half of every reducer sizing. `learned_signature_rows` only answers once
    the shape has run at least once, and the run it cannot help is the one that most needs
    it: a first execution at full scale, where guessing one reducer per worker is what makes
    the reduce spill. Kyber has already estimated this node's output cardinality from source
    statistics and its ndv sketches, and that estimate is a far better prior than the
    cluster's shape — it is at least *about* the data.

    For an aggregate the estimate is its group count (what the reduce holds); for a raw-row
    exchange — a join, sort, window, or distinct — it is the row count itself. Both callers
    want the same number for the same reason, which is why this is one function.

    Best-effort by construction, and only ever a fan-out: a wrong estimate costs a
    badly-shaped exchange, never a wrong answer.

    **It is only as good as the source's column statistics, and for some sources there are
    none.** An aggregate whose group keys have no measured `ndv` falls back in
    `StatsEstimator._estimate_aggregate` to a flat `rows x 0.1`, which is a constant rather
    than an estimate: measured cold in a fresh process over 4 M rows, it reads 400,000 whether
    the true group count is 100 or 3,147,395. That is survivable *here* only because the
    caller floors the reducer count at the worker count — a low estimate therefore lands on
    exactly the pre-existing one-reducer-per-worker behaviour and cannot make the exchange
    worse. It does mean the cold-start scaling this fallback exists for is real only for
    sources that carry statistics (a Parquet footer, a learned `__column_ndv__`), and that
    giving in-memory sources cheap key statistics would be what makes it general.

    The learned path above needs none of this: it is exact from the second run on.
    """
    if not sources:
        return None
    try:
        cardinality = active_config().optimizer.cardinality
        from batcher.kyber.cardinality import CardinalityEstimator

        est = CardinalityEstimator(list(sources), {}, cardinality)
        rows = est.estimate(node).rows
    except Exception as exc:
        note_suppressed("dist", "estimate reducer count", exc)
        return None
    if not rows or rows <= 0:
        return None
    # `unknown_rows` (1e12) is Kyber's *placeholder* for a relation nothing could size — its
    # own estimator calls it "not an estimate at all" and refuses to reason from it. A sizing
    # that took it at face value would read a source with no statistics (an iterator, a
    # connector with no catalog) as the largest table imaginable and open the maximum number
    # of near-empty streams for it, which is the low-end waste the reducer counts exist to
    # avoid. No evidence must look like no evidence.
    return None if rows >= cardinality.unknown_rows else rows


def _sizing_rows(node, sources) -> float | None:
    """How many rows the exchange below `node` carries — measured, else estimated, else None.

    The one place the two reducer sizings agree on where their number comes from: the
    measured history for this exact shape first, because it is exact from the second run on,
    and Kyber's estimate only when there is none. Both were written out twice before, and the
    two copies are what a divergence would hide — a sizing that consults history in one
    exchange and not another is invisible until a cluster is under it.

    Every failure lands on None, which every caller reads as "keep the fan-out you had". That
    is the module's standing contract made mechanical rather than incidental: a scheduling
    knob must never raise into execution, and the estimate path reaches the optimizer, the
    metadata hub, and the config to produce its answer.

    Args:
        node: The plan node whose output volume is being sized.
        sources: The sources `node` reads, for the cold-start estimate. Must be narrowed to
            match the node's own source ids — a relabeled map plan reads source 0.

    Returns:
        A positive row count, or None when neither history nor an estimate can supply one.
    """
    rows = None
    try:
        from batcher.core.runtime import default_hub
        from batcher.kyber.learned_tuning import learned_signature_rows
        from batcher.kyber.signature import plan_signature

        rows = learned_signature_rows(default_hub(), plan_signature(node))
    except Exception as exc:  # learning is best-effort; a miss keeps the default fan-out
        note_suppressed("dist", "read learned reducer count", exc)
    if rows is None or rows <= 0:
        try:
            rows = _estimated_rows(node, sources)
        except Exception as exc:  # the estimator guards itself too
            note_suppressed("dist", "estimate reducer count", exc)
            rows = None
    return rows if rows is not None and rows > 0 else None


#: Groups a reducer must expect before *another* reducer is worth creating.
#:
#: `aggregate_reducer_count` floors its count at the worker count so no worker sits out the
#: reduce, which is right whenever there is work to hand each of them and wrong when there is
#: not. A bucket is one Flight stream out of every mapper, so `w` reducers over `w` mappers is
#: `w^2` streams; when the partial state does not divide into that many meaningful pieces the
#: exchange is paying a quadratic coordination cost to move a few kilobytes per stream.
#:
#: Measured on the project cluster (4 x 96-core workers, 64M rows, warm, median of 7, every
#: case correctness-checked by row count) — current behaviour against the count this bound
#: produces:
#:
#: | groups | workers | floored at `workers` | bounded | speedup |
#: |---|---|---|---|---|
#: | 64 | 64 | 302 ms | 89 ms (1 reducer) | 3.40x |
#: | 200,000 | 8 | 461 ms | 416 ms (4) | 1.11x |
#: | 200,000 | 16 | 442 ms | 389 ms (4) | 1.14x |
#: | 200,000 | 64 | 348 ms | 244 ms (4) | 1.42x |
#: | 1,000,000 | 64 | 880 ms | 435 ms (20) | 2.02x |
#:
#: 50,000 is where those optima sit and it is deliberately a round number, because the curve
#: is broad — at a million groups on 64 workers, 8 reducers and 20 both measured 435-440 ms
#: against 880 ms floored. It is a bound on the *floor* only, so the high-cardinality rule
#: (`ceil(rows / target_rows_per_task)`) still sets the count whenever it asks for more, and
#: the case the floor was added for is untouched: 5M groups on 8 workers wants
#: `min(8, 5e6 // 50,000) = 8`, exactly as before.
_MIN_GROUPS_PER_REDUCER = 50_000


def _busy_floor(floor: int, rows: float) -> int:
    """`floor`, lowered to the reducers this many groups can actually keep busy.

    The floor exists so no worker sits out the reduce; this bounds it by whether there is
    anything for the extra workers to do. Never returns less than 1, so an aggregate with
    almost no groups still has a reducer.

    Args:
        floor: The caller's floor — the worker count, at the real call site.
        rows: The learned or estimated group count.

    Returns:
        The effective floor, at least 1 and never above `floor`.
    """
    # `int(rows) // _MIN` is already <= `int(rows)`, so this subsumes the `min(floor, rows)`
    # cap this replaced — a 4-group aggregate reaches 1 rather than 4.
    return max(1, min(floor, int(rows) // _MIN_GROUPS_PER_REDUCER))


def aggregate_reducer_count(agg, base_reducers: int, floor: int = 1, sources=None) -> int:
    """Reducer count for a keyed aggregate, sized by its LEARNED output cardinality.

    An aggregate's reduce shuffles PARTIAL-aggregated state, whose size is the group count —
    not the (far larger) scanned input. `base_reducers` (the generic one-per-worker fan-out)
    is therefore the wrong number in *both* directions, and the group count is what fixes it.

    Too many, at the low end: a 60M-row to 4-group aggregate does not need one reducer per
    worker each fetching from every mapper (a near-empty all-to-all), it needs one. Reaching
    that answer at the real call site is `_busy_floor`'s job, not the group count's — see
    below.

    Too few, at the high end, which is the one that breaks scaling. One reducer per worker
    fixes the reduce fan-out to the *cluster*, so each reducer's group table grows with the
    data: double the rows on the same cluster and every reducer's hash table doubles, until
    it stops fitting and the reduce spills. Wall time then grows faster than the input, which
    is exactly the superlinearity the mergeable algebra exists to avoid — the algebra allows
    any number of partial states to be merged independently, and pinning that number to the
    node count throws the property away. Sizing to `target_rows_per_task` groups per reducer
    instead keeps each reducer's state bounded at any scale; Ray queues the surplus tasks
    across the same workers, so more reducers cost scheduling, not memory.

    The count is capped by `distributed.max_shuffle_partitions`, because an exchange opens
    `mappers x reducers` streams and that product, not the reducer count, is what a very
    large cluster cannot afford.

    `floor` is the count below which trimming stops paying — the worker count, because a
    bucket is reduced by exactly ONE worker, so fewer buckets than workers leaves the rest
    idle for the whole reduce phase. The group count alone cannot see that: 5 M groups
    against a 4 M-row target asks for 2 reducers, which on an 8-worker cluster sat six
    workers out and made the reduce *slower* the more workers were added — measured on a
    9-node cluster at 0.65 s (2 workers), 1.05 s (4) and 4.47 s (8), against a map barrier
    that scaled normally over the same runs.

    That floor is itself bounded by `_busy_floor`, because "no worker sits idle" is only
    worth buying when there is work to hand each of them. Capping it at `rows` — which is
    what this did first — does not do that: a 64-group aggregate on a 64-worker cluster reads
    as `min(64, 64)` and gets one Flight stream per mapper per reducer to move a handful of
    rows, which is the near-empty all-to-all the paragraph above says it avoids. It measured
    302 ms against 89 ms for the single reducer the doc promised, on the project cluster. The
    high-cardinality rule is unaffected: it enters the same `max`, so it still sets the count
    whenever it asks for more than the floor does.

    A cold signature falls back to Kyber's *estimated* group count
    (`_estimated_rows`) so a first run at scale is still sized by cardinality rather
    than by the cluster's shape; only when there is no estimate either does it keep
    `base_reducers`. The mergeable algebra makes any reducer count result-identical, so this
    only shapes the exchange.
    """
    rows = _sizing_rows(agg, sources)
    if rows is None:
        return base_reducers
    target = max(1, active_config().optimizer.target_rows_per_task)
    # `rows` is a learned EMA and therefore a float; the floor is capped by it, so it must be
    # truncated to an int or the whole count becomes a float and `partition_batches` — whose
    # `num_partitions` is a Rust `usize` — raises at the FFI boundary on the worker.
    want = max(1, math.ceil(rows / target), _busy_floor(floor, rows))
    return _capped(want, floor)


def record_aggregate_cardinality(agg, output_rows: int) -> None:
    """Record a distributed aggregate's measured output rows so the next run sizes its shuffle
    reducers to the real group count — reconnecting the "Core measures → Kyber decides" loop the
    distributed aggregate path (unmetered `execute_plan`) otherwise leaves cold. Best-effort;
    keyed by the agg's own signature so `aggregate_reducer_count` reads back what was written,
    and so Kyber's next estimate for this aggregate is LEARNED, not a cold input-row fallback."""
    try:
        from batcher.core.runtime import default_hub
        from batcher.kyber import record_execution

        record_execution(default_hub(), agg, output_rows)
    except Exception as exc:  # pragma: no cover - learning must never break a query
        note_suppressed("dist", "record aggregate cardinality", exc)
        return


def _capped(want: int, workers: int) -> int:
    """`want` lined up with the fleet where that fits under `distributed.max_shuffle_partitions`."""
    from batcher.dist.executors.ray_runtime import colocated_buckets

    cap = active_config().distributed.max_shuffle_partitions
    lined_up = colocated_buckets(want, workers)
    if cap <= 0 or lined_up <= cap:
        return lined_up
    return min(want, cap)


def _estimated_width(node, sources) -> float:
    """Kyber's bytes for one row of `node`'s output, or 0 when it cannot be had."""
    if not sources:
        return 0.0
    try:
        from batcher.kyber.cardinality import CardinalityEstimator

        opt = active_config().optimizer
        est = CardinalityEstimator(list(sources), {}, opt.cardinality)
        return float(est.row_width(node, opt.row_bytes))
    except Exception as exc:  # sizing must never break a query
        note_suppressed("dist", "estimate a shuffled row's width", exc)
        return 0.0


def row_shuffle_reducer_count(
    map_plan, base_reducers: int, sources=None, source_id: int = 0, workers: int = 1
) -> int:
    """Reducer count for an exchange that shuffles **raw rows** — join, sort, window, distinct.

    `aggregate_reducer_count` sizes the one exchange whose shuffled volume is *smaller* than
    its input: an aggregate exchanges partial state, so its reduce is sized by the group
    count. Every other shuffle exchanges the rows themselves, and until now every one of them
    took `shuffle_partitions(workers)`, which is exactly one bucket per worker.

    One bucket per worker is the wrong shape at scale for a reason that has nothing to do
    with parallelism. A bucket is the unit a reducer holds at once: a join builds its hash
    table from one, a sort sorts one, a window materializes one partition-run of one. Fixing
    the bucket count to the *cluster* makes that working set grow with the data — double the
    rows on the same cluster and every reducer's working set doubles, until it stops fitting
    and the operator spills. Wall time then grows faster than the input, which is the
    superlinearity the mergeable algebra exists to remove; pinning the bucket count to the
    node count is how it gets put back. The first run at full scale is both the one that
    suffers most and the one a learned count cannot help, so this reads Kyber's estimate
    when no history exists.

    **This may only raise the count, never lower it.** Below `base_reducers` a bucket-per-
    worker floor is already in force for a reason (fewer buckets than workers idles workers
    for the whole reduce phase), and unlike an aggregate a raw-row shuffle has no
    low-cardinality case where trimming is right — every input row lands in some bucket. The
    surplus buckets cost scheduling, not memory: Ray queues them across the same workers.

    **Rows are half of the volume.** The row target assumes a narrow row, so 30M rows carrying
    a 768-dim embedding came out at one bucket per worker, over 10 GB each on eight. The bytes
    are divided by `optimizer.target_bytes_per_task` as well and the larger count wins, which is
    what Kyber's own parallelism does.

    The count is capped by `distributed.max_shuffle_partitions`, because an exchange opens
    `mappers x reducers` streams and that product is what a very large cluster cannot afford.

    Args:
        map_plan: The map-side plan whose output is exchanged. Its estimated or measured
            row count is the volume being divided. It has been relabeled to read source 0.
        base_reducers: The generic fan-out (`shuffle_partitions`), used as the floor.
        sources: The query's bound sources, for Kyber's cold-start estimate.
        source_id: Which of them `map_plan` originally read. The narrowing happens **here**
            rather than at the call site so an out-of-range id costs the estimate and not the
            query — every caller relabels its plan, and every one of them had to remember to
            pass `[sources[its own id]]` or silently size the exchange from whichever table
            happened to be source 0.
        workers: How many workers reduce a **hash** exchange, to line its buckets up with the
            exchanges around it (`colocated_buckets`). Left at 1 by a range exchange, whose
            buckets are key ranges and match nothing else's.

    Returns:
        The reducer count, at least `base_reducers`. Any count is result-identical under the
        mergeable algebra, so this only shapes the exchange.
    """
    try:
        narrowed = None if sources is None else [sources[source_id]]
    except (IndexError, TypeError) as exc:
        note_suppressed("dist", "narrow the sources for a shuffle estimate", exc)
        narrowed = None
    rows = _sizing_rows(map_plan, narrowed)
    if rows is None:
        return base_reducers
    opt = active_config().optimizer
    by_rows = math.ceil(rows / max(1, opt.target_rows_per_task))
    volume = rows * _estimated_width(map_plan, narrowed)
    by_bytes = math.ceil(volume / max(1, opt.target_bytes_per_task))
    return _capped(max(base_reducers, by_rows, by_bytes), workers)
