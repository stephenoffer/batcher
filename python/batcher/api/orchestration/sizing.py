"""What the conductor needs to know about a plan's size before it runs it.

Every function here answers from metadata alone — declared row counts, schema widths,
Kyber's per-breaker fan-out — so the answers are available *before* any I/O, early enough
to pick the streaming or out-of-core path instead of discovering the size by OOMing.

Unknowns are deliberately not optimistic: a source that cannot declare its size makes the
whole byte estimate unknown rather than partial, because understating is the direction
that runs a machine out of memory.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import pyarrow as pa

from batcher._internal.errors import BackendError, MissingDependencyError
from batcher._internal.hardware import available_cpu_count
from batcher._internal.logging import note_suppressed
from batcher._internal.registry import MISSING, IdentityMemo, KeyedMemo
from batcher.metadata.hardware_scope import planning_for
from batcher.plan.types import empty_table

if TYPE_CHECKING:
    from collections.abc import Collection, Iterator

    from batcher._internal.hardware import HardwareProfile
    from batcher.io.source import Source
    from batcher.plan.logical import LogicalPlan
    from batcher.plan.physical import PhysicalPlan

__all__ = [
    "DEFAULT_PARTITIONS",
    "carried_columns",
    "declared_row_count",
    "distributed_hardware",
    "empty_result_table",
    "partitions_from_physical",
    "projected_input_bytes",
    "proven_empty_table",
    "resident_input_bytes",
    "run_scope",
]

# When the user leaves a knob unset, fill it from the same analyses Kyber and Carbonite
# already produce rather than a blind constant. This fallback is the historical default,
# used only when nothing about the data size is known.
DEFAULT_PARTITIONS = 16
_MIN_PARTITIONS = 4
_MAX_PARTITIONS = 4096


def _clamp_partitions(n: int) -> int:
    return max(_MIN_PARTITIONS, min(_MAX_PARTITIONS, n))


@contextlib.contextmanager
def run_scope(
    distributed: bool, num_workers: int | None = None
) -> Iterator[HardwareProfile | None]:
    """The machine a run plans for, with everything it learns or reads keyed to that machine.

    Wrap every span that plans a run, routes it or records its outcome. A distributed run is
    the workers' from its first query on, so this attaches to Ray before it looks at them.

    Args:
        distributed: Whether the cluster runs it. A single-node run is this process's own, and
            this does nothing.
        num_workers: The run's fan-out, or `None` for the default.

    Yields:
        The binding worker's profile, or `None` for this machine.
    """
    if not distributed:
        yield None
        return
    hardware = distributed_hardware(attach_with=num_workers or available_cpu_count())
    with planning_for(getattr(hardware, "fingerprint", "") or ""):
        yield hardware


def distributed_hardware(*, attach_with: int | None = None):
    """The cluster's `HardwareProfile` for planning, or `None` if the topology is unreadable.

    Isolated so the `dist` import stays lazy — a single-node run never touches Ray — and so
    a topology read that fails (Ray down, no worker nodes) degrades to `None`, leaving the
    optimizer to plan against the local machine rather than a fabricated cluster.

    Args:
        attach_with: The fan-out of a run about to execute on the cluster, which attaches to
            Ray first. The topology is unreadable until then, so without it the first
            distributed query of every process was planned for the driver's machine, and read
            the driver's history. `None` reports on Ray as it stands and never starts it.

    Returns:
        The cluster profile, or `None`.

    Raises:
        BackendError: When the cluster the user named cannot be reached, or cannot run this
            build. The run cannot go on without it, and going on tried the connection again at
            every later step, each waiting out its own timeout.
    """
    try:
        from batcher.dist.executors.ray_runtime.scaling import cluster_hardware_profile

        if attach_with is not None:
            from batcher.dist.executors.ray_runtime import _ensure_ray

            _ensure_ray(attach_with)
        return cluster_hardware_profile()
    except MissingDependencyError:  # no Ray: the step that needs it says so
        return None
    except BackendError:
        raise
    except Exception:  # pragma: no cover - Ray optional / topology unreadable
        return None


def partitions_from_physical(opt: PhysicalPlan) -> int | None:
    """Spill partition count implied by the optimized plan, or `None` if unsized.

    Reuses the per-breaker ``n_max_parallelism`` Kyber already computed (input rows /
    `target_rows_per_task`) — the same data-sized fan-out the distributed path uses — so
    out-of-core spilling shards by data volume instead of a blind constant.

    Floored at the machine's usable core count, because data volume alone answers only half
    the question. Kyber sizes this purely from rows, which is right for the distributed path
    where `clamp_workers` refits it to the cluster afterwards, but nothing refits it here. A
    40M-row aggregate at the default 4M rows/task is 10 partitions whether the box has 4
    cores or 128, and a spilled merge cannot use more cores than it has partitions.

    Args:
        opt: The optimized physical plan.

    Returns:
        A clamped partition count, or `None` when no breaker carries a fan-out.
    """
    widths = [op.bounds.n_max_parallelism for op in opt.ops if op.bounds.n_max_parallelism > 0]
    if not widths:
        return None
    return _clamp_partitions(max(max(widths), available_cpu_count()))


def projected_input_bytes(
    sources: list[Source],
    projections: dict[int, list[str]],
    scanned: Collection[int] | None = None,
) -> int:
    """Bytes the sources would occupy if resolved whole, from metadata alone.

    The in-memory path materializes every source before the engine starts, so this is the
    resident cost of *reading*, independent of what the query then computes. It is a row
    count times the projected schema's per-row width: no I/O, no scan.

    `scanned` names the source indices the plan actually reads, and must be passed whenever
    the plan is a *sub*-plan of the query the source list belongs to — an adaptive stage.
    `resolve_sources` skips the rest, so counting them here would size the read against
    tables it will not open. `None` counts every source, which is right when the plan is
    the whole query.

    **An estimated row count counts here, and an exact one is not required.** That is the
    difference between this and `declared_row_count`, whose caller asks "did this read see
    the source whole?" — a question an estimate genuinely cannot answer, so it insists on
    exactness. This caller asks "will reading this fit in memory?", where the two failure
    modes are not symmetric: over-estimating routes a query out of core and costs latency,
    while having no estimate at all leaves it on the in-memory path and costs the process.

    Demanding exactness here made the guard depend on file format rather than on data size.
    Parquet carries a row count in its footer and was protected; CSV and JSON do not, so the
    identical query over the identical rows read `0` and ran unbounded — measured on a 64 MiB
    envelope, the Parquet copy routed to the out-of-core executor and the CSV copy did not.
    A source's own estimate (`statistics().row_count`, from a sampled scan) is the number it
    already computed for the optimizer; refusing it bought nothing.

    Args:
        sources: The plan's bound sources.
        projections: Pushed column projections, keyed by source index.
        scanned: The source indices the plan reads, or `None` to count them all.

    **A source that cannot be sized contributes nothing, and the rest still count.** The
    figure is then a lower bound, which every caller compares against a budget to choose the
    protective path (spill, stream, refuse): a lower bound already over the budget decides it,
    and one under it decides nothing, exactly as `0` did. Returning `0` whenever any source was
    unknown hid a known 1 GiB input that alone exceeded the envelope, as soon as a second,
    unsized input joined it (the audit's M3).

    Returns:
        The bytes of the sources that could be sized: the total when every one could, a lower
        bound otherwise, and `0` when none could.
    """
    from batcher.plan.types import projected_row_bytes

    total = 0.0
    for i, src in enumerate(sources):
        if scanned is not None and i not in scanned:
            continue
        rows = declared_row_count(src)
        if rows is None:
            rows = _estimated_row_count(src)
        if rows is None or rows < 0:
            continue  # unsized: no bytes from it, and none taken from the rest
        try:
            width = projected_row_bytes(src.schema(), projections.get(i))
        except Exception:  # a source that cannot describe itself
            continue
        total += rows * width
    return int(total)


def resident_input_bytes(
    sources: list[Source],
    projections: dict[int, list[str]],
    scanned: Collection[int] | None = None,
) -> int:
    """The share of `projected_input_bytes` this process already held, under a sensed envelope.

    A `resident` source (an in-memory table) is resolved by handing its batches over without
    a copy, so reading it allocates nothing: its bytes were spent when it was built, and they
    stay held whichever path the query takes -- the out-of-core path spills partitioned
    *copies* while the original stays referenced by its owner. An envelope **sensed** from
    live free RAM (`memory.max_memory_bytes_sensed`) was measured with those bytes already
    held, so charging them against it again counts them twice, for memory spilling cannot
    release. TPC-DS sf10 with its tables preloaded is that shape: under a 2 GiB envelope q47
    counted its resident `store_sales` as new input, went out of core, wrote 3.7 GiB of spill
    and ran 7.1 s against 0.9 s in memory.

    An envelope the caller *set* is different: it caps the process, held tables included, so
    nothing is subtracted from it and this returns `0`.

    Args:
        sources: The plan's bound sources.
        projections: Pushed column projections, keyed by source index.
        scanned: The source indices the plan reads, or `None` to count them all.

    Returns:
        The projected bytes of the scanned resident sources under a sensed envelope; `0`
        under a configured one, when there are none, or when they cannot be sized.
    """
    from batcher.config import active_config

    if not active_config().memory.max_memory_bytes_sensed:
        return 0
    held = [i for i, src in enumerate(sources) if getattr(src, "resident", False)]
    if scanned is not None:
        held = [i for i in held if i in scanned]
    return projected_input_bytes(sources, projections, held) if held else 0


def _estimated_row_count(src: Source) -> int | None:
    """A source's *estimated* row count from its own statistics, or `None`.

    The number a format without a footer still knows — a CSV reader samples to estimate it
    for the optimizer, so it costs nothing extra here. Best-effort by construction: a source
    that cannot describe itself returns `None` and the caller falls back to its other
    signals, exactly as before.

    Args:
        src: The source to ask.

    Returns:
        The estimated rows, or `None`.
    """
    try:
        stats = src.statistics()
    except Exception:  # a source with no statistics at all
        return None
    rows = getattr(stats, "row_count", None) if stats is not None else None
    if rows is None or rows < 0:
        return None
    return int(rows)


def declared_row_count(src: Source) -> int | None:
    """The exact row count a source declares without a scan, or `None` if it cannot.

    Used to decide whether a read saw the source *whole*, so its distinct count may be
    learned. A source with no `row_count`, or one that raises, is unknown — the safe side,
    since an unverifiable "did I see everything?" must answer no.

    Args:
        src: The source to ask.

    Returns:
        The declared row count, or `None`.
    """
    from batcher.plan.source_stats import declared

    rows = declared(src, "row_count")
    return None if rows is None else int(rows)


def proven_empty_table(logical_opt: LogicalPlan, plan: LogicalPlan) -> pa.Table | None:
    """A typed, zero-row result when the optimizer proved the plan yields no rows.

    Kyber signals that proof by rewriting the root to a `Limit(input, 0)` — the only way the
    plan algebra can say "provably empty". The result is then fully determined by the output
    schema, so no source is read and the engine never runs.

    Args:
        logical_opt: The optimized logical plan.
        plan: The pre-optimization plan, whose schema types the empty result.

    Returns:
        A zero-row table, or `None` to execute normally.
    """
    from batcher.plan.logical import is_empty_relation

    if not is_empty_relation(logical_opt):
        return None
    return empty_result_table(plan)


def empty_result_table(plan: LogicalPlan) -> pa.Table | None:
    """A zero-row table typed by `plan`'s static schema, carrying source metadata it keeps.

    `available_schema` holds names and types only, so an empty result built from it alone
    dropped the Arrow field and schema metadata that the same query returns as soon as one
    row survives: ``limit(1)`` kept it and ``limit(0)`` did not. This restores what the
    engine carries on the shapes where that is knowable from the plan: through nodes that
    only remove or reorder rows (`Filter`, `Limit`, `Sort`) the output is the scan's own
    schema, metadata included; through one `Project`, a bare column reference keeps its
    field's metadata and the schema-level metadata is dropped, as the engine does. Any other
    shape keeps the static schema, which claims no metadata it cannot vouch for.

    Args:
        plan: The plan whose provably empty result is wanted.

    Returns:
        The typed zero-row table, or `None` when the schema is not statically known.
    """
    from batcher.plan.expr_ir import Col
    from batcher.plan.logical import Filter, Limit, Project, Scan, Sort

    def below_row_only(node: LogicalPlan) -> LogicalPlan:
        while isinstance(node, Filter | Limit | Sort):
            node = node.input
        return node

    inferred = plan.available_schema()
    if inferred is None:
        return None
    schema = inferred.arrow
    node = below_row_only(plan)
    project = node if isinstance(node, Project) else None
    if project is not None:
        node = below_row_only(project.input)
    if not isinstance(node, Scan):
        return empty_table(schema)
    source = node.schema.arrow
    if project is None:
        if node.available_columns() != schema.names:
            return empty_table(schema)
        fields = [f.with_type(t) for f, t in zip(source, schema.types, strict=True)]
        return empty_table(pa.schema(fields, metadata=source.metadata))
    origin = {p.alias: p.expr.name for p in project.items if type(p.expr) is Col}
    fields = [
        f.with_metadata(source.field(origin[f.name]).metadata)
        if f.name in origin and origin[f.name] in source.names
        else f
        for f in schema
    ]
    return empty_table(pa.schema(fields))


#: A re-issued query hands back the *same* plan object, and this analysis walks every node's
#: schema and reruns Kyber's projection analysis: ~0.5 ms of a TPC-H q8 `collect()` whose whole
#: control plane is a few milliseconds, recomputed for an immutable plan.
_CARRIED_MEMO: IdentityMemo[frozenset[str] | None] = IdentityMemo(256)


#: The same answers by plan *content*: a query built afresh for every run (any DataFrame
#: pipeline, and the plan a `Session.sql` misses its parse cache on) is a new object each time,
#: so the identity memo above never hits for it. See `plan.logical.content_memo_key` for why
#: the content key is a sound key for an answer read off the plan's structure and schemas.
_CARRIED_BY_CONTENT: KeyedMemo[frozenset[str] | None] = KeyedMemo(256)


def carried_columns(plan) -> frozenset[str] | None:
    """Column names that can actually flow through `plan`, memoized per plan and by content.

    See `_carried_columns` for what they are. A plan is immutable, so its answer cannot change.
    """
    if (hit := _CARRIED_MEMO.get(plan)) is not MISSING:
        return hit
    from batcher.plan.logical import content_memo_key

    key = content_memo_key(plan)
    if key is not None and (hit := _CARRIED_BY_CONTENT.get(key)) is not MISSING:
        return _CARRIED_MEMO.put(plan, hit)
    value = _carried_columns(plan)
    if key is not None:
        _CARRIED_BY_CONTENT.put(key, value)
    return _CARRIED_MEMO.put(plan, value)


def _carried_columns(plan) -> frozenset[str] | None:
    """Column names that can actually flow through `plan`, or `None` when that is unknowable.

    Two kinds of column can reach a morsel, and the union of them is the answer:

    * what a **scan supplies** — Kyber's `required_columns_per_source`, which is the
      projection analysis the reader's own is derived from;
    * what a node **introduces** — a name in some node's schema that no source schema
      carries, which is a derived column (a decoded image tensor, an aggregate's output).
      These are exactly the ones the width policy exists for, so they stay charged whatever
      the sources look like.

    **Answered from the plan as given, not from the optimized one**, and that is deliberate
    twice over. Optimization only ever *removes* columns from a scan, so the unoptimized
    analysis can only over-count — and over-counting charges a morsel for a column that will
    not flow, which is the safe direction for a memory bound. Optimizing here to sharpen it
    also runs the optimizer a second time before the conductor's own call, and
    `kyber.plan_cache`'s warmup counts executions: doing so made the memo take four runs to
    settle where it takes two (`test_the_memo_stops_missing_once_there_is_nothing_left_to_learn`).
    A sizing hint must not move the learning loop.

    Answered after **projection pruning** (`rewrite_projection`), though, which is not the
    optimizer: it is one pure plan-to-plan pass with no statistics, no plan cache and nothing
    learned, so the warmup argument above does not reach it. The analysis needs it because it
    reads each node's *declared* output, and before pruning a SQL comma join declares every
    column of every table in its `FROM`. TPC-DS q5's shared subplan was charged 187 columns
    and 1,312 bytes a row for a query that moves eight, so its morsel was cut to 799 rows
    where 16,384 fit, and the stage ran in 89 ms against 17 ms for the same plan sized right.

    `None` on any failure, which restores the previous behaviour of charging every column:
    this decides what a query *costs*, never what it returns, so a miss must be a cost.
    """
    try:
        from batcher import kyber
        from batcher.kyber.rules.projections import rewrite_projection
        from batcher.plan.visitor import walk

        plan = rewrite_projection(plan)
        supplied: set[str] = set()
        for names in kyber.required_columns_per_source(plan).values():
            supplied.update(names)
        source_names: set[str] = set()
        node_names: set[str] = set()
        for node in walk(plan):
            schema = getattr(node, "available_schema", None)
            resolved = schema() if callable(schema) else None
            arrow = getattr(resolved, "arrow", None)
            if arrow is None:
                continue
            (source_names if type(node).__name__ == "Scan" else node_names).update(arrow.names)
        return frozenset(supplied | (node_names - source_names))
    except Exception as exc:  # a sizing hint must never fail a query
        note_suppressed("carbonite", "derive carried columns", exc)
        return None
