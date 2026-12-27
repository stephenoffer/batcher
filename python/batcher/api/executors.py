"""Execution strategies and their registry (the conductor's wiring).

`core.base` defines the neutral `Executor` Protocol + `ExecutionContext`; this
module supplies the concrete strategies and the registry that selects between
them. It lives in `api` — not `core` — because the strategies cross subsystem
boundaries the independence contract forbids Core from crossing: the native path
orchestrates Kyber + Carbonite, and the distributed path lives in `dist`. The
conductor is the one layer allowed to import all of them.

Selection (`select`) encodes exactly the dispatch that previously lived as an
if/elif/else in `terminal._collect`: distributed when requested, else the UDF
orchestrator when the plan contains `map_batches`, else the single-node native
engine. New tiers (morsel/JIT/LLVM/GPU) register here instead of growing that
chain.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pyarrow as pa

from batcher._internal.hardware import available_cpu_count
from batcher._internal.logging import note_suppressed
from batcher._internal.registry import Registry
from batcher.api._join_helpers import _empty_result_schema
from batcher.api.orchestration import run_relational
from batcher.api.orchestration.sizing import run_scope
from batcher.api.terminal._metadata import collect_source_metadata
from batcher.core import ExecutionContext, Executor
from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan

if TYPE_CHECKING:
    from batcher.carbonite.cache_shared import SharedResultCache

__all__ = ["DistributedExecutor", "LocalNativeExecutor", "UdfExecutor", "select"]


class DistributedExecutor:
    """Run a plan across Ray workers (the `distributed=True` path).

    Same contract loop as single-node (via `run_relational`): Kyber optimizes,
    Carbonite turns the per-operator bounds into a scheduling envelope, Core
    executes across workers, and metadata is recorded back. The opaque
    `map_batches` pipeline is the one shape Kyber can't size relationally, so it
    gets a GPU-aware envelope built straight from the plan instead.
    """

    def execute(self, plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext) -> pa.Table:
        from batcher.core.udf import has_map_batches

        if has_map_batches(plan):
            with run_scope(True, ctx.num_workers):
                return _run_udf(plan, sources, ctx)

        # Relational distributed result — deterministic and identical to single-node,
        # so it shares the same result cache (`Dataset.cache()`). A repeated subplan is run
        # once, as on the single-node path (`LocalNativeExecutor`), and here that is also what
        # keeps both appearances of a float reduction bit-identical (`api.subplan_reuse`).
        def run() -> pa.Table:
            from batcher.api.subplan_reuse import reuse_common_subplans

            run_plan, run_sources = reuse_common_subplans(plan, sources, ctx, distributed=True)
            return run_relational(run_plan, run_sources, ctx, distributed=True)[0]

        with run_scope(True, ctx.num_workers):
            return _cached_or_run(plan, sources, ctx, run)


def _run_udf(plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext) -> pa.Table:
    """Run a `map_batches` pipeline across the cluster and record what it measured."""
    from batcher import dist
    from batcher.api.dataset._udf.cluster import (
        require_placeable_accelerators,
        unpicklable_udf_error,
    )

    # A device request no node can meet would wait forever; refuse it up front.
    require_placeable_accelerators(plan)
    # map/inference pipeline: Kyber doesn't size it relationally, so build a
    # GPU-aware envelope straight from the plan's `map_batches` resource tags,
    # adapted by any GPU utilization measured on a previous run.
    envelope = _map_scheduling_envelope(plan, ctx.num_workers, ctx.hub)
    documents: list[dict] | None = None if ctx.profile is None else []
    try:
        table = dist.execute_distributed(
            plan,
            sources,
            ctx.num_workers,
            transport=ctx.transport,
            envelope=envelope,
            hub=ctx.hub,
            metrics_out=documents,
        )
    except TypeError as exc:
        clearer = unpicklable_udf_error(plan, exc)
        if clearer is None:
            raise
        raise clearer from None
    if ctx.profile is not None:
        for document in documents or ():
            ctx.profile.record_usage(document.get("query"))
    collect_source_metadata(ctx.hub, sources, plan)
    record_udf_cardinality(ctx.hub, plan, table.num_rows)
    return table


class UdfExecutor:
    """Orchestrate a pipeline containing `map_batches` (Python/ML UDFs).

    `map_batches` is opaque to Kyber, so the pipeline runs as authored; but the
    scanned inputs still feed the metadata loop, so the *relational* queries that
    follow get sketch-driven cardinality from data this pipeline touched.

    All three subsystems are reached from here, and which part of each is what the
    conductor contract in `.claude/rules/architecture.md` asks for:

    * **Kyber** prunes each source's columns (`required_columns_per_source`). The full
      optimizer is not run and cannot be: `kyber.optimize` raises `NotImplementedError` on
      a plan holding a `MapBatches`, because that node has no engine IR to lower.
    * **Carbonite** admits the query and judges the input against the memory envelope,
      through the two entry points that need no `PhysicalPlan` (`admit`,
      `input_exceeds_budget`). `validate` is not among them: it takes a physical plan,
      which this shape does not have for the same reason.
    * **Core** executes and measures every stage.
    """

    def execute(self, plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext) -> pa.Table:
        from batcher import carbonite, core, kyber
        from batcher.api.orchestration.run import narrowed_to_grant
        from batcher.api.orchestration.sizing import projected_input_bytes
        from batcher.plan.visitor import scanned_source_ids

        # Kyber decides which columns each source must supply; Core executes with them. A UDF
        # that declared `input_columns` prunes the scan to those (plus what the plan above
        # needs); an undeclared one still reads everything, because the `fn` is a black box.
        # Hand the profiling sink down when this run is being measured, so an ML pipeline
        # gets a per-stage `stats()` tree instead of the "no per-operator metrics" refusal.
        recorder = getattr(ctx.profile, "stage_recorder", None) if ctx.profile else None
        projections = kyber.required_columns_per_source(plan)

        # Carbonite, on the one path that used to skip it entirely. This pipeline
        # materializes every stage's output in the driver (`execute_with_udfs` returns a
        # list), so it is the shape whose memory is *least* bounded, and it was the one
        # running with no admission at all: an audit measured `ResourceManager.validate`
        # called once for a relational collect and zero times for this one.
        rm = carbonite.ResourceManager(hub=ctx.hub)
        input_bytes = projected_input_bytes(sources, projections, scanned_source_ids(plan))
        # Judged on *every* run, not only a profiled one. Gating the reading on
        # `ctx.profile` put the protection behind the observer: a query explained with
        # `analyze=True` was checked against the envelope and the same query collected
        # normally was not, which is the half of "Carbonite protects" that matters least.
        over_budget = rm.input_exceeds_budget(input_bytes)
        _record_udf_admission(ctx, input_bytes, over_budget=over_budget)

        # `admit()` holds the slot for the *duration* of execution, which is why it brackets
        # the call rather than returning a verdict before it. With the default
        # `execution.max_concurrent_queries = 0` every query gets an unbounded grant, so an
        # unconfigured deployment runs exactly as it did before this existed.
        #
        # The grant is applied, not discarded: this pipeline runs relational operators on
        # the engine between its Python stages, so a query admitted against a narrowed pool
        # must ask the engine for that pool too. `narrowed_to_grant` is the same narrowing
        # the relational path gets through `run.relational._with_grant`.
        with rm.admit() as grant, narrowed_to_grant(grant):
            batches = core.execute_with_udfs(plan, sources, projections, recorder=recorder)
        schema = batches[0].schema if batches else _empty_result_schema(plan, ctx.columns)
        table = pa.Table.from_batches(batches, schema=schema)
        collect_source_metadata(ctx.hub, sources, plan)
        record_udf_cardinality(ctx.hub, plan, table.num_rows)
        return table


def _record_udf_admission(ctx: ExecutionContext, input_bytes: int, *, over_budget: bool) -> None:
    """Report Carbonite's reading of a UDF pipeline into the profile, if one is collecting.

    The relational path records an admission verdict from `ResourceManager.validate`, which
    needs a `PhysicalPlan`. A UDF pipeline has none, so the reading here is the one
    Carbonite can give without lowering: the projected input against the envelope. Recording
    it is what makes `explain()` on an ML pipeline say which subsystem judged the query,
    instead of an empty `carbonite_summary` that reads as "nothing admitted this".

    Best-effort by construction. A profile that cannot be written must never fail a query
    that is otherwise fine, which is the same stance `run_profiled` takes on the envelope.
    """
    if ctx.profile is None:
        return
    try:
        from batcher.plan.profile import Decision

        ctx.profile.carbonite_summary = (
            "input exceeds the memory envelope" if over_budget else "feasible"
        )
        ctx.profile.decisions.append(
            Decision(
                subsystem="carbonite",
                category="admission",
                summary=ctx.profile.carbonite_summary,
                detail={
                    "feasible": not over_budget,
                    "projected_input_bytes": int(input_bytes),
                    "validated": False,
                },
            )
        )
    except Exception:  # a profile that cannot be written is not a failure
        note_suppressed("udf-admission-profile")


class DriverExecutor:
    """Materialize a plan whose top node the *driver* executes, not the engine.

    A few operators are defined by a Python callback rather than by relational algebra —
    `transform_with_state` today — so they have no IR to lower and the native executor
    cannot run them. They already have a driver in `api.terminal.stream`, which is what
    `iter_batches()` uses; this makes `collect()` reach the same driver instead of failing
    at `to_ir()` with a `NotImplementedError` a user cannot act on.

    One driver, two terminals: the rows `collect()` returns are by construction the rows
    `iter_batches()` yields, because there is only one implementation.
    """

    def execute(self, plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext) -> pa.Table:
        from batcher.api.terminal.stream import _iter_batches

        batches = list(_iter_batches(plan, sources, ctx.columns))
        if batches:
            return pa.Table.from_batches(batches)
        return pa.Table.from_batches([], schema=_driver_schema(plan, ctx))


def _driver_schema(plan: LogicalPlan, ctx: ExecutionContext) -> pa.Schema:
    """The output schema for a driver-executed plan that produced no rows.

    A zero-row result still has to carry a schema — every pipeline breaker above it needs
    the column names. The plan's own schema is `None` for these nodes by construction (the
    callback's types are not knowable statically), so the declared output columns are typed
    null, which is what an empty relation of unknown type is.
    """
    declared = plan.available_schema()
    if declared is not None:
        return declared.arrow
    columns = ctx.columns or plan.available_columns()
    return pa.schema([pa.field(name, pa.null()) for name in columns])


def driver_executed(plan: LogicalPlan) -> bool:
    """Whether `plan`'s top node is one only the driver can run.

    Only the *top* node: a driver-executed operator lower in the plan would have relational
    operators above it that the engine must run, and that composition is not supported —
    `is_streamable` already declines it, so such a plan takes the materializing path and
    fails there with the shape error rather than silently running half of itself.
    """
    from batcher.plan.logical import TransformWithState

    return isinstance(plan, TransformWithState)


class LocalNativeExecutor:
    """Single-node native execution: Kyber → Carbonite → Core, with feedback."""

    def execute(self, plan: LogicalPlan, sources: list[Source], ctx: ExecutionContext) -> pa.Table:
        # Plan-level common-subplan elimination: a subtree appearing more than once is
        # executed once and scanned thereafter. Inside the `run` closure, not around it,
        # so a result-cache hit still costs nothing — the rewrite executes the shared
        # subplan, which would be wasted work on a hit. The cache key stays the query the
        # user wrote; the rewrite is an implementation detail of computing it.
        def run() -> pa.Table:
            import time

            from batcher.api.orchestration import phases
            from batcher.api.subplan_reuse import reuse_common_subplans

            # A phase of its own: executing a shared subtree once happens here, before the
            # relational run's phases begin, and on a query's first run it is most of the
            # clock (TPC-DS q5 at sf10 left 48% of a profiled run unaccounted without it).
            # Each shared subtree runs through `run_relational`, whose phases land in the same
            # profile, so this one records only what reuse spent besides them: the phases stay
            # disjoint and the profile's sum never counts a millisecond twice.
            profile = ctx.profile
            nested = len(profile.phases) if profile is not None else 0
            phases.begin("subplan_reuse")
            mark = time.perf_counter()
            run_plan, run_sources = reuse_common_subplans(plan, sources, ctx)
            spent = time.perf_counter() - mark
            if profile is not None:
                spent -= sum(ms for _, _, ms in profile.phases[nested:]) / 1000.0
            phases.record("subplan_reuse", spent, profile=profile)
            return run_relational(run_plan, run_sources, ctx, distributed=False)[0]

        return _cached_or_run(plan, sources, ctx, run)


def record_udf_cardinality(hub, plan: LogicalPlan, out_rows: int) -> None:
    """Teach the estimator what this UDF pipeline's fan-out actually was.

    The estimator already *expects* to learn this. `MapBatches` is in its `_CORRECTABLE`
    set, keyed by UDF identity, with the reasoning spelled out there: a UDF may filter,
    explode, or pass rows through 1:1, and which one is a property of the *code*, not the
    plan, so no structural rule can derive it. Absent a measurement it assumes 1:1 and tags
    the result `Provenance.DEFAULT`.

    Nothing was supplying the measurement. Both UDF routes — this single-node orchestrator
    and the distributed `map_batches` branch — bypass `run_relational`, which is the one
    place `record_cardinality_outcome` is called, so a pipeline's measured output count was
    thrown away on every run. The correction machinery was in place and had nothing to
    correct from, which is the same shape as a rule that is written, tested, and never
    reached: indistinguishable from absent.

    What it costs to be wrong is not small on this shape. An inference stage that explodes
    one row into N detections, or a classifier that keeps two percent, is mis-sized by
    orders of magnitude — and everything downstream is sized from it: a join after the
    inference, the partition count, the admission envelope, the output file sizing.

    Only the *cardinality* loop is closed here, not `record_selectivity`: that one attributes
    a measured ratio to a `Filter` over a scan, and a UDF pipeline's output count says
    nothing about any predicate in it.

    Best-effort, like every other write on this path — a learning failure must not break a
    query that has already produced its answer.

    Args:
        hub: The metadata hub; a `None` hub is a no-op.
        plan: The pre-optimization plan, whose signature carries the UDF's identity.
        out_rows: Rows the pipeline actually produced.
    """
    from batcher import kyber

    try:
        kyber.record_execution(hub, plan, out_rows)
    except Exception as exc:  # pragma: no cover - learning must never break a completed run
        note_suppressed("api", "record UDF pipeline cardinality", exc)


def _cached_or_run(
    plan: LogicalPlan,
    sources: list[Source],
    ctx: ExecutionContext,
    run: Callable[[], pa.Table],
) -> pa.Table:
    """Serve `plan`'s result from the process result cache, else compute it via `run`
    and store it — the shared `Dataset.cache()` path for the relational executors.

    A no-op wrapper around `run()` unless `ctx.cache` names a storage level. Only
    relational results are cached (the UDF path is opaque to Kyber and may be
    non-deterministic, so it never routes here); the key is shared across the single-node
    and distributed paths (mergeable algebra makes their results identical), so a result
    cached one way is served the other. An oversized result is not held in memory, and is
    written to the disk tier instead when the level allows it (the store's size guard).

    Three lookups, cheapest first: the process cache, then the shared store if one is
    configured *and* this query may be shared, then execution. A shared hit is written
    into the process cache on the way through, so the second read in this process does
    not pay the round trip again.
    """
    if ctx.cache is None:
        return run()
    import time

    from batcher import carbonite

    cache = carbonite.result_cache()
    key = result_cache_key(plan, sources)
    hit = cache.get(key)
    if hit is not None:
        return hit

    shared, shared_key = _shared_lookup(plan, sources)
    if shared is not None and shared_key is not None:
        remote = shared.get(shared_key)
        if remote is not None:
            # Promote into the process cache. `cost` is unknown here — what was measured
            # was another process's run — so it enters at zero, which ranks it as the
            # cheap entry it *is* to re-obtain: a read-back, not a recompute.
            cache.put(key, remote, keepalive=(*sources, plan), cost=0.0, level=ctx.cache)
            return remote

    started = time.perf_counter()
    table = run()
    cost = time.perf_counter() - started
    # Pin the source objects (and the plan, whose content key falls back to its address
    # for an opaque node) as the entry's keep-alive: the key uses their object identity,
    # so holding them alive makes a collision with a reused id impossible.
    # `cost` (recompute seconds) lets eviction keep expensive results over cheap ones.
    cache.put(key, table, keepalive=(*sources, plan), cost=cost, level=ctx.cache)
    if shared is not None and shared_key is not None:
        shared.put(shared_key, table)
    return table


def _shared_lookup(
    plan: LogicalPlan, sources: list[Source]
) -> tuple[SharedResultCache | None, str | None]:
    """The shared result cache and this query's key in it, or `(None, None)`.

    Two things have to be true before a result may leave the process, and they fail for
    different reasons: a store must be configured and reachable, and *this* query must be
    keyable by content. The second is the one that matters — see
    `carbonite.cache_shared.base` — and it declines for anything reading in-memory data or
    a source that cannot state which version of itself was read.

    Args:
        plan: The plan about to run.
        sources: Its bound sources, in scan order.

    Returns:
        The shared cache and the key to use, or `(None, None)` when the result must stay
        in this process.
    """
    from batcher.api.security import current_security
    from batcher.carbonite.cache_shared import shareable_key, shared_cache
    from batcher.plan.logical.base import content_memo_key

    store = shared_cache()
    # A governed result stays in this process: its scope names the catalog by object
    # identity, which another process cannot share, and a cross-process key must hold
    # nothing per-process.
    if store is None or current_security() is not None:
        return None, None
    # `None` for an opaque plan, whose content key is a per-process object address.
    content = content_memo_key(plan)
    if content is None:
        return None, None
    return store, shareable_key(content, list(sources), _cache_scope())


def cached_result(plan: LogicalPlan, sources: list[Source]) -> pa.Table | None:
    """The cached result for `plan` over `sources`, or `None` if nothing is cached.

    A read-only probe of the process result cache for callers that are not the executor:
    a `count()` or an `is_empty()` on a dataset whose result is already cached should read
    the answer off the stored table rather than issuing a fresh `COUNT(*)` over the source.
    That is the whole point of having cached it — those two are the terminals a caching
    user calls *most*, and answering them from the source made a warm cache invisible on
    exactly the queries it should have been fastest on.

    Counts as a hit or a miss, because it is one. A probe that did not would make the
    cache's own hit rate understate its value by however much of the workload asks a
    question about a result rather than for the result itself.

    Args:
        plan: The plan whose result is wanted.
        sources: Its bound sources, in scan order.

    Returns:
        The cached table, or `None` on a miss.
    """
    from batcher import carbonite

    return carbonite.result_cache().get(result_cache_key(plan, sources))


def result_cache_key(plan: LogicalPlan, sources: list[Source]) -> str:
    """A correctness-safe result-cache key: plan content, inputs, tenant, and viewer.

    The plan component is `content_key`, the hash of the lowered IR, not `plan_signature`:
    the signature is a *shape* hash for learned statistics and deliberately drops sort keys
    and direction, a limit's `n`, projection expressions and literals, so keying results on
    it served `sort(descending=True)` the ascending result cached before it.

    Object identity (`id`) distinguishes inputs that share a shape — `Source.identity()`
    is shape-based for in-memory data (``mem:schema:rows``), so two *different* in-memory
    datasets with the same shape would otherwise collide and return each other's result.
    The cache pins the source objects (keep-alive) for the entry's lifetime, so the
    `id` cannot be reused by another object while the entry is live.

    The cache is **process-global**, so two workloads in one process share it. Without the
    last two components they would share *results*:

    - **Tenant.** Two tenants issuing the same query over the same path collided by
      construction, and the second got the first's rows.
    - **Viewer.** A governed read is rewritten by `enforce` before it reaches here, so a
      masked and an unmasked read *happened* to produce different plan signatures. That is
      an accident of the rewrite, not a guarantee — a future rewrite that normalized the
      masked form would silently start serving unmasked rows to a principal who may not
      see them. Folding the catalog and principal in makes it a guarantee instead.

    Both components are empty outside a `tenant()`/`security()` block, so an un-tenanted,
    ungoverned deployment produces byte-identical keys to before.
    """
    inputs = "|".join(f"{id(s)}:{s.identity()}" for s in sources)
    return f"{plan.content_key()}|{inputs}|{_cache_scope()}"


def _cache_scope() -> str:
    """The tenant and viewer this result belongs to, as a cache-key component.

    Empty when neither a tenant nor a security context is active, which is what keeps this
    from perturbing a deployment that uses neither.
    """
    from batcher.api.security import current_security
    from batcher.config import active_config

    tenant_id = active_config().tenant.tenant_id
    context = current_security()
    if context is None:
        return f"t={tenant_id}" if tenant_id else ""
    # The catalog is part of the identity too: the same principal under a *different*
    # policy may legitimately see different rows, so a cached result is only reusable
    # under the catalog that produced it.
    viewer = f"{context.principal.name}:{sorted(context.principal.roles)}:{id(context.catalog)}"
    return f"t={tenant_id}|v={viewer}"


def _gpu_device_count() -> int:
    """Devices the cluster reports, or this host's when there is no cluster.

    Deliberately *not* fused with the VRAM read below into one topology call. That fusion was
    tried and was wrong twice over: the binding-VRAM figure has its own accessor
    (`cluster_gpu_memory_gb`) whose semantics are "the smallest device in the fleet", and
    routing around it packed a fraction derived from the driver's device onto a smaller
    worker — the exact OOM that accessor exists to prevent. The cost the fusion was chasing is
    not there either: topology reads inside a scheduling phase are served from a snapshot.

    `0` means "no GPU visible", which makes the fan-out clamp a no-op rather than a refusal: a
    stage that declared `num_gpus` on a fleet whose inventory cannot be read keeps what it
    asked for.
    """
    from batcher._internal.hardware import gpu_inventory

    try:
        from batcher.dist.executors.ray_runtime.scaling import cluster_hardware_profile

        profile = cluster_hardware_profile()
        if profile is not None and profile.gpu_count > 0:
            return profile.gpu_count
    except Exception:  # pragma: no cover - an unreadable cluster falls back to this host
        pass
    return len(gpu_inventory())


def _map_scheduling_envelope(plan: LogicalPlan, num_workers: int | None, hub):
    """Build a GPU- and memory-aware `SchedulingEnvelope` for a `map_batches` pipeline.

    Kyber doesn't size map pipelines relationally, so the conductor builds the envelope
    from the plan's `map_batches` resource tags (the one layer allowed to read both
    `ml.gpu` and Carbonite):

    * **`num_gpus`** — the largest declared request, *VRAM-packed* when the stage gives
      a `model_memory_gb` and the cluster's `gpu_memory_gb` is known (several small
      models share one GPU via a fraction; a large model gets a whole device), then
      *adapted* by the GPU utilization measured on a prior run.
    * **`memory_bytes`** — the model's host footprint (1.5x for weights + activations)
      so Ray reserves it per worker and won't pack more model-loading actors onto a
      node than fit — the OOM protection Carbonite gives the relational path.
    * **`accelerator_type`** — pins GPU actors to a device model when requested.
    """
    from batcher.config import active_config
    from batcher.dist.executors.ray_runtime.accelerators import cluster_gpu_memory_gb
    from batcher.ml.gpu import (
        actors_per_gpu_from_learned_vram,
        cold_start_gpu_fraction,
        gpu_feedback_key,
        gpu_vram_gb,
        load_gpu_actors_per_device,
        load_gpu_peak_vram,
        load_gpu_utilization,
        recommend_gpu_fraction,
        recommend_inflight_depth,
        recommend_num_gpus,
    )
    from batcher.plan.resource import SchedulingEnvelope
    from batcher.plan.visitor import walk

    cfg = active_config()
    stages = [n for n in walk(plan) if getattr(n, "num_gpus", 0.0) or hasattr(n, "model_memory_gb")]
    requested_gpus = max((getattr(n, "num_gpus", 0.0) for n in stages), default=0.0)
    model_gb = max((getattr(n, "model_memory_gb", 0.0) for n in stages), default=0.0)
    accelerator_type = next(
        (n.accelerator_type for n in stages if getattr(n, "accelerator_type", None)), None
    )
    # Custom accelerator resources (TPU / neuron_cores / HPU / an on-prem resource), taken
    # from the first stage that names any — the same first-wins rule as `accelerator_type`.
    resources = next((tuple(n.resources) for n in stages if getattr(n, "resources", ())), ())
    # Auto-pin a large-model GPU stage the user left unpinned to a device class that fits it, so
    # a heterogeneous cluster never schedules it onto a GPU too small to hold the model (an OOM on
    # load). A no-op on a homogeneous cluster, when every device fits, or when the user pinned a
    # type. GPU only — a custom-accelerator stage is placed by its `resources`, not a GPU model.
    if accelerator_type is None and requested_gpus > 0 and model_gb > 0:
        from batcher.dist.executors.ray_runtime.accelerators import recommend_accelerator_type

        accelerator_type = recommend_accelerator_type(model_gb)

    # Cold-start GPU request: VRAM-pack a small model onto a fraction when we know both
    # the model size and the GPU's VRAM (auto-detected); otherwise honor the declared
    # count. A GPU-less driver can't detect VRAM, so packing is skipped (safe).
    #
    # The CLUSTER's binding (smallest) device first, and only then this process's own. A
    # single fraction is applied to every actor in the fleet, so deriving it from the driver's
    # device is an OOM on any mixed fleet: a 0.25 computed against an 80 GB A100 packs four
    # actors onto a 16 GB T4. The cluster figure is the smallest device precisely so the
    # fraction is valid on every node the actor might land on.
    base_gpus = requested_gpus
    vram = None
    if model_gb > 0 and requested_gpus >= 1.0:
        vram = cluster_gpu_memory_gb() or gpu_vram_gb()
    if vram:
        base_gpus = recommend_gpu_fraction(model_gb, vram)
    key = gpu_feedback_key(plan)
    util = load_gpu_utilization(hub, key)
    # The density that produced `util`, and the density VRAM allows: with both, the request
    # is sized to land the device at the packing target instead of merely "not wasted". A
    # stage measured at 78% on one actor per device is leaving a fifth of the GPU to its own
    # UDF's CPU work, which only a second actor can fill.
    density = load_gpu_actors_per_device(hub, key)
    vram_cap = actors_per_gpu_from_learned_vram(
        load_gpu_peak_vram(hub, key), actors_per_device=density
    )
    num_gpus = recommend_num_gpus(util, base_gpus, density, vram_cap)
    # An explicit `concurrency` fixes the pool size, so the cold-start reservation below
    # cannot buy what it exists to buy. Reserving half a device each does not *add* an
    # actor when the count is already decided — it packs the actors the caller asked for
    # onto half as many devices. Measured on a 6-GPU cluster: `concurrency=6, num_gpus=1`
    # reserved 0.5 each, so six actors filled three GPUs two-deep and the other three sat
    # idle for the whole query, at 3.0/6.0 GPU with no pending demand.
    caller_sized_pool = any(getattr(n, "concurrency", None) is not None for n in stages)
    if util is None and num_gpus > 0 and model_gb <= 0 and not caller_sized_pool:
        # Nothing measured and nothing declared: *reserve* the packable fraction so the
        # cold-start fill has somewhere to put a second actor. Ray fixes an actor's fraction
        # at creation, so a first run that reserved a whole GPU each can never add one
        # however much room the model turns out to leave — the reservation, not the model,
        # would be the reason run 0 stays unpacked. How many actors actually start is decided
        # afterwards, from the loaded model's footprint (`dist.executors.map`).
        #
        # A stage that *declared* `model_memory_gb` is left alone: the caller has said how
        # big the model is, `recommend_gpu_fraction` above has already sized the packing from
        # it against real VRAM, and second-guessing a 40 GB model onto half an 80 GB card is
        # exactly the kind of packing the declaration exists to prevent.
        num_gpus = cold_start_gpu_fraction(num_gpus)
    # Refine packing from the MEASURED peak VRAM a prior run of this pipeline actually used,
    # not just the declared model size: if the model really consumed more VRAM than declared,
    # pack fewer actors per GPU (a larger num_gpus fraction) so it doesn't OOM. `max` means
    # the measurement only ever tightens toward safety — it never packs looser than declared,
    # so this can prevent an OOM but never cause one. Result-invariant (a scheduling hint).
    peak_vram = load_gpu_peak_vram(hub, key)
    packed = actors_per_gpu_from_learned_vram(peak_vram, actors_per_device=density)
    if packed is not None and num_gpus > 0:
        num_gpus = min(1.0, max(num_gpus, round(1.0 / packed, 2)))

    # Per-actor submit-ahead depth: raise it from a prior low-utilization measurement so a
    # starved GPU is kept fed across the dispatch/gather round-trip (the ml layer owns the
    # heuristic; `dist` only turns the number into pipeline slots). Adaptation only ever
    # increases the configured floor, so a first run is unchanged — and a VRAM-tight pipeline
    # (learned peak VRAM) keeps the shallow depth so deep submission can't OOM the device.
    dc = cfg.distributed
    inflight_depth = (
        recommend_inflight_depth(util, dc.map_inflight_depth, peak_vram)
        if dc.map_inflight_adaptive
        else max(1, dc.map_inflight_depth)
    )

    n_tasks = num_workers or (cfg.execution.parallelism or available_cpu_count())
    # A GPU stage's fan-out is bounded by devices, not by cores. Asking for one actor per CPU
    # on an eight-GPU cluster leaves most of them holding a GPU request the cluster cannot
    # satisfy — pending, not failing, which is the shape that looks like a hang. Carbonite
    # owns that clamp (it protects), and applies three ceilings at once: the devices that
    # exist, the devices the power budget can run, and the devices that are healthy enough to
    # schedule on. Only the first is on by default, so an unbudgeted fleet with health checking
    # off gets exactly the inventory clamp and nothing else.
    if num_gpus > 0:
        from batcher.carbonite.policies.scheduling import DefaultSchedulingPolicy

        n_tasks = DefaultSchedulingPolicy.gpu_envelope(
            num_gpus=num_gpus,
            n_tasks=n_tasks,
            gpu_count=_gpu_device_count(),
            accelerator_type=accelerator_type,
        ).n_tasks
    # A CPU-only map stage (no GPU) is usually IO/decode-bound preprocessing — request
    # a fractional CPU so more actors pack per node, mirroring the GPU-fraction packing
    # above. A GPU stage keeps a full CPU (the GPU is the binding resource there).
    num_cpus = cfg.execution.cpus_per_task if num_gpus > 0 else cfg.execution.cpu_share_io
    return SchedulingEnvelope(
        num_cpus=num_cpus,
        memory_bytes=int(model_gb * 1.5 * (1 << 30)),
        num_gpus=num_gpus,
        n_tasks=max(1, n_tasks),
        credits=cfg.flow_control.default_credits,
        accelerator_type=accelerator_type,
        resources=resources,
        inflight_depth=inflight_depth,
    )


_REGISTRY: Registry[Executor] = Registry("executor")
_REGISTRY.add("local", LocalNativeExecutor())
_REGISTRY.add("driver", DriverExecutor())
_REGISTRY.add("udf", UdfExecutor())
_REGISTRY.add("distributed", DistributedExecutor())


def select(plan: LogicalPlan, *, distributed: bool) -> Executor:
    """Choose the execution strategy for `plan`, mirroring the prior dispatch.

    Distributed when requested; otherwise the UDF orchestrator for plans with
    `map_batches`; otherwise the single-node native engine.
    """
    from batcher import core

    if driver_executed(plan):
        # Checked before `distributed`, because these operators have no IR at all and so
        # nothing a worker could run. Silently falling back to the single-node driver would
        # be the exact divergence invariant #7 forbids — a `distributed=True` that quietly
        # is not — so it is refused by name, with the shuffle it would need spelled out.
        if distributed:
            from batcher._internal.errors import PlanError

            raise PlanError(
                "transform_with_state has no distributed implementation yet: its mergeable "
                "form is a shuffle by the group keys (each key's state on exactly one "
                "worker, so the partitions' key sets are disjoint), and the distributed "
                "runner does not do that shuffle. Run it with distributed=False rather "
                "than have the cluster compute something else."
            )
        return _REGISTRY.get("driver")
    if distributed:
        return _REGISTRY.get("distributed")
    if core.has_map_batches(plan):
        return _REGISTRY.get("udf")
    return _REGISTRY.get("local")
