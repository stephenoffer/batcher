"""The `distributed="auto"` routing decision for terminal operations.

Whether a terminal (`collect`, `iter_batches`, …) runs single-node or fans out across the
Ray cluster. The decision is size-aware, not just topology-aware: distributing has a ~2 s
fixed fan-out cost, so a small query is far faster single-node even on a big cluster. This
is the control-plane "make it adaptive" answer to the sub-second-small-query mandate — it
decides *where* to run, never *what* the result is (single-node == distributed is byte
-identical).

Before any of that, `check_placement_pins` refuses explicit arguments that cannot all hold,
such as a worker count on a run pinned to this process.
"""

from __future__ import annotations

import logging
import sys
import warnings

from batcher._internal.errors import PlanError
from batcher._internal.errors.validate import require_int
from batcher.api.tuning.decisions import total_source_rows
from batcher.config.validation.distributed import SHUFFLE_TRANSPORTS
from batcher.io.source import Source
from batcher.plan.logical import LogicalPlan
from batcher.plan.resource.constraints import Constraint, negotiate

__all__ = ["check_placement_pins", "resolve_distributed"]


def check_placement_pins(
    func: str,
    distributed: bool | str,
    num_workers: int | None,
    spill: bool,
    num_partitions: int | None,
    adaptive: bool | str,
    transport: str,
) -> None:
    """Refuse a terminal call whose explicit placement arguments cannot all hold.

    Each argument is a pin, and a pin is never silently dropped. ``num_workers=4`` with
    ``distributed=False`` used to run in this process with the worker count ignored, which
    reads as a four-worker result that never was, and ``spill=True`` with ``adaptive=True``
    used to run unspilled, because the staged loop never forces a spill. Both pairs are now
    refused here, before anything is dispatched. ``"auto"`` is not a pin, so a cluster
    argument beside ``distributed="auto"`` stands and applies if the query reaches the cluster.

    A pin that does nothing where existing calls pass it is warned about instead, so those
    calls get a deprecation notice before they start to raise: `num_partitions` anywhere but
    a forced single-node spill, and ``spill=True`` on a cluster run, which never receives it.

    Args:
        func: The terminal's name, for the message.
        distributed: The terminal's ``distributed=`` argument.
        num_workers: Its ``num_workers=`` argument.
        spill: Its ``spill=`` argument.
        num_partitions: Its ``num_partitions=`` argument.
        adaptive: Its ``adaptive=`` argument.
        transport: Its ``transport=`` argument.

    Raises:
        PlanError: If a value is outside what its argument accepts, or two pins collide.
    """
    for arg, value in (("distributed", distributed), ("adaptive", adaptive)):
        if value not in (True, False, "auto"):
            raise PlanError(f"{func}(): {arg} must be True, False or 'auto', got {value!r}")
    if transport not in SHUFFLE_TRANSPORTS:
        raise PlanError(
            f"{func}(): transport must be one of {sorted(SHUFFLE_TRANSPORTS)}, got {transport!r}"
        )
    if num_workers is not None:
        num_workers = require_int(num_workers, func=func, arg="num_workers", minimum=1)
    if num_partitions is not None:
        num_partitions = require_int(num_partitions, func=func, arg="num_partitions", minimum=1)
    local = distributed != "auto" and not distributed
    staged = adaptive != "auto" and bool(adaptive)
    negotiate(_pins(local, num_workers, transport, staged, spill), func=func)
    if spill and distributed is True:
        _no_effect(func, "spill=True", "forces the single-node out-of-core path")
    if num_partitions is not None and (distributed is True or not spill):
        what = "sets the bucket count of a forced single-node spill (spill=True)"
        _no_effect(func, f"num_partitions={num_partitions}", what)


def _pins(
    local: bool, num_workers: int | None, transport: str, staged: bool, spill: bool
) -> list[Constraint]:
    """The placement arguments as constraints on cluster workers and forced spills."""
    workers, spills = "cluster workers", "forced spills"
    pins = []
    if local:
        why = "it runs the query in this process"
        pins.append(
            Constraint(
                workers, "hard_cap", high=0, unit=workers, source="distributed=False", reason=why
            )
        )
    if num_workers is not None:
        source = f"num_workers={num_workers}"
        pins.append(
            Constraint(workers, "pin", num_workers, num_workers, unit=workers, source=source)
        )
    if transport != "auto":
        why = "a transport carries data between cluster workers"
        pins.append(
            Constraint(
                workers, "pin", 1, unit=workers, source=f"transport={transport!r}", reason=why
            )
        )
    if staged:
        why = "the staged loop spills a stage only under measured memory pressure"
        pins.append(
            Constraint(spills, "hard_cap", high=0, unit=spills, source="adaptive=True", reason=why)
        )
    if spill:
        pins.append(Constraint(spills, "pin", 1, unit=spills, source="spill=True"))
    return pins


def _no_effect(func: str, arg: str, what: str) -> None:
    warnings.warn(
        f"{func}(): {arg} has no effect here: it {what} and nothing else. A future release "
        "will raise; drop it.",
        FutureWarning,
        stacklevel=4,
    )


def _ray_already_live() -> bool:
    """Whether Ray could possibly be initialized in this process — a `sys.modules` lookup.

    ``distributed="auto"`` runs on every terminal op, and its first act was ``import ray``
    so it could ask ``ray.is_initialized()``. Where Ray is *installed but not running* —
    every single-node script on a Ray or Anyscale image, which is the environment this
    engine ships into — that import cost **444 ms on the first `collect()` of the process**
    to compute the answer "no". A 3-row local query paid the entire Ray runtime import to
    be told to run locally.

    Checking `sys.modules` is not an approximation of that question, it is the same
    question: ``ray.is_initialized()`` can only return True if this process called
    ``ray.init()`` (or is a Ray worker), and both require ``ray`` to have been imported
    already. So an absent `sys.modules` entry proves the import would return False, and the
    only thing skipping it loses is the cost. Ray installed but never imported, Ray not
    installed, and Ray broken all reach the same single-node answer they did before.
    """
    return "ray" in sys.modules


# Set once the allocation has been *looked at*, whatever the answer was. Not once the notice
# has been given: the shape of a job does not change under it, so a second look can only reach
# the same conclusion — and on PBS, LSF or Grid Engine that look reads a host file, which on a
# single-node allocation (where the notice never fires) would be a file read per terminal op
# forever. Repeating the notice itself would also train the reader to skip it.
_IDLE_ALLOCATION_WARNED = False


def _warn_once_if_the_allocation_is_idle() -> None:
    """Say so, once, when a multi-node allocation is about to run on one node.

    The silent failure this exists for: `srun -N 64 python job.py` — or the PBS, LSF or Grid
    Engine equivalent — gives the job sixty-four nodes, and a script that never starts Ray runs
    the whole query on whichever one it landed on. It returns the right answer and uses a
    sixty-fourth of the hardware it was billed for, with nothing anywhere to say so, because
    from Batcher's side an unclustered process is a perfectly ordinary one.

    The complement of `dist…capacity.warn_once_if_allocation_is_wider_than_ray`, which covers
    the case where Ray *is* up but narrower than the allocation. That one lives beside the
    placement code because it reads the live cluster; this one must not, because the whole
    condition is that there is no cluster to read — importing `ray` to find that out is the
    444 ms `_ray_already_live` exists to avoid.

    Silent on an unscheduled process, on a single-node allocation, and on an explicit
    `distributed=False`, which never reaches here.
    """
    global _IDLE_ALLOCATION_WARNED
    if _IDLE_ALLOCATION_WARNED:
        return
    from batcher._internal.site import scheduler_job

    job = scheduler_job()
    _IDLE_ALLOCATION_WARNED = True
    if not job.multi_node:
        return
    from batcher._internal.logging import get_logger, log_kv

    log_kv(
        get_logger("api"),
        logging.WARNING,
        f"this {job.kind} job holds {job.node_count} nodes but no Ray cluster is running, so "
        "the query will use one of them. Start Ray across the allocation "
        "(`ray start --head` on one node, `ray start --address` on the rest) and point "
        "RAY_ADDRESS at it, or pass distributed=False to say the single node is what you meant",
        scheduler=job.kind,
        allocation_nodes=job.node_count,
    )


def resolve_distributed(
    distributed: bool | str,
    plan: LogicalPlan | None = None,
    sources: list[Source] | None = None,
) -> bool:
    """Resolve ``distributed="auto"`` (see `_resolve_distributed`), and say so when a stage
    that asked for an accelerator is about to run on a process that has none.

    The routing answer is unchanged; only the silence is. A stage carrying ``num_gpus`` (or a
    custom accelerator resource) that stays local on a GPU-less driver runs its model on the
    CPU and returns the right answer slowly, with nothing said — and on the ordinary cluster
    shape, a CPU head node with GPU workers, that is the *default* outcome of forgetting
    `distributed=True`, because ``auto`` will not force a Ray init to find out. The user asked
    for a device by name; not getting one is worth a sentence.
    """
    decision = _resolve_distributed(distributed, plan, sources)
    if not decision:
        _warn_accelerator_stage_stays_local(plan)
    return decision


def _warn_accelerator_stage_stays_local(plan: LogicalPlan | None) -> None:
    """Warn when `plan` wants an accelerator and this process demonstrably has none.

    Gated on the plan first, so the detection below only runs for a query that already
    intends to load a model — where importing torch costs nothing the UDF was not about to
    pay anyway. Silent unless the absence is *positively* established: a host whose devices
    cannot be read is not a host without devices, and a false warning on every GPU query
    would be worse than the silence this replaces.
    """
    if plan is None or not _plan_has_gpu_stage(plan):
        return
    if _local_accelerator_present() is not False:
        return
    import warnings

    from batcher._internal.errors import PerformanceWarning

    warnings.warn(
        "this query has a stage that requested an accelerator, but it is running on this "
        "process, which has none — the model will run on CPU. Pass distributed=True to run "
        "it on the cluster's accelerator nodes (`auto` will not start Ray on its own, so it "
        "cannot route there for you).",
        PerformanceWarning,
        stacklevel=4,
    )


def _local_accelerator_present() -> bool | None:
    """Whether this process can see an accelerator: `True`, `False`, or `None` for unknown.

    The probe lives in `_internal.hardware.devices.presence`, shared with the `dist`
    dispatcher, which asks the same question before falling back to single-node.
    """
    from batcher._internal.hardware.devices.presence import local_accelerator_present

    return local_accelerator_present()


def _identity(source: Source) -> object:
    """The table `source` reads: its `identity()`, or the object when it has none."""
    return getattr(source, "identity", lambda: id(source))()


def _one_per_table(sources: list[Source]) -> list[Source]:
    """`sources` with each table once: a query that scans one table three times (TPC-H q21's
    `lineitem`) reads it three times in place, not three tables' worth of data."""
    seen: dict[object, Source] = {}
    for source in sources:
        seen.setdefault(_identity(source), source)
    return list(seen.values())


def _projected_input_bytes(plan: LogicalPlan, sources: list[Source]) -> int | None:
    """Bytes of the columns `plan` reads, per the footers, each table counted once; None when
    a source cannot say. Optimized first, so projection pushdown has pruned what is read."""
    from batcher import core, kyber
    from batcher.dist.executors.aligned.units import projected_bytes
    from batcher.dist.executors.partition_io import source_pushdown
    from batcher.plan.visitor import scanned_source_ids

    opt = kyber.optimize_logical(plan, sources=sources, hub=core.default_hub())
    by_table: dict[object, int] = {}
    for sid in scanned_source_ids(opt):
        if sid >= len(sources):
            continue
        size = projected_bytes(sources[sid], source_pushdown(opt, sid)[0])
        if size is None:
            return None
        table = _identity(sources[sid])
        by_table[table] = max(by_table.get(table, 0), size)
    return sum(by_table.values())


def _resolve_distributed(
    distributed: bool | str,
    plan: LogicalPlan | None = None,
    sources: list[Source] | None = None,
) -> bool:
    """Resolve ``distributed="auto"``: distribute only when it PAYS.

    On a multi-node cluster the Ray fan-out is a ~2 s fixed cost, so a small query is far
    faster single-node. "auto" therefore distributes only when connected to a multi-node
    cluster AND either the plan has a GPU stage (which must reach the cluster's GPUs) or the
    estimated input is at least ``distributed.distribute_min_rows`` (an unknown size
    distributes, staying safe for large data). The result is identical either way. Never
    forces a Ray init for a local query; an explicit ``True``/``False`` always wins.
    """
    if distributed != "auto":
        return bool(distributed)
    from batcher.config import active_config

    # The session-wide pin (`distributed.mode`) reaches the terminals that take no
    # `distributed=` argument — `ds.meta`, `ds.dq.validate()`, `count()` — which is the only
    # way those can be forced onto (or kept off) the cluster.
    mode = active_config().distributed.mode
    if mode != "auto":
        return mode == "always"
    if not _ray_already_live():
        # Nothing imported Ray, so nothing initialized it — single-node. Which is the right
        # answer on a laptop and a costly surprise inside a sixty-four-node allocation.
        _warn_once_if_the_allocation_is_idle()
        return False
    try:
        import ray

        if not ray.is_initialized():
            return False
        # Resident sources with no accelerator stage answer `False` below whatever the
        # cluster looks like, so answer them *before* reading it. `cluster_topology()` is a
        # GCS round-trip and this runs on every terminal op, so on a Ray-connected process
        # every small in-memory query paid one — the shape a Daft/Ray comparison, a
        # Ray-using library, or any Anyscale workspace puts every query into. The two
        # conditions below are exactly the ones the post-topology arms test, so hoisting
        # them changes only what the answer costs (see the reasoning at `resident` below).
        if _resident_and_cpu_only(plan, sources):
            return False
        from batcher import dist

        topology = dist.cluster_topology()
        if topology["nodes"] <= 1:
            return False
        # GPU work must reach the cluster's accelerators regardless of size — but only if the
        # cluster HAS any. Routing a `num_gpus=1` stage to a GPU-less cluster asks Ray for a
        # resource no node can ever offer, and the task simply never schedules:
        # `TaskUnschedulableError`, or a hang, from a query that would have run fine on this
        # process. The same plan already runs locally when Ray is not up, so falling through
        # to the size decision here is the consistent answer, not a special case.
        has_gpus = topology.get("gpus", 0.0) > 0
        if has_gpus and plan is not None and _plan_has_gpu_stage(plan):
            return True
        # Data already resident in THIS process never distributes on `auto`, at any size.
        # The row-count threshold below asks "is there enough work to spread?", which is the
        # wrong question for resident data: the work is not the problem, the *data movement*
        # is. Distributing it ships every batch out of the driver and gathers the result
        # back, and that costs far more than the compute it parallelizes — a 6M-row grouped
        # SUM over an in-memory table measures 45 ms single-node vs 1031 ms distributed
        # (23x) on a 128-CPU cluster. Distribution pays when the workers do the *reading*
        # themselves (the same cluster turns a 4.94x loss into a 0.60x win on an S3-backed
        # sf10 scan), which is exactly the file-backed case this leaves alone.
        #
        # This is not a rare shape: any process where something else has initialized Ray —
        # a Daft or Ray Data comparison in the same script, a Ray-using library, an
        # Anyscale workspace — flips `auto` to True and silently pays the 23x. A GPU stage
        # still distributes (checked above): it must reach the cluster's accelerators, and
        # that is a capability need, not a throughput bet.
        if sources and all(getattr(s, "resident", False) for s in sources):
            return False

        min_rows = active_config().distributed.distribute_min_rows
        # The input's row count, where the sources report one, decides: the threshold asks
        # whether there is enough work to spread, and that is a property of what is read.
        # The size learned from past runs is the query's *output*, which says nothing about
        # it: TPC-H q1 returns 4 rows from 60M at SF10, so from its second run on it stayed
        # on the 8-core driver and read S3 there -- 10.2 s against 0.47 s distributed. The
        # learned size stands in only for a source that cannot report rows cheaply.
        rows = total_source_rows(_one_per_table(sources)) if sources is not None else None
        if rows is not None:
            if rows >= min_rows:
                return True
            wide = _projected_input_bytes(plan, sources) if plan is not None else None
            return wide is not None and wide >= active_config().distributed.distribute_min_bytes
        learned = _learned_size(plan)
        if learned is not None:
            return learned >= min_rows
        if sources is None:
            return True
        # Unknown size. The rule is "distribute, staying safe for large data" — but that is
        # a bet about *throughput*, and it is only available when the workers can reach the
        # data at all. A bare filesystem path may be this node's own disk, and shipping the
        # scan there fails outright (`path ... does not exist` from a worker on another
        # machine) rather than running slowly.
        #
        # The two conditions coincide exactly on the formats that have no cheap row count:
        # CSV, JSON, text and the bioinformatics readers all report `None` here, while
        # Parquet answers from its footer and so never reaches this line. So on a
        # Ray-connected process `bt.read.csv("/tmp/x.csv").collect()` — with no
        # `distributed=` argument anywhere — died on a three-row file. Staying single-node
        # costs a throughput bet that may not have paid; distributing costs the query.
        #
        # An explicit `distributed=True` still wins, above: a caller who knows the path is
        # on a shared mount can say so, and that is the one thing this cannot infer.
        return not any(getattr(s, "node_local", False) for s in sources)
    except Exception as e:
        # "Auto" is a best-effort *routing* decision, so any failure here degrades to the
        # always-correct single-node answer rather than failing the query. But the failure
        # modes are not all equivalent: "no cluster" and "the configured cluster is
        # unreachable / its topology could not be read" both land here and both look like a
        # query that merely chose not to distribute. Log the cause so a real
        # misconfiguration is diagnosable instead of silently costing the user their
        # cluster. Debug level — on a machine with no Ray this is the expected path, not a
        # problem worth warning about on every query.
        from batcher._internal.logging import get_logger, log_kv

        log_kv(
            get_logger("api"),
            logging.DEBUG,
            "distributed=auto resolved to single-node",
            reason=type(e).__name__,
            detail=str(e),
        )
        return False


def _resident_and_cpu_only(plan: LogicalPlan | None, sources: list[Source] | None) -> bool:
    """Whether `auto` can answer "single-node" without reading the cluster's topology.

    Two of `_resolve_distributed`'s arms are decided by the plan and its sources alone, and
    between them they cover the resident-data case completely: a plan with **no accelerator
    stage** cannot take the GPU arm, and **resident sources** take the arm below it, which
    returns `False` at every cluster size. So when both hold the answer is `False` however
    many nodes are alive, and the `cluster_topology()` round-trip that used to precede them
    only ever confirmed it.

    That round-trip is not free and it is not rare. It runs on *every* terminal op in a
    process where anything has initialized Ray, which is every Anyscale workspace, every
    script that also uses Daft or Ray Data, and every Ray-using library — and a small query
    over an in-memory table is precisely the shape where one RPC is a large share of the
    whole answer.

    Args:
        plan: The logical plan about to run, or `None` when the caller has none.
        sources: The plan's bound sources, or `None` when unknown.

    Returns:
        `True` when the routing decision is provably "single-node" with no cluster read.
    """
    if not sources or not all(getattr(s, "resident", False) for s in sources):
        return False
    return plan is None or not _plan_has_gpu_stage(plan)


def _learned_size(plan: LogicalPlan | None) -> float | None:
    """The measured output rows learned for `plan`'s signature, or `None` cold. Best-effort."""
    if plan is None:
        return None
    from batcher import core
    from batcher.api.tuning import learned_output_rows

    return learned_output_rows(core.default_hub(), plan)


def _plan_has_gpu_stage(plan: LogicalPlan) -> bool:
    """Whether any `map_batches` stage requests an accelerator (so the query must distribute
    to reach the cluster's accelerators, whatever its input size).

    The predicate itself is `plan.accelerator.plan_requests_accelerator`, in the neutral
    layer, because the `dist` dispatcher asks the same question before it falls back to
    single-node and the two answers must not drift.

    Delegating also fixed a blind spot this had on its own: it followed the single `input`
    chain, so a GPU stage on the **build side of a join** was invisible and the query was
    routed by input size alone — landing the inference on the CPU-only driver, which is the
    exact outcome this check exists to prevent.
    """
    from batcher.plan.accelerator import plan_requests_accelerator

    return plan_requests_accelerator(plan)
