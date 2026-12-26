"""The four-axis cost model and its per-operator closed forms.

Cardinality answers "how many rows"; cost turns rows into a comparable estimate
of work along four axes: **cpu** (compute), **mem** (peak working set, the spill
signal), **io** (bytes scanned/written/spilled), **net** (bytes shuffled). Passes
that choose between alternatives — join order, join strategy, whether to spill —
pick the lower-cost plan; WS9 SLA targets reweight the axes into one objective.

The model is deliberately lean: per-operator closed forms over estimated row
counts, with coefficients that are plain constants now and get *calibrated* from
measured `op_stats` later (Core collects, the learning loop corrects). No ML, no
per-rule cost subsystem — one `CostModel.cost(node)` folding the estimator over
the tree. The machine-shaped multipliers those forms fold in live in `terms`; the
`net` axis lives in `shuffle` and is zero by construction on a single node.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

# `CostCoefficients` / `CostWeights` are defined once in `config` (the single source
# of truth for tunables) and re-exported here so the cost model's public surface is
# unchanged.
from batcher.config import CostCoefficients, CostWeights, active_config
from batcher.kyber.cardinality import CardinalityEstimator
from batcher.kyber.cost.fabric import fabric_adjusted_weights
from batcher.kyber.cost.locality import plan_locality_factor
from batcher.kyber.cost.shuffle import net_cost
from batcher.kyber.cost.terms import (
    cache_factor,
    memory_budget,
    merge_io,
    sort_comparisons,
    spill_io,
)
from batcher.kyber.expr_cost import JIT_SPEEDUP, expr_cost, expr_cost_factor
from batcher.kyber.stats.estimator import combine_ndv
from batcher.plan.expr_ir import Col
from batcher.plan.logical import (
    Aggregate,
    Distinct,
    Filter,
    Join,
    Limit,
    LogicalPlan,
    MapBatches,
    Project,
    Scan,
    Sort,
    Union,
    Unnest,
    Window,
)
from batcher.plan.visitor import children

__all__ = ["Cost", "CostCoefficients", "CostModel", "CostWeights"]

# A GPU `map_batches` (model forward pass) is ~100x the per-row cost of a trivial
# column map; the factor is scaled by `(1 + model_memory_gb)` so larger models cost
# more. This makes Kyber treat inference as the pipeline bottleneck and minimize the
# rows reaching it (pushing filters/sampling below the stage).
_GPU_INFERENCE_FACTOR = 100.0

# Seconds per row a *trivial* `map_batches` costs — the rate the `map_row` coefficient stands
# for, and therefore the denominator that turns Core's measured seconds-per-row into the
# relative units the rest of this model works in (`_measured_map_factor`). Sized from the
# threshold `core.udf.strategy` already uses to call a `fn` "light": below `_LIGHT_FN_ROW_
# SECONDS` (5e-8) the cost is dominated by the fixed per-call overhead rather than the work,
# which is exactly the regime `map_row` was fitted in. Keeping the two in step means a `fn`
# Core calls light is one this model prices at ~1.0.
_MAP_ROW_SECONDS_PRIOR = 5e-8


@dataclass(frozen=True, slots=True)
class Cost:
    """A four-axis cost estimate. Axes are kept separate so an SLA objective can
    weight them (latency-bound vs cost-bound) instead of collapsing too early."""

    cpu: float = 0.0
    mem: float = 0.0
    io: float = 0.0
    net: float = 0.0

    def __add__(self, other: Cost) -> Cost:
        return Cost(
            self.cpu + other.cpu,
            self.mem + other.mem,
            self.io + other.io,
            self.net + other.net,
        )

    def total(self, weights: CostWeights | None = None) -> float:
        """Collapse to a single comparable scalar. `mem` is a peak (a max along the
        tree), so it is *not* summed into the scalar here — it gates feasibility,
        not throughput. Default weights treat cpu/io/net as comparable units."""
        # The `net` weight is priced against the node's *measured* fabric where one is
        # readable and the operator has not set it: a shuffled byte on a 400 Gb/s InfiniBand
        # node costs about what a local one does, and on a 10 Gb/s VM it costs sixteen times
        # as much. Unreadable fabric and an explicit setting both keep the configured weight,
        # so single-node ranking is untouched.
        w = fabric_adjusted_weights(weights or active_config().optimizer.cost_weights)
        return w.cpu * self.cpu + w.io * self.io + w.net * self.net


class CostModel:
    """Estimates the cost of a plan, consuming a `CardinalityEstimator` for sizes."""

    def __init__(
        self,
        estimator: CardinalityEstimator,
        coeffs: CostCoefficients | None = None,
        workers: int = 1,
        source_io_factors: list[float] | None = None,
        hardware=None,
        spill_device_factor: float | None = None,
    ) -> None:
        self._est = estimator
        self._c = coeffs or active_config().optimizer.cost_coeffs
        # Per-source multipliers on the cost of a scanned byte, from each source's *measured*
        # read throughput relative to this plan's median source
        # (`metadata.io_stats.relative_read_cost`). `None` — what every caller that does not
        # supply them gets, and what a cold store yields — prices every source alike, exactly
        # as before. See `_source_io_factor`.
        self._io_factors = source_io_factors or []
        # Workers the plan will run across, from `HardwareProfile.worker_count`. `1` — the
        # default every existing caller gets — makes the `net` axis identically zero, so a
        # single-node plan is ranked exactly as it was before that axis was populated.
        self._workers = max(1, int(workers))
        # What a byte of an exchange across this fleet costs relative to a cross-rack byte.
        # Computed once per model rather than per node: it is a property of the cluster and the
        # worker count, neither of which moves while a plan is being optimized, and `net_cost`
        # is called for every candidate the enumerator considers.
        self._locality = plan_locality_factor(hardware, self._workers)
        # The spill threshold this plan's operators will actually meet. The configured budget
        # is sensed on the *driver*; on the usual cluster shape that is a fat head node beside
        # small workers, and a plan ranked against it believes an operator that will spill on
        # every worker does not. Combined with `min`, so a single-node run is unchanged.
        self._budget = memory_budget(getattr(hardware, "memory_bytes", 0) or 0)
        # Last-level cache of the node the operators will actually run on. `0`/absent — a
        # caller with no profile, or a cluster whose workers could not be probed — leaves this
        # `None`, and `cache_factor` then probes this machine exactly as it always did.
        self._cache_bytes: float | None = getattr(hardware, "l3_cache_bytes", 0) or None
        # Device class of the volume this plan's operators will spill *to*. Resolved in this
        # process it describes the driver, which on a cluster spills nothing; the spread across
        # classes is roughly thirtyfold. `""` reads the local volume, as it always did.
        self._storage_class: str = getattr(hardware, "storage_class", "") or ""
        # What a spilled byte costs, when the caller has *measured* it rather than inferring it
        # from the device class. `device_class` resolves a composite device to the slowest
        # class beneath it and reads a transport string to call an NVMe namespace remote, so it
        # errs toward pessimism by construction; `spill_rates.learned_spill_factor` falsifies
        # that from the fleet's own spill history when the history supports it. Resolved once
        # per model — it is a property of the machine, not of a node — and `None` (every caller
        # without a hub) keeps the class lookup each term already does.
        self._spill_factor: float | None = spill_device_factor
        self._cost_cache: dict[int, tuple[LogicalPlan, Cost]] = {}
        # Memoized answer to "does this node's input already sit on an accelerator", keyed by
        # node identity. `op_cost` runs for every candidate the enumerator considers and the
        # answer is a walk of the input subtree, so computing it per call is quadratic on a
        # deep plan. The node is held alongside its answer for the same reason `_cost_cache`
        # holds one: the enumerator prices *transient* nodes (a `replace`d join orientation it
        # then discards), and a freed node's `id` is reused, so a bare id key would hand the
        # next transient node at that address the previous one's verdict.
        self._device_subtree: dict[int, tuple[LogicalPlan, bool]] = {}

    def _rows(self, node: LogicalPlan) -> float:
        return self._est.estimate(node).rows

    def _measured_map_factor(self, node: MapBatches, default: float) -> float:
        """`node`'s cost multiplier from the per-row cost Core measured for its `fn`.

        A CPU `map_batches` was priced at exactly `map_row` — the trivial-column-map rate —
        whatever the `fn` did, so a stage running a hundred microseconds a row was the
        *cheapest* node in its plan and Kyber had no reason to push a selective filter below
        it. The accelerator branch above exists to produce precisely that rewrite, and every
        expensive-but-CPU stage was excluded from it.

        Core already times the `fn` on a sample to size its batches
        (`core.udf.strategy._fn_row_seconds`) and now records it in neutral
        `metadata.udf_stats`; this converts that measurement into the same relative units the
        rest of the model works in, by comparing it against the per-row cost the coefficients
        already assign a map.

        Two bounds, both deliberate. The factor never drops **below** `default`: a UDF
        measured cheaper than the prior is still an opaque Python call the engine cannot
        fuse, and letting it price *under* a projection would start moving filters the wrong
        way on the strength of one sample. And it is capped at the accelerator factor, so a
        pathological measurement (a `fn` timed while the machine was thrashing, a first call
        that paid an import) cannot make one node dominate a plan outright.

        Returns `default` unchanged whenever nothing is measured — a lambda, a first run, a
        cold hub — so this is inert until the loop has actually closed.
        """
        seconds = self._est.udf_row_seconds(node.fn)
        if seconds is None or seconds <= 0.0:
            return default
        prior = _MAP_ROW_SECONDS_PRIOR
        return max(default, min(_GPU_INFERENCE_FACTOR, seconds / prior))

    def expr_factor(self, node: LogicalPlan) -> float:
        """The per-row expression-cost multiplier for `node`'s own work.

        A `Filter` pays for its predicate; a `Project` pays for every column it computes
        (ten regexes cost ten regexes). Every other operator's per-row work is structural,
        not expression-driven, so it carries no multiplier.

        Priced at the *measured* JIT speedup, so an expression the Cranelift tier compiles
        is charged what that tier actually costs. Public because Core stamps this factor
        onto each operator's feedback: `calibration` divides it back out, which is what
        keeps the fitted `filter_row` / `project_row` coefficients a property of the
        engine rather than of whichever expressions a workload happened to contain.

        Args:
            node: The plan node whose own per-row work is being priced.

        Returns:
            A multiplier, 1.0 for operators with no expression cost.
        """
        speedup = self._c.jit_speedup
        if isinstance(node, Filter):
            return expr_cost_factor(node.predicate, speedup)
        if isinstance(node, Project):
            return sum(expr_cost_factor(item.expr, speedup) for item in node.items)
        return 1.0

    def expr_cost(self, expr) -> float:
        """Per-row cost of a scalar expression, at the measured JIT speedup.

        The seam cost-based rules use so they price expressions exactly as the cost model
        does, instead of importing the module-level default speedup.

        A compiled expression keeps one price whatever the speedup, as in `expr_cost_factor`,
        and the speedup moves the interpreted ones around it. The rules compare this with
        fixed costs such as `filter_split_materialize_cost`, so a compiled price that moved
        with the fit made a fit near 1 split conjunctions of plain comparisons.

        Args:
            expr: The scalar expression to price.

        Returns:
            Cost in work-units, where a compiled numeric comparison is `1 / JIT_SPEEDUP`.
        """
        speedup = self._c.jit_speedup
        return expr_cost(expr, speedup) * speedup / JIT_SPEEDUP

    def row_bytes(self, node: LogicalPlan) -> float:
        """Estimated average bytes per output row of `node` — the byte-true width
        the memory/IO axes need. Uses learned per-column widths, falling back to
        the flat `bytes_per_row` coefficient when nothing is measured yet (so
        cold-start cost is unchanged). Public so the SELECTION rule can size
        broadcast eligibility in bytes."""
        return self._est.row_width(node, self._c.bytes_per_row)

    def join_op_cost(self, node: Join) -> Cost:
        """A join's own cost at the orientation the plan will *actually* run.

        `op_cost` prices a join as written — build on the right — because that is exactly
        what the build-side rule needs: it compares the two orientations against each
        other. But that rule runs in SELECTION, *after* JOIN_REORDER, so the reorder was
        ranking orders by the cost of an orientation the physical plan would then flip.
        With `hash_build_row` (2.0) twice `hash_probe_row` (1.0), that is not a rounding
        error: it penalizes every order that happens to put the large table on the right,
        even though SELECTION would have swapped it.

        An inner join is commutative, so its cost is the cheaper of the two build sides —
        which is the one SELECTION will pick. A non-inner join is not commutative and its
        build side is fixed, so it is priced as written.

        **Both orientations go through `_hash_join_cost`**, so they are compared on the same
        formula. They were not: the swap used to adjust `base.cpu` by a build/probe row
        difference that omitted the probe's `cache_factor` while `base.cpu` included it, which
        left the swapped estimate carrying a residue of the *as-written* build side's cache
        residency and none of its own — and it left the `io` axis sized by a build side the
        plan would not build, so a swap that removes a spill was still charged for it. The
        choice between the two was made on that same partial arithmetic. Every one of those
        errors scales with the build side's size, which is the quantity the term exists to
        price.

        Args:
            node: The join to price.

        Returns:
            The join's own cost, excluding its inputs.
        """
        base = self.op_cost(node)
        if node.join_type != "inner":
            return base
        left = self._rows(node.left)
        swapped = self._hash_join_cost(
            build_rows=left,
            build_bytes=self.row_bytes(node.left) * left,
            probe_rows=self._rows(node.right),
            out_rows=self._rows(node),
        )
        # `net` is a property of how much the operator moves across the fleet, which does not
        # depend on which side holds the hash table, so it carries over rather than being
        # recomputed.
        swapped = replace(swapped, net=base.net)
        return swapped if swapped.total() < base.total() else base

    def _hash_join_cost(
        self, build_rows: float, build_bytes: float, probe_rows: float, out_rows: float
    ) -> Cost:
        """A hash join's own local cost at one orientation, from the side that builds.

        The closed form lives here rather than inline in `_local_cost` so the two
        orientations `join_op_cost` chooses between are priced by the *same* function —
        see that method for what went wrong while they were not.

        Args:
            build_rows: Rows of the side the hash table is built over.
            build_bytes: Byte width of that side, which drives memory and spill.
            probe_rows: Rows of the side streamed against the table.
            out_rows: Rows the join emits.

        Returns:
            The join's cpu/mem/io cost, excluding its inputs and the `net` axis.
        """
        c = self._c
        return Cost(
            # Every probe row makes one random access into the build-side hash table, so the
            # table's cache residency multiplies the probe term. This is the term that
            # distinguishes the two orientations of a join between a tiny dimension and a huge
            # fact table by more than their row counts, and it is what makes the enumerator
            # prefer keeping intermediates small rather than merely keeping row counts down.
            cpu=c.hash_build_row * build_rows
            + c.hash_probe_row * probe_rows * cache_factor(build_bytes, self._cache_bytes)
            + c.output_row * out_rows,
            mem=build_bytes,
            # A build side past the memory budget partitions to disk and reads both sides
            # back — the grace-hash fallback. Costing it at zero made a plan that spills
            # look identical to one that does not.
            io=spill_io(build_bytes, self._budget, self._storage_class, self._spill_factor),
        )

    def op_cost(self, node: LogicalPlan) -> Cost:
        """Cost of `node` itself, excluding its inputs.

        A `Join` is priced **as written** (build on the right). Join *ordering* should use
        `join_op_cost`, which prices the orientation SELECTION will choose; the build-side
        rule needs this one, since it compares the orientations against each other.

        The `net` axis is stamped on afterwards rather than woven into each closed form,
        because "how much does this operator move across the cluster" is a question about
        the *fleet* and not about the operator's algorithm — and because it is identically
        zero on a single worker, which keeps every existing ranking bit-for-bit unchanged.

        Args:
            node: The plan node to price.

        Returns:
            The node's own four-axis cost, excluding its inputs.
        """
        local = self._local_cost(node)
        if self._workers <= 1:
            return local
        net = net_cost(
            node,
            self._rows,
            self.row_bytes,
            self._workers,
            self._locality,
            self._est.estimate,
        )
        if net > 0.0 and self._device_resident(node):
            net *= self._device_net_factor()
        return replace(local, net=net)

    @staticmethod
    def _device_stage(node: LogicalPlan) -> bool:
        """Whether `node` is a stage whose output is produced on an accelerator.

        The same test `_local_cost` applies when it charges a forward pass at
        `_GPU_INFERENCE_FACTOR`: any accelerator, not only an NVIDIA one, since a TPU,
        Trainium, or Gaudi stage carries `num_gpus == 0` plus a custom resource.

        Args:
            node: The plan node to test.

        Returns:
            `True` for an accelerator-bound `MapBatches`, `False` for everything else.
        """
        return isinstance(node, MapBatches) and bool(
            node.num_gpus > 0 or getattr(node, "resources", ())
        )

    def _device_resident(self, node: LogicalPlan) -> bool:
        """Whether the bytes `node` shuffles start on an accelerator rather than in host memory.

        True when an accelerator-bound stage sits anywhere beneath `node`, because nothing
        between such a stage and this one brings the data back to the host: the operators that
        would (a spill, a collect) are not plan nodes. This is deliberately the *subtree* test
        and not "is my direct input a device stage" — a filter or a projection between the
        forward pass and the exchange does not move the data off the board.

        Args:
            node: The plan node being priced.

        Returns:
            `True` when a device stage is beneath `node`, `False` otherwise — including for
            every plan with no accelerator stage at all, which is what keeps a CPU-only
            ranking bit-for-bit unchanged and never reads a device's wires.
        """
        cached = self._device_subtree.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        answer = any(self._device_stage(c) or self._device_resident(c) for c in children(node))
        self._device_subtree[id(node)] = (node, answer)
        return answer

    @staticmethod
    def _device_net_factor() -> float:
        """How much more a byte shuffled off a device costs than the `net` weight charges.

        Delegates to `kyber.gpu.exchange.device_net_factor`, which owns device pricing and
        memoizes the probe. Imported lazily so a CPU-only optimization never reaches the
        accelerator modules at all.

        Returns:
            The multiplier, `1.0` when the device's wires are unreadable.
        """
        from batcher.kyber.gpu.exchange import device_net_factor

        return device_net_factor()

    def _source_io_factor(self, source_id: int) -> float:
        """What a byte scanned from this source costs, relative to the plan's median source.

        A byte read from a cold object store and a byte read from the page cache are the same
        byte to the `io` axis, and they are two orders of magnitude apart in reality. When a
        plan joins one of each, the comparison the cost model exists to make — which side to
        build, which to broadcast, which order to join in — is made between two numbers that
        differ only by row count. This is the measured correction to that, and its baseline is
        the plan's own median source, so it can only change a *ranking* and never re-scale the
        `io` axis against `cpu`.

        `1.0` for an unmeasured source, a source id outside the supplied list, or a caller that
        supplied none at all — so a cold store and every existing construction site rank plans
        exactly as they did.
        """
        if 0 <= source_id < len(self._io_factors):
            return self._io_factors[source_id]
        return 1.0

    def _local_cost(self, node: LogicalPlan) -> Cost:
        """`op_cost` without the `net` axis — the cpu/mem/io an operator costs on one node."""
        c = self._c
        out_rows = self._rows(node)

        if isinstance(node, Scan):
            io = self.row_bytes(node) * out_rows * self._source_io_factor(node.source_id)
            return Cost(cpu=c.scan_row * out_rows, io=io)

        if isinstance(node, Filter):
            in_rows = self._rows(node.input)
            # A predicate is not a unit of work: `x > 5` compiles to a vector compare,
            # `regexp_matches(s, ...)` runs an automaton per row. Scaling by the
            # expression's relative cost is what lets the optimizer prefer evaluating
            # the cheap, selective conjunct first (see `split_expensive_filter`).
            return Cost(cpu=c.filter_row * in_rows * self.expr_factor(node))

        if isinstance(node, Project):
            # A projection's cost is the sum over the columns it computes: ten regexes
            # cost ten regexes, not one `project_row`.
            return Cost(cpu=c.project_row * out_rows * self.expr_factor(node))

        if isinstance(node, MapBatches):
            # A GPU model forward pass is orders of magnitude costlier per row than a
            # trivial column map, and scales with model size. Costing it as the
            # bottleneck it is makes Kyber prefer to filter/sample *before* inference
            # (predicate pushdown below a map stage) — the key win for AI pipelines.
            # Any accelerator, not just a GPU. Ray reports NVIDIA/AMD/Intel/MetaX as the `GPU`
            # resource; a TPU, Trainium, or Gaudi stage carries `num_gpus == 0` plus a custom
            # resource instead. Gating on `num_gpus` alone therefore costed those stages as a
            # *trivial column map* — the cheapest node in the plan — so Kyber had no reason to
            # push a filter below them, losing exactly the optimization this factor exists to
            # produce on precisely the hardware whose forward pass is most expensive.
            factor = 1.0
            if node.num_gpus > 0 or getattr(node, "resources", ()):
                factor = _GPU_INFERENCE_FACTOR * (1.0 + node.model_memory_gb)
            else:
                factor = self._measured_map_factor(node, factor)
            return Cost(cpu=c.map_row * out_rows * factor)

        if isinstance(node, Aggregate):
            in_rows = self._rows(node.input)
            # Hash-aggregate: build over the input; state size ~ number of groups. Every input
            # row performs one random access into that state, so the table's cache residency
            # multiplies the whole build term — a two-group aggregate and a 200-million-group
            # aggregate are not the same operator, and only the second is memory-bound.
            state_bytes = self.row_bytes(node) * out_rows
            return Cost(
                cpu=c.hash_build_row * in_rows * cache_factor(state_bytes, self._cache_bytes)
                + c.output_row * out_rows,
                mem=state_bytes,
                io=spill_io(state_bytes, self._budget, self._storage_class, self._spill_factor),
            )

        if isinstance(node, Sort):
            n = max(1.0, self._rows(node.input))
            heap = min(node.limit, n) if node.limit else n
            state_bytes = self.row_bytes(node) * heap
            return Cost(
                cpu=c.sort_row * sort_comparisons(n, heap),
                mem=state_bytes,
                # An out-of-core sort rewrites its runs once per merge pass, and the pass count
                # grows only logarithmically in how far over budget it is.
                io=merge_io(state_bytes, self._budget, self._storage_class, self._spill_factor),
            )

        if isinstance(node, Join):
            build = self._rows(node.right)  # right is the build side by convention
            probe = self._rows(node.left)
            # NOTE: the output term is deliberately **row**-based, not `rows x width`.
            #
            # The gather really does cost `rows x width` (measured: one join at fixed
            # cardinality takes 12.1 ms carrying two payload columns and 19.8 ms carrying
            # seven), so charging for width looks obviously right — and it was tried. It made
            # TPC-H *worse*: 1.47x -> 1.58x against DuckDB in the same run, because
            # `row_bytes` of an intermediate is itself an estimate, and feeding that
            # uncertainty into the join enumerator's ranking moved more plans the wrong way
            # than the right way. The width signal is real but the width *estimate* is not
            # yet good enough to rank on; it belongs here once intermediate widths are
            # measured rather than inferred. Recorded so it is not "fixed" again blind.
            # Hash table is built over the right side, so its byte width drives mem and io.
            return self._hash_join_cost(
                build_rows=build,
                build_bytes=self.row_bytes(node.right) * build,
                probe_rows=probe,
                out_rows=out_rows,
            )

        if isinstance(node, Distinct):
            in_rows = self._rows(node.input)
            state_bytes = self.row_bytes(node) * out_rows
            return Cost(
                cpu=c.distinct_row * in_rows * cache_factor(state_bytes, self._cache_bytes),
                mem=state_bytes,
                io=spill_io(state_bytes, self._budget, self._storage_class, self._spill_factor),
            )

        if isinstance(node, Window):
            in_rows = self._rows(node.input)
            # Partition + order ≈ a sort, but only *within* each partition: `p` partitions of
            # `n/p` rows cost `n·log2(n/p)` comparisons, not `n·log2(n)`. The difference is the
            # whole point of partitioning — a `PARTITION BY user_id` over a million users sorts
            # runs of a handful of rows each, and costing it as one global sort made the
            # optimizer treat the cheapest window in the workload as its most expensive
            # operator.
            per_partition = max(1.0, in_rows / self._window_partitions(node, in_rows))
            return Cost(
                cpu=c.sort_row * in_rows * max(1.0, math.log2(max(2.0, per_partition))),
                mem=self.row_bytes(node) * in_rows,
            )

        if isinstance(node, Unnest):
            # Explode is stateless and row-wise, but it *emits* the fanned-out rows: the
            # cost is per output row, not per input row. Costing it at zero would let
            # Kyber move an explode below a filter or ahead of an inference stage, where
            # it multiplies the rows that stage must pay for.
            return Cost(cpu=c.project_row * out_rows)

        if isinstance(node, Union):
            if not node.distinct:
                return Cost(cpu=c.union_row * out_rows)
            # `UNION` (as opposed to `UNION ALL`) deduplicates, which is a hash build over
            # every concatenated row — the same work a `Distinct` does, and nothing like the
            # streaming concatenation it was priced as.
            in_rows = sum(self._rows(i) for i in node.inputs)
            state_bytes = self.row_bytes(node) * out_rows
            return Cost(
                cpu=c.union_row * in_rows
                + c.distinct_row * in_rows * cache_factor(state_bytes, self._cache_bytes),
                mem=state_bytes,
                io=spill_io(state_bytes, self._budget, self._storage_class, self._spill_factor),
            )

        if isinstance(node, Limit):
            return Cost(cpu=c.project_row * out_rows)

        return Cost()

    def _window_partitions(self, node: Window, in_rows: float) -> float:
        """How many partitions a window's `PARTITION BY` cuts its input into.

        Read from the estimator's propagated distinct counts, through the same damped
        combiner every other distinct-combination question uses, so the cost model and the
        cardinality estimator cannot disagree about how many partitions there are. Falls back
        to a single partition when the keys' distinct counts are unmeasured — the conservative
        direction, since that reproduces the previous global-sort cost.
        """
        if not node.partition_keys:
            return 1.0
        stats = self._est.estimate(node.input)
        per_key = []
        for key in node.partition_keys:
            stat = stats.columns.get(key.name) if isinstance(key, Col) else None
            if stat is None or not stat.ndv or stat.ndv <= 0:
                return 1.0
            per_key.append(float(stat.ndv))
        return max(1.0, min(combine_ndv(per_key, in_rows), in_rows))

    def cost(self, node: LogicalPlan) -> Cost:
        """Total cost of the subtree rooted at `node` (this op + all inputs).

        `mem` accumulates as the max single-operator peak rather than the sum:
        breakers run at different times, so peak memory is the tallest, not the
        total. cpu/io/net sum (they're throughput work).

        Memoized by node identity for this model's lifetime, exactly as the estimator memoizes
        its own answers and for the same reason: a plan is immutable while it is being
        optimized, but every cost-based rule asks for the cost of overlapping subtrees, so an
        un-memoized recursion re-walks the whole tree once per node and makes planning
        quadratic in plan size. The entry holds a strong reference to its keyed node so a
        freed node's reused `id()` cannot produce a stale hit.
        """
        cached = self._cost_cache.get(id(node))
        if cached is not None and cached[0] is node:
            return cached[1]
        result = self._cost_uncached(node)
        self._cost_cache[id(node)] = (node, result)
        return result

    def _cost_uncached(self, node: LogicalPlan) -> Cost:
        own = self.op_cost(node)
        child_costs = [self.cost(child) for child in children(node)]
        summed = own
        peak_mem = own.mem
        for cc in child_costs:
            summed = summed + cc
            peak_mem = max(peak_mem, cc.mem)
        return replace(summed, mem=peak_mem)
