"""Learned per-family memory model — turn measured `m_peak_bytes` into sizing.

The headline gap this closes: Core records each operator's *actual* peak memory
(`OperatorFeedback.m_peak_bytes`) into the MetadataHub's `op_stats`, but every
Carbonite sizing decision — admission, spill, reservation, per-task grant, morsel —
sizes from Kyber's PLAN ESTIMATE alone and never consults what the operator really
used. This module is the memory analog of `kyber.calibration` (which fits cost
coefficients from the same `op_stats`): it fits a per-operator-family **bytes-per-
input-row** figure from the measured peaks, so a decision can *blend* the plan
estimate toward measured reality.

Why a per-row ratio, not an absolute peak. A family's absolute peak depends on the
query's size (a 1M-row aggregate peaks far above a 10-row one), so replaying a stored
absolute byte figure onto a differently-sized plan would be wrong — exactly the
mistake `kyber.learning` avoids by learning filter *selectivity* (a ratio) rather
than an absolute row count. `bytes_per_row = quantile(m_peak_bytes / n_input)` is
size-general: multiply by *this* plan's estimated input rows to get a learned peak. The
quantile is deliberately an *upper* one rather than the median — see `_FOOTPRINT_QUANTILE`
for why a median is the wrong statistic for a one-sided safety quantity.

Everything here is pure and best-effort: it reads the hub, returns numbers, decides
nothing, and any failure or a cold store falls back to the caller's plan estimate so
a first run is byte-for-byte unchanged. Results never depend on it — only *how much
memory a decision reserves / when it spills / how big a morsel is*, which are
performance and scheduling, never correctness.
"""

from __future__ import annotations

import dataclasses
import math
import weakref
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from batcher._internal.logging import note_suppressed
from batcher._internal.mathx import blend, clamp_factor
from batcher.config import Config, active_config
from batcher.metadata import MetadataHub
from batcher.metadata.hardware_scope import local_or_planned_fingerprint

__all__ = ["LearnedMemoryModel", "learned_memory_model"]

# Which quantile of the measured per-row footprints becomes the family's figure.
#
# The median was the obvious first choice and is the wrong statistic for this quantity.
# Memory sizing is one-sided: over-provisioning costs a little headroom, under-provisioning
# costs the process. A median is by construction exceeded by half the runs, so fitting the
# median means every second execution of a family reserves less than it turned out to need
# — and the ones that exceed it are exactly the large, skewed, or wide-row runs that OOM.
# A high quantile keeps the same size-generality (it is still a per-row ratio) while
# landing above the bulk of the distribution.
#
# 0.8 rather than 0.95: the samples are few (a family may have ten), the tail of a memory
# distribution is fat and noisy, and `blend_peak` already clamps the result to within
# `cost_calibration_clamp`x of the plan estimate. Chasing a far tail on ten samples fits
# noise; P80 moves the fit off the coin-flip without doing that. Spill volume uses the same
# quantile, where over-estimating shards into more, smaller buckets — also the safe side.
_FOOTPRINT_QUANTILE = 0.8


def _upper_quantile(values: Sequence[float], q: float = _FOOTPRINT_QUANTILE) -> float:
    """The `q`-quantile of `values` by linear interpolation between order statistics.

    The R type-7 / `numpy.percentile` definition, written out because this module is on the
    per-query path and must not pull numpy in for one number. For a single sample it is
    that sample; for two it interpolates, so a family with the minimum sample count still
    gets a figure that moves smoothly as evidence arrives rather than jumping between
    order statistics.

    Args:
        values: The measurements, in any order. Must be non-empty.
        q: The quantile in ``[0, 1]``.

    Returns:
        The interpolated quantile.
    """
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = math.floor(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    mixed = ordered[low] * (1.0 - frac) + ordered[high] * frac
    # Clamped to the two order statistics it interpolates between. `a*(1-f) + b*f` is not
    # exactly bounded by `[a, b]` in floating point — for a == b it can land one ulp
    # outside — so without this the "quantile" of a constant sample can exceed every value
    # in it. A per-row memory figure above every measurement is a small error that feeds
    # straight into a byte budget, and it makes the function's own contract untrue.
    return min(max(mixed, ordered[low]), ordered[high])


# LogicalPlan node-class names (`PhysicalOp.kind`, e.g. "Aggregate", "Join") vs the
# native `ExecMetrics` tags feedback is recorded under (e.g. "aggregate", "hash_join").
# Both are normalized to one canonical family so a plan op finds the stats its own
# execution recorded.
_KIND_ALIASES = {"join": "hash_join"}


def _canonical_kind(kind: str) -> str:
    """Canonical memory-family key for a plan-op or feedback `kind` (case/alias-folded)."""
    k = kind.lower()
    return _KIND_ALIASES.get(k, k)


# Re-fit the model only after this many new feedback rows accrue (the hub version bumps
# once per recorded operator), mirroring `kyber.calibration._RECALIBRATE_AFTER`: a
# per-row memory figure barely moves with one more sample among many, so reuse the fit
# rather than re-scanning the whole `op_stats` history on every query. Staleness only
# affects *sizing*, never results, so a slightly old fit is safe.
_REFIT_AFTER = 64

# ...and, past that floor, after new rows reach this fraction of the history already fitted.
# "Barely moves with one more sample among many" is a statement about the *ratio*, so a fixed
# count is right only at one history size: a TPC-H q8 records ~40 operators, so 64 rows meant
# a refit on every other query — 3.5% of a warm q8, sampled — long after thousands of rows
# had settled every figure. Refitting once the new rows are an eighth of the old keeps a cold
# store responsive (64 rows) and a warm one cheap.
_REFIT_FRACTION = 8

# Per-hub memo, keyed weakly so a dropped hub (a test reset) evicts its entry. Value is
# `(version, fingerprint, model)`: reused while the hub absorbed no new feedback and the
# relevant config is unchanged.
_MODEL_CACHE: weakref.WeakKeyDictionary[MetadataHub, tuple[int, tuple, LearnedMemoryModel]] = (
    weakref.WeakKeyDictionary()
)

# Per-hub memo of the *derived* per-row samples behind the fit, keyed weakly alongside
# `_MODEL_CACHE`. Maps operator kind -> `_KindSamples`; see `_derive_samples` for why the
# derivation is incremental rather than a fresh pass over the whole bucket.
_SAMPLE_CACHE: weakref.WeakKeyDictionary[MetadataHub, dict[str, _KindSamples]] = (
    weakref.WeakKeyDictionary()
)


@dataclass(frozen=True, slots=True)
class LearnedMemoryModel:
    """Measured bytes-per-input-row per operator family, with plan-estimate blending.

    Built by `learned_memory_model` from the hub's `op_stats`. `bytes_per_row`
    returns the measured per-row footprint of a family (or `None` when too few
    samples), and `blend_peak` mixes a plan's per-operator byte estimate toward the
    measured reality, clamped so a noisy measurement can never wildly move sizing.
    Cold (no hub / no samples) → every method defers to the caller's plan estimate,
    so a first run is unchanged.
    """

    _bytes_per_row: dict[str, float]
    _alpha: float
    _clamp: float
    _row_bytes: int
    # Measured out-of-core spill volume per input row per family (from `spill_bytes`), for
    # the families that actually spilled. Sizes spill partitions from the volume that really
    # goes to disk, which is smaller than the total working-set `peak` the plan otherwise
    # shards on. Empty until a family has spilled enough times to fit.
    _spill_per_row: dict[str, float]
    # The cardinality placeholder Kyber stamps on an operator it could not size
    # (`optimizer.cardinality.unknown_rows`, ~1e12). `predicted_spill_bytes` must reject an
    # `est_rows` at or above it rather than multiply a per-row figure by the sentinel.
    # Defaults to 0.0 — "no sentinel supplied, so trust no estimate" — which makes a model
    # built without it fall back to the caller's peak-based sizing, per this module's
    # contract that anything unlearned defers to the plan estimate.
    _unknown_rows: float = 0.0
    # The widest learned per-row footprint across every family. Derived in `__post_init__`
    # rather than passed in, so it cannot disagree with `_bytes_per_row`: it is a *fact
    # about* that dict, and a constructor argument would be one more thing every builder
    # (and every test double) has to remember to keep consistent.
    #
    # It is precomputed at all because `max_bytes_per_row(None)` is asked once per credit
    # grant and once per adaptive flow-control round — the shuffle's per-fetch path — where
    # rescanning the dict is a linear pass to recover a constant of the fit.
    _widest_bytes_per_row: float | None = dataclasses.field(init=False, default=None)
    # Measured bytes per *output* row per family (`result_bytes / n_actual`): how wide a row
    # flowing out of the operator is, as opposed to how much state it held per input row.
    # See `max_row_width`, the one reader.
    _row_width: dict[str, float] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        positive = [w for w in self._bytes_per_row.values() if w > 0]
        object.__setattr__(self, "_widest_bytes_per_row", max(positive) if positive else None)

    def bytes_per_row(self, kind: str) -> float | None:
        """Measured peak bytes per input row for `kind`'s family, or `None` if unlearned."""
        return self._bytes_per_row.get(_canonical_kind(kind))

    def spill_bytes_per_row(self, kind: str) -> float | None:
        """Measured spill volume per input row for `kind`'s family, or `None` if it never
        spilled enough to fit. The size-general basis for predicting a plan's spill volume."""
        return self._spill_per_row.get(_canonical_kind(kind))

    def _est_input_rows(self, op: object) -> float:
        """The op's estimated row count: Kyber's own figure when usable, else recovered.

        Kyber already publishes the exact estimate at `properties.est_rows` (`annotate.py`),
        so prefer it. The fallback divides the peak-byte bound back out by `row_bytes`, which
        is only correct when the plan sized that op with the *flat* default width — since
        `annotate` moved to a byte-true `row_width`, inverting with the flat constant is off
        by `row_width / row_bytes`, an order of magnitude on the wide payloads (blobs,
        embeddings) `row_width` exists to model. It is kept solely for objects that carry
        bounds but no properties (bare-sized test doubles, as in `plan_peak`).

        Returns `0.0` for an operator Kyber could not size: `est_rows` at or above the
        `unknown_rows` placeholder is a sentinel, not a count, and multiplying a per-row
        figure by ~1e12 would swamp the total. A NaN `est_rows` is the field's *unset*
        default (`PlanProperties`), not an estimate of zero, so it falls through to the
        recovered figure rather than silently contributing nothing.
        """
        props = getattr(op, "properties", None)
        rows = getattr(props, "est_rows", None) if props is not None else None
        if rows is not None and not math.isnan(rows):
            return float(rows) if 0.0 <= rows < self._unknown_rows else 0.0
        # Recovering rows from the byte bound: divide by the width the plan actually sized
        # with (`row_size`) when it published one, and only fall back to the flat
        # `row_bytes` default when it did not — inverting a learned width with the flat
        # constant is wrong by exactly their ratio.
        width = getattr(props, "row_size", None) if props is not None else None
        divisor = float(width) if width is not None and width == width and width > 0 else 0.0
        if divisor <= 0.0:
            divisor = float(self._row_bytes)
        if divisor <= 0.0:
            return 0.0
        return op.bounds.m_max_bytes / divisor  # type: ignore[attr-defined]

    def predicted_spill_bytes(self, plan_ops: object) -> int:
        """Predicted total out-of-core spill volume for `plan_ops`, or `0` if unlearned.

        For each op with a learned spill-per-row, multiply by that op's estimated **input**
        rows and sum. `0` when no op's family has a spill history — the caller then keeps its
        peak-based sizing.

        **Input rows, because that is the basis the coefficient was fitted against.**
        `_derive_samples` divides a measured `spill_bytes` by `_memory_basis_rows`, which is
        the operator's input rows (plus a join's build side). This multiplied it back by
        `est_rows`, which `annotate_ops` stamps with the operator's *output* cardinality —
        so the two ends of the model disagreed by exactly the operator's selectivity. On the
        shape that spills most, a high-reduction aggregate, that is orders of magnitude in
        the under-predicting direction: 1e9 rows folding to 1e3 groups predicted a
        millionth of the volume it wrote, and spill scratch, bucket counts and the grace
        recursion were all sized from it. A fan-out join errs the other way.

        An operator's input rows are its children's estimated output rows, which the plan
        already carries — `PhysicalOp.inputs` names them — so nothing new has to be
        measured or published. A leaf (a scan, or an op whose inputs are not in this list)
        falls back to its own estimate, which is what a source's input rows are.
        """
        ops = list(plan_ops)  # type: ignore[call-overload]
        by_id = {getattr(op, "op_id", None): op for op in ops}
        total = 0.0
        for op in ops:
            spr = self.spill_bytes_per_row(getattr(op, "kind", ""))
            if spr is None:
                continue
            total += spr * self._est_basis_rows(op, by_id)
        return int(total)

    def est_basis_rows(self, op: object, by_id: dict) -> float:
        """`_est_basis_rows` as a public read, for a caller walking a plan's operators.

        `memory.estimator` blends each operator separately and needs the same basis this
        module fits against, so the resolution lives here rather than being restated there.
        """
        return self._est_basis_rows(op, by_id)

    def _est_basis_rows(self, op: object, by_id: dict) -> float:
        """The op's estimated input rows — the basis its per-row coefficients were fitted on.

        Summed over the op's children's estimated output rows, which is exactly what
        `_memory_basis_rows` measures on the recording side (a join's probe plus its build).
        Falls back to the op's own estimate for a leaf, for an op whose inputs are not in
        the list handed over, or when no child could be sized — the pre-existing reading,
        and the right one for a scan.
        """
        rows = 0.0
        resolved = False
        for child_id in getattr(op, "inputs", ()) or ():
            child = by_id.get(child_id)
            if child is None:
                continue
            child_rows = self._est_input_rows(child)
            if child_rows > 0.0:
                rows += child_rows
                resolved = True
        return rows if resolved else self._est_input_rows(op)

    def max_bytes_per_row(self, kinds: Iterable[str] | None = None) -> float | None:
        """The widest measured per-row footprint, or `None` if nothing is learned.

        The morsel byte-budget cap uses this: a workload whose rows proved wide should keep
        a tighter row-count so its true byte working set stays bounded. `kinds` restricts the
        max to *this plan's* operator families (canonical or plan-class names), so a narrow
        scan-only plan is not throttled by an unrelated wide aggregate measured in an earlier
        query; `None` (the default) keeps the global widest, unchanged."""
        if kinds is None:
            return self._widest_bytes_per_row
        wanted = {_canonical_kind(k) for k in kinds}
        widths = [w for k, w in self._bytes_per_row.items() if k in wanted and w > 0]
        return max(widths) if widths else None

    def max_row_width(self, kinds: Iterable[str] | None = None) -> float | None:
        """The widest measured *output* row among `kinds`' families, or `None` if unlearned.

        The quantity a morsel's row cap needs. A morsel holds rows, and a row's width is what
        the operator emits per row, not the state it held per input row. The two differ by
        the operator's fan-out: TPC-DS q59's store join held 125 MB for 2,190 input rows, a
        57 KB-per-row footprint that is right for sizing the join and wrong for sizing the
        morsels around it, which it cut to 173 rows. Its output rows are 157 bytes. A wide
        payload (an embedding, a decoded image) is wide in the output too, so this still sees
        what the cap exists for.
        """
        wanted = None if kinds is None else {_canonical_kind(k) for k in kinds}
        widths = [
            w for k, w in self._row_width.items() if w > 0 and (wanted is None or k in wanted)
        ]
        return max(widths) if widths else None

    def blend_peak(
        self,
        kind: str,
        plan_estimate: int,
        row_size: float | None = None,
        input_rows: float | None = None,
    ) -> int:
        """Blend a plan's per-operator peak-byte estimate toward the measured reality.

        The plan sized the operator at roughly `rows x row_size` bytes; the learned
        `bytes_per_row` is what the family actually used per row. Their ratio rescales the
        estimate to measured reality (size-general — it multiplies *this* plan's own
        estimate), exp-smoothed toward the measurement by `alpha` and clamped to within
        `clamp`x of the estimate so timing/measurement noise can't produce a degenerate
        size. Returns the plan estimate unchanged when the family is unlearned; when the
        plan could not size the op (`plan_estimate <= 0`) there is nothing to rescale,
        so it also abstains (an unsized op stays unsized — conservative).

        **`row_size` is the width the plan actually sized with**, and passing it is what
        makes the ratio mean anything. This divided by the flat `optimizer.row_bytes`
        default instead, which stopped being the width `annotate` uses once it moved to a
        byte-true `row_width` — so the rescale was wrong by exactly `row_size / row_bytes`.
        That is one to two orders of magnitude on the wide payloads `row_width` exists to
        model (embeddings, blobs, images), in the direction that *inflates* the estimate:
        every such operator blew straight through to the `clamp` ceiling the moment its
        family was learned, and queries that fit were routed out-of-core. It is the same
        mistake `_est_input_rows` above already documents and avoids, one method apart.

        **`input_rows` is the basis the coefficient was fitted on, and supplying it is what
        makes the measurement mean what it says.** `bytes_per_row` is bytes per *input* row
        (`_memory_basis_rows` on the recording side divides by the operator's input rows,
        plus a join's build side). Recovering a row count from `plan_estimate / row_size`
        instead recovers the operator's **output** rows, which `annotate_ops` is what sizes
        the estimate — so the two ends of the model disagreed by exactly the operator's
        selectivity. That is systematic rather than noisy, and it points the wrong way on
        the shape that matters: a high-reduction aggregate's measured footprint was rescaled
        *down* by its reduction ratio, so the more a family folds its input, the more this
        under-sized it. The clamp bounds the damage, and does not remove it.

        Without `input_rows` the older reading is kept, because it is the only one available
        to a caller holding an operator with no plan around it.

        Args:
            kind: The operator's family name.
            plan_estimate: The peak bytes Kyber sized this operator at.
            row_size: The per-row width that estimate was built from
                (`PlanProperties.row_size`). `None` falls back to `optimizer.row_bytes`,
                which is right only for a plan that sized with the flat default — a bare
                test double, or an operator that published no width.
            input_rows: The operator's estimated input rows, when the caller can resolve
                them from the plan. `None` recovers a row count from the estimate instead,
                which reads the output count.

        Returns:
            The blended peak in bytes.
        """
        bpr = self.bytes_per_row(kind)
        if bpr is None or plan_estimate <= 0:
            return plan_estimate
        if input_rows is not None and math.isfinite(input_rows) and input_rows > 0.0:
            measured = bpr * float(input_rows)
            blended = blend(plan_estimate, measured, self._alpha)
            return int(clamp_factor(blended, plan_estimate, self._clamp))
        assumed = float(row_size) if row_size is not None and row_size > 0 else self._row_bytes
        if assumed <= 0:
            return plan_estimate
        measured = plan_estimate * (bpr / assumed)
        blended = blend(plan_estimate, measured, self._alpha)
        return int(clamp_factor(blended, plan_estimate, self._clamp))


#: The most an operator's measured RSS growth may exceed its own Arrow working set before the
#: excess is taken to be someone else's. Fragmentation and transient scratch are real and are
#: why RSS is read at all (see `_attributable_peak`), but they are a multiple of what the
#: operator holds, not an unbounded quantity.
_RSS_ATTRIBUTION_FACTOR = 4.0


def _attributable_peak(row: dict) -> float:
    """The peak bytes an operator can be charged with: its working set, plus bounded RSS.

    The true peak is the greater of the Arrow working-set estimate (`m_peak_bytes`) and the
    measured growth of the process's RSS high-water (`peak_rss_bytes`), because RSS captures
    transient scratch, allocator fragmentation and off-pool buffers the estimate cannot see.
    But RSS is a *process* high-water and operators run concurrently, so its growth during one
    operator is not that operator's alone. A 12-row dimension scan that happened to run while
    a fact join built its table was charged the join's gigabyte: divided by 12 input rows it
    became a family width of tens of megabytes, the morsel budget cut TPC-DS q77's shared
    subplan to 19-row morsels, and the query ran 62 -> 605 ms, getting worse each run as the
    polluted samples accumulated. RSS may therefore raise the charge to at most
    `_RSS_ATTRIBUTION_FACTOR` times the operator's own working set; beyond that the growth
    belongs to whatever else was running.
    """
    arrow = float(row.get("m_peak_bytes", 0) or 0.0)
    rss = float(row.get("peak_rss_bytes", 0) or 0.0)
    return max(arrow, min(rss, _RSS_ATTRIBUTION_FACTOR * arrow))


def _memory_basis_rows(row: dict) -> float:
    """The row count an operator's peak memory actually scales with.

    For a **join** that is `probe + build`: this is a batch engine, so a join materializes
    *both* inputs, and `m_peak_bytes` accounts for both. `n_input` now reports the probe
    side alone (so the join's `selectivity` is a meaningful fan-out), so dividing the
    two-sided peak by it would produce a bytes-per-row that grows with the build side.

    For every other family the input rows are the basis. A row persisted before `n_input`
    existed reconstructs them from `n_actual / selectivity`, the inverse of how selectivity
    was recorded.
    """
    n_in = row.get("n_input") or row.get("rows_in") or 0
    if not n_in:
        out = float(row.get("n_actual", 0) or 0.0)
        sel = float(row.get("selectivity", 0.0) or 0.0)
        n_in = out / sel if sel > 0.0 else out
    return float(n_in) + float(row.get("n_build") or 0)


@dataclass(slots=True)
class _KindSamples:
    """One operator kind's derived per-row footprints, and the prefix they came from.

    `anchor` is the bucket's first row *object* at derivation time, held by strong
    reference on purpose: comparing it with `is` is what makes "the prefix I already
    derived is still the prefix of this bucket" a sound test. An `id()` comparison would
    not be — a trimmed-away row can be freed and its address reused by a later row, which
    would silently accept a stale sample list.
    """

    anchor: object
    consumed: int
    footprints: list[float]
    spills: list[float]
    widths: list[float]


def _derive_samples(rows: list[dict], prior: _KindSamples | None) -> _KindSamples:
    """This kind's per-row footprint samples, extending `prior` rather than re-deriving.

    `op_stats` buckets are append-mostly: a refit sees ~`_REFIT_AFTER` new rows against a
    bucket the hub caps at a few thousand, and a row's derived sample never changes once
    written. Re-deriving the whole bucket each time therefore did O(history) float work to
    learn O(64) new facts, and it was the dominant term in the fit — measured at 4.16 ms of
    a 4.76 ms refit over two 4,000-row buckets, or ~215-300 us on *every* query once
    amortized across the refit interval. Extending the prior derivation makes a steady-state
    refit proportional to the new rows instead.

    Falls back to a full derivation whenever the prefix is not provably intact (a cold
    cache, or a bucket the hub trimmed from the front), so the samples are always exactly
    what a from-scratch pass would produce.

    The reused prefix is **copied, not extended in place.** `execution.max_concurrent_queries`
    lets several queries run in one process, so two threads can refit the same hub at once;
    appending to the cached lists would let them both extend the same object and double-count
    every new row. Copying keeps each caller's derivation private, and the loser of a race on
    the cache dict merely discards a result that was equally correct. The copy is O(bucket)
    but it is a list-of-floats memcpy rather than O(bucket) dict lookups and float
    conversions — tens of microseconds against the 4.8 ms it replaces.
    """
    if (
        prior is not None
        and prior.consumed <= len(rows)
        and (prior.consumed == 0 or (rows and rows[0] is prior.anchor))
    ):
        start = prior.consumed
        footprints, spills = list(prior.footprints), list(prior.spills)
        widths = list(prior.widths)
    else:
        start, footprints, spills, widths = 0, [], [], []
    for r in rows[start:]:
        # The true peak is the greater of the Arrow working-set estimate and the measured
        # process RSS high-water (`peak_rss_bytes`): the latter captures transient scratch,
        # allocator fragmentation, and off-pool buffers the estimate cannot see, so fitting
        # against the max sizes admission/spill against reality and never under-provisions.
        peak = _attributable_peak(r)
        basis = _memory_basis_rows(r)
        if peak > 0.0 and basis > 0.0:
            footprints.append(peak / basis)
        spill = float(r.get("spill_bytes", 0) or 0.0)
        if spill > 0.0 and basis > 0.0:
            spills.append(spill / basis)
        emitted = float(r.get("result_bytes", 0) or 0.0)
        out_rows = float(r.get("n_actual", 0) or 0.0)
        if emitted > 0.0 and out_rows > 0.0:
            widths.append(emitted / out_rows)
    return _KindSamples(
        anchor=rows[0] if rows else None,
        consumed=len(rows),
        footprints=footprints,
        spills=spills,
        widths=widths,
    )


def _fit(hub: MetadataHub, cfg: Config) -> LearnedMemoryModel:
    """Fit the per-family bytes-per-row model from the hub's measured `op_stats`."""
    opt = cfg.optimizer
    min_samples = max(1, opt.cost_calibration_min_samples)
    by_kind = hub.op_stats_by_kind()
    cached = _SAMPLE_CACHE.setdefault(hub, {})
    bpr: dict[str, float] = {}
    spr: dict[str, float] = {}
    rw: dict[str, float] = {}
    for kind, rows in by_kind.items():
        derived = _derive_samples(rows, cached.get(kind))
        cached[kind] = derived
        canon = _canonical_kind(kind)
        if len(derived.footprints) >= min_samples:
            bpr[canon] = _upper_quantile(derived.footprints)
        if len(derived.spills) >= min_samples:
            spr[canon] = _upper_quantile(derived.spills)
        if len(derived.widths) >= min_samples:
            rw[canon] = _upper_quantile(derived.widths)
    return LearnedMemoryModel(
        _row_width=rw,
        _bytes_per_row=bpr,
        _alpha=opt.learning_smoothing_alpha,
        _clamp=max(1.0, opt.cost_calibration_clamp),
        _row_bytes=max(1, opt.row_bytes),
        _unknown_rows=opt.cardinality.unknown_rows,
        _spill_per_row=spr,
    )


def learned_memory_model(
    hub: MetadataHub | None, config: Config | None = None
) -> LearnedMemoryModel:
    """The learned per-family memory model for `hub` (an empty, pass-through model if cold).

    Reuses the prior fit unless the hub absorbed enough new feedback or the relevant
    config changed — avoiding the whole-history `op_stats` scan on every query. With no
    hub (a standalone manager, or api not yet wiring one) returns an empty model whose
    every method defers to the plan estimate, so sizing is byte-for-byte the current
    behavior. Best-effort: any failure yields the empty pass-through model.
    """
    cfg = config or active_config()
    if hub is None:
        return _empty_model(cfg)
    opt = cfg.optimizer
    fingerprint = (
        opt.learning_smoothing_alpha,
        opt.cost_calibration_min_samples,
        opt.cost_calibration_clamp,
        opt.row_bytes,
        opt.cardinality.unknown_rows,
        # The fit reads one machine class's rows (`op_stats_by_kind`), so a model fitted for
        # the driver must not answer for the workers a later run plans for.
        local_or_planned_fingerprint(),
    )
    version = hub.version
    cached = _MODEL_CACHE.get(hub)
    if cached is not None and cached[1] == fingerprint:
        fresh = version - cached[0]
        if 0 <= fresh < max(_REFIT_AFTER, cached[0] // _REFIT_FRACTION):
            return cached[2]
    try:
        model = _fit(hub, cfg)
    except Exception as exc:  # pragma: no cover - sizing must never break a query
        note_suppressed("carbonite", "load the learned memory model", exc)
        model = _empty_model(cfg)
    _MODEL_CACHE[hub] = (version, fingerprint, model)
    return model


def _empty_model(cfg: Config) -> LearnedMemoryModel:
    opt = cfg.optimizer
    return LearnedMemoryModel(
        _bytes_per_row={},
        _alpha=opt.learning_smoothing_alpha,
        _clamp=max(1.0, opt.cost_calibration_clamp),
        _row_bytes=max(1, opt.row_bytes),
        _unknown_rows=opt.cardinality.unknown_rows,
        _spill_per_row={},
    )
