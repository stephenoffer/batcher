//! Aggregates backed by a per-group **value list** — exact and mergeable, with no dedup
//! (unlike COUNT(DISTINCT)).
//!
//! Two families share that one state, which is why they share this module. The *order*
//! statistics (median, quantile, `array_agg`) answer a question about a rank. The
//! *contiguity* statistics (N50, N90, L50, auN) answer one about how a total is distributed
//! across the values — genome-assembly quality — and are emphatically not quantiles of the
//! same numbers: a median weighs every item equally, so an assembly of one 10 Mb chromosome
//! plus a thousand 500 bp fragments has a median of 500 and an N50 of 10 Mb.
//!
//! Because both fold into the same `List` partial, the contiguity family is mergeable for
//! free: only the finalize differs.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Float64Builder, Int64Array, Int64Builder, ListArray, PrimitiveArray,
    UInt32Array,
};
use arrow::buffer::OffsetBuffer;
use arrow::compute::{is_not_null, take};
use arrow::datatypes::{ArrowPrimitiveType, DataType, Field, Float64Type, Int64Type};
use arrow::row::{RowConverter, SortField};

use super::{bucket_values_into_list, QuantileInterpolation};
use crate::error::RuntimeError;

mod select;
pub(crate) mod share;

/// Partial state for MEDIAN: each group's non-null values as one `List` column.
pub(crate) fn median_state(
    values: &ArrayRef,
    group_ids: &[u32],
    num_groups: usize,
) -> Result<ArrayRef, RuntimeError> {
    // One group holds every kept row in row order, which is the column itself: there is no
    // scatter to do, and `group_ids` (all zero, or empty for a global aggregate) says nothing.
    // Scattering it anyway copied an ungrouped quantile's whole input once per morsel.
    if num_groups == 1 {
        let kept = match values.nulls().filter(|n| n.null_count() > 0) {
            None => values.clone(),
            Some(_) => arrow::compute::filter(values.as_ref(), &is_not_null(values.as_ref())?)?,
        };
        let field = Arc::new(Field::new("item", kept.data_type().clone(), true));
        let offsets = OffsetBuffer::from_lengths([kept.len()]);
        return Ok(Arc::new(ListArray::try_new(field, offsets, kept, None)?));
    }
    // A null-free column keeps every row, so there is nothing to select: bucket it as it is.
    // Gathering it through `0..n` first was a full copy of the column that reordered nothing —
    // one of the several per-value copies a grouped MEDIAN over TPC-H `lineitem` paid.
    //
    // `values` is an `Arc<dyn Array>`, so `values.is_valid(i)` is a **virtual call per row** —
    // and one the optimizer cannot see through, so it also blocks inlining the loop body.
    // Resolving the null buffer once turns the per-row check into an inlinable bit test.
    let Some(nulls) = values.nulls().filter(|n| n.null_count() > 0) else {
        let groups = Int64Array::from_iter_values(group_ids.iter().map(|&g| i64::from(g)));
        return bucket_values_into_list(&groups, values, num_groups);
    };
    // Bounded by the row count (the kept subset never exceeds it) — pre-size to skip
    // the geometric reallocations these two parallel Vecs would otherwise churn through.
    let mut keep: Vec<u32> = Vec::with_capacity(group_ids.len());
    let mut kept_groups: Vec<i64> = Vec::with_capacity(group_ids.len());
    for (i, &g) in group_ids.iter().enumerate() {
        if nulls.is_valid(i) {
            keep.push(i as u32);
            kept_groups.push(i64::from(g));
        }
    }
    let kept_values = take(values.as_ref(), &UInt32Array::from(keep), None)?;
    bucket_values_into_list(&Int64Array::from(kept_groups), &kept_values, num_groups)
}

/// Partial state for `array_agg`/`list_agg`: each group's values as one `List` column,
/// **keeping NULL elements** and their arrival order within the partial.
///
/// Unlike [`median_state`], which filters nulls (correct for a median, which ignores
/// them), SQL `array_agg(x)` collects every value including NULLs — `array_agg` over
/// `[3, NULL, 1]` is `[3, NULL, 1]`, not `[3, 1]`. Reusing `median_state` here dropped
/// them. The merge (`merge_median`) and finalize (the list itself) already preserve
/// nulls, so collecting them at `partial` is the whole fix.
pub(crate) fn listagg_state(
    values: &ArrayRef,
    group_ids: &[u32],
    num_groups: usize,
) -> Result<ArrayRef, RuntimeError> {
    let groups: Vec<i64> = group_ids.iter().map(|&g| i64::from(g)).collect();
    bucket_values_into_list(&Int64Array::from(groups), values, num_groups)
}

/// Finalize `array_agg`/`list_agg`: a **non-null empty** per-group list means that group
/// saw zero input rows, and DuckDB yields NULL there — not `[]`.
///
/// This is only reachable for a global aggregate over empty input (`array_agg(x)` /
/// `string_agg(x, sep)` over zero rows): a real `GROUP BY` group exists because ≥1 row
/// mapped to it, so its list always has ≥1 element (nulls are kept, so even an all-null
/// group is `[null, …]`, not `[]`). Without this, `array_agg` over an empty relation
/// returned `[]` and `string_agg` returned `""`, both of which DuckDB reports as NULL.
///
/// Fast path: if no row is a non-null empty list (the overwhelmingly common case) the
/// state is returned unchanged (a zero-copy `Arc` bump).
pub(crate) fn finalize_list_agg(state: &ArrayRef) -> Result<ArrayRef, RuntimeError> {
    use arrow::array::ListArray;
    use arrow::buffer::NullBuffer;

    let list = state.as_list::<i32>();
    let offsets = list.value_offsets();
    // A zero-length row is either already null or an empty-input group; both must be NULL.
    let has_empty = (0..list.len()).any(|r| offsets[r + 1] == offsets[r] && !list.is_null(r));
    if !has_empty {
        return Ok(state.clone());
    }
    // Validity = "the list has at least one element". Empty rows (existing-null or
    // empty-input) flip to null; offsets/values are untouched (an empty row spans no child).
    let valid: NullBuffer = (0..list.len())
        .map(|r| offsets[r + 1] > offsets[r])
        .collect();
    let field = match list.data_type() {
        DataType::List(f) => f.clone(),
        other => {
            return Err(RuntimeError::UnsupportedAggregate {
                func: "list_agg".to_string(),
                dtype: other.to_string(),
            })
        }
    };
    let rebuilt = ListArray::try_new(
        field,
        list.offsets().clone(),
        list.values().clone(),
        Some(valid),
    )?;
    Ok(Arc::new(rebuilt))
}

/// Merge per-group value lists across partitions: each merged group's list is the
/// concatenation of its partial rows' lists, in row order — no dedup, unlike COUNT(DISTINCT).
///
/// This used to flatten the state to one `(group, value)` pair per **element** and re-bucket
/// every element through a per-group cursor, so a merge moved each value three times (the
/// group-id fill, the scatter, and the flatten's copy) whatever the shape. A partial's list is
/// already contiguous per group, so the merge only has to decide the order of the *rows*:
/// a counting sort of the row ids by merged group, then one slice copy per row. A grouped
/// `MEDIAN` over TPC-H `lineitem` (7 groups, 6 M values, ~400 partials) has ~2,800 rows to
/// order and 6 M values to copy once.
///
/// The result is element-for-element the flatten-and-bucket one: a group's values come from its
/// rows in ascending row order and each row's values in their own order — which is exactly the
/// order the element scatter visited them in. `ListAggOrdered` merges its two aligned lists
/// through here and relies on that determinism to keep them aligned.
pub(crate) fn merge_median(
    state: &ArrayRef,
    group_ids: &[u32],
    num_groups: usize,
) -> Result<ArrayRef, RuntimeError> {
    let list = state.as_list::<i32>();
    let offs = list.value_offsets();
    let child = list.values();
    debug_assert_eq!(
        group_ids.len(),
        list.len(),
        "one merged group id per partial row"
    );
    let group_ids = &group_ids[..list.len()];
    // Each merged group's row count and element count, then the rows sorted by group, stably.
    let mut row_start = vec![0usize; num_groups + 1];
    let mut out_offsets = vec![0i32; num_groups + 1];
    for (row, &g) in group_ids.iter().enumerate() {
        row_start[g as usize + 1] += 1;
        out_offsets[g as usize + 1] += offs[row + 1] - offs[row];
    }
    for g in 0..num_groups {
        row_start[g + 1] += row_start[g];
        out_offsets[g + 1] += out_offsets[g];
    }
    let total = out_offsets[num_groups] as usize;
    let field = Arc::new(Field::new("item", child.data_type().clone(), true));
    // Rows that already arrive in group order -- every global merge, whose rows are all group 0
    // -- are where the stable sort below would put them, and a list's values are contiguous
    // row after row, so the merged values are the partials' values as they lie: a slice.
    if group_ids.is_sorted() {
        let ordered = child.slice(offs[0] as usize, total);
        let list = ListArray::try_new(field, OffsetBuffer::new(out_offsets.into()), ordered, None)?;
        return Ok(Arc::new(list));
    }
    let mut cursor = row_start[..num_groups].to_vec();
    let mut rows = vec![0u32; group_ids.len()];
    for (row, &g) in group_ids.iter().enumerate() {
        rows[cursor[g as usize]] = row as u32;
        cursor[g as usize] += 1;
    }
    let ordered = match child.data_type() {
        DataType::Float64 if child.null_count() == 0 => {
            copy_row_slices::<Float64Type>(child, offs, &rows, total)
        }
        DataType::Int64 if child.null_count() == 0 => {
            copy_row_slices::<Int64Type>(child, offs, &rows, total)
        }
        // Any other child (or one carrying nulls, which `array_agg` keeps): gather it through
        // the element indices in the same order, so nulls and types carry through `take`.
        _ => {
            let mut idx: Vec<u32> = Vec::with_capacity(total);
            for &row in &rows {
                idx.extend(offs[row as usize] as u32..offs[row as usize + 1] as u32);
            }
            take(child.as_ref(), &UInt32Array::from(idx), None)?
        }
    };
    let list = ListArray::try_new(field, OffsetBuffer::new(out_offsets.into()), ordered, None)?;
    Ok(Arc::new(list))
}

/// The child values of `rows`' lists, row after row, as one flat array of `total` values.
fn copy_row_slices<T: ArrowPrimitiveType>(
    child: &ArrayRef,
    offs: &[i32],
    rows: &[u32],
    total: usize,
) -> ArrayRef {
    let src = child.as_primitive::<T>().values();
    let mut out: Vec<T::Native> = Vec::with_capacity(total);
    for &row in rows {
        let (s, e) = (offs[row as usize] as usize, offs[row as usize + 1] as usize);
        out.extend_from_slice(&src[s..e]);
    }
    Arc::new(PrimitiveArray::<T>::new(out.into(), None))
}
/// Median per group: the middle value (averaging the two middle for an even count).
/// Always yields Float64; empty groups → null. (Median is the `q=0.5` quantile.)
pub(crate) fn finalize_median(state: &ArrayRef) -> Result<ArrayRef, RuntimeError> {
    finalize_select(state, "median", quickselect_median, |v| {
        // The middle rank, or the two around the middle of an even count.
        let n = v.len();
        let got = select::select_ranks(v, (n - 1) / 2, n / 2)?;
        Some(if n % 2 == 1 {
            got[0]
        } else {
            f64::midpoint(got[0], got[1])
        })
    })
}

/// Continuous quantile per group at `q` in [0,1]: resolve position `q·(n-1)` by
/// `interpolation` (linear is `percentile_cont`). Always yields Float64; empty groups → null.
pub(crate) fn finalize_quantile(
    state: &ArrayRef,
    q: f64,
    interpolation: QuantileInterpolation,
) -> Result<ArrayRef, RuntimeError> {
    finalize_select(
        state,
        "quantile",
        move |v| quickselect_quantile(v, q, interpolation),
        move |v| {
            let n = v.len();
            let (rank, frac) = quantile_rank(n, q, interpolation);
            let last = if reads_next(n, rank, frac, interpolation) {
                rank + 1
            } else {
                rank
            };
            let got = select::select_ranks(v, rank, last)?;
            Some(interpolate(got[0], *got.last()?, frac, interpolation))
        },
    )
}

/// Shared finalize for median/quantile: each group's value list is independent, so the
/// per-group selection runs across cores. The selection itself is **quickselect**
/// (`select_nth_unstable_by`, O(n) average) instead of a full O(n log n) sort — median
/// and quantile need only the value(s) at a fixed rank, not the whole order. Identical
/// result to sorting then indexing (quickselect places the k-th smallest at index k with
/// all lesser elements before it). Always Float64; an empty group → null.
///
/// A null-free `Float64` group of [`select::PAR_SELECT_MIN`] values or more is offered to
/// `par_pick` first, which reads it in place and in parallel (`select`); `None`, from a
/// function with no parallel form or a sample that missed, falls back to `pick`.
fn finalize_select(
    state: &ArrayRef,
    func: &str,
    pick: impl Fn(&mut [f64]) -> f64 + Sync,
    par_pick: impl Fn(&[f64]) -> Option<f64> + Sync,
) -> Result<ArrayRef, RuntimeError> {
    use rayon::prelude::*;

    let list = state.as_list::<i32>();
    let results: Vec<Option<f64>> = (0..list.len())
        .into_par_iter()
        .map(|row| -> Result<Option<f64>, RuntimeError> {
            let group = list.value(row);
            if group.len() >= select::PAR_SELECT_MIN
                && group.data_type() == &DataType::Float64
                && group.null_count() == 0
            {
                if let Some(x) = par_pick(group.as_primitive::<Float64Type>().values()) {
                    return Ok(Some(x));
                }
            }
            let mut v = group_values_f64(&group, func)?;
            Ok((!v.is_empty()).then(|| pick(&mut v)))
        })
        .collect::<Result<_, _>>()?;

    let mut out = Float64Builder::with_capacity(list.len());
    for r in results {
        match r {
            Some(x) => out.append_value(x),
            None => out.append_null(),
        }
    }
    Ok(Arc::new(out.finish()))
}

/// One group's non-null values as `f64` (Int64 widened). The list state is Int64 or
/// Float64 element lists; any other element type is an unsupported aggregate.
pub(super) fn group_values_f64(vals: &ArrayRef, func: &str) -> Result<Vec<f64>, RuntimeError> {
    // A null-free group is its value buffer as it stands: one bulk copy (or one widening
    // pass) rather than a validity test and a push per element.
    match vals.data_type() {
        DataType::Int64 if vals.null_count() == 0 => Ok(vals
            .as_primitive::<Int64Type>()
            .values()
            .iter()
            .map(|&x| x as f64)
            .collect()),
        DataType::Float64 if vals.null_count() == 0 => {
            Ok(vals.as_primitive::<Float64Type>().values().to_vec())
        }
        DataType::Int64 => {
            let a = vals.as_primitive::<Int64Type>();
            Ok((0..a.len())
                .filter(|&i| a.is_valid(i))
                .map(|i| a.value(i) as f64)
                .collect())
        }
        DataType::Float64 => {
            let a = vals.as_primitive::<Float64Type>();
            Ok((0..a.len())
                .filter(|&i| a.is_valid(i))
                .map(|i| a.value(i))
                .collect())
        }
        other => Err(RuntimeError::UnsupportedAggregate {
            func: func.to_string(),
            dtype: other.to_string(),
        }),
    }
}

/// Median of `v` via quickselect — partition so the n/2-th smallest sits at index n/2
/// (`total_cmp`, so NaN orders deterministically). For an even count the lower-middle is
/// the max of the now-lesser partition, exactly the sorted `v[n/2-1]`.
pub(crate) fn quickselect_median(v: &mut [f64]) -> f64 {
    use crate::keys::float_total_cmp;
    let n = v.len();
    let (lo, mid, _) = v.select_nth_unstable_by(n / 2, |a, b| float_total_cmp(*a, *b));
    if n % 2 == 1 {
        *mid
    } else {
        // `reduce` rather than a fold seeded with `-inf`, mirroring the upper bracket in
        // `quickselect_quantile`: the answer must come from the partition, never the seed.
        let lower = lo
            .iter()
            .copied()
            .reduce(|a, b| if float_total_cmp(a, b).is_lt() { b } else { a })
            .unwrap_or(*mid);
        // `f64::midpoint`, not `(lower + mid) / 2.0`: the sum of two large finite doubles
        // overflows to infinity, so the naive form reports `inf` as the median of e.g.
        // {1e308, 1.7e308} where the true midpoint (and DuckDB's answer) is 1.35e308.
        f64::midpoint(lower, *mid)
    }
}

/// Continuous quantile of `v` at `q` via quickselect on the bracketing ranks: select the
/// `floor(q·(n-1))`-th smallest; the next rank (when `q` falls between two) is the min of
/// the resulting greater partition. Matches the sort-then-interpolate result.
///
/// The non-linear interpolations are Polars' (`quantile(q, interpolation=...)`): `lower` and
/// `higher` take the element at `floor`/`ceil` of the position, `nearest` rounds it half away
/// from zero, and `midpoint` averages the two bracketing elements. Each reads at most the two
/// elements around the position, so all of them share the one quickselect.
fn quickselect_quantile(v: &mut [f64], q: f64, interpolation: QuantileInterpolation) -> f64 {
    use crate::keys::float_total_cmp;
    let n = v.len();
    let (rank, frac) = quantile_rank(n, q, interpolation);
    let (_, lo_ref, greater) = v.select_nth_unstable_by(rank, |a, b| float_total_cmp(*a, *b));
    let lo_val = *lo_ref;
    let hi_val = if reads_next(n, rank, frac, interpolation) {
        // `reduce`, not a fold seeded with `+inf`: the engine's total order ranks NaN
        // *above* `+inf`, so when the next rank was NaN the seed won, and `quantile_cont`
        // over {1, 2, NaN, 4} at 0.75 returned `inf` where DuckDB returns NaN.
        greater
            .iter()
            .copied()
            .reduce(|a, b| if float_total_cmp(b, a).is_lt() { b } else { a })
            .unwrap_or(lo_val)
    } else {
        lo_val
    };
    interpolate(lo_val, hi_val, frac, interpolation)
}

/// The rank a quantile at `q` reads in a group of `n` under `interpolation`, and how far past
/// it the exact position lies (`frac`, used by the linear interpolation).
fn quantile_rank(n: usize, q: f64, interpolation: QuantileInterpolation) -> (usize, f64) {
    let pos = q.clamp(0.0, 1.0) * (n - 1) as f64;
    let lo_i = pos.floor() as usize;
    let rank = match interpolation {
        QuantileInterpolation::Higher => pos.ceil() as usize,
        QuantileInterpolation::Nearest => pos.round() as usize,
        QuantileInterpolation::Linear
        | QuantileInterpolation::Lower
        | QuantileInterpolation::Midpoint => lo_i,
    }
    .min(n - 1);
    (rank, pos - lo_i as f64)
}

/// Whether the quantile also reads the element after `rank`: only an interpolation between
/// two elements does, and only when the position falls between them and one follows.
fn reads_next(n: usize, rank: usize, frac: f64, interpolation: QuantileInterpolation) -> bool {
    matches!(
        interpolation,
        QuantileInterpolation::Linear | QuantileInterpolation::Midpoint
    ) && frac != 0.0
        && rank + 1 < n
}

/// The quantile from the element at its rank (`lo_val`) and the one after it (`hi_val`, which
/// is `lo_val` again when [`reads_next`] is false).
fn interpolate(lo_val: f64, hi_val: f64, frac: f64, interpolation: QuantileInterpolation) -> f64 {
    if matches!(
        interpolation,
        QuantileInterpolation::Lower
            | QuantileInterpolation::Higher
            | QuantileInterpolation::Nearest
    ) {
        return lo_val;
    }
    if interpolation == QuantileInterpolation::Midpoint {
        // Halve before adding only when the sum would overflow, so the common case is the
        // exact `(lo + hi) / 2` Polars computes.
        let sum = lo_val + hi_val;
        return if sum.is_finite() || !(lo_val.is_finite() && hi_val.is_finite()) {
            sum / 2.0
        } else {
            lo_val / 2.0 + hi_val / 2.0
        };
    }
    lerp_quantile(lo_val, hi_val, frac)
}

/// The linear quantile `frac` of the way from the element at its rank (`lo_val`) to the next
/// (`hi_val`). Public because the out-of-core quantile in `bc-interp` must compute exactly
/// this: it once kept its own subtractive copy, and answered `inf` where this answers 0.
///
/// A convex combination, not `lo + (hi - lo) * frac`. The difference of two large
/// opposite-signed doubles overflows to infinity, so `quantile_cont(x, 0.25)` over
/// {-1.7e308, 1.7e308} returned **inf** where the exact answer is -8.5e307. This form scales
/// each endpoint by a weight in [0, 1] and never forms their difference, so a finite input
/// cannot produce an infinite quantile.
///
/// It is within 2.5 ulp of `max(|lo|, |hi|)` of the exact interpolation of the doubles it is
/// given: `1 - frac`, both products and the sum each round by at most half an ulp of that
/// magnitude, and the sum can cross a power of two. `tests/_harness.py`'s
/// `linear_quantile_error_ulps` checks the bound in rational arithmetic. Over
/// {-1.7e308, 1.7e308} at 0.25 this returns -8.499999999999999e307, half an ulp of 1.7e308
/// from the exact value. DuckDB on an arm64 Mac returns -8.5e307, so the two are held to the
/// bound, not to equality (`tests/differential/test_diff_quantile_interpolation.py`).
///
/// At `frac == 0` the position is exactly an element, which is the answer as-is: the
/// combination would compute `lo * 1 + lo * 0`, and `inf * 0` is NaN, so `quantile_cont`
/// over {1, inf} at 1.0 returned NaN where DuckDB returns inf. In between it agrees with
/// the subtractive form wherever that form does not overflow.
pub fn lerp_quantile(lo_val: f64, hi_val: f64, frac: f64) -> f64 {
    if frac == 0.0 {
        return lo_val;
    }
    lo_val * (1.0 - frac) + hi_val * frac
}

/// Base-2 Shannon entropy per group (DuckDB `entropy`): `-Σ pᵢ·log₂(pᵢ)` over the
/// value frequencies. Reads the same value-list state as MEDIAN, so it is type-general
/// through the row encoding; an empty group → null, and a single distinct value → 0.
pub(crate) fn finalize_entropy(state: &ArrayRef) -> Result<ArrayRef, RuntimeError> {
    let mut counts = per_group_value_counts(state)?;
    let mut out = Float64Builder::with_capacity(counts.len());
    for group in &mut counts {
        // Sum in a deterministic order. The frequencies come out of a hash map, whose
        // iteration order is arbitrary, and float addition is not associative — so
        // without this the same group summed in a different order on a different
        // partition count, and the answers differed in the last ULP.
        group.sort_unstable();
    }
    for group in counts {
        let total: i64 = group.iter().sum();
        if total == 0 {
            // DuckDB answers **0** for a group with no non-null value, not NULL: the
            // Shannon entropy of an empty distribution is zero, and every other group in
            // the same query reports a number, so a NULL there reads as "unknown" when the
            // answer is known.
            out.append_value(0.0);
            continue;
        }
        let n = total as f64;
        let h: f64 = group
            .iter()
            .map(|&c| {
                let p = c as f64 / n;
                -p * p.log2()
            })
            .sum();
        // A single distinct value gives `-1·log₂(1)` = `-0.0`; report the 0.0 DuckDB does.
        out.append_value(if h == 0.0 { 0.0 } else { h });
    }
    Ok(Arc::new(out.finish()))
}

/// Median absolute deviation per group (DuckDB `mad`): `median(|x - median(x)|)`. Two
/// passes over the group's values, both by quickselect. Always Float64; empty → null.
pub(crate) fn finalize_mad(state: &ArrayRef) -> Result<ArrayRef, RuntimeError> {
    let mad = |v: &mut [f64]| {
        let centre = quickselect_median(v);
        let mut deviations: Vec<f64> = v.iter().map(|x| (x - centre).abs()).collect();
        quickselect_median(&mut deviations)
    };
    finalize_select(state, "mad", mad, |_| None)
}

/// Discrete quantile per group (DuckDB `quantile_disc`): the element at rank
/// `ceil(q·n) - 1`, i.e. the smallest value whose cumulative share reaches `q`.
///
/// The distinction from [`finalize_quantile`] is not cosmetic: the continuous quantile
/// interpolates *between* two elements and so can return a value that is not in the
/// data at all, which is wrong for an ordinal column and is why SQL has both.
pub(crate) fn finalize_quantile_disc(state: &ArrayRef, q: f64) -> Result<ArrayRef, RuntimeError> {
    let rank = move |n: usize| {
        let rank = ((q.clamp(0.0, 1.0) * n as f64).ceil() as usize).saturating_sub(1);
        rank.min(n - 1)
    };
    finalize_select(
        state,
        "quantile_disc",
        move |v| {
            use crate::keys::float_total_cmp;
            let (_, at, _) =
                v.select_nth_unstable_by(rank(v.len()), |a, b| float_total_cmp(*a, *b));
            *at
        },
        move |v| Some(select::select_ranks(v, rank(v.len()), rank(v.len()))?[0]),
    )
}

/// Per-group value frequencies, as one count vector per group. Shared by the aggregates
/// that read a distribution rather than an order statistic. Nulls are ignored, matching
/// every other value aggregate.
fn per_group_value_counts(state: &ArrayRef) -> Result<Vec<Vec<i64>>, RuntimeError> {
    let list = state.as_list::<i32>();
    let child_ref = list.values();
    let canon = crate::keys::canonicalize_float_keys(std::slice::from_ref(child_ref));
    let child: &ArrayRef = canon.as_ref().map_or(child_ref, |c| &c[0]);
    let converter = RowConverter::new(vec![SortField::new(child.data_type().clone())])?;
    let rows = converter.convert_columns(std::slice::from_ref(child))?;
    let offsets = list.value_offsets();
    let mut out = Vec::with_capacity(list.len());
    for row in 0..list.len() {
        let (lo, hi) = (offsets[row] as usize, offsets[row + 1] as usize);
        // `ahash` for the same reason as the counted state's map. The hasher cannot reach the
        // result: the only consumer sorts these counts before summing them, precisely because
        // a hash map's iteration order is arbitrary and float addition is not associative.
        let mut seen: HashMap<Vec<u8>, i64, ahash::RandomState> = HashMap::default();
        for i in lo..hi {
            if child.is_null(i) {
                continue;
            }
            *seen.entry(rows.row(i).as_ref().to_vec()).or_insert(0) += 1;
        }
        out.push(seen.into_values().collect());
    }
    Ok(out)
}

/// `histogram` finalize: turn each group's value list into a `Map<value, count>`
/// (DuckDB `histogram`). Keys are the distinct values **sorted ascending** (via the
/// order-preserving row format, so any value type works); values are their counts.
pub(crate) fn finalize_histogram(state: &ArrayRef) -> Result<ArrayRef, RuntimeError> {
    use arrow::array::{MapArray, StructArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::datatypes::{Field, Fields};

    let list = state.as_list::<i32>();
    // Canonicalize float leaves BEFORE grouping so `-0.0`/`0.0` (and every NaN bit pattern)
    // form ONE histogram key with the summed count — matching `GROUP BY`, `count(distinct)`,
    // and DuckDB. Arrow's row format is not canonical for floats, so without this
    // `histogram([0.0, -0.0])` produced two keys of count 1 instead of `{0.0: 2}`. The map
    // keys are `take`n from the canonical column, so they read back as the canonical value.
    let child_ref = list.values();
    let canon = crate::keys::canonicalize_float_keys(std::slice::from_ref(child_ref));
    let child: &ArrayRef = canon.as_ref().map_or(child_ref, |c| &c[0]);
    let converter = RowConverter::new(vec![SortField::new(child.data_type().clone())])?;
    let rows = converter.convert_columns(std::slice::from_ref(child))?;
    let offsets = list.value_offsets();

    // Distinct-run entries are bounded above by the total element count — pre-size to it.
    let mut key_idx: Vec<u32> = Vec::with_capacity(child.len());
    let mut counts: Vec<i64> = Vec::with_capacity(child.len());
    let mut map_offsets: Vec<i32> = Vec::with_capacity(list.len() + 1);
    // A group with no values (all-null) yields a NULL map, not an empty one (DuckDB).
    let mut valid: Vec<bool> = Vec::with_capacity(list.len());
    map_offsets.push(0);
    for row in 0..list.len() {
        let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
        valid.push(start < end);
        if start < end {
            // Sort the group's element indices by value; equal values form a run,
            // and each run is one (key, count) entry of the histogram map.
            let mut idxs: Vec<u32> = (start as u32..end as u32).collect();
            idxs.sort_by(|&a, &b| rows.row(a as usize).cmp(&rows.row(b as usize)));
            let mut run_start = 0usize;
            // The run's first element is re-read on every step of the run. It only changes
            // when the run does, so hold it instead — one read per element rather than two.
            let mut run_row = rows.row(idxs[0] as usize);
            for j in 1..=idxs.len() {
                let breaks = j == idxs.len() || rows.row(idxs[j] as usize) != run_row;
                if breaks {
                    key_idx.push(idxs[run_start]);
                    counts.push((j - run_start) as i64);
                    run_start = j;
                    if j < idxs.len() {
                        run_row = rows.row(idxs[j] as usize);
                    }
                }
            }
        }
        map_offsets.push(key_idx.len() as i32);
    }

    let keys = take(child.as_ref(), &UInt32Array::from(key_idx), None)?;
    let vals: ArrayRef = Arc::new(Int64Array::from(counts));
    let key_field = Arc::new(Field::new("key", keys.data_type().clone(), false));
    let val_field = Arc::new(Field::new("value", DataType::Int64, true));
    let struct_fields = Fields::from(vec![key_field, val_field]);
    let entries = StructArray::new(struct_fields.clone(), vec![keys, vals], None);
    let entries_field = Arc::new(Field::new(
        "entries",
        DataType::Struct(struct_fields),
        false,
    ));
    let map = MapArray::try_new(
        entries_field,
        OffsetBuffer::new(map_offsets.into()),
        entries,
        Some(arrow::buffer::NullBuffer::from(valid)),
        false,
    )?;
    Ok(Arc::new(map))
}

/// Which contiguity statistic a finalize computes.
///
/// One enum rather than four functions because they share the whole computation up to the
/// last line: sort descending, walk the cumulative sum. Splitting them would be four copies
/// of the loop that has to agree on the `>=` boundary — which is exactly the detail these
/// statistics are most often got wrong on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Contiguity {
    /// `n50`/`n90` → the *length* of the piece at which the running total first reaches the
    /// stated fraction of the assembly. The permille is carried so `n50` and `n90` are one
    /// code path (500 and 900).
    NLength(u16),
    /// `l50`/`l90` → the *count* of pieces needed to reach that fraction. The companion of
    /// `NLength`, and the one people mix it up with: N is a length, L is a count.
    LCount(u16),
    /// `auN` → the area under the Nx curve, `Σ(lᵢ²) / Σ(lᵢ)`.
    ///
    /// The one statistic here with no threshold, which is the point of it. N50 is a step
    /// function of the length distribution, so a single contig crossing the halfway mark
    /// moves it discontinuously and two assemblies can swap rank on a rounding difference.
    /// auN integrates over every threshold instead and is continuous in the lengths.
    AuN,
}

/// Sort descending and return the total, in place.
///
/// Descending is the whole definition: N50 asks about the *largest* pieces holding half the
/// sequence, so an ascending walk answers a different question with the same shape — which is
/// the failure mode a hand-written version has, and it produces a plausible smaller number
/// rather than an error.
fn prepare(values: &mut Vec<f64>) -> f64 {
    // A negative length is not a contig; a NaN is not a length. Both are dropped rather than
    // sorted, because either would corrupt the total that every statistic divides by — and
    // NaN would additionally make the comparator inconsistent, which `sort_unstable_by` is
    // entitled to turn into an arbitrary order.
    values.retain(|v| v.is_finite() && *v >= 0.0);
    values.sort_unstable_by(|a, b| b.partial_cmp(a).expect("NaN and infinity were filtered"));
    values.iter().sum()
}

/// Compute one contiguity statistic from a group's lengths.
///
/// Returns `None` for a group with no usable lengths, and for one whose lengths sum to zero —
/// a set of zero-length contigs has no piece that holds half of nothing, and every statistic
/// here divides by that total.
pub(crate) fn contiguity(values: &mut Vec<f64>, what: Contiguity) -> Option<f64> {
    let total = prepare(values);
    if values.is_empty() || total <= 0.0 {
        return None;
    }
    if let Contiguity::AuN = what {
        // Σ(l²)/Σ(l). Equivalently the base-weighted mean length: each base contributes the
        // length of the contig it sits in. No sort is needed, but it shares this function so
        // the null and filtering rules cannot drift from its siblings'.
        return Some(values.iter().map(|l| l * l).sum::<f64>() / total);
    }
    let permille = match what {
        Contiguity::NLength(p) | Contiguity::LCount(p) => p,
        Contiguity::AuN => unreachable!("handled above"),
    };
    let target = total * f64::from(permille) / 1000.0;
    let mut running = 0.0;
    for (i, &length) in values.iter().enumerate() {
        running += length;
        // `>=`, not `>`. At exactly half the assembly the piece that got you there *is* the
        // N50 piece; requiring a strict excess shifts the answer one contig down the sorted
        // list whenever the split is exact, which is common in a synthetic or a balanced
        // assembly and invisible in a real one.
        if running >= target {
            return Some(match what {
                Contiguity::NLength(_) => length,
                // 1-based: L50 counts pieces, and "you need 3 contigs" is the answer, not 2.
                Contiguity::LCount(_) => (i + 1) as f64,
                Contiguity::AuN => unreachable!("handled above"),
            });
        }
    }
    // Floating-point summation can leave `running` a few ulps under `target` after consuming
    // every value. The last piece is the answer in that case, by definition.
    Some(match what {
        Contiguity::NLength(_) => *values.last().expect("non-empty"),
        Contiguity::LCount(_) => values.len() as f64,
        Contiguity::AuN => unreachable!("handled above"),
    })
}

/// Finalize a contiguity statistic per group, across cores.
///
/// `L50` is a count and comes back Int64; the rest are lengths or a weighted mean and come
/// back Float64. Typing L50 as a float would be the same mistake as reporting a row count as
/// one — it is a number of contigs, and no assembly has 3.5 of them.
pub(crate) fn finalize_contiguity(
    state: &ArrayRef,
    what: Contiguity,
) -> Result<ArrayRef, RuntimeError> {
    use rayon::prelude::*;

    let list = state.as_list::<i32>();
    let name = match what {
        Contiguity::NLength(500) => "n50",
        Contiguity::NLength(900) => "n90",
        Contiguity::LCount(500) => "l50",
        Contiguity::LCount(900) => "l90",
        Contiguity::NLength(_) | Contiguity::LCount(_) => "nx",
        Contiguity::AuN => "aun",
    };
    let results: Vec<Option<f64>> = (0..list.len())
        .into_par_iter()
        .map(|row| -> Result<Option<f64>, RuntimeError> {
            let mut v = group_values_f64(&list.value(row), name)?;
            Ok(contiguity(&mut v, what))
        })
        .collect::<Result<Vec<_>, _>>()?;

    if let Contiguity::LCount(_) = what {
        let mut b = Int64Builder::with_capacity(results.len());
        for r in results {
            match r {
                Some(v) => b.append_value(v as i64),
                None => b.append_null(),
            }
        }
        return Ok(std::sync::Arc::new(b.finish()));
    }
    let mut b = Float64Builder::with_capacity(results.len());
    for r in results {
        match r {
            Some(v) => b.append_value(v),
            None => b.append_null(),
        }
    }
    Ok(std::sync::Arc::new(b.finish()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Float64Array;

    /// One group too large to select sequentially, of distinct non-zero values in no order
    /// (so the value at each rank is unique and the two paths can be compared exactly), with
    /// its sequential answer computed by the selection the parallel path replaces.
    #[test]
    fn a_group_selected_in_parallel_matches_the_sequential_quickselect() {
        let n = select::PAR_SELECT_MIN + 4_321;
        let values: Vec<f64> = (0..n)
            .map(|i| ((i * 2_654_435_761) % n) as f64 + 0.5)
            .collect();
        let state = median_state(
            &(Arc::new(Float64Array::from(values.clone())) as ArrayRef),
            &vec![0u32; n],
            1,
        )
        .unwrap();
        let only = |out: ArrayRef| out.as_primitive::<Float64Type>().value(0);
        assert_eq!(
            only(finalize_median(&state).unwrap()),
            quickselect_median(&mut values.clone())
        );
        let all = [
            QuantileInterpolation::Linear,
            QuantileInterpolation::Lower,
            QuantileInterpolation::Higher,
            QuantileInterpolation::Nearest,
            QuantileInterpolation::Midpoint,
        ];
        for q in [0.0, 0.1, 0.5, 0.9, 0.99, 0.333, 1.0] {
            for interpolation in all {
                assert_eq!(
                    only(finalize_quantile(&state, q, interpolation).unwrap()),
                    quickselect_quantile(&mut values.clone(), q, interpolation),
                    "q={q} {interpolation:?}"
                );
            }
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let rank = ((q * n as f64).ceil() as usize)
                .saturating_sub(1)
                .min(n - 1);
            assert_eq!(
                only(finalize_quantile_disc(&state, q).unwrap()),
                sorted[rank]
            );
        }
    }

    /// One group's state is built without the scatter: it must be the list the scatter builds
    /// for a group that every row maps to, nulls dropped, over a sliced input as well.
    #[test]
    fn one_group_is_the_list_the_scatter_builds() {
        use arrow::array::{Int64Array, StringArray};
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from(vec![
                Some(3.0),
                None,
                Some(-0.0),
                Some(f64::NAN),
                None,
            ])),
            Arc::new(Int64Array::from(vec![Some(4), Some(1), Some(4)])),
            Arc::new(StringArray::from(vec![None, Some("b"), Some("a")])),
            Arc::new(Int64Array::from(Vec::<i64>::new())),
        ];
        for values in columns {
            let sliced = values.slice(values.len().min(1), values.len().saturating_sub(1));
            for v in [values, sliced] {
                let ids = vec![0u32; v.len()];
                let one = median_state(&v, &ids, 1).unwrap();
                // A second group, which no row maps to, sends the same rows through the scatter.
                let scattered = median_state(&v, &ids, 2).unwrap();
                assert_eq!(one.len(), 1);
                assert_eq!(one.data_type(), scattered.data_type());
                let (a, b) = (one.as_list::<i32>(), scattered.as_list::<i32>());
                assert_eq!(a.value(0).to_data(), b.value(0).to_data(), "{v:?}");
            }
        }
    }

    /// The merge as it was before the row-slice copy: flatten to one `(group, value)` pair per
    /// element, then bucket every element. The oracle the new merge must reproduce exactly.
    fn merge_by_flatten(state: &ArrayRef, group_ids: &[u32], num_groups: usize) -> ArrayRef {
        let (elem_groups, values) =
            super::super::distinct::flatten_list_state(state, group_ids).unwrap();
        bucket_values_into_list(&elem_groups, &values, num_groups).unwrap()
    }

    /// `merge_median` is element-for-element the flatten-and-bucket merge, on the shapes where
    /// a row-slice copy could go wrong: groups interleaved across rows, a merged group with no
    /// rows, empty lists, a sliced (non-contiguous) list state, null children (kept by
    /// `array_agg`), and every child type the copy and the `take` fallback each handle. Group
    /// ids already in order take the slicing path instead of the copy, so both orders run.
    #[test]
    fn the_row_slice_merge_equals_the_flatten_merge() {
        let lens = [3usize, 0, 2, 1, 4, 0, 2, 5];
        for groups in [
            [2u32, 0, 2, 3, 0, 2, 3, 0], // group 1 receives no rows
            [0u32, 0, 2, 2, 2, 3, 3, 3], // in order, and group 1 receives no rows
        ] {
            merge_matches_flatten(&lens, &groups);
        }
    }

    fn merge_matches_flatten(lens: &[usize], groups: &[u32]) {
        use arrow::array::{Int64Array, StringArray};
        let n: usize = lens.iter().sum();
        let children: Vec<ArrayRef> = vec![
            Arc::new(Float64Array::from_iter_values(
                (0..n).map(|i| i as f64 * 1.5),
            )),
            Arc::new(Int64Array::from_iter_values(
                (0..n as i64).map(|i| i * 7 - 20),
            )),
            Arc::new(Int64Array::from_iter(
                (0..n as i64).map(|i| (i % 4 != 1).then_some(i)),
            )),
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("v{i}")),
            )),
        ];
        for child in children {
            let mut offsets = vec![0i32];
            for &l in lens {
                offsets.push(offsets.last().unwrap() + l as i32);
            }
            let field = Arc::new(Field::new("item", child.data_type().clone(), true));
            let whole: ArrayRef = Arc::new(
                ListArray::try_new(field, OffsetBuffer::new(offsets.into()), child, None).unwrap(),
            );
            assert_eq!(
                merge_median(&whole, groups, 4).unwrap().as_ref(),
                merge_by_flatten(&whole, groups, 4).as_ref(),
            );
            // A slice: its offsets no longer start at zero or end at the child's length.
            let part = whole.slice(2, 5);
            assert_eq!(
                merge_median(&part, &groups[2..7], 4).unwrap().as_ref(),
                merge_by_flatten(&part, &groups[2..7], 4).as_ref(),
            );
        }
    }

    /// `histogram` over a Float64 group must fold `-0.0`/`0.0` (and every NaN) into ONE key
    /// with the summed count. Before the fix `[0.0, -0.0]` produced two keys of count 1
    /// instead of `{0.0: 2}`.
    #[test]
    fn histogram_folds_signed_zero_and_nan() {
        use arrow::array::MapArray;
        let values: ArrayRef = Arc::new(Float64Array::from(vec![0.0, -0.0]));
        let state = median_state(&values, &[0u32, 0], 1).unwrap();
        let out = finalize_histogram(&state).unwrap();
        let m = out.as_any().downcast_ref::<MapArray>().unwrap();
        assert_eq!(m.value_length(0), 1, "-0.0 and 0.0 are ONE histogram key");
        let counts = m.value(0);
        let counts = counts.column(1).as_primitive::<Int64Type>();
        assert_eq!(counts.value(0), 2, "the folded zero key has count 2");

        // Two NaN bit patterns → one key, count 2.
        let nans: ArrayRef = Arc::new(Float64Array::from(vec![
            f64::NAN,
            f64::from_bits(0x7ff8_0000_0000_0001),
        ]));
        let st = median_state(&nans, &[0u32, 0], 1).unwrap();
        let o = finalize_histogram(&st).unwrap();
        let mm = o.as_any().downcast_ref::<MapArray>().unwrap();
        assert_eq!(mm.value_length(0), 1, "all NaN is ONE histogram key");
        let c = mm.value(0);
        assert_eq!(c.column(1).as_primitive::<Int64Type>().value(0), 2);
    }

    #[test]
    fn histogram_counts_and_null_group() {
        use arrow::array::{Int64Array, MapArray};
        // group 0: [1,1,2] → {1:2, 2:1}; group 1: [None] → null map.
        let values: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(1), Some(2), None]));
        let state = median_state(&values, &[0u32, 0, 0, 1], 2).unwrap();
        let out = finalize_histogram(&state).unwrap();
        let m = out.as_any().downcast_ref::<MapArray>().unwrap();
        assert!(m.is_valid(0));
        assert_eq!(m.value_length(0), 2); // two distinct keys
        let counts = m.value(0);
        let counts = counts.column(1).as_primitive::<Int64Type>();
        assert_eq!(counts.value(0), 2); // key 1 → count 2 (sorted ascending)
        assert_eq!(counts.value(1), 1); // key 2 → count 1
        assert!(m.is_null(1)); // all-null group → NULL map
    }

    #[test]
    fn listagg_keeps_nulls_and_order_and_merges() {
        use arrow::array::ListArray;
        // group 0: [3, NULL, 1, 3]  → array_agg keeps the NULL and arrival order.
        // group 1: [NULL]           → a single NULL element (not an empty list).
        let values: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(3),
            None,
            Some(1),
            Some(3),
            None,
        ]));
        let group_ids = [0u32, 0, 0, 0, 1];
        let state = listagg_state(&values, &group_ids, 2).unwrap();
        let list = state.as_any().downcast_ref::<ListArray>().unwrap();

        let row0 = list.value(0);
        let g0 = row0.as_primitive::<Int64Type>();
        let got0: Vec<Option<i64>> = (0..g0.len())
            .map(|i| g0.is_valid(i).then(|| g0.value(i)))
            .collect();
        assert_eq!(got0, vec![Some(3), None, Some(1), Some(3)]);

        let row1 = list.value(1);
        let g1 = row1.as_primitive::<Int64Type>();
        assert_eq!(g1.len(), 1);
        assert!(g1.is_null(0)); // a lone NULL is preserved, not dropped to an empty list

        // median_state, by contrast, filters the nulls — the two states must differ.
        let med = median_state(&values, &group_ids, 2).unwrap();
        let med_list = med.as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(med_list.value(0).len(), 3); // [3,1,3] — the NULL is gone
        assert_eq!(med_list.value(1).len(), 0); // all-null group → empty list
    }

    #[test]
    fn finalize_list_agg_empty_group_becomes_null() {
        use arrow::array::ListArray;
        // group 0: one row (value 7) → [7]; group 1: ZERO rows → empty list.
        // The empty list is only reachable when a group saw no input rows (here, a group
        // that never received a value, mirroring a global aggregate over empty input).
        let values: ArrayRef = Arc::new(Int64Array::from(vec![Some(7)]));
        let group_ids = [0u32];
        let state = listagg_state(&values, &group_ids, 2).unwrap();
        let raw = state.as_any().downcast_ref::<ListArray>().unwrap();
        // Before finalize: the empty group is a non-null empty list.
        assert!(raw.is_valid(1));
        assert_eq!(raw.value_length(1), 0);

        let out = finalize_list_agg(&state).unwrap();
        let list = out.as_any().downcast_ref::<ListArray>().unwrap();
        assert!(list.is_valid(0));
        assert_eq!(list.value_length(0), 1); // [7] kept
        assert!(list.is_null(1)); // empty group → NULL (DuckDB), not []

        // A non-empty group (even all-null) is never touched: [null] stays [null], not null.
        let vals2: ArrayRef = Arc::new(Int64Array::from(vec![None::<i64>]));
        let st2 = listagg_state(&vals2, &[0u32], 1).unwrap();
        let out2 = finalize_list_agg(&st2).unwrap();
        let l2 = out2.as_any().downcast_ref::<ListArray>().unwrap();
        assert!(l2.is_valid(0)); // [null] is a non-null one-element list
        assert_eq!(l2.value_length(0), 1);
    }

    #[test]
    fn quickselect_matches_sorted_oracle() {
        // quickselect median/quantile must equal sorting then indexing, for odd/even
        // counts, negatives, and duplicates — across many random vectors and quantiles.
        let mut state: u64 = 0x1234_5678_9abc_def0;
        let mut rng = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for trial in 0..400 {
            let n = 1 + (rng() as usize % 257);
            let mut v: Vec<f64> = (0..n).map(|_| (rng() % 1000) as f64 - 500.0).collect();
            let mut sorted = v.clone();
            sorted.sort_by(f64::total_cmp);
            // median oracle
            let om = if n % 2 == 1 {
                sorted[n / 2]
            } else {
                (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
            };
            assert_eq!(
                super::quickselect_median(&mut v.clone()),
                om,
                "median trial {trial} n={n}"
            );
            // Quantile oracle at a few q. The interpolation is the **convex combination**,
            // matching `quickselect_quantile`; the subtractive `lo + (hi - lo) * frac` this
            // oracle used to spell disagrees with it in the last ulp on about a quarter of
            // inputs, and it is the convex form that agrees with DuckDB — measured over 400
            // random (values, q) pairs, convex matched `quantile_cont` 400/400 and subtractive
            // 308/400, with no case the other way. This oracle was a restatement of the
            // implementation, so it moved with it rather than checking it; the external check
            // is `tests/differential/test_diff_quantile_interpolation.py`.
            for &q in &[0.0, 0.1, 0.25, 0.5, 0.9, 1.0] {
                let pos = q * (n - 1) as f64;
                let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
                let frac = pos - lo as f64;
                let oq = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
                assert_eq!(
                    super::quickselect_quantile(&mut v, q, QuantileInterpolation::Linear),
                    oq,
                    "quantile q={q} trial {trial} n={n}"
                );
            }
        }
    }

    #[test]
    fn median_and_quantile_with_nan_do_not_panic() {
        // A NaN in the value list previously panicked via partial_cmp(..).unwrap().
        let values: ArrayRef = Arc::new(Float64Array::from(vec![1.0, f64::NAN, 3.0, 2.0]));
        let group_ids = [0u32, 0, 0, 0];
        let state = median_state(&values, &group_ids, 1).unwrap();
        let med = finalize_median(&state).unwrap();
        assert_eq!(med.len(), 1);
        let q = finalize_quantile(&state, 0.9, QuantileInterpolation::Linear).unwrap();
        assert_eq!(q.len(), 1);
    }

    #[test]
    fn median_ranks_negative_nan_greatest_like_group_by() {
        // A *negative* NaN (what `0.0/0.0` yields on x86) must rank as the engine's
        // greatest float, not below -inf. With the old `f64::total_cmp` it sat at the
        // bottom and shifted the selected rank: median of [1, 2, 3, -NaN] wrongly
        // became 2.0 (mid of a list that put -NaN first). The engine's total order puts
        // every NaN last, so the sorted order is [1, 2, 3, NaN] and the lower-middle of
        // four is (2+3)/2 = 2.5 — matching DuckDB and `MAX`.
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());
        let mut v = vec![1.0, 2.0, 3.0, neg_nan];
        assert_eq!(super::quickselect_median(&mut v), 2.5);
        // The 3rd-of-4 quantile (q=2/3) brackets ranks 2 and 3 → value 3.0, never the NaN.
        let mut v2 = vec![1.0, 2.0, 3.0, neg_nan];
        assert_eq!(
            super::quickselect_quantile(&mut v2, 2.0 / 3.0, QuantileInterpolation::Linear),
            3.0
        );
    }

    #[test]
    fn quantile_bracketing_a_nan_interpolates_to_nan_not_inf() {
        // The upper bracket was a min-fold seeded with `+inf`, and NaN ranks above `+inf`,
        // so a NaN next rank lost to the seed: q=0.75 over {1, 2, NaN, 4} (sorted
        // [1, 2, 4, NaN], position 2.25) came back `inf`. DuckDB's `quantile_cont` is NaN.
        for nan in [f64::NAN, f64::from_bits(0xfff8_0000_0000_0000)] {
            let mut v = vec![1.0, 2.0, nan, 4.0];
            let q = super::quickselect_quantile(&mut v, 0.75, QuantileInterpolation::Linear);
            assert!(q.is_nan(), "expected NaN, got {q}");
            let mut v = vec![1.0, nan];
            let q = super::quickselect_quantile(&mut v, 0.5, QuantileInterpolation::Midpoint);
            assert!(q.is_nan(), "expected NaN, got {q}");
            // Positions that never reach the NaN stay exact.
            let mut v = vec![1.0, 2.0, nan, 4.0];
            assert_eq!(
                super::quickselect_quantile(&mut v, 0.5, QuantileInterpolation::Linear),
                3.0
            );
        }
        // An infinite neighbour is still honoured, so the fix is not "skip non-finite".
        let mut v = vec![1.0, f64::INFINITY];
        assert_eq!(
            super::quickselect_quantile(&mut v, 1.0, QuantileInterpolation::Linear),
            f64::INFINITY
        );
    }

    /// The Polars interpolations against a sort-and-index oracle, over every position
    /// class: exactly on an element, below the half, on the half, above it, and the ends.
    #[test]
    fn quantile_interpolations_match_sorted_oracle() {
        use QuantileInterpolation::{Higher, Lower, Midpoint, Nearest};
        let base = [5.0, 1.0, 4.0, 2.0, 3.0]; // sorted: 1 2 3 4 5, positions 0..=4
        let cases: [(f64, [f64; 4]); 7] = [
            // q      lower higher nearest midpoint
            (0.0, [1.0, 1.0, 1.0, 1.0]),
            (0.1, [1.0, 2.0, 1.0, 1.5]),   // pos 0.4
            (0.125, [1.0, 2.0, 2.0, 1.5]), // pos 0.5: nearest rounds half away from zero
            (0.375, [2.0, 3.0, 3.0, 2.5]), // pos 1.5
            (0.5, [3.0, 3.0, 3.0, 3.0]),   // pos 2.0, exactly on an element
            (0.9, [4.0, 5.0, 5.0, 4.5]),   // pos 3.6
            (1.0, [5.0, 5.0, 5.0, 5.0]),
        ];
        for (q, want) in cases {
            for (interp, w) in [Lower, Higher, Nearest, Midpoint].into_iter().zip(want) {
                let mut v = base.to_vec();
                assert_eq!(
                    super::quickselect_quantile(&mut v, q, interp),
                    w,
                    "q={q} {interp:?}"
                );
            }
        }
        // A one-element group answers that element under every interpolation.
        for interp in [Lower, Higher, Nearest, Midpoint] {
            assert_eq!(super::quickselect_quantile(&mut [7.0], 0.3, interp), 7.0);
        }
        // Midpoint of two huge same-signed values must not overflow to infinity.
        let mut big = vec![f64::MAX, f64::MAX];
        assert_eq!(
            super::quickselect_quantile(&mut big, 0.5, Midpoint),
            f64::MAX
        );
    }

    /// A quantile finalized from a merged state equals one finalized from the whole input,
    /// for every interpolation: the state is the value list, and only finalize reads it.
    #[test]
    fn quantile_interpolation_merge_equals_single_node() {
        use QuantileInterpolation::{Higher, Linear, Lower, Midpoint, Nearest};
        let all: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(9.0),
            None,
            Some(2.0),
            Some(7.0),
            Some(4.0),
            Some(4.0),
        ]));
        let whole = median_state(&all, &[0u32; 6], 1).unwrap();
        let p1 = median_state(&all.slice(0, 3), &[0u32; 3], 1).unwrap();
        let p2 = median_state(&all.slice(3, 3), &[0u32; 3], 1).unwrap();
        let cat = arrow::compute::concat(&[p2.as_ref(), p1.as_ref()]).unwrap();
        let merged = merge_median(&cat, &[0u32, 0], 1).unwrap();
        for interp in [Linear, Lower, Higher, Nearest, Midpoint] {
            for q in [0.0, 0.2, 0.5, 0.625, 1.0] {
                let a = finalize_quantile(&whole, q, interp).unwrap();
                let b = finalize_quantile(&merged, q, interp).unwrap();
                assert_eq!(
                    a.as_primitive::<Float64Type>().value(0),
                    b.as_primitive::<Float64Type>().value(0),
                    "q={q} {interp:?}"
                );
            }
        }
    }

    mod contiguity_tests {
        use super::super::*;

        fn stat(mut lengths: Vec<f64>, what: Contiguity) -> Option<f64> {
            contiguity(&mut lengths, what)
        }

        #[test]
        fn n50_is_the_textbook_worked_example() {
            // Lengths 1..=9 sum to 45; half is 22.5. Descending: 9 (9), 8 (17), 7 (24) — 24 is
            // the first total at or past 22.5, so N50 is 7 and L50 is 3.
            let l = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
            assert_eq!(stat(l.clone(), Contiguity::NLength(500)), Some(7.0));
            assert_eq!(stat(l, Contiguity::LCount(500)), Some(3.0));
        }

        #[test]
        fn n50_weighs_by_base_where_a_median_weighs_by_contig() {
            // One chromosome and a thousand fragments. The median describes the debris; N50
            // describes the assembly. This is the entire reason the statistic exists.
            let mut lengths = vec![10_000_000.0];
            lengths.extend(std::iter::repeat_n(500.0, 1000));
            assert_eq!(
                stat(lengths.clone(), Contiguity::NLength(500)),
                Some(10_000_000.0)
            );
            // The median of the same multiset is 500.
            let mut sorted = lengths;
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(sorted[sorted.len() / 2], 500.0);
        }

        #[test]
        fn n90_reaches_further_down_the_list_than_n50() {
            let l = vec![100.0, 50.0, 20.0, 10.0, 5.0, 1.0];
            let n50 = stat(l.clone(), Contiguity::NLength(500)).unwrap();
            let n90 = stat(l.clone(), Contiguity::NLength(900)).unwrap();
            assert!(n90 <= n50, "N90 {n90} must not exceed N50 {n50}");
            let l50 = stat(l.clone(), Contiguity::LCount(500)).unwrap();
            let l90 = stat(l, Contiguity::LCount(900)).unwrap();
            assert!(l90 >= l50, "L90 {l90} must not be under L50 {l50}");
        }

        #[test]
        fn the_boundary_is_inclusive() {
            // Two equal contigs: the first one *reaches* exactly half, so it is the N50 piece and
            // L50 is 1. A strict `>` would walk on and answer 2, which is the classic off-by-one.
            assert_eq!(stat(vec![10.0, 10.0], Contiguity::LCount(500)), Some(1.0));
            assert_eq!(stat(vec![10.0, 10.0], Contiguity::NLength(500)), Some(10.0));
        }

        #[test]
        fn a_single_contig_is_its_own_n50() {
            assert_eq!(stat(vec![42.0], Contiguity::NLength(500)), Some(42.0));
            assert_eq!(stat(vec![42.0], Contiguity::LCount(500)), Some(1.0));
            assert_eq!(stat(vec![42.0], Contiguity::AuN), Some(42.0));
        }

        #[test]
        fn aun_is_the_base_weighted_mean_length() {
            // Σ(l²)/Σ(l): each base contributes the length of the contig holding it.
            let l = vec![10.0, 20.0, 30.0];
            let expect = (100.0 + 400.0 + 900.0) / 60.0;
            assert!((stat(l, Contiguity::AuN).unwrap() - expect).abs() < 1e-12);
        }

        #[test]
        fn aun_is_continuous_where_n50_steps() {
            // The reason auN exists. Nudging one contig across the halfway mark moves N50
            // discontinuously; auN barely moves.
            let a = vec![100.0, 99.0, 98.0];
            let b = vec![100.0, 101.0, 98.0];
            let (n_a, n_b) = (
                stat(a.clone(), Contiguity::NLength(500)).unwrap(),
                stat(b.clone(), Contiguity::NLength(500)).unwrap(),
            );
            let (u_a, u_b) = (
                stat(a, Contiguity::AuN).unwrap(),
                stat(b, Contiguity::AuN).unwrap(),
            );
            assert!((u_a - u_b).abs() < (n_a - n_b).abs().max(1.0) * 2.0);
            assert!(u_a > 0.0 && u_b > 0.0);
        }

        #[test]
        fn negative_and_non_finite_lengths_are_excluded_not_summed() {
            // A negative length would cancel real sequence out of the total and lower every
            // statistic; a NaN would additionally make the sort comparator inconsistent.
            let clean = stat(vec![9.0, 8.0, 7.0], Contiguity::NLength(500));
            let dirty = stat(
                vec![9.0, -100.0, 8.0, f64::NAN, 7.0, f64::INFINITY],
                Contiguity::NLength(500),
            );
            assert_eq!(clean, dirty);
        }

        #[test]
        fn an_empty_or_all_zero_group_has_no_statistic() {
            for what in [
                Contiguity::NLength(500),
                Contiguity::LCount(500),
                Contiguity::AuN,
            ] {
                assert_eq!(stat(vec![], what), None);
                assert_eq!(stat(vec![0.0, 0.0], what), None, "zero-length contigs");
            }
        }

        #[test]
        fn the_statistic_does_not_depend_on_the_arrival_order() {
            // The mergeability property, at the finalize level: concatenating two partials in
            // either order must give the same answer, which holds iff the finalize is
            // order-independent. The operator-level invariant is tested in `bc-interp`.
            let mut a = vec![1.0, 9.0, 3.0, 7.0, 5.0];
            let mut b = vec![5.0, 7.0, 3.0, 9.0, 1.0];
            for what in [
                Contiguity::NLength(500),
                Contiguity::LCount(500),
                Contiguity::NLength(900),
                Contiguity::AuN,
            ] {
                assert_eq!(
                    contiguity(&mut a.clone(), what),
                    contiguity(&mut b.clone(), what),
                    "{what:?} depended on order"
                );
            }
            a.clear();
            b.clear();
        }
    }
}
