//! One value list for every aggregate of the median family that reads the same input.
//!
//! The family -- median, the continuous and discrete quantiles, the median absolute deviation,
//! entropy, the histogram and the contiguity statistics -- keeps one state for an input: every
//! non-null value of the group, in arrival order ([`median_state`](super::median_state)). Only
//! the finalize differs. `quantile(x, [0.5, 0.9, 0.99])` is three such aggregates over one
//! column, so building the state per aggregate copied the column once per fraction at every
//! step that touches it: once per morsel, again at each concatenation of partials, and again
//! at each merge. Profiled on Anyscale, an ungrouped three-fraction quantile over 6M `lineitem`
//! prices had about 40% of its samples in those copies (`memmove`, `bucket_values_into_list`).
//!
//! So the state is built once and handed to every aggregate that would have built the same one,
//! and the merge is shared the same way. Quantiles that share a list are then selected from
//! together as well ([`finalize_shared_quantiles`]). "The same input" is the same *array*:
//! `bc-interp` evaluates each distinct aggregate input once per morsel and gives that one
//! `ArrayRef` to every aggregate reading it, so pointer identity means the states would come
//! out identical.
//! Anything that rebuilds an array (a spill, the distributed shuffle) loses only the sharing,
//! never the answer: each aggregate then carries its own copy, as it always did.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Float64Array};
use arrow::datatypes::{DataType, Float64Type};

use super::{
    group_values_f64, interpolate, quantile_rank, quickselect_quantile, reads_next, select,
};
use crate::agg::{AggCall, AggFunc, Partial, QuantileInterpolation};
use crate::error::RuntimeError;

/// Whether `func`'s partial is [`median_state`](super::median_state)'s list and merges by
/// [`merge_median`](super::merge_median).
///
/// Naming too few is safe and too many is not: `array_agg` merges the same way, but its list
/// keeps nulls, so handing it a median's state would drop them.
/// `every_listed_func_builds_and_merges_the_median_list` holds this to `dispatch`.
pub(crate) fn keeps_value_list(func: AggFunc) -> bool {
    matches!(
        func,
        AggFunc::Median
            | AggFunc::Quantile(..)
            | AggFunc::QuantileDisc(_)
            | AggFunc::Mad
            | AggFunc::Entropy
            | AggFunc::Histogram
            | AggFunc::NLength(_)
            | AggFunc::LCount(_)
            | AggFunc::AuN
    )
}

/// For each aggregate, the first earlier one of the family that `same` pairs it with.
fn twins(funcs: &[AggFunc], same: impl Fn(usize, usize) -> bool) -> Vec<Option<usize>> {
    (0..funcs.len())
        .map(|a| {
            if !keeps_value_list(funcs[a]) {
                return None;
            }
            (0..a).find(|&b| keeps_value_list(funcs[b]) && same(a, b))
        })
        .collect()
}

/// `partial` over `calls`, building each value list once however many calls read it.
///
/// The calls that would rebuild an earlier call's list are left out of `partial` and take
/// that call's state columns (the same arrays) afterwards, so the result has one state per call
/// exactly as `partial(calls)` would.
pub(crate) fn sharing_lists(
    calls: &[AggCall],
    partial: impl FnOnce(&[AggCall]) -> Result<Partial, RuntimeError>,
) -> Result<Partial, RuntimeError> {
    let funcs: Vec<AggFunc> = calls.iter().map(|c| c.func).collect();
    let twin = twins(
        &funcs,
        |a, b| matches!((&calls[a].values, &calls[b].values), (Some(x), Some(y)) if Arc::ptr_eq(x, y)),
    );
    if twin.iter().all(Option::is_none) {
        return partial(calls);
    }
    let own: Vec<AggCall> = calls
        .iter()
        .zip(&twin)
        .filter(|(_, t)| t.is_none())
        .map(|(c, _)| AggCall::with_key(c.func, c.values.clone(), c.key.clone()))
        .collect();
    let mut p = partial(&own)?;
    // Each call's position among the calls `partial` saw: its own, or its twin's.
    let mut slot: Vec<usize> = Vec::with_capacity(calls.len());
    let mut owned = 0;
    for t in &twin {
        slot.push(match t {
            Some(b) => slot[*b],
            None => {
                owned += 1;
                owned - 1
            }
        });
    }
    p.states = slot.iter().map(|&s| p.states[s].clone()).collect();
    Ok(p)
}

/// For each aggregate, the earlier one whose state is the same array in every one of `parts`,
/// so that concatenating and merging it once serves both.
pub(crate) fn state_twins(parts: &[Partial], funcs: &[AggFunc]) -> Vec<Option<usize>> {
    twins(funcs, |a, b| {
        parts
            .iter()
            .all(|p| Arc::ptr_eq(&p.states[a][0], &p.states[b][0]))
    })
}

/// Each `Quantile` among `funcs` whose state another quantile shares, finalized with the rest of
/// its set; `None` for every other aggregate, which finalizes on its own.
///
/// The shared list is selected from once for the whole set: a large group samples once and
/// passes over its values twice, and a small one is copied once, instead of either once per
/// fraction. `Median` is not folded in, because it averages the two middle values with
/// `f64::midpoint` where a linear quantile at 0.5 interpolates, and the two can differ in the
/// last bit.
pub(crate) fn finalize_shared_quantiles(
    funcs: &[AggFunc],
    states: &[Vec<ArrayRef>],
) -> Result<Vec<Option<ArrayRef>>, RuntimeError> {
    let fraction = |a: usize| match funcs[a] {
        AggFunc::Quantile(q, interpolation) => Some((q.get(), interpolation)),
        _ => None,
    };
    let mut out: Vec<Option<ArrayRef>> = vec![None; funcs.len()];
    for a in 0..funcs.len() {
        if out[a].is_some() || fraction(a).is_none() {
            continue;
        }
        let set: Vec<(usize, (f64, QuantileInterpolation))> = (a..funcs.len())
            .filter(|&b| Arc::ptr_eq(&states[a][0], &states[b][0]))
            .filter_map(|b| fraction(b).map(|f| (b, f)))
            .collect();
        if set.len() < 2 {
            continue;
        }
        let fractions: Vec<_> = set.iter().map(|&(_, f)| f).collect();
        for ((b, _), column) in set
            .iter()
            .zip(finalize_quantiles(&states[a][0], &fractions)?)
        {
            out[*b] = Some(column);
        }
    }
    Ok(out)
}

/// The quantile of each group of `state` at every one of `fractions`, one column per fraction,
/// each what `finalize_quantile` returns for that fraction alone.
fn finalize_quantiles(
    state: &ArrayRef,
    fractions: &[(f64, QuantileInterpolation)],
) -> Result<Vec<ArrayRef>, RuntimeError> {
    use rayon::prelude::*;

    let list = state.as_list::<i32>();
    let rows: Vec<Vec<Option<f64>>> = (0..list.len())
        .into_par_iter()
        .map(|row| -> Result<Vec<Option<f64>>, RuntimeError> {
            let group = list.value(row);
            let n = group.len();
            if n >= select::PAR_SELECT_MIN
                && group.data_type() == &DataType::Float64
                && group.null_count() == 0
            {
                // Each fraction's rank, the rank after it when it interpolates, and how far
                // between the two it lies.
                let ranks: Vec<(usize, usize, f64)> = fractions
                    .iter()
                    .map(|&(q, interpolation)| {
                        let (rank, frac) = quantile_rank(n, q, interpolation);
                        let next = usize::from(reads_next(n, rank, frac, interpolation));
                        (rank, rank + next, frac)
                    })
                    .collect();
                let pairs: Vec<(usize, usize)> = ranks.iter().map(|r| (r.0, r.1)).collect();
                let values = group.as_primitive::<Float64Type>().values();
                if let Some(got) = select::select_rank_sets(values, &pairs) {
                    return Ok(got
                        .iter()
                        .zip(ranks.iter().zip(fractions))
                        .map(|(g, (r, &(_, interpolation)))| {
                            Some(interpolate(g[0], g[g.len() - 1], r.2, interpolation))
                        })
                        .collect());
                }
            }
            // One copy serves every fraction: a selection leaves the values the same multiset.
            let mut v = group_values_f64(&group, "quantile")?;
            Ok(fractions
                .iter()
                .map(|&(q, interpolation)| {
                    (!v.is_empty()).then(|| quickselect_quantile(&mut v, q, interpolation))
                })
                .collect())
        })
        .collect::<Result<_, _>>()?;
    Ok((0..fractions.len())
        .map(|k| Arc::new(rows.iter().map(|r| r[k]).collect::<Float64Array>()) as ArrayRef)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agg::{combine, finalize, partial, Fraction, QuantileInterpolation};
    use arrow::array::{Array, ArrayRef, Float64Array, Int64Array};

    fn q(x: f64) -> AggFunc {
        AggFunc::Quantile(Fraction::new(x), QuantileInterpolation::Linear)
    }

    /// A column with nulls, a NaN and a signed zero, split into three morsels.
    fn morsels() -> Vec<ArrayRef> {
        let all: Vec<Option<f64>> = (0..300)
            .map(|i| match i % 17 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(-0.0),
                _ => Some(((i * 7919) % 211) as f64 - 100.0),
            })
            .collect();
        all.chunks(100)
            .map(|c| Arc::new(Float64Array::from(c.to_vec())) as ArrayRef)
            .collect()
    }

    /// Every aggregate over `funcs`, computed with one input array shared by all of them and
    /// again with a separate copy per aggregate, which shares nothing.
    fn both_ways(keys: bool, funcs: &[AggFunc]) -> (Vec<ArrayRef>, Vec<ArrayRef>) {
        let run = |share: bool| {
            let parts: Vec<Partial> = morsels()
                .iter()
                .map(|m| {
                    let calls: Vec<AggCall> = funcs
                        .iter()
                        .map(|&f| {
                            let v = if share {
                                m.clone()
                            } else {
                                Arc::new(Float64Array::from(m.to_data())) as ArrayRef
                            };
                            AggCall::new(f, Some(v))
                        })
                        .collect();
                    let k: Vec<ArrayRef> = if keys {
                        let ids: Vec<i64> = (0..m.len() as i64).map(|i| i % 3).collect();
                        vec![Arc::new(Int64Array::from(ids))]
                    } else {
                        Vec::new()
                    };
                    partial(&k, &calls, m.len()).unwrap()
                })
                .collect();
            finalize(funcs, &combine(&parts, funcs).unwrap()).unwrap()
        };
        (run(true), run(false))
    }

    #[test]
    fn shared_lists_answer_what_separate_ones_do() {
        let funcs = [
            q(0.5),
            AggFunc::Sum,
            q(0.9),
            AggFunc::Median,
            AggFunc::ListAgg,
            AggFunc::Mad,
            AggFunc::QuantileDisc(Fraction::new(0.25)),
        ];
        for keys in [false, true] {
            let (shared, separate) = both_ways(keys, &funcs);
            assert_eq!(shared.len(), separate.len());
            for (a, b) in shared.iter().zip(&separate) {
                assert_eq!(a.to_data(), b.to_data(), "keys={keys}");
            }
        }
    }

    #[test]
    fn quantiles_of_different_columns_keep_their_own_lists() {
        let a: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0, 4.0]));
        let b: ArrayRef = Arc::new(Float64Array::from(vec![10.0, 20.0, 30.0, 40.0]));
        let funcs = [q(0.5), q(0.5), q(1.0)];
        let calls = vec![
            AggCall::new(funcs[0], Some(a.clone())),
            AggCall::new(funcs[1], Some(b)),
            AggCall::new(funcs[2], Some(a)),
        ];
        let p = partial(&[], &calls, 4).unwrap();
        let got: Vec<f64> = finalize(&funcs, &p)
            .unwrap()
            .iter()
            .map(|c| c.as_primitive::<arrow::datatypes::Float64Type>().value(0))
            .collect();
        assert_eq!(got, vec![2.5, 25.0, 4.0]);
    }

    #[test]
    fn a_shared_list_is_built_and_merged_once() {
        let funcs = [q(0.5), AggFunc::ListAgg, q(0.9), AggFunc::Median];
        let parts: Vec<Partial> = morsels()
            .iter()
            .map(|m| {
                let calls: Vec<AggCall> = funcs
                    .iter()
                    .map(|&f| AggCall::new(f, Some(m.clone())))
                    .collect();
                partial(&[], &calls, m.len()).unwrap()
            })
            .collect();
        // `ListAgg` keeps nulls, so it is the one aggregate here that must not share.
        assert_eq!(
            state_twins(&parts, &funcs),
            vec![None, None, Some(0), Some(0)]
        );
        let merged = combine(&parts, &funcs).unwrap();
        assert_eq!(
            state_twins(&[merged], &funcs),
            vec![None, None, Some(0), Some(0)]
        );
    }

    /// Quantiles finalized together answer what each finalizes to alone, for a group large
    /// enough to select in parallel, a small one and an empty one, under every interpolation.
    #[test]
    fn quantiles_finalized_together_answer_what_each_does_alone() {
        use crate::keys::float_total_cmp;
        use arrow::array::ListArray;
        use arrow::buffer::OffsetBuffer;
        use arrow::datatypes::Field;
        use QuantileInterpolation::{Higher, Linear, Lower, Midpoint, Nearest};

        let big = select::PAR_SELECT_MIN + 4_099;
        let values: Vec<f64> = (0..big + 9)
            .map(|i| match i % 211 {
                0 => f64::NAN,
                1 => -0.0,
                _ => ((i * 2_654_435_761) % 100_003) as f64 / 3.0,
            })
            .collect();
        let child: ArrayRef = Arc::new(Float64Array::from(values));
        let field = Arc::new(Field::new(
            "item",
            arrow::datatypes::DataType::Float64,
            true,
        ));
        let offsets = OffsetBuffer::from_lengths([big, 9, 0]);
        let state: ArrayRef = Arc::new(ListArray::try_new(field, offsets, child, None).unwrap());
        for interpolation in [Linear, Lower, Higher, Nearest, Midpoint] {
            let qs = [0.5, 0.9, 0.99, 0.5001, 0.0, 1.0, 0.37];
            let fractions: Vec<_> = qs.iter().map(|&q| (q, interpolation)).collect();
            let together = finalize_quantiles(&state, &fractions).unwrap();
            for (&q, got) in qs.iter().zip(&together) {
                let alone = super::super::finalize_quantile(&state, q, interpolation).unwrap();
                let (a, b) = (
                    got.as_primitive::<Float64Type>(),
                    alone.as_primitive::<Float64Type>(),
                );
                assert_eq!(a.len(), 3);
                for row in 0..3 {
                    assert_eq!(a.is_null(row), b.is_null(row), "q={q} {interpolation:?}");
                    if a.is_valid(row) {
                        assert!(
                            float_total_cmp(a.value(row), b.value(row)).is_eq(),
                            "q={q} {interpolation:?} row {row}: {} vs {}",
                            a.value(row),
                            b.value(row)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn every_listed_func_builds_and_merges_the_median_list() {
        use crate::agg::dispatch::accumulate;
        use crate::agg::group::merge_state;
        let values = &morsels()[0];
        let ids: Vec<u32> = (0..values.len() as u32).map(|i| i % 3).collect();
        let reference = super::super::median_state(values, &ids, 3).unwrap();
        let merge_ids = [1u32, 0, 1];
        let merged = super::super::merge_median(&reference, &merge_ids, 2).unwrap();
        for func in [
            AggFunc::Median,
            q(0.3),
            AggFunc::QuantileDisc(Fraction::new(0.3)),
            AggFunc::Mad,
            AggFunc::Entropy,
            AggFunc::Histogram,
            AggFunc::NLength(500),
            AggFunc::LCount(500),
            AggFunc::AuN,
        ] {
            assert!(keeps_value_list(func), "{}", func.name());
            let state = accumulate(func, Some(values), &ids, 3).unwrap();
            assert_eq!(state.len(), 1, "{}", func.name());
            assert_eq!(state[0].to_data(), reference.to_data(), "{}", func.name());
            let m = merge_state(func, &state, &merge_ids, 2).unwrap();
            assert_eq!(m[0].to_data(), merged.to_data(), "{}", func.name());
        }
        assert!(!keeps_value_list(AggFunc::ListAgg));
    }
}
