//! Fused multi-aggregate accumulation — read `group_ids` once for all simple
//! scalar aggregates instead of once per aggregate.
//!
//! [`partial`](super::partial) computes the dense `group_ids` once, then runs one
//! scatter-add pass *per* aggregate ([`super::accumulate`]). With N aggregates that
//! streams the `group_ids` array N times. This module fuses the *simple scalar*
//! aggregates — `sum` / `count` / `count(*)` / `min` / `max` / `mean` — into a
//! single linear scan that visits each row once and updates every fused
//! accumulator, so `group_ids` (and the row-index walk) are read exactly once.
//!
//! **Bit-identical by construction.** Each accumulator owns only its own state and
//! the fused loop visits rows in the same `0..num_rows` order as the per-call
//! kernels, so the per-(group, column) sequence of operations is unchanged — this is
//! a pure loop-interchange of independent scatter-adds. The arms below reproduce the
//! exact kernels in [`super::accum`] and [`super::var::count_non_null`], including
//! the no-null fast paths and the `i64` checked-add overflow error, so the result
//! equals the per-call path element-for-element (and the seq==par==dist oracle and
//! the DuckDB differential tests stay green). Complex aggregates (var, median,
//! arg_min/max, covar, product, bit/bool, distinct/quantile sketches) are not fused
//! and keep their existing per-call path untouched.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Decimal128Array, Float64Array, Int64Array, StringArray,
};
use arrow::datatypes::{DataType, Decimal128Type, Float64Type, Int64Type};

use super::accum::{masked_decimal, masked_f64, masked_i64};
use super::{AggCall, AggFunc};
use crate::error::RuntimeError;

/// One fused scalar accumulator. Null-ness and type are baked into the variant so
/// the hot `update` arm carries no per-row dtype dispatch and preserves the per-call
/// kernels' no-null fast paths. Each holds a borrow of its (already pre-evaluated)
/// value array plus its own per-group state — accumulators never alias.
enum FusedAcc<'a> {
    /// `sum` over a no-null `Float64` column: scatter-add straight from the values
    /// slice, every group valid (mirrors `sum_acc`'s no-null fast path).
    SumF64NoNull {
        v: &'a [f64],
        sums: Vec<f64>,
    },
    SumF64 {
        v: &'a Float64Array,
        sums: Vec<f64>,
        valid: Vec<bool>,
    },
    /// `sum` over a no-null `Int64` column: scatter-add straight from the values slice with
    /// no per-row validity branch and no per-row `valid` write, since every group is non-empty
    /// and therefore all-valid. The exact counterpart of `SumF64NoNull`, and of the no-null arm
    /// `accum::sum_acc` has had all along — this module's docstring claims to reproduce
    /// "the no-null fast paths" and, for `Int64` alone, did not. Integer `sum` is the most
    /// common aggregate in every suite the engine is measured on, so fusing two of them made
    /// each *slower per row* than not fusing at all.
    SumI64NoNull {
        v: &'a [i64],
        sums: Vec<i64>,
        wide: Option<Vec<i128>>,
    },
    /// `sum` over `Int64` with **checked** add — a wrap would be a wrong answer.
    ///
    /// `wide` is `None` until an `i64` running total overflows, at which point the whole
    /// accumulator promotes to `i128` and stays there. See [`super::promote_wide`] for why the
    /// running total must not be what decides the query.
    SumI64 {
        v: &'a Int64Array,
        sums: Vec<i64>,
        valid: Vec<bool>,
        wide: Option<Vec<i128>>,
    },
    SumDecimal {
        v: &'a Decimal128Array,
        sums: Vec<i128>,
        valid: Vec<bool>,
        precision: u8,
        scale: i8,
    },
    /// An integer `mean`'s sum half over a no-null `Int64` column, accumulated into the exact
    /// 128-bit state (`agg::MEAN_INT_ACCUMULATOR`) *from the `Int64` input*. Widening the
    /// column first would route this to `SumDecimal`, which reads 16 bytes per row instead of
    /// 8 and pays a `checked_add` the integer sum provably cannot need — see
    /// `accum::mean_sum_i128` for why `i128` cannot overflow here.
    MeanSumI64NoNull {
        v: &'a [i64],
        sums: Vec<i128>,
    },
    /// The nullable counterpart of [`FusedAcc::MeanSumI64NoNull`].
    MeanSumI64 {
        v: &'a Int64Array,
        sums: Vec<i128>,
        valid: Vec<bool>,
    },
    /// `count(*)` — every row counts, no value column.
    CountStar {
        counts: Vec<i64>,
    },
    /// `count(col)` over a no-null column — every row counts (skips the validity
    /// bitmap check, mirroring `count_non_null`'s fast path).
    CountNoNull {
        counts: Vec<i64>,
    },
    CountNull {
        v: &'a dyn Array,
        counts: Vec<i64>,
    },
    MinMaxI64 {
        v: &'a Int64Array,
        cur: Vec<i64>,
        valid: Vec<bool>,
        is_min: bool,
    },
    MinMaxF64 {
        v: &'a Float64Array,
        cur: Vec<f64>,
        valid: Vec<bool>,
        is_min: bool,
    },
    MinMaxDecimal {
        v: &'a Decimal128Array,
        cur: Vec<i128>,
        valid: Vec<bool>,
        is_min: bool,
        precision: u8,
        scale: i8,
    },
    MinMaxStr {
        v: &'a StringArray,
        cur: Vec<Option<String>>,
        is_min: bool,
    },
}

/// Run one accumulator arm's body over a block of rows, resolving the group id per row.
///
/// The whole point of the arms below: the `match` that selects an arm happens **once per
/// block**, not once per row, so each arm's body compiles to a tight monomorphic loop over
/// `start..end` with the concrete array type in hand. Writing the loop inside every arm by
/// hand would be the same code twelve times, and the twelfth would eventually differ from the
/// first.
///
/// The bracketed names are the arm's state `Vec`s, rebound as `&mut` slices before the loop.
/// Indexed through the `&mut Vec` instead, every store may alias the `Vec`'s own header (its
/// pointer and length are machine words like the state), so LLVM reloads both on every row;
/// a `&mut` slice is `noalias`, which also lets the value array's buffer pointer stay in a
/// register. On h2o-groupby q4 those reloads were the hottest instructions in the profile.
macro_rules! block_loop {
    ($ids:expr, $start:expr, $end:expr, [$($state:ident),*], |$i:ident, $g:ident| $body:block) => {
        {
            $(let $state = $state.as_mut_slice();)*
            for $i in $start..$end {
                let $g = $ids[$i] as usize;
                $body
            }
        }
    };
}

/// What an accumulator computes, when another in the same scan may compute the same vector.
///
/// `Counter` is `CountStar` and `CountNoNull`: one update arm, `counts[g] += 1`, that never
/// reads a value. `SumF64` is a no-null `Float64` sum, keyed by the slice it reads: equal
/// slices give equal sums, added in the same row order by the same arm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shared {
    Counter,
    SumF64(*const f64, usize),
}

impl FusedAcc<'_> {
    /// The vector this accumulator computes, if another in the scan may compute it too.
    fn shared(&self) -> Option<Shared> {
        match self {
            FusedAcc::CountStar { .. } | FusedAcc::CountNoNull { .. } => Some(Shared::Counter),
            FusedAcc::SumF64NoNull { v, .. } => Some(Shared::SumF64(v.as_ptr(), v.len())),
            _ => None,
        }
    }

    /// Take `owner`'s state, which [`Self::shared`] says is the one this would have computed.
    fn fill_from(&mut self, owner: &FusedAcc<'_>) {
        match (self, owner) {
            (
                FusedAcc::CountStar { counts } | FusedAcc::CountNoNull { counts },
                FusedAcc::CountStar { counts: ran } | FusedAcc::CountNoNull { counts: ran },
            ) => counts.clone_from(ran),
            (FusedAcc::SumF64NoNull { sums, .. }, FusedAcc::SumF64NoNull { sums: ran, .. }) => {
                sums.clone_from(ran);
            }
            _ => unreachable!("only accumulators with equal `shared` keys are paired"),
        }
    }

    /// Apply rows `start..end` (whose group ids are `ids[start..end]`) to this accumulator.
    /// Infallible except `SumI64`/`SumDecimal`, whose `checked_add` propagates
    /// [`RuntimeError::SumOverflow`].
    ///
    /// Takes a *block* rather than a row because the enum dispatch is otherwise the operator.
    /// The driver used to call a per-row `update`, so a three-aggregate group-by over 10M rows
    /// paid **30M** `match`es on top of the arithmetic — measured at ~1.5 ns per row per
    /// aggregate against DuckDB's ~0.29, which was most of a low-cardinality group-by's cost
    /// (2.49x DuckDB on a single `sum` into 100 groups, 3.55x on three).
    ///
    /// **Bit-identical to the per-row form**, and for the same reason the module docstring
    /// gives: accumulators never alias, and each still sees every row exactly once in
    /// increasing `i`. Only the interleaving *between* accumulators changes, which no
    /// accumulator can observe.
    #[inline]
    fn update_block(&mut self, ids: &[u32], start: usize, end: usize) -> Result<(), RuntimeError> {
        match self {
            // The two no-null sums walk *zipped slices* rather than indexing by `i`. Both
            // slices are bounds-checked once, at the slicing, instead of twice per row, which
            // is what lets the loop body reduce to a load, an indexed add and a store. Every
            // other arm has to index, because it consults a validity bitmap by position.
            FusedAcc::SumF64NoNull { v, sums } => {
                for (&gid, &x) in ids[start..end].iter().zip(&v[start..end]) {
                    sums[gid as usize] += x;
                }
            }
            FusedAcc::SumI64NoNull { v, sums, wide } => {
                // One branch per *block*, not per row: once promoted, the accumulator stays
                // wide for the rest of the aggregation.
                if let Some(w) = wide {
                    for (&gid, &x) in ids[start..end].iter().zip(&v[start..end]) {
                        w[gid as usize] += i128::from(x);
                    }
                    return Ok(());
                }
                for (n_done, (&gid, &x)) in ids[start..end].iter().zip(&v[start..end]).enumerate() {
                    let slot = &mut sums[gid as usize];
                    // Checked throughout, exactly as `accum::sum_acc` is: a silent i64 wrap
                    // would be a wrong answer. It costs a not-taken branch, not a fast path —
                    // provided the error is built only when it is taken (see `accum::sum_acc`).
                    match slot.checked_add(x) {
                        Some(n) => *slot = n,
                        // Not an error — the *running* total overflowed. Promote and finish
                        // this block wide, starting at the row that did not fit.
                        None => {
                            let mut w = super::promote_wide(sums);
                            let from = start + n_done;
                            for (&g2, &x2) in ids[from..end].iter().zip(&v[from..end]) {
                                w[g2 as usize] += i128::from(x2);
                            }
                            *wide = Some(w);
                            return Ok(());
                        }
                    }
                }
            }
            FusedAcc::SumF64 { v, sums, valid } => {
                block_loop!(ids, start, end, [sums, valid], |i, g| {
                    if v.is_valid(i) {
                        sums[g] += v.value(i);
                        valid[g] = true;
                    }
                })
            }
            FusedAcc::SumI64 {
                v,
                sums,
                valid,
                wide,
            } => {
                if let Some(w) = wide {
                    block_loop!(ids, start, end, [w, valid], |i, g| {
                        if v.is_valid(i) {
                            w[g] += i128::from(v.value(i));
                            valid[g] = true;
                        }
                    });
                    return Ok(());
                }
                // Slices for the aliasing reason `block_loop!` gives.
                let (sums, valid) = (sums.as_mut_slice(), valid.as_mut_slice());
                for i in start..end {
                    let g = ids[i] as usize;
                    if !v.is_valid(i) {
                        continue;
                    }
                    let slot = &mut sums[g];
                    match slot.checked_add(v.value(i)) {
                        Some(n) => *slot = n,
                        None => {
                            let mut w = super::promote_wide(sums);
                            // Re-walk from the row that did not fit — it has not been added
                            // to `sums`, and its `valid` bit is set after the match, so the
                            // wide pass owns both.
                            for (off, &gid) in ids[i..end].iter().enumerate() {
                                let j = i + off;
                                let gj = gid as usize;
                                if v.is_valid(j) {
                                    w[gj] += i128::from(v.value(j));
                                    valid[gj] = true;
                                }
                            }
                            *wide = Some(w);
                            return Ok(());
                        }
                    }
                    valid[g] = true;
                }
            }
            FusedAcc::SumDecimal { v, sums, valid, .. } => {
                block_loop!(ids, start, end, [sums, valid], |i, g| {
                    if v.is_valid(i) {
                        // checked_add: a decimal SUM past i128 range errors, not wraps (as the
                        // i64 SumInt arm above does).
                        sums[g] = sums[g]
                            .checked_add(v.value(i))
                            .ok_or(RuntimeError::SumOverflow)?;
                        valid[g] = true;
                    }
                })
            }
            FusedAcc::MeanSumI64NoNull { v, sums } => {
                // Unchecked by proof, not by omission: `i128` holds `n · 2^63` for every
                // addressable `n` (`accum::mean_sum_i128`). Zipped slices for the reason the
                // no-null sums give above.
                let sums = sums.as_mut_slice();
                for (&gid, &x) in ids[start..end].iter().zip(&v[start..end]) {
                    sums[gid as usize] += i128::from(x);
                }
            }
            FusedAcc::MeanSumI64 { v, sums, valid } => {
                block_loop!(ids, start, end, [sums, valid], |i, g| {
                    if v.is_valid(i) {
                        sums[g] += i128::from(v.value(i));
                        valid[g] = true;
                    }
                })
            }
            FusedAcc::CountStar { counts } | FusedAcc::CountNoNull { counts } => {
                // A slice, not the `&mut Vec`: through the `Vec` every `i64` store may alias the
                // `Vec`'s own header (its pointer and length are 64-bit words too), so LLVM
                // reloads both on every row — measured as the hottest instructions of h2o q4.
                let counts = counts.as_mut_slice();
                for &gid in &ids[start..end] {
                    counts[gid as usize] += 1;
                }
            }
            FusedAcc::CountNull { v, counts } => {
                block_loop!(ids, start, end, [counts], |i, g| {
                    if v.is_valid(i) {
                        counts[g] += 1;
                    }
                })
            }
            FusedAcc::MinMaxI64 {
                v,
                cur,
                valid,
                is_min,
            } => {
                block_loop!(ids, start, end, [cur, valid], |i, g| {
                    if v.is_valid(i) {
                        let val = v.value(i);
                        if !valid[g] || (*is_min && val < cur[g]) || (!*is_min && val > cur[g]) {
                            cur[g] = val;
                            valid[g] = true;
                        }
                    }
                })
            }
            FusedAcc::MinMaxF64 {
                v,
                cur,
                valid,
                is_min,
            } => {
                block_loop!(ids, start, end, [cur, valid], |i, g| {
                    if v.is_valid(i) {
                        let val = v.value(i);
                        // Same total order the per-call `minmax_acc` uses (`crate::keys`), not
                        // raw IEEE `<`/`>` — otherwise NaN never wins here and the fused path
                        // disagrees with the per-call path, which
                        // `fused_minmax_nan_matches_per_call` pins.
                        let ord = crate::keys::float_total_cmp(val, cur[g]);
                        let wins = if *is_min {
                            ord == std::cmp::Ordering::Less
                        } else {
                            ord == std::cmp::Ordering::Greater
                        };
                        if !valid[g] || wins {
                            cur[g] = val;
                            valid[g] = true;
                        }
                    }
                })
            }
            FusedAcc::MinMaxDecimal {
                v,
                cur,
                valid,
                is_min,
                ..
            } => {
                block_loop!(ids, start, end, [cur, valid], |i, g| {
                    if v.is_valid(i) {
                        let val = v.value(i);
                        if !valid[g] || (*is_min && val < cur[g]) || (!*is_min && val > cur[g]) {
                            cur[g] = val;
                            valid[g] = true;
                        }
                    }
                })
            }
            FusedAcc::MinMaxStr { v, cur, is_min } => {
                block_loop!(ids, start, end, [cur], |i, g| {
                    if v.is_valid(i) {
                        let val = v.value(i);
                        let replace = match &cur[g] {
                            None => true,
                            Some(c) => {
                                (*is_min && val < c.as_str()) || (!*is_min && val > c.as_str())
                            }
                        };
                        if replace {
                            cur[g] = Some(val.to_string());
                        }
                    }
                })
            }
        }
        Ok(())
    }

    /// Materialize the finished state column — the exact constructor the per-call
    /// kernel uses, so the bytes match.
    fn finish(self) -> Result<ArrayRef, RuntimeError> {
        Ok(match self {
            FusedAcc::SumF64NoNull { sums, .. } => {
                let n = sums.len();
                Arc::new(masked_f64(sums, vec![true; n]))
            }
            // An `Int64` `SUM` finishes bare when its total fits, and as its exact 128-bit
            // state when a promoted accumulator's does not (`agg::int_sum`).
            FusedAcc::SumI64NoNull { sums, wide, .. } => {
                let n = sums.len();
                match wide {
                    Some(w) => super::int_sum::from_i128(w, vec![true; n])?,
                    None => Arc::new(masked_i64(sums, vec![true; n])),
                }
            }
            FusedAcc::SumF64 { sums, valid, .. } => Arc::new(masked_f64(sums, valid)),
            FusedAcc::SumI64 {
                sums, valid, wide, ..
            } => match wide {
                Some(w) => super::int_sum::from_i128(w, valid)?,
                None => Arc::new(masked_i64(sums, valid)),
            },
            FusedAcc::SumDecimal {
                sums,
                valid,
                precision,
                scale,
                ..
            } => masked_decimal(sums, valid, precision, scale)?,
            FusedAcc::MeanSumI64NoNull { sums, .. } => {
                let n = sums.len();
                mean_int_state(sums, vec![true; n])?
            }
            FusedAcc::MeanSumI64 { sums, valid, .. } => mean_int_state(sums, valid)?,
            FusedAcc::CountStar { counts }
            | FusedAcc::CountNoNull { counts }
            | FusedAcc::CountNull { counts, .. } => Arc::new(Int64Array::from(counts)),
            FusedAcc::MinMaxI64 { cur, valid, .. } => Arc::new(masked_i64(cur, valid)),
            FusedAcc::MinMaxF64 { cur, valid, .. } => Arc::new(masked_f64(cur, valid)),
            FusedAcc::MinMaxDecimal {
                cur,
                valid,
                precision,
                scale,
                ..
            } => masked_decimal(cur, valid, precision, scale)?,
            FusedAcc::MinMaxStr { cur, .. } => Arc::new(StringArray::from(cur)),
        })
    }
}

/// Whether `func` is a scalar aggregate this module can fuse (subject also to a
/// supported value dtype, checked in `classify`).
fn is_fusable_func(func: AggFunc) -> bool {
    matches!(
        func,
        AggFunc::Sum
            | AggFunc::Count
            | AggFunc::CountStar
            | AggFunc::Min
            | AggFunc::Max
            | AggFunc::Mean
    )
}

/// Build the fused accumulator(s) for one call, or `None` if it cannot be fused
/// (complex func, two-input, missing input, or an unsupported value dtype — those
/// fall back to the per-call path, which emits the canonical error if any).
/// `mean` yields two accumulators (`[sum, count]`) to match `accumulate`/`finalize_mean`.
fn classify<'a>(call: &'a AggCall, num_groups: usize) -> Option<Vec<FusedAcc<'a>>> {
    if call.key.is_some() {
        return None;
    }
    match call.func {
        AggFunc::CountStar => Some(vec![FusedAcc::CountStar {
            counts: vec![0; num_groups],
        }]),
        AggFunc::Count => Some(vec![count_acc(call.values.as_ref()?, num_groups)]),
        AggFunc::Sum => Some(vec![sum_acc(call.values.as_ref()?, num_groups)?]),
        AggFunc::Min => Some(vec![minmax_acc(call.values.as_ref()?, num_groups, true)?]),
        AggFunc::Max => Some(vec![minmax_acc(call.values.as_ref()?, num_groups, false)?]),
        AggFunc::Mean => {
            let v = call.values.as_ref()?;
            Some(vec![mean_sum_acc(v, num_groups)?, count_acc(v, num_groups)])
        }
        _ => None,
    }
}

/// The sum half of a fused `mean`: an integer input accumulates into the exact 128-bit state
/// straight from its `Int64` column, everything else is the ordinary [`sum_acc`].
///
/// This is the fused mirror of `accum::mean_sum_i128`, and it exists for the same reason: an
/// `AVG` needs a sum wider than its input, and the cheap way to get one is a wider
/// *accumulator*, not a widened copy of the column.
fn mean_sum_acc(values: &ArrayRef, num_groups: usize) -> Option<FusedAcc<'_>> {
    if !matches!(values.data_type(), DataType::Int64) {
        return sum_acc(values, num_groups);
    }
    let v = values.as_primitive::<Int64Type>();
    Some(if v.null_count() == 0 {
        FusedAcc::MeanSumI64NoNull {
            v: v.values(),
            sums: vec![0; num_groups],
        }
    } else {
        FusedAcc::MeanSumI64 {
            v,
            sums: vec![0; num_groups],
            valid: vec![false; num_groups],
        }
    })
}

/// Materialize an integer `mean`'s sum state, in the one type `finalize_mean` reads it as.
fn mean_int_state(sums: Vec<i128>, valid: Vec<bool>) -> Result<ArrayRef, RuntimeError> {
    let DataType::Decimal128(precision, scale) = super::MEAN_INT_ACCUMULATOR else {
        unreachable!("MEAN_INT_ACCUMULATOR is a Decimal128 by construction")
    };
    masked_decimal(sums, valid, precision, scale)
}

fn count_acc(values: &ArrayRef, num_groups: usize) -> FusedAcc<'_> {
    if values.null_count() == 0 {
        FusedAcc::CountNoNull {
            counts: vec![0; num_groups],
        }
    } else {
        FusedAcc::CountNull {
            v: values.as_ref(),
            counts: vec![0; num_groups],
        }
    }
}

fn sum_acc(values: &ArrayRef, num_groups: usize) -> Option<FusedAcc<'_>> {
    Some(match values.data_type() {
        DataType::Float64 => {
            let v = values.as_primitive::<Float64Type>();
            if v.null_count() == 0 {
                FusedAcc::SumF64NoNull {
                    v: v.values(),
                    sums: vec![0.0; num_groups],
                }
            } else {
                FusedAcc::SumF64 {
                    v,
                    sums: vec![0.0; num_groups],
                    valid: vec![false; num_groups],
                }
            }
        }
        DataType::Int64 => {
            let v = values.as_primitive::<Int64Type>();
            if v.null_count() == 0 {
                FusedAcc::SumI64NoNull {
                    v: v.values(),
                    sums: vec![0; num_groups],
                    wide: None,
                }
            } else {
                FusedAcc::SumI64 {
                    v,
                    sums: vec![0; num_groups],
                    valid: vec![false; num_groups],
                    wide: None,
                }
            }
        }
        // No no-null arm for decimal, unlike the two above: it was built, measured and
        // removed — see `accum::sum_acc`'s decimal arm for the numbers.
        DataType::Decimal128(_, s) => FusedAcc::SumDecimal {
            v: values.as_primitive::<Decimal128Type>(),
            sums: vec![0; num_groups],
            valid: vec![false; num_groups],
            precision: super::DECIMAL_SUM_PRECISION,
            scale: *s,
        },
        _ => return None, // unsupported dtype → per-call path emits the canonical error
    })
}

fn minmax_acc(values: &ArrayRef, num_groups: usize, is_min: bool) -> Option<FusedAcc<'_>> {
    Some(match values.data_type() {
        DataType::Int64 => FusedAcc::MinMaxI64 {
            v: values.as_primitive::<Int64Type>(),
            cur: vec![0; num_groups],
            valid: vec![false; num_groups],
            is_min,
        },
        DataType::Float64 => FusedAcc::MinMaxF64 {
            v: values.as_primitive::<Float64Type>(),
            cur: vec![0.0; num_groups],
            valid: vec![false; num_groups],
            is_min,
        },
        DataType::Decimal128(p, s) => FusedAcc::MinMaxDecimal {
            v: values.as_primitive::<Decimal128Type>(),
            cur: vec![0; num_groups],
            valid: vec![false; num_groups],
            is_min,
            precision: *p,
            scale: *s,
        },
        DataType::Utf8 => FusedAcc::MinMaxStr {
            v: values.as_any().downcast_ref::<StringArray>().expect("utf8"),
            cur: vec![None; num_groups],
            is_min,
        },
        _ => return None,
    })
}

/// Minimum fusable aggregates to bother fusing: below this a lone aggregate keeps
/// the proven per-call path (no `group_ids`-reuse win to gain).
const FUSE_THRESHOLD: usize = 2;

/// Rows per block in the fused scan. 8,192 `u32` group ids is 32 KiB — an L1-sized working
/// set, so every accumulator in a block sweeps the *same* ids out of cache. Big enough that
/// the per-block enum dispatch is amortized to nothing (one `match` per 8,192 rows), small
/// enough that the ids do not fall out of L1 before the last accumulator reads them. Half a
/// morsel (`bc_arrow` uses 16,384 rows), so a morsel is exactly two blocks and a short final
/// block is the common case rather than a special one.
const FUSE_BLOCK_ROWS: usize = 8_192;

/// Run one scatter-add pass over `group_ids` for every fusable call, writing each
/// fused call's state column(s) into `out[idx]` (positions match `calls`); leaves
/// non-fusable calls' slots `None` for the per-call path. A no-op (out untouched)
/// when fewer than [`FUSE_THRESHOLD`] calls are fusable.
pub(super) fn run_fused(
    calls: &[AggCall],
    group_ids: &[u32],
    num_groups: usize,
    out: &mut [Option<Vec<ArrayRef>>],
) -> Result<(), RuntimeError> {
    // Quick reject: enough fusable funcs to be worth a fused pass?
    if calls.iter().filter(|c| is_fusable_func(c.func)).count() < FUSE_THRESHOLD {
        return Ok(());
    }
    // NB: an interleaved (array-of-structs) state array — group `g`'s state for every
    // aggregate in one contiguous cache line, instead of one `Vec` per accumulator — was
    // implemented and A/B'd inside one binary. It does NOT pay off: `partial` runs per
    // *morsel*, so `num_groups` never exceeds the 16,384-row morsel and all the
    // accumulator arrays stay L2-resident whatever the layout. Measured at 2 M rows, five
    // aggregates: +2% at 10k groups, **-5%** at 1.5M groups. The per-aggregate cost is the
    // scatter's dependent load-modify-store, not a cache miss per accumulator.
    // Classify; an unsupported dtype drops a call back to per-call (None slot).
    let mut accs: Vec<FusedAcc> = Vec::new();
    let mut layout: Vec<(usize, usize)> = Vec::new(); // (call idx, n state cols)
    for (idx, call) in calls.iter().enumerate() {
        if !is_fusable_func(call.func) {
            continue;
        }
        if let Some(call_accs) = classify(call, num_groups) {
            layout.push((idx, call_accs.len()));
            accs.extend(call_accs);
        }
    }
    if layout.len() < FUSE_THRESHOLD {
        return Ok(()); // not enough actually fused (e.g. unsupported dtypes)
    }

    // Accumulators that compute the identical vector run once, and the rest are filled from
    // the first (see [`Shared`]).
    //
    // Counters arrive in bulk because **`Mean` expands to `[sum, count]`**: `avg(v1), avg(v2),
    // avg(v3)` over null-free columns is three sums and three *identical* counts, and
    // h2o-groupby q4 is exactly that shape over 10M rows — 30M increments to produce three
    // copies of one 100-element vector. `count(*)` beside a `count(<null-free col>)` is the same
    // identity. The same expansion puts `sum(x)` beside `avg(x)`'s sum half, two passes of one
    // arm over one slice: TPC-H q1 asks for `sum` and `avg` of both `l_quantity` and
    // `l_extendedprice`.
    //
    // Exact, not an approximation: a shared arm reads nothing but `group_ids` and the slice
    // its key names, in the same row order, so a copy is what the loop would have computed.
    // The copy is `num_groups` values once per duplicate, against a row per row of the morsel.
    let owner_of: Vec<Option<usize>> = (0..accs.len())
        .map(|i| {
            let key = accs[i].shared()?;
            (0..i).find(|&j| accs[j].shared() == Some(key))
        })
        .collect();

    // The fused scan, blocked: each accumulator sweeps one cache-resident block of
    // `group_ids` with its own tight monomorphic loop, then the next accumulator sweeps the
    // same block. That keeps both properties rather than trading one for the other — the
    // enum dispatch is paid per *block* instead of per row (see `update_block`), and
    // `group_ids` still stays hot rather than being streamed from DRAM once per aggregate,
    // which is what a plain accumulator-outer loop would do.
    for start in (0..group_ids.len()).step_by(FUSE_BLOCK_ROWS) {
        let end = (start + FUSE_BLOCK_ROWS).min(group_ids.len());
        for (acc, owner) in accs.iter_mut().zip(&owner_of) {
            if owner.is_none() {
                acc.update_block(group_ids, start, end)?;
            }
        }
    }

    // Fill each skipped accumulator from the one that ran. An owner is the first of its key,
    // so it always sits before its duplicates.
    for (d, owner) in owner_of.iter().enumerate() {
        if let Some(o) = *owner {
            let (ran, rest) = accs.split_at_mut(d);
            rest[0].fill_from(&ran[o]);
        }
    }

    // Reassemble each fused call's state columns into its output slot, in order.
    let mut accs = accs.into_iter();
    for (idx, n_cols) in layout {
        let mut cols = Vec::with_capacity(n_cols);
        for _ in 0..n_cols {
            cols.push(accs.next().expect("layout matches accs").finish()?);
        }
        out[idx] = Some(cols);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Decimal128Array, Float64Array, Int64Array};

    /// Reference oracle: the per-call kernel `partial` runs for a call the fused scan does
    /// not take (`accum::accumulate_call`). Not bare `accumulate`: an `Int64` `SUM`'s partial
    /// state is built one level up, in `accumulate_call` (`agg::int_sum`).
    fn per_call(calls: &[AggCall], group_ids: &[u32], num_groups: usize) -> Vec<Vec<ArrayRef>> {
        calls
            .iter()
            .map(|c| super::super::accum::accumulate_call(c, group_ids, num_groups).unwrap())
            .collect()
    }

    /// An `Int64` `SUM`'s finished value: its partial state -- bare, or the 128-bit form --
    /// finalized.
    fn int_sum(state: &ArrayRef) -> Result<Int64Array, RuntimeError> {
        let p = super::super::Partial {
            group_columns: Vec::new(),
            states: vec![vec![state.clone()]],
        };
        let out = super::super::finalize(&[AggFunc::Sum], &p)?.remove(0);
        Ok(out.as_primitive::<Int64Type>().clone())
    }

    fn fused(calls: &[AggCall], group_ids: &[u32], num_groups: usize) -> Vec<Vec<ArrayRef>> {
        let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
        run_fused(calls, group_ids, num_groups, &mut out).unwrap();
        out.into_iter()
            .map(|o| o.expect("all fused in these tests"))
            .collect()
    }

    fn assert_cols_eq(a: &[ArrayRef], b: &[ArrayRef]) {
        assert_eq!(a.len(), b.len(), "column count");
        for (x, y) in a.iter().zip(b) {
            assert_eq!(x.as_ref(), y.as_ref(), "fused != per-call");
        }
    }

    #[test]
    fn fused_equals_per_call_with_nulls() {
        // Mixed fusable set over i64 + f64, with nulls and 3 groups.
        let f: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(1.0),
            None,
            Some(3.5),
            Some(2.0),
            None,
            Some(4.0),
        ]));
        let i: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(10),
            Some(20),
            None,
            Some(5),
            Some(7),
            None,
        ]));
        let group_ids = [0u32, 1, 0, 2, 1, 2];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(f.clone())),
            AggCall::new(AggFunc::Count, Some(i.clone())),
            AggCall::new(AggFunc::CountStar, None),
            AggCall::new(AggFunc::Mean, Some(f.clone())),
            AggCall::new(AggFunc::Min, Some(i.clone())),
            AggCall::new(AggFunc::Max, Some(f.clone())),
        ];
        let want = per_call(&calls, &group_ids, 3);
        let got = fused(&calls, &group_ids, 3);
        for (w, g) in want.iter().zip(&got) {
            assert_cols_eq(w, g);
        }
    }

    /// The whole null-free numeric set must equal the per-call kernel — the common
    /// `sum, mean, min, max, count` shape.
    #[test]
    fn fused_equals_per_call_on_null_free_numeric() {
        let f: ArrayRef = Arc::new(Float64Array::from(vec![1.5, -2.0, 3.25, 0.0, 9.75, -1.0]));
        let i: ArrayRef = Arc::new(Int64Array::from(vec![10i64, 20, -5, 7, 0, 3]));
        let group_ids = [0u32, 1, 0, 2, 1, 2];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(f.clone())),
            AggCall::new(AggFunc::Mean, Some(f.clone())),
            AggCall::new(AggFunc::Min, Some(i.clone())),
            AggCall::new(AggFunc::Max, Some(f.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        for (w, g) in per_call(&calls, &group_ids, 3)
            .iter()
            .zip(&fused(&calls, &group_ids, 3))
        {
            assert_cols_eq(w, g);
        }
    }

    /// A leading `NaN` must survive `min`/`max` exactly as the per-call kernel leaves it:
    /// the first row of a group is taken verbatim, never compared against a sentinel.
    #[test]
    fn fused_minmax_nan_matches_per_call() {
        let f: ArrayRef = Arc::new(Float64Array::from(vec![f64::NAN, 1.0, 2.0, f64::NAN]));
        let group_ids = [0u32, 0, 1, 1];
        let calls = vec![
            AggCall::new(AggFunc::Min, Some(f.clone())),
            AggCall::new(AggFunc::Max, Some(f.clone())),
        ];
        for (w, g) in per_call(&calls, &group_ids, 2)
            .iter()
            .zip(&fused(&calls, &group_ids, 2))
        {
            assert_cols_eq(w, g);
        }
    }

    /// `-0.0` and `+0.0` compare equal, so the first row of the group wins — same as per-call.
    #[test]
    fn fused_signed_zero_matches_per_call() {
        let f: ArrayRef = Arc::new(Float64Array::from(vec![-0.0f64, 0.0, 0.0, -0.0]));
        let group_ids = [0u32, 0, 1, 1];
        let calls = vec![
            AggCall::new(AggFunc::Min, Some(f.clone())),
            AggCall::new(AggFunc::Max, Some(f.clone())),
        ];
        for (w, g) in per_call(&calls, &group_ids, 2)
            .iter()
            .zip(&fused(&calls, &group_ids, 2))
        {
            assert_cols_eq(w, g);
        }
    }

    #[test]
    fn fused_f64_sum_nonull_matches() {
        // No-null f64 sum must equal the per-call no-null fast path bit-for-bit.
        let f: ArrayRef = Arc::new(Float64Array::from(vec![1.1, 2.2, 3.3, 4.4, 5.5]));
        let group_ids = [0u32, 1, 0, 1, 0];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(f.clone())),
            AggCall::new(AggFunc::Sum, Some(f.clone())),
        ];
        let want = per_call(&calls, &group_ids, 2);
        let got = fused(&calls, &group_ids, 2);
        let w0 = want[0][0].as_primitive::<Float64Type>();
        let g0 = got[0][0].as_primitive::<Float64Type>();
        for k in 0..2 {
            assert_eq!(
                w0.value(k).to_bits(),
                g0.value(k).to_bits(),
                "bit-exact f64 sum"
            );
        }
    }

    /// The `Int64` counterpart of `fused_f64_sum_nonull_matches`, and the test whose absence
    /// let the two paths drift: `accum::sum_acc` has had a no-null integer fast path all along
    /// and the fused arm did not, so fusing two integer sums was *slower per row* than not
    /// fusing. Nothing failed — the answers agreed — which is exactly why only a test that
    /// exercises this shape keeps the arm from being dropped again.
    #[test]
    fn fused_i64_sum_nonull_matches_per_call() {
        let i: ArrayRef = Arc::new(Int64Array::from(vec![10i64, -20, 5, 7, 0, -3]));
        let group_ids = [0u32, 1, 0, 2, 1, 2];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(i.clone())),
            AggCall::new(AggFunc::Sum, Some(i.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let want = per_call(&calls, &group_ids, 3);
        let got = fused(&calls, &group_ids, 3);
        for (w, g) in want.iter().zip(&got) {
            assert_cols_eq(w, g);
        }
        // And the validity the no-null arm asserts rather than accumulates: every group is
        // non-empty, so every sum is non-null.
        let sums = int_sum(&got[0][0]).unwrap();
        assert_eq!(sums.null_count(), 0, "a no-null input yields no null sums");
    }

    /// A nullable `Int64` column must still take the validity-tracking arm, so a group whose
    /// every row is null comes back null rather than as a zero the no-null arm would assert.
    #[test]
    fn fused_i64_sum_with_nulls_keeps_group_validity() {
        let i: ArrayRef = Arc::new(Int64Array::from(vec![Some(4i64), None, Some(6), None]));
        let group_ids = [0u32, 1, 0, 1];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(i.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let want = per_call(&calls, &group_ids, 2);
        let got = fused(&calls, &group_ids, 2);
        assert_cols_eq(&want[0], &got[0]);
        let sums = int_sum(&got[0][0]).unwrap();
        assert_eq!(sums.value(0), 10);
        assert!(sums.is_null(1), "an all-null group sums to null, not 0");
    }

    /// A fused partial whose own total exceeds `i64` is not an error: it is a partial, and
    /// another partition may bring the grand total back. It keeps the exact total, and the
    /// overflow is raised where the true total is known — `finalize`.
    #[test]
    fn fused_sum_overflow_is_kept_exactly_and_raised_at_finalize() {
        let i: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, 1]));
        let group_ids = [0u32, 0];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(i.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let got = fused(&calls, &group_ids, 1);
        let exact = got[0][0].as_struct().column(0).clone();
        let exact = exact.as_primitive::<Decimal128Type>();
        assert_eq!(exact.value(0), i128::from(i64::MAX) + 1);
        let r = int_sum(&got[0][0]);
        assert!(matches!(r, Err(RuntimeError::SumOverflow)), "got {r:?}");
    }

    /// The fused accumulator promotes to `i128` rather than erroring when the *running* total
    /// overflows, so a grouped `SUM` whose true value fits succeeds however the rows are
    /// ordered. Before that, `{2^62, 2^62, -2^62, -2^62}` — which sums to 0 — errored on any
    /// order putting the two positives first, making the query's success depend on batching.
    #[test]
    fn fused_i64_sum_that_fits_succeeds_in_every_row_order() {
        const M: i64 = 1 << 62;
        for order in [
            [M, M, -M, -M],
            [M, -M, M, -M],
            [-M, -M, M, M],
            [M, -M, -M, M],
        ] {
            let i: ArrayRef = Arc::new(Int64Array::from(order.to_vec()));
            let calls = vec![
                AggCall::new(AggFunc::Sum, Some(i.clone())),
                AggCall::new(AggFunc::CountStar, None),
            ];
            let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
            run_fused(&calls, &[0u32; 4], 1, &mut out)
                .unwrap_or_else(|e| panic!("{order:?} failed: {e:?}"));
            let got = int_sum(&out[0].as_ref().expect("sum produced")[0]).unwrap();
            assert_eq!(got.value(0), 0, "order {order:?}");
        }
    }

    /// Promotion happens mid-stream, so it must carry the *other* groups' running totals and
    /// the null validity across with it. Group 0 overflows partway and returns to 0; group 1
    /// never overflows and must be untouched; group 2 is all-null and must stay null.
    #[test]
    fn fused_i64_sum_promotion_preserves_other_groups_and_nulls() {
        const M: i64 = 1 << 62;
        let i: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(M),
            Some(7),
            None,
            Some(M),
            Some(-M),
            Some(-M),
            Some(5),
        ]));
        let group_ids = [0u32, 1, 2, 0, 0, 0, 1];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(i.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
        run_fused(&calls, &group_ids, 3, &mut out).expect("must promote, not error");
        let got = int_sum(&out[0].as_ref().expect("sum produced")[0]).unwrap();
        assert_eq!(got.value(0), 0, "group 0 overflowed partway and came back");
        assert_eq!(got.value(1), 12, "group 1 must survive the promotion");
        assert!(got.is_null(2), "an all-null group stays null");
    }

    #[test]
    fn fused_decimal_sum_matches() {
        let d: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(100), Some(250), None, Some(50)])
                .with_precision_and_scale(10, 2)
                .unwrap(),
        );
        let group_ids = [0u32, 1, 0, 1];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(d.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let want = per_call(&calls, &group_ids, 2);
        let got = fused(&calls, &group_ids, 2);
        assert_cols_eq(&want[0], &got[0]);
    }

    /// A decimal sum past `i128` errors rather than wrapping to a negative amount, the same
    /// way `fused_sum_overflow_still_errors` pins the `Int64` sum. Nothing covered the
    /// decimal arm's `checked_add` before.
    #[test]
    fn fused_decimal_sum_overflow_errors() {
        let d: ArrayRef = Arc::new(
            Decimal128Array::from(vec![i128::MAX, 1])
                .with_precision_and_scale(38, 0)
                .unwrap(),
        );
        let group_ids = [0u32, 0];
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(d.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
        let r = run_fused(&calls, &group_ids, 1, &mut out);
        assert!(matches!(r, Err(RuntimeError::SumOverflow)), "got {r:?}");
    }

    #[test]
    fn fused_int_mean_matches_per_call_with_and_without_nulls() {
        // The fused `mean` accumulates an `Int64` column into the 128-bit state directly,
        // where the per-call path reaches the same state through `accum::mean_sum_i128`.
        // Both must produce the identical sum column — including which groups are valid,
        // which is the half a no-null fast path is easiest to get wrong. Magnitudes are past
        // 2^53 so an f64 accumulator anywhere in either path would show up as a difference.
        let big = 1i64 << 62;
        for values in [
            vec![Some(big), Some(-big), Some(3), Some(1)],
            vec![Some(big), None, None, Some(1)],
        ] {
            let v: ArrayRef = Arc::new(Int64Array::from(values));
            let group_ids = [0u32, 1, 0, 1];
            let calls = vec![
                AggCall::new(AggFunc::Mean, Some(v.clone())),
                AggCall::new(AggFunc::CountStar, None),
            ];
            let want = per_call(&calls, &group_ids, 2);
            let got = fused(&calls, &group_ids, 2);
            assert_cols_eq(&want[0], &got[0]);
        }
    }

    #[test]
    fn below_threshold_is_noop() {
        // A single fusable call leaves `out` untouched (per-call path handles it).
        let f: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0]));
        let calls = vec![AggCall::new(AggFunc::Sum, Some(f))];
        let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; 1];
        run_fused(&calls, &[0u32, 1], 2, &mut out).unwrap();
        assert!(out[0].is_none(), "single fusable must not fuse");
    }

    #[test]
    fn non_fusable_left_for_per_call() {
        // Median + Sum + Count: Median's slot stays None; Sum/Count fuse.
        let f: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 3.0]));
        let calls = vec![
            AggCall::new(AggFunc::Median, Some(f.clone())),
            AggCall::new(AggFunc::Sum, Some(f.clone())),
            AggCall::new(AggFunc::Count, Some(f.clone())),
        ];
        let mut out: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
        run_fused(&calls, &[0u32, 0, 1], 2, &mut out).unwrap();
        assert!(out[0].is_none(), "median not fused");
        assert!(out[1].is_some(), "sum fused");
        assert!(out[2].is_some(), "count fused");
    }

    /// Several means over null-free columns share ONE count vector, and the shared answer is
    /// the one the per-call kernel computes.
    ///
    /// `Mean` expands to `[sum, count]`, so `avg(a), avg(b), avg(c)` is three sums and three
    /// counts that cannot differ — the count arm discards the row index. h2o-groupby q4 is this
    /// shape over 10M rows. Held against `per_call`, which runs each count for real.
    #[test]
    fn identical_counts_are_shared_and_still_equal_per_call() {
        let a: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6]));
        let b: ArrayRef = Arc::new(Float64Array::from(vec![9.0, 8.0, 7.0, 6.0, 5.0, 4.0]));
        let c: ArrayRef = Arc::new(Float64Array::from(vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5]));
        let calls = vec![
            AggCall::new(AggFunc::Mean, Some(a.clone())),
            AggCall::new(AggFunc::Mean, Some(b.clone())),
            AggCall::new(AggFunc::Mean, Some(c.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let ids = [0u32, 1, 0, 2, 2, 1]; // uneven groups, so a wrong share is visible
        let f = fused(&calls, &ids, 3);
        for (x, y) in f.iter().zip(per_call(&calls, &ids, 3)) {
            assert_cols_eq(x, &y);
        }
        // And the three means' count halves really are the same vector.
        assert_eq!(f[0][1].as_ref(), f[1][1].as_ref());
        assert_eq!(f[1][1].as_ref(), f[2][1].as_ref());
        assert_eq!(
            f[3][0].as_ref(),
            f[0][1].as_ref(),
            "count(*) is that vector too"
        );
    }

    /// A count over a column that *has* nulls is a different vector and must never be shared.
    ///
    /// The sharing keys on the accumulator variant (`CountNull` is excluded by construction),
    /// and this is what fails if that ever keys on the function instead.
    #[test]
    fn a_nullable_count_is_never_shared() {
        let dense: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3, 4]));
        let holey: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(3), None]));
        let calls = vec![
            AggCall::new(AggFunc::Mean, Some(dense.clone())),
            AggCall::new(AggFunc::Count, Some(holey.clone())),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let ids = [0u32, 0, 1, 1];
        let f = fused(&calls, &ids, 2);
        for (x, y) in f.iter().zip(per_call(&calls, &ids, 2)) {
            assert_cols_eq(x, &y);
        }
        assert_ne!(
            f[1][0].as_ref(),
            f[2][0].as_ref(),
            "count(holey) must not have been filled from count(*)"
        );
    }

    /// `sum(x)` beside `avg(x)` sums `x` once, and both answers are the per-call kernel's.
    ///
    /// `Mean` expands to `[sum, count]`, so its sum half is the same arm over the same slice as
    /// the `sum` (TPC-H q1 asks for both, of two columns). Equal *numbers* are not enough: a
    /// copy in another buffer, or another slice of the same buffer, keys differently and runs
    /// for itself. The values mix magnitudes and a signed zero, so a sum filled from the wrong
    /// accumulator, or added in another order, differs from the per-call answer.
    #[test]
    fn a_sum_beside_its_mean_shares_one_pass_and_still_equals_per_call() {
        let vals = vec![1e16, 1.0, -1e16, -0.0, 3.5, 2.25, -7.0, 0.125, 9.0];
        let base: ArrayRef = Arc::new(Float64Array::from(vals.clone()));
        let x = base.slice(0, 8);
        let shifted = base.slice(1, 8);
        let copy: ArrayRef = Arc::new(Float64Array::from(vals[..8].to_vec()));
        let calls = vec![
            AggCall::new(AggFunc::Sum, Some(x.clone())),
            AggCall::new(AggFunc::Mean, Some(x.clone())),
            AggCall::new(AggFunc::Sum, Some(copy.clone())),
            AggCall::new(AggFunc::Sum, Some(shifted.clone())),
        ];
        let key = |c: &AggCall| classify(c, 3).expect("fusable")[0].shared();
        assert!(key(&calls[0]).is_some());
        assert_eq!(
            key(&calls[0]),
            key(&calls[1]),
            "sum(x) and avg(x)'s sum are one pass"
        );
        assert_ne!(
            key(&calls[0]),
            key(&calls[2]),
            "a copy in another buffer runs for itself"
        );
        assert_ne!(
            key(&calls[0]),
            key(&calls[3]),
            "so does another slice of the same buffer"
        );

        let ids = [0u32, 1, 0, 2, 0, 1, 2, 0];
        let f = fused(&calls, &ids, 3);
        for (x, y) in f.iter().zip(per_call(&calls, &ids, 3)) {
            assert_cols_eq(x, &y);
        }
        assert_eq!(
            f[0][0].as_ref(),
            f[1][0].as_ref(),
            "the mean's sum half is the sum"
        );
        assert_ne!(
            f[0][0].as_ref(),
            f[3][0].as_ref(),
            "the shifted slice sums other values"
        );
    }
}
