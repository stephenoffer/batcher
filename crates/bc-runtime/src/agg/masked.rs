//! [`partial`] over the rows a filter keeps, without gathering them out first.
//!
//! A `Filter` under an aggregate copies every row it keeps into a new batch, and the aggregate
//! then reads the copy once. When the filter keeps nearly everything, that copy is most of what
//! the filter costs: TPC-H q1's date filter keeps 98.6% of `lineitem`, and gathering its columns
//! was 13% of the query's CPU at sf100. Grouping the whole batch and sending every rejected row to
//! one extra group, dropped at the end, computes the same partial without the copy.

use arrow::array::{Array, ArrayRef, BooleanArray};
use arrow::compute::filter;

use super::group::{decode_codes, encode_codes, group_columns};
use super::{accumulate_states, assign_groups, partial, with_prepared_calls, AggCall, Partial};
use crate::error::RuntimeError;

/// [`partial`] of the rows of `group_keys` and `calls` that `keep` selects.
///
/// The result is the one `partial` returns for the gathered rows, exactly: the same groups in the
/// same order (each first seen at its first kept row, the order `assign_groups` gives), each
/// group's key taken from that row, and every state accumulated over the kept rows in the same
/// order. A group whose rows were all rejected does not appear. Rejected rows are still grouped
/// and their values accumulated, into the extra group, so a caller must not hand over an input
/// whose evaluation it needs to avoid on them, and an accumulator that raises on a rejected row
/// raises here.
///
/// `keep` must be null-free and as long as the batch. A global aggregate gathers and calls
/// [`partial`]. A dictionary-typed key is grouped on its codes and its groups reported decoded,
/// as `assign_groups` reports them (`group::encode_codes`).
///
/// # Errors
/// What [`partial`] raises over the whole batch.
pub fn partial_masked(
    group_keys: &[ArrayRef],
    calls: &[AggCall],
    num_rows: usize,
    keep: &BooleanArray,
) -> Result<Partial, RuntimeError> {
    if group_keys.is_empty() {
        return gathered(group_keys, calls, keep);
    }
    if let Some((coded, values)) = encode_codes(group_keys)? {
        let mut out = partial_masked(&coded, calls, num_rows, keep)?;
        out.group_columns = decode_codes(out.group_columns, &values)?;
        return Ok(out);
    }
    with_prepared_calls(calls, |calls| {
        let (ids, num_groups, _) = assign_groups(group_keys, num_rows)?;
        let (ids, kept_groups, firsts) = renumbered(ids, num_groups, keep);
        let states = accumulate_states(calls, &ids, num_groups + 1)?
            .into_iter()
            .map(|state| state.iter().map(|a| a.slice(0, kept_groups)).collect())
            .collect();
        Ok(Partial {
            group_columns: group_columns(group_keys, firsts, num_rows)?,
            states,
        })
    })
}

/// `ids` renumbered in the order each group is first seen at a kept row, with every rejected row
/// sent to group `num_groups`; then how many groups a kept row reaches, and each one's first
/// kept row.
fn renumbered(
    mut ids: Vec<u32>,
    num_groups: usize,
    keep: &BooleanArray,
) -> (Vec<u32>, usize, Vec<u32>) {
    const UNSEEN: u32 = u32::MAX;
    // Group ids are `u32` per row, so a batch's group count fits one too.
    let rejected = num_groups as u32;
    let mut renamed = vec![UNSEEN; num_groups];
    let mut firsts: Vec<u32> = Vec::new();
    for (row, (id, kept)) in ids.iter_mut().zip(keep.values().iter()).enumerate() {
        if !kept {
            *id = rejected;
            continue;
        }
        let new = &mut renamed[*id as usize];
        if *new == UNSEEN {
            *new = firsts.len() as u32;
            firsts.push(row as u32);
        }
        *id = *new;
    }
    let kept_groups = firsts.len();
    (ids, kept_groups, firsts)
}

/// [`partial`] over the kept rows, gathered.
fn gathered(
    group_keys: &[ArrayRef],
    calls: &[AggCall],
    keep: &BooleanArray,
) -> Result<Partial, RuntimeError> {
    let pick = |a: &ArrayRef| filter(a.as_ref(), keep);
    let keys = group_keys.iter().map(pick).collect::<Result<Vec<_>, _>>()?;
    let calls = calls
        .iter()
        .map(|c| {
            Ok(AggCall::with_key(
                c.func,
                c.values.as_ref().map(pick).transpose()?,
                c.key.as_ref().map(pick).transpose()?,
            ))
        })
        .collect::<Result<Vec<_>, RuntimeError>>()?;
    partial(&keys, &calls, keep.true_count())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int64Array, StringArray};

    use super::*;
    use crate::agg::AggFunc;

    /// A deterministic generator, so a failure reproduces.
    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    const ROWS: usize = 3_000;

    fn ints(rng: &mut Lcg, distinct: u64, nulls: bool) -> ArrayRef {
        Arc::new(Int64Array::from_iter((0..ROWS).map(|_| {
            let v = rng.below(distinct) as i64;
            (!nulls || rng.below(9) != 0).then_some(v)
        })))
    }

    fn floats(rng: &mut Lcg, nulls: bool) -> ArrayRef {
        Arc::new(Float64Array::from_iter((0..ROWS).map(|_| {
            let v = rng.below(1_000) as f64 / 7.0;
            (!nulls || rng.below(9) != 0).then_some(v)
        })))
    }

    /// A float key whose groups mix `-0.0` with `0.0` and one NaN payload with another, so a
    /// group's reported key depends on which of its rows comes first.
    fn signed_zeros(rng: &mut Lcg) -> ArrayRef {
        let nans = [f64::NAN, -f64::NAN];
        Arc::new(Float64Array::from_iter((0..ROWS).map(
            |_| match rng.below(6) {
                0 => Some(-0.0),
                1 => Some(0.0),
                2 => Some(nans[rng.below(2) as usize]),
                3 => None,
                _ => Some(rng.below(4) as f64),
            },
        )))
    }

    fn flags(rng: &mut Lcg) -> ArrayRef {
        let f = ["A", "N", "R"];
        Arc::new(StringArray::from_iter_values(
            (0..ROWS).map(|_| f[rng.below(3) as usize]),
        ))
    }

    fn masks(rng: &mut Lcg) -> Vec<(&'static str, BooleanArray)> {
        let mut by =
            |p: u64| -> BooleanArray { (0..ROWS).map(|_| Some(rng.below(100) < p)).collect() };
        vec![
            ("all kept", BooleanArray::from(vec![true; ROWS])),
            ("none kept", BooleanArray::from(vec![false; ROWS])),
            ("98% kept", by(98)),
            ("half kept", by(50)),
            ("alternate", (0..ROWS).map(|i| Some(i % 2 == 1)).collect()),
            (
                "first rows rejected",
                (0..ROWS).map(|i| Some(i >= 200 && i % 5 != 0)).collect(),
            ),
        ]
    }

    /// Every array of a partial, formatted: `Debug` tells `-0.0` from `0.0` and prints a NaN as
    /// one, where array equality would not.
    fn shown(p: &Partial) -> String {
        format!("{:?} {:?}", p.group_columns, p.states)
    }

    fn calls(rng: &mut Lcg) -> Vec<AggCall> {
        vec![
            AggCall::new(AggFunc::Sum, Some(floats(rng, true))),
            AggCall::new(AggFunc::CountStar, None),
            AggCall::new(AggFunc::Count, Some(ints(rng, 50, true))),
            AggCall::new(AggFunc::Min, Some(floats(rng, true))),
            AggCall::new(AggFunc::Max, Some(ints(rng, 1_000, false))),
            AggCall::new(AggFunc::Mean, Some(floats(rng, false))),
            AggCall::new(AggFunc::CountDistinct, Some(ints(rng, 40, true))),
            AggCall::new(AggFunc::Median, Some(floats(rng, true))),
        ]
    }

    /// For every key shape and every mask, the masked partial is the partial of the gathered
    /// rows: the same groups in the same order, each reported by the same row's key, and the
    /// same states.
    #[test]
    fn a_masked_partial_is_the_partial_of_the_kept_rows() {
        let mut rng = Lcg(11);
        let keys: Vec<(&str, Vec<ArrayRef>)> = vec![
            ("nullable int", vec![ints(&mut rng, 30, true)]),
            ("one-byte strings", vec![flags(&mut rng)]),
            (
                "string and int",
                vec![flags(&mut rng), ints(&mut rng, 5, false)],
            ),
            ("signed zeros and NaNs", vec![signed_zeros(&mut rng)]),
            (
                "two ints",
                vec![ints(&mut rng, 7, false), ints(&mut rng, 9, false)],
            ),
        ];
        let calls = calls(&mut rng);
        for (mask_name, keep) in masks(&mut rng) {
            for (key_name, key) in &keys {
                let got = partial_masked(key, &calls, ROWS, &keep).unwrap();
                let want = gathered(key, &calls, &keep).unwrap();
                assert_eq!(shown(&got), shown(&want), "{key_name}, {mask_name}");
            }
        }
    }

    /// A global aggregate has no groups to send rejected rows to, so it gathers, and gives what
    /// the gathered rows give.
    #[test]
    fn a_masked_global_aggregate_is_the_partial_of_the_kept_rows() {
        let mut rng = Lcg(5);
        let calls = calls(&mut rng);
        for (mask_name, keep) in masks(&mut rng) {
            let got = partial_masked(&[], &calls, ROWS, &keep).unwrap();
            let kept: Vec<AggCall> = calls
                .iter()
                .map(|c| {
                    let pick = |a: &ArrayRef| filter(a.as_ref(), &keep).unwrap();
                    AggCall::with_key(
                        c.func,
                        c.values.as_ref().map(pick),
                        c.key.as_ref().map(pick),
                    )
                })
                .collect();
            let want = partial(&[], &kept, keep.true_count()).unwrap();
            assert_eq!(shown(&got), shown(&want), "{mask_name}");
        }
    }
}
