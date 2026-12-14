//! Order statistics of one large value list, found in parallel without copying it.
//!
//! `finalize_select` spreads groups across cores, which does nothing for a single group: an
//! ungrouped `quantile` of 6M `lineitem` prices ran each fraction's quickselect on one thread,
//! over its own copy of the column. For a group this large, [`select_ranks`] samples the
//! values, brackets the wanted ranks between two sample pivots, counts both sides of the
//! bracket in parallel, and quickselects only the bracket, which is a few percent of the
//! values. The list is only read, so nothing is copied but the bracket.
//!
//! The answer is the value at each rank under `float_total_cmp`, the relation the sequential
//! quickselect uses, so the two paths agree. A bracket that misses the ranks (a sample taken
//! at a stride the data happens to repeat at) returns `None` and the caller selects
//! sequentially instead.

use rayon::prelude::*;

use crate::keys::float_total_cmp;

/// The smallest group selected in parallel. Below it a quickselect takes a few milliseconds
/// and the sampling pass is not worth paying.
pub(crate) const PAR_SELECT_MIN: usize = 1 << 20;

/// Sample size, and how many sample positions the bracket extends past the wanted ranks on
/// each side. A rank's position in a sample of `s` has a standard deviation of at most
/// `sqrt(s) / 2` = 64 positions, so 512 is eight of them, and the bracket holds about
/// `2 * 512 / s` = 6% of the values.
const SAMPLE: usize = 1 << 14;
const SLACK: usize = 512;

/// Values counted or filtered per parallel task.
const CHUNK: usize = 1 << 16;

/// The values at ranks `first..=last` of `values` in ascending order under `float_total_cmp`,
/// or `None` when the sampled bracket does not contain them.
///
/// `last` is at most `first + 1`: a quantile reads the element at its position and, between
/// two elements, the one after it.
pub(crate) fn select_ranks(values: &[f64], first: usize, last: usize) -> Option<Vec<f64>> {
    let n = values.len();
    debug_assert!(n >= SAMPLE && first <= last && last <= first + 1 && last < n);
    let step = n / SAMPLE;
    let mut sample: Vec<f64> = (0..SAMPLE).map(|i| values[i * step]).collect();
    sample.sort_unstable_by(|a, b| float_total_cmp(*a, *b));
    let position = |rank: usize| rank * SAMPLE / n;
    // A bracket that reaches the end of the sample stays open on that side: the sample is
    // taken at a stride, so the values beyond its extremes can hold the wanted rank.
    let lo = position(first)
        .checked_sub(SLACK)
        .filter(|&i| i > 0)
        .map(|i| sample[i]);
    let hi = Some(position(last) + SLACK)
        .filter(|&i| i < SAMPLE - 1)
        .map(|i| sample[i]);
    let above_lo = |x: f64| lo.is_none_or(|l| float_total_cmp(x, l).is_ge());
    let below_hi = |x: f64| hi.is_none_or(|h| float_total_cmp(x, h).is_le());

    let (below, within) = values
        .par_chunks(CHUNK)
        .map(|chunk| {
            chunk.iter().fold((0usize, 0usize), |(b, w), &x| {
                if !above_lo(x) {
                    (b + 1, w)
                } else if below_hi(x) {
                    (b, w + 1)
                } else {
                    (b, w)
                }
            })
        })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if first < below || last >= below + within {
        return None;
    }
    let mut bracket: Vec<f64> = values
        .par_chunks(CHUNK)
        .flat_map_iter(|chunk| {
            chunk
                .iter()
                .copied()
                .filter(|&x| above_lo(x) && below_hi(x))
        })
        .collect();
    let (_, kth, greater) =
        bracket.select_nth_unstable_by(first - below, |a, b| float_total_cmp(*a, *b));
    let mut out = vec![*kth];
    if last > first {
        // The next rank is inside the bracket (checked above), so it is the least of the
        // bracket elements the selection put after `first`.
        out.push(greater.iter().copied().reduce(|a, b| {
            if float_total_cmp(b, a).is_lt() {
                b
            } else {
                a
            }
        })?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values at `first..=last` of `values` sorted, the oracle.
    fn sorted(values: &[f64], first: usize, last: usize) -> Vec<f64> {
        let mut v = values.to_vec();
        v.sort_by(|a, b| float_total_cmp(*a, *b));
        v[first..=last].to_vec()
    }

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| float_total_cmp(*x, *y).is_eq())
    }

    /// A deterministic pseudo-random sequence (xorshift), so the test needs no crate.
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % 1_000_000) as f64 / 7.0 - 50_000.0
            })
            .collect()
    }

    #[test]
    fn every_shape_matches_the_sorted_oracle() {
        let n = PAR_SELECT_MIN + 12_345;
        let mut with_edges = noise(n, 7);
        for (i, v) in with_edges.iter_mut().enumerate() {
            match i % 97 {
                0 => *v = f64::NAN,
                1 => *v = -0.0,
                2 => *v = 0.0,
                3 => *v = f64::INFINITY,
                4 => *v = f64::NEG_INFINITY,
                _ => {}
            }
        }
        let ascending: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let descending: Vec<f64> = ascending.iter().rev().copied().collect();
        let few: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
        for values in [noise(n, 3), with_edges, ascending, descending, few] {
            for q in [0.0, 0.01, 0.25, 0.5, 0.9, 0.99, 1.0] {
                let first = ((n - 1) as f64 * q) as usize;
                let last = (first + 1).min(n - 1);
                let got = select_ranks(&values, first, last).expect("a fair sample brackets");
                assert!(same(&got, &sorted(&values, first, last)), "q={q}");
            }
        }
    }

    #[test]
    fn a_sample_that_misses_returns_none_rather_than_a_wrong_value() {
        // Every sampled position holds the maximum, so both pivots are it and the middle
        // ranks fall below the bracket.
        let n = PAR_SELECT_MIN;
        let step = n / SAMPLE;
        let values: Vec<f64> = (0..n)
            .map(|i| if i % step == 0 { 1e12 } else { i as f64 })
            .collect();
        assert_eq!(select_ranks(&values, n / 2, n / 2), None);
    }
}
