//! Order statistics of one large value list, found in parallel without copying it.
//!
//! `finalize_select` spreads groups across cores, which does nothing for a single group: an
//! ungrouped `quantile` of 6M `lineitem` prices ran each fraction's quickselect on one thread,
//! over its own copy of the column. For a group this large, [`select_rank_sets`] samples the
//! values, brackets each wanted rank between two sample pivots, counts every bracket's two
//! sides in one parallel pass, and quickselects only the brackets, a few percent of the values
//! each. The list is only read, so nothing is copied but the brackets. Several quantiles of the
//! same list share the sample and both passes: they used to cost two passes over the list each.
//!
//! The answer is the value at each rank under `float_total_cmp`, the relation the sequential
//! quickselect uses, so the two paths agree. The passes compare an integer key with that same
//! order ([`order_key`]) rather than calling the comparator, so each value is classified
//! against every bracket without a branch. A bracket that misses its ranks (a sample taken at a
//! stride the data happens to repeat at) returns `None` and the caller selects sequentially
//! instead.

use rayon::prelude::*;

use crate::keys::{canon_f64, float_total_cmp};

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

/// An integer ordered exactly as `float_total_cmp` orders `x`: the float's canonical bits (one
/// NaN, one zero) with the sign-magnitude flip `f64::total_cmp` uses.
#[inline]
fn order_key(x: f64) -> i64 {
    let b = canon_f64(x) as i64;
    b ^ (((b >> 63) as u64) >> 1) as i64
}

/// The values at ranks `first..=last` of `values` in ascending order under `float_total_cmp`,
/// or `None` when the sampled bracket does not contain them.
///
/// `last` is at most `first + 1`: a quantile reads the element at its position and, between
/// two elements, the one after it.
pub(crate) fn select_ranks(values: &[f64], first: usize, last: usize) -> Option<Vec<f64>> {
    select_rank_sets(values, &[(first, last)]).and_then(|mut got| got.pop())
}

/// [`select_ranks`] for each `(first, last)` pair of `wanted`, in that order, from one sample,
/// one counting pass and one filtering pass. `None` when any bracket misses its ranks.
pub(crate) fn select_rank_sets(values: &[f64], wanted: &[(usize, usize)]) -> Option<Vec<Vec<f64>>> {
    let n = values.len();
    debug_assert!(n >= SAMPLE);
    debug_assert!(wanted.iter().all(|&(f, l)| f <= l && l <= f + 1 && l < n));
    let step = n / SAMPLE;
    let mut sample: Vec<f64> = (0..SAMPLE).map(|i| values[i * step]).collect();
    sample.sort_unstable_by(|a, b| float_total_cmp(*a, *b));
    let position = |rank: usize| rank * SAMPLE / n;
    // Each pair's bracket as inclusive keys. One that reaches the end of the sample stays open on
    // that side (the extreme key): the sample is taken at a stride, so the values beyond its
    // extremes can hold the wanted rank.
    let brackets: Vec<(i64, i64)> = wanted
        .iter()
        .map(|&(first, last)| {
            let lo = position(first)
                .checked_sub(SLACK)
                .filter(|&i| i > 0)
                .map_or(i64::MIN, |i| order_key(sample[i]));
            let hi = Some(position(last) + SLACK)
                .filter(|&i| i < SAMPLE - 1)
                .map_or(i64::MAX, |i| order_key(sample[i]));
            (lo, hi)
        })
        .collect();
    // Brackets that overlap, or touch at one value, are merged, so the merged ones are strictly
    // ordered and every value lies in at most one: the bin a value falls in is then a count of
    // the bounds it passes. Bin `2j + 1` is merged bracket `j`; the even bins lie between them.
    let mut order: Vec<usize> = (0..wanted.len()).collect();
    order.sort_by_key(|&w| brackets[w].0);
    let mut merged: Vec<(i64, i64)> = Vec::new();
    let mut home = vec![0usize; wanted.len()];
    for w in order {
        let (lo, hi) = brackets[w];
        match merged.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => merged.push((lo, hi)),
        }
        home[w] = merged.len() - 1;
    }
    let bin = |x: f64| {
        let k = order_key(x);
        merged
            .iter()
            .map(|&(lo, hi)| usize::from(k >= lo) + usize::from(k > hi))
            .sum::<usize>()
    };

    let bins = 2 * merged.len() + 1;
    let counts = values
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut c = vec![0usize; bins];
            for &x in chunk {
                c[bin(x)] += 1;
            }
            c
        })
        .reduce(
            || vec![0usize; bins],
            |mut a, b| {
                a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
                a
            },
        );
    // Values below each merged bracket, and inside it.
    let below = |j: usize| counts[..2 * j + 1].iter().sum::<usize>();
    if wanted
        .iter()
        .zip(&home)
        .any(|(&(first, last), &j)| first < below(j) || last >= below(j) + counts[2 * j + 1])
    {
        return None;
    }
    let mut kept: Vec<Vec<f64>> = vec![Vec::new(); merged.len()];
    let per_chunk: Vec<Vec<Vec<f64>>> = values
        .par_chunks(CHUNK)
        .map(|chunk| {
            let mut out: Vec<Vec<f64>> = vec![Vec::new(); merged.len()];
            for &x in chunk {
                let b = bin(x);
                if b % 2 == 1 {
                    out[b / 2].push(x);
                }
            }
            out
        })
        .collect();
    for chunk in per_chunk {
        for (k, part) in kept.iter_mut().zip(chunk) {
            k.extend(part);
        }
    }
    // Several ranks may read one bracket; each selection leaves it the same multiset.
    wanted
        .iter()
        .zip(&home)
        .map(|(&(first, last), &j)| {
            let base = below(j);
            let (_, kth, greater) =
                kept[j].select_nth_unstable_by(first - base, |a, b| float_total_cmp(*a, *b));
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
        })
        .collect()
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
    fn the_order_key_orders_as_the_comparator_does() {
        let specials = [
            f64::NAN,
            -f64::NAN,
            f64::from_bits(0x7ff0_0000_0000_0001),
            f64::from_bits(0xfff8_0000_0000_0123),
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.0,
            -0.0,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            5e-324,
            -5e-324,
            f64::MAX,
            f64::MIN,
            1.0,
            -1.0,
        ];
        for a in specials {
            for b in specials {
                assert_eq!(
                    order_key(a).cmp(&order_key(b)),
                    float_total_cmp(a, b),
                    "{a:?} vs {b:?}"
                );
            }
        }
    }

    #[test]
    fn several_rank_pairs_match_the_sorted_oracle_from_one_pass() {
        let n = PAR_SELECT_MIN + 777;
        let mut values = noise(n, 11);
        for (i, v) in values.iter_mut().enumerate() {
            if i % 101 == 0 {
                *v = if i % 2 == 0 { f64::NAN } else { -0.0 };
            }
        }
        let few: Vec<f64> = (0..n).map(|i| (i % 5) as f64).collect();
        // Far-apart ranks, two whose brackets overlap, a rank asked twice, and both ends.
        let qs = [0.5, 0.9, 0.99, 0.991, 0.5, 0.0, 1.0, 0.25];
        for values in [values, few] {
            let wanted: Vec<(usize, usize)> = qs
                .iter()
                .map(|q| {
                    let first = ((n - 1) as f64 * q) as usize;
                    (first, (first + 1).min(n - 1))
                })
                .collect();
            let got = select_rank_sets(&values, &wanted).expect("a fair sample brackets");
            assert_eq!(got.len(), wanted.len());
            for (g, &(first, last)) in got.iter().zip(&wanted) {
                assert!(
                    same(g, &sorted(&values, first, last)),
                    "ranks {first}..={last}"
                );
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
