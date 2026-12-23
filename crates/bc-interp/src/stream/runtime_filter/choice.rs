//! Which column of a composite join key its runtime filter tests.
//!
//! A join on `(a, b)` places one filter, on one of its key columns (see `place_for_join`), and
//! the column worth testing is the one that keeps the fewest probe rows. Nothing at placement
//! time has counted those. What is known is each build column's digest -- how many distinct keys,
//! inside which `[lo, hi]` -- and usually the range the probe column's own values cover. If the
//! probe values spread evenly over that range, which surrogate keys and dates do closely enough,
//! a digest of `d` keys keeps `d * overlap / (hi - lo + 1) / probe span` of them, where `overlap`
//! is how much of `[lo, hi]` the probe range covers.
//!
//! Each half of that formula was once the whole rule, and each was wrong on its own.
//!
//! - **The fewest distinct keys** ignores how wide each column's domain is. TPC-H q9 can join
//!   `lineitem` on `(l_partkey, l_suppkey)` to a build side holding 1,087,982 part keys of 20M
//!   and 988,621 supplier keys of 1M (sf100): the supplier column has fewer keys and keeps 99% of
//!   the rows, the part column keeps 5%.
//! - **The share of its own `[lo, hi]` the build fills** ignores how much of the probe lies
//!   outside it. TPC-DS q72 joins `inventory` on `(inv_item_sk, inv_date_sk)` to 371 dates that
//!   fill their own range completely, against 42,827 of 102,000 items: by that share the item
//!   column won, but `inventory` holds 1,821 days, so the dates keep a fifth of it and the items
//!   two fifths. Testing items made q72 2x slower at sf10.
//!
//! Where the two estimates are within [`TIE`] of each other, the filter goes on the column that
//! reaches the larger relation. TPC-H q5 joins on `(l_suppkey, c_nationkey)` with both columns
//! keeping a fifth: `l_suppkey` filters `lineitem` as it is decoded, `c_nationkey` filters
//! `customer`, and the first made q5 at sf10 1.24x faster than the second.

use arrow::array::{AsArray, RecordBatch};
use arrow::datatypes::Int64Type;
use bc_ir::RelOp;
use bc_runtime::join::KeyFilter;

use super::{sink_target, SourceRows};

/// Two columns whose expected keep shares are within this factor of each other count as equally
/// selective. The shares rest on an evenness assumption and, for a relation the executor holds, a
/// sampled range, so a difference smaller than this says nothing about which filters more.
const TIE: f64 = 0.9;

/// How many batches of a held probe relation [`sampled_bounds`] reads, at most.
const SAMPLED_BATCHES: usize = 32;

/// How many rows of each sampled batch it reads, half from each end.
const SAMPLED_ROWS: usize = 16_384;

/// Of a join's key columns that digested, `(digest, probe key)` each, the one to test: the only
/// one, or of several the one that [`Candidate::beats`] the rest.
///
/// A join with one digest is answered without looking at its probe side, because reading a
/// relation's range costs a sample of its batches and there is nothing to choose between.
pub(super) fn pick<'a>(
    digests: Vec<(KeyFilter, &'a String)>,
    probe: &RelOp,
    rows: &SourceRows<'_>,
) -> Option<(KeyFilter, &'a String)> {
    if digests.len() < 2 {
        return digests.into_iter().next();
    }
    digests
        .into_iter()
        .map(|(filter, key)| Candidate::new(filter, key, probe, rows))
        .reduce(|best, next| if next.beats(&best) { next } else { best })
        .map(|best| (best.filter, best.probe_key))
}

/// One key column a composite join's filter could test.
struct Candidate<'a> {
    filter: KeyFilter,
    probe_key: &'a String,
    /// The share of probe rows the filter is expected to keep ([`expected_keep`]).
    keep: f64,
    /// Rows of the relation the filter would be applied to.
    target_rows: usize,
}

impl<'a> Candidate<'a> {
    /// `filter` as a test of `probe_key`, judged against the range of the column it would reach.
    fn new(filter: KeyFilter, probe_key: &'a String, probe: &RelOp, rows: &SourceRows<'_>) -> Self {
        let (target, column) = sink_target(probe, probe_key);
        let keep = expected_keep(&filter, rows.bounds(target, &column));
        Self {
            filter,
            probe_key,
            keep,
            target_rows: rows.scanned(target),
        }
    }

    /// Whether `self` is the better column to test than `other`: the one expected to keep fewer
    /// rows; between two within [`TIE`], the one reaching the larger relation; then the one with
    /// fewer keys to test against.
    fn beats(&self, other: &Self) -> bool {
        if self.keep < other.keep * TIE {
            return true;
        }
        if other.keep < self.keep * TIE {
            return false;
        }
        let rank = |c: &Self| (c.target_rows, std::cmp::Reverse(c.filter.distinct_keys()));
        rank(self) > rank(other)
    }
}

/// The share of probe rows `filter` keeps when the probe column's values spread evenly over
/// `probe`, or over the build keys' own `[lo, hi]` when the probe range is unknown.
fn expected_keep(filter: &KeyFilter, probe: Option<(i64, i64)>) -> f64 {
    let span = |lo: i64, hi: i64| (i128::from(hi) - i128::from(lo) + 1) as f64;
    let (lo, hi) = filter.bounds();
    let (probe_lo, probe_hi) = probe.unwrap_or((lo, hi));
    let (overlap_lo, overlap_hi) = (lo.max(probe_lo), hi.min(probe_hi));
    if overlap_lo > overlap_hi {
        return 0.0;
    }
    let keys = filter.distinct_keys() as f64;
    let share = keys * span(overlap_lo, overlap_hi) / span(lo, hi) / span(probe_lo, probe_hi);
    share.min(1.0)
}

impl SourceRows<'_> {
    /// A range the values of `column` in `target`'s output lie in, when `target` is a scan whose
    /// relation can say: a streamed one from its source's footers, a held one from a sample.
    fn bounds(&self, target: &RelOp, column: &str) -> Option<(i64, i64)> {
        let RelOp::Scan { source_id } = target else {
            return None;
        };
        match self.driving {
            Some(driving) if driving.id == *source_id => driving.source?.column_bounds(column),
            _ => sampled_bounds(self.sources.get(*source_id)?, column),
        }
    }
}

/// The `[min, max]` of an `Int64` `column` over up to [`SAMPLED_BATCHES`] evenly spaced batches of
/// `relation`, the first and last among them, reading [`SAMPLED_ROWS`] of each from its two ends.
///
/// A sample, because the whole column can be 60M rows and this is asked once per query. Reading
/// both ends of the first and last batch finds the true extremes of a column sorted either way,
/// and a column in no order gives up only the tails of its range, which narrows the estimate
/// [`expected_keep`] makes by a few rows in a million.
fn sampled_bounds(relation: &[RecordBatch], column: &str) -> Option<(i64, i64)> {
    let last = relation.len().checked_sub(1)?;
    let step = relation.len().div_ceil(SAMPLED_BATCHES);
    let mut bounds: Option<(i64, i64)> = None;
    for batch in (0..last).step_by(step).chain([last]).map(|i| &relation[i]) {
        let values = batch
            .column_by_name(column)?
            .as_primitive_opt::<Int64Type>()?;
        let end = SAMPLED_ROWS / 2;
        let ends = if values.len() <= SAMPLED_ROWS {
            vec![values.clone()]
        } else {
            vec![values.slice(0, end), values.slice(values.len() - end, end)]
        };
        for part in &ends {
            if let (Some(lo), Some(hi)) = (arrow::compute::min(part), arrow::compute::max(part)) {
                bounds = Some(bounds.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
            }
        }
    }
    bounds
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array};
    use arrow::datatypes::{DataType, Field, Schema};

    use super::*;

    fn digest(values: impl IntoIterator<Item = i64>) -> KeyFilter {
        let keys: ArrayRef = Arc::new(Int64Array::from_iter_values(values));
        KeyFilter::build(&keys).expect("a small Int64 key column digests")
    }

    fn batch(values: impl IntoIterator<Item = i64>) -> RecordBatch {
        let schema = Schema::new(vec![Field::new("k", DataType::Int64, true)]);
        let column: ArrayRef = Arc::new(Int64Array::from_iter_values(values));
        RecordBatch::try_new(Arc::new(schema), vec![column]).unwrap()
    }

    fn candidate(keep: f64, target_rows: usize, keys: i64) -> Candidate<'static> {
        static KEY: String = String::new();
        Candidate {
            filter: digest(0..keys),
            probe_key: &KEY,
            keep,
            target_rows,
        }
    }

    /// With no probe range the estimate is the share of its own range the build fills; a probe
    /// range five times wider cuts it to a fifth; a probe range the build misses keeps nothing.
    #[test]
    fn the_expected_keep_reads_the_probe_range_when_there_is_one() {
        let dates = digest(1_000..1_371);
        assert!((expected_keep(&dates, None) - 1.0).abs() < 1e-9);
        let wide = expected_keep(&dates, Some((0, 1_854)));
        assert!((wide - 371.0 / 1_855.0).abs() < 1e-9, "{wide}");
        assert_eq!(expected_keep(&dates, Some((5_000, 9_000))), 0.0);
        let half = expected_keep(&dates, Some((1_185, 3_000)));
        assert!((half - 186.0 / 1_816.0).abs() < 1e-9, "{half}");
    }

    /// A clearly lower keep share wins whatever it reaches; within the tie band the larger
    /// relation wins, then the smaller digest.
    #[test]
    fn a_lower_share_wins_and_a_tie_goes_to_the_larger_relation() {
        assert!(candidate(0.20, 1_000, 5).beats(&candidate(0.42, 1_000_000, 5)));
        assert!(!candidate(0.42, 1_000_000, 5).beats(&candidate(0.20, 1_000, 5)));
        assert!(candidate(0.2004, 60_000_000, 20_037).beats(&candidate(0.20, 1_500_000, 5)));
        assert!(!candidate(0.20, 1_500_000, 5).beats(&candidate(0.2004, 60_000_000, 20_037)));
        assert!(candidate(0.5, 10, 3).beats(&candidate(0.5, 10, 4)));
    }

    /// The sample finds the extremes of a sorted column held as many batches, both ends of a
    /// batch longer than the sample, and declines a column it cannot read as `Int64`.
    #[test]
    fn the_sampled_bounds_find_a_sorted_columns_extremes() {
        let sorted: Vec<RecordBatch> = (0..100i64)
            .map(|b| batch(b * 1_000..(b + 1) * 1_000))
            .collect();
        assert_eq!(sampled_bounds(&sorted, "k"), Some((0, 99_999)));
        let long = [batch((0..100_000i64).map(|i| (i * 7_919) % 100_000))];
        let (lo, hi) = sampled_bounds(&long, "k").unwrap();
        assert!(lo < 100 && hi > 99_900, "({lo}, {hi})");
        assert_eq!(sampled_bounds(&sorted, "missing"), None);
        assert_eq!(sampled_bounds(&[], "k"), None);
    }
}
