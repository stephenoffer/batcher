//! How a sample of an aggregate's morsels chooses the aggregate's shape, and sizes it.
//!
//! [`shape_from_sample`] is the one rule: the plain aggregate (`agg_par::decide`) and the
//! fused one (`par::exec_agg_fused`) both apply it to the partials of a few morsels, so the two
//! cannot choose differently for the same input. Everything else here estimates what the rule
//! reads: how many groups the whole relation holds, and how wide to partition it.

use bc_ir::AggregateItem;
use bc_runtime::agg;

use crate::ops;

/// Partial rows kept per input row, above which pre-aggregation is judged not to pay.
///
/// The two paths have different shapes, so the crossover is measurable rather than
/// arguable. `combine` costs roughly 35 ns per *partial* row, so the reducing path grows
/// linearly in this ratio; the partition path gathers the relation once and is flat in it.
/// Aggregating a 60 M-row table on 96 cores, over a synthetic key of varying cardinality
/// (milliseconds, lower is better):
///
/// | rows kept per input row | 0.012 | 0.049 | 0.100 | 0.182 | 0.342 | 0.683 | 0.999 |
/// |-------------------------|------:|------:|------:|------:|------:|------:|------:|
/// | partial -> combine      |  39.5 |  70.7 | 125.7 | 197.6 | 350.9 | 745.6 |1351.6 |
/// | partition -> aggregate  | 274.8 | 225.7 | 198.2 | 187.6 | 185.3 | 189.7 | 370.2 |
///
/// They cross just under 0.18. Rounding up to 0.20 keeps the reducing path wherever it is
/// clearly better and concedes only near-ties, where the two are within a few percent. (An
/// earlier guess of 0.66 would have left `GROUP BY l_orderkey` — 0.25 rows kept, four
/// lineitems per order — on the reducing path at nearly twice the cost.)
pub(super) const REDUCTION_CEILING: f64 = 0.20;

/// Fraction of the input the sample may cost, and the floor below which a fraction is too
/// small to estimate a reduction from. Each morsel is an independent 16 k-row observation,
/// so a handful already pins the ratio; the divisor is what keeps the *discarded* work
/// bounded when the sample says "partition".
const SAMPLE_DIVISOR: usize = 16;
const MIN_SAMPLE_MORSELS: usize = 4;

/// Morsels sampled to measure the reduction. The sample is exactly the work the reducing
/// path would do first anyway, so a sample that says "reducing" costs nothing — but a
/// sample that says "partition" is thrown away, so it must stay a small *fraction of the
/// input*, not a fixed count.
///
/// One morsel per core (the previous rule) is ~1.5 M rows at 96 cores: 3 % of a 60 M-row
/// relation, but **31 %** of a 5 M-row one, where it dominated the aggregate — a 5 M-row
/// five-aggregate group-by spent 24 of its 35 ms here, partial-aggregating a third of the
/// input only to discard it. Never sample more morsels than there are cores, either: the
/// sample runs in one parallel pass.
pub(crate) fn sample_size(threads: usize, morsels: usize) -> usize {
    let cap = threads.min(morsels);
    let want = (morsels / SAMPLE_DIVISOR).max(MIN_SAMPLE_MORSELS);
    want.min(cap).max(1)
}

/// Groups one partition may hold before its hash table stops being cache-resident — the
/// number [`radix_width`] divides the estimated group count by.
///
/// The partition path's cost splits in two: a *split* (hash + gather) that grows with the
/// partition count, and an *aggregate* whose speed is decided by whether a partition's hash
/// table stays in a core's private cache. One partition per core sizes that table by the
/// relation's *whole* cardinality, so past some group count every probe misses and the
/// aggregate step falls off a cliff. Splitting finer is what moves it back.
///
/// Where that cliff is, is the whole question. Measured single-process on a 16-core box, one
/// `SUM` over an `Int64` key, min-of-2, aggregate step only (milliseconds):
///
/// | groups | rows | 16 parts | 32 | 64 | 128 | 256 | 1024 |
/// |--------|------|---------:|---:|---:|----:|----:|-----:|
/// | 100 k  | 8 M  |   8.8 |   — |  8.4 |   — |  7.0 | 16.8 |
/// | 200 k  | 4 M  |  26.0 | 33.0| 29.1| 59.9| 46.3| 58.0 |
/// | 1 M    | 8 M  |  24.2 |   — | 28.8|   — | 21.5 | 17.2 |
/// | 1.7 M  | 4 M  | 125.4 | 72.0| 74.0| 62.0| 48.9| 56.1 |
/// | 3.1 M  | 4 M  | 141.0 | 81.0| 73.0| 52.3| 51.6| 60.2 |
/// | 3.5 M  | 8 M  |  91.9 |   — | 42.1|   — | 23.6 | 19.5 |
/// | 6.3 M  | 8 M  | 126.1 |   — | 41.6|   — | 29.0 | 21.7 |
///
/// Read it by *groups per partition*, which is what the cache sees. At 200 k groups over 16
/// partitions each holds 12.5 k and one-per-core is already the best row — splitting further
/// only pays for the wider split. At 1.7 M over 16 each holds 108 k, and splitting is worth
/// 2.6x. The turn is therefore somewhere between 12 k and 108 k groups per partition, and
/// 32,768 sits inside it: it leaves every cardinality up to ~500 k on a 16-core box at
/// exactly the width it had before, and widens only where the measurements are large,
/// monotone, and repeated across two sessions.
///
/// The conservatism is deliberate and was earned. An earlier value of 8,192 widened 200 k
/// groups from 16 partitions to 32 and showed up as a *regression* end to end. This box runs
/// several agent sessions at once — the rows above were taken at load averages between 10
/// and 30 on 16 cores — so a difference under ~30 % here is not resolvable, and a divisor
/// tuned to one is fitting noise. Only the cliff is big enough to be real; aim at that.
pub(super) const GROUPS_PER_PARTITION: usize = 32_768;

/// Ceiling on the partition count. Past this the split's per-partition setup dominates at
/// every measured cardinality, and the output batches fall below a useful morsel size.
pub(super) const MAX_PARTITIONS: usize = 2_048;

/// How many partitions to split `estimated_groups` across on `threads` cores.
///
/// Never below one per core (the pool must fill) and never above [`MAX_PARTITIONS`]. This is
/// a performance choice only: the partitions are key-disjoint at any width, so the relation
/// they union to is the same one.
pub(crate) fn radix_width(estimated_groups: usize, threads: usize) -> usize {
    // TEMPORARY: pin the width to measure how the split scales with it.
    if let Ok(w) = std::env::var("BATCHER_AGG_PARTS") {
        if let Ok(w) = w.parse::<usize>() {
            return w.max(1);
        }
    }
    let threads = threads.max(1);
    let want = estimated_groups
        .div_ceil(GROUPS_PER_PARTITION)
        .clamp(threads, MAX_PARTITIONS);
    // Round **up to a multiple of the worker count**, not up to a power of two.
    //
    // The split fans out one task per partition, so its critical path is
    // `ceil(parts / workers)` buckets however small the last round is — and going a single
    // partition over the pool starts a whole second round. That is a cliff, not a slope, and
    // the old rule walked straight off it: it rounded a wanted width of 61 (the pool this box
    // gives a 10 M-row aggregate) up to 64.
    //
    // Measured by alternating the arms round by round in one process, so no arm can inherit
    // the other's cache state — H2O `groupby` at its 1e7-row tier, median of nine
    // (milliseconds, `BATCHER_AGG_PARTS` pinning the width):
    //
    // | partitions | 48 | 56 | **61** | 62 | 64 | 72 |
    // |---|---:|---:|---:|---:|---:|---:|
    // | q3 `sum,avg BY id3` | 51.1 | 48.1 | **46.4** | 62.0 | 61.2 | 56.1 |
    // | q5 `three sums BY id6` | 33.2 | 33.3 | **32.8** | 40.6 | 39.7 | 39.6 |
    // | q7 `max-min BY id3` | 50.5 | 49.2 | **49.5** | 63.1 | 62.2 | 57.1 |
    //
    // Every width at or below the pool is flat; 62 is 20-25 % worse than 61. Nothing about
    // powers of two is involved — 64 is merely where the old rounding happened to land.
    // `bucket_of` has always handled a non-power-of-two count (Lemire multiply-shift over the
    // hash's high bits instead of a mask over its low ones), so the rounding bought nothing
    // that had to be paid for.
    want.div_ceil(threads)
        .saturating_mul(threads)
        .min(MAX_PARTITIONS)
}

/// Estimate the whole relation's group count from what a sample of morsels grouped to.
///
/// A morsel of `m` rows drawn from a key domain of `d` distinct values yields
/// `m · (1 - e^(-m/d)) / (m/d)` distinct keys — the coupon-collector curve. The sample gives
/// the left-hand side (`sample_groups / sample_rows`, the average per-morsel reduction), so
/// inverting it recovers `d`, and the same curve then projects `d` forward to the group count
/// over all `total_rows`.
///
/// This is the one number the executor cannot get from the optimizer: `ndv` for a group key
/// is a sketch taken before any filter ran, and the partition path is reached precisely when
/// grouping is *not* reducing, which is where a stale sketch is least trustworthy. Measured
/// against uniform keys at 8 M rows it recovers the true group count to within 1 %
/// (3.46 M estimated against 3,458,758 actual; 6.35 M against 6,294,849).
///
/// It is only ever a width, so a skewed or clustered key that breaks the uniformity
/// assumption costs a partition count off by a small factor — which the flat region of the
/// table in [`GROUPS_PER_PARTITION`] absorbs.
///
/// The result is clamped into the range the answer provably lies in whatever the
/// distribution: at least the *average* per-morsel group count (some morsel saw at least
/// that many distinct keys, and the relation has at least as many as any one morsel), and at
/// most one group per row. Note the floor is the average and **not** `sample_groups`, which
/// sums the per-morsel counts and so counts a key once per morsel it appears in — bounding
/// below by that sum reported 242 k groups for a 100 k-group key, over-partitioning by 2.4x.
pub(crate) fn estimated_groups(
    sample_rows: usize,
    sample_groups: usize,
    sample_morsels: usize,
    total_rows: usize,
) -> usize {
    if sample_rows == 0 || sample_groups == 0 || sample_morsels == 0 {
        return 0;
    }
    let ratio = sample_groups as f64 / sample_rows as f64;
    // `(1 - e^-x) / x` falls monotonically from 1 (at x -> 0) toward 0, so bisection on it is
    // exact to the bit in a fixed number of steps. The bracket's low end pins the
    // every-row-distinct case, where the curve is flat and `d` is unbounded; the clamp below
    // turns that into "at most one group per row", which is the true bound.
    let (mut lo, mut hi) = (1e-9_f64, 64.0_f64);
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if (1.0 - (-mid).exp()) / mid > ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let domain = (sample_rows as f64 / sample_morsels as f64) / lo;
    let seen = domain * (1.0 - (-(total_rows as f64) / domain).exp());
    if !seen.is_finite() {
        return total_rows;
    }
    let floor = (sample_groups / sample_morsels).max(1);
    (seen as usize).clamp(floor.min(total_rows), total_rows)
}

/// Disjointness above which the sample's morsels are taken to cover *different* keys.
///
/// A morsel that shares almost none of its keys with the others is evidence the key is spread
/// across the relation rather than drawn from a small domain, and the two readings of the same
/// `(rows, groups)` ratio differ by orders of magnitude. Set high because the correction it
/// gates is a large one: only a sample whose morsels genuinely barely overlap should take it.
pub(super) const SPREAD_MIN: f64 = 0.9;

/// [`estimated_groups`], told **also** how many distinct keys the sample held in total.
///
/// The coupon-collector inversion behind `estimated_groups` reads one morsel's ratio as a
/// property of the key's *domain*, which is right only when a morsel's rows are drawn from that
/// domain uniformly. A **clustered** key breaks that assumption completely, and TPC-H's
/// `l_orderkey` is the canonical example: four rows per key laid out in key order, so a
/// 4,096-row morsel holds 1,024 distinct keys and the inversion concludes the whole relation
/// holds about **1,050** of them. It holds 15,000,000 — an under-read of four orders of
/// magnitude, and it is not a rounding problem but a modelling one: "4,096 rows kept 1,024" is
/// exactly what a 1,050-value domain looks like too.
///
/// What separates the two is whether the sampled morsels keep the *same* keys or different
/// ones. A small domain has every morsel holding nearly all of it, so the sample's union is far
/// below the sum of its morsels' counts; a clustered key has each morsel covering its own
/// stretch, so the union *is* the sum. When the morsels are that disjoint the domain cannot be
/// as small as the inversion says, and the count instead scales with the rows — so the sample's
/// own distinct-per-row rate, read forward to the whole relation, is the estimate.
///
/// It costs the decision it feeds, not a rounding error: at sf10 the under-read routed a
/// 15M-group aggregate to `chunked_partials`, whose merge then re-grouped ~59M partial rows.
/// Measured on TPC-H q21's decorrelation group-by — 60M rows to 15M groups, four aggregates —
/// **483 ms on the path the bad estimate chose against 286 ms on the partition path** the
/// corrected one chooses.
///
/// **It over-reads a uniformly-random key with a genuinely huge domain**, and that is the
/// accepted trade: 60M rows over 15M random keys estimates ~59M rather than 15M, because a
/// sample that has not begun to saturate cannot tell "clustered" from "enormous". Both answers
/// are on the same side of every decision this feeds — the partition path, and a radix width
/// that is merely wider than it needed to be.
/// **And floored at the union itself, which is a count rather than a model.** The sample's
/// rows are rows of the relation, so every key its merged partials hold is a key the relation
/// holds: `union_groups` is a measured lower bound and an estimate below it is wrong by
/// construction, whatever the curve says. `estimated_groups` cannot apply this bound — it is
/// handed the *sum* of the per-morsel counts, which counts a key once per morsel it appears in,
/// and its own doc records that bounding below by that sum over-partitioned a 100 k-group key
/// by 2.4x. The union is that same quantity with the double-counting removed, and it is only
/// available here.
///
/// It is not a rounding correction. A **skewed** key defeats both of the estimates above at
/// once: the common values put every morsel's keys in every other morsel's, so the disjointness
/// test above fails and the linear read is not taken, while the long tail makes each morsel's
/// own ratio look like a small domain. ClickBench `GROUP BY URL` over the 1 M-row mirror is
/// exactly that shape — 275,494 groups, estimated at ~10 k — and the under-read is what routes
/// it to `chunked_partials`, whose `concat_batches` is a full copy of the relation (11% of the
/// query) before a partial that does not reduce and a merge over ~700 k partial rows.
pub(crate) fn estimated_groups_spread(
    sample_rows: usize,
    per_morsel_groups: usize,
    union_groups: usize,
    sample_morsels: usize,
    total_rows: usize,
) -> usize {
    let saturating = estimated_groups(sample_rows, per_morsel_groups, sample_morsels, total_rows);
    if per_morsel_groups == 0 || union_groups == 0 || sample_rows == 0 {
        return saturating;
    }
    // Measured, not modelled: these keys were seen in rows of this relation.
    let observed = union_groups.min(total_rows);
    if (union_groups as f64) / (per_morsel_groups as f64) < SPREAD_MIN {
        return saturating.max(observed);
    }
    let linear = (total_rows as f64) * (union_groups as f64) / (sample_rows as f64);
    saturating
        .max(linear as usize)
        .max(observed)
        .min(total_rows)
}

/// Read a sample's partials and say how wide to partition — or `None` to keep the reducing
/// path.
///
/// Whether a *morsel* reduces, which is the first half of [`shape_from_sample`]'s rule.
/// `sample_rows`/`sample_morsels` describe the rows the sample covered, `total_rows` the
/// whole relation.
pub(crate) fn width_from_sample(
    sample: &[agg::Partial],
    sample_rows: usize,
    sample_morsels: usize,
    total_rows: usize,
) -> Option<usize> {
    let rows_out: usize = sample
        .iter()
        .map(|p| p.group_columns.first().map_or(0, |c| c.len()))
        .sum();
    if sample_rows == 0 || (rows_out as f64 / sample_rows as f64) < REDUCTION_CEILING {
        return None;
    }
    // The same sample that chose the shape also sizes it: how many groups the whole
    // relation holds decides how finely to split it. See [`GROUPS_PER_PARTITION`].
    let groups = estimated_groups(sample_rows, rows_out, sample_morsels, total_rows);
    Some(radix_width(groups, rayon::current_num_threads()))
}

/// The group count a sample says the whole relation will produce.
///
/// The *reducing* path's use of the same measurement [`width_from_sample`] makes for the
/// partition path: the merge cannot know its own output size, so the sample tells it, and
/// `agg::combine_sized` sizes the regroup's width from it. Unconditional — grouping that
/// reduces still needs a width — where `width_from_sample` answers only when it does not.
pub(crate) fn groups_from_sample(
    sample: &[agg::Partial],
    sample_rows: usize,
    sample_morsels: usize,
    total_rows: usize,
) -> usize {
    let rows_out: usize = sample
        .iter()
        .map(|p| p.group_columns.first().map_or(0, |c| c.len()))
        .sum();
    estimated_groups(sample_rows, rows_out, sample_morsels, total_rows)
}

/// What a sample of an aggregate's per-morsel partials says to do with the whole input, each
/// with the group count the sample estimates. The one shape rule: the plain aggregate
/// ([`decide`]) and the fused one (`par::exec_agg_fused`) both apply it, so they cannot drift.
pub(crate) enum Shape {
    /// A morsel reduces: partial every morsel.
    Morsels(usize),
    /// A morsel does not reduce but a worker's share does: [`chunked_partials`].
    Chunks(usize),
    /// Nothing reduces: partition this many ways and group each partition once.
    Partition(usize, usize),
}

impl Shape {
    /// The group count the sample estimates, whichever shape it chose.
    pub(crate) fn groups(&self) -> usize {
        match *self {
            Shape::Morsels(g) | Shape::Chunks(g) | Shape::Partition(_, g) => g,
        }
    }
}

/// The [`Shape`] for `sampled`, the partials of `rows_in` rows out of `total_rows`.
pub(crate) fn shape_from_sample(
    sampled: &[agg::Partial],
    aggregates: &[AggregateItem],
    rows_in: usize,
    total_rows: usize,
) -> Shape {
    let n = sampled.len();
    let saturating = groups_from_sample(sampled, rows_in, n, total_rows);
    let Some(width) = width_from_sample(sampled, rows_in, n, total_rows) else {
        return Shape::Morsels(saturating);
    };
    // The spread estimate below only ever raises this one, and a larger group count only makes
    // chunking pay less, so when this one already rules chunking out the merge it needs cannot
    // change the shape. Skipping it is what keeps a near-unique key's partition as cheap to
    // choose as it was: the merge is of every sampled partial, ~360 k rows at sf1 `lineitem`.
    let threads = rayon::current_num_threads().max(1);
    if !chunking_pays(threads, saturating, total_rows) {
        return Shape::Partition(width, saturating);
    }
    // How many distinct keys the sample held *in total*, which is what tells a clustered key
    // from a small domain — see [`estimated_groups_spread`]. It is one merge of the sample's
    // own partials, which are already in hand and small (the sample is a bounded fraction of
    // the input), and it is only asked for on the non-reducing branch, where the answer
    // decides between two shapes that differ by hundreds of milliseconds.
    let rows_of = |p: &agg::Partial| p.group_columns.first().map_or(0, |c| c.len());
    let union = agg::combine(sampled, &ops::agg_funcs(aggregates)).map_or(0, |p| rows_of(&p));
    let per_morsel: usize = sampled.iter().map(rows_of).sum();
    let groups = estimated_groups_spread(rows_in, per_morsel, union, n, total_rows);
    // The sample says a *morsel* does not reduce — but a morsel is 16,384 rows, and a group
    // count well under that reduces enormously over a whole worker's share. Both readings are
    // right and they choose different shapes, so the group count decides between them.
    if chunking_pays(threads, groups, total_rows) {
        Shape::Chunks(groups)
    } else {
        Shape::Partition(width, groups)
    }
}

/// Partial rows the merge may inherit, as a fraction of the input, before chunking is not
/// worth its concatenation.
///
/// Chunking replaces the partition path's hash-and-gather over the whole relation with one
/// contiguous copy per worker, and pays for it with a `combine` over `workers x groups`
/// partial rows. So the question is only ever how big that merge is relative to the relation
/// it saves gathering, and a quarter is the point past which the merge is the larger of the
/// two — at which point the gather it avoids is no longer the expensive half.
const CHUNK_MERGE_CEILING: f64 = 0.25;

/// Whether one partial per worker beats partitioning, for a group count this size.
pub(crate) fn chunking_pays(threads: usize, groups: usize, total_rows: usize) -> bool {
    if groups == 0 || total_rows == 0 || threads < 2 {
        return false;
    }
    (threads as f64) * (groups as f64) <= CHUNK_MERGE_CEILING * (total_rows as f64)
}
