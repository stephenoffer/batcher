//! Hash aggregation — built mergeable so the SAME code runs single-node and
//! distributed.
//!
//! Every aggregate is expressed as three composable steps:
//!
//! * **partial**  — group partition-local rows and emit *partial state* columns
//!   (e.g. `mean` emits `sum` and `count`, not the average).
//! * **combine**  — regroup partial states by key and merge them with an
//!   associative reducer. `combine(partial(A), partial(B)) == partial(A ∪ B)`.
//! * **finalize** — turn merged state into the output value (e.g. `sum / count`).
//!
//! Single-node execution is `finalize(partial(all_rows))`. Distributed execution
//! is `finalize(combine(partial(p) for each partition p))` after a shuffle by key.
//! Because the only difference is whether `combine` runs across partitions, an
//! operator that passes the distributive-equivalence test works both ways.
//!
//! Keys are encoded with arrow's row format (any key type, no per-type code);
//! per-group reductions reuse arrow's typed kernels (correctness-first).

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Int64Array};
use arrow::datatypes::DataType;
use rayon::prelude::*;

use crate::error::RuntimeError;

mod accum;
mod argextreme;
mod dispatch;
mod inputs;

/// Widen an `i64` sum accumulator to `i128`, preserving every group's running total.
///
/// The three functions below are the engine's answer to one problem, shared by the plain
/// aggregate (`accum`), the fused multi-aggregate (`fused`) and the whole-partition window
/// sum (`window::partition_agg`): **`checked_add` on an `i64` accumulator errors on the
/// running total, and the running total depends on the order rows arrive in.**
///
/// The multiset `{2^62, 2^62, -2^62, -2^62}` sums to 0, which fits an `i64` with room to
/// spare, yet it exceeds `i64` partway whenever the two positives land first. Erroring there
/// made a valid query's success a property of how its input happened to be batched:
///
/// ```text
/// one batch  [M, M, -M, -M]      -> SumOverflow
/// two        [M, -M] [M, -M]     -> 0
/// two        [M, M] [-M, -M]     -> SumOverflow
/// ```
///
/// Batching and partition count are scheduling decisions, so the same query succeeded
/// single-node and failed distributed on identical data. That is not one of the two
/// divergences the engine allows between one node and many (float reassociation, and a
/// window tie the `ORDER BY` leaves open); both of those are cases where the query does not
/// determine an answer, and here it determines 0.
///
/// Accumulating wide and narrowing once decides overflow on the *true* sum, which is a
/// property of the data alone. It is a **retry**, not the default, because a blanket `i128`
/// accumulator measured 1.29-1.37x the `i64` scatter loop; the fast path is untouched until
/// it actually overflows. `window::frame` avoids the same trap differently, by removing
/// leaving rows before adding entering ones so the accumulator never holds a superset of the
/// frame — which the aggregate path cannot do, because it has to add every row.
///
/// `i128` cannot itself overflow here: 2^64 rows of `i64::MAX` is below 2^127.
///
/// This retry fixes the *running* total inside one partial. The other half of the problem --
/// a partition whose own true total exceeds `i64` while the grand total fits -- is closed by
/// the partial *state*, which is an exact `i128` narrowed only in `finalize`: see
/// [`int_sum`].
pub(crate) fn promote_wide(sums: &[i64]) -> Vec<i128> {
    sums.iter().copied().map(i128::from).collect()
}

/// Narrow a promoted accumulator back to `i64`, erroring only if the **true** sum does not
/// fit. The retry widens the accumulator, never the result type.
pub(crate) fn narrow_wide(sums: Vec<i128>) -> Result<Vec<i64>, RuntimeError> {
    sums.into_iter()
        .map(|s| i64::try_from(s).map_err(|_| RuntimeError::SumOverflow))
        .collect()
}

/// The single-group form of [`sum_i64_wide`], which sums the column directly.
///
/// It exists because the caller's fast path is reached with an **empty** `group_ids`: with one
/// group there is nothing to look up, so that path never builds the slice. Retrying through
/// the group-id loop therefore visited no rows at all and returned NULL for a query whose
/// answer was 0 — silently, since a null sum is what an empty input legitimately produces.
pub(crate) fn global_sum_i64_wide(arr: &Int64Array) -> Result<ArrayRef, RuntimeError> {
    let mut sum = 0i128;
    let mut any = false;
    for i in 0..arr.len() {
        if arr.is_valid(i) {
            sum += i128::from(arr.value(i));
            any = true;
        }
    }
    // An all-null or empty input is a NULL sum, not 0, and must not report overflow.
    let narrowed = if any {
        i64::try_from(sum).map_err(|_| RuntimeError::SumOverflow)?
    } else {
        0
    };
    Ok(Arc::new(accum::masked_i64(vec![narrowed], vec![any])))
}

/// One exact `i128` pass over a whole `Int64` column, for the non-streaming callers that can
/// simply redo the work. See [`promote_wide`] for why the `i64` pass is not enough.
pub(crate) fn sum_i64_wide(
    arr: &Int64Array,
    group_ids: &[u32],
    num_groups: usize,
) -> Result<ArrayRef, RuntimeError> {
    let mut sums = vec![0i128; num_groups];
    let mut valid = vec![false; num_groups];
    for (i, &g) in group_ids.iter().enumerate() {
        if arr.is_valid(i) {
            sums[g as usize] += i128::from(arr.value(i));
            valid[g as usize] = true;
        }
    }
    Ok(Arc::new(accum::masked_i64(narrow_wide(sums)?, valid)))
}

// The per-function dispatch lives in its own module; `finalize` is re-exported so every
// caller's `agg::finalize(..)` is unchanged by the move, and `accumulate` is reachable as
// `crate::agg::accumulate` for `group::combine`.
use dispatch::accumulate;
pub use dispatch::finalize;
mod counted;
mod distinct;
mod distinct_on;
mod fused;
mod group;
mod int_sum;
mod masked;
/// Widen every bare `Int64` `SUM` state to its 128-bit form: what a partial must carry
/// wherever it is pooled with others under one schema (see `int_sum`). `None` when none.
pub use int_sum::widen_bare as widen_int_sum_states;
pub use masked::partial_masked;
pub(crate) mod median;
pub use median::lerp_quantile;
mod ordered_list;
mod sketch;
pub mod spill;
mod stats;
mod var;

/// The 128-bit sum state an integer `Mean` accumulates into: `Decimal128(38, 0)` *is* an
/// `i128`, so reusing it makes an exact AVG a wider *accumulator* rather than a new state
/// type to thread through partial/fused/combine/spill/distributed.
///
/// 38 digits holds any `i64` sum: the widest possible is `2^63 · 2^63 = 2^126 ≈ 8.5e37`.
///
/// **The state is 128-bit; the input is not widened to reach it.** `accum::sum_acc` and
/// `fused` accumulate an `Int64` column straight into `i128` group slots. Casting the whole
/// column first — which is what this used to do — allocated and wrote 16 bytes per row to
/// read 8, and then paid `Decimal128`'s scatter (a validity branch, a `checked_add` and a
/// `valid[g]` write per row) where the integer path has a branch-free no-null form. On
/// `AVG` over three 10M-row integer columns that widening was most of the query.
pub(crate) const MEAN_INT_ACCUMULATOR: DataType = DataType::Decimal128(38, 0);

/// The precision of a decimal `SUM`'s state and result: `SUM(decimal(p, s))` is
/// `decimal(38, s)`, the DuckDB / SQL-standard rule.
///
/// Keeping the input's precision, which the accumulators used to do, declared a type the
/// result does not fit: three `99999.99`s and a `1.10` in a `decimal(7, 2)` sum to
/// `300001.07`, eight digits under a seven-digit type. Nothing rejected it, because the `i128`
/// holds the value either way, but the column claimed a range its own rows leave, and a
/// consumer that trusts the declared precision (a Parquet writer, the GPU tier's schema
/// contract, another engine reading the Arrow) is entitled to. 38 is `Decimal128`'s maximum,
/// so a sum past it is the `i128` overflow `checked_add` already reports. The control plane's
/// type inference (`plan/logical/aggregate.py`) states the same rule, so `Dataset.schema`
/// matches what runs.
pub(crate) const DECIMAL_SUM_PRECISION: u8 = arrow::datatypes::DECIMAL128_MAX_PRECISION;

use accum::{
    bitfold_acc, bool_acc, concat_col, kahan_acc, minmax_acc, product_acc, require, sum_acc,
};
use argextreme::{arg_extreme_state, merge_arg_extreme};
use counted::{counted_state, merge_counted};
use distinct::{bucket_values_into_list, distinct_state, finalize_count_distinct, merge_distinct};
pub use distinct::{distinct_dense, distinct_parts, distinct_prefix, DistinctPrefix};
pub use distinct_on::{distinct_on, distinct_on_parts, OrderKey};
pub(crate) use group::assign_groups;
pub use group::concat_disjoint;
use median::{
    finalize_entropy, finalize_histogram, finalize_list_agg, finalize_mad, finalize_median,
    finalize_quantile, finalize_quantile_disc, listagg_state, median_state, merge_median,
};
pub use ordered_list::encode_order_keys;
use ordered_list::{finalize_ordered_list, merge_ordered_list, ordered_list_state};
use sketch::{
    approx_distinct_state, approx_quantile_state, finalize_approx_distinct,
    finalize_approx_quantile, merge_approx_distinct, merge_approx_quantile,
};
use stats::{
    covar_state, finalize_corr, finalize_covar, finalize_kurtosis, finalize_kurtosis_pop,
    finalize_skewness, merge_covar, merge_moments, moment_state,
};
use var::{count_non_null, finalize_mean, finalize_var, merge_welford, var_state};

/// A quantile's fraction `q`, carried at the full precision of the `f64` it arrived as.
///
/// It replaced a *permille* (`u16`, `round(q * 1000)`), which silently answered a different
/// quantile than the one asked for: `quantile(x, 0.1234)` over `0..=1000` returned `123.0`
/// where DuckDB returns `123.4`, and the bounded spill path -- which reads the plan's `f64`
/// directly -- returned `123.4`, so the same query changed its answer when it spilled.
/// Stored as the float's bits so `AggFunc` stays `Copy + Eq`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fraction(u64);

impl Fraction {
    /// The fraction `q` (expected in `[0, 1]`; finalizers clamp).
    #[must_use]
    pub fn new(q: f64) -> Self {
        Self(q.to_bits())
    }

    /// The fraction as an `f64`.
    #[must_use]
    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

pub use bc_ir::QuantileInterpolation;

/// An aggregate function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggFunc {
    CountStar,
    Count,
    /// COUNT(DISTINCT x). Exact and mergeable: the partial state is the set of
    /// distinct (non-null) values per group, held as one `List` column; combining
    /// unions the sets, finalizing counts them.
    CountDistinct,
    Sum,
    Min,
    Max,
    Mean,
    /// Sample variance (Bessel-corrected). State: (sum, sum_of_squares, count).
    Var,
    /// Sample standard deviation = sqrt(Var).
    Stddev,
    /// Median. Exact and mergeable: the partial state is each group's non-null
    /// values as one `List` column; combining concatenates the lists, finalizing
    /// sorts each list and takes the middle (averaging the two middle for an even
    /// count, matching DuckDB).
    Median,
    /// Continuous quantile (`percentile_cont`) at `q`. Same list-state machinery as
    /// `Median` (which is the q=0.5 linear case); finalizing selects around position
    /// `q · (n-1)` and resolves it by the interpolation (linear by default).
    Quantile(Fraction, QuantileInterpolation),
    /// `array_agg` — collect each group's non-null values into a `List` (in
    /// arrival order). Same list-state as `Median`; finalize returns the list.
    ListAgg,
    /// `bool_and` — logical AND of a group's non-null boolean values (null if the
    /// group has none). Mergeable: AND associates/commutes, so the partial boolean
    /// state re-folds identically.
    BoolAnd,
    /// `bool_or` — logical OR of a group's non-null boolean values (null if none).
    BoolOr,
    /// `approx_count_distinct` — bounded-memory distinct count via a per-group HLL
    /// sketch (mergeable; ~2% error). The skew-safe alternative to `CountDistinct`,
    /// whose exact per-group value list can OOM on a hot key.
    ApproxCountDistinct,
    /// `approx_quantile` at `q` (e.g. 0.5 = median) via a per-group sketch
    /// (mergeable, bounded memory). The skew-safe alternative to `Median`/
    /// `Quantile`, whose exact per-group value list can OOM on a hot key.
    ApproxQuantile(Fraction),
    /// `mode` — the most frequent value per group (same list state as `Median`).
    /// Ties broken by the smallest value, so it is deterministic / mergeable.
    Mode,
    /// `n50`/`n90` — assembly-contiguity *length* at permille `p`. See `agg::assembly` for
    /// what these mean and why they are not quantiles. All three share `Median`'s value-list
    /// state, so they merge for free.
    NLength(u16),
    /// `l50`/`l90` — the *count* of pieces reaching permille `p`. → Int64.
    LCount(u16),
    /// `aun` — the area under the Nx curve, `Σ(l²)/Σ(l)`. Threshold-free, takes no param.
    AuN,
    /// `arg_min` — the value at the row with the minimum ordering key (two-input;
    /// 2-column state). Key ties break to the smallest value (mergeable).
    ArgMin,
    /// `arg_max` — the value at the row with the maximum ordering key.
    ArgMax,
    /// `product` — product of a group's non-null values as Float64 (DuckDB
    /// `product`). Mergeable: multiplication associates/commutes, and f64 avoids
    /// the integer overflow a wrapping i64 product would hit.
    Product,
    /// `bit_and` — bitwise AND of a group's non-null Int64 values (mergeable).
    BitAnd,
    /// `bit_or` — bitwise OR of a group's non-null Int64 values (mergeable).
    BitOr,
    /// `bit_xor` — bitwise XOR of a group's non-null Int64 values (mergeable).
    BitXor,
    /// `covar_pop`/`covar_samp` — population/sample covariance of two inputs.
    /// Two-input, 6-column sum-of-powers state, mergeable by summing.
    CovarPop,
    CovarSamp,
    /// `corr` — Pearson correlation of two inputs (same 6-column state as covar).
    Corr,
    /// `skewness`/`kurtosis` — sample skewness / excess kurtosis of one input.
    /// Single-input, 5-column moment state, mergeable by summing.
    Skewness,
    Kurtosis,
    /// `histogram` — a `Map<value, count>` of each group's values (DuckDB
    /// `histogram`). Same per-group value-list state as `Median`; finalize counts.
    Histogram,
    /// `any_value`/`arbitrary` — an unspecified element of the group, resolved to the
    /// minimum so the fold stays commutative (and so one node and a hundred agree).
    AnyValue,
    /// `entropy` — base-2 Shannon entropy of the group's value distribution. Same
    /// per-group value-list state as `Median`.
    Entropy,
    /// `mad` — the median absolute deviation, `median(|x - median(x)|)`. Same state.
    Mad,
    /// `quantile_disc` at `q` — the quantile *element*, not an
    /// interpolation between two of them. Same state.
    QuantileDisc(Fraction),
    /// `approx_top_k` — the `k` most frequent values as a `List`, exactly. Same state.
    ApproxTopK(u16),
    /// `kurtosis_pop` — population excess kurtosis (`m4/m2² - 3`). Same 5-column
    /// moment state as `Kurtosis`, which is the sample-corrected form.
    KurtosisPop,
    /// `kahan_sum`/`fsum` — compensated summation, 2-column `(sum, compensation)` state.
    /// Mergeable, and never less accurate than `Sum`.
    KahanSum,
    /// `arg_min_null`/`arg_max_null` — `arg_min`/`arg_max` that keep a row whose *value* is
    /// null (DuckDB's null-keeping forms, and Spark's/Polars' `min_by`/`max_by`). Same
    /// `(key, value)` state; only a null key removes a row.
    ArgMinNull,
    ArgMaxNull,
    /// `skewness_pop` — population skewness `m3/m2^1.5`. Same 5-column moment state.
    SkewnessPop,
    /// `modes` — every most-frequent value, ascending, as a `List`. Same counted state as
    /// `Mode`, of which it is the untruncated form.
    Modes,
    /// `array_agg(x ORDER BY k)` — `ListAgg` whose element order is defined: by the order
    /// keys, then by the value (ascending, nulls last). Two-input: the call's `key` is the
    /// keys pre-encoded by [`encode_order_keys`]. State is two aligned lists (values, encoded
    /// keys); see `agg::ordered_list` for why the order survives any partitioning.
    ListAggOrdered,
}

impl AggFunc {
    /// Number of partial-state columns this aggregate carries (1 for most;
    /// `mean` and `arg_min`/`arg_max` are 2; `var`/`stddev` are 3). The spill path
    /// *and* the distributed flatten/unflatten use this to pack/unpack a
    /// [`Partial`]'s state columns — it is the single source of truth for arity.
    ///
    /// **Exhaustive on purpose — do not add a `_` arm.** This one number decides how many
    /// columns the distributed shuffle packs per aggregate and how many it unpacks on the
    /// other side, so a variant answering `1` when it carries three states does not fail: it
    /// reads the *next* aggregate's first state column as its own second and third, and the
    /// query returns a plausible wrong number. Single-node never packs anything, so every
    /// local test passes. A wildcard arm makes that the default for a variant nobody
    /// remembered; without one, adding a variant does not compile until its arity is stated.
    #[must_use]
    pub fn state_arity(self) -> usize {
        match self {
            // Two: a value and the counter or key that qualifies it.
            AggFunc::Mean
            | AggFunc::ArgMin
            | AggFunc::ArgMax
            | AggFunc::ArgMinNull
            | AggFunc::ArgMaxNull
            | AggFunc::KahanSum => 2,
            // The values and their encoded order keys, as two aligned lists.
            AggFunc::ListAggOrdered => 2,
            // Distinct values AND their counts.
            AggFunc::Mode | AggFunc::Modes | AggFunc::ApproxTopK(_) => 2,
            // Three: (sum, sum_of_squares, count).
            AggFunc::Var | AggFunc::Stddev => 3,
            // Five / six: the sum-of-powers moment states.
            AggFunc::Skewness | AggFunc::SkewnessPop | AggFunc::Kurtosis | AggFunc::KurtosisPop => {
                5
            }
            AggFunc::CovarPop | AggFunc::CovarSamp | AggFunc::Corr => 6,
            // One: a scalar accumulator, a sketch, or a per-group value list.
            AggFunc::CountStar
            | AggFunc::Count
            | AggFunc::CountDistinct
            | AggFunc::Sum
            | AggFunc::Min
            | AggFunc::Max
            | AggFunc::Median
            | AggFunc::Quantile(..)
            | AggFunc::QuantileDisc(_)
            | AggFunc::ListAgg
            | AggFunc::BoolAnd
            | AggFunc::BoolOr
            | AggFunc::ApproxCountDistinct
            | AggFunc::ApproxQuantile(_)
            | AggFunc::NLength(_)
            | AggFunc::LCount(_)
            | AggFunc::AuN
            | AggFunc::Product
            | AggFunc::BitAnd
            | AggFunc::BitOr
            | AggFunc::BitXor
            | AggFunc::Histogram
            | AggFunc::AnyValue
            | AggFunc::Entropy
            | AggFunc::Mad => 1,
        }
    }

    /// The snake_case name errors report this aggregate by.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            AggFunc::CountStar => "count_star",
            AggFunc::Count => "count",
            AggFunc::CountDistinct => "count_distinct",
            AggFunc::Sum => "sum",
            AggFunc::Min => "min",
            AggFunc::Max => "max",
            AggFunc::Mean => "mean",
            AggFunc::Var => "var",
            AggFunc::Stddev => "stddev",
            AggFunc::Median => "median",
            AggFunc::Quantile(..) => "quantile",
            AggFunc::ListAgg => "list_agg",
            AggFunc::BoolAnd => "bool_and",
            AggFunc::BoolOr => "bool_or",
            AggFunc::ApproxCountDistinct => "approx_count_distinct",
            AggFunc::ApproxQuantile(_) => "approx_quantile",
            AggFunc::Mode => "mode",
            AggFunc::NLength(500) => "n50",
            AggFunc::NLength(900) => "n90",
            AggFunc::NLength(_) => "nx",
            AggFunc::LCount(500) => "l50",
            AggFunc::LCount(900) => "l90",
            AggFunc::LCount(_) => "lx",
            AggFunc::AuN => "aun",
            AggFunc::ArgMin => "arg_min",
            AggFunc::ArgMax => "arg_max",
            AggFunc::Product => "product",
            AggFunc::BitAnd => "bit_and",
            AggFunc::BitOr => "bit_or",
            AggFunc::BitXor => "bit_xor",
            AggFunc::CovarPop => "covar_pop",
            AggFunc::CovarSamp => "covar_samp",
            AggFunc::Corr => "corr",
            AggFunc::Skewness => "skewness",
            AggFunc::Kurtosis => "kurtosis",
            AggFunc::Histogram => "histogram",
            AggFunc::AnyValue => "any_value",
            AggFunc::Entropy => "entropy",
            AggFunc::Mad => "mad",
            AggFunc::QuantileDisc(_) => "quantile_disc",
            AggFunc::ApproxTopK(_) => "approx_top_k",
            AggFunc::KurtosisPop => "kurtosis_pop",
            AggFunc::KahanSum => "kahan_sum",
            AggFunc::ArgMinNull => "arg_min_null",
            AggFunc::ArgMaxNull => "arg_max_null",
            AggFunc::SkewnessPop => "skewness_pop",
            AggFunc::Modes => "modes",
            AggFunc::ListAggOrdered => "list_agg_ordered",
        }
    }
}

/// One aggregate to compute: a function and its (optional) pre-evaluated input.
pub struct AggCall {
    pub func: AggFunc,
    pub values: Option<ArrayRef>,
    /// Second input — the ordering key for `arg_min`/`arg_max`, the paired column for
    /// `covar`/`corr`, or the encoded order keys for `ListAggOrdered`. `None` for all
    /// single-input aggregates.
    pub key: Option<ArrayRef>,
}

impl AggCall {
    /// A single-input aggregate call (no ordering key).
    #[must_use]
    pub fn new(func: AggFunc, values: Option<ArrayRef>) -> Self {
        Self {
            func,
            values,
            key: None,
        }
    }

    /// A two-input aggregate call (`arg_min`/`arg_max`): value + ordering key.
    #[must_use]
    pub fn with_key(func: AggFunc, values: Option<ArrayRef>, key: Option<ArrayRef>) -> Self {
        Self { func, values, key }
    }
}

/// Partition-local partial aggregation result: the distinct group-key columns,
/// and per-aggregate *state* columns (1 column for most, 2 for `mean`).
pub struct Partial {
    pub group_columns: Vec<ArrayRef>,
    pub states: Vec<Vec<ArrayRef>>,
}

/// Final aggregation result: group-key columns followed by one column per aggregate.
pub struct GroupAggResult {
    pub group_columns: Vec<ArrayRef>,
    pub agg_columns: Vec<ArrayRef>,
}

/// Single-node convenience: `finalize(partial(...))` — the serial oracle the mergeable-path
/// tests compare against.
#[cfg(test)]
pub(crate) fn group_aggregate(
    group_keys: &[ArrayRef],
    calls: &[AggCall],
    num_rows: usize,
) -> Result<GroupAggResult, RuntimeError> {
    let funcs: Vec<AggFunc> = calls.iter().map(|c| c.func).collect();
    let partial = partial(group_keys, calls, num_rows)?;
    let agg_columns = finalize(&funcs, &partial)?;
    Ok(GroupAggResult {
        group_columns: partial.group_columns,
        agg_columns,
    })
}

/// Step 1: partition-local partial aggregation.
///
/// Single-pass and vectorized: group keys are hashed to dense group ids once,
/// then each aggregate scatters its values into per-group accumulators in one
/// linear scan. This is the hot path on large inputs (no per-group `take`).
pub fn partial(
    group_keys: &[ArrayRef],
    calls: &[AggCall],
    num_rows: usize,
) -> Result<Partial, RuntimeError> {
    // Widen a `Mean`'s Int64 input to a 128-bit accumulator once, up front, so both the
    // global and grouped paths (and every fused/combine/distributed step downstream) carry
    // one sum-state type. AVG needs a sum wider than the exact i64 `SUM` accumulator, which
    // errors on a large-magnitude integer column (e.g. ClickBench `UserID`). `SUM` itself is
    // untouched (it keeps the exact i64 accumulator that errors rather than wrap).
    // Decode any dictionary-encoded value/ordering inputs to their plain value type before
    // the typed accumulator kernels (which downcast to a concrete array) run. Group *keys*
    // need no such step — `assign_groups` routes a dictionary key through arrow's
    // `RowConverter`, which encodes it natively. Identity (no realloc) when no input is a
    // dictionary, so the common case pays only one `data_type()` check per call.
    with_prepared_calls(calls, |calls| {
        median::share::sharing_lists(calls, |calls| {
            // Global aggregate (no GROUP BY): every row is one group, so each aggregate's
            // partial state is the whole-column reduction — computable with arrow's SIMD kernels
            // and, for those, WITHOUT the `vec![0u32; num_rows]` group-id buffer the grouped
            // path allocates (and zeroes) per morsel but never reads on the single-group fast
            // paths. That allocation dominated a global `SUM`/`MIN`/`MAX`/`COUNT` (measured
            // ~2 ms at 6 M rows).
            if group_keys.is_empty() {
                return accum::global_partial(calls, num_rows);
            }
            let (group_ids, num_groups, group_columns) = assign_groups(group_keys, num_rows)?;
            Ok(Partial {
                group_columns,
                states: accumulate_states(calls, &group_ids, num_groups)?,
            })
        })
    })
}

/// `f` over `calls` with every input prepared for the typed accumulators: dictionary inputs
/// decoded, narrow ones normalized, and a `Mean`'s widened (see [`partial`]).
fn with_prepared_calls<R>(
    calls: &[AggCall],
    f: impl FnOnce(&[AggCall]) -> Result<R, RuntimeError>,
) -> Result<R, RuntimeError> {
    let decoded = inputs::decode_dict_call_inputs(calls)?;
    let calls = decoded.as_deref().unwrap_or(calls);
    let normalized = inputs::normalize_call_inputs(calls)?;
    let calls = normalized.as_deref().unwrap_or(calls);
    let widened = inputs::widen_mean_inputs(calls)?;
    f(widened.as_deref().unwrap_or(calls))
}

/// Every call's state over rows grouped by `group_ids`, each `num_groups` long.
fn accumulate_states(
    calls: &[AggCall],
    group_ids: &[u32],
    num_groups: usize,
) -> Result<Vec<Vec<ArrayRef>>, RuntimeError> {
    // Fused fast path: the simple scalar aggregates (sum/count/min/max/mean) read
    // `group_ids` *once* in a single fused scan instead of once per aggregate. It
    // fills `slots[idx]` for the calls it fused (positions match `calls`) and leaves
    // the rest `None` for the per-call loop below — so the result is identical, just
    // with fewer passes over `group_ids`. A no-op when <2 calls are fusable.
    let mut slots: Vec<Option<Vec<ArrayRef>>> = vec![None; calls.len()];
    fused::run_fused(calls, group_ids, num_groups, &mut slots)?;
    calls
        .iter()
        .zip(slots)
        .map(|(call, slot)| match slot {
            Some(fused_state) => Ok(fused_state), // already computed in the fused scan
            None => accum::accumulate_call(call, group_ids, num_groups),
        })
        .collect()
}

/// The partial-row count above which `combine` regroups in parallel (hash-radix), resolving
/// `0` — the configured default — to the machine-derived crossover.
///
/// A caller may pin a number instead (`EngineConfig.radix_parallel_threshold`); that is a
/// performance override, never a semantic one, since both paths compute the same relation.
#[must_use]
pub fn radix_parallel_threshold(configured: usize) -> usize {
    if configured > 0 {
        configured
    } else {
        group::radix_parallel_default()
    }
}

/// Step 2: merge partial results (across partitions) into one partial result.
/// `combine([p]) ≡ p`; combining is associative for all supported functions. Uses
/// the default radix threshold; the executor calls [`combine_with`] to tune it.
pub fn combine(parts: &[Partial], funcs: &[AggFunc]) -> Result<Partial, RuntimeError> {
    combine_with(parts, funcs, 0)
}

/// [`combine`] with a caller-supplied radix-parallel threshold (performance-only —
/// above it the large regroup runs parallel hash-radix, below it serial; the result
/// is identical, group order being unspecified for a hash aggregate either way).
pub fn combine_with(
    parts: &[Partial],
    funcs: &[AggFunc],
    radix_parallel_threshold: usize,
) -> Result<Partial, RuntimeError> {
    combine_sized(parts, funcs, radix_parallel_threshold, 0)
}

/// [`combine_with`] told how many groups the merge is expected to produce.
///
/// The regroup's width wants to be a function of that count — each partition's group table
/// should stay cache-resident — but the count is not knowable *inside* `combine`: it is
/// exactly what the merge computes, and the cheap proxies for it (total partial rows, the
/// largest partial) are wrong by 10-70x in opposite directions at the two ends of the range.
/// One caller does know: the executor sampled this aggregate's morsels to choose its shape,
/// and `bc_interp::agg_par` inverts that sample into a group-count estimate accurate to
/// within a few percent. This is the parameter that carries it down.
///
/// The width matters, and no single flat value serves both ends of the range: one per core
/// is the best setting at 10 k groups and **1.35x off** at 6.3 M. A flat 4x oversubscription
/// measured 1.2-1.6x on the high-cardinality shapes and 0.85-0.90x on the low ones in a
/// whole-query A/B, consistently, over six paired rounds. The measured table is on
/// `group::radix_partitions`, which turns this count into the width.
///
/// `estimated_groups == 0` means "not known", and keeps one partition per core — so every
/// caller that does not measure is byte-for-byte unchanged.
pub fn combine_sized(
    parts: &[Partial],
    funcs: &[AggFunc],
    radix_parallel_threshold: usize,
    estimated_groups: usize,
) -> Result<Partial, RuntimeError> {
    assert!(!parts.is_empty(), "combine requires at least one partial");
    // A persisted partial from before `int_sum` carries a bare `Int64` SUM state.
    let upgraded = int_sum::upgrade_all(parts, funcs)?;
    let parts = upgraded.as_deref().unwrap_or(parts);
    let radix_parallel_threshold = self::radix_parallel_threshold(radix_parallel_threshold);

    // A single partial is already grouped (`combine([p]) ≡ p`), so re-folding it is
    // identity for every associative reducer — skip the concat + re-encode + re-group
    // (the common single-morsel small-query path; the clone is an Arc refcount bump).
    if parts.len() == 1 {
        let p = &parts[0];
        return Ok(Partial {
            group_columns: p.group_columns.clone(),
            states: p.states.clone(),
        });
    }

    let n_keys = parts[0].group_columns.len();
    let total_rows = partial_rows(parts);

    // High-cardinality combine (the distinct / many-group case) regroups a large relation.
    // Above the threshold, hash-radix partitions by key and groups AND merges each partition
    // independently across threads (partitions are key-disjoint, so no cross-partition merge)
    // — parallelizing the otherwise-serial merge scan that dominates a many-group combine.
    // Below it, and for global aggregates (no keys), the serial path wins (the radix machinery
    // is pure overhead on a small/single group), and only that path needs the partials
    // concatenated at all.
    if total_rows > radix_parallel_threshold && n_keys > 0 {
        let partitions = group::radix_partitions(estimated_groups);
        let (group_columns, states) = group::combine_radix(parts, funcs, total_rows, partitions)?;
        return Ok(Partial {
            group_columns,
            states,
        });
    }

    // The serial regroup reads its input as one array per column, so this path — and only
    // this path — concatenates the partials.
    let group_concat: Vec<ArrayRef> = (0..n_keys)
        .into_par_iter()
        .map(|i| concat_col(parts.iter().map(|p| &p.group_columns[i])))
        .collect::<Result<_, _>>()?;
    // A value list several aggregates share (`median::share`) is concatenated and merged once,
    // and the merged arrays stay shared for the next combine up.
    let twin = median::share::state_twins(parts, funcs);
    let mut state_concats: Vec<Vec<ArrayRef>> = Vec::with_capacity(funcs.len());
    for (a, t) in twin.iter().enumerate() {
        state_concats.push(match t {
            Some(b) => state_concats[*b].clone(),
            None => (0..parts[0].states[a].len())
                .map(|c| concat_col(parts.iter().map(|p| &p.states[a][c])))
                .collect::<Result<_, _>>()?,
        });
    }
    let (group_ids, num_groups, merged_group_columns) = assign_groups(&group_concat, total_rows)?;
    let mut states: Vec<Vec<ArrayRef>> = Vec::with_capacity(funcs.len());
    for (a, &func) in funcs.iter().enumerate() {
        states.push(match twin[a] {
            Some(b) => states[b].clone(),
            None => group::merge_state(func, &state_concats[a], &group_ids, num_groups)?,
        });
    }
    Ok(Partial {
        group_columns: merged_group_columns,
        states,
    })
}

/// [`combine`], keeping the hash-radix partitions **separate** instead of concatenating them
/// into one `Partial`.
///
/// The partitions are key-disjoint, so their union is exactly the relation [`combine`]
/// returns — a caller that can emit several morsels (every executor's aggregate tail can)
/// gets the same rows in the same order without paying the concat, which on a
/// high-cardinality string key is the largest single term in the merge. Returns one `Partial`
/// per non-empty partition, in partition order.
///
/// Falls back to a one-element `Vec` — plain [`combine_with`] — whenever the radix regroup
/// would not have run anyway (a small merge, a single partial, or a global aggregate with no
/// group keys), so callers get a uniform shape and never a second semantics.
pub fn combine_partitioned(
    parts: &[Partial],
    funcs: &[AggFunc],
    radix_parallel_threshold: usize,
) -> Result<Vec<Partial>, RuntimeError> {
    assert!(!parts.is_empty(), "combine requires at least one partial");
    let upgraded = int_sum::upgrade_all(parts, funcs)?;
    let parts = upgraded.as_deref().unwrap_or(parts);
    let radix_parallel_threshold = self::radix_parallel_threshold(radix_parallel_threshold);
    let n_keys = parts[0].group_columns.len();
    let total_rows = partial_rows(parts);
    if parts.len() == 1 || n_keys == 0 || total_rows <= radix_parallel_threshold {
        return Ok(vec![combine_with(parts, funcs, radix_parallel_threshold)?]);
    }
    let per = group::combine_radix_parts(parts, funcs, total_rows, group::radix_partitions(0))?;
    Ok(per
        .into_iter()
        .filter(|(g, _)| g.first().is_none_or(|c| !c.is_empty()))
        .map(|(group_columns, states)| Partial {
            group_columns,
            states,
        })
        .collect())
}

/// Rows the partials carry between them: the key-column length, or — for a GLOBAL aggregate,
/// which has no key columns — one state row per partial.
fn partial_rows(parts: &[Partial]) -> usize {
    match parts[0].group_columns.first() {
        Some(_) => parts.iter().map(|p| p.group_columns[0].len()).sum(),
        None => parts
            .iter()
            .map(|p| {
                p.states
                    .first()
                    .and_then(|s| s.first())
                    .map_or(0, |c| c.len())
            })
            .sum(),
    }
}

/// `kahan_sum`'s finalize: the compensated total is `sum + compensation`, added back
/// exactly once so the correction is not applied twice by a repeated `combine`.
fn finalize_kahan(sums: &ArrayRef, comps: &ArrayRef) -> Result<Vec<ArrayRef>, RuntimeError> {
    use arrow::array::{Array, AsArray, Float64Array};
    let (s, c) = (
        sums.as_primitive::<arrow::datatypes::Float64Type>(),
        comps.as_primitive::<arrow::datatypes::Float64Type>(),
    );
    let out: Float64Array = (0..s.len())
        .map(|i| (!s.is_null(i)).then(|| s.value(i) + c.value(i)))
        .collect();
    Ok(vec![Arc::new(out)])
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{AsArray, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{Float64Type, Int64Type};
    use arrow::row::{RowConverter, SortField};
    use hashbrown::hash_table::Entry;
    use hashbrown::HashTable;

    #[test]
    fn aggregate_over_dictionary_inputs_equals_decoded() {
        use arrow::array::DictionaryArray;
        use arrow::datatypes::Int32Type;
        // A dictionary-encoded VALUE column and a dictionary-encoded group KEY column, plus
        // their decoded forms — group_aggregate must give the same result over either.
        let val_dict: DictionaryArray<Int32Type> = {
            let v: DictionaryArray<Int32Type> = [Some("x"), Some("y"), Some("x"), Some("z")]
                .into_iter()
                .collect();
            v
        };
        let key_dict: DictionaryArray<Int32Type> = [Some("g1"), Some("g1"), Some("g2"), Some("g2")]
            .into_iter()
            .collect();
        let val_arr: ArrayRef = Arc::new(val_dict);
        let key_arr: ArrayRef = Arc::new(key_dict);
        let val_plain = arrow::compute::cast(&val_arr, &DataType::Utf8).unwrap();
        let key_plain = arrow::compute::cast(&key_arr, &DataType::Utf8).unwrap();

        // COUNT(val) grouped by key: count is non-null values per group; MIN(val) too.
        let run = |k: &ArrayRef, v: &ArrayRef| {
            let calls = [
                AggCall::new(AggFunc::Count, Some(v.clone())),
                AggCall::new(AggFunc::Min, Some(v.clone())),
            ];
            let r = group_aggregate(std::slice::from_ref(k), &calls, 4).unwrap();
            // Sort by the (string) group key so the two runs line up regardless of order.
            let gk = arrow::compute::cast(&r.group_columns[0], &DataType::Utf8).unwrap();
            let idx = arrow::compute::sort_to_indices(&gk, None, None).unwrap();
            let sorted: Vec<ArrayRef> = std::iter::once(&gk)
                .chain(r.agg_columns.iter())
                .map(|c| arrow::compute::take(c, &idx, None).unwrap())
                .collect();
            sorted
        };
        let from_dict = run(&key_arr, &val_arr);
        let from_plain = run(&key_plain, &val_plain);
        for (a, b) in from_dict.iter().zip(from_plain.iter()) {
            assert_eq!(a.as_ref(), b.as_ref(), "dict vs decoded aggregate mismatch");
        }
    }

    #[test]
    fn minmax_over_booleans_orders_false_below_true() {
        // SQL orders `false < true`, so `min` is the AND of a group's values and `max` is the
        // OR. Before this arm existed, `min(flag)` raised "not supported for column type
        // Boolean" — while a Parquet footer, which *does* record an exact boolean min/max,
        // happily answered the same query `false` from metadata. The engine and the metadata
        // shortcut disagreed, and the shortcut was the one that looked right.
        use arrow::array::BooleanArray;

        // Two groups: g0 = [true, false, null] → min false, max true;
        //             g1 = [true, true]        → min true,  max true.
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![0, 0, 0, 1, 1]));
        let values: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
            Some(true),
            Some(true),
        ]));
        let calls = [
            AggCall::new(AggFunc::Min, Some(values.clone())),
            AggCall::new(AggFunc::Max, Some(values.clone())),
            // `bool_and`/`bool_or` must give exactly the same answer — they are the same fold.
            AggCall::new(AggFunc::BoolAnd, Some(values.clone())),
            AggCall::new(AggFunc::BoolOr, Some(values)),
        ];
        let out = group_aggregate(std::slice::from_ref(&keys), &calls, 5).unwrap();
        let group = out.group_columns[0].as_primitive::<Int64Type>();
        let col = |i: usize| {
            out.agg_columns[i]
                .as_any()
                .downcast_ref::<BooleanArray>()
                .expect("boolean min/max output")
                .clone()
        };
        let (min, max, and, or) = (col(0), col(1), col(2), col(3));
        for row in 0..group.len() {
            let (want_min, want_max) = if group.value(row) == 0 {
                (false, true)
            } else {
                (true, true)
            };
            assert_eq!(
                min.value(row),
                want_min,
                "min of group {}",
                group.value(row)
            );
            assert_eq!(
                max.value(row),
                want_max,
                "max of group {}",
                group.value(row)
            );
            assert_eq!(min.value(row), and.value(row), "min must equal bool_and");
            assert_eq!(max.value(row), or.value(row), "max must equal bool_or");
        }
    }

    #[test]
    fn boolean_minmax_is_mergeable_across_partitions() {
        // The invariant every stateful primitive owes: combining the partials of a partition
        // must equal aggregating the whole. A boolean min/max folds with AND/OR, which are
        // associative and commutative, so any partition order merges to the same answer.
        use arrow::array::BooleanArray;

        let whole: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            Some(true),
            Some(true),
        ]));
        let keys: ArrayRef = Arc::new(Int64Array::from(vec![7, 7, 7, 7]));

        let single = group_aggregate(
            std::slice::from_ref(&keys),
            &[
                AggCall::new(AggFunc::Min, Some(whole.clone())),
                AggCall::new(AggFunc::Max, Some(whole)),
            ],
            4,
        )
        .unwrap();

        // The same rows split across two partitions, each partially aggregated, then combined.
        let split = |vals: Vec<Option<bool>>| -> GroupAggResult {
            let rows = vals.len();
            let k: ArrayRef = Arc::new(Int64Array::from(vec![7i64; rows]));
            let v: ArrayRef = Arc::new(BooleanArray::from(vals));
            group_aggregate(
                std::slice::from_ref(&k),
                &[
                    AggCall::new(AggFunc::Min, Some(v.clone())),
                    AggCall::new(AggFunc::Max, Some(v)),
                ],
                rows,
            )
            .unwrap()
        };
        let left = split(vec![Some(true), Some(false)]);
        let right = split(vec![Some(true), Some(true)]);

        // Combining two partials is the same fold over their outputs (min-of-mins, max-of-maxs).
        let merged_keys: ArrayRef = Arc::new(Int64Array::from(vec![7i64, 7]));
        let merge = |a: &ArrayRef, b: &ArrayRef, func: AggFunc| {
            let values: ArrayRef = arrow::compute::concat(&[a.as_ref(), b.as_ref()]).unwrap();
            group_aggregate(
                std::slice::from_ref(&merged_keys),
                &[AggCall::new(func, Some(values))],
                2,
            )
            .unwrap()
            .agg_columns[0]
                .clone()
        };
        let combined_min = merge(&left.agg_columns[0], &right.agg_columns[0], AggFunc::Min);
        let combined_max = merge(&left.agg_columns[1], &right.agg_columns[1], AggFunc::Max);

        assert_eq!(combined_min.as_ref(), single.agg_columns[0].as_ref());
        assert_eq!(combined_max.as_ref(), single.agg_columns[1].as_ref());
    }

    #[test]
    fn mean_over_int64_does_not_overflow() {
        // Two i64::MAX values sum to > i64::MAX (a SUM must error there); AVG sums in f64,
        // so it returns their mean (≈ i64::MAX) instead of overflowing. This is exactly
        // ClickBench's `AVG(UserID)`, which errored before the f64 mean accumulator.
        let values: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, i64::MAX]));
        // Global (no group) and grouped both route through `partial`; test the grouped
        // path (single group) so `assign_groups` + fused/per-call scans are exercised.
        let keys: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![7i64, 7]))];
        let calls = [AggCall::new(AggFunc::Mean, Some(values))];
        let p = partial(&keys, &calls, 2).expect("AVG(int64) must not overflow");
        let out = finalize(&[AggFunc::Mean], &p).expect("finalize");
        let got = out[0].as_primitive::<Float64Type>().value(0);
        assert!((got - i64::MAX as f64).abs() < 1.0, "got {got}");
    }

    /// AVG over an integer column is **exact**, not "close in f64".
    ///
    /// These values are each exactly representable as an `f64`, so the old failure was not
    /// about the inputs: accumulating them in `f64` let `2^62` swallow the neighbouring
    /// `-1`, `2` and `-3`, and the answer came back `-1/6` (or `0`, depending on reduction
    /// order) against a true `-2/6`. Nothing about that is a rounding tolerance.
    #[test]
    fn mean_over_int64_is_exact_under_cancellation() {
        let values: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(-1),
            Some(1 << 62),
            Some(-(1i64 << 62)),
            Some(2),
            None,
            Some(-3),
            Some(0),
        ]));
        let keys: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![7i64; 7]))];
        let calls = [AggCall::new(AggFunc::Mean, Some(values))];
        let p = partial(&keys, &calls, 7).expect("partial");
        let out = finalize(&[AggFunc::Mean], &p).expect("finalize");
        let got = out[0].as_primitive::<Float64Type>().value(0);
        assert_eq!(got, -2.0 / 6.0, "AVG must be the exact sum over the count");
    }

    /// …and it stays exact once the input is split across partials and combined, which is
    /// the distributed and multi-core shape of the same query.
    #[test]
    fn mean_over_int64_is_exact_across_a_combine() {
        let key: ArrayRef = Arc::new(Int64Array::from(vec![7i64, 7]));
        let mk = |a: i64, b: i64| {
            let v: ArrayRef = Arc::new(Int64Array::from(vec![a, b]));
            partial(
                &[Arc::clone(&key)],
                &[AggCall::new(AggFunc::Mean, Some(v))],
                2,
            )
            .expect("p")
        };
        let parts = vec![mk(-1, 1 << 62), mk(-(1i64 << 62), 2), mk(-3, 0)];
        let merged = combine(&parts, &[AggFunc::Mean]).expect("combine");
        let out = finalize(&[AggFunc::Mean], &merged).expect("finalize");
        let got = out[0].as_primitive::<Float64Type>().value(0);
        assert_eq!(got, -2.0 / 6.0);
    }

    #[test]
    fn mean_over_decimal128_returns_double() {
        use arrow::array::Decimal128Array;
        // A Decimal128(10,2) column: raw 150/250/350 == 1.50/2.50/3.50 → mean 2.50.
        // Before Decimal was widened, this raised "aggregate mean is not supported for
        // column type Decimal128(..)".
        let dec = Decimal128Array::from(vec![150i128, 250, 350])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let values: ArrayRef = Arc::new(dec);
        let keys: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![1i64, 1, 1]))];
        let calls = [AggCall::new(AggFunc::Mean, Some(values))];
        let p = partial(&keys, &calls, 3).expect("AVG(decimal) must be supported");
        let out = finalize(&[AggFunc::Mean], &p).expect("finalize");
        assert_eq!(out[0].data_type(), &DataType::Float64);
        let got = out[0].as_primitive::<Float64Type>().value(0);
        assert!((got - 2.5).abs() < 1e-9, "got {got}");

        // The keyless global path widens too.
        let dec2 = Decimal128Array::from(vec![150i128, 250, 350])
            .with_precision_and_scale(10, 2)
            .unwrap();
        let v2: ArrayRef = Arc::new(dec2);
        let pg = partial(&[], &[AggCall::new(AggFunc::Mean, Some(v2))], 3).expect("global");
        let og = finalize(&[AggFunc::Mean], &pg).expect("finalize");
        assert!((og[0].as_primitive::<Float64Type>().value(0) - 2.5).abs() < 1e-9);
    }

    /// `AVG(decimal)` is the exact sum divided once, so it is the correctly rounded quotient.
    /// TPC-DS q44 at sf10 ranks items by it: dividing by the scale and then the count gave
    /// `-759.5600000000001` for three `-759.56`s, which broke a tie DuckDB keeps.
    #[test]
    fn mean_over_decimal128_is_the_correctly_rounded_quotient() {
        use arrow::array::Decimal128Array;
        let mean = |raw: Vec<i128>| {
            let n = raw.len();
            let dec = Decimal128Array::from(raw)
                .with_precision_and_scale(7, 2)
                .unwrap();
            let calls = [AggCall::new(AggFunc::Mean, Some(Arc::new(dec) as ArrayRef))];
            let p = partial(&[], &calls, n).expect("partial");
            let out = finalize(&[AggFunc::Mean], &p).expect("finalize");
            out[0].as_primitive::<Float64Type>().value(0)
        };
        assert_eq!(mean(vec![-75_956; 3]).to_bits(), (-759.56f64).to_bits());
        // Eleven -759.65s and a -759.66: the sum is -9115.81 over twelve rows.
        let mut twelve = vec![-75_965i128; 11];
        twelve.push(-75_966);
        assert_eq!(mean(twelve).to_bits(), (-911_581f64 / 1_200f64).to_bits());
    }

    /// `SUM(decimal(7, 2))` is `decimal(38, 2)` on every path that builds its state — the
    /// per-call kernel (one aggregate), the fused one (several), and the keyless one — and a
    /// sum split across partials and combined is the single-node sum, value **and** type.
    #[test]
    fn decimal_sum_is_decimal_38_and_merges() {
        use arrow::array::Decimal128Array;
        use arrow::datatypes::Decimal128Type;
        let dec = |v: Vec<Option<i128>>| -> ArrayRef {
            Arc::new(
                Decimal128Array::from(v)
                    .with_precision_and_scale(7, 2)
                    .unwrap(),
            )
        };
        // 3 x 99999.99 + 1.10 = 300001.07: eight digits, past the input's seven.
        let rows = vec![
            Some(9_999_999i128),
            Some(9_999_999),
            None,
            Some(9_999_999),
            Some(110),
            Some(-5),
        ];
        let keys = vec![1i64, 1, 2, 1, 1, 2];
        let want_type = DataType::Decimal128(38, 2);
        let run = |ks: &[i64], vs: Vec<Option<i128>>, fused: bool| {
            let n = ks.len();
            let k: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(ks.to_vec()))];
            let v = dec(vs);
            let mut calls = vec![AggCall::new(AggFunc::Sum, Some(Arc::clone(&v)))];
            if fused {
                calls.push(AggCall::new(AggFunc::Sum, Some(Arc::clone(&v))));
                calls.push(AggCall::new(AggFunc::Count, Some(v)));
            }
            partial(&k, &calls, n).unwrap()
        };
        for fused in [false, true] {
            let funcs: Vec<AggFunc> = if fused {
                vec![AggFunc::Sum, AggFunc::Sum, AggFunc::Count]
            } else {
                vec![AggFunc::Sum]
            };
            let whole = run(&keys, rows.clone(), fused);
            assert_eq!(whole.states[0][0].data_type(), &want_type, "fused={fused}");
            let single = finalize(&funcs, &whole).unwrap();
            assert_eq!(single[0].data_type(), &want_type, "fused={fused}");
            let s = single[0].as_primitive::<Decimal128Type>();
            assert_eq!((s.value(0), s.value(1)), (30_000_107, -5), "fused={fused}");

            // The mergeable invariant: any split, combined, finalizes to the same column.
            let parts = vec![
                run(&keys[..2], rows[..2].to_vec(), fused),
                run(&keys[2..], rows[2..].to_vec(), fused),
            ];
            let merged = finalize(&funcs, &combine(&parts, &funcs).unwrap()).unwrap();
            assert_eq!(merged[0].as_ref(), single[0].as_ref(), "fused={fused}");
        }
        let global = partial(&[], &[AggCall::new(AggFunc::Sum, Some(dec(rows)))], 6).unwrap();
        let g = finalize(&[AggFunc::Sum], &global).unwrap();
        assert_eq!(g[0].data_type(), &want_type);
        assert_eq!(g[0].as_primitive::<Decimal128Type>().value(0), 30_000_102);
    }

    #[test]
    fn global_mean_over_int64_does_not_overflow() {
        // The keyless fast path (`global_partial`) must widen too.
        let values: ArrayRef = Arc::new(Int64Array::from(vec![i64::MAX, i64::MAX]));
        let calls = [AggCall::new(AggFunc::Mean, Some(values))];
        let p = partial(&[], &calls, 2).expect("global AVG(int64) must not overflow");
        let out = finalize(&[AggFunc::Mean], &p).expect("finalize");
        let got = out[0].as_primitive::<Float64Type>().value(0);
        assert!((got - i64::MAX as f64).abs() < 1.0, "got {got}");
    }

    fn i64s(v: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(v.to_vec()))
    }
    fn strs(v: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(v.to_vec()))
    }

    /// The native-value fast paths (single string, multi-column) must assign exactly the
    /// same groups — same partition of rows, same group count — as the row-encoder
    /// fallback. Verified by comparing the group *partition* each path induces (the
    /// group ids are dense but their numbering may differ, so compare the equivalence
    /// relation: two rows share a group under one iff they do under the other).
    fn same_partition(a: &[u32], b: &[u32]) {
        assert_eq!(a.len(), b.len(), "row count");
        for i in 0..a.len() {
            for j in 0..a.len() {
                assert_eq!(
                    a[i] == a[j],
                    b[i] == b[j],
                    "rows {i},{j} disagree on co-grouping"
                );
            }
        }
    }

    fn via_row_encoder(keys: &[ArrayRef], n: usize) -> (Vec<u32>, usize) {
        let fields: Vec<SortField> = keys
            .iter()
            .map(|a| SortField::new(a.data_type().clone()))
            .collect();
        let conv = RowConverter::new(fields).unwrap();
        let rows = conv.convert_columns(keys).unwrap();
        let state = ahash::RandomState::with_seeds(0x9E37, 0x79B9, 0x7F4A, 0x7C15);
        let mut table: HashTable<u32> = HashTable::with_capacity(n.max(1));
        let mut reps: Vec<u32> = Vec::new();
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let row_i = rows.row(i);
            let h = state.hash_one(row_i);
            let gid = match table.entry(
                h,
                |&g| rows.row(reps[g as usize] as usize) == row_i,
                |&g| state.hash_one(rows.row(reps[g as usize] as usize)),
            ) {
                Entry::Occupied(e) => *e.get(),
                Entry::Vacant(e) => {
                    let g = reps.len() as u32;
                    reps.push(i as u32);
                    e.insert(g);
                    g
                }
            };
            ids.push(gid);
        }
        (ids, reps.len())
    }

    #[test]
    fn string_fast_path_matches_row_encoder() {
        // A single Utf8 key with a null and repeats — the byte fast path must induce the
        // same group partition as the row-encoder oracle (group ids may be renumbered).
        let keys: Vec<ArrayRef> = vec![Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            Some("a"),
            None,
            Some("b"),
            None,
        ])) as ArrayRef];
        let n = keys[0].len();
        let (fast_ids, fast_n, _) = assign_groups(&keys, n).unwrap();
        let (slow_ids, slow_n) = via_row_encoder(&keys, n);
        assert_eq!(fast_n, slow_n, "group count");
        same_partition(&fast_ids, &slow_ids);
    }

    #[test]
    fn int64_multi_fast_path_matches_row_encoder() {
        // Two Int64 key columns with repeats and a repeated composite pair — the
        // multi-column fast path must induce the same group partition (and reps, so the
        // same group-key columns) as the row-encoder oracle.
        let k0 = i64s(&[1, 2, 1, 3, 2, 1]);
        let k1 = i64s(&[7, 8, 7, 9, 8, 8]); // (1,7) repeats; (1,8) is its own group
        let keys = vec![k0, k1];
        let n = keys[0].len();
        let (fast_ids, fast_n, fast_cols) = assign_groups(&keys, n).unwrap();
        let (slow_ids, slow_n) = via_row_encoder(&keys, n);
        assert_eq!(fast_n, slow_n, "group count");
        same_partition(&fast_ids, &slow_ids);
        // The representative key columns carry the first-seen distinct pairs:
        // (1,7), (2,8), (3,9), (1,8) in first-seen order.
        assert_eq!(fast_cols.len(), 2);
        let c0 = fast_cols[0].as_primitive::<Int64Type>();
        let c1 = fast_cols[1].as_primitive::<Int64Type>();
        let pairs: Vec<(i64, i64)> = (0..fast_n).map(|g| (c0.value(g), c1.value(g))).collect();
        assert_eq!(pairs, vec![(1, 7), (2, 8), (3, 9), (1, 8)]);
    }

    #[test]
    fn multi_raw_mixed_fast_path_matches_row_encoder() {
        // Mixed Int64 + Utf8 composite key (the `GROUP BY <id>, <status>` shape) with
        // repeats — the raw mixed multi-key path must induce the same group partition and
        // first-seen representative columns as the row-encoder oracle.
        let k0 = i64s(&[1, 2, 1, 3, 2, 1]);
        let k1: ArrayRef = Arc::new(StringArray::from(vec!["x", "y", "x", "y", "y", "z"]));
        let keys = vec![k0, k1]; // (1,x) repeats; (1,z) is its own group; (2,y) repeats
        let n = keys[0].len();
        let (fast_ids, fast_n, fast_cols) = assign_groups(&keys, n).unwrap();
        let (slow_ids, slow_n) = via_row_encoder(&keys, n);
        assert_eq!(fast_n, slow_n, "group count");
        same_partition(&fast_ids, &slow_ids);
        // First-seen distinct pairs: (1,x), (2,y), (3,y), (1,z).
        let c0 = fast_cols[0].as_primitive::<Int64Type>();
        let c1 = fast_cols[1].as_string::<i32>();
        let pairs: Vec<(i64, &str)> = (0..fast_n).map(|g| (c0.value(g), c1.value(g))).collect();
        assert_eq!(pairs, vec![(1, "x"), (2, "y"), (3, "y"), (1, "z")]);
    }

    const FUNCS: [AggFunc; 5] = [
        AggFunc::Sum,
        AggFunc::CountStar,
        AggFunc::Mean,
        AggFunc::Min,
        AggFunc::Max,
    ];

    /// Build the standard call set (Sum, Count(*), Mean, Min, Max) over `v`.
    fn calls(v: &ArrayRef) -> Vec<AggCall> {
        vec![
            AggCall::new(AggFunc::Sum, Some(v.clone())),
            AggCall::new(AggFunc::CountStar, None),
            AggCall::new(AggFunc::Mean, Some(v.clone())),
            AggCall::new(AggFunc::Min, Some(v.clone())),
            AggCall::new(AggFunc::Max, Some(v.clone())),
        ]
    }

    /// The core distribution-readiness property: splitting the input into chunks,
    /// running `partial` on each, then `combine`+`finalize`, must equal running
    /// the whole input through `group_aggregate` in one shot.
    #[test]
    fn partial_combine_equals_whole() {
        let keys = strs(&["a", "b", "a", "b", "a", "c"]);
        let vals = i64s(&[1, 2, 3, 4, 5, 6]);

        let whole = group_aggregate(std::slice::from_ref(&keys), &calls(&vals), 6).unwrap();

        // Split into two partitions [0..3] and [3..6] and go through the
        // distributed path (partial per partition → combine → finalize).
        let (k1, v1) = (keys.slice(0, 3), vals.slice(0, 3));
        let (k2, v2) = (keys.slice(3, 3), vals.slice(3, 3));
        let p1 = partial(std::slice::from_ref(&k1), &calls(&v1), 3).unwrap();
        let p2 = partial(std::slice::from_ref(&k2), &calls(&v2), 3).unwrap();

        let merged = combine(&[p1, p2], &FUNCS).unwrap();
        let dist_cols = finalize(&FUNCS, &merged).unwrap();

        // Compare as group->values maps (output order may differ between paths).
        let whole_map = to_map(&whole.group_columns[0], &whole.agg_columns);
        let dist_map = to_map(&merged.group_columns[0], &dist_cols);
        assert_eq!(whole_map, dist_map);
    }

    /// [`combine_partitioned`] must produce the same relation as [`combine`], as the union of
    /// its partitions — that equivalence is the whole licence for emitting them as separate
    /// morsels instead of concatenating them.
    ///
    /// Two things it has to get right, and both are wrong answers rather than slow ones: the
    /// partitions must be **key-disjoint** (a group split across two of them would finalize
    /// twice and the query would return it twice), and every partial row must land in exactly
    /// one (a dropped row is a missing group). The input is deliberately many small partials
    /// over few distinct keys, so most groups genuinely span several partials, and the radix
    /// threshold is forced to `0` so the partitioned path runs on a test-sized input.
    #[test]
    fn combine_partitioned_is_combine_split_by_key() {
        let n = 4_000usize;
        let keys: ArrayRef = Arc::new(StringArray::from(
            (0..n).map(|i| format!("k{}", i % 97)).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n as i64).map(|i| i % 13).collect::<Vec<_>>(),
        ));

        let chunk = 250;
        let partials: Vec<Partial> = (0..n / chunk)
            .map(|c| {
                let (k, v) = (keys.slice(c * chunk, chunk), vals.slice(c * chunk, chunk));
                partial(std::slice::from_ref(&k), &calls(&v), chunk).unwrap()
            })
            .collect();

        let merged = combine(&partials, &FUNCS).unwrap();
        let want = to_map(
            &merged.group_columns[0],
            &finalize(&FUNCS, &merged).unwrap(),
        );

        let parts = combine_partitioned(&partials, &FUNCS, 1).unwrap();
        assert!(parts.len() > 1, "the partitioned path did not engage");
        let mut got = std::collections::BTreeMap::new();
        for p in &parts {
            for (k, row) in to_map(&p.group_columns[0], &finalize(&FUNCS, p).unwrap()) {
                assert!(
                    got.insert(k.clone(), row).is_none(),
                    "group {k} appeared in two partitions — they are not key-disjoint"
                );
            }
        }
        assert_eq!(got, want);
    }

    /// `concat_disjoint` is the shortcut `combine` cannot take, so it must agree with
    /// `combine` on exactly the input it is licensed for: partials produced by *partitioning*
    /// one relation, where no key can appear in two of them. This composes the two — split by
    /// key with `combine_partitioned`, then glue with `concat_disjoint` — and asserts the
    /// result is the relation `combine` returns. That composition is what
    /// `dist::partial_aggregate` and the partitioned single-node aggregate both run.
    #[test]
    fn concat_disjoint_equals_combine_on_key_disjoint_partials() {
        let n = 4_000usize;
        let keys: ArrayRef = Arc::new(StringArray::from(
            (0..n).map(|i| format!("k{}", i % 97)).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n as i64).map(|i| i % 13).collect::<Vec<_>>(),
        ));
        let chunk = 250;
        let partials: Vec<Partial> = (0..n / chunk)
            .map(|c| {
                let (k, v) = (keys.slice(c * chunk, chunk), vals.slice(c * chunk, chunk));
                partial(std::slice::from_ref(&k), &calls(&v), chunk).unwrap()
            })
            .collect();

        let merged = combine(&partials, &FUNCS).unwrap();
        let want = to_map(
            &merged.group_columns[0],
            &finalize(&FUNCS, &merged).unwrap(),
        );

        let disjoint = combine_partitioned(&partials, &FUNCS, 1).unwrap();
        assert!(disjoint.len() > 1, "the partitioned path did not engage");
        let glued = concat_disjoint(&disjoint).unwrap();
        let got = to_map(&glued.group_columns[0], &finalize(&FUNCS, &glued).unwrap());
        assert_eq!(got, want);
    }

    /// A single partial is returned unchanged — the identity `combine([p]) ≡ p` that lets the
    /// caller take this path without a special case for an unpartitioned input.
    #[test]
    fn concat_disjoint_of_one_partial_is_that_partial() {
        let keys: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "a"]));
        let vals: ArrayRef = Arc::new(Int64Array::from(vec![1i64, 2, 3]));
        let p = partial(std::slice::from_ref(&keys), &calls(&vals), 3).unwrap();
        let glued = concat_disjoint(std::slice::from_ref(&p)).unwrap();
        assert_eq!(
            to_map(&glued.group_columns[0], &finalize(&FUNCS, &glued).unwrap()),
            to_map(&p.group_columns[0], &finalize(&FUNCS, &p).unwrap()),
        );
    }

    /// The regroup's width is a *performance* input, so the property that matters is that no
    /// width changes the relation. An unmeasured caller (`0`) and a measured one must agree
    /// with each other and with the serial merge.
    #[test]
    fn combine_is_the_same_relation_at_every_width() {
        let n = 4_000usize;
        let keys: ArrayRef = Arc::new(StringArray::from(
            (0..n).map(|i| format!("k{}", i % 97)).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n as i64).map(|i| i % 13).collect::<Vec<_>>(),
        ));
        let chunk = 250;
        let partials: Vec<Partial> = (0..n / chunk)
            .map(|c| {
                let (k, v) = (keys.slice(c * chunk, chunk), vals.slice(c * chunk, chunk));
                partial(std::slice::from_ref(&k), &calls(&v), chunk).unwrap()
            })
            .collect();

        let serial = combine_with(&partials, &FUNCS, usize::MAX).unwrap();
        let want = to_map(
            &serial.group_columns[0],
            &finalize(&FUNCS, &serial).unwrap(),
        );
        // 0 = "not measured" (one per core), then estimates spanning every clamp of the width
        // rule: below the divisor, around it, and far past the ceiling.
        for groups in [0usize, 1, 97, 32_768, 1_000_000, 100_000_000] {
            let got = combine_sized(&partials, &FUNCS, 1, groups).unwrap();
            assert_eq!(
                to_map(&got.group_columns[0], &finalize(&FUNCS, &got).unwrap()),
                want,
                "estimate {groups} changed the relation"
            );
        }
    }

    #[test]
    fn int_fast_path_groups_with_nulls() {
        // Single Int64 key with duplicates and nulls → the direct-hash fast path.
        let key: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(5),
            None,
            Some(5),
            Some(7),
            None,
            Some(7),
        ]));
        let (ids, ng, cols) = assign_groups(std::slice::from_ref(&key), 6).unwrap();

        // Three groups: 5, null, 7 (first-seen order).
        assert_eq!(ng, 3);
        let g = cols[0].as_any().downcast_ref::<Int64Array>().unwrap();
        // Every row maps back to its own key (null row → the null group's null key).
        let want = [Some(5i64), None, Some(5), Some(7), None, Some(7)];
        for (i, w) in want.iter().enumerate() {
            let gid = ids[i] as usize;
            if g.is_null(gid) {
                assert!(w.is_none());
            } else {
                assert_eq!(Some(g.value(gid)), *w);
            }
        }
        // Rows 0 & 2 share a group; 1 & 4 (null) share; 3 & 5 share.
        assert_eq!(ids[0], ids[2]);
        assert_eq!(ids[1], ids[4]);
        assert_eq!(ids[3], ids[5]);
    }

    /// Sum each group via the parallel radix `combine` (partials → combine with a tiny
    /// threshold that forces the radix path) and via the single-node serial oracle, and
    /// assert the per-group sums are identical. This exercises grouping *and* the
    /// parallel per-partition merge — the whole `combine_radix` path.
    fn assert_radix_combine_sum_matches(keys: &[ArrayRef], values: &ArrayRef, n: usize) {
        use std::collections::BTreeMap;
        let key_rendered = |cols: &[ArrayRef], r: usize| -> String {
            cols.iter()
                .map(|c| {
                    if c.is_null(r) {
                        "∅".to_string()
                    } else if let Some(a) = c.as_any().downcast_ref::<Int64Array>() {
                        a.value(r).to_string()
                    } else {
                        c.as_any()
                            .downcast_ref::<StringArray>()
                            .unwrap()
                            .value(r)
                            .to_string()
                    }
                })
                .collect::<Vec<_>>()
                .join("|")
        };
        let sum_map = |gc: &[ArrayRef], ac: &[ArrayRef]| -> BTreeMap<String, i64> {
            let s = ac[0].as_any().downcast_ref::<Int64Array>().unwrap();
            (0..s.len())
                .map(|r| (key_rendered(gc, r), s.value(r)))
                .collect()
        };

        // Serial oracle: one whole-input group_aggregate.
        let call = AggCall::with_key(AggFunc::Sum, Some(values.clone()), None);
        let oracle = group_aggregate(keys, std::slice::from_ref(&call), n).unwrap();
        let oracle_map = sum_map(&oracle.group_columns, &oracle.agg_columns);

        // Parallel path: split into chunks, partial each, then combine (threshold 1 →
        // radix). Mirrors how the executor combines per-morsel partials.
        let chunks = 11usize;
        let step = n.div_ceil(chunks);
        let partials: Vec<Partial> = (0..n)
            .step_by(step)
            .map(|off| {
                let len = step.min(n - off);
                let ck: Vec<ArrayRef> = keys.iter().map(|k| k.slice(off, len)).collect();
                let cv = values.slice(off, len);
                let call = AggCall::with_key(AggFunc::Sum, Some(cv), None);
                partial(&ck, std::slice::from_ref(&call), len).unwrap()
            })
            .collect();
        let merged = combine_with(&partials, &[AggFunc::Sum], 1).unwrap();
        let agg = finalize(&[AggFunc::Sum], &merged).unwrap();
        let radix_map = sum_map(&merged.group_columns, &agg);

        assert_eq!(
            radix_map, oracle_map,
            "radix combine sums must match the oracle"
        );
    }

    /// The mergeable invariant for integer `SUM`: `combine(partial(p_k))` equals the
    /// single-node answer for **every** split, even when the running total inside a partial
    /// does not fit an `i64`, and even when a partial's *own* total does not.
    ///
    /// Before the wide retry this held for almost no split: `[M,-M][M,-M]` returned 0 while
    /// every other arrangement raised. Before the 128-bit partial state (`agg::int_sum`),
    /// `step == 2` still raised: it puts both positives in one partial, whose own true sum is
    /// 2^63, and an `i64` state had nothing to hold it in. Both made the operator's answer
    /// depend on a scheduling decision.
    #[test]
    fn a_partitioned_int_sum_that_overflows_partway_still_merges_to_the_true_total() {
        const M: i64 = 1 << 62;
        let values: ArrayRef = Arc::new(Int64Array::from(vec![M, M, -M, -M, 5, -5]));
        let keys: Vec<ArrayRef> = vec![Arc::new(Int64Array::from(vec![0i64; 6]))];
        let n = 6usize;

        let call = AggCall::with_key(AggFunc::Sum, Some(values.clone()), None);
        let oracle = group_aggregate(&keys, std::slice::from_ref(&call), n).unwrap();
        let oracle_sum = oracle.agg_columns[0]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        assert_eq!(oracle_sum, 0, "single-node oracle");

        let split = |step: usize| -> Result<i64, RuntimeError> {
            let partials = (0..n)
                .step_by(step)
                .map(|off| {
                    let len = step.min(n - off);
                    let ck: Vec<ArrayRef> = keys.iter().map(|k| k.slice(off, len)).collect();
                    let call = AggCall::with_key(AggFunc::Sum, Some(values.slice(off, len)), None);
                    partial(&ck, std::slice::from_ref(&call), len)
                })
                .collect::<Result<Vec<Partial>, _>>()?;
            let merged = combine_with(&partials, &[AggFunc::Sum], 1)?;
            let agg = finalize(&[AggFunc::Sum], &merged)?;
            Ok(agg[0]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0))
        };

        // Some partials' running totals overflow; at `step == 2` the first partial's own true
        // total (`[M, M]` = 2^63) does. None of that is visible in the answer.
        for step in [1usize, 2, 3, 4, 5, 6] {
            let got =
                split(step).unwrap_or_else(|e| panic!("chunks of {step} should merge, got {e:?}"));
            assert_eq!(got, oracle_sum, "split into chunks of {step}");
        }
    }

    #[test]
    fn radix_combine_matches_serial_on_high_cardinality() {
        // 250k rows over 5000 distinct int keys — crosses the radix threshold.
        let n = 250_000usize;
        let key: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 5000) as i64).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 7) as i64).collect::<Vec<_>>(),
        ));
        assert_radix_combine_sum_matches(std::slice::from_ref(&key), &vals, n);
    }

    #[test]
    fn radix_combine_handles_null_keys_like_serial() {
        // Nulls scattered across the input must all merge into the one null group.
        let n = 200_001usize;
        let key: ArrayRef = Arc::new(Int64Array::from(
            (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        None
                    } else {
                        Some((i % 9000) as i64)
                    }
                })
                .collect::<Vec<Option<i64>>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 5 + 1) as i64).collect::<Vec<_>>(),
        ));
        assert_radix_combine_sum_matches(std::slice::from_ref(&key), &vals, n);
    }

    #[test]
    fn radix_combine_matches_serial_on_multikey() {
        // Two-column key forces the general RowConverter bucketing path.
        let n = 250_000usize;
        let a: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 500) as i64).collect::<Vec<_>>(),
        ));
        let b: ArrayRef = Arc::new(StringArray::from(
            (0..n).map(|i| format!("g{}", i % 400)).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 9) as i64).collect::<Vec<_>>(),
        ));
        assert_radix_combine_sum_matches(&[a, b], &vals, n);
    }

    #[test]
    fn radix_combine_matches_serial_on_nullable_multikey() {
        // NULLs in both a string and an Int64 key column: the tagged mixed fold must bucket
        // every NULL of a column together, and apart from the empty string and from zero.
        let n = 250_000usize;
        let a: ArrayRef = Arc::new(StringArray::from(
            (0..n)
                .map(|i| match i % 13 {
                    0 => None,
                    1 => Some(String::new()),
                    _ => Some(format!("g{}", i % 300)),
                })
                .collect::<Vec<_>>(),
        ));
        let b: ArrayRef = Arc::new(Int64Array::from(
            (0..n)
                .map(|i| {
                    if i % 11 == 0 {
                        None
                    } else {
                        Some((i % 7) as i64)
                    }
                })
                .collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 9) as i64).collect::<Vec<_>>(),
        ));
        assert_radix_combine_sum_matches(&[a, b], &vals, n);
    }

    #[test]
    fn radix_combine_matches_serial_when_only_the_last_rows_hold_nulls() {
        // Early partials are null-free and later ones are not: the relation-wide gate must
        // still hash one key identically in both, or the same group lands in two buckets.
        let n = 250_000usize;
        let a: ArrayRef = Arc::new(StringArray::from(
            (0..n)
                .map(|i| {
                    if i + 500 > n && i % 2 == 0 {
                        None
                    } else {
                        Some(format!("g{}", i % 300))
                    }
                })
                .collect::<Vec<_>>(),
        ));
        let b: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 7) as i64).collect::<Vec<_>>(),
        ));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n).map(|i| (i % 9) as i64).collect::<Vec<_>>(),
        ));
        assert_radix_combine_sum_matches(&[a, b], &vals, n);
    }

    /// `bool_and`/`bool_or` must satisfy the same partial→combine→finalize ==
    /// whole-input invariant (AND/OR associate and commute), including null skip.
    #[test]
    fn bool_aggregates_combine_across_partitions() {
        use arrow::array::BooleanArray;
        let keys = strs(&["a", "a", "b", "b", "a", "b"]);
        // group a: T, T, (null) → and=T, or=T; group b: F, T, T → and=F, or=T
        let bools: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(true),
            Some(false),
            Some(true),
            None,
            Some(true),
        ]));
        let funcs = [AggFunc::BoolAnd, AggFunc::BoolOr];
        let mk = |v: &ArrayRef| {
            vec![
                AggCall::new(AggFunc::BoolAnd, Some(v.clone())),
                AggCall::new(AggFunc::BoolOr, Some(v.clone())),
            ]
        };
        let whole = group_aggregate(std::slice::from_ref(&keys), &mk(&bools), 6).unwrap();
        let p1 = partial(
            std::slice::from_ref(&keys.slice(0, 3)),
            &mk(&bools.slice(0, 3)),
            3,
        )
        .unwrap();
        let p2 = partial(
            std::slice::from_ref(&keys.slice(3, 3)),
            &mk(&bools.slice(3, 3)),
            3,
        )
        .unwrap();
        let merged = combine(&[p1, p2], &funcs).unwrap();
        let dist = finalize(&funcs, &merged).unwrap();

        let want = whole.agg_columns[0]
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .clone();
        let got = dist[0]
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap()
            .clone();
        // Compare per group (output order may differ) via the group->bool map.
        let wmap = bool_map(&whole.group_columns[0], &want);
        let gmap = bool_map(&merged.group_columns[0], &got);
        assert_eq!(wmap, gmap);
    }

    fn bool_map(
        keys: &ArrayRef,
        vals: &arrow::array::BooleanArray,
    ) -> std::collections::BTreeMap<String, Option<bool>> {
        let k = keys.as_any().downcast_ref::<StringArray>().unwrap();
        (0..k.len())
            .map(|i| {
                (
                    k.value(i).to_string(),
                    if vals.is_valid(i) {
                        Some(vals.value(i))
                    } else {
                        None
                    },
                )
            })
            .collect()
    }

    /// `approx_count_distinct` must merge across partitions (HLLs union) and land
    /// within HLL error of the exact distinct count — the bounded-memory, skew-safe
    /// distinct path.
    #[test]
    fn approx_count_distinct_combines_within_error() {
        // 3000 rows, all key "a", with 1500 distinct values → split across 3 chunks.
        let n = 3000usize;
        let keys: ArrayRef = Arc::new(StringArray::from(vec!["a"; n]));
        let vals: ArrayRef = Arc::new(Int64Array::from(
            (0..n as i64).map(|i| i % 1500).collect::<Vec<_>>(),
        ));
        let funcs = [AggFunc::ApproxCountDistinct];
        let call = |v: &ArrayRef| vec![AggCall::new(AggFunc::ApproxCountDistinct, Some(v.clone()))];

        let chunk = n / 3;
        let mut partials = Vec::new();
        for c in 0..3 {
            let (k, v) = (keys.slice(c * chunk, chunk), vals.slice(c * chunk, chunk));
            partials.push(partial(std::slice::from_ref(&k), &call(&v), chunk).unwrap());
        }
        let merged = combine(&partials, &funcs).unwrap();
        let out = finalize(&funcs, &merged).unwrap();
        let est = out[0]
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0);
        // Exact distinct is 1500; HLL is within a few percent.
        let err = (est - 1500).abs() as f64 / 1500.0;
        assert!(
            err < 0.05,
            "approx distinct {est} too far from 1500 (err {err})"
        );
    }

    /// `approx_quantile` (DDSketch) must be *bit-identical* across merge topologies:
    /// the whole-input sketch equals the partial→combine of any chunking, because
    /// DDSketch buckets merge by summing counts (order-independent). This is the
    /// single-node==distributed invariant for the approximate quantile path.
    #[test]
    fn approx_quantile_is_merge_order_independent() {
        let n = 4000usize;
        let keys: ArrayRef = Arc::new(StringArray::from(vec!["a"; n]));
        let vals: ArrayRef = Arc::new(Float64Array::from(
            (0..n).map(|i| (i % 200) as f64).collect::<Vec<_>>(),
        ));
        let funcs = [AggFunc::ApproxQuantile(Fraction::new(0.9))];
        let call = |v: &ArrayRef| {
            vec![AggCall::new(
                AggFunc::ApproxQuantile(Fraction::new(0.9)),
                Some(v.clone()),
            )]
        };
        // Whole-input (one partial).
        let whole = group_aggregate(std::slice::from_ref(&keys), &call(&vals), n).unwrap();
        let whole_v = whole.agg_columns[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0);
        // Split into 5 uneven chunks → partial each → combine → finalize.
        let bounds = [0usize, 137, 900, 2001, 3499, n];
        let partials: Vec<_> = bounds
            .windows(2)
            .map(|w| {
                let (k, v) = (keys.slice(w[0], w[1] - w[0]), vals.slice(w[0], w[1] - w[0]));
                partial(std::slice::from_ref(&k), &call(&v), w[1] - w[0]).unwrap()
            })
            .collect();
        let merged = combine(&partials, &funcs).unwrap();
        let dist_v = finalize(&funcs, &merged).unwrap()[0]
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .value(0);
        assert_eq!(
            whole_v.to_bits(),
            dist_v.to_bits(),
            "approx_quantile not bit-identical across merge topology: {whole_v} vs {dist_v}"
        );
    }

    /// Global aggregation (no group keys) must also merge correctly across
    /// partitions — the path where partial rows are counted from state columns.
    #[test]
    fn global_aggregate_combines_across_partitions() {
        let vals = i64s(&[1, 2, 3, 4, 5, 6]);
        let funcs = [AggFunc::Sum, AggFunc::CountStar, AggFunc::Mean];
        let mk = |v: &ArrayRef| {
            vec![
                AggCall::new(AggFunc::Sum, Some(v.clone())),
                AggCall::new(AggFunc::CountStar, None),
                AggCall::new(AggFunc::Mean, Some(v.clone())),
            ]
        };
        let p1 = partial(&[], &mk(&vals.slice(0, 3)), 3).unwrap();
        let p2 = partial(&[], &mk(&vals.slice(3, 3)), 3).unwrap();
        let merged = combine(&[p1, p2], &funcs).unwrap();
        let cols = finalize(&funcs, &merged).unwrap();
        // sum=21, count=6, mean=3.5 — one output row.
        assert_eq!(
            cols[0]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            21
        );
        assert_eq!(
            cols[1]
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .value(0),
            6
        );
        assert_eq!(
            cols[2]
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap()
                .value(0),
            3.5
        );
    }

    fn to_map(
        keys: &ArrayRef,
        aggs: &[ArrayRef],
    ) -> std::collections::BTreeMap<String, Vec<String>> {
        let keys = keys.as_any().downcast_ref::<StringArray>().unwrap();
        let mut m = std::collections::BTreeMap::new();
        for i in 0..keys.len() {
            let row: Vec<String> = aggs.iter().map(|a| scalar_str(a, i)).collect();
            m.insert(keys.value(i).to_string(), row);
        }
        m
    }

    fn scalar_str(a: &ArrayRef, i: usize) -> String {
        if let Some(x) = a.as_any().downcast_ref::<Int64Array>() {
            return x.value(i).to_string();
        }
        if let Some(x) = a.as_any().downcast_ref::<Float64Array>() {
            return format!("{:.6}", x.value(i));
        }
        "?".to_string()
    }

    fn count_map(keys: &ArrayRef, counts: &ArrayRef) -> std::collections::BTreeMap<String, i64> {
        let keys = keys.as_any().downcast_ref::<StringArray>().unwrap();
        let counts = counts.as_any().downcast_ref::<Int64Array>().unwrap();
        let mut m = std::collections::BTreeMap::new();
        for i in 0..keys.len() {
            m.insert(keys.value(i).to_string(), counts.value(i));
        }
        m
    }

    fn cd_calls(v: &ArrayRef) -> Vec<AggCall> {
        vec![AggCall::new(AggFunc::CountDistinct, Some(v.clone()))]
    }

    #[test]
    fn count_distinct_exact_and_mergeable() {
        // groups a,b,a,b,a,c with values 1,2,1,4,5,6
        // distinct: a->{1,5}=2, b->{2,4}=2, c->{6}=1
        let keys = strs(&["a", "b", "a", "b", "a", "c"]);
        let vals = i64s(&[1, 2, 1, 4, 5, 6]);

        let whole = group_aggregate(std::slice::from_ref(&keys), &cd_calls(&vals), 6).unwrap();
        let m = count_map(&whole.group_columns[0], &whole.agg_columns[0]);
        assert_eq!(m["a"], 2);
        assert_eq!(m["b"], 2);
        assert_eq!(m["c"], 1);

        // Distributed path: split into two partitions and merge.
        let (k1, v1) = (keys.slice(0, 3), vals.slice(0, 3));
        let (k2, v2) = (keys.slice(3, 3), vals.slice(3, 3));
        let p1 = partial(std::slice::from_ref(&k1), &cd_calls(&v1), 3).unwrap();
        let p2 = partial(std::slice::from_ref(&k2), &cd_calls(&v2), 3).unwrap();
        let merged = combine(&[p1, p2], &[AggFunc::CountDistinct]).unwrap();
        let cols = finalize(&[AggFunc::CountDistinct], &merged).unwrap();
        let dm = count_map(&merged.group_columns[0], &cols[0]);
        assert_eq!(dm["a"], 2);
        assert_eq!(dm["b"], 2);
        assert_eq!(dm["c"], 1);
    }

    #[test]
    fn count_distinct_excludes_nulls() {
        let keys = strs(&["a", "a", "a", "b"]);
        let vals: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(1), None]));
        let whole = group_aggregate(std::slice::from_ref(&keys), &cd_calls(&vals), 4).unwrap();
        let m = count_map(&whole.group_columns[0], &whole.agg_columns[0]);
        assert_eq!(m["a"], 1); // distinct non-null {1}
        assert_eq!(m["b"], 0); // all null → 0
    }

    /// The radix-parallel `combine` must equal the serial one — including float key
    /// identity on a COMPOSITE key.
    ///
    /// Regression: `hash_keys` stated the float-canonicalization policy per encoder, and
    /// its `RowConverter` fallback omitted it. Arrow's row format is deliberately
    /// non-canonical for floats, so a group whose representative is `-0.0` in one partial
    /// and `0.0` in another — legal, since `assign_groups` takes reps from the original
    /// column — hashed into different radix buckets. Buckets merge by plain `concat` on
    /// the "key-disjoint" assumption, so the two halves were never reconciled and the
    /// query returned two groups where the oracle returns one. Only the fallback was
    /// affected (a composite key mixing a float with a non-`is_hashable_mixed` type, here
    /// `Date32`), and only above `RADIX_PARALLEL_THRESHOLD` — which is why `combine_with`
    /// is called directly with a threshold of 1 rather than building a 200k-row fixture.
    #[test]
    fn radix_combine_preserves_float_key_identity_on_a_composite_key() {
        use arrow::array::Date32Array;

        let part_for = |f: f64| {
            let d: ArrayRef = Arc::new(Date32Array::from(vec![19723]));
            let fl: ArrayRef = Arc::new(Float64Array::from(vec![f]));
            let one: ArrayRef = Arc::new(Int64Array::from(vec![1i64]));
            partial(&[d, fl], &[AggCall::new(AggFunc::Sum, Some(one))], 1).unwrap()
        };
        // Same SQL group (-0.0 == 0.0), different representatives across the two partials.
        let parts = [part_for(-0.0), part_for(0.0)];

        let serial = combine_with(&parts, &[AggFunc::Sum], usize::MAX).unwrap();
        let radix = combine_with(&parts, &[AggFunc::Sum], 1).unwrap();
        assert_eq!(
            serial.group_columns[0].len(),
            1,
            "serial combine must fold -0.0 and 0.0 into one group"
        );
        assert_eq!(
            radix.group_columns[0].len(),
            serial.group_columns[0].len(),
            "radix combine must agree with serial on float key identity"
        );
        // And the counts must have merged, not split.
        let sums = finalize(&[AggFunc::Sum], &radix).unwrap();
        assert_eq!(sums[0].as_primitive::<Int64Type>().value(0), 2);
    }

    /// The radix-parallel `combine` must equal the serial one when a composite key column
    /// holds a NULL in *some* partial — including for the rows that are not themselves null.
    ///
    /// Regression, the twin of the float case above and found the same way. `hash_keys`'
    /// multi-column fast paths are gated on `null_count() == 0`, which is a property of the
    /// **column**, not of the row being hashed — and `hash_partial_keys` hashed each partial
    /// separately. So a null-free partial folded its keys raw while a partial holding one null
    /// anywhere in any key column went through arrow's row encoder; the two encodings have
    /// nothing to do with each other, the same key reached two radix buckets, and the buckets
    /// concat on the key-disjoint premise. `("a", 1)` below is present in both partials, is
    /// null in neither, and came out as two groups.
    ///
    /// Measured end to end before the fix: TPC-DS q98's five-column grouping at sf1 returned
    /// **2,581 rows for 2,521 groups**, and its `DISTINCT` spelling the same. Nothing errored.
    #[test]
    fn radix_combine_folds_a_key_present_in_a_null_free_and_a_null_bearing_partial() {
        let part_for = |k: Option<&str>, v: Option<i64>| {
            let s: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), k]));
            let n: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), v]));
            let one: ArrayRef = Arc::new(Int64Array::from(vec![1i64, 1]));
            partial(&[s, n], &[AggCall::new(AggFunc::Sum, Some(one))], 2).unwrap()
        };
        // Both partials hold ("a", 1). The first is null-free; the second carries a null in
        // each key column, which is what flips its encoder.
        let parts = [part_for(Some("b"), Some(2)), part_for(None, None)];

        let serial = combine_with(&parts, &[AggFunc::Sum], usize::MAX).unwrap();
        let radix = combine_with(&parts, &[AggFunc::Sum], 1).unwrap();
        assert_eq!(
            serial.group_columns[0].len(),
            3,
            "serial combine sees ('a',1), ('b',2) and (null,null)"
        );
        assert_eq!(
            radix.group_columns[0].len(),
            serial.group_columns[0].len(),
            "radix combine must not split a key across two encodings"
        );
        // ('a', 1) appears once in each partial, so its merged count is 2 — not two groups of 1.
        let sums = finalize(&[AggFunc::Sum], &radix).unwrap();
        let keys = radix.group_columns[0].as_string::<i32>();
        let nums = radix.group_columns[1].as_primitive::<Int64Type>();
        let totals = sums[0].as_primitive::<Int64Type>();
        let a1 = (0..keys.len())
            .find(|&i| keys.is_valid(i) && keys.value(i) == "a" && nums.value(i) == 1)
            .expect("('a', 1) must be a group");
        assert_eq!(
            totals.value(a1),
            2,
            "('a', 1) must merge across the partials"
        );
    }
}
