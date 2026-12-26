//! Window functions — partition, order, and append one column per function.
//!
//! Rows are partitioned by the partition keys (an empty key list means a single
//! partition over all rows). Within each partition rows are ordered by the order
//! keys. Supported function families:
//!
//! * **Ranking** (`row_number`/`rank`/`dense_rank`) — assigned from the order.
//! * **Aggregates** (`sum`/`avg`/`min`/`max`/`count`) — *whole-partition* when
//!   there is no ORDER BY (one value broadcast to every row), or a *running*
//!   (cumulative) aggregate over the ordered partition when an ORDER BY is
//!   present, with `RANGE` peer semantics (tied rows share the end-of-peer-group
//!   value) — matching SQL's default frame.
//! * **Value** (`first_value`/`last_value`/`lag`/`lead`) — select another row's
//!   value by position within the ordered partition (type-generic via `take`).
//!
//! Each output column is produced in ORIGINAL row order (results are scattered
//! back to the row positions they came from). Partitioning reuses arrow's row
//! format (`RowConverter`) like `agg.rs`, and intra-partition ordering reuses
//! `lexsort_to_indices`; the typed accumulation mirrors `agg.rs`.

// The kernels this module dispatches to. Only `frame` is public: `bc_interp::ops` maps the
// IR's frame vocabulary onto its types. The rest are reachable from anywhere inside the
// `window` package (a child module may read its ancestor's private items) and from nowhere
// else, which is what keeps the dispatch in this file the single entry point.
pub mod frame;

mod agg;
mod coerce;
mod fill;
mod packed_order;
mod parallel;
mod partition_agg;
mod qcut;
mod running_par;
mod series;
mod shift;
mod topk;

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, StringArray, UInt32Array,
};
use arrow::compute::{take, SortOptions};
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use arrow::row::{RowConverter, Rows, SortField};

use crate::error::RuntimeError;

/// Above this row count, independent per-partition work (sorting each partition)
/// is spread across cores. Below it, the single-threaded path avoids pool overhead
/// so small windows stay sub-millisecond.
const PARALLEL_ROW_THRESHOLD: usize = 1 << 15;

/// A window function.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFn {
    RowNumber,
    Rank,
    DenseRank,
    /// `(rank - 1) / (rows - 1)`; `0` for a single-row partition. → Float64.
    PercentRank,
    /// Fraction of partition rows at or before the current row's peer group. → Float64.
    CumeDist,
    /// Distribute the ordered partition into `offset` buckets numbered `1..=offset`,
    /// as evenly as possible (earlier buckets absorb the remainder). → Int64.
    Ntile,
    Sum,
    Avg,
    Min,
    Max,
    Count,
    /// Value of the first row of the partition (in order).
    FirstValue,
    /// Value of the last row of the partition (in order).
    LastValue,
    /// Value `offset` rows before the current row (null if out of range).
    Lag,
    /// Value `offset` rows after the current row (null if out of range).
    Lead,
    /// Value of the `offset`-th row (1-based) of the partition in order; null if the
    /// partition has fewer than `offset` rows (SQL `nth_value`).
    NthValue,
    /// Nearest non-null value at or before the current row of the ordered partition.
    ForwardFill,
    /// Nearest non-null value at or after the current row of the ordered partition.
    BackwardFill,
    /// Sample / population variance and standard deviation over the window
    /// (`var`/`var_pop`/`stddev`/`stddev_pop`). → Float64.
    Var,
    Stddev,
    /// Running product of the non-null values. → Float64.
    Product,
    /// Logical AND / OR of the non-null booleans. → Boolean.
    BoolAnd,
    BoolOr,
    /// Bitwise fold of the non-null Int64 values. → Int64.
    BitAnd,
    BitOr,
    BitXor,
    /// Number of distinct non-null values. → Int64.
    CountDistinct,
    /// Median of the non-null values, interpolated between the two middles for an even
    /// count — the same rule `agg/median.rs` uses, and the same kernel. → Float64.
    Median,
    /// Exponentially weighted moving mean / variance / standard deviation over the
    /// ordered partition, with the smoothing factor carried on [`WindowCall::alpha`].
    /// Each row's value depends on the whole prefix through a recurrence, so these
    /// take no frame. → Float64. See [`crate::window::series`].
    EwmMean,
    EwmVar,
    EwmStd,
    /// Draw a straight line across each interior run of nulls, weighted by ordered
    /// row position (Polars `interpolate`). → Float64.
    Interpolate,
    /// 0-based index of the current run of equal values along the ordered partition,
    /// incrementing at every change. → Int64.
    RleId,
    /// 0-based bin among the partition's own quantiles (pandas `qcut`). Whole-partition;
    /// ignores any ORDER BY. → Int64. See [`crate::window::qcut`].
    Qcut,
}

impl WindowFn {
    pub(crate) fn name(self) -> &'static str {
        match self {
            WindowFn::RowNumber => "row_number",
            WindowFn::Rank => "rank",
            WindowFn::DenseRank => "dense_rank",
            WindowFn::PercentRank => "percent_rank",
            WindowFn::CumeDist => "cume_dist",
            WindowFn::Ntile => "ntile",
            WindowFn::Sum => "sum",
            WindowFn::Avg => "avg",
            WindowFn::Min => "min",
            WindowFn::Max => "max",
            WindowFn::Count => "count",
            WindowFn::FirstValue => "first_value",
            WindowFn::LastValue => "last_value",
            WindowFn::Lag => "lag",
            WindowFn::Lead => "lead",
            WindowFn::NthValue => "nth_value",
            WindowFn::ForwardFill => "forward_fill",
            WindowFn::BackwardFill => "backward_fill",
            WindowFn::Var => "var",
            WindowFn::Stddev => "stddev",
            WindowFn::Product => "product",
            WindowFn::BoolAnd => "bool_and",
            WindowFn::BoolOr => "bool_or",
            WindowFn::BitAnd => "bit_and",
            WindowFn::BitOr => "bit_or",
            WindowFn::BitXor => "bit_xor",
            WindowFn::CountDistinct => "count_distinct",
            WindowFn::Median => "median",
            WindowFn::EwmMean => "ewm_mean",
            WindowFn::EwmVar => "ewm_var",
            WindowFn::EwmStd => "ewm_std",
            WindowFn::Interpolate => "interpolate",
            WindowFn::RleId => "rle_id",
            WindowFn::Qcut => "qcut",
        }
    }

    /// Reducing aggregate functions (one value per partition). Without an ORDER BY or
    /// explicit frame these are whole-partition aggregates — computable as a plain
    /// group-by broadcast (the fast path in [`window_with`]).
    fn is_aggregate(self) -> bool {
        matches!(
            self,
            WindowFn::Sum | WindowFn::Avg | WindowFn::Min | WindowFn::Max | WindowFn::Count
        ) || crate::window::agg::is_extended_aggregate(self)
    }

    /// Positional "value" functions select a row's value by offset rather than
    /// reducing the partition; they preserve the input column's type. The fills select
    /// by *nullness* rather than by offset, but share the same take-based shape.
    fn is_value(self) -> bool {
        matches!(
            self,
            WindowFn::FirstValue
                | WindowFn::LastValue
                | WindowFn::Lag
                | WindowFn::Lead
                | WindowFn::NthValue
                | WindowFn::ForwardFill
                | WindowFn::BackwardFill
        )
    }

    /// The null-carrying functions (`forward_fill`/`backward_fill`).
    pub(crate) fn is_fill(self) -> bool {
        matches!(self, WindowFn::ForwardFill | WindowFn::BackwardFill)
    }

    /// The whole-prefix recurrences in [`crate::window::series`]. They are neither
    /// reducing aggregates nor positional selections: each row's answer is a function of
    /// every earlier row in the order, carried in a running state. That rules out a
    /// frame (there is no subset of rows to aggregate) and rules out peers (an EWM
    /// weight is a function of position, not of ties).
    pub(crate) fn is_series(self) -> bool {
        matches!(
            self,
            WindowFn::EwmMean
                | WindowFn::EwmVar
                | WindowFn::EwmStd
                | WindowFn::Interpolate
                | WindowFn::RleId
        )
    }
}

/// One window function to compute: a function and its (optional) pre-evaluated
/// input. Ranking functions ignore `values`; aggregates and value functions
/// require it. `offset` is the lag/lead distance (ignored by other functions).
pub struct WindowCall {
    pub func: WindowFn,
    pub values: Option<ArrayRef>,
    pub offset: i64,
    /// Explicit `ROWS` frame; `None` is the default `RANGE …` frame. Honored only
    /// by the aggregate functions.
    pub frame: Option<crate::window::frame::Frame>,
    /// EWM smoothing factor in `(0, 1]`; required by `ewm_mean`/`ewm_var`/`ewm_std`
    /// and ignored by every other function.
    pub alpha: Option<f64>,
    /// EWM half-life in the ORDER BY key's own units (microseconds for a temporal key).
    /// Set instead of `alpha` to decay by *elapsed key value* rather than by row position;
    /// only `ewm_mean` accepts it.
    pub half_life: Option<f64>,
    /// `IGNORE NULLS` for `first_value`/`last_value`/`nth_value`: select among the non-null
    /// values of the partition or frame. `false` is SQL's `RESPECT NULLS`. On the EWM
    /// functions it is pandas' `ignore_na`: a null row does not age the decay.
    pub ignore_nulls: bool,
    /// The series functions' remaining options (EWM `adjust`/`min_periods`, `interpolate`'s
    /// `max_gap`/`by_value`) and `qcut`'s probabilities; ignored by every other function.
    pub opts: bc_ir::WindowOpts,
}

/// Compute every window function over the partitioned/ordered input, returning
/// one output column per call, each in ORIGINAL row order.
///
/// `partition_keys` (possibly empty → one partition), `order_keys` as
/// `(array, options)` pairs, `funcs` the calls, and `num_rows` the input length.
pub fn window(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    funcs: &[WindowCall],
    num_rows: usize,
) -> Result<Vec<ArrayRef>, RuntimeError> {
    window_with(
        partition_keys,
        order_keys,
        funcs,
        num_rows,
        PARALLEL_ROW_THRESHOLD,
        None,
    )
}

/// [`window`] with the parallel-row threshold supplied by the caller.
///
/// `parallel_row_threshold` is a performance-only knob: above it the independent
/// per-partition sorts run across cores, below it single-threaded. The output
/// columns are identical regardless of the choice.
/// `rank_limit` is the optimizer's fused `QUALIFY <rank> <= k`. It is threaded all the way down
/// to [`window_serial`] rather than applied here, because the bounded selection it enables
/// ([`topk`]) must run *per bucket* to inherit this function's parallelism — applied at this
/// level it replaced ninety-six cores with one and was measured 2-4x slower.
pub fn window_with(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    funcs: &[WindowCall],
    num_rows: usize,
    parallel_row_threshold: usize,
    rank_limit: Option<usize>,
) -> Result<Vec<ArrayRef>, RuntimeError> {
    // Parallelize across CORES by hash-partitioning rows on the PARTITION BY keys:
    // equal keys co-partition, so every window partition lands wholly inside one
    // bucket and each bucket is an independent window over a disjoint row set. Run the
    // serial kernel per bucket on rayon, then scatter every function's column back to
    // original row order. This spreads the dominant per-partition cost — the ordering
    // sort behind ranking / running-aggregate / value / framed functions — across all
    // cores (the serial kernel left it single-threaded).
    //
    // Parallelized for two shapes: (1) an ORDER BY window (each partition pays a sort
    // that dwarfs the partition + scatter-back plumbing), and (2) a *frameless
    // whole-partition aggregate* (`sum() OVER (PARTITION BY k)`, empty order). The
    // frameless case is a group-by + broadcast, and on a high-cardinality key its single
    // pass over the whole input hits a cache-cold million-entry hash table — bucketing by
    // key across cores makes each bucket's table cache-resident and the assign/broadcast
    // parallel (measured ~340 ms → tens of ms at 6 M rows / 1.5 M groups). Skip below the
    // row threshold and when there is no PARTITION BY (a single global partition can't be
    // split; the serial group-id fast path handles it). A frameless window that mixes a
    // non-aggregate (a value function with no order) also stays serial.
    // Canonicalize float PARTITION BY keys once, here, before any grouping path sees them, so
    // `PARTITION BY f` folds `-0.0`/`0.0` into one partition and all NaNs into one — the same
    // key identity GROUP BY uses (`crate::keys`). The RowConverter-based partition groupers
    // (`assign_partitions`, `ordered_partitions_by_global_sort`, the parallel hash bucketer) do
    // NOT canonicalize on their own, so `distinct(subset)` — which lowers to
    // `row_number() OVER (PARTITION BY subset ...)` — returned two rows for `[-0.0, 0.0]` where
    // DuckDB returns one. Window function *outputs* don't include the key, so folding the key's
    // identity never changes an emitted value. Non-float keys are returned unchanged.
    let canon = crate::keys::canonicalize_float_keys(partition_keys);
    let partition_keys: &[ArrayRef] = canon.as_deref().unwrap_or(partition_keys);

    // Canonicalize float ORDER BY keys the same way, and for the same reason: the
    // RowConverter-based order paths (`ordered_partitions_by_global_sort`, `encode_order_keys`
    // → `rows_equal` → `peer_boundary`) rank raw bits, so without this `-0.0` and `0.0` are not
    // *peers* — `RANK`/`DENSE_RANK` split them and every `RANGE`/`GROUPS` bound moves — and a
    // *negative* NaN ranks below -inf instead of last, all disagreeing with the `GROUP BY`,
    // `=`, and `MIN`/`MAX` the same column feeds. The order key is used only to order/peer/frame,
    // never emitted (value functions reference their own argument), so folding its identity
    // changes no output. Non-float keys are returned unchanged.
    let canon_order = crate::keys::canonicalize_float_order_keys(order_keys);
    let order_keys: &[(ArrayRef, SortOptions)] = canon_order.as_deref().unwrap_or(order_keys);

    match parallel_buckets(
        partition_keys,
        order_keys,
        funcs,
        num_rows,
        parallel_row_threshold,
    ) {
        Some(nbuckets) => crate::window::parallel::window_parallel(
            partition_keys,
            order_keys,
            funcs,
            num_rows,
            nbuckets,
            rank_limit,
        ),
        None => window_serial(partition_keys, order_keys, funcs, num_rows, rank_limit),
    }
}

/// How many hash buckets [`window_with`] spreads this window over, or `None` to run it serially.
fn parallel_buckets(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    funcs: &[WindowCall],
    num_rows: usize,
    parallel_row_threshold: usize,
) -> Option<usize> {
    let nthreads = rayon::current_num_threads();
    let frameless_agg = order_keys.is_empty()
        && funcs
            .iter()
            .all(|c| c.frame.is_none() && c.func.is_aggregate());
    let worth_parallel = !partition_keys.is_empty()
        && (!order_keys.is_empty() || frameless_agg)
        && num_rows >= parallel_row_threshold
        && nthreads > 1;
    worth_parallel.then_some(nthreads)
}

/// The rows a window with a fused `rank <= k` keeps, and each function's value at them.
///
/// [`window_with`] answers the same question for every row, and its caller then masks all but
/// the survivors away. Where `k` rows of each partition survive out of many, that is most of the
/// work: on the H2O `groupby` q8 shape (10M rows, 100,000 partitions, `k = 2`) the parallel path
/// scattered a rank for all 10M rows back into input order so a mask could keep 200,000 of them.
/// This keeps only the survivors of each bucket and orders them by their input row once.
///
/// `rows` is ascending, so a gather by it yields exactly the rows, and the order, that masking
/// [`window_with`]'s output by `rank <= k` does; `columns[f]` holds function `f`'s values at those
/// rows. The bound applies to the first function, as it does for that mask.
pub fn window_with_rank_limit(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    funcs: &[WindowCall],
    num_rows: usize,
    parallel_row_threshold: usize,
    rank_limit: usize,
) -> Result<RankLimited, RuntimeError> {
    // The same key canonicalization `window_with` applies, for the same reasons given there.
    let canon = crate::keys::canonicalize_float_keys(partition_keys);
    let partition_keys: &[ArrayRef] = canon.as_deref().unwrap_or(partition_keys);
    let canon_order = crate::keys::canonicalize_float_order_keys(order_keys);
    let order_keys: &[(ArrayRef, SortOptions)] = canon_order.as_deref().unwrap_or(order_keys);
    match parallel_buckets(
        partition_keys,
        order_keys,
        funcs,
        num_rows,
        parallel_row_threshold,
    ) {
        Some(nbuckets) => crate::window::parallel::window_parallel_rank_limited(
            partition_keys,
            order_keys,
            funcs,
            num_rows,
            nbuckets,
            rank_limit,
        ),
        None => {
            let columns = window_serial(
                partition_keys,
                order_keys,
                funcs,
                num_rows,
                Some(rank_limit),
            )?;
            RankLimited::keep(columns, rank_limit, |i| i)
        }
    }
}

/// The survivors of a rank-limited window: see [`window_with_rank_limit`].
pub struct RankLimited {
    /// Input row of each survivor, ascending.
    pub rows: Vec<u32>,
    /// Each window function's value at `rows`.
    pub columns: Vec<ArrayRef>,
}

impl RankLimited {
    /// Keep the rows of `columns` whose first column is `<= limit`, naming each by `row_of`.
    pub(crate) fn keep(
        columns: Vec<ArrayRef>,
        limit: usize,
        row_of: impl Fn(u32) -> u32,
    ) -> Result<Self, RuntimeError> {
        let Some(rank) = columns.first() else {
            return Ok(Self {
                rows: Vec::new(),
                columns,
            });
        };
        let rank = rank.as_primitive::<Int64Type>();
        let limit = limit as i64;
        let positions: Vec<u32> = (0..rank.len())
            .filter(|&i| rank.is_valid(i) && rank.value(i) <= limit)
            .map(|i| i as u32)
            .collect();
        let idx = UInt32Array::from(positions);
        let kept = columns
            .iter()
            .map(|c| take(c.as_ref(), &idx, None))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            rows: idx.values().iter().map(|&p| row_of(p)).collect(),
            columns: kept,
        })
    }
}

pub(crate) fn window_serial(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    funcs: &[WindowCall],
    num_rows: usize,
    rank_limit: Option<usize>,
) -> Result<Vec<ArrayRef>, RuntimeError> {
    // Bounded top-N: the only function is `row_number` and the optimizer has already folded a
    // `rank <= k` into `rank_limit`, so the answer is the `k` best rows of this bucket's
    // partitions and ordering them to find it is the wrong algorithm. Identical rank column,
    // declines to `None` on any shape it does not cover — see `topk`.
    if let (Some(k), [f]) = (rank_limit, funcs) {
        if f.func == WindowFn::RowNumber && !order_keys.is_empty() {
            if let Some(col) = topk::row_number_top_k(partition_keys, order_keys, num_rows, k)? {
                return Ok(vec![col]);
            }
        }
    }
    // Fast path: PARTITION BY with no ORDER BY and only plain aggregates (no frame, no
    // ranking / value functions) is exactly "group-by the partition keys, aggregate,
    // broadcast back to each row". Assign dense group ids once via the shared native
    // fast paths (`agg::assign_groups`) and reduce + broadcast in linear passes — far
    // cheaper than materializing per-partition index lists and gathering by scattered
    // index, and it parallelizes the grouping. The result is identical (the order within
    // a partition never affects a whole-partition aggregate).
    if order_keys.is_empty()
        && funcs
            .iter()
            .all(|c| c.frame.is_none() && c.func.is_aggregate())
    {
        // With NO partition keys this is `SUM(x) OVER ()` -- one group over every row -- and the
        // group assignment is therefore known without looking at the data: every row is group 0.
        // Saying so skips both O(rows) serial passes the general path spends to rediscover it
        // (an 8M-entry `Vec<usize>` partition list, then a scattered write of a group id per
        // row); `vec![0u32; n]` is a zeroed allocation the kernel hands over a page at a time.
        // The reduce-and-broadcast below is unchanged, and with one group it is exactly the
        // whole-column aggregate this shape asks for.
        let (group_ids, num_groups) = if partition_keys.is_empty() {
            (vec![0u32; num_rows], 1usize)
        } else {
            let (g, n, _) = crate::agg::assign_groups(partition_keys, num_rows)?;
            (g, n)
        };
        return funcs
            .iter()
            .map(|call| {
                crate::window::partition_agg::broadcast_partition_aggregate(
                    call.func,
                    &group_ids,
                    num_groups,
                    call.values.as_ref(),
                )
            })
            .collect();
    }

    // Build the per-partition ordered row-index lists (`ordered`) and — only for the
    // no-ORDER-BY aggregate broadcast below — the unordered partitions.
    //
    // With order keys, a *single* lexsort by `(partition_keys ++ order_keys)` yields the
    // rows grouped by partition (partition keys lead the sort) and ordered within each by
    // the order keys, so splitting the sorted indices into contiguous partition runs gives
    // exactly the same `ordered` structure that grouping-then-sorting-each-partition does —
    // but from one big sort instead of a million tiny per-partition sorts (a
    // near-unique PARTITION BY like `l_orderkey` produces ~1.5 M 4-row partitions, whose
    // per-partition sort + index-list overhead dominated). Peer/tie semantics are unchanged
    // (ties on the order keys are still peers via `order_rows`), so every ranking / running
    // / value function computes an identical per-row result. Without order keys there is
    // nothing to sort, so just group.
    let partitions: Vec<Vec<usize>>;
    let ordered: Vec<Vec<usize>>;
    if order_keys.is_empty() {
        partitions = assign_partitions(partition_keys, num_rows)?;
        ordered = partitions.clone();
    } else {
        ordered = ordered_partitions_by_global_sort(partition_keys, order_keys, num_rows)?;
        partitions = Vec::new(); // unused when order keys are present (see the match below)
    }

    // Encode the order keys once into arrow's row format. Peer/tie checks then cost
    // one byte comparison by row index instead of re-encoding per comparison.
    //
    // Only the functions that actually consult *peers* or a *frame* read this: the rank
    // family (`rank`/`percent_rank`/`cume_dist`), the framed value/aggregate paths, and the
    // running aggregate. `ROW_NUMBER` and `NTILE` are pure positions within `ordered`, and a
    // frameless value function (`LAG`/`LEAD`/`FIRST_VALUE`/…) selects by position too — none
    // of them look at ties. Encoding unconditionally therefore built a full `RowConverter`
    // image of every order key for queries that never touched it; at 6M rows that is a ~54 MB
    // allocation and a full encode pass of pure waste on, e.g., a `LAG` window.
    // A value-based RANGE frame reads the single ORDER BY key's *values*. SQL allows
    // exactly one order key with such a bound, because the bound is arithmetic on the key
    // and there is no arithmetic on a tuple; a key with no distance (a string) declines the
    // frame rather than silently falling back to the peer frame, which would answer a
    // different question with no error.
    // The order key's values are read for a value-based RANGE frame and for a time-decayed
    // EWM — two features asking one question ("what is this key worth as a number"), so one
    // read serves both and they cannot disagree about a temporal key's units.
    let needs_range_order = funcs.iter().any(|c| {
        c.frame.is_some_and(|f| f.is_value_range())
            || c.half_life.is_some()
            || (c.func == WindowFn::Interpolate && c.opts.by_value)
    });
    let range_order = if needs_range_order {
        let [(key, opts)] = order_keys else {
            return Err(RuntimeError::RangeFrameNeedsOneOrderKey {
                got: order_keys.len(),
            });
        };
        match crate::window::frame::RangeOrder::read(key, opts.descending)? {
            Some(o) => Some(o),
            None => {
                return Err(RuntimeError::RangeFrameKeyNotMeasurable {
                    dtype: key.data_type().to_string(),
                })
            }
        }
    } else {
        None
    };

    // A `ROWS` frame bounds by physical position and never consults peers (`frame_ctx` hands
    // it no peer groups), so a window whose every framed call is a `ROWS` frame -- a moving
    // average, a `ROWS UNBOUNDED PRECEDING` running total -- does not need the encoding.
    let needs_peers = !funcs.iter().all(|c| {
        matches!(
            c.func,
            WindowFn::RowNumber | WindowFn::Ntile | WindowFn::Qcut
        ) || c.func.is_series()
            || (c.func.is_value() && c.frame.is_none())
            || c.frame
                .is_some_and(|f| f.unit == crate::window::frame::FrameUnit::Rows)
    });
    let order_rows = if order_keys.is_empty() || !needs_peers {
        None
    } else {
        Some(encode_order_keys(order_keys)?)
    };

    let mut out = Vec::with_capacity(funcs.len());
    for call in funcs {
        out.push(match call.func {
            WindowFn::RowNumber => row_number(&ordered, num_rows),
            WindowFn::Rank => rank(&ordered, order_rows.as_ref(), num_rows, false)?,
            WindowFn::DenseRank => rank(&ordered, order_rows.as_ref(), num_rows, true)?,
            WindowFn::PercentRank => percent_rank(&ordered, order_rows.as_ref(), num_rows)?,
            WindowFn::CumeDist => cume_dist(&ordered, order_rows.as_ref(), num_rows)?,
            WindowFn::Ntile => ntile(&ordered, call.offset, num_rows),
            // The whole-prefix recurrences: one sequential pass per ordered partition,
            // no frame and no peers (see `WindowFn::is_series`).
            f if f.is_series() => series_window(f, &ordered, call, range_order.as_ref(), num_rows)?,
            // Whole-partition quantile binning: `ordered` holds each partition's rows (in
            // order, which the function does not read).
            WindowFn::Qcut => crate::window::qcut::qcut_window(
                &ordered,
                require(call.values.as_ref(), WindowFn::Qcut)?,
                &call.opts.probs,
                call.opts.drop_duplicates,
                num_rows,
            )?,
            // Value functions with no explicit frame select a row's value by
            // position within the *whole* ordered partition
            // (first_value/last_value/lag/lead/nth_value/fills).
            f if f.is_value() && call.frame.is_none() => value_window(
                f,
                &ordered,
                require(call.values.as_ref(), f)?,
                call.offset,
                call.ignore_nulls,
                num_rows,
            )?,
            // first_value/last_value/nth_value over an explicit frame — the frame's
            // first / last / nth row. SQL's default value-function frame is
            // `RANGE UNBOUNDED PRECEDING TO CURRENT ROW`, which makes last_value /
            // nth_value *running* (the current peer's value / null-until-nth-peer)
            // rather than the whole-partition value the frameless path computes.
            f if f.is_value() => crate::window::frame::framed_value(
                f,
                &ordered,
                require(call.values.as_ref(), f)?,
                call.offset,
                call.ignore_nulls,
                call.frame.expect("frame present"),
                order_rows.as_ref(),
                range_order.as_ref(),
                num_rows,
            )?,
            // An explicit ROWS frame aggregates the physical rows in [start, end]
            // of the ordered partition (overrides the default running/whole frame).
            f if call.frame.is_some() => crate::window::frame::framed_aggregate(
                f,
                &ordered,
                require(call.values.as_ref(), f)?,
                call.frame.expect("frame present"),
                order_rows.as_ref(),
                range_order.as_ref(),
                num_rows,
            )?,
            // With an ORDER BY, an aggregate window is a *running* (cumulative)
            // aggregate over the ordered partition; without one it's whole-partition.
            f if order_keys.is_empty() => crate::window::partition_agg::partition_aggregate(
                f,
                &partitions,
                call.values.as_ref(),
                num_rows,
            )?,
            f => running_aggregate(
                f,
                &ordered,
                order_rows.as_ref().expect("order keys present"),
                call.values.as_ref(),
                num_rows,
            )?,
        });
    }
    Ok(out)
}

/// Dispatch the whole-prefix series recurrences to [`crate::window::series`].
///
/// The EWM family needs a smoothing factor, which the Python builder validates into
/// `(0, 1]` before it reaches the IR. A missing or out-of-range one is therefore a
/// directly-constructed-IR case, and it errors rather than defaulting: silently picking
/// an alpha would return a plausible curve for a query that asked for a different one.
fn series_window(
    func: WindowFn,
    ordered: &[Vec<usize>],
    call: &WindowCall,
    range_order: Option<&crate::window::frame::RangeOrder>,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let values = require(call.values.as_ref(), func)?;
    // A half-life decays by the order key's elapsed value, which the caller has already
    // read (`needs_range_order`); an alpha decays by row position and reads nothing.
    if let Some(hl) = call.half_life {
        if func != WindowFn::EwmMean || !(hl.is_finite() && hl > 0.0) {
            return Err(RuntimeError::UnsupportedWindow {
                func: func.name().to_string(),
                dtype: "a positive half-life, which only ewm_mean takes".to_string(),
            });
        }
        let order =
            range_order.ok_or_else(|| RuntimeError::RangeFrameNeedsOneOrderKey { got: 0 })?;
        return crate::window::series::ewm_by_window(ordered, values, hl, order, num_rows);
    }
    match func {
        WindowFn::Interpolate => {
            // `by_value` reads the order key's distances, which the caller loaded because
            // `needs_range_order` asked for them; a missing one is a malformed plan.
            let by = if call.opts.by_value {
                Some(range_order.ok_or(RuntimeError::RangeFrameNeedsOneOrderKey { got: 0 })?)
            } else {
                None
            };
            let gap = crate::window::series::InterpolateGap {
                max_gap: call.opts.max_gap,
                by,
            };
            crate::window::series::interpolate_window(ordered, values, &gap, num_rows)
        }
        WindowFn::RleId => crate::window::series::rle_id_window(ordered, values, num_rows),
        _ => {
            let alpha = call
                .alpha
                .filter(|a| a.is_finite() && *a > 0.0 && *a <= 1.0)
                .ok_or_else(|| RuntimeError::UnsupportedWindow {
                    func: func.name().to_string(),
                    dtype: "a smoothing factor alpha in (0, 1]".to_string(),
                })?;
            let ewm = crate::window::series::Ewm {
                alpha,
                adjust: call.opts.adjust,
                ignore_nulls: call.ignore_nulls,
                min_periods: call.opts.min_periods,
            };
            crate::window::series::ewm_window(func, ordered, values, &ewm, num_rows)
        }
    }
}

/// Positional value functions (`first_value`/`last_value`/`lag`/`lead`). Each
/// output row selects another row's value by position within its ordered
/// partition, so the result is type-generic: we build a per-row source-index map
/// (with nulls for out-of-range) and `take` from the input column.
///
/// `ignore_nulls` (`first_value`/`last_value`/`nth_value` only) selects among the partition's
/// non-null values instead of its rows; `lag`/`lead` never carry it.
fn value_window(
    func: WindowFn,
    ordered: &[Vec<usize>],
    values: &ArrayRef,
    offset: i64,
    ignore_nulls: bool,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    if func.is_fill() {
        return crate::window::fill::fill_window(func, ordered, values, num_rows);
    }
    let ahead = match func {
        WindowFn::Lead => Some(offset),
        WindowFn::Lag => offset.checked_neg(),
        _ => None,
    };
    if let Some(out) = ahead.and_then(|by| shift::shift_numbers(ordered, values, by)) {
        return Ok(out);
    }
    let mut src: Vec<Option<u32>> = vec![None; num_rows];
    for part in ordered {
        let len = part.len();
        if ignore_nulls
            && matches!(
                func,
                WindowFn::FirstValue | WindowFn::LastValue | WindowFn::NthValue
            )
        {
            // One whole-partition answer shared by every row.
            let nn = crate::window::frame::NonNullRanks::new(part, values);
            let pick = nn.pick(func, offset, 0, len).map(|p| part[p] as u32);
            for &row in part {
                src[row] = pick;
            }
            continue;
        }
        for (pos, &row) in part.iter().enumerate() {
            let pos = pos as i64;
            let take_pos: Option<usize> = match func {
                WindowFn::FirstValue => Some(0),
                WindowFn::LastValue => Some(len - 1),
                // A negative `lag`/`lead` offset flips direction (`lag(v, -n)` == `lead(v, n)`,
                // matching DuckDB), so index by the SIGNED target and range-check it — a plain
                // `offset.max(0)` would collapse every negative offset to the current row.
                // `checked_*` guards an absurd offset (e.g. i64::MIN) that would overflow.
                WindowFn::Lag => pos
                    .checked_sub(offset)
                    .filter(|&t| (0..len as i64).contains(&t))
                    .map(|t| t as usize),
                WindowFn::Lead => pos
                    .checked_add(offset)
                    .filter(|&t| (0..len as i64).contains(&t))
                    .map(|t| t as usize),
                // nth_value: the `offset`-th row (1-based), same for every row of the
                // partition; null if the partition is shorter than `offset`.
                WindowFn::NthValue => {
                    (offset >= 1 && offset <= len as i64).then_some((offset - 1) as usize)
                }
                _ => unreachable!("value_window on non-value/non-fill function"),
            };
            src[row] = take_pos.map(|p| part[p] as u32);
        }
    }
    Ok(take(values.as_ref(), &UInt32Array::from(src), None)?)
}

/// Group row indices by partition key. Empty keys → one partition of all rows.
fn assign_partitions(
    partition_keys: &[ArrayRef],
    num_rows: usize,
) -> Result<Vec<Vec<usize>>, RuntimeError> {
    if partition_keys.is_empty() {
        return Ok(vec![(0..num_rows).collect()]);
    }
    let fields: Vec<SortField> = partition_keys
        .iter()
        .map(|a| SortField::new(a.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;
    let rows = converter.convert_columns(partition_keys)?;

    // Key partitions by the *borrowed* row bytes (`Row: Hash + Eq`) — owning a key
    // per row would be a million allocations on a million-row window. First-seen
    // order is irrelevant: results scatter back to original positions by index.
    let mut index: hashbrown::HashMap<arrow::row::Row<'_>, usize> = hashbrown::HashMap::new();
    let mut partitions: Vec<Vec<usize>> = Vec::new();
    for i in 0..num_rows {
        let next = partitions.len();
        let pid = *index.entry(rows.row(i)).or_insert(next);
        if pid == next {
            partitions.push(Vec::new());
        }
        partitions[pid].push(i);
    }
    Ok(partitions)
}

/// Per-partition, order-sorted row-index lists built from ONE global lexsort.
///
/// Sorts all rows by `(partition_keys ascending, then order_keys with their options)`.
/// Partition keys leading the sort make each partition's rows contiguous in the sorted
/// order, and the order keys sort within; splitting the sorted indices at partition-key
/// boundaries therefore yields each partition's rows in order-key order — identical to
/// grouping first then sorting each partition, but with a single sort instead of one per
/// (often tiny) partition. Callers use this only when `order_keys` is non-empty.
fn ordered_partitions_by_global_sort(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    num_rows: usize,
) -> Result<Vec<Vec<usize>>, RuntimeError> {
    // Fast path: exactly one non-null primitive-numeric partition key and one non-null
    // primitive-numeric order key — the dominant window shape (`PARTITION BY id ORDER BY
    // value`). Pack each into an order-preserving `u64` and sort `(part, ord, idx)` tuples
    // directly: NO RowConverter encode at all, and every comparison is a register-resident
    // tuple compare instead of a random-access row-byte compare. Multi-column, nullable, or
    // non-numeric keys fall through to the general row-encoded path below.
    if let Some(out) = try_ordered_partitions_packed(partition_keys, order_keys, num_rows) {
        return Ok(out);
    }
    // Every other key tuple whose measured ranges fit one `u64` -- `PARTITION BY s ORDER BY a,
    // b` over integers or temporals, a nullable or narrow key, or any partition key the grouper
    // can id -- sorts as one packed word, declining before it does any grouping work. See
    // `packed_order` for why the order is this function's order. It is tried second, not first:
    // on the one-numeric-partition, one-numeric-order shape the path above already covers, the
    // narrower record did not pay for its range scans (measured a wash to 2.5% slower on 6M-row
    // `lag`/`rank` windows).
    if let Some(out) =
        packed_order::ordered_partitions_range_packed(partition_keys, order_keys, num_rows)?
    {
        return Ok(out);
    }

    // Sort columns: partition keys first (ascending — grouping is order-agnostic), then
    // the order keys with their own ASC/DESC + nulls placement, and finally the original
    // row index as the last ascending key. The index tie-break makes the sort a *total*
    // order, so rows tied on the partition + order keys land in original-row order — which
    // (a) is a stable, deterministic choice for `row_number`'s otherwise-unspecified order
    // among peers, and (b) is identical whether this runs over the whole input or over one
    // hash bucket of it, so the parallel per-bucket path matches the serial kernel exactly.
    // Encode all sort keys into arrow's row format once (a serial O(n) pass) and then sort the
    // row indices **in parallel** by comparing those encoded bytes. arrow's `lexsort_to_indices`
    // is single-threaded, and on a large window (a 60M-row `RANK() OVER (PARTITION BY flag ORDER
    // BY price)`, whose leading key is a string) that serial O(n log n) sort was the whole
    // operator — ~118s at ~1% CPU. The Row encoding is designed so a byte-lexicographic compare
    // equals the multi-column ordering (partition keys ascending, order keys with their own
    // ASC/DESC + nulls placement, then the original row index ascending as a unique tie-break),
    // so `par_sort_unstable_by` over it yields the identical total order — just across all cores.
    use rayon::slice::ParallelSliceMut;
    let mut enc_fields: Vec<SortField> = partition_keys
        .iter()
        .map(|a| SortField::new(a.data_type().clone()))
        .collect();
    let mut enc_arrays: Vec<ArrayRef> = partition_keys.to_vec();
    for (arr, opts) in order_keys {
        enc_fields.push(SortField::new_with_options(arr.data_type().clone(), *opts));
        enc_arrays.push(arr.clone());
    }
    // Encode only the (partition ++ order) keys — NOT a row-index tie-break column. The
    // original-row-order tie-break is applied directly in the comparator below (`a.cmp(&b)`
    // on the inline indices), so encoding it into the row format would be pure overhead: it
    // widened every row by ~9 bytes (slowing both the encode and every full-row compare) to
    // recompute an order we already carry for free.
    let converter = RowConverter::new(enc_fields)?;
    let rows = converter.convert_columns(&enc_arrays)?;
    // Sort `(prefix, row_index)` PAIRS, not bare indices. The prefix is the order-preserving
    // leading 8 bytes of each encoded row (arrow's row format is byte-lexicographic, so
    // `u64::from_be_bytes(first 8 bytes)` orders identically to the row's leading bytes). By
    // carrying the key *inline* with its index, the comparator reads both prefixes straight
    // from the two elements being compared (in-register, no indirection) — where sorting a
    // bare index array instead chased `prefixes[a]`/`rows.row(a)` to random positions in a
    // 10 MB buffer on every comparison, and those cache misses were the whole window cost.
    // The full-row compare (the wider, random-access read) is kept only as the tie-break on
    // equal prefixes — rare when the leading key is discriminating — so the total order and
    // every downstream rank/peer result stay byte-for-byte identical. A final `a.cmp(&b)` on
    // the inline original-row indices makes the order total (rows equal on partition+order
    // keys fall back to input order), so the unstable sort is deterministic.
    let mut keyed: Vec<(u64, u32)> = (0..num_rows)
        .map(|i| (row_prefix(rows.row(i).data()), i as u32))
        .collect();
    keyed.par_sort_unstable_by(|&(pa, a), &(pb, b)| {
        pa.cmp(&pb)
            .then_with(|| rows.row(a as usize).cmp(&rows.row(b as usize)))
            .then_with(|| a.cmp(&b))
    });
    let sorted: Vec<u32> = keyed.iter().map(|&(_, i)| i).collect();
    let sorted = &sorted[..];

    // No PARTITION BY: every row is one partition, already globally ordered by the sort.
    if partition_keys.is_empty() {
        return Ok(vec![sorted.iter().map(|&r| r as usize).collect()]);
    }

    // Encode the partition keys once so a run boundary is one byte-row comparison by index
    // (nulls compare equal here, so a null partition key forms one partition — SQL).
    let pfields: Vec<SortField> = partition_keys
        .iter()
        .map(|a| SortField::new(a.data_type().clone()))
        .collect();
    let pconv = RowConverter::new(pfields)?;
    let prows = pconv.convert_columns(partition_keys)?;

    // Runs are collected from slices of known length, so each partition's `Vec` is allocated
    // once at its exact size rather than regrown from the capacity-0 `Vec` that `mem::take`
    // leaves behind — see the matching note in `try_ordered_partitions_packed`.
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut start = 0usize;
    // The run's first row is compared against on every step of the run but only changes when
    // the run ends, so hold it. `sorted` is a permutation, so re-reading it was a random
    // access into the encoded partition-key buffer once per row — on a single-partition
    // window, the entire scan reading one row over and over.
    let mut start_row = (!sorted.is_empty()).then(|| prows.row(sorted[0] as usize));
    for pos in 1..=sorted.len() {
        let boundary = pos == sorted.len() || start_row != Some(prows.row(sorted[pos] as usize));
        if boundary {
            out.push(sorted[start..pos].iter().map(|&r| r as usize).collect());
            start = pos;
            if pos < sorted.len() {
                start_row = Some(prows.row(sorted[pos] as usize));
            }
        }
    }
    Ok(out)
}

/// Order-preserving `u64` for an `i64`: flip the sign bit so an unsigned compare reproduces
/// the signed order (`i64::MIN` → 0, `i64::MAX` → `u64::MAX`).
#[inline]
fn i64_ordered(x: i64) -> u64 {
    (x as u64) ^ (1u64 << 63)
}

/// Order-preserving `u64` for an `f64` (IEEE total order): non-negative floats set the sign
/// bit, negatives invert every bit, so an unsigned compare reproduces `<` on the floats (and
/// sorts `NaN` last, matching arrow's row encoding). Float keys are canonicalized upstream
/// (`-0.0`→`0.0`, every NaN folded), so equal floats map to equal `u64`s here too.
#[inline]
fn f64_ordered(x: f64) -> u64 {
    let b = x.to_bits();
    if b & (1u64 << 63) == 0 {
        b | (1u64 << 63)
    } else {
        !b
    }
}

/// Pack a non-null `Int64`/`Float64` column into order-preserving `u64`s; `None` for any
/// other type or a column with nulls (the general row-encoded path handles those). `value(i)`
/// is used (not the raw buffer) so a sliced array's offset is honored.
fn pack_ordered_u64(a: &ArrayRef) -> Option<Vec<u64>> {
    use rayon::prelude::*;
    if a.null_count() != 0 {
        return None;
    }
    // Packed **across cores**. This is one of four O(rows) passes that surround the parallel
    // sort in `try_ordered_partitions_packed`; on a global window they were all serial, and
    // Amdahl's law -- not the sort -- is what held `rank()/row_number() OVER (ORDER BY x)` to
    // ~2-3x however many cores it was given. Rayon's indexed `collect` preserves order, so the
    // packed vector is element-for-element what the serial map produced.
    match a.data_type() {
        DataType::Int64 => {
            let v = a.as_primitive::<Int64Type>();
            Some(
                (0..v.len())
                    .into_par_iter()
                    .map(|i| i64_ordered(v.value(i)))
                    .collect(),
            )
        }
        DataType::Float64 => {
            let v = a.as_primitive::<Float64Type>();
            Some(
                (0..v.len())
                    .into_par_iter()
                    .map(|i| f64_ordered(v.value(i)))
                    .collect(),
            )
        }
        _ => None,
    }
}

/// Packed fast path for [`ordered_partitions_by_global_sort`]: at most one non-null numeric
/// partition key plus one non-null numeric order key. Returns the same per-partition ordered
/// index lists the general path does — partition keys group each partition's rows contiguously,
/// the order key orders within, and the trailing original index makes the total order match the
/// general path's `(partition, order, index)` tie-break exactly. `None` when not eligible.
///
/// Zero partition keys (`… OVER (ORDER BY x)`) is a single global partition: a constant
/// partition component leaves the split below emitting one run, exactly as the general path's
/// no-PARTITION-BY branch does. Covering it here keeps an unpartitioned window off the
/// RowConverter path, which was ~7x DuckDB on a 6M-row `rank() OVER (ORDER BY …)`.
fn try_ordered_partitions_packed(
    partition_keys: &[ArrayRef],
    order_keys: &[(ArrayRef, SortOptions)],
    num_rows: usize,
) -> Option<Vec<Vec<usize>>> {
    use rayon::slice::ParallelSliceMut;
    if partition_keys.len() > 1 || order_keys.len() != 1 {
        return None;
    }
    // `None` = no PARTITION BY; every row shares the constant partition component below (kept
    // as an `Option` rather than a materialized constant column to avoid an 8 B/row allocation).
    let part: Option<Vec<u64>> = match partition_keys.first() {
        Some(k) => Some(pack_ordered_u64(k)?),
        None => None,
    };
    let (ord_arr, opts) = &order_keys[0];
    let mut ord = pack_ordered_u64(ord_arr)?;
    // DESC: invert the order-preserving key so an ascending unsigned sort yields descending.
    // (`nulls_first` is irrelevant — this path requires non-null keys.)
    if opts.descending {
        use rayon::prelude::*;
        ord.par_iter_mut().for_each(|x| *x = !*x);
    }
    // Sort (partition, order, original-index) tuples. The derived tuple `Ord` sorts by
    // partition, then order, then index; the index makes it a total order, so the unstable
    // sort is deterministic. `par_sort` is kept even though this runs per hash bucket inside
    // `window_parallel`: buckets finish unevenly, so rayon work-stealing puts the freed cores
    // onto the still-running buckets' sorts — measurably faster than a serial per-bucket sort.
    use rayon::prelude::*;
    // No PARTITION BY is one global partition, so the constant partition component sorts
    // nothing and only widens the tuple. Dropping it sorts `(order, index)` -- 12 bytes a row
    // instead of 20, which is 64 MB less to move at 8M rows -- and skips the run-splitting scan
    // below entirely, because there is exactly one run by construction.
    if part.is_none() {
        let mut keyed: Vec<(u64, u32)> = (0..num_rows)
            .into_par_iter()
            .map(|i| (ord[i], i as u32))
            .collect();
        keyed.par_sort_unstable();
        let single: Vec<usize> = keyed.par_iter().map(|&(_, i)| i as usize).collect();
        return Some(vec![single]);
    }
    let mut keyed: Vec<(u64, u64, u32)> = (0..num_rows)
        .into_par_iter()
        .map(|i| (part.as_ref().map_or(0, |p| p[i]), ord[i], i as u32))
        .collect();
    keyed.par_sort_unstable();
    // Split the sorted tuples into contiguous same-partition runs (partition key changed).
    //
    // Each run is collected from a slice of known length, so its `Vec` is allocated once at the
    // exact size. The previous form pushed into a `cur` reset by `mem::take` — which hands back
    // a *capacity-0* `Vec` — so every partition regrew 1→2→4, ~3 allocations each. A near-unique
    // PARTITION BY is the normal case here (`PARTITION BY l_orderkey` is ~1.5M partitions of ~4
    // rows at SF1), which made that a few million malloc/free pairs inside the timed region.
    // Identical output: the same runs, in the same order, holding the same indices.
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut start = 0usize;
    for pos in 1..=keyed.len() {
        if pos == keyed.len() || keyed[pos].0 != keyed[start].0 {
            out.push(
                keyed[start..pos]
                    .iter()
                    .map(|&(_, _, i)| i as usize)
                    .collect(),
            );
            start = pos;
        }
    }
    Some(out)
}

/// The order-preserving leading 8 bytes of an encoded row, as a `u64`.
///
/// This crate found the technique — carrying the prefix inline with the row index (see the
/// sort in [`ordered_partitions_by_global_sort`]) resolves almost every comparison in-register
/// instead of dereferencing the wider, randomly accessed `Rows` buffer, which was the whole
/// window cost. `bc-arrow`'s multi-key row sort now uses the same trick, so the definition
/// lives there, in the lowest crate both can see, rather than in two places.
use bc_arrow::row_sort::row_prefix;

/// `row_number`: 1..n in order, unique per row. Scattered to original positions.
fn row_number(ordered: &[Vec<usize>], num_rows: usize) -> ArrayRef {
    use rayon::prelude::*;
    // `ROW_NUMBER` is pure position, so every row is independent -- the only obstacle to
    // computing it across cores is that the writes are scattered (`part` is a sort permutation,
    // so consecutive positions land anywhere in `out`). `AtomicI64` has the same layout and
    // cost as `i64` for a relaxed store on every architecture the engine targets, and it makes
    // the disjoint scatter expressible without `unsafe`: each position is written exactly once,
    // by exactly one thread, so there is no contention and no ordering to establish.
    let out: Vec<std::sync::atomic::AtomicI64> = (0..num_rows)
        .map(|_| std::sync::atomic::AtomicI64::new(0))
        .collect();
    for part in ordered {
        // Only a large partition is worth cutting up. Without the floor, 80,000 partitions of
        // 250 rows were 80,000 fan-outs of single rows, and spent 40 core-seconds stealing work
        // that takes two.
        part.par_iter()
            .enumerate()
            .with_min_len(running_par::MIN_ROWS_TO_SPLIT)
            .for_each(|(rank0, &row)| {
                out[row].store(rank0 as i64 + 1, std::sync::atomic::Ordering::Relaxed);
            });
    }
    Arc::new(Int64Array::from(
        out.into_iter()
            .map(|a| a.into_inner())
            .collect::<Vec<i64>>(),
    ))
}

/// `rank` (gaps, ties share min) or `dense_rank` (no gaps, ties share). Ties are
/// rows that compare equal on every order key.
fn rank(
    ordered: &[Vec<usize>],
    order_rows: Option<&Rows>,
    num_rows: usize,
    dense: bool,
) -> Result<ArrayRef, RuntimeError> {
    let Some(rows) = order_rows else {
        return Err(RuntimeError::WindowRequiresOrder {
            func: if dense { "dense_rank" } else { "rank" }.to_string(),
        });
    };
    let mut out = vec![0i64; num_rows];
    let threads = rayon::current_num_threads().max(1);
    for part in ordered {
        // Both forms are recoverable from position plus peer-group structure, so a big
        // partition splits across cores exactly (integer counting -- no re-association question
        // of the kind float SUM raises; see `running_par`).
        //
        // `rank` is *purely* positional: a row's rank is the 1-based index at which its peer
        // group starts, so a chunk beginning on a peer boundary needs nothing from the chunks
        // before it. `dense_rank` counts distinct groups, which is a prefix sum, so it carries
        // one integer between chunks -- which is what `running_par::scan` threads for us.
        if running_par::worth_splitting(part.len(), threads) {
            // One comparison per position, done once and in parallel. Both the chunk placement
            // and the fold below read the answer instead of recomputing it -- the serial walk
            // this replaces avoided the same redundancy by carrying `prev` across iterations.
            let starts = running_par::peer_group_starts(part, |a, b| rows_equal(rows, a, b));
            let boundary = running_par::boundary_from_starts(&starts);
            let chunks = running_par::peer_chunks(part.len(), threads, &boundary);
            let vals = if dense {
                running_par::scan(
                    part.len(),
                    &chunks,
                    0i64,
                    |acc, pos| {
                        Ok(acc
                            + i64::from(pos == 0 || rows.row(part[pos]) != rows.row(part[pos - 1])))
                    },
                    |a, b| a + b,
                    Ok,
                    &boundary,
                )?
            } else {
                // Carry the group's start position rather than a count: at a boundary the whole
                // group takes `group_start + 1`, and `scan` fills the group with it.
                running_par::scan(
                    part.len(),
                    &chunks,
                    0i64,
                    |acc, pos| Ok(if starts[pos] { pos as i64 + 1 } else { acc }),
                    |a, b| if b == 0 { a } else { b },
                    Ok,
                    &boundary,
                )?
            };
            for (pos, v) in vals.into_iter().enumerate() {
                out[part[pos]] = v;
            }
            continue;
        }
        let mut current = 0i64; // last assigned rank
                                // Carry the previous position's encoded row. Comparing `part[pos - 1]` against `row`
                                // is two random reads of the encoded buffer per position, and the first was already
                                // read on the previous iteration — `part` is a sort permutation, so neither index is
                                // sequential in `rows`.
        let mut prev = None;
        for (pos, &row) in part.iter().enumerate() {
            let cur = rows.row(row);
            let tie = prev == Some(cur);
            if pos == 0 {
                current = 1;
            } else if !tie {
                current = if dense { current + 1 } else { pos as i64 + 1 };
            }
            prev = Some(cur);
            out[row] = current;
        }
    }
    Ok(Arc::new(Int64Array::from(out)))
}

/// `percent_rank`: `(rank - 1) / (rows - 1)` over the ordered partition, where
/// `rank` is the gaps-after-ties RANK; a single-row partition is `0`. Requires
/// order keys (the rank is otherwise undefined). → Float64.
fn percent_rank(
    ordered: &[Vec<usize>],
    order_rows: Option<&Rows>,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let Some(rows) = order_rows else {
        return Err(RuntimeError::WindowRequiresOrder {
            func: "percent_rank".to_string(),
        });
    };
    let mut out = vec![0f64; num_rows];
    for part in ordered {
        let n = part.len();
        let mut current = 0i64; // last assigned RANK (1-based, gaps after ties)
                                // As in `rank`: one encoded-row read per position instead of two.
        let mut prev = None;
        for (pos, &row) in part.iter().enumerate() {
            let cur = rows.row(row);
            let tie = prev == Some(cur);
            prev = Some(cur);
            if pos == 0 {
                current = 1;
            } else if !tie {
                current = pos as i64 + 1;
            }
            out[row] = if n > 1 {
                (current - 1) as f64 / (n - 1) as f64
            } else {
                0.0
            };
        }
    }
    Ok(Arc::new(Float64Array::from(out)))
}

/// `cume_dist`: the fraction of partition rows at or before the current row's peer
/// group — `(rows through end of peer group) / partition rows`. Tied rows share the
/// value at the end of their peer group. Requires order keys. → Float64.
fn cume_dist(
    ordered: &[Vec<usize>],
    order_rows: Option<&Rows>,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let Some(rows) = order_rows else {
        return Err(RuntimeError::WindowRequiresOrder {
            func: "cume_dist".to_string(),
        });
    };
    let mut out = vec![0f64; num_rows];
    for part in ordered {
        let n = part.len();
        let mut group_start = 0usize;
        for pos in 0..n {
            if peer_boundary(part, rows, pos) {
                let cd = (pos + 1) as f64 / n as f64;
                for j in group_start..=pos {
                    out[part[j]] = cd;
                }
                group_start = pos + 1;
            }
        }
    }
    Ok(Arc::new(Float64Array::from(out)))
}

/// `ntile(buckets)`: distribute the ordered partition into `buckets` groups numbered
/// `1..=buckets`, as evenly as possible — the first `n % buckets` buckets take one
/// extra row. With fewer rows than buckets each row is its own bucket. → Int64.
fn ntile(ordered: &[Vec<usize>], buckets: i64, num_rows: usize) -> ArrayRef {
    let b = buckets.max(1) as usize;
    let mut out = vec![0i64; num_rows];
    for part in ordered {
        let n = part.len();
        let base = n / b; // minimum rows per bucket
        let rem = n % b; // earlier buckets absorb the remainder
        let mut idx = 0usize;
        for bucket in 0..b {
            let size = base + usize::from(bucket < rem);
            for _ in 0..size {
                out[part[idx]] = bucket as i64 + 1;
                idx += 1;
            }
        }
    }
    Arc::new(Int64Array::from(out))
}

/// Encode the order-key columns once into arrow's row format, so peer/tie checks
/// are an O(1) byte comparison by row index rather than a per-comparison re-encode.
/// Sort direction is irrelevant to *equality*, so default `SortField`s are used
/// (the row encoding is injective: equal encodings iff equal values, nulls
/// included).
fn encode_order_keys(order_keys: &[(ArrayRef, SortOptions)]) -> Result<Rows, RuntimeError> {
    let cols: Vec<ArrayRef> = order_keys.iter().map(|(a, _)| a.clone()).collect();
    let fields: Vec<SortField> = cols
        .iter()
        .map(|a| SortField::new(a.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;
    Ok(converter.convert_columns(&cols)?)
}

/// Whether two original row indices compare equal on every order key (peers),
/// using the pre-encoded order rows.
fn rows_equal(rows: &Rows, a: usize, b: usize) -> bool {
    rows.row(a) == rows.row(b)
}

/// Running aggregate over an ordered partition (the default `RANGE UNBOUNDED
/// PRECEDING TO CURRENT ROW` frame): each row sees the accumulation of all rows
/// up to and including it in sort order. Tied rows (equal on every order key)
/// share the value at the end of their peer group, matching SQL `RANGE`.
fn running_aggregate(
    func: WindowFn,
    ordered: &[Vec<usize>],
    order_rows: &Rows,
    values: Option<&ArrayRef>,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let values = require(values, func)?;
    if crate::window::agg::is_extended_aggregate(func) {
        return crate::window::agg::running(func, ordered, order_rows, values, num_rows);
    }
    if func == WindowFn::Count {
        // Resolved once rather than per row: `is_valid` on an `Arc<dyn Array>` is a virtual
        // call, and — the reason this is `logical_nulls` — it reports every row of a
        // `Null`-typed column as *valid*, since such a column carries no validity buffer and
        // the default `is_null` reads one. The running `COUNT(v) OVER (… ORDER BY …)` over an
        // all-null column therefore counted 1, 2, 3, … where the oracle answers 0. See the
        // matching note in `partition_agg::broadcast_partition_aggregate`.
        let nulls = values.logical_nulls();
        let is_valid = |i: usize| nulls.as_ref().is_none_or(|n| n.is_valid(i));
        let mut out = vec![0i64; num_rows];
        let threads = rayon::current_num_threads().max(1);
        for part in ordered {
            // Counting is exact under re-association, so a big partition splits across cores.
            if running_par::worth_splitting(part.len(), threads) {
                let starts =
                    running_par::peer_group_starts(part, |a, b| rows_equal(order_rows, a, b));
                let boundary = running_par::boundary_from_starts(&starts);
                let chunks = running_par::peer_chunks(part.len(), threads, &boundary);
                let vals = running_par::scan(
                    part.len(),
                    &chunks,
                    0i64,
                    |acc, pos| Ok(acc + i64::from(is_valid(part[pos]))),
                    |a, b| a + b,
                    Ok,
                    &boundary,
                )?;
                for (pos, v) in vals.into_iter().enumerate() {
                    out[part[pos]] = v;
                }
                continue;
            }
            let (mut acc, mut gs) = (0i64, 0usize);
            for pos in 0..part.len() {
                if is_valid(part[pos]) {
                    acc += 1;
                }
                if peer_boundary(part, order_rows, pos) {
                    for j in gs..=pos {
                        out[part[j]] = acc;
                    }
                    gs = pos + 1;
                }
            }
        }
        return Ok(Arc::new(Int64Array::from(out)));
    }
    // The type-preserving pair, for any column the numeric kernels below cannot read:
    // select the winning row per prefix rather than widen the values, so
    // `MIN(order_date) OVER (PARTITION BY c ORDER BY t)` answers with a DATE instead of
    // failing. See `crate::window::coerce`.
    if crate::window::coerce::is_extreme(func)
        && !matches!(
            values.data_type(),
            DataType::Int64 | DataType::Float64 | DataType::Utf8 | DataType::Boolean
        )
    {
        return crate::window::coerce::running_extreme(
            func,
            ordered,
            values,
            num_rows,
            |p, pos| peer_boundary(p, order_rows, pos),
        );
    }
    // Reducing aggregates take the canonical width; a narrow integer or float reaches here
    // from a mid-plan `CAST` and errored outright before.
    let widened = crate::window::coerce::widened_or_original(values)?;
    let values = &widened;
    match values.data_type() {
        DataType::Int64 => running_numeric_i64(func, ordered, order_rows, values, num_rows),
        DataType::Float64 => running_numeric_f64(func, ordered, order_rows, values, num_rows),
        DataType::Utf8 if matches!(func, WindowFn::Min | WindowFn::Max) => {
            running_str_minmax(func, ordered, order_rows, values, num_rows)
        }
        // Boolean running MIN (AND) / MAX (OR), `false < true` — matches the aggregate
        // MIN/MAX (B23), the whole-partition path, and DuckDB.
        DataType::Boolean if matches!(func, WindowFn::Min | WindowFn::Max) => {
            running_bool_minmax(func, ordered, order_rows, values, num_rows)
        }
        other => Err(RuntimeError::UnsupportedWindow {
            func: func.name().to_string(),
            dtype: other.to_string(),
        }),
    }
}

/// True if `pos` is the last row of its peer group (next row differs on the
/// order keys, or it's the partition's last row).
fn peer_boundary(part: &[usize], order_rows: &Rows, pos: usize) -> bool {
    pos + 1 == part.len() || !rows_equal(order_rows, part[pos], part[pos + 1])
}

fn running_numeric_i64(
    func: WindowFn,
    ordered: &[Vec<usize>],
    order_rows: &Rows,
    values: &ArrayRef,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let arr = values.as_primitive::<Int64Type>();
    let threads = rayon::current_num_threads().max(1);
    if func == WindowFn::Avg {
        let mut out: Vec<Option<f64>> = vec![None; num_rows];
        for part in ordered {
            // Accumulate the running sum in i128 (like DuckDB's HUGEINT), not f64: a
            // running `AVG(i64)` over values past 2^53 (e.g. `[2^53+1, 1]`) loses its low
            // bit in an f64 accumulator (avg came back `…496.0` instead of `…497.0`). The
            // exact i128 sum divided once at the peer boundary matches the interpreter and
            // DuckDB; i128 can't overflow for any realistic i64 column (~2^64 rows).
            // The i128 sum and the count are both exact under re-association, so a large
            // partition splits across cores and still divides the identical pair.
            if running_par::worth_splitting(part.len(), threads) {
                let starts =
                    running_par::peer_group_starts(part, |a, b| rows_equal(order_rows, a, b));
                let boundary = running_par::boundary_from_starts(&starts);
                let chunks = running_par::peer_chunks(part.len(), threads, &boundary);
                let vals = running_par::scan(
                    part.len(),
                    &chunks,
                    (0i128, 0i64),
                    |(s, c), pos| {
                        Ok(if arr.is_valid(part[pos]) {
                            (s + i128::from(arr.value(part[pos])), c + 1)
                        } else {
                            (s, c)
                        })
                    },
                    |(s1, c1), (s2, c2)| (s1 + s2, c1 + c2),
                    |(s, c)| Ok((c > 0).then_some(s as f64 / c as f64)),
                    &boundary,
                )?;
                for (pos, v) in vals.into_iter().enumerate() {
                    out[part[pos]] = v;
                }
                continue;
            }
            let (mut sum, mut cnt, mut gs) = (0i128, 0i64, 0usize);
            for pos in 0..part.len() {
                if arr.is_valid(part[pos]) {
                    sum += i128::from(arr.value(part[pos]));
                    cnt += 1;
                }
                if peer_boundary(part, order_rows, pos) {
                    let v = (cnt > 0).then_some(sum as f64 / cnt as f64);
                    for j in gs..=pos {
                        out[part[j]] = v;
                    }
                    gs = pos + 1;
                }
            }
        }
        return Ok(Arc::new(Float64Array::from(out)));
    }
    let mut out: Vec<Option<i64>> = vec![None; num_rows];
    for part in ordered {
        // Integer `+`, `min` and `max` are all exact and associative, so a large partition
        // splits across cores. SUM accumulates in i128 so that a *chunk's own* total cannot
        // overflow where no running value does (a chunk total is a difference of two prefixes,
        // which can leave i64 range even when every prefix is inside it); `emit` then applies
        // the same i64 range check the serial walk's `checked_add` applies, so the two error
        // on exactly the same inputs.
        if running_par::worth_splitting(part.len(), threads) {
            let starts = running_par::peer_group_starts(part, |a, b| rows_equal(order_rows, a, b));
            let boundary = running_par::boundary_from_starts(&starts);
            let chunks = running_par::peer_chunks(part.len(), threads, &boundary);
            let vals = running_par::scan(
                part.len(),
                &chunks,
                None::<i128>,
                |acc, pos| {
                    Ok(match (arr.is_valid(part[pos]), acc) {
                        (false, a) => a,
                        (true, None) => Some(i128::from(arr.value(part[pos]))),
                        (true, Some(a)) => {
                            let v = i128::from(arr.value(part[pos]));
                            Some(match func {
                                WindowFn::Sum => a + v,
                                WindowFn::Min => a.min(v),
                                WindowFn::Max => a.max(v),
                                _ => a,
                            })
                        }
                    })
                },
                |a, b| match (a, b) {
                    (None, x) | (x, None) => x,
                    (Some(x), Some(y)) => Some(match func {
                        WindowFn::Sum => x + y,
                        WindowFn::Min => x.min(y),
                        WindowFn::Max => x.max(y),
                        _ => x,
                    }),
                },
                |acc| match acc {
                    None => Ok(None),
                    Some(a) => i64::try_from(a)
                        .map(Some)
                        .map_err(|_| RuntimeError::SumOverflow),
                },
                &boundary,
            )?;
            for (pos, v) in vals.into_iter().enumerate() {
                out[part[pos]] = v;
            }
            continue;
        }
        let (mut acc, mut gs): (Option<i64>, usize) = (None, 0);
        for pos in 0..part.len() {
            let row = part[pos];
            if arr.is_valid(row) {
                let v = arr.value(row);
                acc = Some(match (func, acc) {
                    (_, None) => v,
                    // checked_add: an i64 running-SUM overflow errors instead of wrapping.
                    (WindowFn::Sum, Some(a)) => {
                        a.checked_add(v).ok_or(RuntimeError::SumOverflow)?
                    }
                    (WindowFn::Min, Some(a)) => a.min(v),
                    (WindowFn::Max, Some(a)) => a.max(v),
                    (_, Some(a)) => a,
                });
            }
            if peer_boundary(part, order_rows, pos) {
                for j in gs..=pos {
                    out[part[j]] = acc;
                }
                gs = pos + 1;
            }
        }
    }
    Ok(Arc::new(Int64Array::from(out)))
}

fn running_numeric_f64(
    func: WindowFn,
    ordered: &[Vec<usize>],
    order_rows: &Rows,
    values: &ArrayRef,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let arr = values.as_primitive::<Float64Type>();
    let is_avg = func == WindowFn::Avg;
    let mut out: Vec<Option<f64>> = vec![None; num_rows];
    let threads = rayon::current_num_threads().max(1);
    // MIN/MAX only. Float `+` is not associative, so splitting a running SUM/AVG would change
    // its low bits and put this path out of step with the sequential oracle it must match
    // bit-for-bit; MIN/MAX select an input value under a total order, which re-associates
    // exactly. See the module comment on `running_par`.
    let splittable = matches!(func, WindowFn::Min | WindowFn::Max);
    for part in ordered {
        if splittable && running_par::worth_splitting(part.len(), threads) {
            let starts = running_par::peer_group_starts(part, |a, b| rows_equal(order_rows, a, b));
            let boundary = running_par::boundary_from_starts(&starts);
            let chunks = running_par::peer_chunks(part.len(), threads, &boundary);
            let pick = |a: f64, b: f64| match func {
                WindowFn::Min => {
                    if crate::keys::float_total_cmp(b, a).is_lt() {
                        b
                    } else {
                        a
                    }
                }
                _ => {
                    if crate::keys::float_total_cmp(b, a).is_gt() {
                        b
                    } else {
                        a
                    }
                }
            };
            let vals = running_par::scan(
                part.len(),
                &chunks,
                None::<f64>,
                |acc, pos| {
                    Ok(match (arr.is_valid(part[pos]), acc) {
                        (false, a) => a,
                        (true, None) => Some(arr.value(part[pos])),
                        (true, Some(a)) => Some(pick(a, arr.value(part[pos]))),
                    })
                },
                |a, b| match (a, b) {
                    (None, x) | (x, None) => x,
                    (Some(x), Some(y)) => Some(pick(x, y)),
                },
                Ok,
                &boundary,
            )?;
            for (pos, v) in vals.into_iter().enumerate() {
                out[part[pos]] = v;
            }
            continue;
        }
        let (mut acc, mut cnt, mut gs): (Option<f64>, i64, usize) = (None, 0, 0);
        for pos in 0..part.len() {
            let row = part[pos];
            if arr.is_valid(row) {
                let v = arr.value(row);
                cnt += 1;
                // Total-order min/max so NaN is greatest (matches aggregate MIN/MAX/DuckDB).
                acc = Some(match (func, acc) {
                    (_, None) => v,
                    (WindowFn::Sum | WindowFn::Avg, Some(a)) => a + v,
                    (WindowFn::Min, Some(a)) => {
                        if crate::keys::float_total_cmp(v, a).is_lt() {
                            v
                        } else {
                            a
                        }
                    }
                    (WindowFn::Max, Some(a)) => {
                        if crate::keys::float_total_cmp(v, a).is_gt() {
                            v
                        } else {
                            a
                        }
                    }
                    (_, Some(a)) => a,
                });
            }
            if peer_boundary(part, order_rows, pos) {
                let v = acc.map(|a| if is_avg { a / cnt as f64 } else { a });
                for j in gs..=pos {
                    out[part[j]] = v;
                }
                gs = pos + 1;
            }
        }
    }
    Ok(Arc::new(Float64Array::from(out)))
}

fn running_str_minmax(
    func: WindowFn,
    ordered: &[Vec<usize>],
    order_rows: &Rows,
    values: &ArrayRef,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let arr = values.as_any().downcast_ref::<StringArray>().expect("utf8");
    let mut out: Vec<Option<String>> = vec![None; num_rows];
    for part in ordered {
        let (mut acc, mut gs): (Option<String>, usize) = (None, 0);
        for pos in 0..part.len() {
            let row = part[pos];
            if arr.is_valid(row) {
                let v = arr.value(row);
                let replace = match &acc {
                    None => true,
                    Some(a) => {
                        (func == WindowFn::Min && v < a.as_str())
                            || (func == WindowFn::Max && v > a.as_str())
                    }
                };
                if replace {
                    acc = Some(v.to_string());
                }
            }
            if peer_boundary(part, order_rows, pos) {
                for j in gs..=pos {
                    out[part[j]] = acc.clone();
                }
                gs = pos + 1;
            }
        }
    }
    Ok(Arc::new(StringArray::from(out)))
}

/// Running boolean MIN (AND) / MAX (OR) over the ordered partition, `false < true`,
/// with the same peer-tie sharing as the numeric running aggregates.
fn running_bool_minmax(
    func: WindowFn,
    ordered: &[Vec<usize>],
    order_rows: &Rows,
    values: &ArrayRef,
    num_rows: usize,
) -> Result<ArrayRef, RuntimeError> {
    let arr = values.as_boolean();
    let is_min = func == WindowFn::Min;
    let mut out: Vec<Option<bool>> = vec![None; num_rows];
    for part in ordered {
        let (mut acc, mut gs): (Option<bool>, usize) = (None, 0);
        for pos in 0..part.len() {
            let row = part[pos];
            if arr.is_valid(row) {
                let v = arr.value(row);
                acc = Some(match acc {
                    None => v,
                    Some(a) if is_min => a && v,
                    Some(a) => a || v,
                });
            }
            if peer_boundary(part, order_rows, pos) {
                for j in gs..=pos {
                    out[part[j]] = acc;
                }
                gs = pos + 1;
            }
        }
    }
    Ok(Arc::new(BooleanArray::from(out)))
}

/// Whole-partition aggregate: compute one value per partition and broadcast it to
/// every row of that partition (same value regardless of order — v1 semantics).
pub(crate) fn require(
    values: Option<&ArrayRef>,
    func: WindowFn,
) -> Result<&ArrayRef, RuntimeError> {
    values.ok_or_else(|| RuntimeError::MissingWindowInput {
        func: func.name().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, Int64Array, StringArray};

    fn i64s(v: &[i64]) -> ArrayRef {
        Arc::new(Int64Array::from(v.to_vec()))
    }
    fn strs(v: &[&str]) -> ArrayRef {
        Arc::new(StringArray::from(v.to_vec()))
    }
    fn asc(arr: ArrayRef) -> (ArrayRef, SortOptions) {
        (
            arr,
            SortOptions {
                descending: false,
                nulls_first: false,
            },
        )
    }

    fn ints(a: &ArrayRef) -> Vec<i64> {
        let x = a.as_any().downcast_ref::<Int64Array>().unwrap();
        (0..x.len()).map(|i| x.value(i)).collect()
    }
    fn floats(a: &ArrayRef) -> Vec<f64> {
        let x = a.as_any().downcast_ref::<Float64Array>().unwrap();
        (0..x.len()).map(|i| x.value(i)).collect()
    }

    /// Independent brute-force `rank` oracle (shares no sort code with production) over data
    /// whose i64 partition keys collide in the 8-byte sort prefix — they differ only in their
    /// lowest byte, which the big-endian prefix does not capture — and whose order keys are
    /// heavily tied. Both are exactly the cases the prefix-accelerated global sort in
    /// [`ordered_partitions_by_global_sort`] must resolve through its full-row + inline-index
    /// tie-break; a prefix that silently mis-grouped or mis-ordered these would diverge here.
    #[test]
    fn rank_matches_bruteforce_on_prefix_collisions() {
        let n = 500usize;
        // (i % 6) picks a high-byte group; (i % 2) perturbs only the low byte, so rows in the
        // same group share the leading prefix bytes but are distinct partitions.
        let part_vals: Vec<i64> = (0..n as i64).map(|i| (i % 6) * 256 + (i % 2)).collect();
        let ord_vals: Vec<i64> = (0..n as i64).map(|i| (i * 17) % 7).collect(); // many ties
        let part = i64s(&part_vals);
        let order = [asc(i64s(&ord_vals))];
        let call = [WindowCall {
            func: WindowFn::Rank,
            values: None,
            offset: 0,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        // Both the serial kernel (huge threshold) and the bucket-parallel path (threshold 1).
        for threshold in [1usize, 1 << 20] {
            let got = window_with(
                std::slice::from_ref(&part),
                &order,
                &call,
                n,
                threshold,
                None,
            )
            .unwrap();
            let got = ints(&got[0]);
            for r in 0..n {
                // rank = 1 + number of same-partition rows with a strictly smaller order key.
                let expected = 1
                    + (0..n)
                        .filter(|&s| part_vals[s] == part_vals[r] && ord_vals[s] < ord_vals[r])
                        .count() as i64;
                assert_eq!(got[r], expected, "row {r} threshold {threshold}");
            }
        }
    }

    /// Independent brute-force oracle for the exact `win-rank` shape: an i64 PARTITION BY and
    /// a **f64 ORDER BY DESC** with negative values and ties. This is the case the packed
    /// numeric fast path ([`try_ordered_partitions_packed`]) handles via `f64_ordered` + the
    /// descending-key inversion — the riskiest packing — so a wrong float total order or a
    /// botched DESC would diverge from the hand-computed rank here.
    #[test]
    fn rank_matches_bruteforce_float_desc() {
        let n = 400usize;
        let part_vals: Vec<i64> = (0..n as i64).map(|i| i % 20).collect();
        let ord_vals: Vec<f64> = (0..n).map(|i| ((i as f64 * 13.0) % 11.0) - 5.0).collect();
        let part = i64s(&part_vals);
        let ord: ArrayRef = Arc::new(Float64Array::from(ord_vals.clone()));
        let order = [(
            ord,
            SortOptions {
                descending: true,
                nulls_first: false,
            },
        )];
        let call = [WindowCall {
            func: WindowFn::Rank,
            values: None,
            offset: 0,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        for threshold in [1usize, 1 << 20] {
            let out = window_with(
                std::slice::from_ref(&part),
                &order,
                &call,
                n,
                threshold,
                None,
            )
            .unwrap();
            let got = ints(&out[0]);
            for r in 0..n {
                // DESC rank = 1 + number of same-partition rows with a strictly GREATER key.
                let expected = 1
                    + (0..n)
                        .filter(|&s| part_vals[s] == part_vals[r] && ord_vals[s] > ord_vals[r])
                        .count() as i64;
                assert_eq!(got[r], expected, "row {r} threshold {threshold}");
            }
        }
    }

    /// The bucket-parallel path (`window_with` with a low row threshold) must produce
    /// exactly what the serial kernel does, for ordered windows across many partitions
    /// — ranking, running aggregate, and a positional (lag) function. Partitioning by
    /// key and scattering back must not change any per-row result.
    #[test]
    fn parallel_matches_serial_ordered() {
        let n = 600usize;
        // ~40 partitions (key = i % 40), each ordered by a shuffled value.
        let part = i64s(&(0..n as i64).map(|i| i % 40).collect::<Vec<_>>());
        let ord = i64s(
            &(0..n as i64)
                .map(|i| (i * 7 + 13) % 100)
                .collect::<Vec<_>>(),
        );
        let vals = i64s(&(0..n as i64).map(|i| i * 2 - 5).collect::<Vec<_>>());
        let order = [asc(ord)];
        let cases: Vec<WindowCall> = vec![
            WindowCall {
                func: WindowFn::Rank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::RowNumber,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Sum,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Lag,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        // Null-aware read (Lag yields nulls at each partition's first row; the raw
        // value in a null slot is unspecified, so compare validity + value together).
        let opt_ints = |a: &ArrayRef| -> Vec<Option<i64>> {
            let x = a.as_any().downcast_ref::<Int64Array>().unwrap();
            (0..x.len())
                .map(|i| x.is_valid(i).then(|| x.value(i)))
                .collect()
        };
        for call in cases {
            let funcs = [call];
            // threshold 1 forces the parallel path; usize::MAX keeps the serial oracle.
            let par = window_with(std::slice::from_ref(&part), &order, &funcs, n, 1, None).unwrap();
            let ser = window_serial(std::slice::from_ref(&part), &order, &funcs, n, None).unwrap();
            assert_eq!(
                opt_ints(&par[0]),
                opt_ints(&ser[0]),
                "parallel != serial for {:?}",
                funcs[0].func
            );
        }
    }

    /// The bucket-parallel path must also match the serial fast path for a *frameless*
    /// whole-partition aggregate (no ORDER BY) — the case now routed through
    /// `window_parallel` so a high-cardinality `sum() OVER (PARTITION BY k)` bucket the
    /// key across cores. Every row of a partition must still get that partition's total.
    #[test]
    fn parallel_matches_serial_frameless_aggregate() {
        let n = 800usize;
        let part = i64s(&(0..n as i64).map(|i| i % 50).collect::<Vec<_>>());
        let vals = i64s(&(0..n as i64).map(|i| i * 3 - 7).collect::<Vec<_>>());
        for func in [WindowFn::Sum, WindowFn::Min, WindowFn::Max, WindowFn::Count] {
            let funcs = [WindowCall {
                func,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            }];
            // threshold 1 forces the parallel bucket path; usize::MAX keeps the oracle.
            let par = window_with(std::slice::from_ref(&part), &[], &funcs, n, 1, None).unwrap();
            let ser = window_serial(std::slice::from_ref(&part), &[], &funcs, n, None).unwrap();
            assert_eq!(
                ints(&par[0]),
                ints(&ser[0]),
                "parallel != serial for {func:?}"
            );
        }
    }

    /// A negative `lag`/`lead` offset flips direction (`lag(v, -1)` == `lead(v, 1)`,
    /// `lead(v, -1)` == `lag(v, 1)`), matching DuckDB — a `.max(0)` clamp returned the
    /// current row for every negative offset instead.
    #[test]
    fn negative_offset_lag_lead_flip_direction() {
        let order = i64s(&[1, 2, 3, 4]);
        let vals = i64s(&[10, 20, 30, 40]);
        let opt_ints = |a: &ArrayRef| -> Vec<Option<i64>> {
            let x = a.as_any().downcast_ref::<Int64Array>().unwrap();
            (0..x.len())
                .map(|i| x.is_valid(i).then(|| x.value(i)))
                .collect()
        };
        // lag(v, -1) == lead(v, 1): [20, 30, 40, NULL]
        let f = [WindowCall {
            func: WindowFn::Lag,
            values: Some(vals.clone()),
            offset: -1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order.clone())], &f, 4).unwrap();
        assert_eq!(opt_ints(&out[0]), vec![Some(20), Some(30), Some(40), None]);
        // lead(v, -1) == lag(v, 1): [NULL, 10, 20, 30]
        let f = [WindowCall {
            func: WindowFn::Lead,
            values: Some(vals),
            offset: -1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order)], &f, 4).unwrap();
        assert_eq!(opt_ints(&out[0]), vec![None, Some(10), Some(20), Some(30)]);
    }

    #[test]
    fn row_number_single_partition() {
        // order by val asc → ranks follow sorted positions, scattered back.
        let order = i64s(&[30, 10, 20]);
        let funcs = [WindowCall {
            func: WindowFn::RowNumber,
            values: None,
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order)], &funcs, 3).unwrap();
        // sorted order: idx1(10)=1, idx2(20)=2, idx0(30)=3
        assert_eq!(ints(&out[0]), vec![3, 1, 2]);
    }

    #[test]
    fn rank_treats_signed_zero_and_nan_on_engine_float_identity() {
        // ORDER BY a float key must rank on the engine's float identity, not raw bits:
        // `-0.0` and `0.0` are one value (peers → same RANK), and a *negative* NaN (what
        // `0.0/0.0` yields on x86) ranks greatest (last), not below -inf. Order key
        // [-0.0, 0.0, 1.0, -NaN]: sorted identity order is {-0.0,0.0} peers, then 1.0,
        // then NaN → RANK 1,1,3,4 and DENSE_RANK 1,1,2,3. With the raw RowConverter the
        // two zeros split (1,2,3,4) and the -NaN sorted first — disagreeing with GROUP BY.
        let neg_nan = f64::from_bits(0xfff8_0000_0000_0000);
        let order: ArrayRef = Arc::new(Float64Array::from(vec![-0.0, 0.0, 1.0, neg_nan]));
        let funcs = [
            WindowCall {
                func: WindowFn::Rank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::DenseRank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[], &[asc(order)], &funcs, 4).unwrap();
        assert_eq!(
            ints(&out[0]),
            vec![1, 1, 3, 4],
            "RANK: signed zeros are peers"
        );
        assert_eq!(
            ints(&out[1]),
            vec![1, 1, 2, 3],
            "DENSE_RANK: one -NaN group last"
        );
    }

    #[test]
    fn rank_and_dense_rank_with_ties() {
        // values: [10, 10, 20, 30] in order → ranks 1,1,3,4; dense 1,1,2,3.
        let order = i64s(&[10, 10, 20, 30]);
        let funcs = [
            WindowCall {
                func: WindowFn::Rank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::DenseRank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::RowNumber,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[], &[asc(order)], &funcs, 4).unwrap();
        assert_eq!(ints(&out[0]), vec![1, 1, 3, 4]); // rank (gaps)
        assert_eq!(ints(&out[1]), vec![1, 1, 2, 3]); // dense_rank (no gaps)
                                                     // row_number is 1..n; the two tied rows get 1 and 2 in some order.
        let rn = ints(&out[2]);
        assert_eq!(rn[2], 3);
        assert_eq!(rn[3], 4);
        assert_eq!(
            {
                let mut s = vec![rn[0], rn[1]];
                s.sort_unstable();
                s
            },
            vec![1, 2]
        );
    }

    #[test]
    fn percent_rank_and_cume_dist_with_ties() {
        // values: [10, 10, 20, 30] in order.
        // RANK: 1,1,3,4 → percent_rank (n=4): 0, 0, 2/3, 1.
        // cume_dist: peer {10,10} ends at pos 1 → 2/4; 20 → 3/4; 30 → 4/4.
        let order = i64s(&[10, 10, 20, 30]);
        let funcs = [
            WindowCall {
                func: WindowFn::PercentRank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::CumeDist,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[], &[asc(order)], &funcs, 4).unwrap();
        assert_eq!(floats(&out[0]), vec![0.0, 0.0, 2.0 / 3.0, 1.0]);
        assert_eq!(floats(&out[1]), vec![0.5, 0.5, 0.75, 1.0]);
    }

    #[test]
    fn percent_rank_single_row_is_zero() {
        let order = i64s(&[42]);
        let funcs = [WindowCall {
            func: WindowFn::PercentRank,
            values: None,
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order)], &funcs, 1).unwrap();
        assert_eq!(floats(&out[0]), vec![0.0]);
    }

    #[test]
    fn ntile_distributes_remainder_to_early_buckets() {
        // 5 rows, 2 buckets → sizes 3,2 → buckets 1,1,1,2,2 in order.
        let order = i64s(&[10, 20, 30, 40, 50]);
        let funcs = [WindowCall {
            func: WindowFn::Ntile,
            values: None,
            offset: 2,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order)], &funcs, 5).unwrap();
        assert_eq!(ints(&out[0]), vec![1, 1, 1, 2, 2]);
    }

    #[test]
    fn ntile_more_buckets_than_rows() {
        // 2 rows, 4 buckets → each row its own bucket 1,2; buckets 3,4 empty.
        let order = i64s(&[10, 20]);
        let funcs = [WindowCall {
            func: WindowFn::Ntile,
            values: None,
            offset: 4,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(order)], &funcs, 2).unwrap();
        assert_eq!(ints(&out[0]), vec![1, 2]);
    }

    #[test]
    fn percent_rank_without_order_is_error() {
        let funcs = [WindowCall {
            func: WindowFn::PercentRank,
            values: None,
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        assert!(window(&[], &[], &funcs, 3).is_err());
    }

    #[test]
    fn rank_multiple_partitions() {
        // partition key p: [a,a,b,b], order val: [10,20,5,5]
        // partition a: 10,20 → rank 1,2 ; partition b: 5,5 → rank 1,1.
        let part = strs(&["a", "a", "b", "b"]);
        let order = i64s(&[10, 20, 5, 5]);
        let funcs = [
            WindowCall {
                func: WindowFn::Rank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::DenseRank,
                values: None,
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[part], &[asc(order)], &funcs, 4).unwrap();
        assert_eq!(ints(&out[0]), vec![1, 2, 1, 1]);
        assert_eq!(ints(&out[1]), vec![1, 2, 1, 1]);
    }

    #[test]
    fn sum_over_partition_broadcasts() {
        // partition p: [a,b,a,b,a], vals: [1,2,3,4,5]
        // a: 1+3+5=9 ; b: 2+4=6 — same value for every row in the partition.
        let part = strs(&["a", "b", "a", "b", "a"]);
        let vals = i64s(&[1, 2, 3, 4, 5]);
        let funcs = [WindowCall {
            func: WindowFn::Sum,
            values: Some(vals),
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[part], &[], &funcs, 5).unwrap();
        assert_eq!(ints(&out[0]), vec![9, 6, 9, 6, 9]);
    }

    #[test]
    fn aggregates_over_whole_input_no_partition() {
        let vals = i64s(&[1, 2, 3, 4]);
        let funcs = [
            WindowCall {
                func: WindowFn::Sum,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Min,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Max,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Count,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Avg,
                values: Some(vals),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[], &[], &funcs, 4).unwrap();
        assert_eq!(ints(&out[0]), vec![10, 10, 10, 10]); // sum
        assert_eq!(ints(&out[1]), vec![1, 1, 1, 1]); // min
        assert_eq!(ints(&out[2]), vec![4, 4, 4, 4]); // max
        assert_eq!(ints(&out[3]), vec![4, 4, 4, 4]); // count
        assert_eq!(floats(&out[4]), vec![2.5, 2.5, 2.5, 2.5]); // avg
    }

    #[test]
    fn min_max_over_booleans() {
        use arrow::array::BooleanArray;
        // partition a: [true, false, null] → min=false (AND), max=true (OR).
        // partition b: [true] → min=max=true.
        let part = strs(&["a", "a", "a", "b"]);
        let vals: ArrayRef = Arc::new(BooleanArray::from(vec![
            Some(true),
            Some(false),
            None,
            Some(true),
        ]));
        let funcs = [
            WindowCall {
                func: WindowFn::Min,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Max,
                values: Some(vals),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        // Whole-partition (no ORDER BY).
        let out = window(std::slice::from_ref(&part), &[], &funcs, 4).unwrap();
        let mn = out[0].as_any().downcast_ref::<BooleanArray>().unwrap();
        let mx = out[1].as_any().downcast_ref::<BooleanArray>().unwrap();
        assert!(!mn.value(0)); // a: AND
        assert!(mx.value(0)); // a: OR
        assert!(mn.value(3)); // b
        assert!(mx.value(3));

        // Running (with an ORDER BY) — cumulative AND/OR.
        let ord = i64s(&[1, 2, 3, 1]);
        let out = window(std::slice::from_ref(&part), &[asc(ord)], &funcs, 4).unwrap();
        let mn = out[0].as_any().downcast_ref::<BooleanArray>().unwrap();
        let mx = out[1].as_any().downcast_ref::<BooleanArray>().unwrap();
        // a ordered [true, false, null]: min running = [true, false, false]; max = [true,true,true].
        assert!(mn.value(0));
        assert!(!mn.value(1));
        assert!(mx.value(1));
    }

    #[test]
    fn min_max_over_strings() {
        let part = strs(&["g", "g", "h"]);
        let vals = strs(&["banana", "apple", "cherry"]);
        let funcs = [
            WindowCall {
                func: WindowFn::Min,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
            WindowCall {
                func: WindowFn::Max,
                values: Some(vals),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            },
        ];
        let out = window(&[part], &[], &funcs, 3).unwrap();
        let mins = out[0].as_any().downcast_ref::<StringArray>().unwrap();
        let maxs = out[1].as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(mins.value(0), "apple");
        assert_eq!(mins.value(1), "apple");
        assert_eq!(mins.value(2), "cherry");
        assert_eq!(maxs.value(0), "banana");
        assert_eq!(maxs.value(2), "cherry");
    }

    #[test]
    fn rank_without_order_is_error() {
        let funcs = [WindowCall {
            func: WindowFn::Rank,
            values: None,
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        assert!(window(&[], &[], &funcs, 3).is_err());
    }

    #[test]
    fn avg_float_partition() {
        let part = strs(&["a", "a", "b"]);
        let vals: ArrayRef = Arc::new(Float64Array::from(vec![1.0, 2.0, 10.0]));
        let funcs = [WindowCall {
            func: WindowFn::Avg,
            values: Some(vals),
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[part], &[], &funcs, 3).unwrap();
        assert_eq!(floats(&out[0]), vec![1.5, 1.5, 10.0]);
    }

    // --- forward_fill / backward_fill ------------------------------------------------

    fn opt_i64s(v: &[Option<i64>]) -> ArrayRef {
        Arc::new(Int64Array::from(v.to_vec()))
    }
    fn opt_ints(a: &ArrayRef) -> Vec<Option<i64>> {
        let x = a.as_any().downcast_ref::<Int64Array>().unwrap();
        (0..x.len())
            .map(|i| (!x.is_null(i)).then(|| x.value(i)))
            .collect()
    }
    fn fill(func: WindowFn, part: &[ArrayRef], ord: ArrayRef, vals: ArrayRef) -> Vec<Option<i64>> {
        let n = vals.len();
        let funcs = [WindowCall {
            func,
            values: Some(vals),
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(part, &[asc(ord)], &funcs, n).unwrap();
        opt_ints(&out[0])
    }

    #[test]
    fn forward_fill_carries_the_last_non_null() {
        let ord = i64s(&[0, 1, 2, 3, 4]);
        let vals = opt_i64s(&[Some(1), None, None, Some(4), None]);
        let got = fill(WindowFn::ForwardFill, &[], ord, vals);
        assert_eq!(got, vec![Some(1), Some(1), Some(1), Some(4), Some(4)]);
    }

    #[test]
    fn backward_fill_carries_the_next_non_null() {
        let ord = i64s(&[0, 1, 2, 3, 4]);
        let vals = opt_i64s(&[None, Some(2), None, None, Some(5)]);
        let got = fill(WindowFn::BackwardFill, &[], ord, vals);
        assert_eq!(got, vec![Some(2), Some(2), Some(5), Some(5), Some(5)]);
    }

    #[test]
    fn leading_nulls_have_nothing_to_carry_and_stay_null() {
        let ord = i64s(&[0, 1, 2]);
        let vals = opt_i64s(&[None, None, Some(3)]);
        assert_eq!(
            fill(WindowFn::ForwardFill, &[], ord.clone(), vals.clone()),
            vec![None, None, Some(3)]
        );
        // ... and symmetrically, trailing nulls under a backward fill.
        let vals = opt_i64s(&[Some(1), None, None]);
        assert_eq!(
            fill(WindowFn::BackwardFill, &[], ord, vals),
            vec![Some(1), None, None]
        );
    }

    #[test]
    fn an_all_null_partition_stays_all_null() {
        let ord = i64s(&[0, 1]);
        let vals = opt_i64s(&[None, None]);
        assert_eq!(
            fill(WindowFn::ForwardFill, &[], ord, vals),
            vec![None, None]
        );
    }

    #[test]
    fn a_fill_never_crosses_a_partition_boundary() {
        // Two series interleaved in arrival order. `b`'s leading null must NOT pick up
        // `a`'s value — that is the bug a naive whole-relation scan would ship.
        let part = strs(&["a", "b", "a", "b"]);
        let ord = i64s(&[0, 0, 1, 1]);
        let vals = opt_i64s(&[Some(10), None, None, Some(20)]);
        let got = fill(WindowFn::ForwardFill, &[part], ord, vals);
        assert_eq!(got, vec![Some(10), None, Some(10), Some(20)]);
    }

    #[test]
    fn the_fill_follows_the_order_key_not_arrival_order() {
        // Rows arrive out of order; the fill must respect ORDER BY t.
        let ord = i64s(&[2, 0, 1]);
        let vals = opt_i64s(&[None, Some(7), None]);
        let got = fill(WindowFn::ForwardFill, &[], ord, vals);
        // t=0 -> 7, t=1 -> 7 (row 2), t=2 -> 7 (row 0).
        assert_eq!(got, vec![Some(7), Some(7), Some(7)]);
    }

    #[test]
    fn a_fill_is_the_identity_where_the_column_is_non_null() {
        let ord = i64s(&[0, 1, 2]);
        let vals = opt_i64s(&[Some(1), Some(2), Some(3)]);
        assert_eq!(
            fill(WindowFn::ForwardFill, &[], ord.clone(), vals.clone()),
            vec![Some(1), Some(2), Some(3)]
        );
        assert_eq!(
            fill(WindowFn::BackwardFill, &[], ord, vals),
            vec![Some(1), Some(2), Some(3)]
        );
    }

    #[test]
    fn fill_is_type_generic() {
        let ord = i64s(&[0, 1, 2]);
        let vals: ArrayRef = Arc::new(StringArray::from(vec![Some("a"), None, Some("c")]));
        let funcs = [WindowCall {
            func: WindowFn::ForwardFill,
            values: Some(vals),
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(ord)], &funcs, 3).unwrap();
        let s = out[0].as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(
            (0..3).map(|i| s.value(i)).collect::<Vec<_>>(),
            vec!["a", "a", "c"]
        );
    }

    /// The parallel bucket path hash-partitions on the PARTITION BY keys, so a fill —
    /// which carries state along a partition — must be identical to the serial kernel.
    #[test]
    fn parallel_matches_serial_for_fills() {
        let n = 600usize;
        let part = i64s(&(0..n as i64).map(|i| i % 40).collect::<Vec<_>>());
        let ord = i64s(
            &(0..n as i64)
                .map(|i| (i * 7 + 13) % 100)
                .collect::<Vec<_>>(),
        );
        // Every third row is null, so each partition has real gaps to carry across.
        let vals = opt_i64s(
            &(0..n as i64)
                .map(|i| (i % 3 != 0).then_some(i * 2 - 5))
                .collect::<Vec<_>>(),
        );
        for func in [WindowFn::ForwardFill, WindowFn::BackwardFill] {
            let funcs = [WindowCall {
                func,
                values: Some(vals.clone()),
                offset: 1,
                frame: None,
                alpha: None,
                half_life: None,
                ignore_nulls: false,
                opts: bc_ir::WindowOpts::default(),
            }];
            let order = [asc(ord.clone())];
            let serial = window_with(
                std::slice::from_ref(&part),
                &order,
                &funcs,
                n,
                usize::MAX,
                None,
            )
            .unwrap();
            let parallel =
                window_with(std::slice::from_ref(&part), &order, &funcs, n, 1, None).unwrap();
            assert_eq!(opt_ints(&serial[0]), opt_ints(&parallel[0]), "{func:?}");
        }
    }

    /// `window()` must route a value function that carries an explicit frame to the
    /// frame-aware path (SQL's default value frame). `last_value` over
    /// `RANGE UNBOUNDED PRECEDING TO CURRENT ROW` with a tied order key is the current
    /// peer group's value, not the whole-partition last (the frameless path).
    #[test]
    fn last_value_with_range_frame_is_running() {
        use crate::window::frame::{Frame, FrameBound, FrameUnit};
        // Order key [10,10,20,20,30]: peer groups {0,1},{2,3},{4}.
        let ord = i64s(&[10, 10, 20, 20, 30]);
        let vals = i64s(&[1, 2, 3, 4, 5]);
        let range_running = Frame {
            unit: FrameUnit::Range,
            start: FrameBound::UnboundedPreceding,
            end: FrameBound::CurrentRow,
        };
        let framed = [WindowCall {
            func: WindowFn::LastValue,
            values: Some(vals.clone()),
            offset: 1,
            frame: Some(range_running),
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out = window(&[], &[asc(ord.clone())], &framed, 5).unwrap();
        assert_eq!(ints(&out[0]), vec![2, 2, 4, 4, 5]);

        // Frameless last_value stays whole-partition (the DataFrame default).
        let frameless = [WindowCall {
            func: WindowFn::LastValue,
            values: Some(vals),
            offset: 1,
            frame: None,
            alpha: None,
            half_life: None,
            ignore_nulls: false,
            opts: bc_ir::WindowOpts::default(),
        }];
        let out2 = window(&[], &[asc(ord)], &frameless, 5).unwrap();
        assert_eq!(ints(&out2[0]), vec![5, 5, 5, 5, 5]);
    }
}
