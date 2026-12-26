//! Tier-0 **streaming** executor: pull morsels through the linear runs, materialize only at
//! breakers.
//!
//! `execute`/`par::exec` are tree-walks that return the full `Vec<RecordBatch>` of **every**
//! node — breaker or not. A `scan → filter → project → join → join` chain therefore holds the
//! scan's output, the filter's output, the project's output, and every join's output in RAM at
//! once. That is the single biggest structural gap to DuckDB, and it is not a tuning problem:
//! at TPC-H sf100 the deep join trees (q3/q4/q5) peak at **133 GB and are OOM-killed**, while
//! DuckDB streams the same queries in a few GB. Projection pushdown already works there, so
//! this is intermediate blow-up, not a wide scan.
//!
//! This module implements the pipeline/breaker model `docs/architecture/internals/execution.md` has
//! documented all along: *"A pipeline is a maximal chain of operators that can run a batch
//! straight through without materializing. A breaker is an operator that has to collect its
//! input."*
//!
//! * **Pipeline operators** — `Scan`, `Filter`, `Project`, `Unnest`, `Unpivot`, `RowId`,
//!   `Limit`, `UNION ALL`, and a hash join's **probe** side — are lazy adapters over their
//!   child's stream. They transform one morsel and yield it. A linear run's peak memory is *one
//!   morsel per stage*, not the whole relation.
//! * **Breakers** — `Aggregate`, `Sort`, `Distinct`, `Window`, `Sample`, `AsofJoin`,
//!   `UNION DISTINCT`, and a hash join's **build** side — collect, because their semantics
//!   require it. They stay breakers *on purpose*: they are the points where the adaptive layer
//!   measures actual cardinalities and re-plans (CLAUDE.md invariant #10, the moat). Streaming
//!   the linear runs *between* them is the whole point; the breakers are not the enemy, the
//!   incidental materialization of everything else was.
//!
//! Several operators get more than a scheduling change, because their kernels already supported
//! better and only the driver was in the way:
//!
//! * **The hash-join probe streams** (`bc_runtime::join::BroadcastProbe`): the build side is
//!   hashed once, then each probe morsel is probed and gathered on its own. This is what
//!   actually kills the q3/q4/q5 OOM — a left-deep chain of joins now threads one morsel
//!   through every probe, holding the (small) build tables and nothing else, instead of
//!   materializing each join's full output to feed the next.
//! * **The aggregate folds incrementally** (`partial` → `combine`): its state is bounded by the
//!   *group count*, not the input size. This is the mergeable algebra (invariant #7) applied to
//!   the one place that was still reading its whole input into RAM first.
//! * **Top-N and a whole-row `DISTINCT` fold the same way** (`stream::folds`): a
//!   `ORDER BY … LIMIT k` keeps `k` rows and a reducing dedup keeps its survivors, so neither
//!   needs the relation it read them from — and both were nonetheless being handed a fully
//!   drained input.
//! * **`UNION ALL` is not a breaker at all** (`stream::union_all`): its result *is* its branches
//!   concatenated, so it yields each branch's morsels in turn once the branches' common column
//!   types are settled from one peeked morsel each.
//!
//! **Identical to the oracle.** This is a new *scheduling* of the same operator semantics —
//! exactly as `par` is to `execute`. It calls the same `ops::` and `bc-runtime` kernels, and it
//! is required to produce the same rows in the same order as [`crate::execute`]. Two facts make
//! that sound rather than hopeful: a morsel is a contiguous, in-order row range, so probing
//! morsels in order emits what slicing the concatenated relation would; and `partial`/`combine`
//! is associative by construction, so folding per morsel finalizes to what one big `partial`
//! would. `stream_matches_the_sequential_oracle` pins it over every operator.

use std::sync::Arc;

use crate::ops;
use crate::InterpError;
use arrow::array::RecordBatch;
use bc_ir::{JoinType, RelOp};

mod breaker;
mod builds;
pub mod chunked;
use chunked::units::LazyScan;
pub use chunked::units::{ScanKeyFilter, UnitSource, LOCATOR};
mod fanout;
mod folds;
mod meter;
mod order;
mod parallel;
mod pipeline;
mod probe_chunks;
mod runtime_filter;
mod union_all;

pub use parallel::{
    execute_streaming_parallel, execute_streaming_parallel_metered,
    execute_streaming_parallel_metered_or_hand_off, execute_streaming_parallel_or_hand_off,
    materializing_aggregate_is_faster, streaming_parallelizes,
};

use breaker::{drain, exec_breaker};
pub(crate) use builds::{
    node_key, prebuild_joins, prebuild_joins_for_chunks, BuildCache, MatCache,
};
pub(crate) use folds::{combine_and_finalize, finalize_partial, fold_partial, fold_partials};
pub(crate) use meter::{Clock, Meter};
pub(crate) use pipeline::limit_stream;
use pipeline::{scan_stream, unit_stream};
use probe_chunks::{PendingProbe, ProbeSlicer};

/// Everything a stream stage needs, in one `Copy` handle so an iterator closure can capture it
/// by value rather than borrowing a struct that has to outlive the stream.
///
/// `sources` differs per worker on the parallel path (each sees its own shard); `cache` and
/// `meter` are shared by all of them.
#[derive(Clone, Copy)]
pub(crate) struct Ctx<'a> {
    sources: &'a [Vec<RecordBatch>],
    cache: &'a BuildCache,
    /// Workers available to a stage that is allowed to fan out. **1 inside a sharded worker**:
    /// its pipeline is already one of `workers` running in a rayon loop, and spawning there would
    /// nest rayon and duplicate work. Only the un-sharded (`fallback`) path passes the real count,
    /// which is exactly where a stage can still be serial and would like not to be.
    workers: usize,
    /// Spine breakers already evaluated, in parallel, over the **unsharded** sources.
    ///
    /// `None` on the sequential path, which materializes its breakers inline. See [`MatCache`].
    mats: Option<&'a MatCache>,
    /// `None` when the caller did not ask for metrics — the counters are not free (an atomic add
    /// and a clock read per morsel), and a query nobody is measuring should not pay for them.
    meter: Option<&'a Meter>,
    /// The memory envelope a breaker's state must stay inside, or `0` for "unbounded".
    ///
    /// The streaming executor's breakers do **not** spill — the out-of-core paths (`agg::spill`,
    /// the external sort, the grace join) live in the materializing executor. Rather than OOM
    /// where that executor would have spilled, a breaker that finds its state over budget stops
    /// and returns [`InterpError::MemoryBudgetExceeded`], and the caller re-runs the query on the
    /// executor that can spill. Streaming keeps the fast, bounded-intermediate path for the
    /// queries it fits, and gives way on the ones it does not — instead of quietly turning a
    /// spill into a crash.
    budget: usize,
    /// Nothing above this stage can observe the order of its output rows, so it may produce them
    /// in any order. Set by an order-insensitive consumer and cleared by every operator that is
    /// not one; see [`order`].
    order_free: bool,
    /// The driving scan read unit by unit instead of from `sources` (see [`UnitSource`]).
    lazy: Option<&'a LazyScan<'a>>,
}

impl<'a> Ctx<'a> {
    pub(crate) fn new(
        sources: &'a [Vec<RecordBatch>],
        cache: &'a BuildCache,
        meter: Option<&'a Meter>,
        budget: usize,
    ) -> Self {
        Self::with_workers(sources, cache, meter, budget, 1)
    }

    /// [`Ctx::new`], for a caller that is *not* itself inside a rayon worker and so may fan out.
    pub(crate) fn with_workers(
        sources: &'a [Vec<RecordBatch>],
        cache: &'a BuildCache,
        meter: Option<&'a Meter>,
        budget: usize,
        workers: usize,
    ) -> Self {
        Self {
            sources,
            cache,
            mats: None,
            meter,
            budget,
            workers,
            order_free: false,
            lazy: None,
        }
    }

    /// This context, with its driving scan read lazily from `lazy`.
    pub(crate) fn with_lazy(mut self, lazy: &'a LazyScan<'a>) -> Self {
        self.lazy = Some(lazy);
        self
    }

    /// This context, with its consumer's order-freedom set to `free`.
    pub(crate) fn with_order_free(mut self, free: bool) -> Self {
        self.order_free = free;
        self
    }

    /// This context, reading the caller's already-materialized spine breakers.
    ///
    /// Threaded rather than rebuilt: a worker must see the *same* materialized relation every
    /// other worker sees, because it was computed once from the unsharded sources and is the very
    /// thing that licenses sharding the spine above it.
    pub(crate) fn with_mats(mut self, mats: Option<&'a MatCache>) -> Self {
        self.mats = mats;
        self
    }

    /// Stop if `needed` bytes of breaker state would exceed the envelope.
    fn check_budget(&self, needed: u64, reason: &'static str) -> Result<(), InterpError> {
        if self.budget > 0 && needed as usize > self.budget {
            return Err(InterpError::MemoryBudgetExceeded {
                needed: needed as usize,
                budget: self.budget,
                reason,
            });
        }
        Ok(())
    }

    /// This node's pre-order `op_id`, when metrics are being collected.
    fn id(&self, plan: &RelOp) -> Option<u32> {
        self.meter.map(|m| m.id(plan))
    }

    /// Record one morsel through a pipeline operator.
    fn morsel(&self, id: Option<u32>, rows_in: u64, out: &RecordBatch, t: std::time::Instant) {
        if let (Some(m), Some(id)) = (self.meter, id) {
            m.morsel(id, rows_in, out, t.elapsed().as_nanos() as u64);
        }
    }

    /// [`Self::morsel`] for a lazy scan, whose pull began when this thread had used `cpu`
    /// nanoseconds. A thread decodes the unit it pulled, so what it did not burn it waited.
    fn scanned(&self, id: Option<u32>, out: &RecordBatch, t: std::time::Instant, cpu: Option<u64>) {
        if let (Some(m), Some(id)) = (self.meter, id) {
            let wall = t.elapsed().as_nanos() as u64;
            m.morsel(id, out.num_rows() as u64, out, wall);
            if let Some(cpu) = cpu {
                let used = crate::rusage::thread_cpu_ns().saturating_sub(cpu);
                m.waited(id, wall.saturating_sub(used));
            }
        }
    }
}

/// A lazily-produced stream of morsels. `Box<dyn Iterator>` rather than a bespoke trait: a
/// pipeline operator *is* an iterator adapter, and Rust's iterators already give the pull-based
/// composition (`map`, `chain`, short-circuit) this executor is made of — for free, and lazily.
pub(crate) type Morsels<'a> = Box<dyn Iterator<Item = Result<RecordBatch, InterpError>> + 'a>;

/// Morsels each paired with the keep mask of a filter left unapplied to it, or `None` where the
/// morsel holds only the rows it means (`pipeline::masked_stream`).
pub(crate) type MaskedMorsels<'a> = Box<
    dyn Iterator<Item = Result<(RecordBatch, Option<arrow::array::BooleanArray>), InterpError>>
        + 'a,
>;

/// Execute `plan` by streaming morsels through its linear runs.
///
/// Returns the same rows, in the same order, as [`crate::execute`] — the sequential oracle.
/// The *final* result is collected (a caller asked for a relation), but nothing *between*
/// operators is, which is the whole point: peak memory is the breakers' state plus one morsel
/// in flight, not the sum of every operator's output.
pub fn execute_streaming(
    plan: &RelOp,
    sources: &[Vec<RecordBatch>],
    budget: usize,
) -> Result<Vec<RecordBatch>, InterpError> {
    let cache = prebuild_joins(plan, sources, None, budget, 1, None)?;
    let ctx = Ctx::new(sources, &cache, None, budget);
    let out: Vec<RecordBatch> = build_with(plan, ctx)?.collect::<Result<_, _>>()?;
    Ok(strip_empties(out))
}

/// [`execute_streaming`], with per-operator metrics. Results are identical; the metrics are a
/// side-channel.
pub fn execute_streaming_metered(
    plan: &RelOp,
    sources: &[Vec<RecordBatch>],
    budget: usize,
) -> Result<(Vec<RecordBatch>, crate::ExecMetrics), InterpError> {
    let m = Meter::new(plan, 1);
    let cache = prebuild_joins(plan, sources, Some(&m), budget, 1, None)?;
    let ctx = Ctx::new(sources, &cache, Some(&m), budget);
    let out: Vec<RecordBatch> = build_with(plan, ctx)?.collect::<Result<_, _>>()?;
    Ok((strip_empties(out), m.finish()))
}

/// Drop the zero-row morsels a filter naturally produces, but keep one if that is *all* there
/// is — a downstream caller (and the oracle) still needs the schema over an empty relation.
pub(crate) fn strip_empties(batches: Vec<RecordBatch>) -> Vec<RecordBatch> {
    if batches.iter().any(|b| b.num_rows() > 0) {
        return batches.into_iter().filter(|b| b.num_rows() > 0).collect();
    }
    batches.into_iter().take(1).collect()
}

/// Compose the stream for `plan`, then apply any runtime join filter placed on its output.
///
/// The filter is attached *outside* [`build_node`] so it lands on the node's finished morsels,
/// after that node's own metrics are recorded — the operator did the work the meter says it
/// did, and what the filter removes is charged to the consumer, not hidden from the producer.
pub(crate) fn build_with<'a>(plan: &'a RelOp, ctx: Ctx<'a>) -> Result<Morsels<'a>, InterpError> {
    let stream = build_node(plan, ctx)?;
    match ctx.cache.filters_for(node_key(plan)) {
        None => Ok(stream),
        Some(filters) => Ok(Box::new(
            stream.map(move |b| runtime_filter::apply(filters, b?)),
        )),
    }
}

/// Compose the stream for `plan`. Pipeline operators wrap their child lazily; breakers drain it.
fn build_node<'a>(plan: &'a RelOp, ctx: Ctx<'a>) -> Result<Morsels<'a>, InterpError> {
    // An already-materialized spine breaker is a leaf: yield what it produced. Checked before the
    // match, so it wins over every arm below — including the breaker arm that would otherwise
    // re-execute this subtree once per worker, and (crucially) over any arm that would execute it
    // against this worker's *shard*. Metrics are not re-recorded: the run that filled the cache
    // was metered, and counting it again in every worker would inflate the very cardinalities
    // Kyber learns from.
    let key = node_key(plan);
    if let Some(batches) = ctx
        .mats
        .and_then(|m| m.get(&key))
        .or_else(|| ctx.cache.probe_leaf(key))
    {
        let batches = Arc::clone(batches);
        let n = batches.len();
        return Ok(Box::new((0..n).map(move |i| Ok(batches[i].clone()))));
    }

    // Only these hand their consumer's order-freedom on: a filter, a projection and a join's two
    // sides keep their input's order one-for-one, and the aggregate and the sort decide their
    // child's for themselves (`breaker`). Everything else observes its input's order -- a
    // `LIMIT`, a row id, a window -- so its inputs are not free, whatever its consumer is.
    let ctx = match plan {
        RelOp::Filter { .. }
        | RelOp::Project { .. }
        | RelOp::HashJoin { .. }
        | RelOp::Aggregate { .. }
        | RelOp::Sort { .. } => ctx,
        _ => ctx.with_order_free(false),
    };
    let id = ctx.id(plan);
    match plan {
        RelOp::Scan { source_id } if ctx.lazy.is_some_and(|l| l.source_id == *source_id) => {
            let lazy = ctx.lazy.expect("guarded above");
            // The runtime join filters `build_with` applies to this scan's output, handed to the
            // reader too so it can test them before decoding the rest of each row. A reader that
            // does then emits fewer rows than the relation holds, so the scan is marked the way
            // the operators above a filter are: its count is not the relation's cardinality.
            let keys = ctx
                .cache
                .filters_for(node_key(plan))
                .map(runtime_filter::scan_keys)
                .unwrap_or_default();
            if let (false, Some(m), true) =
                (keys.is_empty(), ctx.meter, lazy.src.drops_refuted_rows())
            {
                m.mark_runtime_filtered(plan);
            }
            let timed = ctx.meter.is_some() && lazy.src.may_wait();
            let mut units = unit_stream(lazy.src, lazy.units.clone(), keys);
            Ok(Box::new(std::iter::from_fn(move || {
                // Around the pull: reading and decoding the unit is the scan's work.
                let t = std::time::Instant::now();
                let cpu = timed.then(crate::rusage::thread_cpu_ns);
                let b = units.next()?;
                if let Ok(b) = &b {
                    ctx.scanned(id, b, t, cpu);
                }
                Some(b)
            })))
        }
        RelOp::Scan { source_id } => {
            let batches = ctx
                .sources
                .get(*source_id)
                .ok_or(InterpError::UnknownSource {
                    source_id: *source_id,
                    available: ctx.sources.len(),
                })?;
            Ok(Box::new(scan_stream(batches).map(move |b| {
                let t = std::time::Instant::now();
                let b = b?;
                // A scan's rows in and out are the same rows — it produces them.
                ctx.morsel(id, b.num_rows() as u64, &b, t);
                Ok(b)
            })))
        }

        // ---- linear pipeline operators: one morsel in, one morsel out --------------------
        // Filter and Project stay on the interpreter here, and that is a measured choice rather
        // than an oversight: wiring the Tier-1 JIT into this path (compile once per operator on
        // the first morsel, reuse across the rest) was tried and measured 1.01x over TPC-H in an
        // interleaved A/B, with five queries slower. Arrow's compare/boolean kernels are already
        // SIMD, so a scalar Cranelift loop has nothing to win on these predicates, and the real
        // cost on this path is in the joins and aggregates rather than the scalar expressions.
        // `par.rs` still compiles, which is where the fused-pipeline shapes make it pay.
        // Compiling only an `AND` of cheap comparisons, shared by every shard, also lost: TPC-H
        // q6 slower (`ab-jit` in `benchmarks/BENCHMARK_RESULTS.md`).
        RelOp::Filter { input, predicate } => pipeline::filter_stream(input, predicate, id, ctx),

        RelOp::Project { input, exprs } => {
            let child = build_with(input, ctx)?;
            Ok(Box::new(child.map(move |b| {
                let b = b?;
                let rows_in = b.num_rows() as u64;
                let t = std::time::Instant::now();
                let out = ops::project_batch(&b, exprs)?;
                ctx.morsel(id, rows_in, &out, t);
                Ok(out)
            })))
        }

        RelOp::Unnest {
            input,
            column,
            alias,
            outer,
            index_alias,
        } => {
            let child = build_with(input, ctx)?;
            // Sliced, because an unnest *multiplies* rows: a morsel of thousand-element lists is
            // 16 million output rows in one batch, built whole before anything downstream sees it.
            // The slice is sized from the measured fan-out, so a column of one-element lists pays
            // one extra call and nothing else. See `fanout`.
            Ok(fanout::fanout_stream(child, move |b| {
                let rows_in = b.num_rows() as u64;
                let t = std::time::Instant::now();
                let out = ops::unnest_batch(b, column, alias, *outer, index_alias.as_deref())?;
                ctx.morsel(id, rows_in, &out, t);
                Ok(out)
            }))
        }

        // A *fractional* sample keeps a row iff a seeded hash of its values falls under the
        // fraction — a per-row predicate, so it is a pipeline operator, not a breaker. The
        // sequential oracle already treats it exactly this way (`lib.rs`: it maps
        // `sample_batch` over each batch independently and records it as streaming, while
        // only the fixed-`n` arm is a breaker), so this is the same kernel on the same
        // per-batch boundary — a scheduling change, not a second semantics.
        //
        // A *fixed-count* sample (`n = Some(k)`) is NOT included: it keeps the k
        // smallest-hash rows of the WHOLE relation, so a per-morsel draw would keep k rows
        // from every morsel — a different sample, not a faster one. It stays deferred.
        RelOp::Sample {
            input,
            fraction,
            seed,
            n: None,
        } => {
            let child = build_with(input, ctx)?;
            let (fraction, seed) = (*fraction, *seed);
            Ok(Box::new(child.map(move |b| {
                let b = b?;
                let rows_in = b.num_rows() as u64;
                let t = std::time::Instant::now();
                let out = ops::sample_batch(&b, fraction, seed)?;
                ctx.morsel(id, rows_in, &out, t);
                Ok(out)
            })))
        }

        RelOp::Unpivot {
            input,
            index,
            on,
            variable_name,
            value_name,
        } => {
            let child = build_with(input, ctx)?;
            // Sliced for the same reason as the unnest above, with a fan-out that happens to be
            // known — one output row per `on` column — but measured rather than restated, so
            // there is one mechanism here and not two.
            Ok(fanout::fanout_stream(child, move |b| {
                let rows_in = b.num_rows() as u64;
                let t = std::time::Instant::now();
                let out = ops::unpivot_batch(b, index, on, variable_name, value_name)?;
                ctx.morsel(id, rows_in, &out, t);
                Ok(out)
            }))
        }

        RelOp::RowId {
            input,
            alias,
            offset,
        } => {
            let child = build_with(input, ctx)?;
            // Row ids are a running sequence over the *relation*, so the counter carries across
            // morsels; the kernel is the same one, handed one morsel at a time.
            let mut seen: i64 = 0;
            Ok(Box::new(child.map(move |b| {
                let b = b?;
                let rows_in = b.num_rows() as i64;
                let t = std::time::Instant::now();
                let out = ops::materialize(&ops::add_row_ids(&[b], alias, *offset + seen)?)?;
                seen += rows_in;
                ctx.morsel(id, rows_in as u64, &out, t);
                Ok(out)
            })))
        }

        RelOp::Limit { input, n, offset } => {
            let child = build_with(input, ctx)?;
            // The one operator whose streaming form changes *complexity*, not just memory: it
            // stops pulling once it has `n` rows, so `LIMIT 10` over a billion-row scan reads ten
            // rows' worth of morsels instead of the billion the materializing path read before
            // throwing them away.
            let limited = limit_stream(child, *n, *offset);
            Ok(Box::new(limited.map(move |b| {
                let b = b?;
                let t = std::time::Instant::now();
                ctx.morsel(id, b.num_rows() as u64, &b, t);
                Ok(b)
            })))
        }

        // A `UNION ALL` is its branches concatenated, so it is a pipeline operator: yield each
        // branch's morsels in turn and hold none of them. The oracle returns the whole
        // concatenation as one `Vec`, which is what this used to inherit by deferring to it.
        // `build_union_all` declines (`None`) when the branch types cannot be settled from one
        // peeked morsel each, and the breaker path below answers those — see `union_all`.
        RelOp::Union {
            inputs,
            distinct: false,
        } => match union_all::build_union_all(inputs, ctx, id)? {
            Some(stream) => Ok(stream),
            None => Ok(Box::new(exec_breaker(plan, ctx)?.into_iter().map(Ok))),
        },

        // ---- the hash join: build once, stream the probe --------------------------------
        RelOp::HashJoin {
            left,
            left_keys,
            right_keys,
            join_type,
            output,
            strategy,
            ..
        } => build_join(
            plan, left, left_keys, right_keys, *join_type, output, *strategy, ctx,
        ),

        // ---- breakers: collect, because the semantics require it -------------------------
        _ => {
            let out = exec_breaker(plan, ctx)?;
            Ok(Box::new(out.into_iter().map(Ok)))
        }
    }
}

/// A hash join: probe the (already-hashed, shared) build side with the probe side's morsels.
///
/// The build table comes from [`prebuild_joins`], so it is hashed exactly once no matter how many
/// workers probe it. Falling back is safe and silent — a join type or key shape `BroadcastProbe`
/// cannot serve per morsel keeps the materialized path, which is what the oracle does anyway.
#[allow(clippy::too_many_arguments)]
fn build_join<'a>(
    plan: &'a RelOp,
    left: &'a RelOp,
    left_keys: &'a [String],
    right_keys: &'a [String],
    join_type: JoinType,
    output: &'a [bc_ir::JoinOutputCol],
    strategy: bc_ir::JoinStrategy,
    ctx: Ctx<'a>,
) -> Result<Morsels<'a>, InterpError> {
    let id = ctx.id(plan);
    let fallback = |probe: Morsels<'a>, build: &[RecordBatch]| {
        materialized_join_from(
            id, probe, left_keys, right_keys, join_type, output, strategy, build, ctx,
        )
    };
    let Some(prepared) = ctx.cache.get(&node_key(plan)) else {
        // No prepared build side: the build relation had no batches at all (not even a schema).
        // The oracle owns what a join against nothing yields.
        let probe = build_with(left, ctx)?;
        return fallback(probe, &[]);
    };

    let Some(table) = prepared.probe.as_ref() else {
        // `Right`/`Full`, a build past the cache-radix cliff, or a key shape the per-morsel probe
        // cannot serve. `spine_is_shardable` refuses to shard through such a join, so reaching
        // here means the *whole plan* took the un-sharded path — which is right (sharding would
        // re-join the entire build in every worker) but leaves the probe side serial. It is the
        // one relation still on one core in TPC-H q4 (`orders SEMI lineitem`: 1.5M orders scanned
        // and filtered to 57k). Run it across the workers instead; we are not inside a rayon loop
        // here, exactly because this join stopped the sharding.
        if ctx.workers > 1 {
            // Both caches go with it. The probe subtree holds joins whose build sides `ctx.cache`
            // already contains (`collect_builds` descends the probe spine) and possibly a spine
            // breaker `ctx.mats` already evaluated; re-entering without them re-executes every one
            // of those, which is invisible in the result and doubles the work.
            let batches = parallel::run_reusing(
                left,
                ctx.sources,
                ctx.workers,
                ctx.meter,
                ctx.budget,
                Some(ctx.cache),
                ctx.mats,
                None,
                None,
            )?;
            return fallback(
                Box::new(batches.into_iter().map(Ok)),
                std::slice::from_ref(&prepared.side),
            );
        }
        let probe = build_with(left, ctx)?;
        return fallback(probe, std::slice::from_ref(&prepared.side));
    };

    // Peek one morsel to settle the probe's key shape and the output schema. Every morsel of a
    // relation shares a schema, so one look answers both for all of them — and, crucially, it
    // lets a shape the table cannot serve **fall back** rather than error. A query `execute`
    // answers must never be one `execute_streaming` refuses; that would be a divergence, not an
    // optimization. The peeked morsel is pushed back onto the front of the stream, so nothing is
    // consumed twice or lost.
    let mut probe = build_with(left, ctx)?;
    let Some(first) = probe.next().transpose()? else {
        return fallback(
            Box::new(std::iter::empty()),
            std::slice::from_ref(&prepared.side),
        );
    };

    let first_keys = ops::columns_by_name(&first, left_keys)?;
    if !table.accepts(&first_keys) {
        let rest: Morsels<'a> = Box::new(std::iter::once(Ok(first)).chain(probe));
        return fallback(rest, std::slice::from_ref(&prepared.side));
    }

    let out_schema = ops::join_output_schema(&first, &prepared.side, output)?;
    let stream = std::iter::once(Ok(first)).chain(probe);
    let side = &prepared.side;

    // One probe morsel does NOT imply one output morsel: a join *multiplies* rows, and a
    // high-fan-out one multiplies them a lot. Against a build side holding `f` rows per key, a
    // 16,384-row probe morsel yields `16,384 x f` output rows, and emitting that as a single
    // `RecordBatch` is what broke the streaming executor's constant-memory property — measured at
    // 13.1 GB for a cartesian join over two 20,000-row tables. It is not a cartesian-only
    // problem: an ordinary equi-join on a skewed key with 100,000 build-side duplicates does the
    // same. So the *output* is morselized, not the input, and the probe emits as many morsels as
    // its fan-out requires. `ops::remorselize`'s doc comment names this exact hazard for
    // unnest/unpivot; a join is the operator that multiplies rows most.
    let mut pending: Option<PendingProbe> = None;
    // The probe morsel currently being consumed, and how far into it we have got. A morsel is
    // probed in slices, not whole, so the *index* buffers stay morsel-scale too — output
    // morselization alone bounds the gathered batch but not the two `u32` arrays behind it.
    let mut current: Option<(RecordBatch, usize)> = None;
    let mut slicer = ProbeSlicer::new();
    let mut source = stream;
    Ok(Box::new(std::iter::from_fn(move || {
        loop {
            // Drain the morsel being emitted before pulling another from the probe side.
            if let Some(p) = pending.as_mut() {
                match p.next_chunk(side, output, &out_schema) {
                    Some(Ok((out, rows_in))) => {
                        if let (Some(m), Some(id)) = (ctx.meter, id) {
                            // `rows_in` is the *probe* side only, and `rows_build` the build side
                            // — the split the metric contract requires, so a join's fan-out
                            // (`rows_out / rows_in`) means what Kyber thinks it means. It is
                            // carried by the FIRST chunk of a morsel and zero thereafter, so
                            // chunking cannot inflate the input count; `rows_out` accumulates
                            // across chunks, which is what it should do. The build side was
                            // recorded where it was hashed (`builds::prepare_build`).
                            m.morsel(id, rows_in, &out, p.take_elapsed());
                        }
                        return Some(Ok(out));
                    }
                    Some(Err(e)) => return Some(Err(e)),
                    None => pending = None,
                }
                continue;
            }

            // Pull a fresh morsel only once the previous one has been probed to its end.
            let (morsel, offset) = match current.take() {
                Some(pair) => pair,
                None => match source.next()? {
                    Ok(m) => (m, 0),
                    Err(e) => return Some(Err(e)),
                },
            };
            let remaining = morsel.num_rows() - offset;
            let take = slicer.slice_rows().min(remaining);
            // Slicing costs a `RecordBatch` rebuild (cheap, `Arc`-shared buffers), so skip it
            // when the slice *is* the whole morsel — the steady state for any join whose fan-out
            // is 1, which is most of them.
            let slice = if offset == 0 && take == morsel.num_rows() {
                morsel.clone()
            } else {
                morsel.slice(offset, take)
            };
            if offset + take < morsel.num_rows() {
                current = Some((morsel, offset + take));
            }

            let t = std::time::Instant::now();
            let probe_keys = match ops::columns_by_name(&slice, left_keys) {
                Ok(k) => k,
                Err(e) => return Some(Err(e)),
            };
            // `accepts` vetted this relation's key shape above, so the probe is infallible from
            // here — the `expect` documents an invariant, not a hope.
            let idx = table
                .probe(&probe_keys)
                .expect("accepts() vetted this relation's key shape");
            // What this slice actually fanned out to sizes the next one.
            slicer.observe(take, idx.left.len());
            pending = Some(PendingProbe::new(slice, idx, t.elapsed().as_nanos() as u64));
        }
    })))
}

/// The oracle's join: materialize the probe side and join once. Used whenever the per-morsel
/// probe cannot serve the shape — a fallback, never a divergence.
#[allow(clippy::too_many_arguments)]
fn materialized_join_from<'a>(
    id: Option<u32>,
    probe: Morsels<'a>,
    left_keys: &'a [String],
    right_keys: &'a [String],
    join_type: JoinType,
    output: &'a [bc_ir::JoinOutputCol],
    strategy: bc_ir::JoinStrategy,
    build_batches: &[RecordBatch],
    ctx: Ctx<'a>,
) -> Result<Morsels<'a>, InterpError> {
    let probe_batches = drain(probe)?;
    let t = Clock::start(ctx.meter, ctx.workers);
    let (Ok(probe_side), Ok(build_side)) = (
        ops::materialize(&probe_batches),
        ops::materialize(build_batches),
    ) else {
        // A side with no batches at all (not even a schema) — the oracle yields nothing.
        return Ok(Box::new(std::iter::empty()));
    };
    let rows_in = probe_side.num_rows() as u64;
    let held = crate::batch_bytes(std::slice::from_ref(&probe_side));
    // The build side was recorded where it was collected (`builds::JoinBuild::note`).
    let note = |out: &[RecordBatch]| {
        if let (Some(m), Some(id)) = (ctx.meter, id) {
            m.breaker(id, rows_in, 0, held + crate::batch_bytes(out), out, &t);
        }
    };
    // `ops::join_batches`, NOT a parallel join — even though this arm has already materialized
    // both sides and running it on one core is a real cost (it is ~55% of TPC-H q4). Two parallel
    // joins sit right beside it and **neither is order-safe here**, which is what this executor's
    // contract requires: the same rows in the same *order* as `crate::execute`, because a `LIMIT`
    // over a semi join would otherwise keep different rows on different executors.
    //
    // `join_partitioned` buckets by `rayon::current_num_threads()` where `join_batches`'s radix
    // buckets by `radix_parts(build_rows)`, so it emits the same rows in a different order.
    // Swapping it in measured q3 120→34.5 ms and q4 169→120 ms and was reverted for exactly that.
    //
    // `join_par::broadcast_join` — build once, probe contiguous row ranges, concatenate in range
    // order — looks like the order-preserving one this arm has been waiting for, and it is not.
    // It agrees with the sequential join almost everywhere, which is the trap:
    // `join_par::tests::broadcast_matches_the_sequential_join_where_the_order_is_defined` measures
    // all four join types at four sizes and finds exactly one disagreement in the regime this arm
    // runs in. A semi join over a build past `RADIX_MIN_BUILD_ROWS_BROADCAST` is the one shape
    // that reaches here at all (`Admission::admits` declines semi/anti only above that ceiling),
    // and it is the one shape where `hash_join_indices` flips to `semi_anti_swapped` — building
    // the small probe side and marking it — so its order is the *build* walk's, not the probe's.
    // A 150,000-row build agrees and a 2,200,000-row one does not, so a test sized below the
    // ceiling certifies a swap that breaks `stream_oracle::a_semi_join_with_a_huge_build_matches_the_oracle`.
    // Measured, then reverted, on 2026-09-12; the smaller test came first and said it was safe.
    //
    // Making this parallel means making it order-preserving **in the swapped-build regime**, not
    // just parallel.
    //
    // The exception is a join whose output order nothing above it can see (`order`): a
    // `COUNT(*)` over it, or a grouped aggregate sorted on every group key. The order this arm
    // protects is then unobservable, and the partitioned join runs the same rows on every core
    // — built on whichever side is smaller (`join_par::order_free_swap_pays`).
    let out = if ctx.order_free && ctx.workers > 1 {
        let parts = crate::join_par::join_partitioned_order_free(
            probe_side, build_side, left_keys, right_keys, join_type, output, strategy,
        )?;
        // One batch, as the serial arm emits, for the reason given below.
        match ops::materialize_opt(&parts)? {
            Some(one) => one,
            None => {
                note(&[]);
                return Ok(Box::new(std::iter::empty()));
            }
        }
    } else {
        ops::join_batches(
            &probe_side,
            &build_side,
            left_keys,
            right_keys,
            join_type,
            output,
            strategy,
        )?
    };
    note(std::slice::from_ref(&out));
    // Emitted whole, deliberately, even though it can be relation-sized.
    //
    // Splitting it into morsels here looks like the tidy thing to do — everything downstream is
    // written against morsels — and it is a trap. The consumer of this stream is very often
    // *another* join's fallback, or a sort, and both begin by `ops::materialize`-ing what they are
    // given: handed one batch that is a no-op, handed N slices of it that is a full concatenating
    // copy of the whole relation. On a chain of joins each link pays that copy, which is how a
    // TPC-H q5 that streams in a few GB was measured at 99 GB and OOM-killed.
    //
    // The one consumer that genuinely wants morsels — the aggregate, which folds them across the
    // pool — slices this itself, at zero copy, in `fold_partial_parallel`.
    Ok(Box::new(std::iter::once(Ok(out))))
}
