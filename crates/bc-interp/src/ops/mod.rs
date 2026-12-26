//! Per-batch / per-side operator primitives shared by the sequential reference
//! executor (`crate::execute`) and the parallel executor (`crate::par`).
//!
//! Keeping the actual operator logic here — and having both executors call it —
//! is what guarantees the parallel path computes exactly what the sequential
//! oracle does (asserted by a Rust test and by the differential suite). The
//! executors differ only in *scheduling* (sequential vs rayon + hash-shuffle),
//! never in operator semantics.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BooleanArray, Int64Array, RecordBatch, UInt64Array};
use arrow::buffer::NullBuffer;
use arrow::compute::SortOptions;
use arrow::compute::{filter_record_batch, lexsort_to_indices, SortColumn};
use arrow::datatypes::{DataType, Field, Schema};
use bc_ir::{
    AggFunc, AggregateItem, FrameBound, FrameUnits, ProjectionItem, SortKey, WindowFn, WindowFrame,
    WindowFunc,
};
use bc_runtime::agg::{self, AggCall};
use bc_runtime::window::frame as window_frame;
use bc_runtime::window::{self, WindowCall};

use crate::error::InterpError;

mod byte_sort;
mod external_sort;
mod joins;
mod materialize;
mod mixed_spill;
mod morsel;
mod project_field;
mod quantile_spill;
mod radix_sort;
mod repartition;
mod reshape;
mod run_sort;
mod sample_sort;
mod window_stream;
pub(crate) use external_sort::{
    external_merge_sort, external_sort_to_final_store, DEFAULT_RUN_TARGET_BYTES,
};
pub(crate) use joins::{
    asof_join_batches, asof_whole_input, columns_by_name, gather_join_output,
    gather_join_output_with, join_batches, join_batches_with, join_output_schema, join_top_n,
    key_indices, map_join_type, range_join_batches, range_join_indices,
};
pub(crate) use materialize::{materialize, materialize_opt};
pub(crate) use mixed_spill::try_bounded_mixed_spill;
pub(crate) use morsel::{morselize_par, remorselize, sliced_batch_bytes};
pub(crate) use quantile_spill::{
    try_bounded_distinct_spill, try_bounded_histogram_spill, try_bounded_mode_spill,
    try_bounded_quantile_spill,
};
pub(crate) use repartition::{partition_morsels, partition_morsels_by_index_salted};
pub(crate) use reshape::{
    add_row_ids, sample_batch, sample_n_batches, unnest_batch, unpivot_batch,
};
pub(crate) use sample_sort::parallel_sort_batch;
pub(crate) use window_stream::{
    streamable as window_streamable, window_streaming, StreamSpill, MIN_CHUNK_BYTES,
};

// --- filter / project --------------------------------------------------------

/// A compiled expression (JIT fast path), or `None` to use the interpreter.
/// `CompiledExpr` is `Send + Sync`, so this is shared across rayon workers.
pub(crate) type Jit = Option<std::sync::Arc<bc_codegen::CompiledExpr>>;

/// Compile `expr` once for an operator using `sample` as a representative batch.
/// Returns `None` if the expression is outside the JIT's supported subset — the
/// interpreter then handles it. (Compiling once and reusing across morsels is
/// what makes the JIT win; a per-morsel compile would lose to the interpreter.)
///
/// Memoized process-wide on `(expr, schema, simd)` — the compile is a pure function of those,
/// so a query shape pays Cranelift once rather than once per `execute_plan` call. That matters
/// most where `execute_plan` is itself the loop body: the per-batch streaming path and the
/// per-operator UDF path.
pub(crate) fn try_compile(expr: &bc_expr::Expr, sample: &RecordBatch) -> Jit {
    bc_codegen::compile_expr_cached(expr, sample, bc_arrow::SimdOverride::default())
}

/// Evaluate an expression, using the compiled fast path when available and
/// falling back to the interpreter for batches the JIT can't handle (e.g. one
/// that contains nulls in a referenced column).
fn eval_jit(jit: &Jit, expr: &bc_expr::Expr, batch: &RecordBatch) -> Result<ArrayRef, InterpError> {
    if let Some(compiled) = jit {
        if let Ok(arr) = compiled.eval(batch) {
            return Ok(arr);
        }
    }
    Ok(expr.eval(batch)?)
}

/// Filter with no compiled predicate and no cross-morsel ordering state.
///
/// This is what the sequential oracle uses. It stays on the *static* conjunct order
/// deliberately: the oracle's job is to be the reference every other path is checked
/// against, and a reference that carries adaptive state is a worse reference even when the
/// adaptation cannot change its answer (which, for the conjuncts of an `AND`, it cannot).
pub(crate) fn filter_batch(
    batch: &RecordBatch,
    predicate: &bc_expr::Expr,
) -> Result<RecordBatch, InterpError> {
    filter_batch_jit(batch, predicate, &None, None)
}

/// Filter using a pre-compiled predicate when possible, and a measured conjunct order when
/// the caller keeps one per operator.
pub(crate) fn filter_batch_jit(
    batch: &RecordBatch,
    predicate: &bc_expr::Expr,
    jit: &Jit,
    order: Option<&bc_expr::ConjunctOrder>,
) -> Result<RecordBatch, InterpError> {
    // NB: short-circuiting an all-true / all-false mask here (Arc-clone / empty slice
    // instead of the gather) was measured and does NOT pay off: at the 16,384-row morsel
    // granularity `filter_record_batch`'s copy is L2-resident, and mask evaluation plus
    // rayon scheduling dominate. It only added a `true_count` pass to every morsel.
    Ok(filter_record_batch(
        batch,
        &filter_mask_jit(batch, predicate, jit, order)?,
    )?)
}

/// The columns `group_keys` and `aggregates` read, by name; names may repeat.
pub(crate) fn read_columns<'a>(
    group_keys: &'a [ProjectionItem],
    aggregates: &'a [AggregateItem],
) -> Vec<&'a str> {
    let mut read = Vec::new();
    for key in group_keys {
        key.expr.collect_columns(&mut read);
    }
    for a in aggregates {
        let ordering = a.order_by.iter().map(|k| &k.expr);
        for e in a.input.iter().chain(&a.input2).chain(ordering) {
            e.collect_columns(&mut read);
        }
    }
    read
}

/// `batch` with only the columns `read` names, in `batch`'s own order; `batch` whole when `read`
/// names none of them, so a bare `count(*)` keeps a batch that carries its row count.
pub(crate) fn narrow(batch: &RecordBatch, read: &[&str]) -> Result<RecordBatch, InterpError> {
    let schema = batch.schema();
    let keep: Vec<usize> = (0..schema.fields().len())
        .filter(|&i| read.contains(&schema.field(i).name().as_str()))
        .collect();
    if keep.is_empty() || keep.len() == schema.fields().len() {
        return Ok(batch.clone());
    }
    Ok(batch.project(&keep)?)
}

/// `morsel`'s rows `keep` selects, with only the columns in `read` ([`narrow`]).
///
/// A gather copies every column it keeps, and the columns only a predicate reads -- a
/// `drop_nulls` subset, a string a filter compares -- are often ones the aggregate never does.
/// `drop_nulls(["l_discount", "l_shipmode"])` under a global `count`/`sum` spent most of its
/// profile gathering `l_shipmode`'s strings for nothing to read.
pub(crate) fn gather_read(
    morsel: &RecordBatch,
    keep: &BooleanArray,
    read: &[&str],
) -> Result<RecordBatch, InterpError> {
    Ok(filter_record_batch(&narrow(morsel, read)?, keep)?)
}

/// The keep mask [`filter_batch_jit`] gathers by — what a stacked filter needs *before* the
/// gather, so the next filter's mask can be ANDed onto it and the rows gathered once.
///
/// May carry nulls; `filter_record_batch` reads a null as "drop", and so must any consumer.
pub(crate) fn filter_mask_jit(
    batch: &RecordBatch,
    predicate: &bc_expr::Expr,
    jit: &Jit,
    order: Option<&bc_expr::ConjunctOrder>,
) -> Result<BooleanArray, InterpError> {
    // A conjunctive predicate the JIT did not take whole gets its conjuncts
    // short-circuited: the cheap one runs at full width, the rest only over the rows
    // it kept (`bc_expr::Expr::short_circuit_filter_mask`, which owns the argument for
    // why that is the same mask). Gated on `jit.is_none()` because a fully compiled
    // predicate is already a single fused pass with no intermediate mask to save —
    // splitting it would trade the better fast path for the lesser one. The mask is
    // interchangeable with the one below, so both feed the same gather.
    if jit.is_none() {
        if let Some(mask) = predicate.short_circuit_filter_mask_with(batch, order)? {
            return Ok(mask);
        }
    }
    let mask = eval_jit(jit, predicate, batch)?;
    mask.as_any()
        .downcast_ref::<BooleanArray>()
        .cloned()
        .ok_or_else(|| InterpError::NonBooleanPredicate {
            got: mask.data_type().to_string(),
        })
}

/// `live AND predicate` for a filter stacked on one whose mask `live` (null-free) has not
/// been applied yet, or `None` when the outer predicate must instead see the gathered rows —
/// see [`bc_expr::Expr::filter_mask_within`] for when that is.
///
/// A compiled predicate is evaluated at full width, as `filter_batch_jit` would evaluate it,
/// so the JIT keeps the whole of its fast path.
pub(crate) fn filter_mask_within(
    batch: &RecordBatch,
    predicate: &bc_expr::Expr,
    jit: &Jit,
    order: Option<&bc_expr::ConjunctOrder>,
    live: &BooleanArray,
) -> Result<Option<BooleanArray>, InterpError> {
    if let Some(compiled) = jit {
        if !predicate.is_infallible_predicate(&batch.schema()) || live.true_count() == 0 {
            return Ok(None);
        }
        let Ok(mask) = compiled.eval(batch) else {
            return Ok(predicate.filter_mask_within(batch, live, order)?);
        };
        let Some(mask) = mask.as_any().downcast_ref::<BooleanArray>() else {
            return Ok(None);
        };
        return Ok(Some(arrow::compute::and(live, &truthy(mask))?));
    }
    Ok(predicate.filter_mask_within(batch, live, order)?)
}

/// A mask with its nulls read as `false`, which is how `filter_record_batch` reads them.
pub(crate) fn truthy(mask: &BooleanArray) -> BooleanArray {
    match mask.nulls() {
        Some(nulls) => BooleanArray::new(mask.values() & nulls.inner(), None),
        None => mask.clone(),
    }
}

pub(crate) fn project_batch(
    batch: &RecordBatch,
    exprs: &[ProjectionItem],
) -> Result<RecordBatch, InterpError> {
    let jits: Vec<Jit> = exprs.iter().map(|_| None).collect();
    project_batch_jit(batch, exprs, &jits)
}

/// Project using pre-compiled expressions (one `Jit` per output column).
pub(crate) fn project_batch_jit(
    batch: &RecordBatch,
    exprs: &[ProjectionItem],
    jits: &[Jit],
) -> Result<RecordBatch, InterpError> {
    let mut fields = Vec::with_capacity(exprs.len());
    let mut columns = Vec::with_capacity(exprs.len());
    for (item, jit) in exprs.iter().zip(jits) {
        let array = eval_jit(jit, &item.expr, batch)?;
        fields.push(project_field::output_field(item, &array, batch));
        columns.push(array);
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

// --- aggregation -------------------------------------------------------------

pub(crate) fn agg_funcs(aggregates: &[AggregateItem]) -> Vec<agg::AggFunc> {
    aggregates.iter().map(map_agg_func).collect()
}

/// Compile `expr` only if it is a *computed* expression worth JIT-ing. A bare
/// `Col` is skipped: the interpreter evaluates it as a zero-copy `Arc` clone, while
/// a compiled column would pay a compile cost and materialize a fresh buffer — a
/// loss. Returns `None` (interpreter) for bare columns and anything outside the
/// JIT subset; `Some` for compiled arithmetic/comparison/etc.
pub(crate) fn try_compile_computed(expr: &bc_expr::Expr, sample: &RecordBatch) -> Jit {
    match expr {
        bc_expr::Expr::Col { .. } => None,
        _ => try_compile(expr, sample),
    }
}

/// Per-operator compiled expressions for an [`Aggregate`](bc_ir::RelOp::Aggregate):
/// the group keys and each aggregate's value / ordering inputs. Compiled once from a
/// sample batch and reused across every morsel's partial aggregation (the compile
/// cost amortizes exactly as it does for Filter/Project). `CompiledExpr` is
/// `Send + Sync`, so this is shared across rayon workers.
pub(crate) struct AggJit {
    group: Vec<Jit>,
    input: Vec<Jit>,
    input2: Vec<Jit>,
    /// How many of the expressions above were JIT *candidates* — everything except a bare
    /// `Col`, which [`try_compile_computed`] declines on purpose because the interpreter
    /// evaluates it as a zero-copy `Arc` clone.
    ///
    /// Kept because a `None` in the vectors above is ambiguous: it means both "the JIT
    /// declined this expression" and "there was nothing here to compile". Reporting a
    /// backend from the `None`s alone would tag an aggregate over bare columns — which is
    /// most of TPC-H — as having fallen back, when in fact it never had a candidate.
    candidates: usize,
    /// For aggregate `i`, the earlier aggregate whose input expression is the *same* one —
    /// so it is evaluated once and shared instead of twice.
    ///
    /// `min(e)` and `max(e)` over one expression is an ordinary shape and a costly one when
    /// `e` is computed: each aggregate's input is evaluated independently over every morsel,
    /// so a `CASE` feeding both is built, materialized and thrown away twice. TPC-H q21 reaches
    /// the executor with exactly that pair — the `<>`-EXISTS decorrelation emits
    /// `min(CASE WHEN late THEN suppkey END)` beside `max(` the same `)` — and over 60M rows
    /// the duplicate pass measured **+68 ms per conditional aggregate** against a plain one.
    ///
    /// Matched on the expression's `Debug` rendering, which is derived and therefore
    /// structural. That is a *conservative* equality in the direction that matters: two
    /// expressions rendering identically are the same expression, so sharing their value is
    /// sound, and anything it fails to match is simply evaluated twice as before. It is
    /// computed **once per operator** here, never per morsel, because rendering an expression
    /// for every morsel would cost more than the evaluation it saves.
    input_alias: Vec<Option<usize>>,
}

impl AggJit {
    /// The expression backend this aggregate ran on, by the same rule `par::backend_tag`
    /// applies to filter and project: `"jit"` when every candidate compiled, `"interp"`
    /// when none did (including the common case of having no candidates at all), and
    /// `"interp+jit"` for a mix.
    pub(crate) fn backend_tag(&self) -> &'static str {
        let compiled = self
            .group
            .iter()
            .chain(self.input.iter())
            .chain(self.input2.iter())
            .filter(|j| j.is_some())
            .count();
        match (compiled, self.candidates) {
            (0, _) => "interp",
            (c, n) if c >= n => "jit",
            _ => "interp+jit",
        }
    }
}

/// Whether `expr` is an expression the JIT would even be offered — i.e. not a bare `Col`.
fn is_jit_candidate(expr: &bc_expr::Expr) -> bool {
    !matches!(expr, bc_expr::Expr::Col { .. })
}

/// Compile the group-key and aggregate-input expressions once, using `sample` as a
/// representative batch. Computed expressions (`GROUP BY a + b`, `SUM(price * qty)`)
/// get the JIT fast path; bare columns and unsupported expressions stay on the
/// interpreter (see [`try_compile_computed`]).
/// Which earlier aggregate shares each aggregate's input expression — see [`AggJit::input_alias`].
///
/// An aggregate with no input (`count(*)`) aliases nothing, and neither does one carrying an
/// `input2` (`arg_min`/`arg_max`): its value array is paired with an ordering key, and the two
/// are only interchangeable when both match, which is not worth modelling for a shape that does
/// not repeat in practice.
fn input_aliases(aggregates: &[AggregateItem]) -> Vec<Option<usize>> {
    let keys: Vec<Option<String>> = aggregates
        .iter()
        .map(|a| match (&a.input, &a.input2) {
            (Some(e), None) => Some(format!("{e:?}")),
            _ => None,
        })
        .collect();
    keys.iter()
        .enumerate()
        .map(|(i, k)| {
            let k = k.as_ref()?;
            (0..i).find(|&j| keys[j].as_ref() == Some(k))
        })
        .collect()
}

pub(crate) fn compile_agg(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    sample: &RecordBatch,
) -> AggJit {
    AggJit {
        input_alias: input_aliases(aggregates),
        group: group_keys
            .iter()
            .map(|k| try_compile_computed(&k.expr, sample))
            .collect(),
        input: aggregates
            .iter()
            .map(|a| {
                a.input
                    .as_ref()
                    .and_then(|e| try_compile_computed(e, sample))
            })
            .collect(),
        input2: aggregates
            .iter()
            .map(|a| {
                a.input2
                    .as_ref()
                    .and_then(|e| try_compile_computed(e, sample))
            })
            .collect(),
        candidates: group_keys
            .iter()
            .map(|k| &k.expr)
            .chain(aggregates.iter().filter_map(|a| a.input.as_ref()))
            .chain(aggregates.iter().filter_map(|a| a.input2.as_ref()))
            .filter(|e| is_jit_candidate(e))
            .count(),
    }
}

/// Partition-local partial aggregation of one batch (interpreter only — the
/// sequential oracle and callers without a compiled plan).
/// The shared body of partial aggregation: evaluate the group keys and each aggregate's
/// input(s), then hand them to `agg::partial`. The *only* thing the interpreter and the JIT
/// differ on is how a single expression is evaluated, so that is the one thing passed in —
/// `eval_group`/`eval_input`/`eval_input2` receive `(aggregate_index, expr)`. Keeping the
/// assembly here rather than in two twin functions is what makes invariant #6 (interp and
/// JIT are bit-for-bit identical) structural rather than a promise: there is one way to
/// build the `Partial`, and the two callers cannot drift apart on grouping, on the
/// arg_min/arg_max ordering key, or on the row count.
/// A group key that is a bare column holding dictionary codes, as it stands.
///
/// Evaluating the column would decode every row first (`Expr::Col` decodes at the leaf), and
/// grouping needs only the codes: `agg::partial` groups on them and reports each group decoded.
/// Such a column reaches an aggregate only from a scan that kept it encoded for this
/// (`bc_interp::dictionary_group_keys`); the FFI boundary decodes every other.
fn dictionary_column(batch: &RecordBatch, expr: &bc_expr::Expr) -> Option<ArrayRef> {
    let bc_expr::Expr::Col { name } = expr else {
        return None;
    };
    batch
        .column_by_name(name)
        .filter(|column| matches!(column.data_type(), DataType::Dictionary(..)))
        .cloned()
}

/// The group-key columns and the aggregate calls a partial over `batch` reads.
fn eval_partial_inputs(
    batch: &RecordBatch,
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    mut eval_group: impl FnMut(usize, &bc_expr::Expr) -> Result<ArrayRef, InterpError>,
    mut eval_input: impl FnMut(usize, &bc_expr::Expr) -> Result<ArrayRef, InterpError>,
    mut eval_input2: impl FnMut(usize, &bc_expr::Expr) -> Result<ArrayRef, InterpError>,
    input_alias: &[Option<usize>],
) -> Result<(Vec<ArrayRef>, Vec<AggCall>), InterpError> {
    let group_arrays: Vec<ArrayRef> = group_keys
        .iter()
        .enumerate()
        .map(|(i, k)| match dictionary_column(batch, &k.expr) {
            Some(column) => Ok(column),
            None => eval_group(i, &k.expr),
        })
        .collect::<Result<_, _>>()?;
    let mut calls = Vec::with_capacity(aggregates.len());
    // One array per *distinct* input expression, indexed by the aggregate that first evaluated
    // it. Sharing an `ArrayRef` is sound because an evaluation is a pure function of the batch:
    // the second aggregate would have produced an identical array.
    let mut evaluated: Vec<Option<ArrayRef>> = vec![None; aggregates.len()];
    for (i, item) in aggregates.iter().enumerate() {
        let values = match &item.input {
            Some(expr) => Some(
                match input_alias.get(i).copied().flatten() {
                    Some(j) => evaluated[j].clone(),
                    None => None,
                }
                .map_or_else(|| eval_input(i, expr), Ok)?,
            ),
            None => None,
        };
        evaluated[i] = values.clone();
        // The ordering key for arg_min/arg_max (the aggregate's second input), or an ordered
        // `list_agg`'s encoded order keys.
        let key = if !item.order_by.is_empty() {
            Some(encode_agg_order_keys(batch, item)?)
        } else {
            match &item.input2 {
                Some(expr) => Some(eval_input2(i, expr)?),
                None => None,
            }
        };
        calls.push(AggCall::with_key(map_agg_func(item), values, key));
    }
    Ok((group_arrays, calls))
}

/// An ordered `list_agg`'s `ORDER BY` keys for `batch`, row-encoded into one sortable column.
///
/// Evaluated on the interpreter in both the interpreted and the JIT partial: the keys only feed
/// an encoding, and one evaluation path is what keeps the two partials identical by
/// construction. Each key is normalized the way every sort in the engine normalizes it
/// ([`normalize_sort_key`]), so an ordered aggregate ranks `-0.0`, NaN and an all-null key
/// exactly as `ORDER BY` does. Any other aggregate carrying keys is refused rather than
/// silently computed unordered.
fn encode_agg_order_keys(
    batch: &RecordBatch,
    item: &AggregateItem,
) -> Result<ArrayRef, InterpError> {
    if !matches!(item.func, AggFunc::ListAgg) {
        return Err(bc_runtime::RuntimeError::OrderByNotSupported {
            func: map_agg_func(item).name().to_string(),
        }
        .into());
    }
    let keys = item
        .order_by
        .iter()
        .map(|k| {
            Ok((
                normalize_sort_key(k.expr.eval(batch)?),
                SortOptions {
                    descending: k.descending,
                    nulls_first: k.nulls_first,
                },
            ))
        })
        .collect::<Result<Vec<_>, InterpError>>()?;
    Ok(agg::encode_order_keys(&keys)?)
}

pub(crate) fn eval_partial(
    batch: &RecordBatch,
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
) -> Result<agg::Partial, InterpError> {
    let (keys, calls) = eval_partial_inputs(
        batch,
        group_keys,
        aggregates,
        |_, e| e.eval(batch).map_err(Into::into),
        |_, e| e.eval(batch).map_err(Into::into),
        |_, e| e.eval(batch).map_err(Into::into),
        &input_aliases(aggregates),
    )?;
    Ok(agg::partial(&keys, &calls, batch.num_rows())?)
}

/// Partial aggregation using the per-operator compiled expressions ([`compile_agg`]).
/// Identical result to [`eval_partial`] — the JIT is bit-for-bit with the
/// interpreter and falls back per batch where it can't apply.
pub(crate) fn eval_partial_jit(
    batch: &RecordBatch,
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
) -> Result<agg::Partial, InterpError> {
    let (keys, calls) = eval_partial_inputs_jit(batch, group_keys, aggregates, jit)?;
    Ok(agg::partial(&keys, &calls, batch.num_rows())?)
}

/// [`eval_partial_inputs`] through the operator's compiled expressions.
fn eval_partial_inputs_jit(
    batch: &RecordBatch,
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
) -> Result<(Vec<ArrayRef>, Vec<AggCall>), InterpError> {
    eval_partial_inputs(
        batch,
        group_keys,
        aggregates,
        |i, e| eval_jit(&jit.group[i], e, batch),
        |i, e| eval_jit(&jit.input[i], e, batch),
        |i, e| eval_jit(&jit.input2[i], e, batch),
        &jit.input_alias,
    )
}

/// [`eval_partial_jit`] over only the rows `keep` selects, without gathering them out first
/// (`agg::partial_masked`). Every group key and aggregate input is evaluated over the whole
/// batch, so an error here may come from a rejected row: a caller retries over the gathered rows,
/// which raises exactly what the gathered evaluation raises.
pub(crate) fn eval_partial_jit_masked(
    batch: &RecordBatch,
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    jit: &AggJit,
    keep: &BooleanArray,
) -> Result<agg::Partial, InterpError> {
    let (keys, calls) = eval_partial_inputs_jit(batch, group_keys, aggregates, jit)?;
    Ok(agg::partial_masked(&keys, &calls, batch.num_rows(), keep)?)
}

/// Assemble the output batch from finalized group + aggregate columns.
pub(crate) fn build_agg_batch(
    group_keys: &[ProjectionItem],
    aggregates: &[AggregateItem],
    group_columns: &[ArrayRef],
    agg_columns: &[ArrayRef],
) -> Result<RecordBatch, InterpError> {
    let mut fields = Vec::with_capacity(group_keys.len() + aggregates.len());
    let mut columns = Vec::with_capacity(group_keys.len() + aggregates.len());
    for (item, col) in group_keys.iter().zip(group_columns) {
        fields.push(Field::new(&item.alias, col.data_type().clone(), true));
        columns.push(col.clone());
    }
    for (item, col) in aggregates.iter().zip(agg_columns) {
        fields.push(Field::new(&item.alias, col.data_type().clone(), true));
        columns.push(col.clone());
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// Resolve a `DISTINCT ON`'s plan-level key names and ordering into what the runtime takes:
/// a batch that carries every ordering column, the key column indices, and the ordering as
/// `(column index, options)`.
///
/// The runtime compares the ordering while gathering rows, so the ordering has to be *in* the
/// batch to survive the gather. An ordering term that is already a plain column reference is
/// used where it sits and nothing is appended — the common `order_by="ts"` case, whose batch
/// comes back unchanged. Only a computed term (`order_by=col("a") + col("b")`) is evaluated and
/// appended, and the caller then narrows the result back to the input's columns.
///
/// The one place the plan and runtime representations meet, so the sequential oracle, the
/// parallel executor and the spill path cannot disagree about which columns a dedup keys on or
/// where its ordering puts nulls. `SortOptions` is built from the IR's own flags rather than
/// arrow's `default()`, whose `nulls_first` is `true` where SQL's `ORDER BY` puts nulls last.
pub(crate) fn distinct_on_widen(
    batch: &RecordBatch,
    keys: &[String],
    order: &[SortKey],
) -> Result<(RecordBatch, Vec<usize>, Vec<agg::OrderKey>), InterpError> {
    let schema = batch.schema();
    let key_idx = keys
        .iter()
        .map(|k| {
            schema
                .index_of(k)
                .map_err(|_| InterpError::DistinctUnknownColumn(k.clone()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut fields: Vec<Field> = schema.fields().iter().map(|f| f.as_ref().clone()).collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
    let mut ord = Vec::with_capacity(order.len());
    for (j, key) in order.iter().enumerate() {
        let options = SortOptions {
            descending: key.descending,
            nulls_first: key.nulls_first,
        };
        if let bc_expr::Expr::Col { name } = &key.expr {
            if let Ok(i) = schema.index_of(name) {
                ord.push((i, options));
                continue;
            }
        }
        let arr = key.expr.eval(batch)?;
        fields.push(Field::new(
            format!("__bc_distinct_order_{j}"),
            arr.data_type().clone(),
            true,
        ));
        ord.push((columns.len(), options));
        columns.push(arr);
    }
    if columns.len() == batch.num_columns() {
        return Ok((batch.clone(), key_idx, ord));
    }
    let wide = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)?;
    Ok((wide, key_idx, ord))
}

/// Deduplicate the merged partials of an all-column group-by into distinct rows.
pub(crate) fn distinct_partial(batch: &RecordBatch) -> Result<agg::Partial, InterpError> {
    let keys: Vec<ArrayRef> = batch.columns().to_vec();
    Ok(agg::partial(&keys, &[], batch.num_rows())?)
}

/// Deduplicate whole rows across `batches` in parallel, as the same *multiset* of unique rows
/// the serial [`distinct_partial`] oracle produces (DISTINCT's group order is unspecified). The
/// streaming executor otherwise handed DISTINCT to the single-threaded oracle.
///
/// A single dense-integer key takes the presence-bitmap fast path ([`agg::distinct_dense`]).
/// Otherwise this is a mergeable dedup: dedup each batch into a `Partial` in parallel, then
/// `combine` the partials into the global distinct set. It stays fast across the whole
/// cardinality range — a low-cardinality key yields tiny per-batch partials that merge in one
/// cheap pass (no per-core hash-partition of millions of rows), a high-cardinality key
/// parallelizes both the per-batch dedup and the combine — so it never regresses the few-groups
/// case the way an unconditional hash-partition would.
pub(crate) fn parallel_distinct(batches: &[RecordBatch]) -> Result<Vec<RecordBatch>, InterpError> {
    use rayon::prelude::*;
    if let Some(out) = agg::distinct_dense(batches)? {
        return Ok(vec![out]);
    }
    // ONE PARTIAL PER WORKER, NOT PER MORSEL — when the shape says it pays.
    //
    // A dedup is a `GROUP BY` with no aggregate, and the grouped aggregate stopped hashing per
    // 16,384-row morsel some time ago: the streaming executor folds each *shard* into one
    // partial and `agg_par::chunked_partials` does the same for the materializing one, because
    // the merge inheriting `morsels x groups` rows is what dominates. This still built a table
    // per morsel, so `DISTINCT` paid a merge the aggregate had already stopped paying — and
    // doing *less* work cost more than doing more: on 6 M rows of one string column, adding a
    // `count(*)` to the same grouping ran **1.44x-1.58x faster** at 100, 10,000 and 1,000,000
    // distinct values, purely because the aggregate folded per worker and the dedup did not.
    //
    // The choice is the aggregate's rule rather than a second one, asked in `agg_par::decide`'s
    // own order: only when a morsel's partial does **not** already collapse its rows
    // (`width_from_sample`) is chunking even considered, and then only when the
    // `workers x groups` partial rows are smaller than the relation being concatenated
    // (`chunking_pays`). Both halves are load-bearing — consulting the second alone regressed
    // *both* ends of the range, 8.5 ms -> 10.0 ms at 100 groups (where the per-morsel merge is
    // already trivial, so the concatenation is pure copying) and 54.6 ms -> 61.1 ms at
    // 1,000,000 (where a near-unique key builds worker tables that dedup almost nothing).
    // In the band between, 10,000 groups over 6 M rows, it is **30.7 ms -> 18.4 ms**.
    //
    // The partials are the same partials — `distinct_partial` over a contiguous run of the same
    // rows, in the same order — so `combine` and the first-seen representatives are unchanged.
    // This is invariant #7's `partial` computed over a bigger unit, and nothing else.
    let threads = rayon::current_num_threads().max(1);
    let total_rows: usize = batches.iter().map(|b| b.num_rows()).sum();
    let sample = distinct_partial(&batches[0])?;
    let groups = crate::agg_par::groups_from_sample(
        std::slice::from_ref(&sample),
        batches[0].num_rows(),
        1,
        total_rows,
    );
    let does_not_reduce = crate::agg_par::width_from_sample(
        std::slice::from_ref(&sample),
        batches[0].num_rows(),
        1,
        total_rows,
    )
    .is_some();
    let partials: Vec<agg::Partial> = if batches.len() > 1
        && does_not_reduce
        && crate::agg_par::chunking_pays(threads, groups, total_rows)
    {
        let per = batches.len().div_ceil(threads).max(1);
        let schema = batches[0].schema();
        batches
            .par_chunks(per)
            .map(|chunk| match chunk {
                // One morsel is already contiguous; concatenating it copies for nothing.
                [only] => distinct_partial(only),
                many => {
                    let joined = arrow::compute::concat_batches(&schema, many)?;
                    distinct_partial(&joined)
                }
            })
            .collect::<Result<_, InterpError>>()?
    } else {
        // The sample is the first morsel's partial, so it is kept rather than recomputed.
        let mut all = vec![sample];
        all.par_extend(
            batches[1..]
                .par_iter()
                .map(distinct_partial)
                .collect::<Result<Vec<_>, InterpError>>()?,
        );
        all
    };
    let combined = agg::combine(&partials, &[])?;
    Ok(vec![RecordBatch::try_new(
        batches[0].schema(),
        combined.group_columns,
    )?])
}

/// The sequential oracle for a keyed dedup: one whole row per distinct key.
///
/// Deliberately the simplest correct statement of the operator — materialize, resolve the
/// ordering, take the per-key minimum — with none of [`parallel_distinct_on`]'s pre-reduce or
/// key partitioning. That is what makes it the thing the other paths are checked against.
pub(crate) fn distinct_on_batches(
    batches: &[RecordBatch],
    keys: &[String],
    order: &[SortKey],
) -> Result<RecordBatch, InterpError> {
    // Only *no input* is `EmptyAggregateInput`. Mapping every error onto it reported an
    // empty relation as the cause of a schema mismatch or an offset overflow.
    let combined = materialize_opt(batches)?.ok_or(InterpError::EmptyAggregateInput)?;
    let ncols = combined.num_columns();
    let (wide, key_idx, ord) = distinct_on_widen(&combined, keys, order)?;
    let out = agg::distinct_on(&wide, &key_idx, &ord)?;
    Ok(match out.num_columns() == ncols {
        true => out,
        // A computed ordering was appended to compare on; drop it from the result.
        false => out.project(&(0..ncols).collect::<Vec<_>>())?,
    })
}

/// [`parallel_distinct`] for a key *subset*: one whole row per dedup key, across cores.
///
/// The in-memory half of every keyed dedup — the `par` executor's operator arm, the streaming
/// breaker and the shard-parallel driver all reduce through here, so there is one statement of
/// how the widening, the reduction and the narrowing fit together. Only the out-of-core path
/// (`crate::distinct_on_spill`) differs, and only in where the buckets live.
pub(crate) fn parallel_distinct_on(
    batches: &[RecordBatch],
    keys: &[String],
    order: &[SortKey],
) -> Result<Vec<RecordBatch>, InterpError> {
    use rayon::prelude::*;
    let Some(first) = batches.first() else {
        return Ok(Vec::new());
    };
    let ncols = first.num_columns();
    // Widen every morsel identically, so the ordering columns sit at the same indices in all of
    // them and travel with their rows through the reduction's gathers.
    let wide: Vec<RecordBatch> = batches
        .par_iter()
        .map(|b| distinct_on_widen(b, keys, order).map(|(b, _, _)| b))
        .collect::<Result<_, InterpError>>()?;
    let (_, key_idx, ord) = distinct_on_widen(first, keys, order)?;
    let out = agg::distinct_on_parts(&wide, &key_idx, &ord, rayon::current_num_threads().max(1))?;
    if wide[0].num_columns() == ncols {
        return Ok(out);
    }
    // A computed ordering was appended to compare on; drop it from the result.
    let keep: Vec<usize> = (0..ncols).collect();
    Ok(out
        .iter()
        .map(|b| b.project(&keep))
        .collect::<Result<_, _>>()?)
}

fn map_agg_func(item: &AggregateItem) -> agg::AggFunc {
    match item.func {
        AggFunc::CountStar => agg::AggFunc::CountStar,
        AggFunc::Count => agg::AggFunc::Count,
        AggFunc::CountDistinct => agg::AggFunc::CountDistinct,
        AggFunc::Sum => agg::AggFunc::Sum,
        AggFunc::Min => agg::AggFunc::Min,
        AggFunc::Max => agg::AggFunc::Max,
        AggFunc::Mean => agg::AggFunc::Mean,
        AggFunc::Var => agg::AggFunc::Var,
        AggFunc::Stddev => agg::AggFunc::Stddev,
        AggFunc::Median => agg::AggFunc::Median,
        // The fraction rides at full precision (median is the 0.5 default); a permille here
        // once turned `quantile(x, 0.1234)` into the 0.123 quantile.
        AggFunc::Quantile => agg::AggFunc::Quantile(
            agg::Fraction::new(item.param.unwrap_or(0.5)),
            item.interpolation.unwrap_or_default(),
        ),
        // The keys are what make the list ordered; without them it is the arrival-order form.
        AggFunc::ListAgg if !item.order_by.is_empty() => agg::AggFunc::ListAggOrdered,
        AggFunc::ListAgg => agg::AggFunc::ListAgg,
        AggFunc::BoolAnd => agg::AggFunc::BoolAnd,
        AggFunc::BoolOr => agg::AggFunc::BoolOr,
        AggFunc::ApproxCountDistinct => agg::AggFunc::ApproxCountDistinct,
        AggFunc::ApproxQuantile => {
            agg::AggFunc::ApproxQuantile(agg::Fraction::new(item.param.unwrap_or(0.5)))
        }
        AggFunc::Mode => agg::AggFunc::Mode,
        // The contiguity fraction rides `param`, exactly as the quantile does; the default
        // is 0.5, so a plan that omits it asks for N50/L50.
        AggFunc::NLength => {
            agg::AggFunc::NLength((item.param.unwrap_or(0.5) * 1000.0).round() as u16)
        }
        AggFunc::LCount => {
            agg::AggFunc::LCount((item.param.unwrap_or(0.5) * 1000.0).round() as u16)
        }
        AggFunc::AuN => agg::AggFunc::AuN,
        AggFunc::ArgMin => agg::AggFunc::ArgMin,
        AggFunc::ArgMax => agg::AggFunc::ArgMax,
        AggFunc::Product => agg::AggFunc::Product,
        AggFunc::BitAnd => agg::AggFunc::BitAnd,
        AggFunc::BitOr => agg::AggFunc::BitOr,
        AggFunc::BitXor => agg::AggFunc::BitXor,
        AggFunc::CovarPop => agg::AggFunc::CovarPop,
        AggFunc::CovarSamp => agg::AggFunc::CovarSamp,
        AggFunc::Corr => agg::AggFunc::Corr,
        AggFunc::Skewness => agg::AggFunc::Skewness,
        AggFunc::Kurtosis => agg::AggFunc::Kurtosis,
        AggFunc::Histogram => agg::AggFunc::Histogram,
        AggFunc::AnyValue => agg::AggFunc::AnyValue,
        AggFunc::Entropy => agg::AggFunc::Entropy,
        AggFunc::Mad => agg::AggFunc::Mad,
        // The same full-precision fraction as `Quantile`.
        AggFunc::QuantileDisc => {
            agg::AggFunc::QuantileDisc(agg::Fraction::new(item.param.unwrap_or(0.5)))
        }
        // `k` is a count, not a fraction, so it rides `param` unscaled.
        AggFunc::ApproxTopK => agg::AggFunc::ApproxTopK(item.param.unwrap_or(1.0).round() as u16),
        AggFunc::KurtosisPop => agg::AggFunc::KurtosisPop,
        AggFunc::KahanSum => agg::AggFunc::KahanSum,
        AggFunc::ArgMinNull => agg::AggFunc::ArgMinNull,
        AggFunc::ArgMaxNull => agg::AggFunc::ArgMaxNull,
        AggFunc::SkewnessPop => agg::AggFunc::SkewnessPop,
        AggFunc::Modes => agg::AggFunc::Modes,
    }
}

// --- sort / limit / materialize ---------------------------------------------

/// Normalize an evaluated sort-key column so arrow's order-based kernels rank it the way
/// the engine does. Two independent corrections, both needed before *any* ordering kernel.
///
/// **An all-`Null`-typed key.** A sort key that evaluates to the `Null` type (an all-null
/// column, e.g. a `from_pydict` column that is entirely `None`) has no natural order, and
/// `lexsort_to_indices` / `RowConverter` reject it outright — turning `ORDER BY <all-null
/// col>` into a hard error on a path DuckDB executes fine. Such a key is all-equal, so it
/// must contribute *nothing* to the ordering: substitute a constant (all-equal) column, and
/// ties fall through to the following keys and the trailing row-index tie-break — exactly
/// DuckDB's "order by the remaining keys". The asc/desc/nulls-first flags on the key are then
/// irrelevant (a constant sorts identically under any of them).
///
/// **A float key.** Arrow's ordering kernels rank floats on the **raw** bits
/// (`f64::total_cmp`), which ranks a *negative* NaN below `-inf` while a positive one ranks
/// above `+inf`, and splits `-0.0` from `0.0`. So `ORDER BY f` put a `-NaN` **first** where
/// DuckDB puts every NaN last, and where the engine's own `MIN`/`MAX`/`=` rank it greatest —
/// `ORDER BY x DESC LIMIT 1` and `max(x)` disagreed on the same column. That is not an exotic
/// input: on x86 `0.0/0.0` and `sqrt(-1)` both *produce* a negative NaN, so `SELECT x/y AS r
/// ... ORDER BY r` reaches it with ordinary data. `bc_arrow::canon_float_array` folds `-0.0`
/// into `0.0` and every NaN into one, so the same kernels compute the engine's relation.
/// Only the *key* is canonicalized; the sort then gathers the original rows, so a `-NaN` in
/// is still a `-NaN` out — the ordering is corrected without rewriting the user's data.
///
/// Applied at every sort-key eval site so the serial, parallel sample-sort, radix, top-N, and
/// spilling merge paths all agree — they route through here, so they cannot drift apart.
/// (`bc-runtime`'s `keys::canonicalize_float_keys` is the sibling for grouping/join keys.)
pub(crate) fn normalize_sort_key(arr: ArrayRef) -> ArrayRef {
    if matches!(arr.data_type(), DataType::Null) {
        Arc::new(Int64Array::from(vec![0i64; arr.len()]))
    } else if let Some(narrow) = decimal_as_unscaled_i64(&arr) {
        narrow
    } else {
        // A float key is canonicalized so the ordering kernels rank it the way the engine's
        // float identity says — see the doc comment above.
        bc_arrow::canon_float_array(&arr)
    }
}

/// A `Decimal128` sort key as its **unscaled** integers, when every value fits an `i64`.
///
/// Every fast sort path here -- the single-key radix, the multi-key packer, the parallel
/// sample-sort's routing, the top-N heap -- dispatches on the key's type, and none of them knew
/// `Decimal128`, so a decimal key fell through to the comparator sort on one core. Measured on
/// TPC-H `lineitem` as `dbgen` writes it (`l_extendedprice DECIMAL(15,2)`, 6M rows): **3.6 s**
/// for `ORDER BY l_extendedprice`, where DuckDB takes 0.19 s and the same column as `Float64`
/// sorts in ~40 ms. Money is decimal in almost every warehouse schema, so this is not an edge.
///
/// One column has one scale, so its unscaled integers order exactly as its values do -- the
/// reinterpretation changes the representation, never the order. It is *not* arrow's
/// `Decimal128 -> Int64` cast, which divides by the scale and would merge values that differ
/// only in their fractional digits. As with the float canonicalization above, only the key is
/// rewritten: the sort gathers the original rows, so the output is still the user's decimal
/// column.
///
/// The decision is made on the **type alone**: a precision of 18 or less always fits an
/// `i64`, and a wider one never narrows. It must not depend on the values, because the key of
/// each batch is normalized separately and the consumers combine them: the parallel top-N
/// concatenates per-shard keys, the spilling merge encodes every run with the converter built
/// from the first batch, and an ordered `array_agg` compares row-encoded keys from different
/// batches by `memcmp`. Admitting a wide column whose values happened to fit gave one batch an
/// `Int64` key and the next a `Decimal128` key, which failed the concatenation outright and
/// silently misordered the aggregate. A `DECIMAL(38, _)` key therefore keeps the comparator
/// path even when every value would fit.
fn decimal_as_unscaled_i64(arr: &ArrayRef) -> Option<ArrayRef> {
    let DataType::Decimal128(precision, _) = arr.data_type() else {
        return None;
    };
    if *precision > 18 {
        return None;
    }
    let dec = arr
        .as_any()
        .downcast_ref::<arrow::array::Decimal128Array>()?;
    let values: Vec<i64> = dec.values().iter().map(|v| *v as i64).collect();
    Some(Arc::new(Int64Array::new(
        values.into(),
        dec.nulls().cloned(),
    )))
}

/// Sort a single (already-materialized) batch by the given keys.
pub(crate) fn sort_batch(
    batch: &RecordBatch,
    keys: &[SortKey],
    limit: Option<usize>,
) -> Result<RecordBatch, InterpError> {
    if batch.num_rows() == 0 {
        return Ok(batch.clone());
    }
    let indices = sort_indices(batch, keys, limit)?;
    take_batch(batch, &indices)
}

/// The permutation that sorts `batch` by `keys` (the first `limit` rows for a top-N). Shared
/// by the serial [`sort_batch`] and the [`parallel_sort_batch`] gather so both order rows
/// identically — the parallel path only parallelizes the *take*, never the comparison.
fn sort_indices(
    batch: &RecordBatch,
    keys: &[SortKey],
    limit: Option<usize>,
) -> Result<arrow::array::UInt32Array, InterpError> {
    // SINGLE-KEY top-N: take the stable full-sort permutation and keep its first `limit`.
    //
    // That routes through the single-key fast paths in [`sort_indices_of`] (the stable string
    // permutation builder, the integer/temporal radix) instead of the multi-column
    // `lexsort_to_indices` the row-index tie-break below forces — which RowConverter-encodes
    // EVERY row just to keep `limit` of them. On a 6M-row `ORDER BY <utf8> LIMIT 100` that
    // encode *was* the operator: the plain full sort of the same column measured ~7x faster
    // than the "top-N" it was supposed to beat. Both paths produce the same stable order (ties
    // resolve to input order), so the first `limit` rows are identical either way — this only
    // changes how they are found. Multi-key top-N keeps the partial `lexsort` below, where the
    // `limit` genuinely buys an O(n log k) partial sort.
    if let (Some(k), 1) = (limit, keys.len()) {
        let vals: Vec<ArrayRef> = keys
            .iter()
            .map(|key| key.expr.eval(batch))
            .collect::<Result<_, _>>()?;
        let full = sort_indices_of(&vals, keys)?;
        let n = k.min(full.len());
        return Ok(full.slice(0, n));
    }
    let indices = if limit.is_some() {
        // A `limit` makes this a top-N: arrow returns only the first `limit` indices via a
        // *partial* sort (far cheaper than fully sorting then slicing) — but that partial
        // sort is UNSTABLE, so which tied rows survive and in what order is arbitrary and
        // input-size-dependent. That makes single-node and the distributed range-sort (whose
        // per-bucket reduce runs this same top-N over a differently-sized slice) disagree on
        // ties. Append the original row position as a final ascending tie-break key: ties now
        // resolve to input order, so the top-N is deterministic and identical to a stable
        // sort-then-slice — single-node == every partitioning. One extra unique key over the
        // same O(n log k) partial sort; the radix/parallel fast paths are full-sort only.
        let mut sort_columns = eval_sort_columns(batch, keys)?;
        // NB: a row-encoded partial sort was tried here and does NOT pay. Arrow's
        // `partial_sort` keeps a bounded region of size `limit` (O(n log limit)) and barely
        // touches the tail, while the encode pass is O(n) in row *width* whatever the limit
        // is; selecting the limit-th encoded row and sorting the prefix measured 0.60x to
        // 0.66x at every limit tried. Multi-key top-N keeps arrow's path — see
        // `bc_arrow::row_sort`, which declines to offer a limited form for this reason.
        let row_index = Arc::new(UInt64Array::from_iter_values(0..batch.num_rows() as u64));
        sort_columns.push(SortColumn {
            values: row_index,
            options: Some(SortOptions {
                descending: false,
                nulls_first: false,
            }),
        });
        lexsort_to_indices(&sort_columns, limit)?
    } else {
        let vals: Vec<ArrayRef> = keys
            .iter()
            .map(|k| k.expr.eval(batch))
            .collect::<Result<_, _>>()?;
        return sort_indices_of(&vals, keys);
    };
    Ok(indices)
}

/// The permutation that sorts already-evaluated key columns — the full-sort core of
/// [`sort_indices`], split out so the parallel sample-sort can evaluate each key once over
/// the whole batch and reuse the arrays per range.
pub(crate) fn sort_indices_of(
    vals: &[ArrayRef],
    keys: &[SortKey],
) -> Result<arrow::array::UInt32Array, InterpError> {
    // An all-null `Null`-typed key has no natural order (arrow's kernels reject it) and is
    // all-equal anyway; substitute a constant so it contributes nothing to the ordering.
    let coerced: Vec<ArrayRef> = vals.iter().cloned().map(normalize_sort_key).collect();
    let vals: &[ArrayRef] = &coerced;
    if let ([k], [v]) = (keys, vals) {
        // Single-key *full* sort uses a stable specialized path per key type (string / radix)
        // rather than the general multi-column `lexsort`; anything neither handles falls
        // through to the stable lexsort path below.
        let opts = SortOptions {
            descending: k.descending,
            nulls_first: k.nulls_first,
        };
        // A byte key — `Utf8`/`LargeUtf8`/`Binary`/`LargeBinary`/`FixedSizeBinary` — sorts
        // through the stable permutation builder: arrow's `sort_to_indices` leaves ties in an
        // arbitrary, input-size-dependent order, which would make the parallel sample-sort's
        // per-range results disagree with this sequential oracle. Ties resolve to input order
        // instead — deterministic, and the same guarantee the radix path already gives
        // fixed-width keys. A key narrow enough to pack into one `u64` word sorts by radix in
        // there too, so a short byte key is `O(n)` rather than `O(n log n)`.
        if let Some(idx) = byte_sort::stable_sort_indices_bytes(v, opts) {
            return Ok(idx);
        }
        // Radix fast path on a fixed-width integer/temporal key: O(n) vs the comparison
        // sort's O(n log n), producing the identical relation.
        if let Some(idx) = radix_sort::radix_sort_indices(v, opts) {
            return Ok(idx);
        }
        // Any other single key (boolean, decimal, a NaN-bearing float the radix declines)
        // has no stable specialized path. Arrow's `sort_to_indices` is UNSTABLE, so its tie
        // order is arbitrary and input-size-dependent — which makes the serial oracle, the
        // per-range parallel sample-sort, and the per-run external merge sort disagree on
        // rows equal on the key. Fall through to the general lexsort path below, which
        // appends an ascending row-index tie-break: ties resolve to input order, the same
        // stability the radix/string single-key paths guarantee. (Not the specialized arrow
        // primitive, but this type is off the fast path anyway.)
    }
    let options = sort_options(keys);
    // Composite radix fast path: when every key is an integer or a temporal and their *measured*
    // value ranges fit one `u64` between them, the whole tuple becomes a single order-preserving
    // integer and the sort is a counting sort over it — no row encoding, no comparisons. See
    // `radix_sort::packed_multi_sort_indices` for why the permutation is the same one the
    // row-encoded sort below produces.
    if let Some(idx) = radix_sort::packed_multi_sort_indices(vals, &options) {
        return Ok(idx);
    }
    // Row-encoded stable sort. Identical permutation to the `lexsort` fallback below, but
    // the ascending row-index tie-break lives in the *comparator* instead of being encoded
    // as a trailing key column — so the encoder writes and every comparison memcmps four
    // fewer bytes per row, which on a narrow two-key sort is about a third of the encoded
    // width. `bc_arrow::row_sort` owns that equivalence argument and pins it against this
    // very fallback.
    if let Some(idx) = bc_arrow::row_sort::stable_lexsort_indices(vals, &options) {
        return Ok(idx);
    }

    let mut columns: Vec<SortColumn> = vals
        .iter()
        .zip(&options)
        .map(|(values, o)| SortColumn {
            values: values.clone(),
            options: Some(*o),
        })
        .collect();
    // Reached only for a key type the row encoder rejects. Append an ascending row-index as
    // the final tie-break so `lexsort` (which is unstable in arrow) resolves rows equal on
    // every real key to input order — the stability the single-key radix/string paths already
    // guarantee. Without it, the parallel sample-sort and the external merge sort (each
    // calling this over a differently-sized slice) order fully-tied rows differently from this
    // sequential oracle, breaking seq == par bit-for-bit. The slice this sorts is always
    // gathered in ascending original-row order, so a slice-local `0..n` preserves the input's
    // relative order of tied rows.
    let n = vals.first().map(|v| v.len()).unwrap_or(0);
    let row_index: ArrayRef = Arc::new(arrow::array::UInt32Array::from_iter_values(0..n as u32));
    columns.push(SortColumn {
        values: row_index,
        options: Some(SortOptions {
            descending: false,
            nulls_first: false,
        }),
    });
    Ok(lexsort_to_indices(&columns, None)?)
}

/// The per-key `SortOptions` for `keys`, in key order.
fn sort_options(keys: &[SortKey]) -> Vec<SortOptions> {
    keys.iter()
        .map(|k| SortOptions {
            descending: k.descending,
            nulls_first: k.nulls_first,
        })
        .collect()
}

/// Gather `batch`'s rows in `indices` order (a single-threaded take of every column).
pub(crate) fn take_batch(
    batch: &RecordBatch,
    indices: &arrow::array::UInt32Array,
) -> Result<RecordBatch, InterpError> {
    let columns = batch
        .columns()
        .iter()
        .map(|c| bc_runtime::gather::take_column(c.as_ref(), indices))
        .collect::<Result<Vec<ArrayRef>, _>>()?;
    Ok(RecordBatch::try_new(batch.schema(), columns)?)
}

/// `k` must be this many times smaller than the morsel before selecting beats sorting it.
///
/// The selection is O(n) with a heap of `k`; the full sort is a fixed number of linear passes
/// (radix) or O(n log n) (strings). Selecting wins comfortably at every `k` a `LIMIT` realistically
/// asks for, and the two converge as `k` approaches `n` — where a heap holding nearly every row is
/// the wrong shape and the sort is also what the caller wanted anyway. Two is the conservative
/// side of that crossover, not a measured optimum: the measured cases are all `k << n`.
const TOP_K_SELECT_RATIO: usize = 2;

/// Rows beyond `k` that the leading key may leave unresolved before selecting is judged not to
/// apply and the caller sorts or quickselects instead.
///
/// The leading key narrows by *ranking*, and a rank that ties settles nothing. A `Utf8` column
/// whose values share their first eight bytes — a URL, an ISO timestamp rendered as text — packs
/// to one constant; a leading `COUNT(*)` where most counts are 1 ties just as hard. In both the
/// "rows the key cannot separate" is the whole morsel, and bounding that is what keeps the bad
/// case at the cost of the old path rather than the cost of both. The slack is generous because
/// the *good* case leaves almost exactly `k`, so a loose bound never fires there.
const TOP_K_CANDIDATE_SLACK: usize = 8;

/// Floor under [`TOP_K_CANDIDATE_SLACK`] so a very small `k` still tolerates a handful of ties
/// rather than declining over three of them.
const TOP_K_CANDIDATE_FLOOR: usize = 256;

/// The `k` best row indices of a **single** sort key, in output order, or `None` when this
/// selection does not apply to the key's type.
///
/// Identical to `stable_sort(values, opts)[..k]`, and that equality is the whole contract: the
/// selection is a cost choice, never a semantic one. Null keys order as one block ahead of (or
/// behind) every live row, which is what lets them be answered by counting rather than ranking.
fn top_k_single_key(
    values: &ArrayRef,
    opts: SortOptions,
    k: usize,
    bound: &RankBound,
) -> Option<arrow::array::UInt32Array> {
    use arrow::array::UInt32Array;
    if k == 0 {
        return Some(UInt32Array::from(Vec::<u32>::new()));
    }
    let null_count = values.null_count();
    // With nulls first, the answer starts with as many null rows as there are (up to `k`) and
    // needs only the remainder from the live rows. With nulls last they are the opposite: a
    // filler, used only when the column holds fewer than `k` live rows.
    let leading_nulls = if opts.nulls_first {
        null_count.min(k)
    } else {
        0
    };
    let live_k = k - leading_nulls;
    let live: Vec<u32> = if live_k == 0 {
        Vec::new()
    } else {
        radix_sort::top_k_live(values, opts.descending, live_k, bound)
            .or_else(|| byte_sort::top_k_live(values, opts.descending, live_k, bound))?
    };
    if null_count == 0 {
        return Some(UInt32Array::from(live));
    }
    let trailing_nulls = if opts.nulls_first {
        0
    } else {
        k.saturating_sub(live.len())
    };
    let wanted_nulls = leading_nulls + trailing_nulls;
    let nulls = values
        .nulls()
        .expect("null_count > 0 implies a null buffer");
    let null_idx: Vec<u32> = (0..values.len() as u32)
        .filter(|&i| nulls.is_null(i as usize))
        .take(wanted_nulls)
        .collect();
    let mut out = Vec::with_capacity(k.min(null_idx.len() + live.len()));
    if opts.nulls_first {
        out.extend_from_slice(&null_idx);
        out.extend_from_slice(&live);
    } else {
        out.extend_from_slice(&live);
        out.extend_from_slice(&null_idx);
    }
    Some(UInt32Array::from(out))
}

/// A rank that at least `k` rows of a top-N are already known to reach, shared by the workers
/// selecting its morsels.
///
/// The rank is the leading key's order-preserving `u64` as the selections compute it — the
/// radix rank of a fixed-width key, or the packed 8-byte prefix of a byte key, inverted for
/// `DESC`, with nulls placed by the caller. Both are monotone in the key: a strictly larger rank
/// proves a strictly worse key. So once `k` rows rank at or below `v`, a row ranking strictly
/// above `v` is worse on the leading key than each of them, and therefore worse overall whatever
/// the later keys say; it cannot be in the answer, and every selection may skip it. Ties are never
/// skipped (the test is strict), so the input-order tie-break is untouched.
///
/// The bound only tightens (`fetch_min`), so a stale read skips less and never wrongly: this
/// needs no lock. Where `TopNBound` drops a whole morsel by its key range, which uniformly
/// random data never allows, this works per row — and its main effect is downstream: a morsel
/// selected after the bound is established contributes the handful of rows that can still win
/// rather than its own `k`, which is what the serial merge of every morsel's candidates sorts.
/// An unpublished bound is `u64::MAX`, which skips nothing.
pub(crate) struct RankBound(std::sync::atomic::AtomicU64);

impl RankBound {
    /// A bound that excludes nothing yet.
    pub(crate) fn unbounded() -> Self {
        Self(std::sync::atomic::AtomicU64::new(u64::MAX))
    }

    /// The tightest rank published so far.
    pub(crate) fn get(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Record that at least `k` rows rank at or below `v`.
    pub(crate) fn publish(&self, v: u64) {
        self.0.fetch_min(v, std::sync::atomic::Ordering::Relaxed);
    }
}

/// The `k` smallest-ranking live row indices, ordered by rank then by input position.
///
/// `rank` maps a row to an order-preserving `u64` — smaller ranks come first, which is what the
/// callers' `descending` inversion already accounts for. Rows the null buffer marks are skipped
/// entirely (the caller places them as a block), and fewer than `k` live rows yields all of them.
///
/// The heap holds at most `k` entries, so a row that cannot reach the answer costs one comparison
/// against the current worst and nothing else. Ties break toward the earlier row because the scan
/// runs in input order and only a *strictly* better entry displaces the worst — which is exactly
/// the stable sort's tie order.
///
/// Rows ranking strictly above `limit` are skipped as if absent — the shared [`RankBound`], which
/// proves no such row can reach the answer. `u64::MAX` skips nothing.
fn heap_select_k<F>(n: usize, nulls: Option<&NullBuffer>, k: usize, limit: u64, rank: F) -> Vec<u32>
where
    F: Fn(usize) -> u64,
{
    use std::collections::BinaryHeap;
    let mut heap: BinaryHeap<(u64, u32)> = BinaryHeap::with_capacity(k + 1);
    macro_rules! consider {
        ($i:expr) => {{
            let entry = (rank($i), $i as u32);
            if entry.0 > limit {
                // Strictly worse than a rank `k` rows elsewhere already reach: see `RankBound`.
            } else if heap.len() < k {
                heap.push(entry);
            } else if entry < *heap.peek().expect("k >= 1, so the heap is non-empty") {
                heap.pop();
                heap.push(entry);
            }
        }};
    }
    match nulls {
        Some(nb) => {
            for i in 0..n {
                if nb.is_valid(i) {
                    consider!(i);
                }
            }
        }
        None => {
            for i in 0..n {
                consider!(i);
            }
        }
    }
    let mut kept = heap.into_vec();
    kept.sort_unstable();
    kept.into_iter().map(|(_, i)| i).collect()
}

/// The `k` best rows of a morsel, over key columns the caller has already evaluated and
/// normalized.
///
/// Taking pre-evaluated keys is what lets `parallel_top_n` run each ORDER BY expression once per
/// morsel and reuse it for the selection, the top-N bound check and the candidate gather.
/// Evaluating them here instead would repeat a computed key's work, and would repeat
/// `normalize_sort_key`'s whole-column scan for a float key.
///
/// This is the per-morsel step of [`parallel_top_n`], with the same deterministic input-order
/// tie-break the eager oracle uses. The strategy depends on the key: a bounded-heap selection
/// when `k` is small against the morsel ([`TOP_K_SELECT_RATIO`]), else a specialized stable full
/// sort sliced to `k` for a single non-float key, else an O(n) quickselect over the total-order
/// [`row_comparator`]. Every strategy returns exactly the set of rows the eager `(keys, row
/// index)` sort keeps; the quickselect alone leaves them unordered, which is immaterial because
/// [`parallel_top_n`] re-sorts the survivors. The comments in the body give each branch's cost
/// rationale.
fn top_k_indices_of(
    key_arrays: &[ArrayRef],
    keys: &[SortKey],
    num_rows: usize,
    k: usize,
    bound: &RankBound,
) -> Result<arrow::array::UInt32Array, InterpError> {
    use arrow::array::UInt32Array;
    // A single key first tries the bounded-heap **selection**, which reads each key once and
    // touches its heap only for a row that beats the worst of the `k` kept so far — for a small
    // `k` over random data that is ~one comparison per row and nothing else.
    //
    // The alternative is a *full per-morsel sort*, and the difference is not marginal.
    // Measured on 6 M random rows, `ORDER BY <i64> LIMIT 10`: the LSD radix runs five passes of
    // random-access counting and scatter to order 16,384 rows and keep ten of them — 199 ms
    // single-threaded, 53 ms across the pool. A `Utf8` key is worse still, because
    // `stable_sort_indices_bytes` is a comparison sort: `ORDER BY <string> LIMIT 10` cost 401 ms
    // where the same query with a second sort key — which falls through to the O(n) quickselect
    // below — cost 77 ms.
    //
    // The general quickselect is not the replacement: it measures a wash at `LIMIT 10`, and its
    // unordered output makes `LIMIT 100000` slower (893 -> 1139 ms) because the downstream
    // merge wants sorted runs. The selection differs on both counts. It is typed — it ranks by
    // the same order-preserving `u64` the radix builds, so there is no `make_comparator`
    // dynamic dispatch in the inner loop — and it **returns its survivors already sorted**. The `k * 2 <= num_rows` gate keeps the full
    // sort for the large-`k` case anyway, where a heap of nearly every row is the wrong shape.
    if !keys.is_empty() && k > 0 && k.saturating_mul(TOP_K_SELECT_RATIO) <= num_rows {
        if keys.len() == 1 {
            let opts = SortOptions {
                descending: keys[0].descending,
                nulls_first: keys[0].nulls_first,
            };
            if let Some(sel) = top_k_single_key(&key_arrays[0], opts, k, bound) {
                return Ok(sel);
            }
        } else if let Some(sel) = top_k_by_leading_key(key_arrays, keys, num_rows, k, bound)? {
            return Ok(sel);
        }
    }
    // A single key with a large `k`, or one whose type has no selection: the specialized full
    // sort, sliced. `stable_sort_indices_bytes` for strings, the LSD radix for integer/temporal.
    //
    // A float, decimal or boolean key has no specialized full sort, and a full `lexsort` of
    // every morsel to keep `k` rows is an O(n log n) sort. Measured on 6M rows: `ORDER BY <f64>
    // DESC LIMIT 100` took **26.3 ms against DuckDB's 8.7 ms (3.0x)** that way, while the
    // *three*-key form of the same query ran in 18 ms because it reached the O(n) quickselect
    // below. So those keys fall through to that same quickselect, which is O(n) for any type and (with
    // the fixed `parallel_top_n` tie-break) selects exactly the stable sort's top-k — proven
    // for a float key with `-0.0`/`0.0`, NaN and heavy ties by
    // `parallel_top_n_float_key_matches_eager`.
    if keys.len() == 1 {
        let v = key_arrays[0].clone();
        let opts = SortOptions {
            descending: keys[0].descending,
            nulls_first: keys[0].nulls_first,
        };
        // A **float** key is excluded: its radix runs 8 LSD passes scattering by a random key
        // byte, so sorting a whole morsel to keep 100 rows costs ~8x an O(n) selection and
        // thrashes cache. It falls to the quickselect below — which the fixed `parallel_top_n`
        // tie-break makes result-identical to this full sort
        // (`parallel_top_n_float_key_matches_eager`). The string builder has no such problem:
        // it reads the value buffer only for comparisons its packed prefix cannot settle.
        let is_float = matches!(
            v.data_type(),
            DataType::Float16 | DataType::Float32 | DataType::Float64
        );
        let full = byte_sort::stable_sort_indices_bytes(&v, opts).or_else(|| {
            (!is_float)
                .then(|| radix_sort::radix_sort_indices(&v, opts))
                .flatten()
        });
        if let Some(full) = full {
            let take = k.min(full.len());
            return Ok(UInt32Array::from_iter_values(
                full.values().iter().take(take).copied(),
            ));
        }
    }
    // General top-k (multi-key, or a single key with no radix/string fast path): an O(n)
    // `select_nth_unstable_by` (quickselect) over a total-order row comparator — each ORDER BY
    // key in turn, then the row index. This selects the k best rows while touching each value
    // directly, avoiding the arrow row-format encode of *every* row that
    // `lexsort_to_indices(Some(k))` pays regardless of k (that encode was the dominant,
    // k-independent cost — a `LIMIT 10` cost the same as `LIMIT 10000`). Because the comparator
    // is a strict total order (the trailing `row index` tie-break breaks every remaining tie),
    // the selected *set* is exactly the eager `(keys, row_index)` sort's top-k. The within-morsel
    // *order* of that set is unstable, which is immaterial because `parallel_top_n` re-sorts the
    // survivors globally and breaks ties by original `(morsel, row)` — never by this order.
    // Covered by `parallel_top_n_matches_eager` (int key) and
    // `parallel_top_n_float_key_matches_eager` (float key with -0.0/NaN/heavy ties).
    let cmp = row_comparator(key_arrays, keys)?;
    let n = num_rows;
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if n > k {
        idx.select_nth_unstable_by(k - 1, &cmp);
        idx.truncate(k);
    }
    Ok(UInt32Array::from(idx))
}

/// The strict total order on rows that a stable `ORDER BY keys` sort induces: each key in turn,
/// then the original row index, which breaks every remaining tie.
///
/// Shared by the quickselect and by [`top_k_by_leading_key`]'s exact pass so the two cannot
/// disagree about what "the k best rows" means.
fn row_comparator<'a>(
    key_arrays: &'a [ArrayRef],
    keys: &[SortKey],
) -> Result<impl Fn(&u32, &u32) -> std::cmp::Ordering + 'a, InterpError> {
    use arrow::array::make_comparator;
    use std::cmp::Ordering;
    let comparators = keys
        .iter()
        .zip(key_arrays)
        .map(|(key, arr)| {
            make_comparator(
                arr.as_ref(),
                arr.as_ref(),
                SortOptions {
                    descending: key.descending,
                    nulls_first: key.nulls_first,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(move |a: &u32, b: &u32| -> Ordering {
        for c in &comparators {
            match c(*a as usize, *b as usize) {
                Ordering::Equal => continue,
                other => return other,
            }
        }
        a.cmp(b)
    })
}

/// The `k` best rows of a **multi-key** sort, narrowed by the leading key alone, or `None` when
/// that key cannot narrow enough to pay.
///
/// A row strictly worse on the leading key than `k` other rows loses to all of them whatever the
/// remaining keys say, because the leading key dominates the comparison. So ranking by that key
/// alone — one `u64` per row, no row-format encoding, no per-comparison dynamic dispatch — yields
/// a threshold, the rows at or below it are a **superset** of the answer, and only that superset
/// is ever compared on the full key list. On a leading key that separates rows, the superset is
/// about `k` rows out of the morsel.
///
/// This is the multi-key twin of [`top_k_single_key`], and it is what makes a `LIMIT` cheap for
/// the shape a `LIMIT` almost always has: `ORDER BY <measure> DESC, <tie-breakers…>`. Without it
/// the tie-breakers cost a full quickselect over an `arrow` comparator, with per-comparison
/// dynamic dispatch on every row.
fn top_k_by_leading_key(
    key_arrays: &[ArrayRef],
    keys: &[SortKey],
    num_rows: usize,
    k: usize,
    bound: &RankBound,
) -> Result<Option<arrow::array::UInt32Array>, InterpError> {
    use arrow::array::UInt32Array;
    let lead = &key_arrays[0];
    let opts = SortOptions {
        descending: keys[0].descending,
        nulls_first: keys[0].nulls_first,
    };
    // Nulls take the extreme rank their placement asks for. That keeps the narrowing sound
    // without a separate null block: a live row may share the extreme rank, in which case both
    // are candidates and the exact pass — which knows `nulls_first` — orders them properly.
    let Some(mut ranks) = radix_sort::ranks(lead, opts.descending)
        .or_else(|| byte_sort::prefix_ranks(lead, opts.descending))
    else {
        return Ok(None);
    };
    if let Some(nb) = lead.nulls().filter(|nb| nb.null_count() > 0) {
        let extreme = if opts.nulls_first { 0 } else { u64::MAX };
        for (i, rank) in ranks.iter_mut().enumerate() {
            if nb.is_null(i) {
                *rank = extreme;
            }
        }
    }
    let seeds = heap_select_k(num_rows, None, k, bound.get(), |i| ranks[i]);
    let Some(&last) = seeds.last() else {
        return Ok(Some(UInt32Array::from(Vec::<u32>::new())));
    };
    let threshold = ranks[last as usize];
    // Fewer than `k` seeds means the bound already excluded every other row, and the seeds —
    // all at or below `threshold` — are then exactly the rows the scan below collects. A full
    // heap is `k` rows at or below `threshold`, which is the claim the bound records.
    if seeds.len() == k {
        bound.publish(threshold);
    }
    // The same budget the string prefix uses, and for the same reason: a leading key with heavy
    // ties at the threshold — a boolean, a status column, a `COUNT(*)` where most counts are 1 —
    // narrows nothing, and paying for the attempt *and* the quickselect is the one outcome worth
    // ruling out.
    let budget = k.saturating_add((k * TOP_K_CANDIDATE_SLACK).max(TOP_K_CANDIDATE_FLOOR));
    let mut candidates: Vec<u32> = Vec::with_capacity(budget.min(num_rows));
    for (i, &rank) in ranks.iter().enumerate() {
        if rank <= threshold {
            if candidates.len() == budget {
                return Ok(None);
            }
            candidates.push(i as u32);
        }
    }
    let cmp = row_comparator(key_arrays, keys)?;
    candidates.sort_unstable_by(&cmp);
    candidates.truncate(k);
    Ok(Some(UInt32Array::from(candidates)))
}

/// Rows below which splitting a part further costs more scheduling than it buys work.
///
/// A top-N does one bounded selection pass per part, so a part that is only a few thousand
/// rows is already dominated by the per-part fixed cost (the ORDER BY evaluation, the
/// min/max bound probe, the candidate gather).
const TOPN_MIN_SPLIT_ROWS: usize = 4_096;

/// `parts` re-cut so every worker has one, or `None` when it already does.
///
/// [`parallel_top_n`] fans out over the parts it is handed, so its width is *the caller's
/// batching* rather than the machine's. That is fine when the input is a scan's morsels and
/// wrong when it is a breaker's output: a filter that keeps 69,000 of a million rows hands
/// the top-N four 16,384-row morsels, which runs a 48-core box on four cores. Re-cutting is
/// the whole fix, and it is free — `RecordBatch::slice` is a view.
///
/// **Result-preserving, and the reason is the tie-break.** The merge below orders candidates
/// by `(part index, row within part)` — the row's ORIGINAL position — and a finer
/// *contiguous, in-order* cut of the same sequence encodes the same global order: for any two
/// rows, the one earlier overall still has the smaller `(part, row)` pair. So the selected
/// set and its order are unchanged; only how many threads compute it moves.
fn split_for_workers(parts: &[RecordBatch], workers: usize) -> Option<Vec<RecordBatch>> {
    if workers <= 1 || parts.len() >= workers {
        return None;
    }
    let total: usize = parts.iter().map(RecordBatch::num_rows).sum();
    let target = total.div_ceil(workers).max(TOPN_MIN_SPLIT_ROWS);
    if parts.iter().all(|b| b.num_rows() <= target) {
        return None; // already at or below the target — nothing to cut
    }
    let mut out = Vec::with_capacity(workers + parts.len());
    for b in parts {
        let rows = b.num_rows();
        if rows <= target {
            out.push(b.clone());
            continue;
        }
        let mut off = 0;
        while off < rows {
            let len = target.min(rows - off);
            out.push(b.slice(off, len));
            off += len;
        }
    }
    Some(out)
}

/// Late-materialized parallel top-N over already-morselized `parts`.
///
/// The eager parallel top-N gathers **every column** of each morsel's local top-k before
/// merging (`sort_batch(morsel, keys, Some(k))` per morsel, then a merge). On a wide row that
/// copies `morsels × k` full rows only to discard all but the final `k` — measured the
/// dominant cost of a `SELECT * … ORDER BY … LIMIT` once the scan is parallel.
///
/// Instead, each morsel emits only its top-k **sort-key values** plus a `(morsel, row)`
/// locator; the merge sorts those narrow candidates and the wide columns are gathered **once**,
/// for just the `k` survivors, via `interleave` across the source morsels.
///
/// Result-identical to the eager path: the candidates are concatenated in morsel order — the
/// same order the eager merge produces — and the final sort uses the same keys and the same
/// trailing row-position tie-break, so it selects the same rows in the same order; the locator
/// gather then reproduces those exact rows. Callers pass a non-empty `parts`.
pub(crate) fn parallel_top_n(
    parts: &[RecordBatch],
    keys: &[SortKey],
    k: usize,
) -> Result<RecordBatch, InterpError> {
    use arrow::array::{UInt32Array, UInt32Builder};
    use rayon::prelude::*;

    let resplit = split_for_workers(parts, rayon::current_num_threads());
    let parts: &[RecordBatch] = resplit.as_deref().unwrap_or(parts);
    let schema = parts[0].schema();
    // A bound on the first key's cut-off, shared across workers. Once any morsel has produced
    // `k` candidates, a morsel whose entire first-key range is strictly worse than that cannot
    // contribute and is dropped for the price of one min/max pass — the cheap half of
    // DataFusion's dynamic top-K filter, applied where the data is already in hand.
    // `bc_runtime::topn` owns the soundness argument; the bound only ever tightens, so a stale
    // read costs a missed skip and never a wrong answer.
    let bound = bc_runtime::topn::TopNBound::new(keys[0].descending);
    // The per-row twin of `bound`: a rank `k` rows are known to reach, so a later morsel's
    // selection skips every row strictly worse — and, more to the point, hands the merge below
    // only the rows that can still win instead of its own `k`. See `RankBound`.
    let rank_bound = RankBound::unbounded();
    // Per morsel (parallel): its ≤k local top-k indices, and the key columns gathered to those
    // rows — narrow (only the ORDER BY expressions), never the payload. `None` for a morsel the
    // bound excluded.
    let per: Vec<(usize, UInt32Array, Vec<ArrayRef>)> = parts
        .par_iter()
        .enumerate()
        .filter(|(_, b)| b.num_rows() > 0)
        .map(|(p, b)| -> Result<Option<_>, InterpError> {
            // Evaluate the ORDER BY expressions ONCE per morsel and reuse them for the
            // selection, the bound check and the candidate gather. Evaluating them a second time
            // inside the selection would run a computed key's expression twice, and would make
            // `normalize_sort_key` scan a float key's whole column twice for `-0.0`/NaN.
            let key_arrays: Vec<ArrayRef> = keys
                .iter()
                .map(|key| Ok(normalize_sort_key(key.expr.eval(b)?)))
                .collect::<Result<_, InterpError>>()?;

            if let Some((min, max)) = bc_runtime::topn::i64_key_range(&key_arrays[0]) {
                if bound.excludes_range(min, max) {
                    return Ok(None);
                }
            }

            let idx = top_k_indices_of(&key_arrays, keys, b.num_rows(), k, &rank_bound)?;
            let key_cols = key_arrays
                .iter()
                .map(|col| Ok(bc_runtime::gather::take_column(col.as_ref(), &idx)?))
                .collect::<Result<Vec<ArrayRef>, InterpError>>()?;
            // Only a *full* candidate set of `k` rows bounds the global cut-off; fewer than `k`
            // proves nothing about the k-th best.
            if idx.len() == k {
                if let Some(v) = bound.candidate_bound(&key_cols[0]) {
                    bound.publish(v);
                }
            }
            Ok(Some((p, idx, key_cols)))
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect();

    // Flatten the candidates in morsel order into: per-key concatenated columns + the two
    // locator arrays (which source morsel, which row within it).
    let total: usize = per.iter().map(|(_, idx, _)| idx.len()).sum();
    let mut morsel_of = UInt32Builder::with_capacity(total);
    let mut row_of = UInt32Builder::with_capacity(total);
    for (p, idx, _) in &per {
        for r in idx.values() {
            morsel_of.append_value(*p as u32);
            row_of.append_value(*r);
        }
    }
    let morsel_of = morsel_of.finish();
    let row_of = row_of.finish();

    // Sort the narrow candidates by the same keys + a trailing row-position tie-break (matching
    // `sort_indices`' limit path over the eager-merged batch), keeping the global top-k.
    let mut sort_columns: Vec<SortColumn> = Vec::with_capacity(keys.len() + 1);
    for (j, key) in keys.iter().enumerate() {
        let col_j = per
            .iter()
            .map(|(_, _, kc)| kc[j].as_ref())
            .collect::<Vec<_>>();
        let values = if col_j.is_empty() {
            normalize_sort_key(key.expr.eval(&parts[0])?) // empty: unreachable shape, keeps types
        } else {
            arrow::compute::concat(&col_j)?
        };
        sort_columns.push(SortColumn {
            values,
            options: Some(SortOptions {
                descending: key.descending,
                nulls_first: key.nulls_first,
            }),
        });
    }
    // Tie-break by the candidate's ORIGINAL position — its source morsel, then its row within
    // that morsel — NOT by its position in the flattened candidate array. Those differ exactly
    // when a morsel's `top_k_indices_of` returns its rows in some order other than ascending row:
    // the multi-key (and single-key non-radix/non-string) path uses an *unstable* quickselect,
    // so among rows tied on the key the flatten order is arbitrary. The eager oracle breaks
    // such ties by original row, so tie-breaking on the flatten position let a different tied
    // row survive at the same rank — a data-size-dependent wrong answer that only appears with
    // real ties on the key (a distinct second key hides it). `(morsel, row)` is the original
    // order, so this matches the oracle regardless of how each morsel selected its candidates.
    sort_columns.push(SortColumn {
        values: Arc::new(morsel_of.clone()),
        options: Some(SortOptions::default()),
    });
    sort_columns.push(SortColumn {
        values: Arc::new(row_of.clone()),
        options: Some(SortOptions::default()),
    });
    let winners = lexsort_to_indices(&sort_columns, Some(k))?;

    // Gather the payload once, for the k survivors, straight from the source morsels.
    let pairs: Vec<(usize, usize)> = winners
        .values()
        .iter()
        .map(|&w| {
            (
                morsel_of.value(w as usize) as usize,
                row_of.value(w as usize) as usize,
            )
        })
        .collect();
    let columns = (0..schema.fields().len())
        .map(|c| {
            let arrays: Vec<&dyn Array> = parts.iter().map(|b| b.column(c).as_ref()).collect();
            Ok(arrow::compute::interleave(&arrays, &pairs)?)
        })
        .collect::<Result<Vec<ArrayRef>, InterpError>>()?;
    Ok(RecordBatch::try_new(schema, columns)?)
}

/// Evaluate each sort key against `batch` into an arrow `SortColumn` (values + options).
fn eval_sort_columns(
    batch: &RecordBatch,
    keys: &[SortKey],
) -> Result<Vec<SortColumn>, InterpError> {
    keys.iter()
        .map(|k| {
            Ok(SortColumn {
                values: normalize_sort_key(k.expr.eval(batch)?),
                options: Some(SortOptions {
                    descending: k.descending,
                    nulls_first: k.nulls_first,
                }),
            })
        })
        .collect()
}

/// Window over a single (already-materialized) batch, at the default parallel-row
/// threshold. Evaluates partition/order keys + each function input, runs the runtime
/// window kernel, and appends one column per function (named by alias) to the input.
pub(crate) fn window_batch(
    batch: &RecordBatch,
    partition_keys: &[bc_expr::Expr],
    order_keys: &[SortKey],
    functions: &[WindowFunc],
    rank_limit: Option<usize>,
) -> Result<RecordBatch, InterpError> {
    window_batch_with(
        batch,
        partition_keys,
        order_keys,
        functions,
        rank_limit,
        bc_arrow::RuntimeTuning::default().window_parallel_row_threshold,
    )
}

/// [`window_batch`] with a caller-supplied parallel-row threshold (perf-only — it only
/// decides whether per-partition sorts run across cores; the output is identical).
pub(crate) fn window_batch_with(
    batch: &RecordBatch,
    partition_keys: &[bc_expr::Expr],
    order_keys: &[SortKey],
    functions: &[WindowFunc],
    rank_limit: Option<usize>,
    parallel_row_threshold: usize,
) -> Result<RecordBatch, InterpError> {
    let num_rows = batch.num_rows();

    let part_arrays: Vec<ArrayRef> = partition_keys
        .iter()
        .map(|e| e.eval(batch))
        .collect::<Result<_, _>>()?;

    let order_arrays: Vec<(ArrayRef, SortOptions)> = order_keys
        .iter()
        .map(|k| {
            Ok((
                k.expr.eval(batch)?,
                SortOptions {
                    descending: k.descending,
                    nulls_first: k.nulls_first,
                },
            ))
        })
        .collect::<Result<_, InterpError>>()?;

    let mut calls = Vec::with_capacity(functions.len());
    for f in functions {
        let values = match &f.input {
            Some(expr) => Some(expr.eval(batch)?),
            None => None,
        };
        calls.push(WindowCall {
            func: map_window_func(f.func),
            values,
            offset: f.offset,
            frame: map_frame(f.frame)?,
            alpha: f.alpha,
            half_life: f.half_life,
            ignore_nulls: f.ignore_nulls,
            opts: f.opts.clone(),
        });
    }

    // A fused `QUALIFY <rank> <= k` asks only for the rows it keeps, so gather those rather
    // than computing every row's result and masking all but `k` per partition away. The
    // survivors come back in input order, so this is the same batch the mask produced.
    if let Some(k) = rank_limit {
        let kept = window::window_with_rank_limit(
            &part_arrays,
            &order_arrays,
            &calls,
            num_rows,
            parallel_row_threshold,
            k,
        )?;
        let rows = arrow::array::UInt32Array::from(kept.rows);
        let taken = arrow::compute::take_record_batch(batch, &rows)?;
        return append_window_columns(&taken, functions, &kept.columns);
    }

    let cols = window::window_with(
        &part_arrays,
        &order_arrays,
        &calls,
        num_rows,
        parallel_row_threshold,
        rank_limit,
    )?;

    append_window_columns(batch, functions, &cols)
}

/// `batch` with one column appended per window function, named by its alias.
fn append_window_columns(
    batch: &RecordBatch,
    functions: &[WindowFunc],
    cols: &[ArrayRef],
) -> Result<RecordBatch, InterpError> {
    let mut fields: Vec<Field> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.as_ref().clone())
        .collect();
    let mut columns: Vec<ArrayRef> = batch.columns().to_vec();
    for (f, col) in functions.iter().zip(cols) {
        fields.push(Field::new(&f.alias, col.data_type().clone(), true));
        columns.push(col.clone());
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

fn map_window_func(f: WindowFn) -> window::WindowFn {
    match f {
        WindowFn::RowNumber => window::WindowFn::RowNumber,
        WindowFn::Rank => window::WindowFn::Rank,
        WindowFn::DenseRank => window::WindowFn::DenseRank,
        WindowFn::PercentRank => window::WindowFn::PercentRank,
        WindowFn::CumeDist => window::WindowFn::CumeDist,
        WindowFn::Ntile => window::WindowFn::Ntile,
        WindowFn::Sum => window::WindowFn::Sum,
        WindowFn::Avg => window::WindowFn::Avg,
        WindowFn::Min => window::WindowFn::Min,
        WindowFn::Max => window::WindowFn::Max,
        WindowFn::Count => window::WindowFn::Count,
        WindowFn::FirstValue => window::WindowFn::FirstValue,
        WindowFn::LastValue => window::WindowFn::LastValue,
        WindowFn::Lag => window::WindowFn::Lag,
        WindowFn::Lead => window::WindowFn::Lead,
        WindowFn::NthValue => window::WindowFn::NthValue,
        WindowFn::ForwardFill => window::WindowFn::ForwardFill,
        WindowFn::BackwardFill => window::WindowFn::BackwardFill,
        WindowFn::Var => window::WindowFn::Var,
        WindowFn::Stddev => window::WindowFn::Stddev,
        WindowFn::Product => window::WindowFn::Product,
        WindowFn::BoolAnd => window::WindowFn::BoolAnd,
        WindowFn::BoolOr => window::WindowFn::BoolOr,
        WindowFn::BitAnd => window::WindowFn::BitAnd,
        WindowFn::BitOr => window::WindowFn::BitOr,
        WindowFn::BitXor => window::WindowFn::BitXor,
        WindowFn::CountDistinct => window::WindowFn::CountDistinct,
        WindowFn::Median => window::WindowFn::Median,
        WindowFn::EwmMean => window::WindowFn::EwmMean,
        WindowFn::EwmVar => window::WindowFn::EwmVar,
        WindowFn::EwmStd => window::WindowFn::EwmStd,
        WindowFn::Interpolate => window::WindowFn::Interpolate,
        WindowFn::RleId => window::WindowFn::RleId,
        WindowFn::Qcut => window::WindowFn::Qcut,
    }
}

/// Map an IR window frame to the runtime frame. Every unit maps directly.
///
/// A numeric `RANGE` offset is *value*-based — the frame covers rows whose ORDER BY value
/// lies within `n` of the current row's, in the key's own units and in microseconds for a
/// temporal key. `bc_runtime::window::frame` resolves those bounds by searching the key's
/// values, so the mapping here has no special case: the runtime declines a key it cannot
/// subtract (`RangeFrameKeyNotMeasurable`) rather than substituting the peer frame, which
/// would answer a different question with no error.
fn map_frame(frame: Option<WindowFrame>) -> Result<Option<window_frame::Frame>, InterpError> {
    let Some(f) = frame else {
        return Ok(None);
    };
    let unit = match f.units {
        FrameUnits::Rows => window_frame::FrameUnit::Rows,
        FrameUnits::Groups => window_frame::FrameUnit::Groups,
        FrameUnits::Range => window_frame::FrameUnit::Range,
    };
    Ok(Some(window_frame::Frame {
        unit,
        start: map_bound(f.start),
        end: map_bound(f.end),
    }))
}

fn map_bound(b: FrameBound) -> window_frame::FrameBound {
    use window_frame::FrameBound as R;
    match b {
        FrameBound::UnboundedPreceding => R::UnboundedPreceding,
        FrameBound::Preceding { n } => R::Preceding(n),
        FrameBound::CurrentRow => R::CurrentRow,
        FrameBound::Following { n } => R::Following(n),
        FrameBound::UnboundedFollowing => R::UnboundedFollowing,
    }
}

/// Keep at most `n` rows after skipping `offset`, slicing morsels in order.
pub(crate) fn limit(batches: Vec<RecordBatch>, n: usize, offset: usize) -> Vec<RecordBatch> {
    // Capture the input schema before consuming `batches`, so a fully-truncated
    // result (notably `Limit(_, 0)`, the canonical empty marker) still carries a
    // schema-only batch. A downstream pipeline breaker — a join or aggregate — needs
    // a schema even over zero rows; returning a bare empty `Vec` would lose it.
    let schema = batches.first().map(|b| b.schema());
    let mut remaining_skip = offset;
    let mut remaining_take = n;
    let mut out = Vec::with_capacity(batches.len());
    for batch in batches {
        if remaining_take == 0 {
            break;
        }
        let rows = batch.num_rows();
        if remaining_skip >= rows {
            remaining_skip -= rows;
            continue;
        }
        let start = remaining_skip;
        remaining_skip = 0;
        let take_n = (rows - start).min(remaining_take);
        out.push(batch.slice(start, take_n));
        remaining_take -= take_n;
    }
    if out.is_empty() {
        if let Some(schema) = schema {
            out.push(RecordBatch::new_empty(schema));
        }
    }
    out
}

#[cfg(test)]
mod input_alias_tests {
    use super::*;
    use bc_expr::{BinaryOp, Expr};

    fn agg(func: bc_ir::AggFunc, input: Option<Expr>, input2: Option<Expr>) -> AggregateItem {
        AggregateItem {
            func,
            input,
            input2,
            order_by: Vec::new(),
            alias: "a".into(),
            param: None,
            interpolation: None,
        }
    }

    fn cmp(l: &str, r: &str) -> Expr {
        Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Col { name: l.into() }),
            right: Box::new(Expr::Col { name: r.into() }),
        }
    }

    /// Two aggregates over the *same* computed expression share one evaluation, and the alias
    /// points at the earlier of them — the TPC-H q21 shape, `min(e)` beside `max(e)`.
    #[test]
    fn identical_inputs_alias_to_the_first() {
        let e = cmp("recv", "commit");
        let aggs = [
            agg(bc_ir::AggFunc::Min, Some(e.clone()), None),
            agg(bc_ir::AggFunc::Max, Some(e.clone()), None),
            agg(
                bc_ir::AggFunc::Min,
                Some(Expr::Col { name: "x".into() }),
                None,
            ),
            agg(
                bc_ir::AggFunc::Max,
                Some(Expr::Col { name: "x".into() }),
                None,
            ),
        ];
        assert_eq!(
            input_aliases(&aggs),
            vec![None, Some(0), None, Some(2)],
            "each aggregate must alias the first one carrying its expression"
        );
    }

    /// Different expressions never alias — sharing one would compute the wrong aggregate.
    #[test]
    fn different_inputs_do_not_alias() {
        let aggs = [
            agg(bc_ir::AggFunc::Min, Some(cmp("a", "b")), None),
            agg(bc_ir::AggFunc::Max, Some(cmp("b", "a")), None),
            agg(
                bc_ir::AggFunc::Sum,
                Some(Expr::Col { name: "a".into() }),
                None,
            ),
        ];
        assert_eq!(input_aliases(&aggs), vec![None, None, None]);
    }

    /// `count(*)` has no input to share, and an `arg_min`/`arg_max` carries an ordering key its
    /// value array is only interchangeable *with* — neither participates.
    #[test]
    fn inputless_and_keyed_aggregates_never_alias() {
        let x = Expr::Col { name: "x".into() };
        let aggs = [
            agg(bc_ir::AggFunc::CountStar, None, None),
            agg(bc_ir::AggFunc::CountStar, None, None),
            agg(bc_ir::AggFunc::Min, Some(x.clone()), Some(x.clone())),
            agg(bc_ir::AggFunc::Max, Some(x.clone()), Some(x.clone())),
        ];
        assert_eq!(input_aliases(&aggs), vec![None, None, None, None]);
    }
}

#[cfg(test)]
mod filter_tests {
    use super::*;
    use arrow::array::Int64Array;
    use bc_expr::{BinaryOp, Expr, Literal};
    use std::sync::Arc;

    fn batch() -> RecordBatch {
        RecordBatch::try_from_iter(vec![
            (
                "a",
                Arc::new(Int64Array::from(vec![1i64, 2, 3, 4])) as ArrayRef,
            ),
            (
                "b",
                Arc::new(Int64Array::from(vec![
                    Some(10i64),
                    None,
                    Some(30),
                    Some(40),
                ])) as ArrayRef,
            ),
        ])
        .unwrap()
    }

    fn cmp(op: BinaryOp, v: i64) -> bc_expr::Expr {
        Expr::Binary {
            op,
            left: Box::new(Expr::Col { name: "a".into() }),
            right: Box::new(Expr::Lit {
                value: Literal::Int(v),
            }),
        }
    }

    /// An all-true mask returns the input rows unchanged (the short-circuit must not
    /// reorder, drop, or alter validity).
    #[test]
    fn all_true_mask_returns_input_unchanged() {
        let b = batch();
        let out = filter_batch(&b, &cmp(BinaryOp::Gt, 0)).unwrap();
        assert_eq!(out, b);
    }

    /// An all-false mask returns an empty batch with the same schema.
    #[test]
    fn all_false_mask_returns_empty() {
        let b = batch();
        let out = filter_batch(&b, &cmp(BinaryOp::Gt, 100)).unwrap();
        assert_eq!(out.num_rows(), 0);
        assert_eq!(out.schema(), b.schema());
    }

    /// The ordinary partial mask still gathers, and matches arrow's filter exactly.
    #[test]
    fn partial_mask_matches_arrow_filter() {
        let b = batch();
        let out = filter_batch(&b, &cmp(BinaryOp::Gt, 2)).unwrap();
        assert_eq!(out.num_rows(), 2);
        let a = out.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(a.values(), &[3, 4]);
    }

    /// A NULL in the predicate means "not selected". A mask that is true everywhere it is
    /// non-null must NOT take the all-true short-circuit — the null row has to be dropped.
    #[test]
    fn null_in_mask_is_not_all_true() {
        let b = batch();
        // b > 0 is true for rows 0,2,3 and NULL for row 1.
        let pred = Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Col { name: "b".into() }),
            right: Box::new(Expr::Lit {
                value: Literal::Int(0),
            }),
        };
        let out = filter_batch(&b, &pred).unwrap();
        assert_eq!(out.num_rows(), 3, "the NULL row must be filtered out");
        let a = out.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(a.values(), &[1, 3, 4]);
    }

    /// A mask that is entirely NULL selects nothing.
    #[test]
    fn all_null_mask_returns_empty() {
        let b = RecordBatch::try_from_iter(vec![(
            "b",
            Arc::new(Int64Array::from(vec![None, None, None] as Vec<Option<i64>>)) as ArrayRef,
        )])
        .unwrap();
        let pred = Expr::Binary {
            op: BinaryOp::Gt,
            left: Box::new(Expr::Col { name: "b".into() }),
            right: Box::new(Expr::Lit {
                value: Literal::Int(0),
            }),
        };
        assert_eq!(filter_batch(&b, &pred).unwrap().num_rows(), 0);
    }
}

#[cfg(test)]
mod sort_tests {
    use super::*;
    use arrow::array::{Float64Array, Int64Array};
    use bc_expr::Expr;
    use std::sync::Arc;

    /// The parallel sample-sort must produce a relation byte-identical to the serial
    /// stable sort — same order for every column, including the tie / null / NaN /
    /// descending cases — across a large float key (the path that engages it).
    #[test]
    fn parallel_sort_matches_serial_sort() {
        let n = 200_000usize; // > PARALLEL_SORT_MIN_ROWS so the parallel path engages
                              // Keys with heavy ties (low precision), scattered nulls and a few NaNs, plus a
                              // distinct payload so a tie-break difference would show as a column mismatch.
        let keyv: Vec<Option<f64>> = (0..n)
            .map(|i| {
                if i % 101 == 0 {
                    None
                } else if i % 997 == 0 {
                    Some(f64::NAN)
                } else {
                    Some(((i * 7) % 500) as f64 / 4.0)
                }
            })
            .collect();
        let payload: Vec<i64> = (0..n as i64).collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("k", Arc::new(Float64Array::from(keyv)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(payload)) as ArrayRef),
        ])
        .unwrap();

        let names = ["k", "p"];
        for descending in [false, true] {
            for nulls_first in [false, true] {
                let keys = vec![SortKey {
                    expr: Expr::Col { name: "k".into() },
                    descending,
                    nulls_first,
                }];
                check_parallel_matches_serial(&batch, &keys, &names, descending, nulls_first);
            }
        }
    }

    /// `SELECT k ORDER BY k`: every output column *is* the key, so each range sorts the values
    /// themselves instead of a permutation (`radix_sort::sorted_values`). The output must be the
    /// serial sort's column exactly — values, null positions and type — for a float and an
    /// integer key, in every direction, including a key the canonicalization rewrites (`-0.0`),
    /// which must keep the permutation path, and a key output twice.
    #[test]
    fn a_key_only_parallel_sort_matches_the_serial_sort_exactly() {
        let n = 200_000usize;
        let flt = |neg_zero: bool| -> ArrayRef {
            Arc::new(Float64Array::from_iter((0..n).map(|i| {
                (i % 101 != 0).then_some(if neg_zero && i % 7 == 0 {
                    -0.0
                } else {
                    ((i * 7919) % 9_000) as f64 / 4.0 - 100.0
                })
            })))
        };
        let int: ArrayRef =
            Arc::new(Int64Array::from_iter((0..n as i64).map(|i| {
                (i % 89 != 0).then_some((i * 104_729) % 50_000 - 20_000)
            })));
        for (col, twice) in [(flt(false), false), (flt(true), false), (int, true)] {
            let mut fields = vec![("k", col.clone())];
            if twice {
                fields.push(("k2", col.clone()));
            }
            let batch = RecordBatch::try_from_iter(fields).unwrap();
            for descending in [false, true] {
                for nulls_first in [false, true] {
                    let keys = vec![SortKey {
                        expr: Expr::Col { name: "k".into() },
                        descending,
                        nulls_first,
                    }];
                    let want = sort_batch(&batch, &keys, None).unwrap();
                    let pieces = parallel_sort_batch(&batch, &keys, None)
                        .unwrap()
                        .expect("large enough to run in parallel");
                    let got = materialize(&pieces).unwrap();
                    for c in 0..batch.num_columns() {
                        assert_eq!(
                            got.column(c).to_data(),
                            want.column(c).to_data(),
                            "col {c} desc={descending} nf={nulls_first} {:?}",
                            col.data_type()
                        );
                    }
                }
            }
        }
    }

    /// Single integer key and a two-key (int leading) sort — the integer / multi-key
    /// generalization of the float sample-sort. Same invariant: identical key-column
    /// sequence and row multiset vs the serial sort.
    #[test]
    fn parallel_int_and_multikey_sort_match_serial() {
        let n = 200_000usize;
        let k: Vec<Option<i64>> = (0..n)
            .map(|i| {
                if i % 101 == 0 {
                    None
                } else {
                    Some(((i * 13) % 700) as i64)
                }
            })
            .collect();
        let s: Vec<i64> = (0..n as i64).map(|i| (i * 31) % 50).collect();
        let p: Vec<i64> = (0..n as i64).collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("k", Arc::new(Int64Array::from(k)) as ArrayRef),
            ("s", Arc::new(Int64Array::from(s)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(p)) as ArrayRef),
        ])
        .unwrap();
        for descending in [false, true] {
            for nulls_first in [false, true] {
                // Single int key.
                let one = vec![SortKey {
                    expr: Expr::Col { name: "k".into() },
                    descending,
                    nulls_first,
                }];
                check_parallel_matches_serial(
                    &batch,
                    &one,
                    &["k", "s", "p"],
                    descending,
                    nulls_first,
                );
                // Two-key sort (int leading): the secondary key sorts within each range.
                let two = vec![
                    SortKey {
                        expr: Expr::Col { name: "k".into() },
                        descending,
                        nulls_first,
                    },
                    SortKey {
                        expr: Expr::Col { name: "s".into() },
                        descending: false,
                        nulls_first,
                    },
                ];
                check_parallel_matches_serial(
                    &batch,
                    &two,
                    &["k", "s", "p"],
                    descending,
                    nulls_first,
                );
            }
        }
    }

    /// Late-materialized `parallel_top_n` must be byte-identical to the eager top-N (each
    /// morsel's full-row local top-k, merged, re-topped) — same rows, same order, every
    /// column — across ties, descending, nulls, and `k` smaller/larger than a morsel.
    #[test]
    fn parallel_top_n_matches_eager() {
        let n = 40_000usize;
        // Heavy ties on the key (so the row-position tie-break is exercised), a distinct
        // payload so any tie-break disagreement surfaces as a column mismatch, and nulls.
        let key: Vec<Option<i64>> = (0..n)
            .map(|i| (i % 97 != 0).then_some(((i * 13) % 200) as i64))
            .collect();
        let payload: Vec<i64> = (0..n as i64).collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("k", Arc::new(Int64Array::from(key)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(payload)) as ArrayRef),
        ])
        .unwrap();
        // Split into uneven morsels (the parallel executor's shape).
        let parts: Vec<RecordBatch> = [0usize, 7000, 16384, 23000, 32768, n]
            .windows(2)
            .map(|w| batch.slice(w[0], w[1] - w[0]))
            .collect();

        for descending in [false, true] {
            for nulls_first in [false, true] {
                let keys = vec![SortKey {
                    expr: Expr::Col { name: "k".into() },
                    descending,
                    nulls_first,
                }];
                for k in [5usize, 100, 20_000, 50_000] {
                    // Eager reference: per-morsel full-row top-k, merged, re-topped.
                    let locals: Vec<RecordBatch> = parts
                        .iter()
                        .map(|b| sort_batch(b, &keys, Some(k)).unwrap())
                        .collect();
                    let merged = materialize(&locals).unwrap();
                    let eager = sort_batch(&merged, &keys, Some(k)).unwrap();

                    let late = parallel_top_n(&parts, &keys, k).unwrap();

                    assert_eq!(late.num_rows(), eager.num_rows(), "k={k} desc={descending}");
                    for name in ["k", "p"] {
                        let ci = eager.schema().index_of(name).unwrap();
                        let (le, ea) = (late.column(ci), eager.column(ci));
                        let le = le.as_any().downcast_ref::<Int64Array>().unwrap();
                        let ea = ea.as_any().downcast_ref::<Int64Array>().unwrap();
                        for r in 0..ea.len() {
                            assert_eq!(le.is_null(r), ea.is_null(r), "null@{r} col={name} k={k}");
                            if !ea.is_null(r) {
                                assert_eq!(
                                    le.value(r),
                                    ea.value(r),
                                    "{name}@{r} k={k} desc={descending} nf={nulls_first}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A **float** single sort key must agree with the eager stable oracle too.
    ///
    /// A float key has no O(n) single-key path (neither the string builder nor the radix), so
    /// `top_k_indices_of` routes it through the quickselect. That path selects rather than sorts,
    /// and its within-morsel order is unstable — so this pins that `parallel_top_n` still yields
    /// the stable sort's exact top-k, which it does because it breaks ties by original
    /// `(morsel, row)`, not by the quickselect's output order. The bug this guards: with `-0.0`
    /// and `0.0` present, tie-breaking on candidate-array position (the old code) surfaced the
    /// `0.0` row where the stable sort surfaces the earlier `-0.0` row. Covers heavy ties, both
    /// zeros, NaN and nulls, ascending and descending, nulls first and last.
    #[test]
    fn parallel_top_n_float_key_matches_eager() {
        let n = 40_000usize;
        // Heavy ties, both zeros, NaN, and nulls — every case the fast paths refuse.
        let key: Vec<Option<f64>> = (0..n)
            .map(|i| match i % 101 {
                0 => None,
                1 => Some(f64::NAN),
                2 => Some(-0.0),
                3 => Some(0.0),
                _ => Some(((i * 13) % 200) as f64),
            })
            .collect();
        let payload: Vec<i64> = (0..n as i64).collect();
        let batch = RecordBatch::try_from_iter(vec![
            (
                "k",
                Arc::new(arrow::array::Float64Array::from(key)) as ArrayRef,
            ),
            ("p", Arc::new(Int64Array::from(payload)) as ArrayRef),
        ])
        .unwrap();
        let parts: Vec<RecordBatch> = [0usize, 7000, 16384, 23000, 32768, n]
            .windows(2)
            .map(|w| batch.slice(w[0], w[1] - w[0]))
            .collect();

        for descending in [false, true] {
            for nulls_first in [false, true] {
                let keys = vec![SortKey {
                    expr: Expr::Col { name: "k".into() },
                    descending,
                    nulls_first,
                }];
                for k in [5usize, 100, 20_000] {
                    let locals: Vec<RecordBatch> = parts
                        .iter()
                        .map(|b| sort_batch(b, &keys, Some(k)).unwrap())
                        .collect();
                    let merged = materialize(&locals).unwrap();
                    let eager = sort_batch(&merged, &keys, Some(k)).unwrap();
                    let late = parallel_top_n(&parts, &keys, k).unwrap();

                    assert_eq!(late.num_rows(), eager.num_rows(), "k={k} desc={descending}");
                    // The payload identifies the exact rows, so a tie-order divergence shows here.
                    let ci = eager.schema().index_of("p").unwrap();
                    let le = late
                        .column(ci)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let ea = eager
                        .column(ci)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    for r in 0..ea.len() {
                        assert_eq!(
                            le.value(r),
                            ea.value(r),
                            "row {r} k={k} desc={descending} nf={nulls_first}"
                        );
                    }
                }
            }
        }
    }

    /// A **string** single sort key must agree with the eager stable oracle too.
    ///
    /// The int and float keys each have this test; the string key — which reaches
    /// `top_k_indices_of` through a third path, `stable_sort_indices_bytes` — did not, so nothing
    /// pinned the one key type whose ordering is a hand-written comparator rather than arrow's.
    /// That gap is why replacing the path with a quickselect could be prototyped, measured and
    /// rejected on cost alone without any test objecting to the semantics.
    ///
    /// The payload column is what makes a divergence visible: with heavy ties on the key, a
    /// difference in *which* tied row survives shows up nowhere in the key column and everywhere
    /// in `p`. The values include a shared 8-byte pack and a literal NUL, the two cases the
    /// packed prefix key cannot settle on its own.
    #[test]
    fn parallel_top_n_string_key_matches_eager() {
        let n = 40_000usize;
        // Heavy ties, nulls, empty strings, a shared 8-byte pack that the prefix cannot settle,
        // and a NUL byte where another value simply ends.
        let key: Vec<Option<String>> = (0..n)
            .map(|i| match i % 97 {
                0 => None,
                1 => Some(String::new()),
                2 => Some("prefix8shared\0".to_string()),
                3 => Some("prefix8shared".to_string()),
                _ => Some(format!("k{:04}", (i * 13) % 250)),
            })
            .collect();
        let payload: Vec<i64> = (0..n as i64).collect();
        let batch = RecordBatch::try_from_iter(vec![
            (
                "k",
                Arc::new(arrow::array::StringArray::from(key)) as ArrayRef,
            ),
            ("p", Arc::new(Int64Array::from(payload)) as ArrayRef),
        ])
        .unwrap();
        let parts: Vec<RecordBatch> = [0usize, 7000, 16384, 23000, 32768, n]
            .windows(2)
            .map(|w| batch.slice(w[0], w[1] - w[0]))
            .collect();

        for descending in [false, true] {
            for nulls_first in [false, true] {
                let keys = vec![SortKey {
                    expr: Expr::Col { name: "k".into() },
                    descending,
                    nulls_first,
                }];
                for k in [1usize, 5, 100, 20_000] {
                    let locals: Vec<RecordBatch> = parts
                        .iter()
                        .map(|b| sort_batch(b, &keys, Some(k)).unwrap())
                        .collect();
                    let merged = materialize(&locals).unwrap();
                    let eager = sort_batch(&merged, &keys, Some(k)).unwrap();
                    let late = parallel_top_n(&parts, &keys, k).unwrap();

                    assert_eq!(late.num_rows(), eager.num_rows(), "k={k} desc={descending}");
                    let ci = eager.schema().index_of("p").unwrap();
                    let le = late
                        .column(ci)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    let ea = eager
                        .column(ci)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap();
                    for r in 0..ea.len() {
                        assert_eq!(
                            le.value(r),
                            ea.value(r),
                            "row {r} k={k} desc={descending} nf={nulls_first}"
                        );
                    }
                }
            }
        }
    }

    /// The shared [`RankBound`] must never change which rows a top-N keeps, or their order.
    ///
    /// Many small parts, so that the bound is established after the first few and then prunes
    /// the rest — run on **one** worker as well, where the parts are selected in order and every
    /// later one is guaranteed to see a tight bound, so the pruning path is certain to run rather
    /// than merely likely. Each leading key type the selections rank (byte prefix, integer radix,
    /// float radix) is crossed with a second key, both directions and both null placements, and
    /// the leading key ties heavily *at* the cut-off, which is where a non-strict skip would drop
    /// a row the answer needs. The payload column names every row, so order is compared exactly.
    #[test]
    fn the_rank_bound_never_changes_the_answer() {
        use arrow::array::StringArray;
        let n = 24_000usize;
        let s: Vec<Option<String>> = (0..n)
            .map(|i| match i % 41 {
                0 => None,
                1 => Some("a-shared-prefix-1".to_string()),
                2 => Some("a-shared-prefix-0".to_string()),
                _ => Some(format!("v{:03}", (i * 7) % 300)),
            })
            .collect();
        let int: Vec<Option<i64>> = (0..n)
            .map(|i| (i % 37 != 0).then_some(((i * 11) % 500) as i64 - 250))
            .collect();
        let flt: Vec<Option<f64>> = (0..n)
            .map(|i| match i % 53 {
                0 => None,
                1 => Some(-0.0),
                2 => Some(f64::NAN),
                _ => Some(((i * 3) % 400) as f64 / 4.0 - 50.0),
            })
            .collect();
        let tie: Vec<i64> = (0..n as i64).map(|i| (i * 17) % 5).collect();
        let batch = RecordBatch::try_from_iter(vec![
            ("s", Arc::new(StringArray::from(s)) as ArrayRef),
            ("i", Arc::new(Int64Array::from(int)) as ArrayRef),
            ("f", Arc::new(Float64Array::from(flt)) as ArrayRef),
            ("t", Arc::new(Int64Array::from(tie)) as ArrayRef),
            (
                "p",
                Arc::new(Int64Array::from_iter_values(0..n as i64)) as ArrayRef,
            ),
        ])
        .unwrap();
        let parts: Vec<RecordBatch> = (0..n)
            .step_by(500)
            .map(|o| batch.slice(o, 500.min(n - o)))
            .collect();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let payload = |b: &RecordBatch| -> Vec<i64> {
            let c = b.column(b.schema().index_of("p").unwrap());
            c.as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .values()
                .to_vec()
        };
        let key = |name: &str, descending: bool, nulls_first: bool| SortKey {
            expr: Expr::Col { name: name.into() },
            descending,
            nulls_first,
        };
        for lead in ["s", "i", "f"] {
            for descending in [false, true] {
                for nulls_first in [false, true] {
                    for keys in [
                        vec![key(lead, descending, nulls_first)],
                        vec![
                            key(lead, descending, nulls_first),
                            key("t", !descending, false),
                        ],
                    ] {
                        for k in [1usize, 7, 60] {
                            let want = payload(&sort_batch(&batch, &keys, Some(k)).unwrap());
                            let par = payload(&parallel_top_n(&parts, &keys, k).unwrap());
                            let serial =
                                payload(&one.install(|| parallel_top_n(&parts, &keys, k)).unwrap());
                            let what = format!(
                                "lead={lead} keys={} k={k} desc={descending} nf={nulls_first}",
                                keys.len()
                            );
                            assert_eq!(par, want, "{what}");
                            assert_eq!(serial, want, "one worker, {what}");
                        }
                    }
                }
            }
        }
    }

    /// Parallel sample-sort must match the serial sort in the **key-column sequence**
    /// (identical regardless of tie order — fully-tied rows carry identical key values)
    /// and in the **full-row multiset**.
    fn check_parallel_matches_serial(
        batch: &RecordBatch,
        keys: &[SortKey],
        col_names: &[&str],
        descending: bool,
        nulls_first: bool,
    ) {
        let serial = sort_batch(batch, keys, None).unwrap();
        // The sample-sort returns its ranges in key order; the sorted relation is their
        // concatenation.
        let ranges = parallel_sort_batch(batch, keys, None)
            .unwrap()
            .expect("parallel sort should engage");
        let parallel = arrow::compute::concat_batches(&batch.schema(), ranges.iter()).unwrap();

        // Encode a column's values as comparable tokens (null distinct from any value).
        let col_tokens = |b: &RecordBatch, name: &str| -> Vec<(u8, u64)> {
            let c = b.column(b.schema().index_of(name).unwrap());
            (0..c.len())
                .map(|i| {
                    if c.is_null(i) {
                        (0u8, 0)
                    } else if let Some(a) = c.as_any().downcast_ref::<Float64Array>() {
                        (1, a.value(i).to_bits())
                    } else {
                        (
                            1,
                            c.as_any().downcast_ref::<Int64Array>().unwrap().value(i) as u64,
                        )
                    }
                })
                .collect()
        };
        // Key-column sequences must match position-for-position.
        let key_names: Vec<&str> = keys
            .iter()
            .map(|k| match &k.expr {
                Expr::Col { name } => name.as_str(),
                _ => unreachable!("test uses column keys"),
            })
            .collect();
        for name in &key_names {
            assert_eq!(
                col_tokens(&serial, name),
                col_tokens(&parallel, name),
                "key '{name}' ordering differs (descending={descending}, nulls_first={nulls_first})"
            );
        }
        // Full-row multiset must be preserved.
        let rows = |b: &RecordBatch| -> Vec<Vec<(u8, u64)>> {
            let cols: Vec<Vec<(u8, u64)>> = col_names.iter().map(|n| col_tokens(b, n)).collect();
            let mut rows: Vec<Vec<(u8, u64)>> = (0..b.num_rows())
                .map(|i| cols.iter().map(|c| c[i]).collect())
                .collect();
            rows.sort_unstable();
            rows
        };
        assert_eq!(
            rows(&serial),
            rows(&parallel),
            "row multiset differs (descending={descending}, nulls_first={nulls_first})"
        );
    }

    /// A single-key sort whose key type has no specialized stable path (boolean here, and a
    /// NaN-bearing float that the radix declines) MUST still be stable: rows equal on the key
    /// keep input order. Before the fix this branch called arrow's UNSTABLE `sort_to_indices`,
    /// so ties came back in an arbitrary, input-size-dependent order — making the serial
    /// oracle, the parallel sample-sort's per-range sorts, and the external-merge-sort runs
    /// disagree on the payload of tied rows (a seq != par != spill divergence). The payload is
    /// a distinct ascending id, so any tie-order scramble shows as a non-ascending run.
    #[test]
    fn single_key_fallback_is_stable_on_ties() {
        use arrow::array::BooleanArray;
        let n = 4096usize;

        // Boolean key: two big tie groups (false, then true).
        let bk: Vec<bool> = (0..n).map(|i| i % 2 == 1).collect();
        let bp: Vec<i64> = (0..n as i64).collect();
        let bb = RecordBatch::try_from_iter(vec![
            ("k", Arc::new(BooleanArray::from(bk)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(bp)) as ArrayRef),
        ])
        .unwrap();
        // Float key with a NaN so the radix declines and the fallback path is taken; heavy
        // ties on 0.0 exercise the tie-break.
        let fk: Vec<f64> = (0..n)
            .map(|i| if i == 0 { f64::NAN } else { (i % 3) as f64 })
            .collect();
        let fp: Vec<i64> = (0..n as i64).collect();
        let fb = RecordBatch::try_from_iter(vec![
            ("k", Arc::new(Float64Array::from(fk)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(fp)) as ArrayRef),
        ])
        .unwrap();

        for (batch, label) in [(&bb, "bool"), (&fb, "float-nan")] {
            let keys = vec![SortKey {
                expr: Expr::Col { name: "k".into() },
                descending: false,
                nulls_first: false,
            }];
            let out = sort_batch(batch, &keys, None).unwrap();
            let kc = out.column(0);
            let pc = out.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            // A comparable per-row key token (null distinct from any value; NaN by bits) so a
            // run of equal keys can be identified without gathering.
            let tok = |i: usize| -> (u8, u64) {
                if kc.is_null(i) {
                    (0, 0)
                } else if let Some(b) = kc.as_any().downcast_ref::<BooleanArray>() {
                    (1, b.value(i) as u64)
                } else {
                    let f = kc.as_any().downcast_ref::<Float64Array>().unwrap();
                    (2, f.value(i).to_bits())
                }
            };
            // Within each run of equal keys the payload ids must be strictly ascending
            // (stable = input order preserved).
            for i in 1..out.num_rows() {
                if tok(i) == tok(i - 1) {
                    assert!(
                        pc.value(i) > pc.value(i - 1),
                        "{label}: tie order not stable at row {i}: {} !> {}",
                        pc.value(i),
                        pc.value(i - 1)
                    );
                }
            }
        }
    }

    /// The parallel path declines for a small input (sampling + partition overhead would
    /// dominate), so the caller uses the serial sort.
    #[test]
    fn parallel_sort_declines_small() {
        let small = RecordBatch::try_from_iter(vec![(
            "k",
            Arc::new(Float64Array::from(vec![3.0, 1.0, 2.0])) as ArrayRef,
        )])
        .unwrap();
        let keys = vec![SortKey {
            expr: bc_expr::Expr::Col { name: "k".into() },
            descending: false,
            nulls_first: false,
        }];
        assert!(parallel_sort_batch(&small, &keys, None).unwrap().is_none());
    }

    /// A large **string** leading key now range-partitions and sorts in parallel, and the
    /// result is identical to the serial oracle (ties resolve to input order on both paths
    /// via the stable string permutation).
    #[test]
    fn parallel_sort_handles_string_key_identically_to_serial() {
        let n = 200_000usize;
        let strs: Vec<String> = (0..n).map(|i| format!("s{}", i % 1000)).collect();
        let str_batch = RecordBatch::try_from_iter(vec![
            (
                "k",
                Arc::new(arrow::array::StringArray::from(strs)) as ArrayRef,
            ),
            (
                "p",
                Arc::new(arrow::array::Int64Array::from(
                    (0..n as i64).collect::<Vec<_>>(),
                )) as ArrayRef,
            ),
        ])
        .unwrap();
        for (descending, nulls_first) in [(false, false), (true, false), (false, true)] {
            let keys = vec![SortKey {
                expr: Expr::Col { name: "k".into() },
                descending,
                nulls_first,
            }];
            let ranges = parallel_sort_batch(&str_batch, &keys, None)
                .unwrap()
                .expect("string sample-sort should engage on a large input");
            let par = arrow::compute::concat_batches(&str_batch.schema(), ranges.iter()).unwrap();
            let seq = sort_batch(&str_batch, &keys, None).unwrap();
            assert_eq!(
                seq, par,
                "descending={descending} nulls_first={nulls_first}"
            );
        }
    }

    /// A `Null`-typed (all-null) sort key has no natural order — arrow's sort kernels reject
    /// it, which turned `ORDER BY <all-null col>` into a hard error on a path DuckDB runs
    /// fine. It must instead sort as all-equal: with a real secondary key present, the result
    /// is ordered by that key; with only the null key, the input order is preserved (stable).
    /// Covers both the top-N (`limit`) and full-sort code paths.
    #[test]
    fn null_typed_sort_key_orders_by_remaining_keys() {
        // `n` (Null type) is the leading key; `y` is a real Int64 tiebreak; `p` a distinct
        // payload proving stability. Rows deliberately out of `y` order on input.
        let ys = vec![3i64, 1, 2, 1, 3];
        let ps = vec![10i64, 11, 12, 13, 14];
        let batch = RecordBatch::try_from_iter(vec![
            (
                "n",
                Arc::new(arrow::array::NullArray::new(ys.len())) as ArrayRef,
            ),
            ("y", Arc::new(Int64Array::from(ys)) as ArrayRef),
            ("p", Arc::new(Int64Array::from(ps)) as ArrayRef),
        ])
        .unwrap();

        // ORDER BY n, y  → the null key contributes nothing; rows come out in `y` order,
        // ties on `y` (rows p=11,13) resolved to input order (11 before 13).
        let keys = vec![
            SortKey {
                expr: Expr::Col { name: "n".into() },
                descending: false,
                nulls_first: false,
            },
            SortKey {
                expr: Expr::Col { name: "y".into() },
                descending: false,
                nulls_first: false,
            },
        ];
        let out = sort_batch(&batch, &keys, None).expect("null-typed key must not error");
        let p = out.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(
            p.values(),
            &[11, 13, 12, 10, 14],
            "ordered by y, stable ties"
        );

        // Top-N (limit) path over the same keys: the first 3 by `y`.
        let topn = sort_batch(&batch, &keys, Some(3)).expect("null-typed top-N must not error");
        let p = topn
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(p.values(), &[11, 13, 12]);

        // ORDER BY n alone → all rows equal, input order preserved (stable no-op sort).
        let only_null = vec![SortKey {
            expr: Expr::Col { name: "n".into() },
            descending: true,
            nulls_first: true,
        }];
        let out = sort_batch(&batch, &only_null, None).expect("sole null key must not error");
        let p = out.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(p.values(), &[10, 11, 12, 13, 14], "input order preserved");
    }
}

#[cfg(test)]
mod window_frame_tests {
    use super::*;
    use bc_ir::{FrameBound, FrameUnits, WindowFrame};

    fn frame(units: FrameUnits, start: FrameBound, end: FrameBound) -> Option<WindowFrame> {
        Some(WindowFrame { units, start, end })
    }

    /// A value-based `RANGE` offset maps through as a `RANGE` frame carrying its offsets,
    /// and the bound is searched against the order key's values. What must NOT happen is a
    /// silent downgrade to the peer-`RANGE` running aggregate, which is a
    /// different frame and therefore a wrong answer.
    #[test]
    fn numeric_range_offsets_map_through_intact() {
        for (start, end) in [
            (FrameBound::Preceding { n: 2 }, FrameBound::CurrentRow),
            (FrameBound::CurrentRow, FrameBound::Following { n: 3 }),
            (
                FrameBound::Preceding { n: 1 },
                FrameBound::Following { n: 1 },
            ),
        ] {
            let got = map_frame(frame(FrameUnits::Range, start, end))
                .expect("a value RANGE frame must map")
                .expect("a value RANGE frame must produce a frame");
            assert_eq!(got.unit, window_frame::FrameUnit::Range);
            assert_eq!(got.start, map_bound(start), "start offset must survive");
            assert_eq!(got.end, map_bound(end), "end offset must survive");
        }
    }

    /// Peer-shaped `RANGE` bounds are exactly representable, so they still map.
    #[test]
    fn peer_range_bounds_still_map() {
        let got = map_frame(frame(
            FrameUnits::Range,
            FrameBound::UnboundedPreceding,
            FrameBound::CurrentRow,
        ))
        .expect("peer RANGE must not error")
        .expect("peer RANGE must produce a frame");
        assert_eq!(got.unit, window_frame::FrameUnit::Range);
    }

    /// `ROWS` and `GROUPS` count positions, so a numeric offset is exact for both and
    /// must keep working — the rejection is specific to value-based `RANGE`.
    #[test]
    fn rows_and_groups_offsets_are_unaffected() {
        for units in [FrameUnits::Rows, FrameUnits::Groups] {
            let got = map_frame(frame(
                units,
                FrameBound::Preceding { n: 2 },
                FrameBound::Following { n: 1 },
            ))
            .expect("numeric offset is exact for rows/groups")
            .expect("must produce a frame");
            assert!(matches!(got.start, window_frame::FrameBound::Preceding(2)));
        }
    }

    /// No frame at all stays `None` (the default running frame), and that is not an error.
    #[test]
    fn absent_frame_is_none() {
        assert!(map_frame(None)
            .expect("absent frame is not an error")
            .is_none());
    }
}

#[cfg(test)]
mod topn_bound_tests {
    use super::*;
    use arrow::array::Int64Array;
    use bc_expr::Expr;
    use std::sync::Arc;

    /// `clustered` puts each morsel's keys in its own ascending band, the way time-ordered or
    /// key-partitioned data arrives; otherwise every morsel draws from the whole range, which is
    /// the shape the bound provably cannot help.
    fn morsels(count: usize, rows: usize, clustered: bool) -> Vec<RecordBatch> {
        (0..count)
            .map(|m| {
                let k: Int64Array = (0..rows)
                    .map(|i| {
                        Some(if clustered {
                            (m * rows + i) as i64
                        } else {
                            ((m * rows + i).wrapping_mul(2_654_435_761) % 1_000_000_007) as i64
                        })
                    })
                    .collect();
                let payload: Int64Array = (0..rows).map(|i| Some(i as i64)).collect();
                RecordBatch::try_from_iter(vec![
                    ("k", Arc::new(k) as ArrayRef),
                    ("p", Arc::new(payload) as ArrayRef),
                ])
                .expect("morsel")
            })
            .collect()
    }

    fn keys() -> Vec<SortKey> {
        vec![SortKey {
            expr: Expr::Col { name: "k".into() },
            descending: false,
            nulls_first: false,
        }]
    }

    /// What the bound is worth, as the two costs it trades: selecting a morsel's local top-k
    /// against reading its key range. Ignored by default — it is a measurement, not a contract.
    ///
    /// ```text
    /// cargo test --release -p bc-interp topn_bound_tests -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing study for the top-N morsel skip; run with --release -- --ignored"]
    fn report_the_top_n_skip_saving() {
        const MORSELS: usize = 256;
        const ROWS: usize = 16_384;
        let keys = keys();

        for (shape, clustered) in [("clustered", true), ("random", false)] {
            let parts = morsels(MORSELS, ROWS, clustered);
            for k in [10_usize, 100, 1_000] {
                // Cost of the work a skip avoids: one morsel's selection, plus the narrow gather.
                let key_arrays: Vec<ArrayRef> = keys
                    .iter()
                    .map(|key| normalize_sort_key(key.expr.eval(&parts[0]).unwrap()))
                    .collect();
                let mut select_ms = f64::MAX;
                let mut range_ms = f64::MAX;
                for _ in 0..20 {
                    let t = std::time::Instant::now();
                    std::hint::black_box(
                        top_k_indices_of(&key_arrays, &keys, ROWS, k, &RankBound::unbounded())
                            .unwrap(),
                    );
                    select_ms = select_ms.min(t.elapsed().as_secs_f64() * 1e3);
                    let t = std::time::Instant::now();
                    std::hint::black_box(bc_runtime::topn::i64_key_range(&key_arrays[0]));
                    range_ms = range_ms.min(t.elapsed().as_secs_f64() * 1e3);
                }

                // How many morsels the bound actually excludes, replaying the operator's sequence
                // single-threaded so the count is deterministic.
                let bound = bc_runtime::topn::TopNBound::new(false);
                let mut skipped = 0usize;
                for b in &parts {
                    let ka: Vec<ArrayRef> = keys
                        .iter()
                        .map(|key| normalize_sort_key(key.expr.eval(b).unwrap()))
                        .collect();
                    if let Some((min, max)) = bc_runtime::topn::i64_key_range(&ka[0]) {
                        if bound.excludes_range(min, max) {
                            skipped += 1;
                            continue;
                        }
                    }
                    let idx =
                        top_k_indices_of(&ka, &keys, b.num_rows(), k, &RankBound::unbounded())
                            .unwrap();
                    if idx.len() == k {
                        let cand = bc_runtime::gather::take_column(ka[0].as_ref(), &idx).unwrap();
                        if let Some(v) = bound.candidate_bound(&cand) {
                            bound.publish(v);
                        }
                    }
                }
                println!(
                "{shape:>9} k={k:>5}: select {select_ms:>7.3} ms/morsel, range {range_ms:>7.3} \
                 ms/morsel ({:>5.1}x cheaper), skipped {skipped}/{MORSELS}, gauge_off={}",
                select_ms / range_ms,
                bound.is_off()
            );
            }
        }
    }
}

#[cfg(test)]
mod topn_resplit_tests {
    use super::*;
    use arrow::array::{AsArray, Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field, Int64Type, Schema};

    fn batch(values: Vec<i64>) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
        ]));
        let s: Vec<String> = values.iter().map(|v| format!("v{v:04}")).collect();
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(values)),
                Arc::new(StringArray::from(s)),
            ],
        )
        .expect("batch")
    }

    fn keys() -> Vec<SortKey> {
        vec![SortKey {
            expr: bc_expr::Expr::Col { name: "k".into() },
            descending: false,
            nulls_first: false,
        }]
    }

    /// Re-cutting must not move a row. The selection is compared against the *same* function
    /// on the un-split input, which is the oracle it has to match — and the fixture ties the
    /// key heavily, because ties are the only place a changed `(part, row)` tie-break could
    /// show up at all.
    #[test]
    fn resplitting_selects_exactly_what_the_unsplit_input_does() {
        for tie_width in [1i64, 7, 100] {
            let rows: Vec<i64> = (0..40_000).map(|i| i % tie_width).collect();
            let one = vec![batch(rows.clone())];
            let many: Vec<RecordBatch> = rows.chunks(4_000).map(|c| batch(c.to_vec())).collect();
            for k in [1usize, 10, 500] {
                let a = parallel_top_n(&one, &keys(), k).expect("one part");
                let b = parallel_top_n(&many, &keys(), k).expect("many parts");
                assert_eq!(a.num_rows(), b.num_rows(), "tie_width={tie_width} k={k}");
                assert_eq!(
                    a.column(1).as_ref(),
                    b.column(1).as_ref(),
                    "tie_width={tie_width} k={k}: the surviving rows differ"
                );
            }
        }
    }

    /// The control: the fixture really is the shape that re-splits, and the cut is contiguous
    /// and total. Without this the test above passes whether or not `split_for_workers` fires.
    #[test]
    fn a_single_large_part_is_cut_into_contiguous_pieces() {
        let one = vec![batch((0..40_000).collect())];
        let split = split_for_workers(&one, 8).expect("one part under eight workers re-splits");
        assert!(split.len() > 1);
        assert_eq!(
            split.iter().map(RecordBatch::num_rows).sum::<usize>(),
            40_000
        );
        let seen: Vec<i64> = split
            .iter()
            .flat_map(|b| b.column(0).as_primitive::<Int64Type>().values().to_vec())
            .collect();
        assert_eq!(
            seen,
            (0..40_000).collect::<Vec<i64>>(),
            "order must survive"
        );
    }

    /// And it declines where cutting would only add scheduling: enough parts already, or
    /// pieces already at the target.
    #[test]
    fn it_declines_when_there_is_nothing_to_gain() {
        let many: Vec<RecordBatch> = (0..8).map(|i| batch(vec![i; 1_000])).collect();
        assert!(
            split_for_workers(&many, 8).is_none(),
            "one part per worker already"
        );
        assert!(
            split_for_workers(&many, 1).is_none(),
            "a single worker cannot use more"
        );
        let tiny = vec![batch(vec![1; 100])];
        assert!(
            split_for_workers(&tiny, 8).is_none(),
            "below the split floor"
        );
    }
}

#[cfg(test)]
mod top_k_selection_tests {
    use std::sync::Arc;

    use arrow::array::{
        Float64Array, Int64Array, StringArray, TimestampMicrosecondArray, UInt32Array,
    };

    use super::*;

    /// The stable sort the selection must agree with, defined independently of both
    /// implementations: arrow's own comparator for the type, with the input position breaking
    /// every remaining tie. This is the definition [`top_k_single_key`] claims to match.
    fn stable_full_sort(values: &ArrayRef, opts: SortOptions) -> Vec<u32> {
        let cmp = arrow::array::make_comparator(values.as_ref(), values.as_ref(), opts)
            .expect("comparable type");
        let mut idx: Vec<u32> = (0..values.len() as u32).collect();
        idx.sort_by(|&a, &b| cmp(a as usize, b as usize).then(a.cmp(&b)));
        idx
    }

    /// Every `k`, every direction, every null placement: selecting must return exactly the first
    /// `k` rows of the stable sort. Declining (`None`) is allowed — the caller then full-sorts —
    /// so the assertion only fires on a selection that ran and disagreed.
    fn assert_selects_like_a_sort(values: ArrayRef) {
        let n = values.len();
        for descending in [false, true] {
            for nulls_first in [false, true] {
                let opts = SortOptions {
                    descending,
                    nulls_first,
                };
                let full = stable_full_sort(&values, opts);
                for k in 1..=n {
                    let Some(sel) = top_k_single_key(&values, opts, k, &RankBound::unbounded())
                    else {
                        continue;
                    };
                    assert_eq!(
                        sel.values(),
                        &full[..k],
                        "k={k} descending={descending} nulls_first={nulls_first} \
                         type={:?}",
                        values.data_type()
                    );
                }
            }
        }
    }

    #[test]
    fn int64_with_nulls_ties_and_extremes() {
        assert_selects_like_a_sort(Arc::new(Int64Array::from(vec![
            Some(5i64),
            None,
            Some(-3),
            Some(5),
            Some(0),
            None,
            Some(i64::MIN),
            Some(i64::MAX),
            Some(-3),
            Some(5),
        ])) as ArrayRef);
    }

    #[test]
    fn uint32_and_timestamps_rank_like_their_sort() {
        assert_selects_like_a_sort(Arc::new(UInt32Array::from(vec![
            Some(7u32),
            Some(0),
            None,
            Some(u32::MAX),
            Some(7),
        ])) as ArrayRef);
        assert_selects_like_a_sort(Arc::new(TimestampMicrosecondArray::from(vec![
            Some(1_700_000_000_000_000i64),
            None,
            Some(-1),
            Some(0),
            Some(1_700_000_000_000_000),
        ])) as ArrayRef);
    }

    /// The bit patterns that make raw-bit reasoning disagree with SQL: signed zeros, both NaN
    /// signs, and the infinities. The float ranking is a total order (`f64::total_cmp`), so it
    /// must place all of them where arrow's comparator does — including the negative NaN the
    /// radix declines to encode at all.
    #[test]
    fn float64_signed_zeros_nans_and_infinities() {
        assert_selects_like_a_sort(Arc::new(Float64Array::from(vec![
            Some(0.0f64),
            Some(-0.0),
            None,
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(f64::NAN),
            Some(-f64::NAN),
            Some(1.5),
            Some(-1.5),
            Some(0.0),
        ])) as ArrayRef);
    }

    #[test]
    fn strings_with_nulls_shared_prefixes_and_empties() {
        assert_selects_like_a_sort(Arc::new(StringArray::from(vec![
            Some("zebra"),
            None,
            Some(""),
            Some("alpha"),
            Some("alphabet"),
            Some("alpha"),
            None,
            Some("aaaaaaaaaa1"),
            Some("aaaaaaaaaa0"),
            Some("\u{0}"),
        ])) as ArrayRef);
    }

    /// A key longer than the packed prefix, sharing every one of its first eight bytes, is the
    /// shape the candidate budget exists for: the pack settles nothing, so *every* row is a
    /// candidate.
    ///
    /// **This asserted that the selection must *decline* here, and that is no longer the
    /// contract.** The premise was that declining is cheaper than trying — true while the only
    /// alternative was a full sort attempted twice, and false once
    /// `byte_sort::top_k_by_comparison` gave the decline path an `O(n)` selection over the key
    /// bytes. Measured on 6,000,000 rows of a column whose first nine characters are constant,
    /// `ORDER BY s LIMIT 10`: **36.0 ms declining to the full sort, 10.5 ms selecting**
    /// (DuckDB 4.6 ms, so 8.7x -> 2.3x). So what must hold is no longer "it declines" but the
    /// stronger property that it selects *and is right*: the same rows a stable full sort
    /// keeps, in the same order.
    #[test]
    fn a_column_whose_prefix_settles_nothing_still_selects_correctly() {
        let values: ArrayRef = Arc::new(StringArray::from(
            (0..4_000)
                .map(|i| format!("https://example.com/{i:08}"))
                .collect::<Vec<_>>(),
        ));
        let opts = SortOptions::default();
        for k in [1usize, 10, 100] {
            let sel = top_k_single_key(&values, opts, k, &RankBound::unbounded())
                .expect("a prefix that settles nothing is selected on its bytes instead");
            assert_eq!(sel.values(), &stable_full_sort(&values, opts)[..k], "k={k}");
        }
    }

    /// The same shared-prefix column, but few enough rows to stay inside the budget: the
    /// selection runs and still has to be right, because the exact pass — not the pack — is
    /// what orders the survivors.
    #[test]
    fn a_shared_prefix_within_budget_still_orders_by_the_whole_value() {
        let values: ArrayRef = Arc::new(StringArray::from(
            (0..40)
                .rev()
                .map(|i| format!("https://example.com/{i:08}"))
                .collect::<Vec<_>>(),
        ));
        let opts = SortOptions::default();
        let sel = top_k_single_key(&values, opts, 3, &RankBound::unbounded())
            .expect("inside the candidate budget");
        assert_eq!(sel.values(), &stable_full_sort(&values, opts)[..3]);
    }

    /// The multi-key narrowing must select exactly what a full multi-key stable sort would keep,
    /// including when the leading key ties heavily across the cut — which is the shape a
    /// `ORDER BY count DESC, name` has, and the one where the remaining keys decide the answer.
    #[test]
    fn multi_key_narrowing_matches_the_full_sort() {
        let n = 4_000usize;
        // A leading key with only 40 distinct values guarantees ties straddle every threshold;
        // the second key is what actually orders them, and the third is a pure tie-break.
        let lead: Vec<Option<i64>> = (0..n)
            .map(|i| {
                if i % 211 == 0 {
                    None
                } else {
                    Some(((i * 7) % 40) as i64)
                }
            })
            .collect();
        let mid: Vec<Option<String>> = (0..n)
            .map(|i| match i % 97 {
                0 => None,
                _ => Some(format!("name{:04}", (i * 13) % 300)),
            })
            .collect();
        let tail: Vec<i64> = (0..n as i64).collect();
        let key_arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(lead)),
            Arc::new(StringArray::from(mid)),
            Arc::new(Int64Array::from(tail)),
        ];
        for descending in [false, true] {
            for nulls_first in [false, true] {
                let keys: Vec<SortKey> = ["a", "b", "c"]
                    .iter()
                    .map(|name| SortKey {
                        expr: bc_expr::Expr::Col {
                            name: (*name).into(),
                        },
                        descending,
                        nulls_first,
                    })
                    .collect();
                let cmp = row_comparator(&key_arrays, &keys).unwrap();
                let mut full: Vec<u32> = (0..n as u32).collect();
                full.sort_by(&cmp);
                for k in [1usize, 10, 137, 2_000] {
                    let got =
                        top_k_by_leading_key(&key_arrays, &keys, n, k, &RankBound::unbounded())
                            .unwrap()
                            .expect("a 40-value leading key narrows inside the candidate budget");
                    assert_eq!(
                        got.values(),
                        &full[..k],
                        "k={k} descending={descending} nulls_first={nulls_first}"
                    );
                }
            }
        }
    }

    /// A leading key that is nearly constant separates nothing, so the narrowing has to decline
    /// rather than hand the exact pass the whole morsel — otherwise the shape pays for the
    /// attempt *and* for the quickselect that follows it.
    #[test]
    fn a_leading_key_that_separates_nothing_declines() {
        let n = 8_000usize;
        let key_arrays: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1i64; n])),
            Arc::new(Int64Array::from((0..n as i64).collect::<Vec<_>>())),
        ];
        let keys: Vec<SortKey> = ["a", "b"]
            .iter()
            .map(|name| SortKey {
                expr: bc_expr::Expr::Col {
                    name: (*name).into(),
                },
                descending: false,
                nulls_first: false,
            })
            .collect();
        assert!(
            top_k_by_leading_key(&key_arrays, &keys, n, 10, &RankBound::unbounded())
                .unwrap()
                .is_none(),
            "a constant leading key must fall back rather than collect every row"
        );
    }

    /// A column of nothing but nulls has no live row to rank, so the answer is decided entirely
    /// by `nulls_first` — and the selection must still produce it rather than divide by the
    /// live count.
    #[test]
    fn all_null_and_single_row_columns() {
        assert_selects_like_a_sort(Arc::new(Int64Array::from(
            vec![None, None, None] as Vec<Option<i64>>
        )) as ArrayRef);
        assert_selects_like_a_sort(Arc::new(Int64Array::from(vec![Some(1i64)])) as ArrayRef);
        assert_eq!(
            top_k_single_key(
                &(Arc::new(Int64Array::from(vec![Some(1i64), Some(2)])) as ArrayRef),
                SortOptions::default(),
                0,
                &RankBound::unbounded(),
            )
            .expect("zero rows is a valid selection")
            .len(),
            0
        );
    }
}

#[cfg(test)]
mod decimal_sort_key_tests {
    use super::*;
    use arrow::array::{Array, Decimal128Array};
    use arrow::compute::{lexsort_to_indices, SortColumn};
    use arrow::datatypes::{Field, Schema};
    use bc_expr::Expr;

    /// A decimal column with nulls, negatives, ties, and values that differ only in their
    /// fractional digits -- the ones arrow's scale-dividing `Decimal128 -> Int64` cast would
    /// merge, and the reinterpretation must keep apart.
    fn decimals(precision: u8, n: usize) -> ArrayRef {
        let vals: Vec<Option<i128>> = (0..n)
            .map(|i| match i % 11 {
                0 => None,
                1 => Some(-((i as i128) * 7 % 1000)),
                2 => Some(12_345),
                3 => Some(12_346),
                _ => Some(((i as i128) * 7_919) % 100_003 - 50_000),
            })
            .collect();
        Arc::new(
            Decimal128Array::from(vals)
                .with_precision_and_scale(precision, 2)
                .unwrap(),
        )
    }

    fn batch(col: ArrayRef) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "d",
            col.data_type().clone(),
            true,
        )]));
        RecordBatch::try_new(schema, vec![col]).unwrap()
    }

    fn key(descending: bool, nulls_first: bool) -> SortKey {
        SortKey {
            expr: Expr::Col { name: "d".into() },
            descending,
            nulls_first,
        }
    }

    /// The comparator order on the untouched decimal column, with the row index as the
    /// tie-break every stable path resolves ties to.
    fn oracle(col: &ArrayRef, k: &SortKey) -> Vec<u32> {
        let row = Arc::new(arrow::array::UInt32Array::from_iter_values(
            0..col.len() as u32,
        ));
        let cols = [
            SortColumn {
                values: Arc::clone(col),
                options: Some(SortOptions {
                    descending: k.descending,
                    nulls_first: k.nulls_first,
                }),
            },
            SortColumn {
                values: row,
                options: None,
            },
        ];
        lexsort_to_indices(&cols, None).unwrap().values().to_vec()
    }

    #[test]
    fn a_decimal_key_narrows_to_its_unscaled_integers() {
        let narrow = normalize_sort_key(decimals(15, 50));
        assert_eq!(narrow.data_type(), &DataType::Int64);
        assert_eq!(narrow.null_count(), 5);
        // Wider than 18 digits, a value past `i64` keeps the comparator path.
        let huge: ArrayRef = Arc::new(
            Decimal128Array::from(vec![Some(i128::from(i64::MAX) * 4), Some(1)])
                .with_precision_and_scale(38, 2)
                .unwrap(),
        );
        assert!(matches!(
            normalize_sort_key(huge).data_type(),
            DataType::Decimal128(38, 2)
        ));
        assert!(
            matches!(
                normalize_sort_key(decimals(38, 50)).data_type(),
                DataType::Decimal128(38, 2)
            ),
            "a wide type never narrows, even when every value would fit: the key type of a \
             batch must not depend on its values"
        );
    }

    /// `n` rows of `(d: DECIMAL(38, 18), id: Int64)`. A `small` batch holds values in
    /// `[0, 9)`, whose unscaled integers fit an `i64`; otherwise they lie in `[10, 19)`, past
    /// `i64::MAX` once scaled by `10^18`. Values repeat, so ties are exercised, and `id` makes
    /// the row order observable.
    fn wide_decimal_batch(base: usize, n: usize, small: bool) -> RecordBatch {
        let hundredth = 10_i128.pow(16);
        let offset = if small { 0 } else { 1_000 };
        let d: Vec<Option<i128>> = (base..base + n)
            .map(|i| Some((offset + ((i * 7_919) % 900) as i128) * hundredth))
            .collect();
        let d = Decimal128Array::from(d)
            .with_precision_and_scale(38, 18)
            .unwrap();
        let id = Int64Array::from_iter_values((base..base + n).map(|i| i as i64));
        RecordBatch::try_from_iter(vec![
            ("d", Arc::new(d) as ArrayRef),
            ("id", Arc::new(id) as ArrayRef),
        ])
        .unwrap()
    }

    /// Batches of one wide decimal column must get one key type whatever their magnitudes.
    /// When the narrowing read the values, a batch of small values got an `Int64` key and a
    /// batch of large ones a `Decimal128` key: the parallel top-N's concatenation of the
    /// per-morsel candidates failed, and the spilling merge, whose row converter is built from
    /// the first batch it reads, refused the second run. Both orders of the two batches and both
    /// directions are compared row for row against the serial sort of the whole relation.
    #[test]
    fn a_wide_decimal_key_mixing_magnitudes_across_batches_sorts_as_one_column() {
        let small = wide_decimal_batch(0, 3_000, true);
        let large = wide_decimal_batch(3_000, 3_000, false);
        let key_type = |b: &RecordBatch| {
            normalize_sort_key(Arc::clone(b.column(0)))
                .data_type()
                .clone()
        };
        assert_eq!(key_type(&small), key_type(&large));

        for parts in [
            vec![small.clone(), large.clone()],
            vec![large.clone(), small.clone()],
        ] {
            let whole = materialize(&parts).unwrap();
            for descending in [false, true] {
                let keys = vec![key(descending, false)];
                let want = sort_batch(&whole, &keys, None).unwrap();
                // Positive control: the answer really draws from one batch at each end.
                let first = want.column(0).as_any().downcast_ref::<Decimal128Array>();
                assert_eq!(first.unwrap().value(0) >= 10_i128.pow(19), descending);

                let top = parallel_top_n(&parts, &keys, 5).unwrap();
                assert_eq!(top, want.slice(0, 5), "top-N descending={descending}");

                let dir = std::env::temp_dir().join(format!(
                    "bc_wide_decimal_sort_{descending}_{}",
                    std::process::id()
                ));
                let (sorted, _) = external_sort::external_merge_sort(
                    parts.clone(),
                    &keys,
                    &dir,
                    2,
                    1,
                    bc_runtime::agg::spill::SpillCodec::None,
                    None,
                )
                .unwrap();
                let _ = std::fs::remove_dir_all(&dir);
                assert_eq!(
                    materialize(&sorted).unwrap(),
                    want,
                    "external sort descending={descending}"
                );
            }
        }
    }

    /// Serial, parallel sample-sort and top-N all order a decimal key exactly as the comparator
    /// does on the decimal itself. 300,000 rows clears `PARALLEL_SORT_MIN_ROWS`.
    #[test]
    fn every_sort_path_orders_a_decimal_key_as_the_comparator_does() {
        for n in [1_000, 300_000] {
            let col = decimals(15, n);
            let b = batch(Arc::clone(&col));
            for (descending, nulls_first) in [(false, false), (true, true), (true, false)] {
                let k = key(descending, nulls_first);
                let want = oracle(&col, &k);
                let serial = sort_indices(&b, std::slice::from_ref(&k), None).unwrap();
                assert_eq!(serial.values().to_vec(), want, "serial n={n} {descending}");
                let top = sort_indices(&b, std::slice::from_ref(&k), Some(17)).unwrap();
                assert_eq!(top.values().to_vec(), want[..17], "top-N n={n}");
                let parallel = parallel_sort_batch(&b, std::slice::from_ref(&k), None).unwrap();
                assert_eq!(
                    parallel.is_some(),
                    n >= 300_000,
                    "sample-sort must take a large key"
                );
                if let Some(parts) = parallel {
                    let got = materialize(&parts).unwrap();
                    let expect = take_batch(&b, &arrow::array::UInt32Array::from(want)).unwrap();
                    assert_eq!(got.column(0).as_ref(), expect.column(0).as_ref());
                }
            }
        }
    }
}
