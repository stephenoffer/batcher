//! `bc-codegen` — a Cranelift JIT backend for `bc-expr` scalar expressions.
//!
//! # What this does
//!
//! [`compile_and_eval`] takes a [`bc_expr::Expr`] and an Arrow
//! [`RecordBatch`](arrow::array::RecordBatch), compiles the expression to native
//! machine code with Cranelift, and runs it once over the whole batch, producing
//! a single result [`ArrayRef`](arrow::array::ArrayRef). The output is bit-for-bit
//! identical to `bc_expr::Expr::eval` on the supported subset — that is the
//! contract that lets the interpreter act as a differential oracle for the JIT
//! (see the tests in this crate).
//!
//! # Supported subset
//!
//! Only a numeric, null-free subset compiles. Anything outside it returns
//! [`CodegenError::Unsupported`] so the caller can fall back to the interpreter:
//!
//! * `Col` — an `Int64` or `Float64` column with `null_count() == 0`.
//! * `Lit` — `Int` or `Float` literals (Bool/Str are unsupported).
//! * `Binary` with `Add`/`Sub`/`Mul`/`Div`/`Mod` (arithmetic),
//!   `Eq`/`Ne`/`Lt`/`Le`/`Gt`/`Ge` (comparison), or `And`/`Or` over two boolean
//!   sub-results (e.g. compound filter predicates).
//! * `Not` of a boolean sub-result.
//! * `Case` (`CASE WHEN`) over the numeric subset: every `WHEN` is a boolean
//!   predicate and every `THEN`/`ELSE` is numeric; lowered to a `select` chain
//!   in the interpreter's reverse-fold order (first matching `WHEN` wins).
//!
//! Type promotion matches Arrow / `bc-expr`: if *any* operand in a subtree is
//! `f64` the whole subtree is computed in `f64` (with `i64 -> f64` conversions
//! inserted as needed); otherwise it is computed in `i64`. Comparisons produce a
//! `BooleanArray`; arithmetic produces an `Int64Array` or `Float64Array`
//! depending on whether the operands promoted to float.
//!
//! `IsNull`/`IsNotNull`, string/date/list/struct functions, string
//! columns, and any column containing nulls are all `Unsupported`.
//!
//! # How `bc-interp` uses this
//!
//! The interpreter tier tries the JIT first and silently falls back on any
//! `Unsupported` (or other [`CodegenError`]) result:
//!
//! ```ignore
//! match bc_codegen::compile_and_eval(expr, batch) {
//!     Ok(array) => array,
//!     Err(_) => expr.eval(batch)?, // interpreter oracle
//! }
//! ```
//!
//! Because the interpreter materializes a full intermediate `ArrayRef` for every
//! sub-expression, a compound expression like `(a - b) * c` allocates two
//! temporary arrays and makes three kernel passes. The JIT instead fuses the
//! whole tree into one tight loop over the row index, computing each output
//! element in registers and writing it straight to the result buffer — no
//! intermediate arrays, one pass. The win grows with expression depth.
//!
//! # ABI of the generated function
//!
//! The compiled function has the signature (all pointers are non-null, aligned,
//! and valid for `n` elements):
//!
//! ```text
//! fn(n: i64, col0: *const u8, col1: *const u8, ..., out: *mut u8)
//! ```
//!
//! Each `colK` points at the raw values buffer of the K-th referenced column
//! (`PrimitiveArray::values()`, i.e. `&[i64]` or `&[f64]`), in stable
//! first-seen order. `out` points at a freshly allocated output buffer: `n` `i64`s
//! for integer arithmetic, `n` `f64`s for float arithmetic, or — for a boolean
//! result — a packed Arrow bitmask of `ceil(n/8)` zero-initialized bytes the loop
//! OR-s one bit per row into (LSB-first), so the result `BooleanArray` wraps it
//! with no per-element repack. The loop body reads `colK[i]`, evaluates the
//! expression, and writes row `i` of `out`.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::{ArrayRef, AsArray, BooleanArray, PrimitiveArray, RecordBatch};
use arrow::buffer::{BooleanBuffer, Buffer, NullBuffer, ScalarBuffer};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Date32Type, Float64Type, Int64Type, TimeUnit,
    TimestampMicrosecondType,
};

use cranelift_codegen::ir::{types, Type};
use cranelift_jit::JITModule;

use crate::analyze::analyze;
use crate::compile::{compile, compile_simd};
use crate::kleene::{is_null_propagating, needs_kleene};

mod analyze;
mod cache;
mod compile;
mod emit;
mod kleene;
mod simd;

pub use crate::cache::compile_expr_cached;

/// Errors surfaced by the JIT backend. `Unsupported` is the signal for the
/// caller to fall back to the interpreter; the rest are genuine failures.
#[derive(Debug, thiserror::Error)]
pub enum CodegenError {
    /// The expression (or a column type) is outside the compilable subset.
    #[error("unsupported by JIT backend: {0}")]
    Unsupported(String),

    /// A column referenced by the expression is absent from the batch.
    #[error("unknown column: {0}")]
    UnknownColumn(String),

    /// Cranelift failed to build or finalize the function.
    #[error("cranelift error: {0}")]
    Cranelift(String),
}

/// The scalar type a sub-expression evaluates to in the generated code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ScalarTy {
    I64,
    F64,
    Bool,
    /// A `Date32` column or date literal: physically an `i32` day count, loaded and
    /// sign-extended to `i64` and usable **only** as a comparison operand (against
    /// another `Date32`). Arrow compares `Date32` by its `i32` value and signed
    /// extension preserves that ordering, so the JIT comparison is bit-for-bit
    /// identical to the interpreter. Arithmetic/math/cast on dates, and a bare date
    /// result, fall back to the interpreter (`analyze` rejects them).
    Date32,
    /// A tz-naive `Timestamp(Microsecond)` column or timestamp literal: an `i64`
    /// microsecond instant. Like [`ScalarTy::Date32`] it is comparison-only (against
    /// another `TsUs`); Arrow compares instants by their i64 value, so the JIT i64
    /// comparison is bit-for-bit identical. Other units/timezones, arithmetic, and a
    /// bare result fall back to the interpreter.
    TsUs,
}

impl ScalarTy {
    pub(crate) fn clif(self) -> Type {
        match self {
            ScalarTy::I64 => types::I64,
            ScalarTy::F64 => types::F64,
            ScalarTy::Bool => types::I8,
            // A loaded date / timestamp instant lives in an i64 register.
            ScalarTy::Date32 | ScalarTy::TsUs => types::I64,
        }
    }
}

/// Compile `expr` to native code and evaluate it over `batch`.
///
/// Returns [`CodegenError::Unsupported`] for any expression outside the
/// supported subset (see the crate docs) so the caller can fall back to
/// `bc_expr::Expr::eval`. Test-only: the engine compiles once per operator and reuses it.
#[cfg(test)]
pub(crate) fn compile_and_eval(
    expr: &bc_expr::Expr,
    batch: &RecordBatch,
) -> Result<ArrayRef, CodegenError> {
    compile_expr(expr, batch)?.eval(batch)
}

/// A JIT-compiled expression that can be evaluated over many batches.
///
/// Compile once (per query/operator), then call [`CompiledExpr::eval`] on each
/// morsel — this is the form the engine uses, so the one-time compile cost is
/// amortized across the whole input (a per-batch compile would lose to the
/// interpreter).
pub struct CompiledExpr {
    columns: Vec<String>,
    /// The type each of `columns` was compiled against, aligned with it. The generated code
    /// loads a column at that type's stride and width, so `eval` refuses a batch whose column
    /// has any other type rather than handing the code a buffer it would misread.
    column_types: Vec<ScalarTy>,
    result_ty: ScalarTy,
    compiled: Compiled,
    /// Whether the expression is the *null-propagating subset* (`Col`/`Lit`,
    /// `Add`/`Sub`/`Mul`/`Div`/`Mod`/comparison, value-only math/cast, and `Not`).
    /// For these the result is null exactly where any referenced column is null — a
    /// single combined validity mask — and the JIT can compute values over the raw
    /// buffers (garbage at null slots is masked away, and these ops cannot trap;
    /// `analyze` only admits non-trapping constant integer divisors). Anything else
    /// (Kleene `And`/`Or`, `Case`, `Coalesce`) falls back to the interpreter when a
    /// referenced column contains nulls.
    null_safe: bool,
    /// Whether this was compiled in the Kleene value+validity ABI (it contains a
    /// boolean `And`/`Or` and no `Case`/`Coalesce`). When set, `eval` supplies
    /// per-column validity arrays and reads back a validity buffer, so nullable
    /// compound predicates run on the JIT with correct three-valued logic instead of
    /// falling back to the interpreter.
    kleene: bool,
    /// A Kleene-ABI body kept as a per-batch fallback for a compound predicate whose
    /// primary body is the fast value-only (SIMD) path: the value-only `band`/`bor` is
    /// correct only on a null-free batch, so when a referenced column carries nulls the
    /// Kleene body runs instead (correct three-valued logic, still on the JIT). `None`
    /// unless the primary is a vectorized `And`/`Or` predicate.
    kleene_fallback: Option<Compiled>,
}

/// The lane (scalar) type `expr` evaluates to in the vector (`compile_simd`) path,
/// or `None` if any node is outside the vectorizable subset. This is the gate the
/// dispatch in [`compile_expr`] consults: `Some(_)` means every node lowers to a
/// 128-bit `F64X2`/`I64X2` op whose per-lane result is bit-for-bit identical to the
/// scalar [`Codegen`](crate::emit::Codegen), so vectorizing preserves parity with
/// the interpreter oracle.
///
/// Admitted: `Col`(`I64`/`F64`) / `Lit`(`Int`/`Float`) leaves; integer `+`/`-`/`*`
/// and float `+`/`-`/`*`/`/` (with `i64 -> f64` promotion); comparisons over numeric
/// operands (a boolean lane mask); `Not` of a boolean; and exact numeric `Cast`
/// (`i64 -> f64` or a no-op). Everything else — `And`/`Or` (the Kleene ABI owns
/// nullable compound predicates), integer `Div`/`Mod`, float `Mod`, `Math`/`Math2`,
/// `Case`, temporal operands — returns `None` and stays on the scalar path.
fn simd_ty(expr: &bc_expr::Expr, cols: &ColumnSet) -> Option<ScalarTy> {
    use arrow::datatypes::DataType;
    use bc_expr::{BinaryOp, Expr, Literal};
    match expr {
        Expr::Col { name } => match cols.ty.get(name)? {
            // Numeric columns vectorize at full width; temporal (Date32 / Timestamp-µs)
            // columns are comparison-only operands (the Binary arm rejects temporal
            // arithmetic), and Date32 pins the width to 2 lanes (see `compile_expr_with`).
            ScalarTy::I64 => Some(ScalarTy::I64),
            ScalarTy::F64 => Some(ScalarTy::F64),
            ScalarTy::Date32 => Some(ScalarTy::Date32),
            ScalarTy::TsUs => Some(ScalarTy::TsUs),
            _ => None,
        },
        Expr::Lit {
            value: Literal::Int(_),
        } => Some(ScalarTy::I64),
        Expr::Lit {
            value: Literal::Float(_),
        } => Some(ScalarTy::F64),
        Expr::Lit {
            value: Literal::Date(_),
        } => Some(ScalarTy::Date32),
        Expr::Lit {
            value: Literal::Timestamp(_),
        } => Some(ScalarTy::TsUs),
        Expr::Lit { .. } => None,
        Expr::Not { input } => (simd_ty(input, cols)? == ScalarTy::Bool).then_some(ScalarTy::Bool),
        Expr::Cast {
            input,
            dtype,
            try_cast,
        } => {
            if *try_cast {
                return None;
            }
            let inner = simd_ty(input, cols)?;
            // Mirror `analyze`: only exact `i64 -> f64` and same-type no-ops; the
            // name vocabulary is the canonical `bc_arrow::dtype_from_name`.
            match (inner, bc_arrow::dtype_from_name(dtype)) {
                (ScalarTy::I64, Some(DataType::Float64)) => Some(ScalarTy::F64),
                (ScalarTy::I64, Some(DataType::Int64)) => Some(ScalarTy::I64),
                (ScalarTy::F64, Some(DataType::Float64)) => Some(ScalarTy::F64),
                _ => None,
            }
        }
        Expr::Binary { op, left, right } => {
            let l = simd_ty(left, cols)?;
            let r = simd_ty(right, cols)?;
            // `And`/`Or` combine two boolean lane masks with a bitwise `band`/`bor` —
            // bit-identical to the interpreter's non-Kleene `and`/`or` on a null-free
            // batch (`eval` falls back to the Kleene oracle when a referenced column has
            // nulls, since the expression is not null-propagating).
            if matches!(op, BinaryOp::And | BinaryOp::Or) {
                return (l == ScalarTy::Bool && r == ScalarTy::Bool).then_some(ScalarTy::Bool);
            }
            // A temporal operand (date / timestamp) supports comparison only, against the
            // *same* temporal type — Arrow compares them by integer value.
            let is_temporal = |t: ScalarTy| matches!(t, ScalarTy::Date32 | ScalarTy::TsUs);
            if is_temporal(l) || is_temporal(r) {
                return (matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::Ne
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                ) && l == r)
                    .then_some(ScalarTy::Bool);
            }
            // Boolean operands only flow into `Not`/`And`/`Or` (handled above);
            // arithmetic and comparison operands must be numeric.
            if l == ScalarTy::Bool || r == ScalarTy::Bool {
                return None;
            }
            let promote_f64 = l == ScalarTy::F64 || r == ScalarTy::F64;
            match op {
                // Integer `+`/`-`/`*` (wrap) and float `+`/`-`/`*`/`/` (IEEE) are
                // per-lane identical to the scalar path.
                BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul => Some(if promote_f64 {
                    ScalarTy::F64
                } else {
                    ScalarTy::I64
                }),
                // Integer `/` (scalarized `sdiv`, can trap) is excluded; float `/`
                // is fine.
                BinaryOp::Div => promote_f64.then_some(ScalarTy::F64),
                BinaryOp::Eq
                | BinaryOp::Ne
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge => Some(ScalarTy::Bool),
                // `Mod` (libcall / scalarized `srem`), `And`/`Or` (Kleene),
                // bitwise, concat, date arithmetic: not vectorized.
                _ => None,
            }
        }
        _ => None,
    }
}

// SAFETY: after finalization the JIT code is immutable, and the generated
// function is a pure, reentrant computation over caller-provided pointers (reads
// inputs, writes a distinct output buffer per call, no shared mutable state).
// The owned module is never used for further compilation. So a shared
// `&CompiledExpr` is safe to call from multiple threads concurrently.
unsafe impl Send for CompiledExpr {}
unsafe impl Sync for CompiledExpr {}

/// JIT-compile `expr`, using `batch` only as a representative for column types.
/// Returns [`CodegenError::Unsupported`] for anything outside the supported
/// subset (the caller then uses the interpreter).
///
/// Uses the detected host [`HardwareProfile`](bc_arrow::HardwareProfile) to pick the
/// SIMD width/unroll; use [`compile_expr_with`] to override it (the parity tests
/// pin each width).
pub fn compile_expr(
    expr: &bc_expr::Expr,
    batch: &RecordBatch,
) -> Result<CompiledExpr, CodegenError> {
    compile_expr_with(expr, batch, bc_arrow::SimdOverride::default())
}

/// [`compile_expr`] with an explicit [`SimdOverride`](bc_arrow::SimdOverride) — pin a
/// vector width/unroll or force the scalar path. The override is host-independent
/// policy; the actual capabilities come from the local `HardwareProfile::resolved`.
pub fn compile_expr_with(
    expr: &bc_expr::Expr,
    batch: &RecordBatch,
    over: bc_arrow::SimdOverride,
) -> Result<CompiledExpr, CodegenError> {
    let mut cols = ColumnSet::default();
    let result_ty = analyze(expr, batch, &mut cols)?;
    // A bare temporal result (e.g. `SELECT date_col`) is a comparison-only operand
    // type, not a storable JIT output; fall back to the interpreter (a trivial column
    // clone). `analyze` only yields a temporal type for `Col`/`Lit`; comparisons
    // collapse it to `Bool`, so any leftover here is exactly that bare-column case.
    if matches!(result_ty, ScalarTy::Date32 | ScalarTy::TsUs) {
        return Err(CodegenError::Unsupported("temporal result".into()));
    }
    // The vector path covers the `simd_ty` subset — numeric arithmetic, comparisons,
    // `Not`, exact casts, compound boolean predicates (`And`/`Or`), and temporal (date /
    // timestamp) comparisons. For a **null-free** batch the value-only `band`/`bor` of
    // comparison masks is bit-identical to the interpreter's `and`/`or` (two-valued ==
    // Kleene when nothing is null); `eval` returns `Unsupported` on any batch with nulls
    // in a referenced column, so the caller falls back to the interpreter (Kleene) oracle
    // — vectorizing the common null-free compound filter instead of the scalar Kleene path.
    let profile = bc_arrow::HardwareProfile::resolved(over);
    let simd_ty = simd_ty(expr, &cols);
    // A Date32 column is an i32 buffer whose sign-extending vector load (`sload32x2`)
    // yields an I64X2, so a predicate referencing one is pinned to 2 lanes for uniform
    // 64-bit lanes. Timestamp-µs is already i64 and needs no pin.
    let has_date32 = cols.ty.values().any(|t| matches!(t, ScalarTy::Date32));
    let simd = profile.simd_lanes_f64 >= 2 && simd_ty.is_some();
    // Value-only and Kleene are mutually exclusive per `CompiledExpr`; use Kleene only
    // when a compound predicate can't vectorize (e.g. an `And` over a string comparison).
    let kleene = needs_kleene(expr) && !simd;
    // Date32 keeps the 2-lane sign-extending load but still **unrolls** — the width pin is
    // about lane *type* uniformity (all 64-bit), which is orthogonal to how many
    // independent 2-lane chains the loop body issues per iteration. At `unroll == 1` a
    // date predicate ran a single narrow chain (~10 GB/s on TPC-H's date-range filters,
    // vs ~40 GB/s for the f64 predicates); unrolling recovers the instruction-level
    // parallelism the narrow lane count otherwise leaves on the table, per-lane identical.
    let (lanes, unroll) = if has_date32 {
        (2, profile.simd_unroll)
    } else {
        (profile.simd_lanes_f64, profile.simd_unroll)
    };
    let compiled = if simd {
        match compile_simd(expr, &cols, result_ty, lanes, unroll) {
            Ok(c) => c,
            Err(_) => compile(expr, &cols, result_ty, kleene)?,
        }
    } else {
        compile(expr, &cols, result_ty, kleene)?
    };
    // A vectorized compound (`And`/`Or`) predicate keeps a Kleene body for the batches
    // its null-free value-only body can't handle. `needs_kleene` is exactly the
    // kleene-eligible-compound-predicate test, so this is `Some` precisely for that case.
    let kleene_fallback = if simd && needs_kleene(expr) {
        compile(expr, &cols, result_ty, true).ok()
    } else {
        None
    };
    let column_types = cols.order.iter().map(|name| cols.ty[name]).collect();
    Ok(CompiledExpr {
        columns: cols.order,
        column_types,
        result_ty,
        compiled,
        null_safe: is_null_propagating(expr),
        kleene,
        kleene_fallback,
    })
}

impl CompiledExpr {
    /// Evaluate over `batch`. Returns an error if the batch violates a JIT precondition, so
    /// the caller can fall back to the interpreter for that particular batch:
    /// [`CodegenError::UnknownColumn`] if a referenced column is missing, and
    /// [`CodegenError::Unsupported`] if one has a type other than the one it was compiled
    /// against, or carries nulls the compiled form cannot mask.
    pub fn eval(&self, batch: &RecordBatch) -> Result<ArrayRef, CodegenError> {
        if self.kleene {
            return self.eval_kleene_with(batch, &self.compiled);
        }
        // A vectorized compound predicate's value-only body is correct only null-free;
        // if any referenced column carries nulls, run the Kleene fallback (O(1) null_count).
        if let Some(kb) = &self.kleene_fallback {
            let has_nulls = self.columns.iter().any(|name| {
                batch
                    .column_by_name(name)
                    .is_some_and(|a| a.null_count() != 0)
            });
            if has_nulls {
                return self.eval_kleene_with(batch, kb);
            }
        }
        let n = batch.num_rows();
        let mut col_ptrs: Vec<*const u8> = Vec::with_capacity(self.columns.len());
        // Combined validity for the null-propagating path: starts all-valid and
        // ANDs in each referenced nullable column. `None` means no nulls anywhere
        // (the common fast path — no masking needed).
        let mut validity: Option<Vec<bool>> = None;
        for (name, ty) in self.columns.iter().zip(&self.column_types) {
            let arr = batch
                .column_by_name(name)
                .ok_or_else(|| CodegenError::UnknownColumn(name.clone()))?;
            if arr.null_count() != 0 {
                if !self.null_safe {
                    // Outside the null-propagating subset (Div/Mod/And/Or/Case/…):
                    // let the interpreter handle this batch's null semantics.
                    return Err(CodegenError::Unsupported(format!(
                        "column `{name}` contains nulls"
                    )));
                }
                let mask = validity.get_or_insert_with(|| vec![true; n]);
                for (i, slot) in mask.iter_mut().enumerate() {
                    *slot &= arr.is_valid(i);
                }
            }
            col_ptrs.push(column_ptr(name, arr, *ty)?);
        }

        let p = self.compiled.ptr;
        let nargs = self.compiled.nargs;
        // Values are computed over the raw buffers (garbage at null slots); the
        // validity mask then nulls those slots out — bit-identical to the
        // interpreter, whose arrow kernels propagate nulls the same way.
        match self.result_ty {
            ScalarTy::I64 => {
                let mut out = vec![0i64; n];
                run(p, nargs, n, &col_ptrs, out.as_mut_ptr().cast::<u8>());
                Ok(Arc::new(finish_primitive::<Int64Type>(out, validity)))
            }
            ScalarTy::F64 => {
                let mut out = vec![0f64; n];
                run(p, nargs, n, &col_ptrs, out.as_mut_ptr().cast::<u8>());
                Ok(Arc::new(finish_primitive::<Float64Type>(out, validity)))
            }
            ScalarTy::Bool => {
                // The generated code writes a packed Arrow bitmask directly (one bit
                // per row, LSB-first), so the value buffer becomes the BooleanArray's
                // bits with no per-element repack — the previous `Vec<u8> ->
                // Vec<bool> -> BooleanArray` round-trip dominated boolean output and
                // lost to the interpreter's native compare kernel. Zero-initialized
                // so the trailing bits past `n` (and never-written bytes) are false.
                let mut out = vec![0u8; n.div_ceil(8)];
                run(p, nargs, n, &col_ptrs, out.as_mut_ptr());
                let values = BooleanBuffer::new(Buffer::from_vec(out), 0, n);
                let nulls = validity.map(NullBuffer::from);
                Ok(Arc::new(BooleanArray::new(values, nulls)))
            }
            // Guarded in `compile_expr`: a temporal result never reaches here.
            ScalarTy::Date32 | ScalarTy::TsUs => {
                Err(CodegenError::Unsupported("temporal result".into()))
            }
        }
    }

    /// Kleene path: supply each referenced column's value buffer **and** a parallel
    /// per-row validity array (1 = valid), run the value+validity ABI, and build the
    /// boolean result from the value and validity outputs. A Kleene expression is
    /// always boolean, so the result is a `BooleanArray` whose nulls come from the
    /// computed validity (correct three-valued logic for `And`/`Or`).
    fn eval_kleene_with(
        &self,
        batch: &RecordBatch,
        compiled: &Compiled,
    ) -> Result<ArrayRef, CodegenError> {
        let n = batch.num_rows();
        let mut col_ptrs: Vec<*const u8> = Vec::with_capacity(self.columns.len());
        let mut valid_arrays: Vec<Vec<u8>> = Vec::with_capacity(self.columns.len());
        for (name, ty) in self.columns.iter().zip(&self.column_types) {
            let arr = batch
                .column_by_name(name)
                .ok_or_else(|| CodegenError::UnknownColumn(name.clone()))?;
            col_ptrs.push(column_ptr(name, arr, *ty)?);
            // Per-column validity bytes (all-valid when the column has no nulls).
            let mut v = vec![1u8; n];
            if arr.null_count() != 0 {
                for (i, slot) in v.iter_mut().enumerate() {
                    *slot = u8::from(arr.is_valid(i));
                }
            }
            valid_arrays.push(v);
        }
        let null_ptrs: Vec<*const u8> = valid_arrays.iter().map(|v| v.as_ptr()).collect();
        let mut out = vec![0u8; n];
        let mut valid_out = vec![1u8; n];
        run_kleene(
            compiled.ptr,
            compiled.nargs,
            n,
            &col_ptrs,
            &null_ptrs,
            out.as_mut_ptr(),
            valid_out.as_mut_ptr(),
        );
        Ok(Arc::new(BooleanArray::from_iter(
            out.iter()
                .zip(valid_out)
                .map(|(b, ok)| (ok != 0).then_some(*b != 0)),
        )))
    }
}

/// The base pointer of `arr`'s value buffer, when `arr` has the type `name` was compiled as.
///
/// The generated code reads a column at the width its compiled type implies: an `i64` or `f64`
/// is an 8-byte load, a `Date32` a 4-byte load sign-extended to `i64`. A batch whose column
/// has another type would be misread: a `Date32` buffer under an 8-byte load reads past its
/// end, and an `Int64` buffer read as `Float64` reinterprets the bits. Such a batch returns
/// [`CodegenError::Unsupported`], the per-batch signal to evaluate it on the interpreter.
fn column_ptr(name: &str, arr: &ArrayRef, compiled: ScalarTy) -> Result<*const u8, CodegenError> {
    let ptr = match (compiled, arr.data_type()) {
        (ScalarTy::I64, DataType::Int64) => {
            arr.as_primitive::<Int64Type>().values().as_ptr().cast()
        }
        (ScalarTy::F64, DataType::Float64) => {
            arr.as_primitive::<Float64Type>().values().as_ptr().cast()
        }
        (ScalarTy::Date32, DataType::Date32) => {
            arr.as_primitive::<Date32Type>().values().as_ptr().cast()
        }
        (ScalarTy::TsUs, DataType::Timestamp(TimeUnit::Microsecond, None)) => arr
            .as_primitive::<TimestampMicrosecondType>()
            .values()
            .as_ptr()
            .cast(),
        (_, other) => {
            return Err(CodegenError::Unsupported(format!(
                "column `{name}` has type {other:?}, but was compiled as {compiled:?}"
            )))
        }
    };
    Ok(ptr)
}

/// Build a primitive array from the JIT's raw output values, nulling out positions
/// the validity mask marks invalid. The common `None`-validity (no-null) path is
/// **zero-copy**: the output `Vec`'s allocation becomes the Arrow value buffer
/// directly, avoiding the element-by-element re-collect a `FromIterator` build does.
fn finish_primitive<P: ArrowPrimitiveType>(
    values: Vec<P::Native>,
    validity: Option<Vec<bool>>,
) -> PrimitiveArray<P> {
    match validity {
        None => PrimitiveArray::<P>::new(ScalarBuffer::from(values), None),
        Some(valid) => values
            .into_iter()
            .zip(valid)
            .map(|(v, ok)| ok.then_some(v))
            .collect(),
    }
}

/// A compiled function pointer plus the module that owns its code. The module
/// must outlive every call (dropping it frees the executable memory).
pub(crate) struct Compiled {
    pub(crate) ptr: *const u8,
    pub(crate) nargs: usize,
    pub(crate) _module: JITModule,
}

/// Invoke the compiled function.
///
/// The generated ABI is `(n: i64, cols: *const *const u8, out: *mut u8)` — the
/// column base pointers are passed as one array the callee indexes, so there is no
/// per-arity trampoline and no ceiling on the column count. Borrows the function
/// pointer so a [`CompiledExpr`] can be called many times.
fn run(p: *const u8, nargs: usize, n: usize, cols: &[*const u8], out: *mut u8) {
    let n = n as i64;
    debug_assert_eq!(nargs, cols.len());
    // SAFETY: `p` is a finalized Cranelift function with the `(i64, *const *const
    // u8, *mut u8)` signature built in `compile`; `cols` has exactly `nargs`
    // pointers (the columns referenced, in order), each valid for `n` elements
    // (allocated above / validated null-free in `analyze`), and `out` for `n`.
    unsafe {
        let f: extern "C" fn(i64, *const *const u8, *mut u8) = std::mem::transmute(p);
        f(n, cols.as_ptr(), out);
    }
}

/// Invoke the Kleene-ABI compiled function:
/// `(n, cols: *const *const u8, nulls: *const *const u8, out: *mut u8, valid: *mut u8)`.
/// `cols`/`nulls` each carry `nargs` pointers; `out` and `valid` cover `n` bytes each.
#[allow(clippy::too_many_arguments)]
fn run_kleene(
    p: *const u8,
    nargs: usize,
    n: usize,
    cols: &[*const u8],
    nulls: &[*const u8],
    out: *mut u8,
    valid: *mut u8,
) {
    let n = n as i64;
    debug_assert_eq!(nargs, cols.len());
    debug_assert_eq!(nargs, nulls.len());
    // SAFETY: `p` is the finalized Kleene-ABI function built in `compile` with
    // `kleene = true`; `cols`/`nulls` each have exactly `nargs` pointers valid for
    // `n` elements, and `out`/`valid` are distinct buffers of `n` bytes.
    unsafe {
        let f: extern "C" fn(i64, *const *const u8, *const *const u8, *mut u8, *mut u8) =
            std::mem::transmute(p);
        f(n, cols.as_ptr(), nulls.as_ptr(), out, valid);
    }
}

/// Referenced columns in stable first-seen order, plus their scalar types.
#[derive(Default)]
pub(crate) struct ColumnSet {
    pub(crate) order: Vec<String>,
    pub(crate) ty: HashMap<String, ScalarTy>,
}

impl ColumnSet {
    /// Index of `name` in the argument list (its position in first-seen order).
    pub(crate) fn index(&self, name: &str) -> usize {
        self.order.iter().position(|c| c == name).unwrap()
    }
}

/// The libm symbol a single-arg [`bc_expr::MathFunc`] lowers to, or `None` if it
/// is not lowered via a libcall (handled elsewhere or left to the interpreter).
/// Keeping this map in one place keeps `analyze` and `emit_typed` in sync.
pub(crate) fn libm_unary_symbol(func: bc_expr::MathFunc) -> Option<&'static str> {
    use bc_expr::MathFunc::{
        Acos, Asin, Atan, Cos, Cosh, Exp, Ln, Log10, Log2, Sin, Sinh, Tan, Tanh,
    };
    Some(match func {
        Ln => "log",
        Log10 => "log10",
        Log2 => "log2",
        Exp => "exp",
        Sin => "sin",
        Cos => "cos",
        Tan => "tan",
        Sinh => "sinh",
        Cosh => "cosh",
        Tanh => "tanh",
        Asin => "asin",
        Acos => "acos",
        Atan => "atan",
        // NB: `cbrt` is intentionally NOT lowered. Rust's `f64::cbrt()` (the
        // interpreter oracle) is a software implementation that differs from the system
        // `cbrt` libcall by 1 ULP on ~half of inputs, so a JIT libcall cannot be
        // bit-for-bit identical to the oracle. Per the engine contract the JIT must then
        // fall back, so cbrt stays on the interpreter (correct, just un-accelerated).
        _ => return None,
    })
}

/// The libm symbol a two-arg [`bc_expr::Math2Func`] lowers to, or `None` if it is
/// not a single libm call (`Round`, which takes a digit count, stays on the
/// interpreter).
pub(crate) fn libm_binary_symbol(func: bc_expr::Math2Func) -> Option<&'static str> {
    use bc_expr::Math2Func::{Atan2, Gcd, Hypot, Lcm, NextAfter, Pow, Round, RoundEven};
    Some(match func {
        Pow => "pow",
        Atan2 => "atan2",
        // Round (digit count), and the integer-semantics gcd/lcm/hypot, are not a
        // single libm call — they stay on the interpreter (the JIT falls back).
        //
        // `NextAfter` is not lowered either, and for the reason `cbrt` is not: the
        // interpreter computes it by stepping the bit pattern, which a libm `nextafter`
        // libcall need not reproduce for the subnormal and sign-crossing cases. The JIT
        // must be bit-for-bit identical to the oracle or fall back; it falls back.
        Round | RoundEven | Gcd | Lcm | Hypot | NextAfter => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use bc_expr::{BinaryOp, Expr, Literal};
    use std::sync::Arc;

    use arrow::array::{Array, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::{Field, Schema};

    /// Tiny deterministic xorshift PRNG (avoids an external `rand` dep).
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn i64_small(&mut self) -> i64 {
            // Keep magnitudes modest so i64 arithmetic can't overflow in tests.
            (self.next_u64() % 2001) as i64 - 1000
        }
        fn f64_small(&mut self) -> f64 {
            (self.i64_small() as f64) / 7.0
        }
    }

    fn col(name: &str) -> Expr {
        Expr::Col { name: name.into() }
    }
    fn lit_i(v: i64) -> Expr {
        Expr::Lit {
            value: Literal::Int(v),
        }
    }
    fn lit_f(v: f64) -> Expr {
        Expr::Lit {
            value: Literal::Float(v),
        }
    }
    fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
        Expr::Binary {
            op,
            left: Box::new(l),
            right: Box::new(r),
        }
    }

    fn make_batch(n: usize, seed: u64) -> RecordBatch {
        let mut rng = Rng(seed);
        let a: Vec<i64> = (0..n).map(|_| rng.i64_small()).collect();
        // avoid zero divisors for `b`
        let b: Vec<i64> = (0..n)
            .map(|_| {
                let v = rng.i64_small();
                if v == 0 {
                    1
                } else {
                    v
                }
            })
            .collect();
        let c: Vec<f64> = (0..n)
            .map(|_| {
                let v = rng.f64_small();
                if v == 0.0 {
                    1.5
                } else {
                    v
                }
            })
            .collect();
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Float64, false),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Int64Array::from(a)),
                Arc::new(Int64Array::from(b)),
                Arc::new(Float64Array::from(c)),
            ],
        )
        .unwrap()
    }

    /// Assert the JIT and interpreter produce identical arrays.
    fn assert_parity(expr: &Expr, batch: &RecordBatch) {
        let jit = compile_and_eval(expr, batch).expect("should compile");
        let oracle = expr.eval(batch).expect("interpreter eval");
        assert_eq!(
            jit.data_type(),
            oracle.data_type(),
            "result dtype mismatch for {expr:?}"
        );
        // Exact array equality (bit-for-bit for f64, since identical ops).
        assert_eq!(&jit, &oracle, "value mismatch for {expr:?}");
    }

    fn lit_date(v: i32) -> Expr {
        Expr::Lit {
            value: Literal::Date(v),
        }
    }

    /// Date32 comparison JIT must equal the interpreter (Arrow compares dates by
    /// their i32 day value): column-vs-literal, column-vs-column, the compound-AND
    /// range filter (Kleene ABI), and the nullable null-propagating path.
    #[test]
    fn differential_date32_comparison() {
        use arrow::array::Date32Array;
        use arrow::datatypes::{Field, Schema};

        let n = 96usize;
        let mut rng = Rng(0xDA7E_5EED);
        let d1: Vec<i32> = (0..n).map(|_| (rng.next_u64() % 20_000) as i32).collect();
        let d2: Vec<i32> = (0..n).map(|_| (rng.next_u64() % 20_000) as i32).collect();
        // Nullable date: every 5th slot is null (exercises validity masking).
        let dn: Vec<Option<i32>> = (0..n)
            .map(|i| (i % 5 != 0).then(|| (rng.next_u64() % 20_000) as i32))
            .collect();
        let schema = Schema::new(vec![
            Field::new("d1", DataType::Date32, false),
            Field::new("d2", DataType::Date32, false),
            Field::new("dn", DataType::Date32, true),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Date32Array::from(d1)),
                Arc::new(Date32Array::from(d2)),
                Arc::new(Date32Array::from(dn)),
            ],
        )
        .unwrap();

        let mid = lit_date(10_000);
        for op in [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
        ] {
            assert_parity(&bin(op, col("d1"), mid.clone()), &batch); // col vs literal
            assert_parity(&bin(op, mid.clone(), col("d1")), &batch); // literal on left
            assert_parity(&bin(op, col("d1"), col("d2")), &batch); // col vs col
        }

        // BETWEEN-style range filter: compound AND compiles via the Kleene ABI.
        let lo = lit_date(3_000);
        let hi = lit_date(15_000);
        let range = |c: &str| {
            bin(
                BinaryOp::And,
                bin(BinaryOp::Ge, col(c), lo.clone()),
                bin(BinaryOp::Le, col(c), hi.clone()),
            )
        };
        assert_parity(&range("d1"), &batch);

        // Nullable date: null-propagating comparison and Kleene compound over nulls.
        assert_parity(&bin(BinaryOp::Ge, col("dn"), mid), &batch);
        assert_parity(&range("dn"), &batch);
    }

    /// Date32 is comparison-only against another Date32; everything else must fall
    /// back to the interpreter (not compile to a diverging result).
    #[test]
    fn date32_unsupported_exprs_fall_back() {
        use arrow::array::Date32Array;
        use arrow::datatypes::{Field, Schema};

        let schema = Schema::new(vec![
            Field::new("d", DataType::Date32, false),
            Field::new("a", DataType::Int64, false),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Date32Array::from(vec![1, 2, 3])),
                Arc::new(Int64Array::from(vec![1, 2, 3])),
            ],
        )
        .unwrap();

        // Bare date projection is not a storable JIT result.
        assert!(compile_expr(&col("d"), &batch).is_err());
        // Date arithmetic / math is interpreter-only.
        assert!(compile_expr(&bin(BinaryOp::Add, col("d"), lit_date(1)), &batch).is_err());
        // Date-vs-numeric comparison would need a coercion the JIT doesn't model.
        assert!(compile_expr(&bin(BinaryOp::Lt, col("d"), col("a")), &batch).is_err());
        assert!(compile_expr(&bin(BinaryOp::Gt, col("a"), lit_date(5)), &batch).is_err());
    }

    fn lit_ts(v: i64) -> Expr {
        Expr::Lit {
            value: Literal::Timestamp(v),
        }
    }

    /// tz-naive Timestamp(µs) comparison JIT must equal the interpreter (Arrow
    /// compares instants by their i64 value): column-vs-literal, column-vs-column,
    /// the compound-AND range filter (Kleene ABI), and the nullable path.
    #[test]
    fn differential_timestamp_us_comparison() {
        use arrow::array::TimestampMicrosecondArray;
        use arrow::datatypes::{Field, Schema, TimeUnit};

        let n = 96usize;
        let mut rng = Rng(0x715E_57A3);
        let t1: Vec<i64> = (0..n)
            .map(|_| rng.next_u64() as i64 % 1_700_000_000_000_000)
            .collect();
        let t2: Vec<i64> = (0..n)
            .map(|_| rng.next_u64() as i64 % 1_700_000_000_000_000)
            .collect();
        let tn: Vec<Option<i64>> = (0..n)
            .map(|i| {
                // An `if`, so that a null draws nothing and the sequence stays as it was.
                if i % 5 == 0 {
                    None
                } else {
                    Some(rng.next_u64() as i64 % 1_700_000_000_000_000)
                }
            })
            .collect();
        let ts = || DataType::Timestamp(TimeUnit::Microsecond, None);
        let schema = Schema::new(vec![
            Field::new("t1", ts(), false),
            Field::new("t2", ts(), false),
            Field::new("tn", ts(), true),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(TimestampMicrosecondArray::from(t1)),
                Arc::new(TimestampMicrosecondArray::from(t2)),
                Arc::new(TimestampMicrosecondArray::from(tn)),
            ],
        )
        .unwrap();

        let mid = lit_ts(850_000_000_000_000);
        for op in [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
        ] {
            assert_parity(&bin(op, col("t1"), mid.clone()), &batch);
            assert_parity(&bin(op, mid.clone(), col("t1")), &batch);
            assert_parity(&bin(op, col("t1"), col("t2")), &batch);
        }
        let lo = lit_ts(100_000_000_000_000);
        let hi = lit_ts(1_500_000_000_000_000);
        let range = |c: &str| {
            bin(
                BinaryOp::And,
                bin(BinaryOp::Ge, col(c), lo.clone()),
                bin(BinaryOp::Le, col(c), hi.clone()),
            )
        };
        assert_parity(&range("t1"), &batch);
        assert_parity(&bin(BinaryOp::Ge, col("tn"), mid), &batch);
        assert_parity(&range("tn"), &batch);

        // A non-microsecond timestamp column is not in the supported subset: the JIT
        // must fall back rather than compare across units.
        use arrow::array::TimestampNanosecondArray;
        let ns_schema = Schema::new(vec![Field::new(
            "tns",
            DataType::Timestamp(TimeUnit::Nanosecond, None),
            false,
        )]);
        let ns_batch = RecordBatch::try_new(
            Arc::new(ns_schema),
            vec![Arc::new(TimestampNanosecondArray::from(vec![1i64, 2, 3]))],
        )
        .unwrap();
        assert!(compile_expr(&bin(BinaryOp::Lt, col("tns"), lit_ts(2)), &ns_batch).is_err());
    }

    #[test]
    fn nan_float_comparisons_match_interpreter() {
        // Total ordering on NaN (NaN == NaN, NaN > every non-NaN) is the
        // interpreter's contract; the JIT must agree, not fall back to IEEE. The
        // fuzzer deliberately never produces NaN, so this pins the NaN cases.
        use arrow::datatypes::{Field, Schema};
        let nan = f64::NAN;
        let a = vec![1.0, nan, 3.0, nan];
        let b = vec![2.0, 2.0, nan, nan];
        let schema = Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Float64Array::from(a)),
                Arc::new(Float64Array::from(b)),
            ],
        )
        .unwrap();
        for op in [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
        ] {
            let expr = bin(op, col("a"), col("b"));
            // assert_parity already checks the JIT equals the interpreter oracle.
            assert_parity(&expr, &batch);
        }
    }

    /// The interpreter canonicalizes float operands (`bc_arrow::canon_f64` — `-0.0` folds
    /// into `0.0`, every NaN sign/payload folds into one) and then compares with Arrow's
    /// `cmp` kernel, i.e. `f64::total_cmp`. This pins the JIT to that same relation on the
    /// scalar emitter and the SIMD emitter at every pinned width, over the values where the
    /// alternatives visibly differ:
    ///   * `-0.0` vs `0.0` — one value (keying the *raw* bits splits them);
    ///   * a *negative* NaN vs a finite — greatest (the raw-bit order ranks it below `-inf`);
    ///   * two NaNs of differing sign/payload — equal (raw-bit equality calls them distinct).
    ///
    /// It asserts *parity against the interpreter oracle*, not hardcoded answers, so it is
    /// the guard that the two tiers cannot drift apart — whatever the semantics are.
    #[test]
    fn float_comparison_canonical_order_signed_zero_and_nan_signs() {
        use arrow::array::BooleanArray;
        use bc_arrow::SimdOverride;

        let pnan = f64::NAN; // 0x7ff8_0000_0000_0000, positive
        let nnan = f64::from_bits(0xfff8_0000_0000_0007); // negative NaN, payload 7
        let pnan2 = f64::from_bits(0x7ff8_0000_0000_0001); // positive NaN, payload 1
                                                           // Column pairs spanning the interesting orderings: signed zeros, both NaN
                                                           // signs against finite values, and NaN-vs-NaN of equal / differing bits.
        let a = vec![
            -0.0,
            0.0,
            nnan,
            pnan,
            nnan,
            pnan,
            nnan,
            0.0,
            f64::NEG_INFINITY,
            pnan2,
        ];
        // Last pair: two *positive* NaNs of differing payload — canonicalization folds them
        // to one value, so `=` is true / `<`,`>` false, and the JIT must agree with the oracle.
        let b = vec![0.0, -0.0, 1.0, 1.0, pnan, nnan, nnan, pnan, nnan, pnan];
        let schema = Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Float64Array::from(a)),
                Arc::new(Float64Array::from(b)),
            ],
        )
        .unwrap();

        // Every emitter the dispatch can pick: forced scalar, and each vector width.
        let plans = [
            SimdOverride {
                force_scalar: true,
                ..Default::default()
            },
            SimdOverride {
                lanes: 2,
                unroll: 1,
                force_scalar: false,
            },
            SimdOverride {
                lanes: 4,
                unroll: 2,
                force_scalar: false,
            },
            SimdOverride {
                lanes: 8,
                unroll: 1,
                force_scalar: false,
            },
        ];
        for op in [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
        ] {
            for (l, r) in [("a", "b"), ("b", "a")] {
                let expr = bin(op, col(l), col(r));
                let oracle = expr.eval(&batch).unwrap();
                let want = oracle.as_any().downcast_ref::<BooleanArray>().unwrap();
                for over in plans {
                    let compiled =
                        compile_expr_with(&expr, &batch, over).expect("float comparison compiles");
                    let got = compiled.eval(&batch).unwrap();
                    let got = got.as_any().downcast_ref::<BooleanArray>().unwrap();
                    for i in 0..batch.num_rows() {
                        assert_eq!(
                            got.value(i),
                            want.value(i),
                            "op={op:?} {l} vs {r} row {i} simd={over:?}: JIT must match \
                             the interpreter's total-order float comparison"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn jit_handles_more_than_four_columns() {
        // The old fixed-arity ABI capped at 4 distinct columns; the pointer-array
        // ABI lifts that. A 6-column expression must compile and match the oracle.
        let n = 64;
        let mut rng = Rng(0xC0FFEE);
        let names = ["a", "b", "c", "d", "e", "f"];
        let fields: Vec<Field> = names
            .iter()
            .map(|nm| Field::new(*nm, DataType::Int64, false))
            .collect();
        let columns: Vec<ArrayRef> = names
            .iter()
            .map(|_| {
                Arc::new(Int64Array::from(
                    (0..n).map(|_| rng.i64_small()).collect::<Vec<_>>(),
                )) as ArrayRef
            })
            .collect();
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        // a + b + c + d + e + f  (references all six columns)
        let sum = names
            .iter()
            .map(|nm| col(nm))
            .reduce(|acc, c| bin(BinaryOp::Add, acc, c))
            .unwrap();
        let compiled = compile_expr(&sum, &batch).expect("compiles with 6 columns");
        assert_eq!(compiled.columns.len(), 6);
        assert_parity(&sum, &batch);
    }

    #[test]
    fn jit_value_math_on_nullable_columns_matches_oracle() {
        // Value-only math / cast now propagate nulls in the JIT (run on garbage,
        // mask the output). The result must equal the interpreter, nulls included.
        let schema = Schema::new(vec![
            Field::new("x", DataType::Float64, true),
            Field::new("i", DataType::Int64, true),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Float64Array::from(vec![Some(4.0), None, Some(9.0), None])),
                Arc::new(Int64Array::from(vec![Some(3), Some(-5), None, Some(7)])),
            ],
        )
        .unwrap();
        let math = |func, e| Expr::Math {
            func,
            input: Box::new(e),
        };
        // sqrt(x) + cast(i as float), both operands nullable → null-propagating.
        let expr = bin(
            BinaryOp::Add,
            math(bc_expr::MathFunc::Sqrt, col("x")),
            Expr::Cast {
                input: Box::new(col("i")),
                dtype: "float64".into(),
                try_cast: false,
            },
        );
        assert!(
            is_null_propagating(&expr),
            "expr should be null-propagating"
        );
        assert_parity(&expr, &batch);
    }

    #[test]
    fn differential_integer_overflow_wraps_identically() {
        // i64 overflow must WRAP identically in both tiers. The JIT's `iadd/isub/imul`
        // wrap; the interpreter uses `*_wrapping` to match (a checked kernel would
        // error here and diverge). Pre-fix, the interpreter eval would error.
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Int64Array::from(vec![i64::MAX, i64::MIN, 100])),
                Arc::new(Int64Array::from(vec![1, 1, 200])),
            ],
        )
        .unwrap();
        assert_parity(&bin(BinaryOp::Add, col("a"), col("b")), &batch);
        assert_parity(&bin(BinaryOp::Sub, col("a"), col("b")), &batch);
        assert_parity(&bin(BinaryOp::Mul, col("a"), col("b")), &batch);
    }

    #[test]
    fn differential_arithmetic_and_compare() {
        let batch = make_batch(257, 0x1234_5678);
        let exprs = vec![
            // a + b
            bin(BinaryOp::Add, col("a"), col("b")),
            // a * 2 + b
            bin(
                BinaryOp::Add,
                bin(BinaryOp::Mul, col("a"), lit_i(2)),
                col("b"),
            ),
            // (a - b) * c   (mixed int/float -> float)
            bin(
                BinaryOp::Mul,
                bin(BinaryOp::Sub, col("a"), col("b")),
                col("c"),
            ),
            // a > b
            bin(BinaryOp::Gt, col("a"), col("b")),
            // a * 1.5 <= c
            bin(
                BinaryOp::Le,
                bin(BinaryOp::Mul, col("a"), lit_f(1.5)),
                col("c"),
            ),
            // c / a  (float / int -> float)
            bin(BinaryOp::Div, col("c"), col("a")),
            // c % 2.0 (float remainder)
            bin(BinaryOp::Mod, col("c"), lit_f(2.0)),
            // a == b
            bin(BinaryOp::Eq, col("a"), col("b")),
            // a != b
            bin(BinaryOp::Ne, col("a"), col("b")),
            // a >= b
            bin(BinaryOp::Ge, col("a"), col("b")),
            // c < a
            bin(BinaryOp::Lt, col("c"), col("a")),
            // plain column
            col("a"),
            col("c"),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }
    }

    #[test]
    fn differential_boolean_ops() {
        let batch = make_batch(257, 0x0B00_1234);
        let gt_ab = || bin(BinaryOp::Gt, col("a"), col("b"));
        let lt_ca = || bin(BinaryOp::Lt, col("c"), col("a"));
        let exprs = vec![
            // (a > b) AND (c < a)
            bin(BinaryOp::And, gt_ab(), lt_ca()),
            // (a > b) OR (a == b)
            bin(BinaryOp::Or, gt_ab(), bin(BinaryOp::Eq, col("a"), col("b"))),
            // NOT (a > b)
            Expr::Not {
                input: Box::new(gt_ab()),
            },
            // NOT ((a > b) AND (c < a))  — De Morgan-ish nesting
            Expr::Not {
                input: Box::new(bin(BinaryOp::And, gt_ab(), lt_ca())),
            },
            // ((a > 1) AND (b > 1)) OR (c < 0.0)  — mixed compound predicate
            bin(
                BinaryOp::Or,
                bin(
                    BinaryOp::And,
                    bin(BinaryOp::Gt, col("a"), lit_i(1)),
                    bin(BinaryOp::Gt, col("b"), lit_i(1)),
                ),
                bin(BinaryOp::Lt, col("c"), lit_f(0.0)),
            ),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }
    }

    #[test]
    fn differential_math() {
        use bc_expr::MathFunc;
        let batch = make_batch(257, 0x0F00_D00D);
        let math = |func: MathFunc, input: Expr| Expr::Math {
            func,
            input: Box::new(input),
        };
        let exprs = vec![
            // sqrt over int and float columns (int promotes to f64 -> Float64).
            math(MathFunc::Sqrt, col("a")),
            math(MathFunc::Sqrt, col("c")),
            // floor/ceil/trunc over float (and int, which promotes to f64).
            math(MathFunc::Floor, col("c")),
            math(MathFunc::Ceil, col("c")),
            math(MathFunc::Trunc, col("c")),
            math(MathFunc::Floor, col("a")),
            // `trunc` over an *integer* column. This list covered trunc-over-float and
            // floor-over-int but never trunc-over-int, which is the one combination where the
            // two tiers could disagree about the result *type* — and where an f64 round-trip
            // silently loses the low bit above 2^53.
            math(MathFunc::Trunc, col("a")),
            // abs: float -> Float64, int -> Int64 (type preserved).
            math(MathFunc::Abs, col("c")),
            math(MathFunc::Abs, col("a")),
            // nested: sqrt(abs(c)) and floor((a - b) * c).
            math(MathFunc::Sqrt, math(MathFunc::Abs, col("c"))),
            math(
                MathFunc::Floor,
                bin(
                    BinaryOp::Mul,
                    bin(BinaryOp::Sub, col("a"), col("b")),
                    col("c"),
                ),
            ),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }

        // Math funcs that stay on the interpreter (different rounding mode /
        // select / constant-multiply / reciprocal — out of scope for the JIT)
        // must NOT compile so the interpreter handles them and parity is
        // preserved. (Ln/Sin/Exp etc. ARE now supported — see
        // `differential_transcendental`; `cbrt` is excluded too, for the 1-ULP
        // oracle mismatch documented there.)
        for func in [
            MathFunc::Round,
            MathFunc::Sign,
            MathFunc::Degrees,
            MathFunc::Radians,
            MathFunc::Cot,
        ] {
            assert!(matches!(
                compile_and_eval(&math(func, col("c")), &batch),
                Err(CodegenError::Unsupported(_))
            ));
        }
    }

    /// Build a batch with domain-safe columns for the transcendentals:
    /// `p` strictly positive (ln/log/sqrt domain), `u` in [-1, 1] (asin/acos),
    /// and `q` a small positive base (pow). Deterministic.
    fn make_math_batch(n: usize, seed: u64) -> RecordBatch {
        let mut rng = Rng(seed);
        // p: positive in (0, ~286] (|i64_small| up to 1000, /3.5 + small offset).
        let p: Vec<f64> = (0..n)
            .map(|_| (rng.i64_small().unsigned_abs() as f64) / 3.5 + 0.1)
            .collect();
        // u: in [-1, 1] (i64_small / 1000 lands in [-1, 1]).
        let u: Vec<f64> = (0..n).map(|_| rng.i64_small() as f64 / 1000.0).collect();
        // q: small positive base in (0, ~6] for pow.
        let q: Vec<f64> = (0..n)
            .map(|_| (rng.i64_small().unsigned_abs() % 600) as f64 / 100.0 + 0.05)
            .collect();
        let schema = Schema::new(vec![
            Field::new("p", DataType::Float64, false),
            Field::new("u", DataType::Float64, false),
            Field::new("q", DataType::Float64, false),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Float64Array::from(p)),
                Arc::new(Float64Array::from(u)),
                Arc::new(Float64Array::from(q)),
            ],
        )
        .unwrap()
    }

    /// Differential parity for every transcendental / two-arg math function the
    /// JIT now lowers via a libm libcall. Domains are chosen so neither tier
    /// produces a NaN (which would fail `assert_eq!` regardless of parity); the
    /// equality is exact (bit-for-bit), so a single-ULP divergence FAILS here.

    #[test]
    fn differential_transcendental() {
        use bc_expr::{Math2Func, MathFunc};
        let batch = make_math_batch(257, 0x7A45_C0DE);
        let math = |func: MathFunc, input: Expr| Expr::Math {
            func,
            input: Box::new(input),
        };
        let math2 = |func: Math2Func, l: Expr, r: Expr| Expr::Math2 {
            func,
            left: Box::new(l),
            right: Box::new(r),
        };

        // Domain-unrestricted single-arg funcs apply to any finite input; run
        // them over `p` (positive) and `u` ([-1,1]) to cover both sides.
        let any_domain = [
            MathFunc::Exp,
            MathFunc::Sin,
            MathFunc::Cos,
            MathFunc::Atan,
            MathFunc::Sinh,
            MathFunc::Cosh,
            MathFunc::Tanh,
        ];
        for f in any_domain {
            assert_parity(&math(f, col("p")), &batch);
            assert_parity(&math(f, col("u")), &batch);
        }

        // `cbrt` is interpreter-only: Rust's `f64::cbrt()` (the oracle) is a software
        // impl that differs from the system `cbrt` libcall by 1 ULP on ~half of inputs,
        // so the JIT cannot match it bit-for-bit and must fall back (no JIT compile).
        assert!(
            compile_expr(&math(MathFunc::Cbrt, col("p")), &batch).is_err(),
            "cbrt must fall back to the interpreter, not JIT (no cross-platform ULP parity)"
        );

        // tan is finite for these inputs (no value near pi/2 + k*pi).
        assert_parity(&math(MathFunc::Tan, col("u")), &batch);

        // log-family require a positive argument: use `p`.
        for f in [MathFunc::Ln, MathFunc::Log10, MathFunc::Log2] {
            assert_parity(&math(f, col("p")), &batch);
        }

        // asin/acos require the argument in [-1, 1]: use `u`.
        for f in [MathFunc::Asin, MathFunc::Acos] {
            assert_parity(&math(f, col("u")), &batch);
        }

        // Int input is promoted to f64 before the call (interpreter casts too).
        // `q` is float, but verify the promotion path with an int literal arg.
        assert_parity(&math(MathFunc::Exp, lit_i(2)), &batch);

        // Two-arg: pow over a modest positive base, atan2 over arbitrary finite
        // operands.
        assert_parity(&math2(Math2Func::Pow, col("q"), col("u")), &batch);
        assert_parity(&math2(Math2Func::Pow, col("q"), col("p")), &batch);
        assert_parity(&math2(Math2Func::Atan2, col("u"), col("p")), &batch);
        assert_parity(&math2(Math2Func::Atan2, col("p"), col("q")), &batch);

        // Nested: ln(exp(p)) and pow(q, sin(u)) — exercise composition through
        // the libcalls.
        assert_parity(&math(MathFunc::Ln, math(MathFunc::Exp, col("p"))), &batch);
        assert_parity(
            &math2(Math2Func::Pow, col("q"), math(MathFunc::Sin, col("u"))),
            &batch,
        );

        // Math2::Round (round(x, digits)) is NOT a single libm call -> must stay
        // unsupported so the interpreter handles it.
        assert!(matches!(
            compile_and_eval(&math2(Math2Func::Round, col("p"), lit_i(2)), &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    #[test]
    fn differential_cast() {
        let batch = make_batch(257, 0xCA57_0001);
        let cast = |input: Expr, dtype: &str| Expr::Cast {
            input: Box::new(input),
            dtype: dtype.into(),
            try_cast: false,
        };
        let exprs = vec![
            // int64 col -> float64 (exact convert).
            cast(col("a"), "float64"),
            // float64 col -> float64 (no-op).
            cast(col("c"), "float64"),
            // int64 col -> int64 (no-op).
            cast(col("a"), "int64"),
            // compound: cast(a -> float64) + c  (mixed convert + float arith).
            bin(BinaryOp::Add, cast(col("a"), "float64"), col("c")),
            // `double` is the other name for float64 in parse_dtype.
            cast(col("a"), "double"),
            // `long` is the other name for int64 in parse_dtype.
            cast(col("a"), "long"),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }

        // float64 -> int64 has subtle Arrow rounding/saturation semantics that
        // could mismatch `fcvt`, so it must NOT compile (interpreter handles it).
        assert!(matches!(
            compile_and_eval(&cast(col("c"), "int64"), &batch),
            Err(CodegenError::Unsupported(_))
        ));
        // A non-numeric / unsupported target dtype also stays unsupported.
        assert!(matches!(
            compile_and_eval(&cast(col("a"), "int32"), &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    /// Every cast alias `analyze` admits compiles on the scalar emitter as well as the vector
    /// one, bare and as a `CASE` branch (which `case_ty` types), and agrees with the
    /// interpreter. The scalar emitter used to match its own list of names, so a cast to
    /// `bigint` that `analyze` admitted panicked there; the vector path was unaffected, which is
    /// why a parity test through the default dispatch never saw it.
    #[test]
    fn every_cast_alias_compiles_on_the_scalar_path() {
        use bc_arrow::SimdOverride;
        use bc_expr::CaseBranch;
        let batch = make_batch(97, 0xB161_0001);
        let cast = |e: Expr, dtype: &str| Expr::Cast {
            input: Box::new(e),
            dtype: dtype.into(),
            try_cast: false,
        };
        let scalar = SimdOverride {
            force_scalar: true,
            ..Default::default()
        };
        for dtype in ["int64", "long", "bigint", "float64", "double"] {
            let case = Expr::Case {
                branches: vec![CaseBranch {
                    when: bin(BinaryOp::Gt, col("a"), lit_i(0)),
                    then: cast(col("a"), dtype),
                }],
                otherwise: Box::new(cast(col("b"), dtype)),
            };
            for e in [cast(col("a"), dtype), case] {
                for over in [scalar, SimdOverride::default()] {
                    let compiled = compile_expr_with(&e, &batch, over).expect("compiles");
                    let jit = compiled.eval(&batch).expect("evaluates on the JIT");
                    assert_eq!(&jit, &e.eval(&batch).unwrap(), "{e:?} under {over:?}");
                }
            }
        }
    }

    #[test]
    fn differential_case() {
        use bc_expr::CaseBranch;
        let batch = make_batch(257, 0xCA5E_0001);

        let case = |branches: Vec<CaseBranch>, otherwise: Expr| Expr::Case {
            branches,
            otherwise: Box::new(otherwise),
        };
        let branch = |when: Expr, then: Expr| CaseBranch { when, then };
        let cast_f = |e: Expr| Expr::Cast {
            input: Box::new(e),
            dtype: "float64".into(),
            try_cast: false,
        };

        let exprs = vec![
            // CASE WHEN a > 0 THEN a ELSE 0 - a END   (== abs(a), all i64)
            case(
                vec![branch(bin(BinaryOp::Gt, col("a"), lit_i(0)), col("a"))],
                bin(BinaryOp::Sub, lit_i(0), col("a")),
            ),
            // CASE WHEN c > 0.5 THEN c ELSE c * 2.0 END   (all f64)
            case(
                vec![branch(bin(BinaryOp::Gt, col("c"), lit_f(0.5)), col("c"))],
                bin(BinaryOp::Mul, col("c"), lit_f(2.0)),
            ),
            // 2-branch, first-WHEN-wins ordering matters:
            // CASE WHEN a > b THEN a WHEN a > 0 THEN b ELSE 0 END
            case(
                vec![
                    branch(bin(BinaryOp::Gt, col("a"), col("b")), col("a")),
                    branch(bin(BinaryOp::Gt, col("a"), lit_i(0)), col("b")),
                ],
                lit_i(0),
            ),
            // Mixed type: THEN is int-valued, ELSE float -> Case promotes to f64.
            // The interpreter's `zip` requires matched types, so the int side is
            // an explicit cast to float64 (exactly what the SQL frontend emits);
            // the JIT's `promote_to` then sees an already-f64 then-branch and an
            // f64 else, and the whole Case is f64.
            // CASE WHEN a > b THEN cast(a AS float64) ELSE c END
            case(
                vec![branch(
                    bin(BinaryOp::Gt, col("a"), col("b")),
                    cast_f(col("a")),
                )],
                col("c"),
            ),
            // Mixed THEN types across branches, all aligned to f64 for the
            // interpreter, exercising the f64 result-type fold.
            // CASE WHEN a > 0 THEN cast(a) WHEN c > 0.0 THEN c ELSE c - 1.0 END
            case(
                vec![
                    branch(bin(BinaryOp::Gt, col("a"), lit_i(0)), cast_f(col("a"))),
                    branch(bin(BinaryOp::Gt, col("c"), lit_f(0.0)), col("c")),
                ],
                bin(BinaryOp::Sub, col("c"), lit_f(1.0)),
            ),
            // Nested compound then/else (still numeric, total).
            // CASE WHEN a >= b THEN a + b ELSE a - b END
            case(
                vec![branch(
                    bin(BinaryOp::Ge, col("a"), col("b")),
                    bin(BinaryOp::Add, col("a"), col("b")),
                )],
                bin(BinaryOp::Sub, col("a"), col("b")),
            ),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }

        // A boolean THEN/ELSE is outside the numeric subset -> must not compile.
        let bool_case = case(
            vec![CaseBranch {
                when: bin(BinaryOp::Gt, col("a"), lit_i(0)),
                then: bin(BinaryOp::Gt, col("a"), col("b")),
            }],
            bin(BinaryOp::Lt, col("a"), col("b")),
        );
        assert!(matches!(
            compile_and_eval(&bool_case, &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    #[test]
    fn differential_many_seeds() {
        for seed in 1..20u64 {
            let batch = make_batch(64, seed.wrapping_mul(0x9E37_79B9));
            // (a - b) * c + a
            let e = bin(
                BinaryOp::Add,
                bin(
                    BinaryOp::Mul,
                    bin(BinaryOp::Sub, col("a"), col("b")),
                    col("c"),
                ),
                col("a"),
            );
            assert_parity(&e, &batch);
        }
    }

    #[test]
    fn empty_batch() {
        let batch = make_batch(0, 7);
        assert_parity(&bin(BinaryOp::Add, col("a"), col("b")), &batch);
        assert_parity(&bin(BinaryOp::Gt, col("a"), col("c")), &batch);
    }

    #[test]
    fn integer_division_by_nonconstant_is_unsupported() {
        // Integer div/rem by a *column* (possibly zero) would trap on a zero
        // divisor (cranelift `sdiv`/`srem`), so they must NOT compile — the
        // interpreter (which guards zero) handles them. Float div/rem stays
        // compilable. (Div/rem by a safe constant DOES compile — see below.)
        let batch = make_batch(8, 3);
        assert!(matches!(
            compile_and_eval(&bin(BinaryOp::Div, col("a"), col("b")), &batch),
            Err(CodegenError::Unsupported(_))
        ));
        assert!(matches!(
            compile_and_eval(&bin(BinaryOp::Mod, col("a"), col("b")), &batch),
            Err(CodegenError::Unsupported(_))
        ));
        // c is f64, so c / a promotes to float and DOES compile.
        assert_parity(&bin(BinaryOp::Div, col("c"), col("a")), &batch);
        // The unsafe constant divisors (0, -1) must also stay on the interpreter:
        // 0 would div-by-zero, -1 would overflow `i64::MIN / -1`.
        assert!(matches!(
            compile_and_eval(&bin(BinaryOp::Div, col("a"), lit_i(0)), &batch),
            Err(CodegenError::Unsupported(_))
        ));
        assert!(matches!(
            compile_and_eval(&bin(BinaryOp::Mod, col("a"), lit_i(-1)), &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    #[test]
    fn differential_integer_division_by_constant() {
        // `x / k` and `x % k` for a constant k ∉ {0, -1} compile and match the
        // interpreter bit-for-bit (truncate toward zero; remainder takes the
        // dividend's sign). Covers positive and negative dividends (make_batch
        // produces a, b in [-1000, 1000]) and a negative constant divisor.
        let batch = make_batch(257, 0xD150_0001);
        let exprs = vec![
            bin(BinaryOp::Div, col("a"), lit_i(2)),   // a / 2
            bin(BinaryOp::Mod, col("a"), lit_i(10)),  // a % 10  (bucketing)
            bin(BinaryOp::Div, col("a"), lit_i(100)), // a / 100
            bin(BinaryOp::Mod, col("b"), lit_i(7)),   // b % 7
            bin(BinaryOp::Div, col("a"), lit_i(-3)),  // negative divisor
            bin(BinaryOp::Mod, col("a"), lit_i(-4)),  // negative divisor, rem
            // nested: (a + b) % 8  — compound dividend, constant divisor.
            bin(
                BinaryOp::Mod,
                bin(BinaryOp::Add, col("a"), col("b")),
                lit_i(8),
            ),
        ];
        for e in &exprs {
            assert_parity(e, &batch);
        }
    }

    #[test]
    fn unsupported_string_column() {
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, false)]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(StringArray::from(vec!["x", "y"]))],
        )
        .unwrap();
        let e = bin(BinaryOp::Eq, col("s"), col("s"));
        assert!(matches!(
            compile_and_eval(&e, &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    fn nullable_batch() -> RecordBatch {
        // a, b nullable Int64; c nullable Float64 — nulls scattered across rows.
        let a = Int64Array::from(vec![Some(5), None, Some(3), Some(-2), None, Some(8)]);
        let b = Int64Array::from(vec![Some(1), Some(2), None, Some(4), Some(5), None]);
        let c = Float64Array::from(vec![Some(1.5), Some(2.0), None, None, Some(0.5), Some(9.0)]);
        let schema = Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int64, true),
            Field::new("c", DataType::Float64, true),
        ]);
        RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(a), Arc::new(b), Arc::new(c)],
        )
        .unwrap()
    }

    #[test]
    fn nullable_null_propagating_parity() {
        let batch = nullable_batch();
        // Each expr is in the null-propagating subset → JIT computes values and
        // masks; the result must match the interpreter bit-for-bit (nulls included).
        let cases = [
            bin(BinaryOp::Add, col("a"), col("b")), // int + int, both nullable
            bin(BinaryOp::Mul, col("a"), lit_i(2)), // int * literal
            bin(BinaryOp::Sub, col("a"), col("b")), // int - int
            bin(BinaryOp::Gt, col("a"), lit_i(0)),  // nullable comparison
            bin(BinaryOp::Add, col("c"), lit_f(1.0)), // float + literal
            bin(
                BinaryOp::Lt,
                bin(BinaryOp::Sub, col("a"), col("b")),
                col("c"),
            ), // (a-b) < c — three nullable cols combine
        ];
        for e in &cases {
            assert_parity(e, &batch);
        }
    }

    #[test]
    fn nullable_div_mod_not_propagating_parity() {
        // Div/Mod by a safe constant and logical NOT propagate nulls exactly (null in
        // → null out, no trap at masked slots), so they now run on the JIT over
        // nullable input instead of falling back. Pin both the classification and
        // bit-for-bit parity with the interpreter.
        let batch = nullable_batch();
        let not_gt = Expr::Not {
            input: Box::new(bin(BinaryOp::Gt, col("a"), lit_i(0))),
        };
        let cases = [
            bin(BinaryOp::Div, col("a"), lit_i(2)), // int / constant — bucketing
            bin(BinaryOp::Mod, col("a"), lit_i(3)), // int % constant
            bin(BinaryOp::Div, col("c"), lit_f(2.0)), // float / literal (IEEE)
            not_gt,                                 // NOT (a > 0) over a nullable col
        ];
        for e in &cases {
            assert!(
                is_null_propagating(e),
                "expected null-propagating classification for {e:?}"
            );
            // assert_parity drives the JIT eval (it errors out on fallback), so a
            // pass proves the JIT — not the interpreter — produced the masked result.
            assert_parity(e, &batch);
        }
    }

    #[test]
    fn nullable_all_valid_has_no_nulls() {
        // A null-propagating expr over a *null-free* batch must still match exactly
        // and carry no validity bitmap (the fast path).
        let batch = make_batch(64, 0xF00D);
        assert_parity(&bin(BinaryOp::Add, col("a"), col("b")), &batch);
    }

    #[test]
    fn nullable_and_or_kleene_parity() {
        // Boolean AND/OR over nullable columns now compile in the Kleene value+
        // validity ABI and run on the JIT with correct three-valued logic
        // (false AND null = false, true OR null = true), matching the interpreter
        // bit-for-bit instead of falling back. `assert_parity` drives the JIT eval,
        // so a pass proves the Kleene path — not the interpreter — produced it.
        let batch = nullable_batch();
        let and = |l, r| bin(BinaryOp::And, l, r);
        let or = |l, r| bin(BinaryOp::Or, l, r);
        let p1 = || {
            and(
                bin(BinaryOp::Gt, col("a"), lit_i(0)),
                bin(BinaryOp::Lt, col("b"), lit_i(5)),
            )
        };
        let cases = [
            p1(),
            or(
                bin(BinaryOp::Gt, col("a"), lit_i(0)),
                bin(BinaryOp::Lt, col("b"), lit_i(5)),
            ),
            // nested mix across three nullable columns
            or(p1(), bin(BinaryOp::Gt, col("c"), lit_f(1.0))),
            // NOT over a Kleene AND (NOT null = null)
            Expr::Not {
                input: Box::new(p1()),
            },
        ];
        for e in &cases {
            assert!(needs_kleene(e), "expected Kleene compile for {e:?}");
            assert_parity(e, &batch);
        }
    }

    /// A batch whose column type differs from the one an expression was compiled against is
    /// refused with `Unsupported`, the per-batch fallback signal, on the value-only path, the
    /// vector path and the Kleene path. Without the check the generated code read the buffer at
    /// the compiled width: 8-byte loads over a 4-byte `Date32` buffer ran past its end, and an
    /// `Int64` buffer under `Float64` code was reinterpreted bit for bit.
    #[test]
    fn a_batch_of_another_column_type_falls_back() {
        use arrow::array::Date32Array;
        use bc_arrow::SimdOverride;
        let batch = |cols: Vec<(&str, ArrayRef)>| RecordBatch::try_from_iter(cols).unwrap();
        let ints = || Arc::new(Int64Array::from(vec![1_i64, -2, 3, 4])) as ArrayRef;
        let floats = || Arc::new(Float64Array::from(vec![1.5, -2.5, 3.5, 4.5])) as ArrayRef;
        let dates = || Arc::new(Date32Array::from(vec![1, -2, 3, 4])) as ArrayRef;
        let scalar = SimdOverride {
            force_scalar: true,
            ..Default::default()
        };
        let refuses = |e: &Expr, compiled_on: &RecordBatch, over, evaluated_on: &RecordBatch| {
            let c = compile_expr_with(e, compiled_on, over).expect("compiles");
            // Positive control: the batch it was compiled on evaluates on the JIT.
            assert!(c.eval(compiled_on).is_ok(), "{e:?} on its own batch");
            assert!(
                matches!(c.eval(evaluated_on), Err(CodegenError::Unsupported(_))),
                "{e:?} compiled on {:?} must refuse {:?}",
                compiled_on.schema(),
                evaluated_on.schema()
            );
        };

        let add = bin(BinaryOp::Add, col("a"), lit_i(1));
        let int_a = batch(vec![("a", ints())]);
        for over in [scalar, SimdOverride::default()] {
            refuses(&add, &int_a, over, &batch(vec![("a", dates())]));
            refuses(&add, &int_a, over, &batch(vec![("a", floats())]));
            let neg = bin(BinaryOp::Mul, col("a"), lit_f(-1.0));
            refuses(&neg, &batch(vec![("a", floats())]), over, &int_a);
            let date_cmp = bin(BinaryOp::Lt, col("a"), col("b"));
            let two_dates = batch(vec![("a", dates()), ("b", dates())]);
            refuses(
                &date_cmp,
                &two_dates,
                over,
                &batch(vec![("a", dates()), ("b", ints())]),
            );
        }

        // The Kleene ABI: a compound predicate that cannot vectorize on the scalar path.
        let kleene = bin(
            BinaryOp::And,
            bin(BinaryOp::Gt, col("a"), lit_i(0)),
            bin(BinaryOp::Lt, col("b"), lit_i(5)),
        );
        assert!(needs_kleene(&kleene));
        let two_ints = batch(vec![("a", ints()), ("b", ints())]);
        refuses(
            &kleene,
            &two_ints,
            scalar,
            &batch(vec![("a", ints()), ("b", dates())]),
        );
    }

    #[test]
    fn nullable_case_still_falls_back() {
        // CASE's result value depends on which branch is selected, so it is not
        // Kleene-supported and not null-propagating; over a nullable column it still
        // defers to the interpreter for correct branch-null semantics.
        use bc_expr::CaseBranch;
        let schema = Schema::new(vec![Field::new("a", DataType::Int64, true)]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]))],
        )
        .unwrap();
        let case = Expr::Case {
            branches: vec![CaseBranch {
                when: bin(BinaryOp::Gt, col("a"), lit_i(0)),
                then: col("a"),
            }],
            otherwise: Box::new(lit_i(0)),
        };
        let compiled = compile_expr(&case, &batch).expect("compiles on the sample shape");
        assert!(matches!(
            compiled.eval(&batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    #[test]
    fn unsupported_bool_literal_and_ops() {
        let batch = make_batch(8, 3);
        let blit = Expr::Lit {
            value: Literal::Bool(true),
        };
        assert!(matches!(
            compile_and_eval(&blit, &batch),
            Err(CodegenError::Unsupported(_))
        ));
        // AND/OR over *non-boolean* operands stays unsupported (the JIT has no
        // truthiness for numbers). AND/OR over booleans IS supported — see
        // `differential_boolean_ops`.
        let e = bin(BinaryOp::And, col("a"), col("b"));
        assert!(matches!(
            compile_and_eval(&e, &batch),
            Err(CodegenError::Unsupported(_))
        ));
    }

    /// Benchmark the engine's core thesis — a fused, compile-once native JIT
    /// kernel beats the array-at-a-time interpreter — across a spread of
    /// representative compound expressions. Ignored by default (timing, not
    /// correctness). Run with:
    /// `cargo test -p bc-codegen --release -- --ignored bench_jit_vs_interpreter --nocapture`.
    ///
    /// For each expression we compile **once** with `compile_expr` (so the
    /// reported JIT time is steady-state per-batch eval, not compilation) and
    /// time `iters` evals of the compiled kernel against `iters` evals of the
    /// interpreter. We also assert bit-for-bit parity inside the bench so it can
    /// never silently measure wrong code.
    #[test]
    #[ignore = "timing study: compiled JIT eval vs interpreter, steady-state per batch"]
    fn bench_jit_vs_interpreter() {
        use bc_expr::{CaseBranch, MathFunc};
        use std::time::Instant;

        fn math(func: MathFunc, input: Expr) -> Expr {
            Expr::Math {
                func,
                input: Box::new(input),
            }
        }

        let n = 1_000_000;
        let iters = 50;
        let batch = make_batch(n, 0xDEAD_BEEF);

        // A spread of representative expressions of increasing complexity.
        // Each is total over `make_batch` data (no div/mod, sqrt/ln only over
        // `abs(..)` so no NaN) — keeping JIT and interpreter bit-for-bit equal.
        let cases: Vec<(&str, Expr)> = vec![
            // standalone integer comparison (the vectorized filter win): a > b
            ("a > b (i64 cmp)", bin(BinaryOp::Gt, col("a"), col("b"))),
            // standalone integer arithmetic (vectorized projection): a + b
            ("a + b (i64 arith)", bin(BinaryOp::Add, col("a"), col("b"))),
            // float comparison with the total-order NaN algebra: c < a
            ("c < a (f64 cmp)", bin(BinaryOp::Lt, col("c"), col("a"))),
            // simple: (a - b) * c
            (
                "(a - b) * c",
                bin(
                    BinaryOp::Mul,
                    bin(BinaryOp::Sub, col("a"), col("b")),
                    col("c"),
                ),
            ),
            // compound arithmetic: (a - b) * c + a * 2.0
            (
                "(a - b) * c + a * 2.0",
                bin(
                    BinaryOp::Add,
                    bin(
                        BinaryOp::Mul,
                        bin(BinaryOp::Sub, col("a"), col("b")),
                        col("c"),
                    ),
                    bin(BinaryOp::Mul, col("a"), lit_f(2.0)),
                ),
            ),
            // boolean predicate: (a > b) AND (c < a)
            (
                "(a > b) AND (c < a)",
                bin(
                    BinaryOp::And,
                    bin(BinaryOp::Gt, col("a"), col("b")),
                    bin(BinaryOp::Lt, col("c"), col("a")),
                ),
            ),
            // transcendental math: sqrt(abs(c)) + ln(abs(a) + 1.0)
            (
                "sqrt(abs(c)) + ln(abs(a) + 1.0)",
                bin(
                    BinaryOp::Add,
                    math(MathFunc::Sqrt, math(MathFunc::Abs, col("c"))),
                    math(
                        MathFunc::Ln,
                        bin(BinaryOp::Add, math(MathFunc::Abs, col("a")), lit_f(1.0)),
                    ),
                ),
            ),
            // CASE: CASE WHEN a > 0 THEN a*c ELSE 0-a END  (then/else both F64)
            (
                "CASE WHEN a > 0 THEN a*c ELSE 0-a END",
                Expr::Case {
                    branches: vec![CaseBranch {
                        when: bin(BinaryOp::Gt, col("a"), lit_i(0)),
                        then: bin(BinaryOp::Mul, col("a"), col("c")),
                    }],
                    otherwise: Box::new(bin(BinaryOp::Sub, lit_f(0.0), col("a"))),
                },
            ),
        ];

        println!(
            "\nJIT vs interpreter (n={n} rows, {iters} iters/expr, compile-once JIT)\n\
             {:<40} {:>14} {:>14} {:>9}",
            "expression", "interp ns/iter", "jit ns/iter", "speedup"
        );
        println!("{}", "-".repeat(80));

        for (label, expr) in &cases {
            // Compile once; this is the steady-state kernel we re-run per batch.
            let compiled = compile_expr(expr, &batch).expect("should compile");

            // Correctness: the compiled kernel must match the interpreter oracle
            // bit-for-bit, else the timing below is meaningless.
            let jit_out = compiled.eval(&batch).expect("jit eval");
            let interp_out = expr.eval(&batch).expect("interp eval");
            assert_eq!(
                jit_out.data_type(),
                interp_out.data_type(),
                "result dtype mismatch for `{label}`"
            );
            assert_eq!(&jit_out, &interp_out, "value mismatch for `{label}`");

            // Warmup (already done above for both paths via the parity check).
            let t0 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(compiled.eval(&batch).unwrap());
            }
            let jit = t0.elapsed() / iters;

            let t1 = Instant::now();
            for _ in 0..iters {
                std::hint::black_box(expr.eval(&batch).unwrap());
            }
            let interp = t1.elapsed() / iters;

            let speedup = interp.as_secs_f64() / jit.as_secs_f64();
            println!(
                "{:<40} {:>14} {:>14} {:>8.2}x",
                label,
                interp.as_nanos(),
                jit.as_nanos(),
                speedup
            );
        }
        println!();
    }

    /// Randomized differential fuzz: generate thousands of random expression
    /// trees from the supported subset and assert the JIT is bit-for-bit equal
    /// to the interpreter on every one. Deterministic (fixed seed) for CI.
    ///
    /// The generator tracks each node's value *kind* (numeric vs boolean) so it
    /// only ever combines compatible nodes, keeping every tree inside the
    /// compilable subset. To preserve exact array equality (`assert_parity` uses
    /// `assert_eq!`, and `NaN != NaN`) it: never emits integer or float
    /// Div/Mod (so no `inf`/`NaN` from division), and only applies `sqrt` to
    /// `abs(..)` of its operand (so no `NaN` from a negative radicand). All
    /// other ops are total over the modest-magnitude `make_batch` data.
    #[test]
    fn differential_fuzz() {
        use bc_expr::MathFunc;

        /// Value kind of a generated node, so we only combine compatible nodes.
        #[derive(Clone, Copy, PartialEq)]
        enum Kind {
            Num,
            Bool,
        }

        fn math(func: MathFunc, input: Expr) -> Expr {
            Expr::Math {
                func,
                input: Box::new(input),
            }
        }

        /// Generate a numeric-valued expression of depth at most `depth`.
        fn gen_num(rng: &mut Rng, depth: u32) -> Expr {
            // Leaf: a column or a literal.
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return match rng.next_u64() % 5 {
                    0 => col("a"),
                    1 => col("b"),
                    2 => col("c"),
                    3 => lit_i(rng.i64_small()),
                    _ => lit_f(rng.f64_small()),
                };
            }
            match rng.next_u64() % 5 {
                // Arithmetic over two numeric children (Add/Sub/Mul only — no
                // Div/Mod, to avoid div-by-zero traps and inf/NaN results).
                0..=2 => {
                    let op = match rng.next_u64() % 3 {
                        0 => BinaryOp::Add,
                        1 => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
                }
                // Unary math wrapper. `sqrt`/`ln`/`log10`/`log2` are only ever
                // applied to `abs(..) + 1` so the argument is strictly positive
                // and the result is never NaN. The remaining transcendentals are
                // finite for all finite inputs. asin/acos are kept OUT of the
                // fuzzer (their domain is [-1, 1], which arbitrary subtrees
                // violate, producing NaN that would fail `assert_eq!`).
                3 => {
                    let which = rng.next_u64() % 11;
                    let inner = gen_num(rng, depth - 1);
                    // `abs(inner) + 1` -> strictly positive, for domain-restricted
                    // funcs (sqrt/ln/logN); the +1 keeps the argument > 0.
                    let pos = bin(
                        BinaryOp::Add,
                        math(MathFunc::Abs, inner.clone()),
                        lit_f(1.0),
                    );
                    match which {
                        0 => math(MathFunc::Floor, inner),
                        1 => math(MathFunc::Ceil, inner),
                        2 => math(MathFunc::Trunc, inner),
                        3 => math(MathFunc::Abs, inner),
                        4 => math(MathFunc::Sqrt, pos),
                        5 => math(MathFunc::Ln, pos),
                        6 => math(MathFunc::Log10, pos),
                        7 => math(MathFunc::Log2, pos),
                        8 => math(MathFunc::Atan, inner),
                        9 => math(MathFunc::Tanh, inner),
                        // exp can overflow to +inf for large inputs, which is
                        // still bit-identical (inf == inf), but feed it a bounded
                        // argument via atan (range (-pi/2, pi/2)) to stay finite.
                        _ => math(MathFunc::Exp, math(MathFunc::Atan, inner)),
                    }
                }
                _ => {
                    // abs of a numeric child (type-preserving).
                    math(MathFunc::Abs, gen_num(rng, depth - 1))
                }
            }
        }

        /// Generate a boolean-valued expression of depth at most `depth`.
        fn gen_bool(rng: &mut Rng, depth: u32) -> Expr {
            // Leaf (or forced at depth 0): a comparison of two numeric children.
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                let op = match rng.next_u64() % 6 {
                    0 => BinaryOp::Eq,
                    1 => BinaryOp::Ne,
                    2 => BinaryOp::Lt,
                    3 => BinaryOp::Le,
                    4 => BinaryOp::Gt,
                    _ => BinaryOp::Ge,
                };
                let d = depth.saturating_sub(1);
                return bin(op, gen_num(rng, d), gen_num(rng, d));
            }
            match rng.next_u64() % 4 {
                0 => Expr::Not {
                    input: Box::new(gen_bool(rng, depth - 1)),
                },
                1 => bin(
                    BinaryOp::And,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
                2 => bin(
                    BinaryOp::Or,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
                _ => {
                    let op = match rng.next_u64() % 6 {
                        0 => BinaryOp::Eq,
                        1 => BinaryOp::Ne,
                        2 => BinaryOp::Lt,
                        3 => BinaryOp::Le,
                        4 => BinaryOp::Gt,
                        _ => BinaryOp::Ge,
                    };
                    bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
                }
            }
        }

        // Fixed master seed -> reproducible in CI. Each iteration derives a
        // fresh sub-seed for the tree (and reuses a batch, re-rolled a few
        // times to vary the data the trees run over).
        let mut master = Rng(0xC0FF_EE12_3456_789A);
        let batches = [
            make_batch(129, 0x1111_2222),
            make_batch(129, 0x3333_4444),
            make_batch(129, 0x5555_6666),
        ];

        const ITERS: usize = 2000;
        for it in 0..ITERS {
            let seed = master.next_u64();
            let mut rng = Rng(seed | 1); // never seed xorshift with 0
            let kind = if rng.next_u64().is_multiple_of(2) {
                Kind::Num
            } else {
                Kind::Bool
            };
            let expr = match kind {
                Kind::Num => gen_num(&mut rng, 4),
                Kind::Bool => gen_bool(&mut rng, 4),
            };
            let batch = &batches[it % batches.len()];
            assert_parity(&expr, batch);
        }
    }

    /// Differential fuzzer for the Kleene path: random boolean `And`/`Or`/`Not` trees
    /// of comparisons over **nullable** columns, asserting the JIT's value+validity
    /// output matches the interpreter's three-valued logic bit-for-bit. The null-free
    /// `differential_fuzz` validates the value bits; this validates the validity bits
    /// (`false AND null = false`, `true OR null = true`, `NOT null = null`, …).
    #[test]
    fn differential_fuzz_kleene_nullable() {
        fn make_nullable(n: usize, seed: u64) -> RecordBatch {
            let mut rng = Rng(seed);
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            let mut c = Vec::with_capacity(n);
            for _ in 0..n {
                // ~1 in 4 values null, independently per column.
                a.push((!rng.next_u64().is_multiple_of(4)).then(|| rng.i64_small()));
                b.push((!rng.next_u64().is_multiple_of(4)).then(|| rng.i64_small()));
                c.push((!rng.next_u64().is_multiple_of(4)).then(|| rng.f64_small()));
            }
            let schema = Schema::new(vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::Int64, true),
                Field::new("c", DataType::Float64, true),
            ]);
            RecordBatch::try_new(
                Arc::new(schema),
                vec![
                    Arc::new(Int64Array::from(a)),
                    Arc::new(Int64Array::from(b)),
                    Arc::new(Float64Array::from(c)),
                ],
            )
            .unwrap()
        }
        fn gen_num(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return match rng.next_u64() % 5 {
                    0 => col("a"),
                    1 => col("b"),
                    2 => col("c"),
                    3 => lit_i(rng.i64_small()),
                    _ => lit_f(rng.f64_small()),
                };
            }
            let op = match rng.next_u64() % 3 {
                0 => BinaryOp::Add,
                1 => BinaryOp::Sub,
                _ => BinaryOp::Mul,
            };
            bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
        }
        fn gen_bool(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                let op = match rng.next_u64() % 6 {
                    0 => BinaryOp::Eq,
                    1 => BinaryOp::Ne,
                    2 => BinaryOp::Lt,
                    3 => BinaryOp::Le,
                    4 => BinaryOp::Gt,
                    _ => BinaryOp::Ge,
                };
                let d = depth.saturating_sub(1);
                return bin(op, gen_num(rng, d), gen_num(rng, d));
            }
            match rng.next_u64() % 3 {
                0 => Expr::Not {
                    input: Box::new(gen_bool(rng, depth - 1)),
                },
                1 => bin(
                    BinaryOp::And,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
                _ => bin(
                    BinaryOp::Or,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
            }
        }
        let mut master = Rng(0x5EED_1234_ABCD_0001);
        let batches = [
            make_nullable(131, 0xAAAA_0001),
            make_nullable(131, 0xBBBB_0002),
            make_nullable(131, 0xCCCC_0003),
        ];
        for it in 0..2000 {
            let mut rng = Rng(master.next_u64() | 1);
            let expr = gen_bool(&mut rng, 4);
            assert_parity(&expr, &batches[it % batches.len()]);
        }
    }

    #[test]
    fn simd_f64_arithmetic_parity_across_sizes() {
        use bc_expr::BinaryOp::{Add, Div, Mul, Sub};
        let exprs = [
            bin(Add, col("c"), lit_f(1.5)),
            bin(Mul, col("c"), col("c")),
            bin(Sub, bin(Mul, col("c"), lit_f(2.0)), col("c")),
            bin(Div, bin(Add, col("c"), lit_f(10.0)), lit_f(3.0)), // constant denominator
        ];
        // Confirm these actually take the vector path (not silently the scalar one).
        let sample = make_batch(8, 1);
        for e in &exprs {
            let mut cols = ColumnSet::default();
            analyze(e, &sample, &mut cols).unwrap();
            assert!(simd_ty(e, &cols).is_some(), "expected SIMD path for {e:?}");
        }
        // Parity at even AND odd sizes — odd exercises the scalar remainder loop.
        for &n in &[1usize, 2, 3, 7, 8, 64, 129] {
            let batch = make_batch(n, 0x51AB ^ n as u64);
            for e in &exprs {
                assert_parity(e, &batch);
            }
        }
    }

    /// Pure-F64 arithmetic fuzzer over NULLABLE columns: exercises the SIMD value
    /// lanes, the scalar remainder (odd sizes), and the null-propagating mask
    /// (applied in `eval` exactly as on the scalar path). `+,-,*` only — no `/`, so
    /// no `0/0` NaN can make `assert_eq!` spuriously differ (inf still compares equal).
    #[test]
    fn simd_f64_fuzz_nullable() {
        fn make_c(n: usize, seed: u64) -> RecordBatch {
            let mut rng = Rng(seed);
            let c: Vec<Option<f64>> = (0..n)
                .map(|_| (!rng.next_u64().is_multiple_of(4)).then(|| rng.f64_small()))
                .collect();
            let schema = Schema::new(vec![Field::new("c", DataType::Float64, true)]);
            RecordBatch::try_new(Arc::new(schema), vec![Arc::new(Float64Array::from(c))]).unwrap()
        }
        fn gen(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return if rng.next_u64().is_multiple_of(2) {
                    col("c")
                } else {
                    lit_f(rng.f64_small())
                };
            }
            let op = match rng.next_u64() % 3 {
                0 => BinaryOp::Add,
                1 => BinaryOp::Sub,
                _ => BinaryOp::Mul,
            };
            bin(op, gen(rng, depth - 1), gen(rng, depth - 1))
        }
        let mut master = Rng(0xABCD_0123_4567_89AB);
        let batches = [make_c(129, 0x11), make_c(130, 0x22), make_c(63, 0x33)];
        for it in 0..1000 {
            let mut rng = Rng(master.next_u64() | 1);
            let e = gen(&mut rng, 4);
            assert_parity(&e, &batches[it % batches.len()]);
        }
    }

    /// Differential fuzzer for the newer JIT nodes: `Cast` and `Case`.
    ///
    /// These paths were added after the original `differential_fuzz` and were
    /// not exercised by it. This generator builds numeric trees that include
    /// `Cast` (always to `float64`, plus int-only `int64` no-ops) and `Case`
    /// nodes, then asserts the JIT result is bit-for-bit identical to the
    /// interpreter oracle.
    ///
    /// Type discipline (so the interpreter's Arrow `zip` accepts the Case, and
    /// so casts stay exact):
    ///   * A Case is generated in ONE fixed result type — either all-integer
    ///     (every then/otherwise is an integer-only subtree) or all-float
    ///     (every then/otherwise is wrapped in `Cast(_, "float64")`, so it is
    ///     uniformly f64). Mixing int/float then-branches is never produced.
    ///   * `Cast` only ever targets `float64` (int->float or float->float, both
    ///     exact), or `int64` applied to an already-integer subtree (a no-op).
    ///     Float->int is NEVER generated (unsupported / not bit-exact).
    ///
    /// All numeric children obey the same NaN/inf/trap-free rules as the base
    /// fuzzer (no integer div/mod; sqrt/ln over abs(..)+1; no asin/acos).
    #[test]
    fn differential_fuzz_extended() {
        use bc_expr::{CaseBranch, MathFunc};

        fn math(func: MathFunc, input: Expr) -> Expr {
            Expr::Math {
                func,
                input: Box::new(input),
            }
        }
        fn cast(input: Expr, dtype: &str) -> Expr {
            Expr::Cast {
                input: Box::new(input),
                dtype: dtype.into(),
                try_cast: false,
            }
        }
        fn cast_f(e: Expr) -> Expr {
            cast(e, "float64")
        }

        /// Integer-ONLY numeric subtree (result is always i64). Uses only int
        /// columns (`a`, `b`), int literals, Add/Sub/Mul, and Abs — none of
        /// which introduce a float, so the whole tree stays Int64-typed. This
        /// lets all-integer Case branches share one matched type.
        fn gen_int(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return match rng.next_u64() % 3 {
                    0 => col("a"),
                    1 => col("b"),
                    _ => lit_i(rng.i64_small()),
                };
            }
            match rng.next_u64() % 4 {
                0..=2 => {
                    let op = match rng.next_u64() % 3 {
                        0 => BinaryOp::Add,
                        1 => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    bin(op, gen_int(rng, depth - 1), gen_int(rng, depth - 1))
                }
                _ => math(MathFunc::Abs, gen_int(rng, depth - 1)),
            }
        }

        /// General numeric subtree (int- or float-valued), trap/NaN/inf-free.
        /// Mirrors the base fuzzer's `gen_num` safeguards and additionally may
        /// emit `Cast`/`Case` nodes so those paths get nested exercise too.
        fn gen_num(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return match rng.next_u64() % 5 {
                    0 => col("a"),
                    1 => col("b"),
                    2 => col("c"),
                    3 => lit_i(rng.i64_small()),
                    _ => lit_f(rng.f64_small()),
                };
            }
            match rng.next_u64() % 7 {
                0 | 1 => {
                    let op = match rng.next_u64() % 3 {
                        0 => BinaryOp::Add,
                        1 => BinaryOp::Sub,
                        _ => BinaryOp::Mul,
                    };
                    bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
                }
                2 => {
                    let which = rng.next_u64() % 11;
                    let inner = gen_num(rng, depth - 1);
                    let pos = bin(
                        BinaryOp::Add,
                        math(MathFunc::Abs, inner.clone()),
                        lit_f(1.0),
                    );
                    match which {
                        0 => math(MathFunc::Floor, inner),
                        1 => math(MathFunc::Ceil, inner),
                        2 => math(MathFunc::Trunc, inner),
                        3 => math(MathFunc::Abs, inner),
                        4 => math(MathFunc::Sqrt, pos),
                        5 => math(MathFunc::Ln, pos),
                        6 => math(MathFunc::Log10, pos),
                        7 => math(MathFunc::Log2, pos),
                        8 => math(MathFunc::Atan, inner),
                        9 => math(MathFunc::Tanh, inner),
                        _ => math(MathFunc::Exp, math(MathFunc::Atan, inner)),
                    }
                }
                3 => math(MathFunc::Abs, gen_num(rng, depth - 1)),
                // Cast to float64: exact whether the child is int or float.
                4 => cast_f(gen_num(rng, depth - 1)),
                // Cast to int64 over an integer-typed child: a no-op (exact).
                5 => cast(gen_int(rng, depth - 1), "int64"),
                // Nested Case producing a numeric value.
                _ => gen_case(rng, depth - 1),
            }
        }

        /// Generate a NUMERIC-valued `Case` of a single fixed result type.
        /// 1..=3 branches; each `when` is a boolean subtree (reusing the base
        /// `gen_bool`); then/otherwise are all the same numeric type.
        fn gen_case(rng: &mut Rng, depth: u32) -> Expr {
            let n_branches = 1 + (rng.next_u64() % 3) as usize; // 1..=3
            let float_case = rng.next_u64().is_multiple_of(2);
            // Per-branch then/otherwise generators, uniformly typed.
            let then_of = |rng: &mut Rng| {
                if float_case {
                    cast_f(gen_num(rng, depth))
                } else {
                    gen_int(rng, depth)
                }
            };
            let branches: Vec<CaseBranch> = (0..n_branches)
                .map(|_| CaseBranch {
                    when: gen_bool(rng, depth),
                    then: then_of(rng),
                })
                .collect();
            let otherwise = then_of(rng);
            Expr::Case {
                branches,
                otherwise: Box::new(otherwise),
            }
        }

        /// Boolean subtree generator (comparisons of numeric children + the
        /// And/Or/Not combinators). Identical in spirit to the base fuzzer's
        /// `gen_bool`; defined locally so the extended fuzzer is self-contained.
        fn gen_bool(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                let op = match rng.next_u64() % 6 {
                    0 => BinaryOp::Eq,
                    1 => BinaryOp::Ne,
                    2 => BinaryOp::Lt,
                    3 => BinaryOp::Le,
                    4 => BinaryOp::Gt,
                    _ => BinaryOp::Ge,
                };
                let d = depth.saturating_sub(1);
                return bin(op, gen_num(rng, d), gen_num(rng, d));
            }
            match rng.next_u64() % 4 {
                0 => Expr::Not {
                    input: Box::new(gen_bool(rng, depth - 1)),
                },
                1 => bin(
                    BinaryOp::And,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
                2 => bin(
                    BinaryOp::Or,
                    gen_bool(rng, depth - 1),
                    gen_bool(rng, depth - 1),
                ),
                _ => {
                    let op = match rng.next_u64() % 6 {
                        0 => BinaryOp::Eq,
                        1 => BinaryOp::Ne,
                        2 => BinaryOp::Lt,
                        3 => BinaryOp::Le,
                        4 => BinaryOp::Gt,
                        _ => BinaryOp::Ge,
                    };
                    bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
                }
            }
        }

        let mut master = Rng(0xCA5E_CA57_F0F0_1234);
        let batches = [
            make_batch(129, 0xA1A1_B2B2),
            make_batch(129, 0xC3C3_D4D4),
            make_batch(129, 0xE5E5_F6F6),
        ];

        const ITERS: usize = 2000;
        for it in 0..ITERS {
            let seed = master.next_u64();
            let mut rng = Rng(seed | 1); // never seed xorshift with 0
                                         // Always root in a Cast or Case so every iteration exercises
                                         // at least one of the newer nodes; nested gen_num may add more.
            let expr = if rng.next_u64().is_multiple_of(2) {
                gen_case(&mut rng, 3)
            } else {
                // Root cast: float64 of any subtree, or an int64 no-op cast.
                if rng.next_u64().is_multiple_of(2) {
                    cast_f(gen_num(&mut rng, 3))
                } else {
                    cast(gen_int(&mut rng, 3), "int64")
                }
            };
            let batch = &batches[it % batches.len()];
            assert_parity(&expr, batch);
        }
    }

    #[test]
    fn unknown_column() {
        let batch = make_batch(4, 9);
        let e = col("nope");
        assert!(matches!(
            compile_and_eval(&e, &batch),
            Err(CodegenError::UnknownColumn(_))
        ));
    }

    /// Assert `expr` takes the vector path (else the SIMD-specific tests would
    /// silently validate the scalar path instead).
    fn assert_simd(expr: &Expr, sample: &RecordBatch) {
        let mut cols = ColumnSet::default();
        analyze(expr, sample, &mut cols).expect("analyzes");
        assert!(
            simd_ty(expr, &cols).is_some(),
            "expected SIMD path for {expr:?}"
        );
    }

    #[test]
    fn simd_integer_comparison_and_not_parity_across_sizes() {
        let cast_f = |e: Expr| Expr::Cast {
            input: Box::new(e),
            dtype: "float64".into(),
            try_cast: false,
        };
        let exprs = [
            // integer arithmetic -> I64X2 lanes
            bin(BinaryOp::Add, col("a"), col("b")),
            bin(BinaryOp::Mul, col("a"), lit_i(3)),
            bin(
                BinaryOp::Sub,
                bin(BinaryOp::Add, col("a"), col("b")),
                col("a"),
            ),
            // integer comparisons -> boolean lane mask (the filter win)
            bin(BinaryOp::Gt, col("a"), col("b")),
            bin(BinaryOp::Eq, col("a"), col("b")),
            bin(BinaryOp::Le, col("a"), lit_i(5)),
            bin(BinaryOp::Ne, col("a"), lit_i(0)),
            // float comparisons -> boolean lane mask (total-order NaN algebra)
            bin(BinaryOp::Lt, col("c"), lit_f(0.0)),
            bin(BinaryOp::Ge, col("c"), col("c")),
            // mixed int/float comparison -> i64 lane promoted to f64 then fcmp
            bin(BinaryOp::Gt, col("a"), col("c")),
            bin(
                BinaryOp::Le,
                bin(BinaryOp::Mul, col("a"), lit_f(1.5)),
                col("c"),
            ),
            // NOT of a comparison -> bnot on the canonical mask
            Expr::Not {
                input: Box::new(bin(BinaryOp::Gt, col("a"), col("b"))),
            },
            // cast i64 -> f64 inside arithmetic / comparison
            bin(BinaryOp::Add, cast_f(col("a")), col("c")),
            bin(BinaryOp::Gt, cast_f(col("a")), col("c")),
        ];
        let sample = make_batch(8, 1);
        for e in &exprs {
            assert_simd(e, &sample);
        }
        // Parity at even AND odd sizes — odd exercises the scalar remainder loop,
        // n=0 the empty case, n=1 a pure-remainder run.
        for &n in &[0usize, 1, 2, 3, 7, 8, 64, 129] {
            let batch = make_batch(n, 0x5145D ^ n as u64);
            for e in &exprs {
                assert_parity(e, &batch);
            }
        }
    }

    #[test]
    fn simd_comparison_nan_total_order_parity() {
        // The vector float comparison must reproduce the interpreter's total-order
        // NaN semantics (NaN == NaN, NaN sorts above every non-NaN), not bare IEEE.
        // The fuzzer never produces NaN, so this pins the NaN lanes on the SIMD path.
        let nan = f64::NAN;
        // 5 rows (odd) so both the vector loop and the scalar remainder see a NaN.
        let a = vec![1.0, nan, 3.0, nan, nan];
        let b = vec![2.0, 2.0, nan, nan, 5.0];
        let schema = Schema::new(vec![
            Field::new("a", DataType::Float64, false),
            Field::new("b", DataType::Float64, false),
        ]);
        let batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(Float64Array::from(a)),
                Arc::new(Float64Array::from(b)),
            ],
        )
        .unwrap();
        for op in [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
        ] {
            let e = bin(op, col("a"), col("b"));
            assert_simd(&e, &batch);
            assert_parity(&e, &batch);
        }
    }

    #[test]
    fn simd_nullable_comparison_and_arith_parity() {
        // Comparisons / integer arithmetic / NOT are null-propagating, so the vector
        // path runs over the raw buffers and `eval` masks the output — matching the
        // interpreter bit-for-bit (nulls included). `assert_parity` drives the JIT
        // eval, so a pass proves the SIMD path produced the masked result.
        let batch = nullable_batch();
        let cases = [
            bin(BinaryOp::Gt, col("a"), lit_i(0)),
            bin(BinaryOp::Add, col("a"), col("b")),
            bin(BinaryOp::Lt, col("c"), lit_f(1.0)),
            bin(BinaryOp::Gt, col("a"), col("c")), // mixed promotion, nullable
            Expr::Not {
                input: Box::new(bin(BinaryOp::Ge, col("a"), col("b"))),
            },
        ];
        let sample = make_batch(8, 2);
        for e in &cases {
            assert_simd(e, &sample);
            assert!(
                is_null_propagating(e),
                "expected null-propagating for {e:?}"
            );
            assert_parity(e, &batch);
        }
    }

    /// Differential fuzzer for the extended SIMD subset: random trees of integer /
    /// float arithmetic, comparisons, `Not`, and casts (NO `And`/`Or`, so every tree
    /// stays on the vector path) over nullable columns. Asserts each tree takes the
    /// SIMD path AND is bit-for-bit equal to the interpreter, exercising the vector
    /// lanes, the scalar remainder (odd sizes), and the null mask.
    #[test]
    fn simd_fuzz_extended_nullable() {
        fn make_nullable(n: usize, seed: u64) -> RecordBatch {
            let mut rng = Rng(seed);
            let a: Vec<Option<i64>> = (0..n)
                .map(|_| (!rng.next_u64().is_multiple_of(4)).then(|| rng.i64_small()))
                .collect();
            let b: Vec<Option<i64>> = (0..n)
                .map(|_| (!rng.next_u64().is_multiple_of(4)).then(|| rng.i64_small()))
                .collect();
            let c: Vec<Option<f64>> = (0..n)
                .map(|_| (!rng.next_u64().is_multiple_of(4)).then(|| rng.f64_small()))
                .collect();
            let schema = Schema::new(vec![
                Field::new("a", DataType::Int64, true),
                Field::new("b", DataType::Int64, true),
                Field::new("c", DataType::Float64, true),
            ]);
            RecordBatch::try_new(
                Arc::new(schema),
                vec![
                    Arc::new(Int64Array::from(a)),
                    Arc::new(Int64Array::from(b)),
                    Arc::new(Float64Array::from(c)),
                ],
            )
            .unwrap()
        }
        // Numeric subtree: columns/literals + Add/Sub/Mul (no Div/Mod -> no inf/NaN
        // from division, so `assert_eq!` never spuriously differs).
        fn gen_num(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(3) {
                return match rng.next_u64() % 5 {
                    0 => col("a"),
                    1 => col("b"),
                    2 => col("c"),
                    3 => lit_i(rng.i64_small()),
                    _ => lit_f(rng.f64_small()),
                };
            }
            let op = match rng.next_u64() % 3 {
                0 => BinaryOp::Add,
                1 => BinaryOp::Sub,
                _ => BinaryOp::Mul,
            };
            bin(op, gen_num(rng, depth - 1), gen_num(rng, depth - 1))
        }
        // Boolean subtree: comparisons + Not (NO And/Or, to stay vectorizable).
        fn gen_bool(rng: &mut Rng, depth: u32) -> Expr {
            if depth == 0 || rng.next_u64().is_multiple_of(2) {
                let op = match rng.next_u64() % 6 {
                    0 => BinaryOp::Eq,
                    1 => BinaryOp::Ne,
                    2 => BinaryOp::Lt,
                    3 => BinaryOp::Le,
                    4 => BinaryOp::Gt,
                    _ => BinaryOp::Ge,
                };
                let d = depth.saturating_sub(1);
                return bin(op, gen_num(rng, d), gen_num(rng, d));
            }
            Expr::Not {
                input: Box::new(gen_bool(rng, depth - 1)),
            }
        }
        let mut master = Rng(0x51AB_FACE_1234_0001);
        let batches = [
            make_nullable(129, 0x9001),
            make_nullable(130, 0x9002),
            make_nullable(63, 0x9003),
        ];
        let sample = make_batch(8, 7);
        for it in 0..2000 {
            let mut rng = Rng(master.next_u64() | 1);
            // Half boolean trees (comparison/Not), half numeric arithmetic.
            let expr = if rng.next_u64().is_multiple_of(2) {
                gen_bool(&mut rng, 4)
            } else {
                gen_num(&mut rng, 4)
            };
            assert_simd(&expr, &sample);
            assert_parity(&expr, &batches[it % batches.len()]);
        }
    }

    /// The multiversion oracle: the same expression compiled at every SIMD
    /// width/unroll must be bit-for-bit identical to the interpreter. This is the
    /// safety net for the runtime-multiversioned width (A3) — wider IR vectors are
    /// legalized by Cranelift (split into 128-bit ops where the host lacks AVX), so
    /// this exercises the *correctness* of every width on any host even when the
    /// native instructions aren't available. Covers odd/empty/tail sizes across all
    /// of arithmetic, comparison, mixed promotion, `Not`, and cast.
    #[test]
    fn simd_multiversion_parity() {
        use bc_arrow::SimdOverride;
        let cast_f = |e: Expr| Expr::Cast {
            input: Box::new(e),
            dtype: "float64".into(),
            try_cast: false,
        };
        let exprs = [
            bin(BinaryOp::Add, col("a"), col("b")),
            bin(
                BinaryOp::Mul,
                bin(BinaryOp::Sub, col("a"), col("b")),
                col("c"),
            ),
            bin(BinaryOp::Gt, col("a"), col("b")),
            bin(BinaryOp::Lt, col("c"), lit_f(0.0)),
            bin(
                BinaryOp::Le,
                bin(BinaryOp::Mul, col("a"), lit_f(1.5)),
                col("c"),
            ),
            Expr::Not {
                input: Box::new(bin(BinaryOp::Gt, col("a"), col("b"))),
            },
            bin(BinaryOp::Add, cast_f(col("a")), col("c")),
        ];
        // (lanes, unroll) — 2/4/8 lanes and 1/2/4 unroll, all parity-checked.
        let combos = [(2, 1), (2, 2), (2, 4), (4, 1), (4, 2), (8, 1)];
        for &(lanes, unroll) in &combos {
            let over = SimdOverride {
                lanes,
                unroll,
                force_scalar: false,
            };
            // Sizes that straddle every step boundary (empty, sub-step, exact, tail).
            for &n in &[0usize, 1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 33, 64, 129] {
                let batch = make_batch(n, 0x5114D ^ ((lanes * 100 + unroll) as u64) ^ n as u64);
                for e in &exprs {
                    let jit = compile_expr_with(e, &batch, over)
                        .expect("compiles")
                        .eval(&batch)
                        .expect("jit eval");
                    let oracle = e.eval(&batch).expect("interp eval");
                    assert_eq!(
                        jit.data_type(),
                        oracle.data_type(),
                        "dtype mismatch lanes={lanes} unroll={unroll} n={n} for {e:?}"
                    );
                    assert_eq!(
                        &jit, &oracle,
                        "value mismatch lanes={lanes} unroll={unroll} n={n} for {e:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn simd_force_scalar_still_matches_oracle() {
        use bc_arrow::SimdOverride;
        // force_scalar collapses to the scalar JIT; results must still match.
        let over = SimdOverride {
            lanes: 0,
            unroll: 0,
            force_scalar: true,
        };
        let exprs = [
            bin(BinaryOp::Gt, col("a"), col("b")),
            bin(BinaryOp::Add, col("a"), col("b")),
            bin(BinaryOp::Lt, col("c"), col("a")),
        ];
        for &n in &[0usize, 1, 3, 8, 129] {
            let batch = make_batch(n, 0xF0F0 ^ n as u64);
            for e in &exprs {
                let jit = compile_expr_with(e, &batch, over)
                    .expect("compiles")
                    .eval(&batch)
                    .expect("jit eval");
                let oracle = e.eval(&batch).expect("interp eval");
                assert_eq!(&jit, &oracle, "force_scalar mismatch n={n} for {e:?}");
            }
        }
    }

    /// Whether the vector path admits `op`, stated here so it can be checked.
    ///
    /// An exhaustive `match`: adding a variant to [`bc_expr::BinaryOp`] stops this compiling
    /// until someone classifies it, and the prose subset at the top of `simd.rs` is what to
    /// update beside it.
    ///
    /// That prose had already drifted. It listed `And`/`Or` and temporal comparison as
    /// *excluded* long after `simd_ty` began admitting both, and nothing in this crate could
    /// see the difference — the emitter was right, the tests passed, and only the sentence
    /// describing the tier was wrong. For a tier whose entire contract is bit-for-bit
    /// agreement with the interpreter, a misdescribed subset is how someone comes to
    /// "add" support that is already here, or reasons that a compound predicate falls back
    /// to the oracle when it does not.
    fn simd_admits(op: BinaryOp) -> bool {
        use BinaryOp::{
            AddDays, AddMonths, And, BitAnd, BitOr, BitXor, Concat, Div, Eq, FloorDiv, Ge, Gt, Le,
            Lt, Mod, Mul, Ne, Or, ShiftLeft, ShiftRight, Sub,
        };
        match op {
            // Comparisons over numeric or same-type temporal operands - the filter win.
            Eq | Ne | Lt | Le | Gt | Ge => true,
            // Integer wrap and IEEE float, both per-lane identical to the scalar path.
            BinaryOp::Add | Sub | Mul => true,
            // Float division only; the integer form is excluded with `Mod` below.
            Div => true,
            // Bitwise `band`/`bor` over two canonical masks, on a null-free batch.
            And | Or => true,
            // Scalarized `sdiv`/`srem` can trap; float `Mod` is an `fmod` libcall.
            Mod | FloorDiv => false,
            // Not numeric lanes: strings, integer bit twiddling, calendar arithmetic.
            Concat | BitAnd | BitOr | BitXor | ShiftLeft | ShiftRight | AddMonths | AddDays => {
                false
            }
        }
    }

    /// Operands that give `op` its best chance of the vector path, so a `false` below means
    /// "declined by design" rather than "asked with the wrong types".
    fn simd_operands(op: BinaryOp) -> (Expr, Expr) {
        match op {
            // Boolean ops need boolean sub-results, which only a comparison produces here.
            BinaryOp::And | BinaryOp::Or => (
                bin(BinaryOp::Lt, col("a"), lit_i(0)),
                bin(BinaryOp::Gt, col("b"), lit_i(0)),
            ),
            // Integer `/` is excluded by design, so ask with the float column instead.
            BinaryOp::Div => (col("c"), col("c")),
            _ => (col("a"), col("b")),
        }
    }

    #[test]
    fn the_documented_simd_binary_subset_is_what_simd_ty_admits() {
        const ALL: [BinaryOp; 22] = [
            BinaryOp::Eq,
            BinaryOp::Ne,
            BinaryOp::Lt,
            BinaryOp::Le,
            BinaryOp::Gt,
            BinaryOp::Ge,
            BinaryOp::Add,
            BinaryOp::Sub,
            BinaryOp::Mul,
            BinaryOp::Div,
            BinaryOp::Mod,
            BinaryOp::FloorDiv,
            BinaryOp::And,
            BinaryOp::Or,
            BinaryOp::Concat,
            BinaryOp::BitAnd,
            BinaryOp::BitOr,
            BinaryOp::BitXor,
            BinaryOp::ShiftLeft,
            BinaryOp::ShiftRight,
            BinaryOp::AddMonths,
            BinaryOp::AddDays,
        ];
        let batch = make_batch(64, 7);
        let mut admitted_count = 0;
        for op in ALL {
            let (left, right) = simd_operands(op);
            let expr = bin(op, left, right);
            let mut cols = ColumnSet::default();
            let admitted =
                analyze(&expr, &batch, &mut cols).is_ok() && simd_ty(&expr, &cols).is_some();
            admitted_count += usize::from(admitted);
            assert_eq!(
                admitted,
                simd_admits(op),
                "{op:?}: simd_ty admits it = {admitted}, but this table says {}. \
                 Update the table AND the subset list at the top of simd.rs.",
                simd_admits(op)
            );
        }
        // A positive control: if `analyze` or `simd_ty` ever started declining everything,
        // every row above would agree with a table of all-`false` and this test would pass
        // while proving nothing.
        assert_eq!(
            admitted_count, 12,
            "expected 12 admitted binary ops: 6 comparisons, 3 integer/float arithmetic, \
             float `Div`, and `And`/`Or`"
        );
    }
}
