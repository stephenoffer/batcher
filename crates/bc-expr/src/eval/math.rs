//! Numeric evaluation for `Expr::Math`/`Math2`/`Coalesce`/`Greatest`/`Least`
//! (split out of `lib.rs`).

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array, Int64Array, RecordBatch};
use arrow::buffer::BooleanBuffer;
use arrow::compute::kernels::arity::{binary, try_binary, unary};
use arrow::compute::kernels::cmp;
use arrow::compute::kernels::zip::zip;
use arrow::compute::{cast, is_not_null};
use arrow::datatypes::{DataType, Float64Type, Int64Type};
use arrow::error::ArrowError;

use crate::eval::coerce::{align_decimals_for_cmp, coerce_numeric};
use crate::{Expr, ExprError, Math2Func, MathFunc};

/// `is_nan(x)`: true where a value is IEEE NaN (a float-only notion, distinct from
/// null). Nulls propagate (null → null). NaN is impossible for non-float numerics,
/// so casting them to Float64 yields all-false, which is correct. This is a
/// first-class op rather than the `x != x` lowering, because the engine's `!=`
/// operator uses *total ordering* (where `NaN == NaN`), so `x != x` would never
/// flag a NaN. The Tier-1 JIT does not compile `IsNan` and falls back here.
pub(crate) fn eval_is_nan(array: &ArrayRef) -> Result<ArrayRef, ExprError> {
    let f = cast(array, &DataType::Float64)?;
    let a = f.as_primitive::<Float64Type>();
    // One pass over the values buffer, carrying the input's null buffer through unchanged.
    // A null slot's payload is arbitrary but its answer is masked by that same buffer, so the
    // loop stays branchless on validity — the trade `join::key_filter::mask` already makes.
    let values = BooleanBuffer::collect_bool(a.len(), |i| a.value(i).is_nan());
    Ok(Arc::new(BooleanArray::new(values, a.nulls().cloned())))
}

/// `is_inf` — true where a float value is `+inf`/`-inf`; null → null. Mirrors
/// `eval_is_nan` (cast to f64, per-element predicate, validity preserved).
pub(crate) fn eval_is_inf(array: &ArrayRef) -> Result<ArrayRef, ExprError> {
    let f = cast(array, &DataType::Float64)?;
    let a = f.as_primitive::<Float64Type>();
    // Same shape as `eval_is_nan`: values in one pass, validity carried through.
    let values = BooleanBuffer::collect_bool(a.len(), |i| a.value(i).is_infinite());
    Ok(Arc::new(BooleanArray::new(values, a.nulls().cloned())))
}

/// Two-argument math: align both sides to Float64, apply element-wise (nulls
/// propagate). `round`'s second argument is the (per-row) decimal-place count.
pub(crate) fn eval_math2(
    func: Math2Func,
    l: &ArrayRef,
    r: &ArrayRef,
) -> Result<ArrayRef, ExprError> {
    // `gcd`/`lcm` are integer functions (DuckDB returns an integer, not a double).
    // Routing an i64 through f64 (a) mistypes the public schema as `double` and
    // (b) silently loses precision above 2^53 (`gcd(2^53+1, 3)` returned 1.0 instead
    // of 3). Compute them on the true i64 bits and return Int64.
    if matches!(func, Math2Func::Gcd | Math2Func::Lcm) {
        return eval_int_math2(func, l, r);
    }
    // `round` on an integer is an integer, for the same reason: DuckDB returns BIGINT
    // for `round(bigint, n)`, and the f64 round-trip corrupts values above 2^53
    // (`round(2^53+1, 0)` came back as `2^53`). `floor`/`ceil` genuinely *do* yield
    // double in DuckDB, so only `round` needs this — the blanket promotion is right
    // for its neighbours and wrong here.
    // Every integer width, not just `Int64`: a mid-plan `CAST(x AS SMALLINT)` produced an
    // `Int16` that fell through to the float promotion below, so `round(CAST(i AS SMALLINT), 0)`
    // came back DOUBLE while `round(i, 0)` came back BIGINT — the same expression typed two
    // ways depending on an upstream cast.
    if matches!(func, Math2Func::Round | Math2Func::RoundEven) && l.data_type().is_integer() {
        return round_int(l, r, matches!(func, Math2Func::RoundEven));
    }
    let lf = cast(l, &DataType::Float64)?;
    let rf = cast(r, &DataType::Float64)?;
    let a = lf.as_primitive::<Float64Type>();
    let b = rf.as_primitive::<Float64Type>();
    // `arity::binary` walks both values buffers and unions the two null buffers once, which is
    // exactly the `!a.is_null(i) && !b.is_null(i)` this replaces — but as a buffer operation
    // rather than a per-element test, so it vectorizes with or without nulls. Same reasoning as
    // the unary path in `eval_math`, including that slots under a null are computed and masked.
    //
    // Measured, `pow` over 20M Float64 with 30 % nulls: **24.9 ms -> 20.7 ms**.
    let out: Float64Array = binary(a, b, |x, y| apply_binary(func, x, y))?;
    Ok(Arc::new(out))
}

/// One two-argument math op on scalar `f64`s (shared by both null paths).
#[inline]
fn apply_binary(func: Math2Func, x: f64, y: f64) -> f64 {
    match func {
        Math2Func::Pow => x.powf(y),
        Math2Func::Atan2 => x.atan2(y),
        Math2Func::Round | Math2Func::RoundEven => {
            let f = 10f64.powi(y as i32);
            let scaled = x * f;
            // A magnitude that overflows when scaled has no representable fractional
            // part at that scale, so it rounds to itself. Dividing the resulting
            // infinity back down returned +/-inf, which is what `round(1e308, 1)`
            // answered where DuckDB answers 1e308.
            if !f.is_finite() || !scaled.is_finite() {
                x
            } else if f == 0.0 {
                // `10^y` underflowed: every value rounds to the nearest multiple of a
                // number larger than any f64, which is zero.
                0.0
            } else if matches!(func, Math2Func::RoundEven) {
                round_ties_even(scaled) / f
            } else {
                scaled.round() / f
            }
        }
        Math2Func::Hypot => x.hypot(y),
        // One ULP toward `y`. `f64::next_after` is unstable in std; stepping the
        // two's-complement-ordered bit pattern is the standard equivalent, and it is
        // exact rather than an approximation of "a bit more".
        Math2Func::NextAfter => next_after(x, y),
        // Gcd/Lcm are handled by the integer path (`eval_int_math2`).
        Math2Func::Gcd | Math2Func::Lcm => unreachable!("integer path"),
    }
}

/// The next representable `f64` after `from` in the direction of `to`.
///
/// IEEE-754 doubles of one sign are ordered by their bit pattern, so "one ULP" is
/// literally `+1`/`-1` on those bits; the sign bit is what breaks the ordering, which is
/// why zero and a sign change are handled before the increment.
#[inline]
fn next_after(from: f64, to: f64) -> f64 {
    if from.is_nan() || to.is_nan() {
        return f64::NAN;
    }
    if from == to {
        return to; // already there (this also settles +0.0 vs -0.0)
    }
    if from == 0.0 {
        // Both zeros step to the smallest subnormal on `to`'s side.
        return f64::from_bits(1) * to.signum();
    }
    let bits = from.to_bits();
    // Stepping "up" in magnitude means away from zero, which is +1 on the bits for a
    // positive value and -1 for a negative one.
    let toward_larger = (to > from) == (from > 0.0);
    f64::from_bits(if toward_larger { bits + 1 } else { bits - 1 })
}

/// `round(x, digits)` over an Int64 column, computed on the true i64 value.
///
/// A non-negative `digits` is the identity on an integer. A negative `digits` rounds to
/// that power of ten, half away from zero (DuckDB's direction) or, for `even`, half to
/// even (DuckDB `round_even`'s values), in `i128` so the scaled intermediate cannot
/// overflow on the way.
fn round_int(l: &ArrayRef, r: &ArrayRef, even: bool) -> Result<ArrayRef, ExprError> {
    let ri = cast(r, &DataType::Int64)?;
    // `l` is cast rather than downcast: the caller admits every integer width, and
    // `as_primitive` on a narrower one panics rather than returning an error.
    let li = cast(l, &DataType::Int64)?;
    let a = li.as_primitive::<Int64Type>();
    let b = ri.as_primitive::<Int64Type>();
    // `binary` unions the two null buffers once instead of testing validity per row.
    let out: Int64Array = if even {
        binary(a, b, round_i64_even)?
    } else {
        binary(a, b, round_i64)?
    };
    Ok(Arc::new(out))
}

/// One `round_even(x, digits)` on i64: nearest multiple of `10^-digits`, ties to the even
/// multiple.
#[inline]
fn round_i64_even(x: i64, digits: i64) -> i64 {
    if digits >= 0 {
        return x;
    }
    let f = 10i128.pow((-digits).min(19) as u32);
    let v = i128::from(x);
    // Floored quotient and a remainder in [0, f), so the tie test is one comparison
    // whatever the sign.
    let q = v.div_euclid(f);
    let rem = v.rem_euclid(f);
    let twice = 2 * rem;
    let up = twice > f || (twice == f && q.rem_euclid(2) == 1);
    ((if up { q + 1 } else { q }) * f) as i64
}

/// One `round(x, digits)` on i64, half away from zero.
#[inline]
fn round_i64(x: i64, digits: i64) -> i64 {
    if digits >= 0 {
        return x; // an integer is already rounded to any non-negative place
    }
    // 10^19 already exceeds i64::MAX, so every wider step rounds to 0; clamp the
    // exponent rather than overflow the i128 power itself.
    let f = 10i128.pow((-digits).min(19) as u32);
    let v = i128::from(x);
    let half = f / 2;
    // Rust's `/` truncates toward zero, so biasing by ±half gives half-away-from-zero.
    let q = if v >= 0 {
        (v + half) / f
    } else {
        (v - half) / f
    };
    (q * f) as i64
}

/// Integer two-argument math (`gcd`/`lcm`): cast both sides to Int64 and apply on the
/// true i64 values, returning Int64. `lcm` errors on i64 overflow (matching DuckDB's
/// "lcm value is out of range") rather than wrapping or losing precision through f64.
fn eval_int_math2(func: Math2Func, l: &ArrayRef, r: &ArrayRef) -> Result<ArrayRef, ExprError> {
    let li = cast(l, &DataType::Int64)?;
    let ri = cast(r, &DataType::Int64)?;
    let a = li.as_primitive::<Int64Type>();
    let b = ri.as_primitive::<Int64Type>();
    let out: Int64Array = match func {
        // `gcd` cannot fail, so it takes the infallible `binary` beside `lcm`'s `try_binary`.
        Math2Func::Gcd => binary(a, b, gcd_i64)?,
        Math2Func::Lcm => {
            // `try_binary` propagates nulls and short-circuits on the first overflow.
            let out: Int64Array = try_binary(a, b, lcm_i64)?;
            return Ok(Arc::new(out));
        }
        _ => unreachable!("only gcd/lcm reach here"),
    };
    Ok(Arc::new(out))
}

/// Least common multiple of two i64s, erroring on overflow (never wrapping). `lcm(0, n)`
/// is 0. Computes `|a / gcd * b|` and checks the multiply, so a coprime pair whose product
/// exceeds i64 raises rather than returning a wrapped (wrong) value.
fn lcm_i64(a: i64, b: i64) -> Result<i64, ArrowError> {
    let g = gcd_i64(a, b);
    if g == 0 {
        return Ok(0);
    }
    // `a / g` is exact (g divides a); the remaining multiply is the only overflow risk.
    (a / g)
        .checked_mul(b)
        .and_then(i64::checked_abs)
        .ok_or_else(|| ArrowError::ComputeError("lcm value is out of range".into()))
}

/// `GREATEST`/`LEAST`: fold the inputs element-wise, ignoring nulls (a null
/// argument never wins; the result is null only where every argument is null).
pub(crate) fn eval_extreme(
    inputs: &[Expr],
    batch: &RecordBatch,
    greatest: bool,
) -> Result<ArrayRef, ExprError> {
    if inputs.is_empty() {
        return Err(ExprError::MissingArgument {
            func: if greatest { "greatest" } else { "least" }.into(),
            arg: "inputs",
        });
    }
    let mut acc = inputs[0].eval(batch)?;
    for next in &inputs[1..] {
        let b = next.eval(batch)?;
        // Promote mixed numeric operands to a common type (e.g. greatest(int, float) →
        // float) before comparing, so a valid int×float call returns a value instead of
        // erroring `Int64 >= Float64`. Matches DuckDB and the sibling `coalesce`.
        let (acc_c, b) = coerce_numeric(&acc, &b)?;
        // Then align two decimals, which `coerce_numeric` deliberately leaves alone: it
        // runs ahead of *arithmetic* too, where pre-widening the operands compounds with
        // the operator's own scale rule and moves the result type. `greatest`/`least` are
        // the comparison case, and the comparison kernels below demand identical decimal
        // precision AND scale — `greatest(decimal(10,2), decimal(12,4))` otherwise raised
        // `Invalid comparison operation`. `binary.rs` does the same thing for `=`/`<`/...
        let (acc_c, b) = align_decimals_for_cmp(&acc_c, &b)?;
        // Rank on the engine's float identity, not arrow's raw-bit total order: a
        // *negative* NaN must rank greatest (not below -inf) and `-0.0`/`0.0` must
        // compare equal, so `greatest`/`least` agree with `MIN`/`MAX`, `GROUP BY`,
        // and scalar `=`. Compare canonicalized keys but select the *original*
        // values, so a `-0.0`/`-NaN` in is the same value out.
        let acc_k = bc_arrow::canon_float_array(&acc_c);
        let b_k = bc_arrow::canon_float_array(&b);
        let cmp = if greatest {
            cmp::gt_eq(&acc_k, &b_k)?
        } else {
            cmp::lt_eq(&acc_k, &b_k)?
        };
        // Where both are non-null, pick the winner; null elsewhere. Then coalesce
        // with each side so a lone non-null still survives.
        let both = zip(&cmp, &acc_c.as_ref(), &b.as_ref())?;
        acc = coalesce_arrays(&[both, acc_c, b])?;
    }
    Ok(acc)
}

/// First non-null per row across the given arrays (array-level COALESCE).
fn coalesce_arrays(arrs: &[ArrayRef]) -> Result<ArrayRef, ExprError> {
    let mut acc = arrs[arrs.len() - 1].clone();
    for a in arrs[..arrs.len() - 1].iter().rev() {
        let mask = is_not_null(a)?;
        acc = zip(&mask, &a.as_ref(), &acc.as_ref())?;
    }
    Ok(acc)
}

/// Unary math. `abs` and `round` keep the input numeric type (both are integer-valued
/// on an integer, and DuckDB returns BIGINT for both); `floor`/`ceil`/`sqrt` yield
/// Float64, promoting integer inputs, as DuckDB does.
pub(crate) fn eval_math(func: MathFunc, arr: &ArrayRef) -> Result<ArrayRef, ExprError> {
    use MathFunc::{Abs, BitCount, Factorial, Round, Sign, Trunc};
    // `bit_count`/`factorial` are integer functions: their result is defined by the
    // two's-complement i64 bits, not an f64 approximation. Routing them through f64
    // (a) mistyped the schema as `double` and (b) gave wrong answers above 2^53 —
    // `bit_count(2^53+1)` returned 1.0 instead of 2. Compute on the true i64 value.
    if matches!(func, BitCount | Factorial) {
        return eval_int_math(func, arr);
    }
    match (func, arr.data_type()) {
        (Abs, DataType::Int64) => {
            let a = arr.as_primitive::<Int64Type>();
            // `i64::MIN.abs()` overflows (no positive i64 exists for it): `v.abs()` panicked
            // in debug and returned i64::MIN — a *negative* "absolute value" — in release.
            // `saturating_abs` maps i64::MIN → i64::MAX: no panic, always non-negative, and
            // the JIT emits the same saturation so the two tiers stay bit-for-bit identical.
            let out: Int64Array = unary(a, |v: i64| v.saturating_abs());
            Ok(Arc::new(out))
        }
        // `round` of an integer is that integer. Promoting to f64 first both mistyped
        // the schema as `double` (DuckDB returns BIGINT) and silently corrupted values
        // above 2^53 — `round(2^53+1)` came back as `2^53`. `floor`/`ceil`/`sqrt` really
        // do yield double in DuckDB, so the promotion below stays right for them.
        (Round, DataType::Int64) => Ok(Arc::clone(arr)),
        // `trunc` of an integer is that integer, and the f64 promotion below did to it exactly
        // what it did to `round`: mistyped the schema as `double` (DuckDB returns BIGINT) and
        // **silently returned the wrong number above 2^53** — `trunc(2^53+1)` came back as
        // 2^53, and `trunc(2^62+7)` as 4.611686018427388e18. `round` was fixed for this and
        // `trunc` was not, which is the whole reason it survived: nothing compares the two.
        // The Cranelift tier preserves the integer here too (see `analyze.rs`/`emit.rs`), so
        // the tiers stay bit-for-bit identical.
        (Trunc, DataType::Int64) => Ok(Arc::clone(arr)),
        // `sign` of an integer is an integer in {-1, 0, 1}. The f64 path returned the right
        // *values* — they are exact in a double — but typed the column `double`, where DuckDB
        // returns an integer and this engine's own `abs`/`round` preserve. A wrong column type
        // is invisible to `assert_same`, which is int/float tolerant by design, so no
        // differential test could have caught it. `Sign` is deliberately not JIT-compiled
        // (`analyze.rs` keeps it on the interpreter), so there is no compiled tier to match.
        // A decimal stays a decimal: `round(DECIMAL(p,s))` is `DECIMAL(p,0)`, exact, as in
        // DuckDB. The other functions in this family still take the promotion below.
        (Round, DataType::Decimal128(..)) => round_decimal(arr, 0, false),
        (Sign, DataType::Int64) => {
            let a = arr.as_primitive::<Int64Type>();
            let out: Int64Array = unary(a, i64::signum);
            Ok(Arc::new(out))
        }
        (_, DataType::Int64 | DataType::Decimal128(..) | DataType::Decimal256(..)) => {
            // Promote to Float64 and apply the float function.
            //
            // **Decimal is here deliberately, and it is a trade.** Arithmetic, comparison,
            // aggregation and negation all keep a `Decimal` exact — only this family
            // promotes. Before, every one of them *rejected* a decimal column outright
            // ("Abs expected a numeric argument, got Decimal128(10, 2)"), so a Parquet
            // money column could be summed and compared but not rounded, floored, or
            // passed to `abs`. Refusing was not preserving precision; it was refusing to
            // answer.
            //
            // The result is DOUBLE. For `sqrt`/`ln`/the trig family that is also what
            // DuckDB returns. For `abs`/`floor`/`ceil`/`sign` DuckDB keeps DECIMAL, so
            // those diverge in *result type* — the divergence the census already pinned
            // for `ceil`/`floor`, now covering the family — and lose exactness above 2^53.
            // `round` on a `Decimal128` has its scale-aware kernel (`round_decimal`, the arm
            // above); a `Decimal256` still takes this promotion.
            let f = cast(arr, &DataType::Float64)?;
            eval_math(func, &f)
        }
        (_, DataType::Float64) => {
            let a = arr.as_primitive::<Float64Type>();
            // `arity::unary` maps the raw values buffer and *reuses* the input's null buffer,
            // so the op auto-vectorizes whether or not the column has nulls. The path this
            // replaces branched: a null-free column mapped the slice, but a nullable one went
            // through `iter().map(|o| o.map(..))`, rebuilding the validity bitmap one bit at a
            // time — the per-element `Option` is what stopped it vectorizing.
            //
            // Slots under a null are computed too, and that is safe here: their payload is
            // arbitrary but the result is masked away by the very null buffer being reused, and
            // no op in `apply_unary` traps (`sqrt`/`ln` of a negative are NaN, not a fault).
            //
            // Measured, `sqrt` over 20M Float64: **15.6 ms -> 13.3 ms with 30 % nulls**, and
            // 13.7 ms -> 13.0 ms with none — so the nullable path gains and the dense path does
            // not lose, which is what retires the branch.
            //
            // The cheap rounding family gets its own monomorphized loop. Through `apply_unary`
            // every element dispatched on `func` -- a jump table the compiler does not hoist --
            // so `floor`, a single packed instruction, ran one element at a time: 17% of
            // `SUM(CAST(FLOOR(l_extendedprice) AS BIGINT))`. Each arm is the very method
            // `apply_unary` calls, so the values are identical.
            let out: Float64Array = match func {
                MathFunc::Floor => unary(a, f64::floor),
                MathFunc::Ceil => unary(a, f64::ceil),
                MathFunc::Trunc => unary(a, f64::trunc),
                MathFunc::Abs => unary(a, f64::abs),
                MathFunc::Round => unary(a, f64::round),
                MathFunc::Sqrt => unary(a, f64::sqrt),
                _ => unary(a, |v| apply_unary(func, v)),
            };
            Ok(Arc::new(out))
        }
        // An all-null column types as `Null`, which is a real type rather than an error: it
        // is what `SELECT NULL AS x`, an all-`None` column, and a left join that matched
        // nothing all produce. Arithmetic, `cast` and `coalesce` already answer null for it,
        // and the aggregate, string and list families were each taught to; this one still
        // rejected the column and failed the query. Promoting to an all-null `Float64` is the
        // same move the `Int64`/`Decimal` arms above make, and every function's own null
        // handling takes it from there — which is what DuckDB returns for all of them.
        (_, DataType::Null) => {
            let f = cast(arr, &DataType::Float64)?;
            eval_math(func, &f)
        }
        // Every other integer width. The FFI boundary normalizes Int8/16/32 to Int64 on the
        // way *in*, which is why only `Int64` was handled — but a mid-plan `CAST(x AS
        // SMALLINT)` mints an `Int16` the boundary never sees, and the arm below then
        // rejected it. `floor(CAST(i AS SMALLINT))` failed the whole query with "Floor
        // expected a numeric argument, got Int16", and so did every other function in this
        // family after any narrowing cast. Promoting to the engine's canonical integer width
        // and recursing reuses the `Int64` arms above verbatim, `abs`'s saturation included.
        (
            _,
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32,
        ) => {
            let i = cast(arr, &DataType::Int64)?;
            eval_math(func, &i)
        }
        // `UInt64` holds values no `Int64` does, so it cannot take the promotion above.
        // `abs`/`round` of an unsigned integer is that integer, exactly — returning it
        // untouched keeps the values above `i64::MAX` that a float promotion would round.
        // `trunc` joins these for the same reason: an unsigned integer truncates to itself.
        // `sign` does not — it has to compute 0-or-1 — and falls through to the float path,
        // which is exact for an unsigned magnitude a `u64` can hold.
        (Abs | Round | Trunc, DataType::UInt64) => Ok(Arc::clone(arr)),
        // The narrow floats, and `UInt64` for the genuinely float-valued functions.
        (_, DataType::Float16 | DataType::Float32 | DataType::UInt64) => {
            let f = cast(arr, &DataType::Float64)?;
            eval_math(func, &f)
        }
        (_, other) => Err(ExprError::ExpectedType {
            func: format!("{func:?}"),
            want: "a numeric argument",
            got: other.to_string(),
        }),
    }
}

/// One unary math op on a scalar `f64` (shared by both null paths of `eval_math`).
#[inline]
fn apply_unary(func: MathFunc, v: f64) -> f64 {
    use MathFunc::{
        Abs, Acos, Acosh, Asin, Asinh, Atan, Atanh, BitCount, Cbrt, Ceil, Cos, Cosh, Cot, Csc,
        Degrees, Even, Exp, Factorial, Floor, Gamma, Lgamma, Ln, Log10, Log2, Radians, Rint, Round,
        Sec, Sign, Sin, Sinh, Sqrt, Tan, Tanh, Trunc,
    };
    match func {
        Abs => v.abs(),
        Round => v.round(),
        Floor => v.floor(),
        Ceil => v.ceil(),
        Sqrt => v.sqrt(),
        Ln => v.ln(),
        Log10 => v.log10(),
        Log2 => v.log2(),
        Exp => v.exp(),
        Sin => v.sin(),
        Cos => v.cos(),
        Tan => v.tan(),
        Sign => {
            if v > 0.0 {
                1.0
            } else if v < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        Trunc => v.trunc(),
        Cbrt => v.cbrt(),
        Asin => v.asin(),
        Acos => v.acos(),
        Atan => v.atan(),
        Sinh => v.sinh(),
        Cosh => v.cosh(),
        Tanh => v.tanh(),
        // `libm`'s FDLIBM routines, not std's: std computes `acosh` as
        // `ln(x + sqrt(x - 1) * sqrt(x + 1))` and `asinh` through `|x| + |x| / (...)`, and
        // both sums overflow to `inf` once `|x|` passes `f64::MAX / 2`, where DuckDB returns
        // ~710.48. FDLIBM switches to `ln(|x|) + ln(2)` above 2^26, so it holds to the top
        // of the range. `atanh` has no such sum (its domain is `|x| < 1`), so std's is kept.
        Asinh => libm::asinh(v),
        Acosh => libm::acosh(v),
        Atanh => v.atanh(),
        Degrees => v.to_degrees(),
        Radians => v.to_radians(),
        Cot => 1.0 / v.tan(),
        Sec => 1.0 / v.cos(),
        Csc => 1.0 / v.sin(),
        // IEEE-754 `roundTiesToEven`, the rounding mode the hardware already uses for
        // arithmetic. `v.round()` is ties-away-from-zero, which is what `round` means
        // here and in DuckDB — the two are deliberately different functions.
        Rint => round_ties_even(v),
        // Round *outward* to an even integer: halve, round the magnitude up, double.
        // Halving and doubling are exact in binary floating point, so this introduces
        // no rounding of its own.
        Even => (v / 2.0).abs().ceil() * 2.0 * if v < 0.0 { -1.0 } else { 1.0 },
        // `libm` is the pure-Rust port of the same FDLIBM routines DuckDB reaches
        // through its libc, so these agree with it to the last bit rather than to a
        // series expansion's tolerance. `f64::gamma` is still unstable in std.
        Gamma => libm::tgamma(v),
        Lgamma => libm::lgamma(v),
        // Integer-only functions are handled by `eval_int_math`.
        Factorial | BitCount => unreachable!("integer path"),
    }
}

/// IEEE-754 `roundTiesToEven` for `f64` (`f64::round_ties_even` is stable only from
/// Rust 1.77; the workspace pins 1.85, but spelling it out keeps the tie rule visible
/// next to `round`'s opposite one).
#[inline]
fn round_ties_even(v: f64) -> f64 {
    let r = v.round();
    // `round` broke the tie away from zero. A tie is exactly a half, so detect it and
    // step back one when that landed on an odd integer.
    // Stepping back keeps the input's sign, so `-0.5` lands on `-0.0` as IEEE (and DuckDB's
    // `round_even`/`rint`) do; `r - signum` alone produced `+0.0` there.
    if (v - v.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        (r - v.signum()).copysign(v)
    } else {
        r
    }
}

/// Integer unary math (`bit_count`/`factorial`): cast the input to Int64 and compute on
/// the true i64 value, returning Int64.
///
/// `bit_count` is the population count of the two's-complement bits. `factorial` is
/// computed with a *checked* product that errors on i64 overflow (`21!` and above): this
/// both fixes a hang — the previous f64 path looped `1..=n` for a huge `n` — and refuses
/// to silently return a wrong (wrapped or rounded-double) value. `factorial(n)` for
/// `n > 20` therefore raises rather than overflowing i64. (DuckDB widens to HUGEINT and so
/// spans `n ≤ 33`; the engine has no 128-bit output type, so the exact-or-error contract
/// stops one step earlier — a documented, safe difference.)
fn eval_int_math(func: MathFunc, arr: &ArrayRef) -> Result<ArrayRef, ExprError> {
    use MathFunc::{BitCount, Factorial};
    let i = cast(arr, &DataType::Int64)?;
    let a = i.as_primitive::<Int64Type>();
    let out: Int64Array = match func {
        BitCount => {
            if a.null_count() == 0 {
                a.values()
                    .iter()
                    .map(|&v| Some(i64::from(v.count_ones())))
                    .collect()
            } else {
                a.iter()
                    .map(|o| o.map(|v| i64::from(v.count_ones())))
                    .collect()
            }
        }
        Factorial => a
            .iter()
            .map(|o| o.map(factorial_i64).transpose())
            .collect::<Result<Int64Array, ExprError>>()?,
        _ => unreachable!("only bit_count/factorial reach here"),
    };
    Ok(Arc::new(out))
}

/// `n!` in i64. `0! = 1`; a negative `n` errors (matching DuckDB, which raises "factorial
/// of a negative number"); overflow past `20!` raises instead of wrapping or hanging.
fn factorial_i64(n: i64) -> Result<i64, ExprError> {
    if n < 0 {
        return Err(ExprError::Arrow(ArrowError::ComputeError(
            "factorial of a negative number".into(),
        )));
    }
    let mut acc: i64 = 1;
    let mut k: i64 = 2;
    while k <= n {
        acc = acc.checked_mul(k).ok_or_else(|| {
            ExprError::Arrow(ArrowError::ComputeError(format!(
                "factorial({n}) is out of range for a 64-bit integer"
            )))
        })?;
        k += 1;
    }
    Ok(acc)
}

/// `round(x, digits)` on a `Decimal128` column when `digits` is a plan-time literal: exact,
/// and the result stays a decimal.
///
/// Returns `None` when the shape is not that (another function, a non-decimal operand, or a
/// per-row `digits` column), and the caller takes the Float64 path. The literal requirement is
/// what makes the result type static: a decimal's scale is part of its type, so it cannot
/// depend on a value that varies by row or is absent from an empty batch.
pub(crate) fn round_decimal_lit(
    func: Math2Func,
    l: &ArrayRef,
    right: &Expr,
) -> Option<Result<ArrayRef, ExprError>> {
    let even = match func {
        Math2Func::Round => false,
        Math2Func::RoundEven => true,
        _ => return None,
    };
    let Expr::Lit {
        value: crate::Literal::Int(digits),
    } = right
    else {
        return None;
    };
    matches!(l.data_type(), DataType::Decimal128(..)).then(|| round_decimal(l, *digits, even))
}

/// Round a `Decimal128(p, s)` array to `digits` places on its exact i128 mantissa.
///
/// The result type is DuckDB's: `Decimal128(p, min(s, max(digits, 0)))`. Before this the
/// column went through f64, which mistyped it `double` and broke ties on the binary
/// approximation rather than the decimal value: `round_even(2.345, 2)` answered 2.35, because
/// 2.345 is stored as 2.34500000000000019984 in a double. The exact answer is 2.34.
///
/// `even` selects half-to-even; otherwise ties go away from zero. A result that no longer
/// fits the precision (`round(999::DECIMAL(3,0), -1)` = 1000) raises rather than storing a
/// value the column's type cannot hold.
fn round_decimal(l: &ArrayRef, digits: i64, even: bool) -> Result<ArrayRef, ExprError> {
    let DataType::Decimal128(precision, scale) = *l.data_type() else {
        unreachable!("round_decimal is only reached for Decimal128");
    };
    let scale_i = i64::from(scale);
    if digits >= scale_i {
        return Ok(Arc::clone(l)); // already at (or below) the requested places
    }
    let new_scale = digits.clamp(0, scale_i) as i8;
    // Digits dropped below the kept place; past 38 every Decimal128 value rounds to zero.
    let drop = scale_i - digits;
    let a = l.as_primitive::<arrow::datatypes::Decimal128Type>();
    let out: arrow::array::Decimal128Array = if drop > 38 {
        unary(a, |_| 0i128)
    } else {
        let f = 10i128.pow(drop as u32);
        // A negative `digits` lands on scale 0 holding a multiple of `10^-digits`.
        let back = if digits < 0 {
            10i128.pow((-digits).min(38) as u32)
        } else {
            1
        };
        let bound = 10i128
            .checked_pow(u32::from(precision))
            .unwrap_or(i128::MAX);
        a.try_unary(|v| {
            let q = round_div_i128(v, f, even) * back;
            if q.unsigned_abs() >= bound.unsigned_abs() {
                Err(ArrowError::ComputeError(format!(
                    "round({digits}) of a DECIMAL({precision},{scale}) value overflows \
                     DECIMAL({precision},{new_scale}); cast to a wider decimal first"
                )))
            } else {
                Ok(q)
            }
        })?
    };
    Ok(Arc::new(
        out.with_precision_and_scale(precision, new_scale)?,
    ))
}

/// `v / f` rounded to the nearest integer, ties away from zero or (`even`) to even.
///
/// Floored quotient and a remainder in `[0, f)`, so the tie test is one comparison whatever
/// the sign -- the same shape as `round_i64_even`. `f <= 10^38` and `|v| < 10^38`, so `2 * rem`
/// cannot overflow i128.
#[inline]
fn round_div_i128(v: i128, f: i128, even: bool) -> i128 {
    let q = v.div_euclid(f);
    let twice = 2 * v.rem_euclid(f);
    let up = match twice.cmp(&f) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        // A tie: away from zero rounds a negative value toward the floor (q is already
        // the floor) and a non-negative one up.
        std::cmp::Ordering::Equal => {
            if even {
                q.rem_euclid(2) == 1
            } else {
                v >= 0
            }
        }
    };
    if up {
        q + 1
    } else {
        q
    }
}

/// Greatest common divisor of two integers (Euclid; non-negative result).
fn gcd_i64(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.unsigned_abs(), b.unsigned_abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a as i64
}

#[cfg(test)]
mod int_math_tests {
    use super::*;

    fn i64arr(v: Vec<Option<i64>>) -> ArrayRef {
        Arc::new(Int64Array::from(v))
    }

    fn as_i64(a: &ArrayRef) -> Vec<Option<i64>> {
        let a = a.as_primitive::<Int64Type>();
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i)))
            .collect()
    }

    /// The rounding family's own loops answer exactly what `apply_unary` does, bit for bit,
    /// across the values each one treats specially: ties, both zeros, NaN, the infinities.
    #[test]
    fn the_monomorphized_float_arms_equal_apply_unary() {
        let vals = vec![
            Some(0.5),
            Some(-0.5),
            Some(1.5),
            Some(-2.5),
            Some(-0.0),
            Some(0.0),
            Some(f64::NAN),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(1e300),
            Some(-7.25),
            None,
        ];
        let arr: ArrayRef = Arc::new(Float64Array::from(vals.clone()));
        use MathFunc::{Abs, Ceil, Floor, Round, Sqrt, Trunc};
        for func in [Floor, Ceil, Trunc, Abs, Round, Sqrt] {
            let got = eval_math(func, &arr).unwrap();
            let got = got.as_primitive::<Float64Type>();
            for (i, v) in vals.iter().enumerate() {
                match v {
                    None => assert!(got.is_null(i)),
                    Some(v) => assert_eq!(
                        got.value(i).to_bits(),
                        apply_unary(func, *v).to_bits(),
                        "{func:?}({v})"
                    ),
                }
            }
        }
    }

    /// `asinh`/`acosh` stay finite to the top of the `f64` range. std's routines overflowed
    /// their intermediate sum to `inf` above `f64::MAX / 2`, where `ln(x) + ln(2)` (DuckDB
    /// answers 710.4758600739439 at `f64::MAX`) is the value.
    #[test]
    fn inverse_hyperbolics_do_not_overflow_at_the_top_of_the_range() {
        use MathFunc::{Acosh, Asinh};
        for x in [9.0e307, f64::MAX] {
            let want = x.ln() + std::f64::consts::LN_2;
            for (func, arg, sign) in [(Asinh, x, 1.0), (Asinh, -x, -1.0), (Acosh, x, 1.0)] {
                let got = apply_unary(func, arg);
                assert!(
                    (got - sign * want).abs() <= 1e-12 * want,
                    "{func:?}({arg:e}) = {got}, want {}",
                    sign * want
                );
            }
        }
        // The ends that were already right stay right.
        assert_eq!(apply_unary(Asinh, f64::NEG_INFINITY), f64::NEG_INFINITY);
        assert_eq!(apply_unary(Acosh, f64::INFINITY), f64::INFINITY);
        assert_eq!(apply_unary(Acosh, 1.0), 0.0);
        assert!(apply_unary(Acosh, 0.5).is_nan());
        assert!(apply_unary(Acosh, -f64::MAX).is_nan());
    }

    /// `gcd`/`bit_count` stay Int64 and are exact above 2^53 — the old f64 route both
    /// mistyped the schema and gave wrong answers (`gcd(2^53+1, 3)` → 1.0 not 3).
    #[test]
    fn gcd_bit_count_are_exact_int64_above_2_pow_53() {
        let two53p1 = (1i64 << 53) + 1; // 9_007_199_254_740_993, not f64-representable
        let g = eval_math2(
            Math2Func::Gcd,
            &i64arr(vec![Some(two53p1)]),
            &i64arr(vec![Some(3)]),
        )
        .unwrap();
        assert_eq!(g.data_type(), &DataType::Int64);
        assert_eq!(as_i64(&g), vec![Some(3)]);

        let bc = eval_math(MathFunc::BitCount, &i64arr(vec![Some(two53p1)])).unwrap();
        assert_eq!(bc.data_type(), &DataType::Int64);
        assert_eq!(as_i64(&bc), vec![Some(2)]); // bit 53 and bit 0 set
    }

    /// `round` stays Int64 on an integer input and is exact above 2^53.
    ///
    /// Regression: unary and two-arg `round` both promoted integers to Float64 with the
    /// `floor`/`ceil`/`sqrt` blanket rule. But DuckDB returns BIGINT for `round(bigint)`,
    /// and the f64 round-trip silently corrupts: `round(2^53+1)` came back as `2^53`, and
    /// `round(i64::MAX, 0)` as `9.223372036854776e18`.
    #[test]
    fn round_is_exact_int64_above_2_pow_53() {
        let two53p1 = (1i64 << 53) + 1; // not representable as f64
        let vals = i64arr(vec![Some(two53p1), Some(i64::MAX), Some(-7)]);

        // Unary `round(x)`: the identity on an integer.
        let r = eval_math(MathFunc::Round, &vals).unwrap();
        assert_eq!(r.data_type(), &DataType::Int64);
        assert_eq!(as_i64(&r), vec![Some(two53p1), Some(i64::MAX), Some(-7)]);

        // Two-arg with non-negative digits: also the identity.
        for digits in [0i64, 2] {
            let r = eval_math2(Math2Func::Round, &vals, &i64arr(vec![Some(digits); 3])).unwrap();
            assert_eq!(r.data_type(), &DataType::Int64);
            assert_eq!(as_i64(&r), vec![Some(two53p1), Some(i64::MAX), Some(-7)]);
        }
    }

    /// `trunc` stays Int64 on an integer input and is exact above 2^53.
    ///
    /// The identical regression to `round` above, in the function immediately beside it, and
    /// it outlived the `round` fix because nothing compares the two. Truncating an integer
    /// yields that integer, but `trunc` sat in the `floor`/`ceil`/`sqrt` blanket rule and went
    /// through f64: `trunc(2^53+1)` returned 2^53 and `trunc(2^62+7)` returned
    /// 4.611686018427388e18 — wrong numbers, silently, with the column typed `double` where
    /// DuckDB returns BIGINT.
    ///
    /// `floor`/`ceil` are checked alongside as the negative control: they genuinely do yield
    /// f64 here and in DuckDB, so a fix that swept them up would be wrong.
    #[test]
    fn trunc_is_exact_int64_above_2_pow_53() {
        let two53p1 = (1i64 << 53) + 1;
        let two62p7 = (1i64 << 62) + 7;
        let vals = i64arr(vec![
            Some(two53p1),
            Some(two62p7),
            Some(-two53p1),
            Some(-7),
            None,
        ]);

        let r = eval_math(MathFunc::Trunc, &vals).unwrap();
        assert_eq!(
            r.data_type(),
            &DataType::Int64,
            "trunc(int) must stay Int64"
        );
        assert_eq!(
            as_i64(&r),
            vec![Some(two53p1), Some(two62p7), Some(-two53p1), Some(-7), None]
        );

        // Negative control: floor/ceil really are f64 on an integer, in DuckDB too.
        for f in [MathFunc::Floor, MathFunc::Ceil] {
            let r = eval_math(f, &vals).unwrap();
            assert_eq!(r.data_type(), &DataType::Float64, "{f:?} must stay Float64");
        }
    }

    /// The same claim through the **whole expression path** rather than the kernel alone.
    ///
    /// `trunc_is_exact_int64_above_2_pow_53` calls `eval_math` directly. That is the kernel,
    /// not the path a query takes: a query builds an `Expr::Math` and calls `Expr::eval`,
    /// which is where a promotion inserted anywhere between the two would show up. Asserting
    /// the kernel alone is how a fix passes its own test and changes nothing observable.
    #[test]
    fn trunc_through_expr_eval_keeps_int64() {
        use crate::Expr;
        use arrow::record_batch::RecordBatch;
        let two53p1 = (1i64 << 53) + 1;
        let col: ArrayRef = Arc::new(Int64Array::from(vec![Some(two53p1), Some(-7)]));
        let batch = RecordBatch::try_from_iter(vec![("x", col)]).unwrap();
        let e = Expr::Math {
            func: MathFunc::Trunc,
            input: Box::new(Expr::Col { name: "x".into() }),
        };
        let out = e.eval(&batch).unwrap();
        assert_eq!(
            out.data_type(),
            &DataType::Int64,
            "Expr::eval promoted trunc to f64"
        );
        assert_eq!(as_i64(&out), vec![Some(two53p1), Some(-7)]);
    }

    /// `sign` of an integer is an integer, and its column says so.
    ///
    /// The values were always right — -1, 0 and 1 are exact in an f64 — so this was a *type*
    /// defect only, which is exactly why no differential test could see it: `assert_same` is
    /// int/float tolerant by design. The column came back `double` where DuckDB returns an
    /// integer type and this engine's own `abs`/`round` preserve.
    #[test]
    fn sign_of_an_integer_is_an_integer() {
        let vals = i64arr(vec![
            Some(i64::MIN),
            Some(-7),
            Some(0),
            Some(9),
            Some(i64::MAX),
            None,
        ]);
        let r = eval_math(MathFunc::Sign, &vals).unwrap();
        assert_eq!(r.data_type(), &DataType::Int64, "sign(int) must be Int64");
        assert_eq!(
            as_i64(&r),
            vec![Some(-1), Some(-1), Some(0), Some(1), Some(1), None]
        );

        // A float input keeps the float path, where sign is still exact.
        let f: ArrayRef = Arc::new(Float64Array::from(vec![Some(-2.5), Some(0.0), Some(3.5)]));
        let r = eval_math(MathFunc::Sign, &f).unwrap();
        assert_eq!(r.data_type(), &DataType::Float64);
    }

    /// A negative `digits` rounds an integer to that power of ten, half away from zero,
    /// without ever forming an overflowing intermediate.
    #[test]
    fn round_int_negative_digits() {
        let vals = i64arr(vec![
            Some(12345),
            Some(-12345),
            Some(-7),
            Some((1i64 << 53) + 1),
            None,
        ]);
        let r = eval_math2(Math2Func::Round, &vals, &i64arr(vec![Some(-2); 5])).unwrap();
        assert_eq!(r.data_type(), &DataType::Int64);
        assert_eq!(
            as_i64(&r),
            vec![
                Some(12300),
                Some(-12300),
                Some(0),
                Some(9_007_199_254_741_000),
                None
            ]
        );
        // An exponent past i64's range collapses to 0 rather than overflowing the scale.
        let wide = eval_math2(
            Math2Func::Round,
            &i64arr(vec![Some(12345)]),
            &i64arr(vec![Some(-40)]),
        )
        .unwrap();
        assert_eq!(as_i64(&wide), vec![Some(0)]);
    }

    /// `round_even` breaks ties to the even neighbour on both paths and keeps `round`'s
    /// guards: DuckDB 1.5.5 `round_even(2.5, 0)` 2.0, `(-2.5, 0)` -2.0, `(0.25, 1)` 0.2,
    /// `(1.25, 1)` 1.2, `(2.675, 2)` 2.68, `(1e308, 1)` 1e308; integers `(-25, -1)` -20,
    /// `(15, -1)` 20, `(-15, -1)` -20.
    #[test]
    fn round_even_ties_to_even_on_both_paths() {
        let f: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(2.5),
            Some(-2.5),
            Some(3.5),
            Some(0.25),
            Some(1.25),
            Some(2.675),
            Some(1e308),
            Some(-0.5),
            None,
        ]));
        let digits = i64arr(vec![
            Some(0),
            Some(0),
            Some(0),
            Some(1),
            Some(1),
            Some(2),
            Some(1),
            Some(0),
            Some(0),
        ]);
        let r = eval_math2(Math2Func::RoundEven, &f, &digits).unwrap();
        let got: Vec<Option<f64>> = r.as_primitive::<Float64Type>().iter().collect();
        assert_eq!(
            got,
            vec![
                Some(2.0),
                Some(-2.0),
                Some(4.0),
                Some(0.2),
                Some(1.2),
                Some(2.68),
                Some(1e308),
                Some(-0.0),
                None
            ]
        );
        assert!(got[7].unwrap().is_sign_negative(), "-0.5 rounds to -0.0");
        let ints = i64arr(vec![
            Some(-25),
            Some(15),
            Some(-15),
            Some(25),
            Some(26),
            None,
        ]);
        let r = eval_math2(Math2Func::RoundEven, &ints, &i64arr(vec![Some(-1); 6])).unwrap();
        assert_eq!(r.data_type(), &DataType::Int64);
        assert_eq!(
            as_i64(&r),
            vec![Some(-20), Some(20), Some(-20), Some(20), Some(30), None]
        );
    }

    /// `lcm` is Int64 and errors on i64 overflow rather than wrapping or losing precision.
    #[test]
    fn lcm_int64_and_overflow_errors() {
        let ok = eval_math2(
            Math2Func::Lcm,
            &i64arr(vec![Some(4)]),
            &i64arr(vec![Some(6)]),
        )
        .unwrap();
        assert_eq!(ok.data_type(), &DataType::Int64);
        assert_eq!(as_i64(&ok), vec![Some(12)]);
        assert_eq!(
            as_i64(
                &eval_math2(
                    Math2Func::Lcm,
                    &i64arr(vec![Some(0)]),
                    &i64arr(vec![Some(5)])
                )
                .unwrap()
            ),
            vec![Some(0)]
        );
        // Two large coprimes whose lcm exceeds i64 → error, never a wrapped value.
        let big = eval_math2(
            Math2Func::Lcm,
            &i64arr(vec![Some(3_037_000_500)]),
            &i64arr(vec![Some(3_037_000_507)]),
        );
        assert!(big.is_err(), "lcm overflow must error");
    }

    /// `factorial` is Int64, terminates on a huge input (no hang), and errors on overflow
    /// and on negatives instead of looping or returning a wrong double.
    #[test]
    fn factorial_int64_terminates_and_errors() {
        let f = eval_math(
            MathFunc::Factorial,
            &i64arr(vec![Some(0), Some(5), Some(20)]),
        )
        .unwrap();
        assert_eq!(f.data_type(), &DataType::Int64);
        assert_eq!(
            as_i64(&f),
            vec![Some(1), Some(120), Some(2_432_902_008_176_640_000)]
        );
        // 21! overflows i64 → error (not a wrapped/rounded value).
        assert!(eval_math(MathFunc::Factorial, &i64arr(vec![Some(21)])).is_err());
        // A huge input must not hang; it errors quickly at the first overflow.
        assert!(eval_math(MathFunc::Factorial, &i64arr(vec![Some(i64::MAX)])).is_err());
        // Negative → error (matches DuckDB).
        assert!(eval_math(MathFunc::Factorial, &i64arr(vec![Some(-1)])).is_err());
    }

    /// Nulls propagate through the integer-math paths.
    #[test]
    fn int_math_nulls_propagate() {
        assert_eq!(
            as_i64(&eval_math(MathFunc::BitCount, &i64arr(vec![Some(7), None])).unwrap()),
            vec![Some(3), None]
        );
        assert_eq!(
            as_i64(
                &eval_math2(Math2Func::Gcd, &i64arr(vec![None]), &i64arr(vec![Some(3)])).unwrap()
            ),
            vec![None]
        );
    }

    fn dec(v: Vec<Option<i128>>, p: u8, s: i8) -> ArrayRef {
        Arc::new(
            arrow::array::Decimal128Array::from(v)
                .with_precision_and_scale(p, s)
                .unwrap(),
        )
    }

    fn lit(d: i64) -> Expr {
        Expr::Lit {
            value: crate::Literal::Int(d),
        }
    }

    fn rounded(func: Math2Func, arr: &ArrayRef, d: i64) -> (DataType, Vec<Option<i128>>) {
        let out = round_decimal_lit(func, arr, &lit(d)).unwrap().unwrap();
        let a = out.as_primitive::<arrow::datatypes::Decimal128Type>();
        (out.data_type().clone(), a.iter().collect())
    }

    /// Regression: a decimal went through f64, typed `double`, and broke the half-even tie on
    /// the binary approximation -- `round_even(2.345, 2)` gave 2.35 where the exact answer is
    /// 2.34. Both tie rules now work on the mantissa and keep `DECIMAL(p, digits)`.
    #[test]
    fn decimal_round_is_exact_and_stays_decimal() {
        let v = dec(
            vec![Some(2345), Some(-2345), Some(2355), None, Some(2344)],
            10,
            3,
        );
        let (t, even) = rounded(Math2Func::RoundEven, &v, 2);
        assert_eq!(t, DataType::Decimal128(10, 2));
        assert_eq!(
            even,
            vec![Some(234), Some(-234), Some(236), None, Some(234)]
        );
        let (t, away) = rounded(Math2Func::Round, &v, 2);
        assert_eq!(t, DataType::Decimal128(10, 2));
        assert_eq!(
            away,
            vec![Some(235), Some(-235), Some(236), None, Some(234)]
        );
    }

    /// `digits >= scale` is the identity with the input type; a negative `digits` lands on
    /// scale 0 holding a multiple of the power of ten; dropping more than 38 places is zero.
    #[test]
    fn decimal_round_digit_edges() {
        let v = dec(vec![Some(12345), Some(-12355)], 10, 1);
        assert_eq!(
            rounded(Math2Func::Round, &v, 3),
            (DataType::Decimal128(10, 1), vec![Some(12345), Some(-12355)])
        );
        assert_eq!(
            rounded(Math2Func::Round, &v, -2),
            (DataType::Decimal128(10, 0), vec![Some(1200), Some(-1200)])
        );
        let ties = dec(vec![Some(25), Some(35), Some(-25)], 4, 1);
        assert_eq!(
            rounded(Math2Func::RoundEven, &ties, 0).1,
            vec![Some(2), Some(4), Some(-2)]
        );
        assert_eq!(
            rounded(Math2Func::Round, &ties, 0).1,
            vec![Some(3), Some(4), Some(-3)]
        );
        assert_eq!(rounded(Math2Func::Round, &v, -40).1, vec![Some(0), Some(0)]);
        // Unary `round` is `digits = 0`.
        let u = eval_math(MathFunc::Round, &ties).unwrap();
        assert_eq!(u.data_type(), &DataType::Decimal128(4, 0));
    }

    /// A rounded value past the precision raises instead of storing an out-of-type value; a
    /// per-row `digits` column is not a literal and keeps the Float64 path.
    #[test]
    fn decimal_round_overflow_and_non_literal() {
        let v = dec(vec![Some(999)], 3, 0);
        assert!(round_decimal_lit(Math2Func::Round, &v, &lit(-1))
            .unwrap()
            .is_err());
        let col = Expr::Col { name: "d".into() };
        assert!(round_decimal_lit(Math2Func::Round, &v, &col).is_none());
        assert!(round_decimal_lit(Math2Func::Pow, &v, &lit(1)).is_none());
    }
}
