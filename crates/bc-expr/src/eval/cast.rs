//! `cast` evaluation with DuckDB float→int rounding semantics.
//!
//! Split out of `lib.rs` for file size; the `Expr::Cast` variant and its wire tags
//! stay in `lib.rs`. Behavior is unchanged.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray, Float64Array};
use arrow::compute::{cast_with_options, CastOptions};
use arrow::datatypes::Float64Type;
use arrow::error::ArrowError;

use crate::ExprError;

/// Cast `arr` to `target` with DuckDB float→int semantics. Arrow's float→int cast
/// truncates toward zero; DuckDB's `DOUBLE → BIGINT` rounds half-to-**even** (`cast(2.5)`
/// = 2, `cast(3.5)` = 4, `cast(0.5)` = 0), so float inputs are rounded to an integral
/// value before the cast. (Note: DuckDB's `DECIMAL → BIGINT` instead rounds half-*away*,
/// but the engine's cast operates on Float64 columns, i.e. the DOUBLE path.) All other
/// casts defer to the arrow kernel unchanged. (The JIT never compiles float→int, so this
/// interpreter-only behavior keeps tier parity intact.)
///
/// `try_cast` selects arrow's *safe* cast (a value that cannot be converted
/// becomes NULL — DuckDB `TRY_CAST`); the strict default (`false`) errors on an
/// invalid value (DuckDB `CAST`).
pub(crate) fn cast_expr(
    arr: &ArrayRef,
    target: &arrow::datatypes::DataType,
    try_cast: bool,
) -> Result<ArrayRef, ExprError> {
    use arrow::datatypes::DataType;
    use arrow::datatypes::DataType::{
        Float16, Float32, Float64, Int16, Int32, Int64, Int8, UInt16, UInt32, UInt64, UInt8,
    };
    // Identity cast: hand the array straight back. `a / b` lowers to
    // `div(cast(a, float64), b)` so integer operands divide truly, and that cast is
    // a no-op whenever `a` is already Float64 — the common case in a float pipeline.
    // Arrow's kernel would still walk and rebuild the array; this makes it free.
    if arr.data_type() == target {
        return Ok(Arc::clone(arr));
    }
    let opts = CastOptions {
        safe: try_cast,
        ..Default::default()
    };
    // String→Boolean: arrow's `Utf8 → Boolean` kernel is far looser than DuckDB — it
    // trims whitespace, accepts `on`/`off`, and even matches a *prefix* (`'tru'` → true),
    // so `TRY_CAST('tru' AS BOOLEAN)` silently returns `true` where DuckDB returns NULL —
    // a wrong non-null value on the safe-ingest path. DuckDB accepts exactly (ASCII
    // case-insensitive, no trimming) `{true, false, t, f, 1, 0, yes, no, y, n}`; anything
    // else is NULL (`TRY_CAST`) or an error (`CAST`). Parse against that exact set. Not
    // JIT-compiled, so tier parity is unaffected.
    if matches!(arr.data_type(), DataType::Utf8 | DataType::LargeUtf8)
        && target == &DataType::Boolean
    {
        return parse_string_to_bool(arr, try_cast);
    }
    // Float→string: DuckDB renders a NaN as the lowercase `nan` and a *negative* zero as
    // `0.0`, where arrow's formatter emits `NaN` and `-0.0` — wrong non-null strings on any
    // `CAST(<float> AS VARCHAR)`. Normalize just those two format-independent cases and keep
    // arrow's shortest-round-trip string for every other value. (Arrow and DuckDB still differ
    // on *scientific* notation — its threshold and its `e+NN` exponent form, e.g. `1e-5` vs
    // `0.00001`, `1e+20` vs `1e20`; closing that needs a dedicated `%g`-style formatter and is
    // left as a known gap.) Not JIT-compiled, so tier parity is intact.
    if matches!(arr.data_type(), Float16 | Float32 | Float64)
        && matches!(target, DataType::Utf8 | DataType::LargeUtf8)
    {
        return float_to_string(arr, target, &opts);
    }
    // Timestamp→string: arrow writes the ISO `T` separator and a fixed-width sub-second
    // field (`2021-01-02T03:04:05.500`); DuckDB — like Postgres, Spark and Polars — writes
    // a space and trims the fraction's trailing zeros (`2021-01-02 03:04:05.5`), omitting
    // it entirely when it is zero. Every `CAST(<timestamp> AS VARCHAR)`, and so every
    // concatenation or string comparison built on one, differed in both places.
    if matches!(arr.data_type(), DataType::Timestamp(_, None))
        && matches!(target, DataType::Utf8 | DataType::LargeUtf8)
    {
        return timestamp_to_string(arr, target, &opts);
    }
    // DuckDB trims leading/trailing whitespace before parsing a string into a
    // numeric or temporal value: `CAST('  12  ' AS BIGINT)` = 12, `' 3.14 '::DOUBLE`
    // = 3.14, `' 2024-01-05 '::DATE` = 2024-01-05. Arrow's kernel does not trim, so
    // the strict cast errors and `TRY_CAST` silently NULLs the padded value — data
    // loss on the advertised safe-ingest path. Trim the surrounding C-`isspace`
    // whitespace (space, `\t`, `\n`, `\x0b`, `\x0c`, `\r`) for string→{integer, float,
    // decimal, date, timestamp}, then let arrow parse the trimmed value (so its
    // overflow / invalid handling still applies). Boolean is excluded — DuckDB does
    // NOT trim there (`' true '::BOOLEAN` is NULL). Trimming only the outer ASCII
    // whitespace bytes never splits a UTF-8 codepoint. String parsing is never
    // JIT-compiled, so this interpreter-only path keeps tier parity intact.
    let int_target = matches!(
        target,
        Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
    );
    if wants_trimmed_string_parse(arr.data_type(), target) {
        if let Some(trimmed) = trim_string_array(arr) {
            // DuckDB's `VARCHAR → <integer>` accepts a *fractional* or scientific value and
            // rounds it half-away from zero (`'1.5'→2`, `'2.5'→3`, `'-2.5'→-3`, `'1e3'→1000`,
            // `'12345.678'→12346`) — the same rounding it uses for `DECIMAL → <integer>`.
            // Arrow's integer parser rejects any non-integer string, so before this strict
            // `CAST` errored and `TRY_CAST` silently NULLed such a value. Route string→integer
            // through [`parse_string_to_int`], which keeps a clean integer string exact (no
            // f64 precision loss above 2^53) and only falls back to the rounded-double path for
            // the strings the exact parser rejects. Not JIT-compiled, so tier parity is intact.
            if int_target {
                return parse_string_to_int(&trimmed, target, try_cast);
            }
            if matches!(
                target,
                DataType::Decimal128(_, _) | DataType::Decimal256(_, _)
            ) {
                return parse_string_to_decimal(&trimmed, target, try_cast, &opts);
            }
            return Ok(cast_with_options(&trimmed, target, &opts)?);
        }
    }
    // Boolean → Decimal: arrow has no such kernel and raises *"Casting from Boolean to
    // Decimal128 not supported"* — which a `TRY_CAST` must never do, and which DuckDB
    // answers with 1.00 / 0.00. A boolean *is* the integer 1 or 0, so route through Int64
    // and let arrow's Int64→Decimal kernel (and its overflow handling) do the rest.
    if matches!(arr.data_type(), DataType::Boolean)
        && matches!(
            target,
            DataType::Decimal128(_, _) | DataType::Decimal256(_, _)
        )
    {
        let ints = cast_with_options(arr, &Int64, &opts)?;
        return Ok(cast_with_options(&ints, target, &opts)?);
    }
    let float_src = matches!(arr.data_type(), Float16 | Float32 | Float64);
    // DuckDB's `DECIMAL → <integer>` rounds half-**away**-from-zero (`2.5 → 3`,
    // `-2.5 → -3`, `0.5 → 1`), where arrow's kernel truncates toward zero (`2.5 → 2`).
    // Round the decimal to an integral (scale-0) decimal first, then let arrow cast it
    // (so its overflow handling — strict error / safe NULL — still applies). Floats keep
    // the DOUBLE half-to-even path below; the JIT never compiles a decimal cast, so this
    // stays interpreter-only and tier parity is intact.
    if int_target {
        if let Some(rounded) = round_decimal_to_integral(arr) {
            return Ok(cast_with_options(&rounded, target, &opts)?);
        }
    }
    if let Some(out) = narrow_int(arr, target) {
        return Ok(out);
    }
    if let (DataType::Decimal128(_, scale), Float64) = (arr.data_type(), target) {
        return Ok(decimal128_to_f64(arr, *scale));
    }
    if int_target && float_src {
        if let Some(out) = round_f64_to_int(arr, target) {
            return Ok(out);
        }
        // Round half-to-even first (DuckDB DOUBLE→BIGINT), then cast the now-integral
        // floats. `f64::round_ties_even` is banker's rounding.
        let f = cast_with_options(arr, &Float64, &opts)?;
        let f = f.as_primitive::<Float64Type>();
        // `arity::unary` maps the values buffer and reuses the null buffer, where the
        // `Option`-per-row collect it replaces rebuilt the validity bitmap a bit at a time.
        // Rounding a null slot's arbitrary payload is harmless — the reused buffer masks it,
        // and `round_ties_even` cannot trap.
        // Measured, 20M Float64 with 30 % nulls: **19.7 ms -> 16.8 ms**.
        let rounded: Float64Array = arrow::compute::kernels::arity::unary(f, f64::round_ties_even);
        let rounded: ArrayRef = Arc::new(rounded);
        return Ok(cast_with_options(&rounded, target, &opts)?);
    }
    // Narrowing a wider float to a smaller one (`f64 -> f32`/`f16`, `f32 -> f16`):
    // arrow's kernel rounds an out-of-range *finite* value silently to ±inf, so
    // `cast(1e300 as float)` yields `inf`. DuckDB instead treats that as an overflow —
    // strict `CAST` errors, `TRY_CAST` yields NULL — and never fabricates an infinity
    // from a finite input. Detect the finite→infinite transition and honor whichever
    // DuckDB semantics `try_cast` selects. (A genuine ±inf input stays ±inf, matching
    // DuckDB.) The JIT never compiles a narrowing-float cast, so this stays interp-only.
    let narrowing_float = matches!(
        (arr.data_type(), target),
        (&DataType::Float64, Float32 | Float16) | (&DataType::Float32, Float16)
    );
    if narrowing_float {
        let out = cast_with_options(arr, target, &opts)?;
        let src64 = cast_with_options(arr, &Float64, &opts)?;
        let src64 = src64.as_primitive::<Float64Type>();
        let out64 = cast_with_options(&out, &Float64, &opts)?;
        let out64 = out64.as_primitive::<Float64Type>();
        let overflow: BooleanArray = (0..src64.len())
            .map(|i| {
                Some(
                    !src64.is_null(i) && src64.value(i).is_finite() && out64.value(i).is_infinite(),
                )
            })
            .collect();
        if overflow.true_count() > 0 {
            if try_cast {
                return Ok(arrow::compute::nullif(&out, &overflow)?);
            }
            return Err(ExprError::Arrow(ArrowError::CastError(format!(
                "Can't cast value out of range to type {target}"
            ))));
        }
        return Ok(out);
    }
    match cast_with_options(arr, target, &opts) {
        Ok(out) => Ok(out),
        // `TRY_CAST` is documented as "NULL rather than an error", and a user reading that
        // does not distinguish "this value does not convert" from "this *pair* has no
        // kernel". Arrow raises for the second even under `safe`, so the promise held only
        // for the conversions arrow implements.
        Err(_) if try_cast => Ok(arrow::array::new_null_array(target, arr.len())),
        Err(e) => Err(e.into()),
    }
}

/// `VARCHAR → DECIMAL`, on the two strings arrow's parser reads differently from DuckDB.
///
/// The empty string parses as **0** there, where DuckDB (and every other cast in this
/// module) treats an unparseable value as NULL — so a blank cell in a CSV became a zero
/// amount. And a scientific-notation value (`'1e3'`) is rejected outright, where DuckDB
/// reads 1000. Both are handled here and everything else keeps arrow's exact decimal
/// parser, which does not lose digits the way a detour through `f64` would.
fn parse_string_to_decimal(
    arr: &ArrayRef,
    target: &arrow::datatypes::DataType,
    try_cast: bool,
    opts: &CastOptions<'_>,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::StringArray;

    let s = arr
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| ArrowError::CastError("expected a string array".into()))?;
    let needs_help = |v: &str| v.is_empty() || v.contains(['e', 'E']);
    if !s.iter().flatten().any(needs_help) {
        return Ok(cast_with_options(arr, target, opts)?);
    }
    // Rewrite only the values arrow reads differently: an empty string becomes NULL, and a
    // scientific-notation value is expanded through `f64` (whose 15-digit precision is
    // ample for a value written with an exponent).
    let rewritten: StringArray = s
        .iter()
        .map(|o| {
            let v = o?;
            if v.is_empty() {
                return None;
            }
            if v.contains(['e', 'E']) {
                return v.parse::<f64>().ok().map(|f| format!("{f}"));
            }
            Some(v.to_string())
        })
        .collect();
    let rewritten: ArrayRef = Arc::new(rewritten);
    match cast_with_options(&rewritten, target, opts) {
        Ok(out) => Ok(out),
        Err(_) if try_cast => Ok(arrow::array::new_null_array(target, arr.len())),
        Err(e) => Err(e.into()),
    }
}

/// Parse one string to a bool the way DuckDB's `VARCHAR → BOOLEAN` cast does: ASCII
/// case-insensitive, no whitespace trimming, accepting exactly `true/t/1/yes/y` (true) and
/// `false/f/0/no/n` (false). Any other token — including `on`/`off`, a padded value, or a
/// prefix like `tru` — is `None` (the caller then NULLs or errors it).
fn parse_bool_token(s: &str) -> Option<bool> {
    if ["true", "t", "1", "yes", "y"]
        .iter()
        .any(|w| s.eq_ignore_ascii_case(w))
    {
        Some(true)
    } else if ["false", "f", "0", "no", "n"]
        .iter()
        .any(|w| s.eq_ignore_ascii_case(w))
    {
        Some(false)
    } else {
        None
    }
}

/// Cast a `Utf8`/`LargeUtf8` array to `Boolean` with DuckDB's exact accepted set (see
/// [`parse_bool_token`]). Nulls pass through; an unrecognized token becomes NULL when
/// `try_cast`, else errors the cast (DuckDB strict `CAST`).
fn parse_string_to_bool(arr: &ArrayRef, try_cast: bool) -> Result<ArrayRef, ExprError> {
    use arrow::array::BooleanBuilder;
    use arrow::datatypes::DataType;
    let mut builder = BooleanBuilder::with_capacity(arr.len());
    let mut push = |opt: Option<&str>| -> Result<(), ExprError> {
        match opt {
            None => builder.append_null(),
            Some(s) => match parse_bool_token(s) {
                Some(v) => builder.append_value(v),
                None if try_cast => builder.append_null(),
                None => {
                    return Err(ExprError::Arrow(ArrowError::CastError(format!(
                        "Cannot cast string '{s}' to value of Boolean type"
                    ))))
                }
            },
        }
        Ok(())
    };
    match arr.data_type() {
        DataType::Utf8 => {
            let a = arr.as_string::<i32>();
            for o in a {
                push(o)?;
            }
        }
        DataType::LargeUtf8 => {
            let a = arr.as_string::<i64>();
            for o in a {
                push(o)?;
            }
        }
        _ => unreachable!("parse_string_to_bool only called for Utf8/LargeUtf8 source"),
    }
    Ok(Arc::new(builder.finish()) as ArrayRef)
}

/// A boundary whitespace char DuckDB strips before parsing a string value: the C
/// `isspace` set (space, horizontal tab, line feed, vertical tab, form feed, carriage
/// return). All are single-byte ASCII, so trimming them can never split a UTF-8 codepoint.
fn is_parse_whitespace(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r')
}

/// True when a `src → target` cast parses a string into a numeric or temporal *value*,
/// the casts for which DuckDB trims surrounding whitespace first. Boolean is deliberately
/// excluded (DuckDB does not trim there), as are non-string sources.
fn wants_trimmed_string_parse(
    src: &arrow::datatypes::DataType,
    target: &arrow::datatypes::DataType,
) -> bool {
    use arrow::datatypes::DataType;
    if !matches!(src, DataType::Utf8 | DataType::LargeUtf8) {
        return false;
    }
    matches!(
        target,
        DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float16
            | DataType::Float32
            | DataType::Float64
            | DataType::Decimal128(_, _)
            | DataType::Decimal256(_, _)
            | DataType::Date32
            | DataType::Date64
            | DataType::Timestamp(_, _)
    )
}

/// Trim boundary whitespace from every value of a `Utf8`/`LargeUtf8` array, preserving the
/// null mask and array type. Returns `None` for a non-string array (the caller then leaves
/// `arr` untouched). Nulls stay null; a value that is all-whitespace becomes `""` (which the
/// downstream arrow parse rejects → NULL/error, exactly as DuckDB treats `'   '::BIGINT`).
fn trim_string_array(arr: &ArrayRef) -> Option<ArrayRef> {
    use arrow::array::{LargeStringArray, StringArray};
    use arrow::datatypes::DataType;
    match arr.data_type() {
        DataType::Utf8 => {
            let a = arr.as_any().downcast_ref::<StringArray>()?;
            let out: StringArray = a
                .iter()
                .map(|o| o.map(|s| s.trim_matches(is_parse_whitespace)))
                .collect();
            Some(Arc::new(out) as ArrayRef)
        }
        DataType::LargeUtf8 => {
            let a = arr.as_any().downcast_ref::<LargeStringArray>()?;
            let out: LargeStringArray = a
                .iter()
                .map(|o| o.map(|s| s.trim_matches(is_parse_whitespace)))
                .collect();
            Some(Arc::new(out) as ArrayRef)
        }
        _ => None,
    }
}

/// Round a `Decimal128`/`Decimal256` array to an integral (scale-0) decimal, half-away
/// from zero — the rounding DuckDB applies for `DECIMAL → <integer>`. Returns `None` for
/// a non-decimal source (the caller then uses its float / kernel paths) and for an
/// already-integral (`scale <= 0`) decimal, whose arrow int cast is exact. The result
/// keeps the source precision at scale 0, so the caller's arrow cast handles overflow.
/// `DECIMAL → DOUBLE`, bit-identical to Arrow's kernel and without its software `i128 → f64`.
///
/// Arrow computes `(x as f64) / 10^scale` per value, and `i128 as f64` is a software routine
/// (`__floattidf`). A value that fits an `i64` -- every value of a `DECIMAL(p ≤ 18)`, and any
/// value a wider type happens to hold -- converts in one instruction, and to the same double:
/// both conversions round the same integer to the nearest double once.
///
/// Whether every value fits is settled for the whole array first, in a pass of its own, and the
/// conversion loop then holds only the one conversion. Deciding it per value does not work: the
/// two conversions agree wherever the value fits, so LLVM turns the branch into a `select` that
/// computes both for every value, software routine included. With that branch in place
/// `__floattidf` was still 29% of TPC-DS q5's CPU in memory. An array holding any value outside
/// `i64`, its null slots included, keeps Arrow's conversion throughout, so the result never
/// depends on the declared precision being honoured.
fn decimal128_to_f64(arr: &ArrayRef, scale: i8) -> ArrayRef {
    let divisor = 10_f64.powi(i32::from(scale));
    let values = arr.as_primitive::<arrow::datatypes::Decimal128Type>();
    let fits = values.values().iter().all(|&x| i64::try_from(x).is_ok());
    let out: Float64Array = if fits {
        arrow::compute::kernels::arity::unary(values, |x| x as i64 as f64 / divisor)
    } else {
        arrow::compute::kernels::arity::unary(values, |x| x as f64 / divisor)
    };
    Arc::new(out)
}

fn round_decimal_to_integral(arr: &ArrayRef) -> Option<ArrayRef> {
    use arrow::array::{Decimal128Array, Decimal256Array};
    use arrow::datatypes::{i256, ArrowNativeTypeOp, DataType};
    match arr.data_type() {
        DataType::Decimal128(p, s) if *s > 0 => {
            let a = arr.as_any().downcast_ref::<Decimal128Array>()?;
            let factor = 10i128.pow(*s as u32);
            let rounded: Decimal128Array = a
                .iter()
                .map(|o| {
                    o.map(|u| {
                        let (q, r) = (u / factor, u % factor);
                        // r carries the sign of u; round away from zero on a half-or-more.
                        if r.unsigned_abs() * 2 >= factor.unsigned_abs() {
                            q + u.signum()
                        } else {
                            q
                        }
                    })
                })
                .collect::<Decimal128Array>()
                .with_precision_and_scale(*p, 0)
                .ok()?;
            Some(Arc::new(rounded) as ArrayRef)
        }
        DataType::Decimal256(p, s) if *s > 0 => {
            let a = arr.as_any().downcast_ref::<Decimal256Array>()?;
            let factor = i256::from_i128(10).pow_checked(*s as u32).ok()?;
            let two = i256::from_i128(2);
            let rounded: Decimal256Array = a
                .iter()
                .map(|o| {
                    o.map(|u| {
                        let q = u / factor;
                        let r = u % factor;
                        let sign = if u < i256::ZERO {
                            i256::from_i128(-1)
                        } else {
                            i256::from_i128(1)
                        };
                        // |r| * 2 >= |factor|  (factor > 0), avoiding a separate abs.
                        if (r * sign) * two >= factor {
                            q + sign
                        } else {
                            q
                        }
                    })
                })
                .collect::<Decimal256Array>()
                .with_precision_and_scale(*p, 0)
                .ok()?;
            Some(Arc::new(rounded) as ArrayRef)
        }
        _ => None,
    }
}

/// Cast a trimmed `Utf8`/`LargeUtf8` array to an integer `target` with DuckDB's parse
/// semantics: a clean integer string parses exactly, and a *fractional* or scientific string
/// (`'1.5'`, `'1e3'`, `'12345.678'`) is read as a double and rounded half-away from zero
/// (`f64::round`) — the same rule DuckDB uses for `DECIMAL → <integer>`. The exact integer
/// parse is tried first and preferred, so an integer string wider than 2^53 stays exact rather
/// than losing precision through the f64 fallback. A row that parses as neither (`'abc'`, `''`,
/// `'inf'`, or a value out of the target's range) becomes NULL under `try_cast`, else errors
/// the whole cast — matching DuckDB's `TRY_CAST` / `CAST`.
fn parse_string_to_int(
    trimmed: &ArrayRef,
    target: &arrow::datatypes::DataType,
    try_cast: bool,
) -> Result<ArrayRef, ExprError> {
    use arrow::compute::{is_not_null, kernels::zip::zip};
    // `safe` so a parse failure is a NULL to reason about, not an error to bail on.
    let safe = CastOptions {
        safe: true,
        ..Default::default()
    };
    // Exact integer parse: non-null only where the string is a clean, in-range integer.
    let exact = cast_with_options(trimmed, target, &safe)?;
    // Float fallback for the rest: parse as f64, round half-away (`f64::round`), then to the
    // integer type (which NULLs an out-of-range or non-finite value under `safe`).
    let f = cast_with_options(trimmed, &arrow::datatypes::DataType::Float64, &safe)?;
    let f = f.as_primitive::<Float64Type>();
    let rounded: Float64Array = f.iter().map(|o| o.map(f64::round)).collect();
    let fallback = cast_with_options(&(Arc::new(rounded) as ArrayRef), target, &safe)?;
    // Prefer the exact parse; use the rounded double only where the exact parse yielded NULL.
    let has_exact = is_not_null(&exact)?;
    let merged = zip(&has_exact, &exact, &fallback)?;
    if try_cast {
        return Ok(merged);
    }
    // Strict `CAST`: a row that was non-null on input but is NULL after both attempts is an
    // unparseable / out-of-range value — error, don't silently drop it.
    let src_present = is_not_null(trimmed)?;
    let failed = arrow::compute::and(&src_present, &arrow::compute::not(&is_not_null(&merged)?)?)?;
    if failed.true_count() > 0 {
        return Err(ExprError::Arrow(ArrowError::CastError(format!(
            "Could not cast string to {target}"
        ))));
    }
    Ok(merged)
}

/// Render a naive `Timestamp` array the way DuckDB's `CAST(... AS VARCHAR)` does.
///
/// Built from arrow's own string, not from a re-derived calendar date: arrow already
/// handles the epoch arithmetic, the pre-1970 direction and the year padding, and the two
/// engines disagree only about punctuation. Replacing the `T` and trimming the fraction
/// keeps this a formatting fix rather than a second date implementation to keep in step.
fn timestamp_to_string(
    arr: &ArrayRef,
    target: &arrow::datatypes::DataType,
    opts: &CastOptions,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{LargeStringArray, StringArray};
    use arrow::datatypes::DataType;
    let strs = cast_with_options(arr, target, opts)?;
    match target {
        DataType::Utf8 => {
            let a = strs.as_string::<i32>();
            let out: StringArray = (0..a.len())
                .map(|i| (!a.is_null(i)).then(|| duckdb_timestamp_text(a.value(i))))
                .collect();
            Ok(Arc::new(out) as ArrayRef)
        }
        DataType::LargeUtf8 => {
            let a = strs.as_string::<i64>();
            let out: LargeStringArray = (0..a.len())
                .map(|i| (!a.is_null(i)).then(|| duckdb_timestamp_text(a.value(i))))
                .collect();
            Ok(Arc::new(out) as ArrayRef)
        }
        _ => unreachable!("timestamp_to_string only called for Utf8/LargeUtf8 target"),
    }
}

/// One arrow timestamp string in DuckDB's spelling: `T` → space, fraction de-padded.
///
/// A fraction that trims away entirely takes its `.` with it, because DuckDB writes a
/// whole second as `03:04:05` rather than `03:04:05.`.
fn duckdb_timestamp_text(s: &str) -> String {
    let spaced = s.replacen('T', " ", 1);
    let Some(dot) = spaced.rfind('.') else {
        return spaced;
    };
    let (head, frac) = spaced.split_at(dot);
    let trimmed = frac[1..].trim_end_matches('0');
    if trimmed.is_empty() {
        head.to_string()
    } else {
        format!("{head}.{trimmed}")
    }
}

/// Rewrite one of arrow's float strings into the exponent spelling every other engine uses.
///
/// Arrow formats through Rust's `Display`, which writes a bare exponent: `1e300`, `1e-7`.
/// DuckDB, Postgres, Python's `str`, Polars and C's `printf` all write a *signed*,
/// two-digit-minimum exponent: `1e+300`, `1e-07`. The values are the same number, but the
/// text is not, and text is the whole point of a cast to VARCHAR — it is what lands in a
/// CSV/JSON file, what a `LIKE` matches, and what a downstream reader parses. So the
/// divergence is silent in the engine and visible everywhere the data goes next.
///
/// The mantissa is left exactly as arrow wrote it (shortest round-trip); only the exponent
/// tail is respelled, so this stays a formatting fix rather than a second float formatter.
fn duckdb_float_text(s: &str) -> String {
    let Some(e) = s.find(['e', 'E']) else {
        return s.to_string();
    };
    let (mantissa, tail) = s.split_at(e);
    let tail = &tail[1..];
    let (neg, digits) = match tail.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, tail.strip_prefix('+').unwrap_or(tail)),
    };
    let sign = if neg { '-' } else { '+' };
    // Two digits is the floor, not the width: a three-digit exponent keeps all three.
    if digits.len() >= 2 {
        format!("{mantissa}e{sign}{digits}")
    } else {
        format!("{mantissa}e{sign}0{digits}")
    }
}

/// Cast a `Float16`/`Float32`/`Float64` array to a string `target`, normalizing the two cases
/// where arrow's formatter disagrees with DuckDB: a NaN renders as `nan`, not `NaN`, and an
/// exponent is signed and zero-padded to two digits (see [`duckdb_float_text`]). Every other
/// value keeps arrow's shortest-round-trip string. Nulls pass through.
///
/// A negative zero keeps its sign. This previously rendered `-0.0` as `0.0`, on the stated
/// grounds that DuckDB does — which is true only of a *constant-folded literal*
/// (`SELECT (-0.0)::VARCHAR` → `0.0`, because the parser folds the sign away). For an actual
/// `-0.0` in a column, DuckDB emits `-0.0`, as do Polars, Arrow's own formatter, and Python's
/// `str`. The engine folds `-0.0` to `0.0` for *key identity* (grouping, joins, ordering);
/// that is about which rows are equal, not about how a value is displayed, and `sign(x)` and
/// `1/x` still distinguish the two. Rendering it away lost information every oracle keeps.
fn float_to_string(
    arr: &ArrayRef,
    target: &arrow::datatypes::DataType,
    opts: &CastOptions,
) -> Result<ArrayRef, ExprError> {
    use arrow::array::{LargeStringArray, StringArray};
    use arrow::datatypes::DataType;
    let strs = cast_with_options(arr, target, opts)?;
    let f = cast_with_options(arr, &DataType::Float64, opts)?;
    let f = f.as_primitive::<Float64Type>();
    // Map arrow's string for row `i` to DuckDB's, given the row's float value.
    let fix = |i: usize, s: &str| -> String {
        let v = f.value(i);
        if v.is_nan() {
            "nan".to_string()
        } else {
            duckdb_float_text(s)
        }
    };
    match target {
        DataType::Utf8 => {
            let a = strs.as_string::<i32>();
            let out: StringArray = (0..a.len())
                .map(|i| (!a.is_null(i)).then(|| fix(i, a.value(i))))
                .collect();
            Ok(Arc::new(out) as ArrayRef)
        }
        DataType::LargeUtf8 => {
            let a = strs.as_string::<i64>();
            let out: LargeStringArray = (0..a.len())
                .map(|i| (!a.is_null(i)).then(|| fix(i, a.value(i))))
                .collect();
            Ok(Arc::new(out) as ArrayRef)
        }
        _ => unreachable!("float_to_string only called for Utf8/LargeUtf8 target"),
    }
}

/// `Float64` to `Int32`/`Int64` in one pass, when every value rounds to one the target holds.
///
/// The general path below writes a rounded copy of the column and hands it to arrow's checked
/// cast, two passes and an allocation; under `SUM(CAST(FLOOR(price) AS BIGINT))` the casts were
/// over a third of the query. Rounding, range check and conversion fuse into one loop the
/// compiler vectorizes. The check is a strict subset of arrow's -- an integral value strictly
/// inside the target's range, so NaN, the infinities and the boundary values all fail it -- and
/// a column with any value failing it (including one sitting under a null) returns `None` and
/// takes the general path, which raises or nulls exactly as it always did. Where every value
/// passes, both paths convert the same integral floats exactly, so the arrays are equal.
fn round_f64_to_int(arr: &ArrayRef, target: &arrow::datatypes::DataType) -> Option<ArrayRef> {
    use arrow::array::PrimitiveArray;
    use arrow::datatypes::{DataType, Int32Type, Int64Type};

    let f = arr.as_primitive_opt::<Float64Type>()?;
    let nulls = f.nulls().cloned();
    match target {
        DataType::Int64 => {
            // Both ends of the i64 range excluded, so the edge itself is the general path's call.
            let (lo, hi) = (
                -9_223_372_036_854_775_808.0_f64,
                9_223_372_036_854_775_808.0_f64,
            );
            let (out, ok) = round_all(f.values(), |r| (r > lo) & (r < hi), |r| r as i64);
            ok.then(|| Arc::new(PrimitiveArray::<Int64Type>::new(out.into(), nulls)) as ArrayRef)
        }
        DataType::Int32 => {
            let (lo, hi) = (f64::from(i32::MIN), f64::from(i32::MAX));
            let (out, ok) = round_all(f.values(), |r| (r > lo) & (r < hi), |r| r as i32);
            ok.then(|| Arc::new(PrimitiveArray::<Int32Type>::new(out.into(), nulls)) as ArrayRef)
        }
        _ => None,
    }
}

/// `Int64` to `Int32`/`Int16`/`Int8` in one pass, when every value fits the target.
///
/// Arrow's checked narrowing converts value by value through an `Option`, which does not
/// vectorize: `CAST(l_quantity AS INTEGER)` was 17% of `op-expr-cast-chain`. A min/max fold
/// decides that nothing can overflow, after which the conversion is a plain truncating `as`
/// that the compiler packs. A column whose fold fails -- including on a value under a null --
/// returns `None` and takes arrow's kernel, which raises or nulls exactly as before.
fn narrow_int(arr: &ArrayRef, target: &arrow::datatypes::DataType) -> Option<ArrayRef> {
    use arrow::array::PrimitiveArray;
    use arrow::datatypes::{DataType, Int16Type, Int32Type, Int64Type, Int8Type};

    let a = arr.as_primitive_opt::<Int64Type>()?;
    let values = a.values();
    let (lo, hi) = values
        .iter()
        .fold((i64::MAX, i64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let nulls = a.nulls().cloned();
    macro_rules! narrow {
        ($t:ty, $native:ty) => {{
            let fits = values.is_empty()
                || (lo >= i64::from(<$native>::MIN) && hi <= i64::from(<$native>::MAX));
            fits.then(|| {
                let out: Vec<$native> = values.iter().map(|&v| v as $native).collect();
                Arc::new(PrimitiveArray::<$t>::new(out.into(), nulls)) as ArrayRef
            })
        }};
    }
    match target {
        DataType::Int32 => narrow!(Int32Type, i32),
        DataType::Int16 => narrow!(Int16Type, i16),
        DataType::Int8 => narrow!(Int8Type, i8),
        _ => None,
    }
}

/// Every value rounded half-to-even and converted, and whether all of them passed `fits`.
#[inline(always)]
fn round_all<T>(
    values: &[f64],
    fits: impl Fn(f64) -> bool,
    convert: impl Fn(f64) -> T,
) -> (Vec<T>, bool) {
    let mut ok = true;
    let out = values
        .iter()
        .map(|&v| {
            let r = v.round_ties_even();
            ok &= fits(r);
            convert(r)
        })
        .collect();
    (out, ok)
}

#[cfg(test)]
mod narrowing_float_tests {
    use super::*;

    /// `CAST(<double> AS VARCHAR)` must spell the exponent the way every other engine does:
    /// signed, and at least two digits. Arrow's `Display` writes `1e300`/`1e-7`, which no
    /// reader of the resulting CSV/JSON would produce and some will not parse.
    #[test]
    fn float_text_uses_a_signed_two_digit_exponent() {
        let src = f64arr(vec![
            Some(1e300),
            Some(-1e300),
            Some(1e-7),
            Some(1e16),
            Some(1e-300),
            Some(0.1),
            Some(-0.0),
            Some(1e15),
            Some(f64::NAN),
            Some(f64::INFINITY),
            None,
        ]);
        let out = cast_expr(&src, &DataType::Utf8, false).unwrap();
        let out = out.as_string::<i32>();
        let got: Vec<Option<&str>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![
                Some("1e+300"),
                Some("-1e+300"),
                Some("1e-07"),
                Some("1e+16"),
                Some("1e-300"),
                Some("0.1"),
                Some("-0.0"),
                Some("1000000000000000.0"),
                Some("nan"),
                Some("inf"),
                None,
            ]
        );
    }

    /// The respelling is textual and must not touch a mantissa that merely contains no
    /// exponent, nor re-sign one that already carries a sign.
    #[test]
    fn float_text_respelling_is_idempotent_and_local() {
        assert_eq!(duckdb_float_text("0.1"), "0.1");
        assert_eq!(duckdb_float_text("-0.0"), "-0.0");
        assert_eq!(duckdb_float_text("1e+16"), "1e+16");
        assert_eq!(duckdb_float_text("1e-07"), "1e-07");
        assert_eq!(duckdb_float_text("inf"), "inf");
    }
    // Assertion-only type tags: unused in the lib target, so scoped to the tests that
    // need them rather than left at module scope as dead code under `-D warnings`.
    use arrow::datatypes::{DataType, Float32Type, Int64Type};

    fn f64arr(v: Vec<Option<f64>>) -> ArrayRef {
        Arc::new(Float64Array::from(v))
    }

    /// A *finite* `f64` too large for `f32` is an overflow, not an infinity:
    /// `TRY_CAST(1e300 AS REAL)` must yield NULL (DuckDB), where arrow's kernel
    /// silently rounds it to `+inf`. A genuine `inf` input passes through unchanged.
    #[test]
    fn try_cast_finite_overflow_to_f32_is_null_not_inf() {
        let src = f64arr(vec![
            Some(1.5),
            Some(1e300),
            Some(-1e300),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            None,
        ]);
        let out = cast_expr(&src, &DataType::Float32, true).unwrap();
        let out = out.as_primitive::<Float32Type>();
        let got: Vec<Option<f32>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![
                Some(1.5f32),
                None,                    // 1e300 overflows → NULL, not +inf
                None,                    // -1e300 overflows → NULL, not -inf
                Some(f32::INFINITY),     // a real inf stays inf
                Some(f32::NEG_INFINITY), // a real -inf stays -inf
                None,                    // NULL passes through
            ]
        );
    }

    /// Strict `CAST(1e300 AS REAL)` must error on the finite overflow rather than
    /// silently producing `+inf` (DuckDB "value out of range").
    #[test]
    fn strict_cast_finite_overflow_to_f32_errors() {
        let src = f64arr(vec![Some(1e300)]);
        assert!(cast_expr(&src, &DataType::Float32, false).is_err());
        // An in-range value still casts fine under strict mode.
        let ok = cast_expr(&f64arr(vec![Some(2.5)]), &DataType::Float32, false).unwrap();
        assert_eq!(ok.len(), 1);
    }

    /// `DECIMAL → <integer>` rounds half-**away** from zero (DuckDB), not toward zero
    /// (arrow's truncating kernel): `2.5 → 3`, `-2.5 → -3`, `0.5 → 1`, `-0.5 → -1`,
    /// while `2.4 → 2` and `2.6 → 3` are unambiguous. Nulls pass through.
    #[test]
    fn decimal_to_int_rounds_half_away_from_zero() {
        use arrow::array::Decimal128Array;
        let src: ArrayRef = Arc::new(
            Decimal128Array::from(vec![
                Some(25),  // 2.5
                Some(35),  // 3.5
                Some(-25), // -2.5
                Some(5),   // 0.5
                Some(-5),  // -0.5
                Some(24),  // 2.4
                Some(26),  // 2.6
                None,
            ])
            .with_precision_and_scale(10, 1)
            .unwrap(),
        );
        let out = cast_expr(&src, &DataType::Int64, false).unwrap();
        let out = out.as_primitive::<Int64Type>();
        let got: Vec<Option<i64>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![
                Some(3),
                Some(4),
                Some(-3),
                Some(1),
                Some(-1),
                Some(2),
                Some(3),
                None
            ]
        );
    }

    /// DuckDB trims surrounding whitespace before parsing a string into a numeric value:
    /// `'  12  '::BIGINT` = 12, `' +7'::BIGINT` = 7, `' 3.14 '::DOUBLE` = 3.14. Arrow's
    /// kernel does not, so before this fix strict `CAST` errored and `TRY_CAST` NULLed the
    /// padded value (data loss). All six C-`isspace` chars are trimmed; a whitespace-only or
    /// empty string still fails (→ NULL under try_cast); an internal space still fails.
    #[test]
    fn string_to_number_trims_surrounding_whitespace() {
        use arrow::array::StringArray;
        use arrow::datatypes::DataType;
        let src: ArrayRef = Arc::new(StringArray::from(vec![
            Some("  12  "),
            Some("\t-7\n"),
            Some(" +5"),
            Some("\x0b\x0c\r 9 \r\x0c\x0b"),
            Some("   "), // whitespace only → empty → NULL
            Some(""),
            Some("1 2"), // internal space → NULL (not trimmed)
            None,
        ]));
        // try_cast → NULL where the trimmed value still won't parse.
        let out = cast_expr(&src, &DataType::Int64, true).unwrap();
        let out = out.as_primitive::<Int64Type>();
        let got: Vec<Option<i64>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![Some(12), Some(-7), Some(5), Some(9), None, None, None, None]
        );
        // Float target trims too.
        let fsrc: ArrayRef = Arc::new(StringArray::from(vec![Some(" 2.75 "), Some("  -0.5")]));
        let fout = cast_expr(&fsrc, &DataType::Float64, false).unwrap();
        let fout = fout.as_primitive::<Float64Type>();
        assert_eq!(fout.value(0), 2.75);
        assert_eq!(fout.value(1), -0.5);
        // A clean padded value parses under strict cast (no error).
        let ok = cast_expr(
            &(Arc::new(StringArray::from(vec![Some(" 42 ")])) as ArrayRef),
            &DataType::Int64,
            false,
        )
        .unwrap();
        assert_eq!(ok.as_primitive::<Int64Type>().value(0), 42);
    }

    /// String→Boolean matches DuckDB's exact set. Arrow's kernel trims whitespace, accepts
    /// `on`/`off`, and matches prefixes (`'tru'`→true) — all silent wrong non-null values.
    /// DuckDB accepts (case-insensitive, no trim) only `{true,t,1,yes,y}` / `{false,f,0,no,n}`;
    /// everything else is NULL (try_cast).
    #[test]
    fn string_to_bool_matches_duckdb_exact_set() {
        use arrow::array::StringArray;
        use arrow::datatypes::DataType;
        let src: ArrayRef = Arc::new(StringArray::from(vec![
            Some("true"),
            Some("TRUE"),
            Some("t"),
            Some("1"),
            Some("yes"),
            Some("Y"),
            Some("false"),
            Some("F"),
            Some("0"),
            Some("no"),
            Some("n"),
            Some(" true "), // padded → NULL (DuckDB does not trim)
            Some("on"),     // → NULL (not in DuckDB's set)
            Some("off"),    // → NULL
            Some("tru"),    // prefix → NULL (arrow would say true)
            Some(""),
            None,
        ]));
        let out = cast_expr(&src, &DataType::Boolean, true).unwrap();
        let out = out.as_boolean();
        let got: Vec<Option<bool>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![
                Some(true),
                Some(true),
                Some(true),
                Some(true),
                Some(true),
                Some(true),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                None,
                None,
                None,
                None,
                None,
                None,
            ]
        );
        // Strict cast errors on an unrecognized token instead of fabricating a bool.
        let bad: ArrayRef = Arc::new(StringArray::from(vec![Some("on")]));
        assert!(cast_expr(&bad, &DataType::Boolean, false).is_err());
        // A clean token still parses under strict cast.
        let ok: ArrayRef = Arc::new(StringArray::from(vec![Some("t")]));
        let ok = cast_expr(&ok, &DataType::Boolean, false).unwrap();
        assert!(ok.as_boolean().value(0));
    }
}

#[cfg(test)]
mod string_to_int_tests {
    use super::*;
    use arrow::array::StringArray;
    // See `narrowing_float_tests` — assertion-only type tags.
    use arrow::datatypes::{DataType, Int64Type, Int8Type};

    fn strs(v: Vec<Option<&str>>) -> ArrayRef {
        Arc::new(StringArray::from(v))
    }
    fn as_i64_opt(a: &ArrayRef) -> Vec<Option<i64>> {
        let a = a.as_primitive::<Int64Type>();
        (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i)))
            .collect()
    }

    /// DuckDB's `VARCHAR → <integer>` parses a fractional or scientific string and rounds it
    /// half-away from zero (`'1.5'→2`, `'2.5'→3`, `'-2.5'→-3`, `'0.5'→1`, `'-0.5'→-1`,
    /// `'2.4'→2`, `'1e3'→1000`, `'12345.678'→12346`), the same rule as `DECIMAL → <integer>`.
    /// Arrow's integer parser rejects any non-integer string, so before the fix strict `CAST`
    /// errored and `TRY_CAST` NULLed all of these. Nulls pass through.
    #[test]
    fn string_to_int_parses_fractional_and_scientific_half_away() {
        let src = strs(vec![
            Some("1.5"),
            Some("2.5"),
            Some("-2.5"),
            Some("0.5"),
            Some("-0.5"),
            Some("2.4"),
            Some("1e3"),
            Some("12345.678"),
            Some("1.5e0"),
            None,
        ]);
        // try_cast and strict cast agree on the value where the string is parseable.
        for try_cast in [true, false] {
            let out = cast_expr(&src, &DataType::Int64, try_cast).unwrap();
            assert_eq!(
                as_i64_opt(&out),
                vec![
                    Some(2),
                    Some(3),
                    Some(-3),
                    Some(1),
                    Some(-1),
                    Some(2),
                    Some(1000),
                    Some(12346),
                    Some(2),
                    None,
                ],
                "try_cast={try_cast}"
            );
        }
    }

    /// A clean integer string wider than 2^53 stays *exact* — the exact integer parser is
    /// preferred over the f64 fallback, which would lose precision. (`9007199254740993` is the
    /// first integer f64 cannot represent.)
    #[test]
    fn string_to_int_keeps_large_integers_exact() {
        let big = (1i64 << 53) + 1; // 9_007_199_254_740_993
        let src = strs(vec![Some("9007199254740993"), Some("9223372036854775807")]);
        let out = cast_expr(&src, &DataType::Int64, false).unwrap();
        assert_eq!(as_i64_opt(&out), vec![Some(big), Some(i64::MAX)]);
    }

    /// An unparseable, empty, non-finite, or out-of-range string is NULL under `TRY_CAST` and
    /// an error under strict `CAST` — matching DuckDB (`'inf'::BIGINT` and `'abc'::BIGINT`
    /// both error; `'1e19'::BIGINT` overflows). A clean value in the same batch still parses.
    #[test]
    fn string_to_int_rejects_unparseable_and_overflow() {
        // try_cast: bad rows NULL, the good row parses.
        let src = strs(vec![
            Some("abc"),
            Some(""),
            Some("inf"),
            Some("nan"),
            Some("1e19"), // overflows i64
            Some("42"),
        ]);
        let out = cast_expr(&src, &DataType::Int64, true).unwrap();
        assert_eq!(
            as_i64_opt(&out),
            vec![None, None, None, None, None, Some(42)]
        );
        // strict cast errors on any unparseable/out-of-range value.
        for bad in ["abc", "", "inf", "1e19"] {
            assert!(
                cast_expr(&strs(vec![Some(bad)]), &DataType::Int64, false).is_err(),
                "strict CAST('{bad}' AS BIGINT) must error"
            );
        }
        // A clean fractional string still parses under strict cast (no error).
        let ok = cast_expr(&strs(vec![Some("7.5")]), &DataType::Int64, false).unwrap();
        assert_eq!(as_i64_opt(&ok), vec![Some(8)]);
    }

    /// A narrower/unsigned target keeps DuckDB's range checking: `'300'` overflows `Int8`
    /// (NULL/try, error/strict) while an in-range fractional value rounds and fits.
    #[test]
    fn string_to_narrow_int_range_checks() {
        let src = strs(vec![Some("300"), Some("12.5"), Some("-5.5")]);
        let out = cast_expr(&src, &DataType::Int8, true).unwrap();
        let a = out.as_primitive::<Int8Type>();
        let got: Vec<Option<i8>> = (0..a.len())
            .map(|i| (!a.is_null(i)).then(|| a.value(i)))
            .collect();
        assert_eq!(got, vec![None, Some(13), Some(-6)]);
    }
}

#[cfg(test)]
mod float_to_string_tests {
    use super::*;
    use arrow::array::Float64Array;
    use arrow::datatypes::DataType;

    /// DuckDB renders a float NaN as `nan`, where arrow's formatter emits `NaN`; that one
    /// case is normalized. Every ordinary value keeps arrow's (DuckDB-matching)
    /// shortest-round-trip string, and nulls pass through.
    ///
    /// A negative zero keeps its sign. This test previously pinned `-0.0` → `"0.0"`, on the
    /// stated grounds that DuckDB does that — but DuckDB only renders `0.0` for a
    /// *constant-folded literal*; given a real `-0.0` in a column it emits `-0.0`, and so do
    /// Polars, Arrow and Python. The `-0.0`/`0.0` fold is a *key identity* rule (which rows
    /// are equal), not a display rule.
    #[test]
    fn float_to_string_normalizes_nan_and_keeps_signed_zero() {
        let src: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(f64::NAN),
            Some(-0.0),
            Some(0.0),
            Some(0.1),
            Some(-2.5),
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(100000000.0),
            None,
        ]));
        let out = cast_expr(&src, &DataType::Utf8, false).unwrap();
        let out = out.as_string::<i32>();
        let got: Vec<Option<&str>> = (0..out.len())
            .map(|i| (!out.is_null(i)).then(|| out.value(i)))
            .collect();
        assert_eq!(
            got,
            vec![
                Some("nan"),
                Some("-0.0"), // the sign survives; only NaN's spelling is normalized
                Some("0.0"),
                Some("0.1"),
                Some("-2.5"),
                Some("inf"),
                Some("-inf"),
                Some("100000000.0"),
                None,
            ]
        );
    }
}

#[cfg(test)]
mod fused_float_to_int_tests {
    use super::*;
    use arrow::datatypes::DataType;

    /// The general path, spelled out: round half-to-even, then arrow's checked cast.
    fn general(arr: &ArrayRef, target: &DataType, try_cast: bool) -> Result<ArrayRef, ArrowError> {
        let f = arr.as_primitive::<Float64Type>();
        let rounded: Float64Array = arrow::compute::kernels::arity::unary(f, f64::round_ties_even);
        let opts = CastOptions {
            safe: try_cast,
            ..Default::default()
        };
        cast_with_options(&(Arc::new(rounded) as ArrayRef), target, &opts)
    }

    /// Ties both ways, negatives, nulls and a sliced column are served and equal the general
    /// path; NaN, infinities and values at or past the target's range are declined, so the
    /// general path keeps the error (or the NULL of a `TRY_CAST`) it always produced.
    #[test]
    fn the_fused_cast_equals_round_then_cast_or_declines() {
        let served: ArrayRef = Arc::new(Float64Array::from(vec![
            Some(0.5),
            Some(1.5),
            Some(2.5),
            Some(-0.5),
            Some(-2.5),
            Some(-0.0),
            None,
            Some(123_456.499_999),
            Some(2_147_483_646.4),
            Some(-2_147_483_647.4),
        ]));
        for target in [DataType::Int32, DataType::Int64] {
            for arr in [served.clone(), served.slice(2, 6)] {
                let got = round_f64_to_int(&arr, &target).expect("served");
                assert_eq!(&got, &general(&arr, &target, false).unwrap(), "{target}");
                assert_eq!(&cast_expr(&arr, &target, false).unwrap(), &got);
            }
        }
        let edges = [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            2_147_483_647.0,
            -2_147_483_648.0,
            9.3e18,
            -9_223_372_036_854_775_808.0,
        ];
        for edge in edges {
            let arr: ArrayRef = Arc::new(Float64Array::from(vec![1.0, edge]));
            let target = if edge.abs() < 3e9 {
                DataType::Int32
            } else {
                DataType::Int64
            };
            assert!(
                round_f64_to_int(&arr, &target).is_none(),
                "{edge} must be the general path's"
            );
            for try_cast in [false, true] {
                let fast_or_general = cast_expr(&arr, &target, try_cast);
                match general(&arr, &target, try_cast) {
                    Ok(want) => assert_eq!(&fast_or_general.unwrap(), &want),
                    Err(_) => assert!(fast_or_general.is_err()),
                }
            }
        }
        // A NaN under a null slot declines too, and the general path ignores the slot.
        let masked: ArrayRef = Arc::new(Float64Array::new(
            vec![1.0, f64::NAN].into(),
            Some(vec![true, false].into()),
        ));
        assert!(round_f64_to_int(&masked, &DataType::Int64).is_none());
        let out = cast_expr(&masked, &DataType::Int64, false).unwrap();
        assert_eq!(out.null_count(), 1);
    }

    /// Narrowing an `Int64` column that fits is served and equals arrow's checked cast, sliced
    /// or not; one that does not fit -- even only under a null -- is declined, so arrow keeps
    /// the error (or `TRY_CAST`'s NULL).
    #[test]
    fn integer_narrowing_equals_arrows_checked_cast_or_declines() {
        use arrow::array::Int64Array;
        let fits: ArrayRef = Arc::new(Int64Array::from(vec![
            Some(0),
            Some(-1),
            None,
            Some(i64::from(i32::MAX)),
            Some(i64::from(i32::MIN)),
            Some(42),
        ]));
        for arr in [fits.clone(), fits.slice(1, 4)] {
            let got = narrow_int(&arr, &DataType::Int32).expect("served");
            let opts = CastOptions {
                safe: false,
                ..Default::default()
            };
            assert_eq!(
                &got,
                &cast_with_options(&arr, &DataType::Int32, &opts).unwrap()
            );
        }
        assert!(narrow_int(&fits, &DataType::Int16).is_none());
        let small: ArrayRef = Arc::new(Int64Array::from(vec![-128, 127, 0]));
        assert_eq!(
            &narrow_int(&small, &DataType::Int8).unwrap(),
            &cast_with_options(&small, &DataType::Int8, &CastOptions::default()).unwrap()
        );
        let over: ArrayRef = Arc::new(Int64Array::from(vec![1, i64::from(i32::MAX) + 1]));
        assert!(narrow_int(&over, &DataType::Int32).is_none());
        assert!(cast_expr(&over, &DataType::Int32, false).is_err());
        assert_eq!(
            cast_expr(&over, &DataType::Int32, true)
                .unwrap()
                .null_count(),
            1
        );
        let masked: ArrayRef = Arc::new(Int64Array::new(
            vec![1, i64::MAX].into(),
            Some(vec![true, false].into()),
        ));
        assert!(narrow_int(&masked, &DataType::Int32).is_none());
        assert_eq!(
            cast_expr(&masked, &DataType::Int32, false)
                .unwrap()
                .null_count(),
            1
        );
    }
}

#[cfg(test)]
mod decimal_to_f64_tests {
    use super::*;
    use arrow::array::Decimal128Array;
    use arrow::datatypes::DataType;

    /// Arrow's own kernel is the oracle: the fast path must give the same bits, not merely
    /// close values, on both sides of the `i64` boundary it switches at.
    #[test]
    fn decimal_to_double_is_bit_identical_to_the_arrow_kernel() {
        let mut values: Vec<Option<i128>> = vec![
            Some(0),
            Some(1),
            Some(-1),
            Some(5),
            Some(177_500),
            Some(-12_345),
            Some(i128::from(i64::MAX)),
            Some(i128::from(i64::MIN)),
            Some(i128::from(i64::MAX) + 1),
            Some(i128::from(i64::MIN) - 1),
            Some((1i128 << 53) + 1),
            Some(-(1i128 << 53) - 1),
            Some(10i128.pow(37) + 12_345),
            None,
        ];
        let mut x: i128 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..2000 {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            values.push(Some(x % 10i128.pow(18)));
            values.push(Some(x >> 20));
        }
        // The conversion takes its one-instruction loop only when every value of the array fits
        // an `i64`, so the values are checked twice: all of them, which holds some that do not
        // fit, and the ones that fit alone, which is the array the fast loop converts.
        let narrow: Vec<Option<i128>> = values
            .iter()
            .copied()
            .filter(|v| v.is_none_or(|x| i64::try_from(x).is_ok()))
            .collect();
        let cases = [(18, 0), (18, 2), (18, 7), (38, 2), (38, 10), (38, 0)];
        for (values, (precision, scale)) in [&values, &narrow]
            .into_iter()
            .flat_map(|v| cases.into_iter().map(move |c| (v, c)))
        {
            let arr: ArrayRef = Arc::new(
                Decimal128Array::from(values.clone())
                    .with_precision_and_scale(precision, scale)
                    .unwrap(),
            );
            let fast = cast_expr(&arr, &DataType::Float64, false).unwrap();
            let opts = CastOptions::default();
            let kernel = cast_with_options(&arr, &DataType::Float64, &opts).unwrap();
            let (fast, kernel) = (
                fast.as_primitive::<Float64Type>(),
                kernel.as_primitive::<Float64Type>(),
            );
            assert_eq!(fast.nulls(), kernel.nulls());
            for (i, value) in values.iter().enumerate() {
                if fast.is_valid(i) {
                    assert_eq!(
                        fast.value(i).to_bits(),
                        kernel.value(i).to_bits(),
                        "decimal({precision},{scale}) value {value:?}"
                    );
                }
            }
        }
    }
}
