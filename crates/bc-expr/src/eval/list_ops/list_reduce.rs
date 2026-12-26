//! Per-row numeric transforms over a `List` row for `eval/list/mod.rs` (`normalize`, `softmax`,
//! `log_softmax`, `arg_sort`, `cum_sum`, `diff`, `entropy`). Most map a `List`/tensor row to a
//! new list of the same length; `entropy` reduces the row to one number. All cast the child to
//! `Float64` first. Split out of `list.rs` to keep that file inside its size budget; the null
//! contract (null row → null; null element preserved) is uniform.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, AsArray, Float64Builder, GenericListArray, Int64Builder, ListBuilder,
    UInt32Array,
};
use arrow::compute::cast;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float64Type};

use crate::ExprError;

/// The `Float64` view of the list's child plus its offsets — the shared setup for every op.
fn f64_child(list: &GenericListArray<i32>) -> Result<(ArrayRef, Vec<usize>), ExprError> {
    let child = cast(list.values(), &DataType::Float64)?;
    let offsets = list.value_offsets().iter().map(|&o| o as usize).collect();
    Ok((child, offsets))
}

/// L2-normalize each row to unit length: `xᵢ / sqrt(Σ xⱼ²)`. Zero vector → zeros.
pub(crate) fn normalize(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Float64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let norm = (s..e)
            .filter(|&k| f.is_valid(k))
            .map(|k| f.value(k) * f.value(k))
            .sum::<f64>()
            .sqrt();
        let vb = b.values();
        for k in s..e {
            if f.is_valid(k) {
                vb.append_value(if norm > 0.0 { f.value(k) / norm } else { 0.0 });
            } else {
                vb.append_null();
            }
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// Numerically-stable softmax per row: `exp(xᵢ − max) / Σ exp(xⱼ − max)`.
pub(crate) fn softmax(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Float64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let max = (s..e)
            .filter(|&k| f.is_valid(k))
            .map(|k| f.value(k))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = (s..e)
            .filter(|&k| f.is_valid(k))
            .map(|k| (f.value(k) - max).exp())
            .sum();
        let vb = b.values();
        for k in s..e {
            if f.is_valid(k) {
                vb.append_value(if sum > 0.0 {
                    (f.value(k) - max).exp() / sum
                } else {
                    0.0
                });
            } else {
                vb.append_null();
            }
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// The 0-based indices that sort each row ascending (stable; nulls placed last).
pub(crate) fn arg_sort(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Int64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let mut valid: Vec<usize> = (s..e).filter(|&k| f.is_valid(k)).collect();
        let nulls: Vec<usize> = (s..e).filter(|&k| !f.is_valid(k)).collect();
        valid.sort_by(|&a, &c| f.value(a).total_cmp(&f.value(c)));
        let vb = b.values();
        for k in valid.into_iter().chain(nulls) {
            vb.append_value((k - s) as i64);
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// Cumulative sum per row (element `i` = `Σ_{j≤i} xⱼ`); a null element stays null and the
/// running total continues.
pub(crate) fn cum_sum(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Float64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let mut running = 0f64;
        let vb = b.values();
        for k in s..e {
            if f.is_valid(k) {
                running += f.value(k);
                vb.append_value(running);
            } else {
                vb.append_null();
            }
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// First difference per row: element `i` is `xᵢ − xᵢ₋₁`, element 0 null. A null at
/// either neighbor makes that difference null (Polars `list.diff`). Same length out.
pub(crate) fn diff(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    // An integer list differences in integers. Through Float64 every delta past 2^53 was
    // rounded and the element type became a float where Polars (the function's source)
    // keeps the integer; wrapping subtraction is the engine's scalar `-` convention.
    // `UInt64` has no exact Int64 view, so it keeps the float path.
    let child_type = list.values().data_type();
    if child_type.is_integer() && !matches!(child_type, DataType::UInt64) {
        let child = cast(list.values(), &DataType::Int64)?;
        let v = child.as_primitive::<arrow::datatypes::Int64Type>();
        let off = list.value_offsets();
        let mut b = ListBuilder::new(Int64Builder::new());
        for i in 0..list.len() {
            if list.is_null(i) {
                b.append_null();
                continue;
            }
            let (s, e) = (off[i] as usize, off[i + 1] as usize);
            let vb = b.values();
            for k in s..e {
                if k == s || !v.is_valid(k) || !v.is_valid(k - 1) {
                    vb.append_null();
                } else {
                    vb.append_value(v.value(k).wrapping_sub(v.value(k - 1)));
                }
            }
            b.append(true);
        }
        return Ok(Arc::new(b.finish()));
    }
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Float64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let vb = b.values();
        for k in s..e {
            if k == s || !f.is_valid(k) || !f.is_valid(k - 1) {
                vb.append_null();
            } else {
                vb.append_value(f.value(k) - f.value(k - 1));
            }
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// `log_softmax` — `xᵢ − max − ln Σ exp(xⱼ − max)`, the log-domain sibling of `softmax`.
///
/// Computed in the log domain rather than as `softmax(...).ln()`: a probability that
/// underflows to 0 in the linear form gives `-inf` there, while here it stays a large
/// negative finite number, which is the whole reason a training or scoring pipeline reads
/// log-probabilities instead of probabilities.
pub(crate) fn log_softmax(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = ListBuilder::new(Float64Builder::new());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let max = (s..e)
            .filter(|&k| f.is_valid(k))
            .map(|k| f.value(k))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = (s..e)
            .filter(|&k| f.is_valid(k))
            .map(|k| (f.value(k) - max).exp())
            .sum();
        let log_sum = sum.ln();
        let vb = b.values();
        for k in s..e {
            if f.is_valid(k) {
                vb.append_value(f.value(k) - max - log_sum);
            } else {
                vb.append_null();
            }
        }
        b.append(true);
    }
    Ok(Arc::new(b.finish()))
}

/// Shannon entropy in **nats** of each row read as a distribution: `−Σ pᵢ ln pᵢ`.
///
/// The row is normalized by its own sum first, so it works on a probability vector, a raw
/// count vector, or an unnormalized weight vector alike. A zero or negative total has no
/// distribution to measure and yields null; a non-positive element is skipped, since
/// `p ln p` is undefined there and treating it as zero is the convention.
///
/// This is the per-row uncertainty of a classifier's output or an attention distribution:
/// 0 when all the mass is on one outcome, `ln n` when it is spread evenly over `n`.
pub(crate) fn entropy(list: &GenericListArray<i32>) -> Result<ArrayRef, ExprError> {
    let (child, off) = f64_child(list)?;
    let f = child.as_primitive::<Float64Type>();
    let mut b = Float64Builder::with_capacity(list.len());
    for i in 0..list.len() {
        if list.is_null(i) {
            b.append_null();
            continue;
        }
        let (s, e) = (off[i], off[i + 1]);
        let total: f64 = (s..e)
            .filter(|&k| f.is_valid(k) && f.value(k) > 0.0)
            .map(|k| f.value(k))
            .sum();
        // NaN totals fall here too: a row that cannot be normalized has no distribution.
        if total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            b.append_null();
            continue;
        }
        let h: f64 = (s..e)
            .filter(|&k| f.is_valid(k) && f.value(k) > 0.0)
            .map(|k| {
                let p = f.value(k) / total;
                -p * p.ln()
            })
            .sum();
        // `-p ln p` is `-0.0` when p is 1, so a perfectly certain row would otherwise report
        // `-0.0`. Adding zero folds it to `0.0`, which is what a reader expects to see and
        // what `== 0.0` comparisons downstream already assume.
        b.append_value(h + 0.0);
    }
    Ok(Arc::new(b.finish()))
}

/// `min`/`max` over a **non-float** list child: gather the exact extreme element per row.
///
/// DuckDB's `list_min`/`list_max` are defined on every comparable type and return the *exact*
/// element. Casting the child to `Float64` — the shared path every other reduction in this
/// module takes — both nulled non-numeric elements (`list.min(['apple'])` → null) and lost
/// integer precision above 2^53 (`list.min([2^53+1, 2^53+2])` → 2^53, a value not even in the
/// list). Floats keep the numeric path, whose NaN / total-order semantics are well-tested.
///
/// The result is one of the three places a list *element* becomes a top-level column, so a
/// narrow integer widens here rather than at the FFI boundary — see
/// [`super::gather::widened_element`].
///
/// `offsets` is the caller's already-materialized offset slice; a null row and an empty row
/// both yield null, and null elements are ignored rather than propagated.
pub(crate) fn order_reduce(
    list: &GenericListArray<i32>,
    offsets: &[i32],
    want_min: bool,
) -> Result<ArrayRef, ExprError> {
    use arrow::compute::take;

    let child = list.values();
    let take_idx = match scanned_extremes(child, list, offsets, want_min) {
        Some(idx) => idx,
        None => sorted_extremes(child, list, offsets, want_min),
    };
    super::gather::widened_element(take(child.as_ref(), &take_idx, None)?)
}

/// Each row's extreme element for a primitive child whose native order is its sort order, read
/// straight off the value buffer; `None` for any other child, which [`sorted_extremes`] takes.
///
/// Sorting every row to read one end of it cost a slice, an index array and a sort per row:
/// on `list.max()` over TPC-H sf1's 1.5M per-order quantity lists, arrow's sort was 21% of the
/// samples and the per-row allocations about as much again. A scan picks an element of the same
/// value, so `take` gathers the same result.
fn scanned_extremes(
    child: &ArrayRef,
    list: &GenericListArray<i32>,
    offsets: &[i32],
    want_min: bool,
) -> Option<UInt32Array> {
    use arrow::datatypes::{
        Date32Type, Date64Type, Decimal128Type, DurationMicrosecondType, DurationMillisecondType,
        DurationNanosecondType, DurationSecondType, Int16Type, Int32Type, Int64Type, Int8Type,
        Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
        TimeUnit, TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
        TimestampSecondType, UInt16Type, UInt32Type, UInt64Type, UInt8Type,
    };
    use TimeUnit::{Microsecond, Millisecond, Nanosecond, Second};
    macro_rules! scan {
        ($t:ty) => {
            Some(scan_extremes::<$t>(child, list, offsets, want_min))
        };
    }
    match child.data_type() {
        DataType::Int8 => scan!(Int8Type),
        DataType::Int16 => scan!(Int16Type),
        DataType::Int32 => scan!(Int32Type),
        DataType::Int64 => scan!(Int64Type),
        DataType::UInt8 => scan!(UInt8Type),
        DataType::UInt16 => scan!(UInt16Type),
        DataType::UInt32 => scan!(UInt32Type),
        DataType::UInt64 => scan!(UInt64Type),
        DataType::Date32 => scan!(Date32Type),
        DataType::Date64 => scan!(Date64Type),
        DataType::Decimal128(_, _) => scan!(Decimal128Type),
        DataType::Timestamp(Second, _) => scan!(TimestampSecondType),
        DataType::Timestamp(Millisecond, _) => scan!(TimestampMillisecondType),
        DataType::Timestamp(Microsecond, _) => scan!(TimestampMicrosecondType),
        DataType::Timestamp(Nanosecond, _) => scan!(TimestampNanosecondType),
        DataType::Time32(Second) => scan!(Time32SecondType),
        DataType::Time32(Millisecond) => scan!(Time32MillisecondType),
        DataType::Time64(Microsecond) => scan!(Time64MicrosecondType),
        DataType::Time64(Nanosecond) => scan!(Time64NanosecondType),
        DataType::Duration(Second) => scan!(DurationSecondType),
        DataType::Duration(Millisecond) => scan!(DurationMillisecondType),
        DataType::Duration(Microsecond) => scan!(DurationMicrosecondType),
        DataType::Duration(Nanosecond) => scan!(DurationNanosecondType),
        _ => None,
    }
}

fn scan_extremes<T: ArrowPrimitiveType>(
    child: &ArrayRef,
    list: &GenericListArray<i32>,
    offsets: &[i32],
    want_min: bool,
) -> UInt32Array
where
    T::Native: Ord,
{
    let child = child.as_primitive::<T>();
    let values = child.values();
    let nulls = child.nulls();
    let beats = |a: T::Native, b: T::Native| if want_min { a < b } else { a > b };
    (0..list.len())
        .map(|i| {
            if list.is_null(i) {
                return None;
            }
            let mut best: Option<usize> = None;
            for k in offsets[i] as usize..offsets[i + 1] as usize {
                if nulls.is_some_and(|n| n.is_null(k)) {
                    continue;
                }
                if best.is_none_or(|b| beats(values[k], values[b])) {
                    best = Some(k);
                }
            }
            best.map(|k| k as u32)
        })
        .collect()
}

/// Each row's extreme element for any orderable child, by sorting the row: ascending with
/// nulls last, so the non-null values occupy the front in value order — min is the first
/// non-null, max the last.
fn sorted_extremes(
    child: &ArrayRef,
    list: &GenericListArray<i32>,
    offsets: &[i32],
    want_min: bool,
) -> UInt32Array {
    use arrow::compute::{sort_to_indices, SortOptions};

    let opts = SortOptions {
        descending: false,
        nulls_first: false,
    };
    (0..list.len())
        .map(|i| {
            if list.is_null(i) {
                return None;
            }
            let (s, e) = (offsets[i] as usize, offsets[i + 1] as usize);
            if e == s {
                return None;
            }
            let slice = child.slice(s, e - s);
            let ord = sort_to_indices(&slice, Some(opts), None).ok()?;
            let mut valid = ord
                .values()
                .iter()
                .map(|&l| s as u32 + l)
                .filter(|&g| child.is_valid(g as usize));
            if want_min {
                valid.next()
            } else {
                valid.next_back()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Date32Array, Decimal128Array, Int32Array, Int64Array, UInt64Array};
    use arrow::buffer::{NullBuffer, OffsetBuffer};
    use arrow::datatypes::Field;

    /// Lists of 0-6 elements over `child`, some rows null: the shapes both paths must agree on.
    fn lists_over(child: ArrayRef) -> GenericListArray<i32> {
        let n = child.len();
        let mut offsets = vec![0i32];
        let mut seed = 0x9e37_79b9u32;
        while (*offsets.last().unwrap() as usize) < n {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let len = (seed >> 24) as usize % 7;
            offsets.push((*offsets.last().unwrap() as usize + len).min(n) as i32);
        }
        let rows = offsets.len() - 1;
        let valid: NullBuffer = (0..rows).map(|r| r % 9 != 4).collect();
        let field = Arc::new(Field::new("item", child.data_type().clone(), true));
        GenericListArray::new(field, OffsetBuffer::new(offsets.into()), child, Some(valid))
    }

    /// Element `i`: a pseudo-random value, null every seventh, with repeats so rows tie.
    fn sample(n: usize) -> Vec<Option<i64>> {
        let mut seed = 12_345u64;
        (0..n)
            .map(|i| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (i % 7 != 3).then_some((seed >> 40) as i64 % 41 - 20)
            })
            .collect()
    }

    #[test]
    fn scanning_picks_what_sorting_picks() {
        let v = sample(4_000);
        let children: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(v.clone())),
            Arc::new(Int32Array::from_iter(v.iter().map(|x| x.map(|x| x as i32)))),
            Arc::new(UInt64Array::from_iter(
                v.iter().map(|x| x.map(|x| x.unsigned_abs() * 3)),
            )),
            Arc::new(Date32Array::from_iter(
                v.iter().map(|x| x.map(|x| x as i32 + 19_000)),
            )),
            Arc::new(
                Decimal128Array::from_iter(v.iter().map(|x| x.map(|x| i128::from(x) * 1_000)))
                    .with_precision_and_scale(12, 3)
                    .unwrap(),
            ),
        ];
        for child in children {
            let list = lists_over(child.clone());
            let offsets = list.value_offsets().to_vec();
            for want_min in [true, false] {
                let scanned = scanned_extremes(&child, &list, &offsets, want_min).unwrap();
                let sorted = sorted_extremes(&child, &list, &offsets, want_min);
                let got = arrow::compute::take(child.as_ref(), &scanned, None).unwrap();
                let want = arrow::compute::take(child.as_ref(), &sorted, None).unwrap();
                assert_eq!(&got, &want, "{} min={want_min}", child.data_type());
                assert!(
                    want.null_count() > 0,
                    "the case must hold null and empty rows"
                );
            }
        }
    }

    #[test]
    fn a_child_whose_order_is_not_its_native_order_is_sorted() {
        let child: ArrayRef = Arc::new(arrow::array::StringArray::from(vec!["b", "a"]));
        let list = lists_over(child.clone());
        let offsets = list.value_offsets().to_vec();
        assert!(scanned_extremes(&child, &list, &offsets, true).is_none());
    }
}
