//! The array constructor, `[e0, e1, …]`: one list per row out of one column per element.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::DataType;

use crate::{Expr, ExprError};

/// Evaluate an array literal `[e0, e1, …]`: each row becomes a `List` whose values
/// are the per-row element values. Elements are coerced to a common type (Utf8 if
/// any is string, else Float64 if any is floating, else the first element's type).
pub(crate) fn eval_array(elements: &[Expr], batch: &RecordBatch) -> Result<ArrayRef, ExprError> {
    use arrow::array::{new_empty_array, Array, ListArray};
    use arrow::buffer::OffsetBuffer;
    use arrow::compute::interleave;
    use arrow::datatypes::Field;

    let n_rows = batch.num_rows();
    let raw: Vec<ArrayRef> = elements
        .iter()
        .map(|e| e.eval(batch))
        .collect::<Result<_, _>>()?;
    let elem_ty = array_common_type(&raw);
    let cols: Vec<ArrayRef> = raw
        .iter()
        .map(|a| cast(a, &elem_ty))
        .collect::<Result<_, _>>()?;

    let n_elem = cols.len();
    let child: ArrayRef = if n_elem == 0 {
        new_empty_array(&elem_ty)
    } else if let Some(values) = interleave_numbers(&cols, &elem_ty, n_rows) {
        values
    } else {
        let refs: Vec<&dyn Array> = cols.iter().map(|a| a.as_ref()).collect();
        let mut idx = Vec::with_capacity(n_rows * n_elem);
        for row in 0..n_rows {
            for el in 0..n_elem {
                idx.push((el, row));
            }
        }
        interleave(&refs, &idx)?
    };
    let offsets = OffsetBuffer::from_lengths((0..n_rows).map(|_| n_elem));
    let field = Arc::new(Field::new("item", elem_ty, true));
    Ok(Arc::new(ListArray::new(field, offsets, child, None)))
}

/// `cols` woven row by row (`c0[0], c1[0], …, c0[1], …`), or `None` unless they are numbers.
///
/// What `interleave` computes, written straight into place. `interleave` takes a 16-byte
/// address per element, which for a list of numbers is twice the size of the data it moves.
fn interleave_numbers(cols: &[ArrayRef], ty: &DataType, n_rows: usize) -> Option<ArrayRef> {
    use arrow::array::{downcast_primitive, Array, ArrowPrimitiveType, AsArray, PrimitiveArray};
    use arrow::buffer::{BooleanBuffer, NullBuffer};

    fn weave<T: ArrowPrimitiveType>(cols: &[ArrayRef], ty: &DataType, n_rows: usize) -> ArrayRef {
        let width = cols.len();
        let mut out = vec![T::Native::default(); n_rows * width];
        for (at, col) in cols.iter().enumerate() {
            let values = col.as_primitive::<T>().values();
            for (row, &v) in out.chunks_exact_mut(width).zip(values) {
                row[at] = v;
            }
        }
        let nulls = cols.iter().any(|c| c.null_count() > 0).then(|| {
            NullBuffer::new(BooleanBuffer::collect_bool(out.len(), |i| {
                cols[i % width].is_valid(i / width)
            }))
        });
        Arc::new(PrimitiveArray::<T>::new(out.into(), nulls).with_data_type(ty.clone()))
    }
    macro_rules! weave_as {
        ($t:ty, $cols:ident, $ty:ident, $n:ident) => {
            Some(weave::<$t>($cols, $ty, $n))
        };
    }
    downcast_primitive! {
        ty => (weave_as, cols, ty, n_rows),
        _ => None
    }
}

/// The common element type for an array literal: Utf8 dominates, then Float64,
/// else the first element's type (Int64 for an empty literal).
fn array_common_type(arrays: &[ArrayRef]) -> DataType {
    let mut ty = arrays
        .first()
        .map_or(DataType::Int64, |a| a.data_type().clone());
    for a in arrays.iter().skip(1) {
        ty = match (&ty, a.data_type()) {
            (DataType::Utf8, _) | (_, DataType::Utf8) => DataType::Utf8,
            (DataType::Float64, _) | (_, DataType::Float64) => DataType::Float64,
            _ => ty,
        };
    }
    ty
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The direct weave is `interleave`, values and validity, for each kind of number, with
    /// and without nulls, and it leaves other types to `interleave`.
    #[test]
    fn weaving_numbers_matches_interleave() {
        use arrow::array::{Float64Array, Int64Array, StringArray, TimestampMicrosecondArray};
        let ints = |shift: i64, nulls: bool| -> Vec<Option<i64>> {
            (0..100)
                .map(|i| (!nulls || i % 7 != shift % 7).then_some(i * 3 + shift))
                .collect()
        };
        let columns = |nulls: bool| -> Vec<Vec<ArrayRef>> {
            let each = |make: &dyn Fn(Vec<Option<i64>>) -> ArrayRef| -> Vec<ArrayRef> {
                // Only some of the columns carry nulls, so the mask is not one column's.
                (0..5).map(|s| make(ints(s, nulls && s % 2 == 0))).collect()
            };
            vec![
                each(&|v| Arc::new(Int64Array::from(v))),
                each(&|v| {
                    Arc::new(Float64Array::from_iter(
                        v.into_iter().map(|x| x.map(|x| x as f64 / 2.0)),
                    ))
                }),
                each(&|v| Arc::new(TimestampMicrosecondArray::from(v).with_timezone("UTC"))),
            ]
        };
        for cols in columns(false).into_iter().chain(columns(true)) {
            let refs: Vec<&dyn Array> = cols.iter().map(|c| c.as_ref()).collect();
            let at: Vec<(usize, usize)> = (0..100)
                .flat_map(|row| (0..5).map(move |c| (c, row)))
                .collect();
            let want = arrow::compute::interleave(&refs, &at).unwrap();
            let got = interleave_numbers(&cols, cols[0].data_type(), 100).unwrap();
            assert_eq!(&got, &want);
        }
        let text: ArrayRef = Arc::new(StringArray::from(vec!["a"]));
        assert!(interleave_numbers(&[text], &DataType::Utf8, 1).is_none());
    }
}
