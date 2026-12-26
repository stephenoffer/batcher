//! `lag`/`lead` over numbers, written straight into place.
//!
//! The general value window names a source row for every output row and then gathers through
//! that index. A shift needs no index: within an ordered partition each row takes the value a
//! fixed distance away, and only the rows near one end have none.

use std::sync::Arc;

use arrow::array::{downcast_primitive, Array, ArrayRef, ArrowPrimitiveType, AsArray};
use arrow::array::{BooleanBufferBuilder, PrimitiveArray};
use arrow::buffer::NullBuffer;
use arrow::datatypes::DataType;

/// Each row's value `ahead` rows further on in its ordered partition (behind, when negative),
/// null where the partition ends first. `None` unless `values` is a number or a temporal.
pub(crate) fn shift_numbers(
    ordered: &[Vec<usize>],
    values: &ArrayRef,
    ahead: i64,
) -> Option<ArrayRef> {
    macro_rules! shift_as {
        ($t:ty, $ordered:ident, $values:ident, $ahead:ident) => {
            Some(shift::<$t>($ordered, $values, $ahead))
        };
    }
    let ty: &DataType = values.data_type();
    downcast_primitive! {
        ty => (shift_as, ordered, values, ahead),
        _ => None
    }
}

fn shift<T: ArrowPrimitiveType>(ordered: &[Vec<usize>], values: &ArrayRef, ahead: i64) -> ArrayRef {
    let input = values.as_primitive::<T>();
    let numbers = input.values();
    let mut out = vec![T::Native::default(); input.len()];
    let mut valid = BooleanBufferBuilder::new(input.len());
    valid.append_n(input.len(), false);
    let distance = usize::try_from(ahead.unsigned_abs()).unwrap_or(usize::MAX);
    for part in ordered {
        let Some(kept) = part.len().checked_sub(distance) else {
            continue; // The whole partition is shorter than the shift.
        };
        let (near, far) = (&part[..kept], &part[distance..]);
        let (to, from) = if ahead >= 0 { (near, far) } else { (far, near) };
        for (&row, &source) in to.iter().zip(from) {
            if input.is_valid(source) {
                out[row] = numbers[source];
                valid.set_bit(row, true);
            }
        }
    }
    let nulls = NullBuffer::new(valid.finish());
    let nulls = (nulls.null_count() > 0).then_some(nulls);
    Arc::new(PrimitiveArray::<T>::new(out.into(), nulls).with_data_type(values.data_type().clone()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray, TimestampMicrosecondArray};

    /// Against the definition, for every distance around the partition sizes and past both
    /// ends of the integer range, over scattered partitions of a nullable column.
    #[test]
    fn a_shift_is_the_value_a_fixed_distance_along_the_partition() {
        let ordered = vec![vec![4, 0, 7, 2], vec![1], vec![6, 3, 5], vec![]];
        let input: Vec<Option<i64>> = (0..8).map(|i| (i != 7).then_some(i * 10)).collect();
        let ints: ArrayRef = Arc::new(Int64Array::from(input.clone()));
        let times: ArrayRef =
            Arc::new(TimestampMicrosecondArray::from(input.clone()).with_timezone("UTC"));
        for ahead in [-5, -4, -3, -1, 0, 1, 2, 3, 4, i64::MIN, i64::MAX] {
            let mut want = vec![None; 8];
            for part in &ordered {
                for (pos, &row) in part.iter().enumerate() {
                    want[row] = (pos as i64)
                        .checked_add(ahead)
                        .and_then(|p| usize::try_from(p).ok())
                        .and_then(|p| part.get(p))
                        .and_then(|&source| input[source]);
                }
            }
            let got = shift_numbers(&ordered, &ints, ahead).unwrap();
            assert_eq!(
                got.as_primitive(),
                &Int64Array::from(want.clone()),
                "{ahead}"
            );
            let got = shift_numbers(&ordered, &times, ahead).unwrap();
            let want: ArrayRef =
                Arc::new(TimestampMicrosecondArray::from(want).with_timezone("UTC"));
            assert_eq!(&got, &want, "{ahead}");
        }
        let text: ArrayRef = Arc::new(StringArray::from(vec!["a"; 8]));
        assert!(shift_numbers(&ordered, &text, 1).is_none());
    }
}
