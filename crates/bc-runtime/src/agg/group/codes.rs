//! Group a dictionary-typed key on its codes, and report its groups by value.
//!
//! A dictionary column already names each row's value by an integer code, so two rows share a
//! value exactly when they share a code, provided the dictionary holds each value once and no
//! null. Grouping on the codes then gives the groups grouping the values gives, in the same
//! first-seen order, and takes the integer paths where the strings would take the row-encoded
//! one: two dictionary keys used to fall through to the `RowConverter`. Each group's key is
//! reported decoded, by looking its code up in the dictionary, so the output is what the decoded
//! column would have produced.

use arrow::array::{Array, ArrayRef, AsArray};
use arrow::compute::{cast, take};
use arrow::datatypes::DataType;

use crate::error::RuntimeError;

/// Key columns to group on, and for each the dictionary values its codes index, if it is coded.
pub(crate) type Encoded = (Vec<ArrayRef>, Vec<Option<ArrayRef>>);

/// `keys` with every dictionary-typed column replaced by its codes as `Int64` (or by its decoded
/// values, for a dictionary holding a value twice or a null), and for each column the dictionary
/// values its codes index; `None` when no column is a dictionary.
pub(crate) fn encode(keys: &[ArrayRef]) -> Result<Option<Encoded>, RuntimeError> {
    if !keys
        .iter()
        .any(|k| matches!(k.data_type(), DataType::Dictionary(..)))
    {
        return Ok(None);
    }
    let mut coded = Vec::with_capacity(keys.len());
    let mut values = Vec::with_capacity(keys.len());
    for key in keys {
        let DataType::Dictionary(_, value_type) = key.data_type() else {
            coded.push(key.clone());
            values.push(None);
            continue;
        };
        let dict = key.as_any_dictionary();
        let dict_values = dict.values();
        if dict_values.null_count() == 0 && super::assign::values_are_distinct(dict_values)? {
            coded.push(cast(dict.keys(), &DataType::Int64)?);
            values.push(Some(dict_values.clone()));
        } else {
            coded.push(cast(key, value_type)?);
            values.push(None);
        }
    }
    Ok(Some((coded, values)))
}

/// The group-key `columns` of a grouping over [`encode`]'s output, each coded column looked up
/// in its dictionary `values`.
pub(crate) fn decode(
    columns: Vec<ArrayRef>,
    values: &[Option<ArrayRef>],
) -> Result<Vec<ArrayRef>, RuntimeError> {
    columns
        .into_iter()
        .zip(values)
        .map(|(column, values)| match values {
            Some(values) => Ok(take(
                values.as_ref(),
                column.as_primitive::<arrow::datatypes::Int64Type>(),
                None,
            )?),
            None => Ok(column),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{
        BooleanArray, DictionaryArray, Float64Array, Int32Array, Int64Array, StringArray,
    };
    use arrow::datatypes::Int32Type;

    use super::*;
    use crate::agg::{partial, partial_masked, AggCall, AggFunc, Partial};

    const ROWS: usize = 4_000;

    struct Lcg(u64);

    impl Lcg {
        fn below(&mut self, n: u64) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) % n
        }
    }

    /// A dictionary column over `values`, every ninth key null.
    fn dict(rng: &mut Lcg, values: Vec<Option<&str>>) -> ArrayRef {
        let n = values.len() as u64;
        let keys =
            Int32Array::from_iter((0..ROWS).map(|i| (i % 9 != 4).then(|| rng.below(n) as i32)));
        Arc::new(
            DictionaryArray::<Int32Type>::try_new(keys, Arc::new(StringArray::from(values)))
                .unwrap(),
        )
    }

    fn decoded(keys: &[ArrayRef]) -> Vec<ArrayRef> {
        keys.iter()
            .map(|k| match k.data_type() {
                DataType::Dictionary(_, v) => cast(k, v).unwrap(),
                _ => k.clone(),
            })
            .collect()
    }

    fn shown(p: &Partial) -> String {
        format!("{:?} {:?}", p.group_columns, p.states)
    }

    /// Grouping on a dictionary key's codes gives what grouping its decoded values gives, as
    /// `partial` and as `partial_masked`: the same groups in the same order, reported by the same
    /// values with the decoded type, and the same states. That holds for a well-formed dictionary,
    /// one holding a value twice, one holding a null (both decoded rather than coded), next to
    /// another dictionary or an integer, and alone.
    #[test]
    fn a_dictionary_key_groups_as_its_decoded_values_do() {
        let mut rng = Lcg(3);
        let flags = || vec![Some("A"), Some("N"), Some("R")];
        let keys: Vec<(&str, Vec<ArrayRef>)> = vec![
            (
                "two dictionaries",
                vec![
                    dict(&mut rng, flags()),
                    dict(&mut rng, vec![Some("F"), Some("O")]),
                ],
            ),
            (
                "a repeated value",
                vec![
                    dict(&mut rng, vec![Some("A"), Some("A"), Some("R")]),
                    dict(&mut rng, flags()),
                ],
            ),
            (
                "a null value",
                vec![
                    dict(&mut rng, vec![Some("A"), None, Some("R")]),
                    dict(&mut rng, flags()),
                ],
            ),
            (
                "dictionary and int",
                vec![
                    dict(&mut rng, flags()),
                    Arc::new(Int64Array::from_iter_values(
                        (0..ROWS).map(|i| (i % 5) as i64),
                    )),
                ],
            ),
            ("one dictionary", vec![dict(&mut rng, flags())]),
        ];
        let calls = vec![
            AggCall::new(
                AggFunc::Sum,
                Some(Arc::new(Float64Array::from_iter_values(
                    (0..ROWS).map(|i| (i % 11) as f64),
                ))),
            ),
            AggCall::new(AggFunc::CountStar, None),
            AggCall::new(
                AggFunc::CountDistinct,
                Some(Arc::new(Int64Array::from_iter_values(
                    (0..ROWS).map(|i| (i % 13) as i64),
                ))),
            ),
        ];
        let keep: BooleanArray = (0..ROWS).map(|_| Some(rng.below(100) < 95)).collect();
        for (name, key) in &keys {
            let plain = decoded(key);
            assert!(plain
                .iter()
                .all(|k| !matches!(k.data_type(), DataType::Dictionary(..))));
            let got = partial(key, &calls, ROWS).unwrap();
            let want = partial(&plain, &calls, ROWS).unwrap();
            assert_eq!(shown(&got), shown(&want), "{name}, partial");
            let got = partial_masked(key, &calls, ROWS, &keep).unwrap();
            let want = partial_masked(&plain, &calls, ROWS, &keep).unwrap();
            assert_eq!(shown(&got), shown(&want), "{name}, partial_masked");
        }
    }
}
