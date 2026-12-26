//! Group a dictionary-typed key on its codes, and report its groups by value.
//!
//! A dictionary column already names each row's value by an integer code, so two rows share a
//! value exactly when they share a code, provided the dictionary holds each value once and no
//! null. Grouping on the codes then gives the groups grouping the values gives, in the same
//! first-seen order, and takes the integer paths where the strings would take the row-encoded
//! one: two dictionary keys used to fall through to the `RowConverter`. Each group's key is
//! reported decoded, by looking its code up in the dictionary, so the output is what the decoded
//! column would have produced.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, Int32Array, Int64Array, UInt32Array};
use arrow::compute::{cast, take};
use arrow::datatypes::{DataType, Int32Type, Int64Type};

use crate::error::RuntimeError;

/// Key columns to group on, and how [`decode`] reports their groups by value.
pub(crate) type Encoded = (Vec<ArrayRef>, Codebook);

/// How the group columns of a grouping over [`encode`]'s output map back to the key's values.
pub(crate) enum Codebook {
    /// Column for column: each coded column's dictionary values, `None` for a column grouped as
    /// it is.
    Columns(Vec<Option<ArrayRef>>),
    /// One column of composite codes standing for every key column, each column a digit of it
    /// whose radix is the size of that column's dictionary: the dictionaries' values, most
    /// significant digit first.
    Composite(Vec<ArrayRef>),
}

/// Most combinations [`composite`] will number. Past this the combinations are too sparse for one
/// integer column to be worth building.
const COMPOSITE_MAX_SPAN: u64 = 1 << 32;

/// `keys` with every dictionary-typed column replaced by its codes as `Int64` (or by its decoded
/// values, for a dictionary holding a value twice or a null), and for each column the dictionary
/// values its codes index; `None` when no column is a dictionary. A key whose every column is a
/// small dictionary is coded as one composite column instead (see [`composite`]).
pub(crate) fn encode(keys: &[ArrayRef]) -> Result<Option<Encoded>, RuntimeError> {
    if !keys
        .iter()
        .any(|k| matches!(k.data_type(), DataType::Dictionary(..)))
    {
        return Ok(None);
    }
    if let Some(encoded) = composite(keys)? {
        return Ok(Some(encoded));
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
    Ok(Some((coded, Codebook::Columns(values))))
}

/// A key of several columns, every one a dictionary with `Int32` codes, no null code and
/// distinct non-null values, coded as one `Int64` column: each row's codes read as the digits of
/// a mixed-radix number. `None` for any other key, or when the combinations number past
/// [`COMPOSITE_MAX_SPAN`].
///
/// Coding the columns one by one widens every column's codes into a fresh `Int64` array and
/// hands them to the multi-column integer grouping, which scans each column for its range before
/// it indexes a direct map. A dictionary's codes already lie in `0..len`, so one pass over them
/// builds the composite, and the grouping is the single-integer one. TPC-H q1 over Parquet
/// groups on two such keys; at sf100 the widening, with its zeroed allocation, and the
/// multi-column grouping were 3.4% and 7.1% of its CPU. Two rows share a composite code exactly
/// when they share every column's code, so the groups and their first-seen order are the ones
/// the column-by-column coding gives.
fn composite(keys: &[ArrayRef]) -> Result<Option<Encoded>, RuntimeError> {
    if keys.len() < 2 {
        return Ok(None);
    }
    let mut codes: Vec<&Int32Array> = Vec::with_capacity(keys.len());
    let mut values: Vec<ArrayRef> = Vec::with_capacity(keys.len());
    let mut span: u64 = 1;
    for key in keys {
        let Some(dict) = key.as_dictionary_opt::<Int32Type>() else {
            return Ok(None);
        };
        let dict_values = dict.values();
        if dict.keys().null_count() > 0
            || dict_values.is_empty()
            || dict_values.null_count() > 0
            || !super::assign::values_are_distinct(dict_values)?
        {
            return Ok(None);
        }
        match span.checked_mul(dict_values.len() as u64) {
            Some(next) if next <= COMPOSITE_MAX_SPAN => span = next,
            _ => return Ok(None),
        }
        codes.push(dict.keys());
        values.push(dict_values.clone());
    }
    let mut out: Vec<i64> = codes[0].values().iter().map(|&k| i64::from(k)).collect();
    for (column, dict_values) in codes.iter().zip(&values).skip(1) {
        let radix = dict_values.len() as i64;
        for (code, &k) in out.iter_mut().zip(column.values().iter()) {
            *code = *code * radix + i64::from(k);
        }
    }
    Ok(Some((
        vec![Arc::new(Int64Array::from(out)) as ArrayRef],
        Codebook::Composite(values),
    )))
}

/// The group-key `columns` of a grouping over [`encode`]'s output, reported by value: each coded
/// column looked up in its dictionary, or a composite column split into its digits and each digit
/// looked up in its column's dictionary.
pub(crate) fn decode(
    columns: Vec<ArrayRef>,
    codebook: &Codebook,
) -> Result<Vec<ArrayRef>, RuntimeError> {
    match codebook {
        Codebook::Columns(values) => columns
            .into_iter()
            .zip(values)
            .map(|(column, values)| match values {
                Some(values) => Ok(take(
                    values.as_ref(),
                    column.as_primitive::<Int64Type>(),
                    None,
                )?),
                None => Ok(column),
            })
            .collect(),
        Codebook::Composite(values) => {
            let [column] = columns.as_slice() else {
                return Err(RuntimeError::from(arrow::error::ArrowError::ComputeError(
                    "a composite dictionary key groups as exactly one column".into(),
                )));
            };
            // Least significant digit last, so the columns are peeled off from the back.
            let mut rest: Vec<i64> = column.as_primitive::<Int64Type>().values().to_vec();
            let mut out: Vec<ArrayRef> = Vec::with_capacity(values.len());
            for dict_values in values.iter().rev() {
                let radix = dict_values.len() as i64;
                let digit: UInt32Array = rest.iter().map(|&c| (c % radix) as u32).collect();
                rest.iter_mut().for_each(|c| *c /= radix);
                out.push(take(dict_values.as_ref(), &digit, None)?);
            }
            out.reverse();
            Ok(out)
        }
    }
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

    /// Two or three dictionaries with no null code group as one composite column, and still give
    /// what grouping their decoded values gives, as `partial` and as `partial_masked`: the same
    /// groups in the same order, by the same values, with the same states. A dictionary holding a
    /// value twice keeps the column-by-column coding.
    #[test]
    fn dictionaries_with_no_null_code_group_as_one_composite_column() {
        let mut rng = Lcg(7);
        let mut full = |values: Vec<&str>| -> ArrayRef {
            let n = values.len() as u64;
            let keys = Int32Array::from_iter_values((0..ROWS).map(|_| rng.below(n) as i32));
            Arc::new(
                DictionaryArray::<Int32Type>::try_new(keys, Arc::new(StringArray::from(values)))
                    .unwrap(),
            )
        };
        let two = vec![full(vec!["A", "N", "R"]), full(vec!["F", "O"])];
        let three = vec![
            full(vec!["A", "N", "R"]),
            full(vec!["F", "O"]),
            full(vec!["w", "x", "y", "z"]),
        ];
        let repeated = vec![full(vec!["A", "A", "R"]), full(vec!["F", "O"])];
        let calls = vec![
            AggCall::new(
                AggFunc::Sum,
                Some(Arc::new(Float64Array::from_iter_values(
                    (0..ROWS).map(|i| (i % 11) as f64),
                ))),
            ),
            AggCall::new(AggFunc::CountStar, None),
        ];
        let keep: BooleanArray = (0..ROWS).map(|i| Some(i % 7 != 3)).collect();
        for (name, key, columns) in [
            ("two", &two, 1),
            ("three", &three, 1),
            ("repeated", &repeated, 2),
        ] {
            let (coded, _) = encode(key).unwrap().expect("a dictionary key is coded");
            assert_eq!(coded.len(), columns, "{name}: coded columns");
            let plain = decoded(key);
            let got = partial(key, &calls, ROWS).unwrap();
            let want = partial(&plain, &calls, ROWS).unwrap();
            assert_eq!(shown(&got), shown(&want), "{name}, partial");
            let got = partial_masked(key, &calls, ROWS, &keep).unwrap();
            let want = partial_masked(&plain, &calls, ROWS, &keep).unwrap();
            assert_eq!(shown(&got), shown(&want), "{name}, partial_masked");
        }
    }
}
