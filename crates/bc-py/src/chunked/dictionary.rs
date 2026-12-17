//! The driving scan's group-key-only string columns, handed on dictionary-encoded.
//!
//! A plan that reads a string column only as a group key (`bc_interp::dictionary_group_keys`)
//! groups on its codes and reports each group decoded, so the scan leaves it encoded instead of
//! expanding every row out of its dictionary.

use std::sync::Arc;

use arrow::array::{ArrayRef, RecordBatch};
use arrow::compute::cast;
use arrow::datatypes::{DataType, Field, FieldRef, Schema};
use pyo3::PyResult;

use crate::normalize::normalize_batch;
use crate::to_pyerr;

/// [`normalize_batch`], with the `keep` string columns handed on as `Dictionary<Int32, Utf8>`.
///
/// For a scan whose plan reads those columns only as group keys
/// (`bc_interp::dictionary_group_keys`): grouping uses their codes and reports each group decoded,
/// so leaving them encoded spares expanding every row. A row group that stored one plain is encoded
/// here, so every batch of the scan carries one schema.
pub(super) fn normalize_batch_keeping(
    batch: &RecordBatch,
    keep: &[String],
) -> PyResult<RecordBatch> {
    let schema = batch.schema();
    let is_kept = |f: &Field| {
        keep.contains(f.name())
            && matches!(
                f.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Dictionary(..)
            )
    };
    let kept: Vec<usize> = (0..schema.fields().len())
        .filter(|&i| is_kept(schema.field(i)))
        .collect();
    if kept.is_empty() {
        return normalize_batch(batch);
    }
    let rest: Vec<usize> = (0..schema.fields().len())
        .filter(|i| !kept.contains(i))
        .collect();
    let normalized = normalize_batch(&batch.project(&rest).map_err(to_pyerr)?)?;
    let mut others = normalized
        .schema()
        .fields()
        .iter()
        .cloned()
        .zip(normalized.columns().iter().cloned())
        .collect::<Vec<_>>()
        .into_iter();
    let coded = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
    let mut fields: Vec<FieldRef> = Vec::with_capacity(schema.fields().len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(schema.fields().len());
    for i in 0..schema.fields().len() {
        if kept.contains(&i) {
            let column = batch.column(i);
            let column = if column.data_type() == &coded {
                column.clone()
            } else {
                cast(column, &coded).map_err(to_pyerr)?
            };
            fields.push(Arc::new(
                schema.field(i).clone().with_data_type(coded.clone()),
            ));
            columns.push(column);
        } else if let Some((field, column)) = others.next() {
            fields.push(field);
            columns.push(column);
        }
    }
    RecordBatch::try_new(
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        columns,
    )
    .map_err(to_pyerr)
}
