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

/// The string columns of source `driving` the scan hands on as `Dictionary`: those the plan reads
/// only as group keys (`bc_interp::dictionary_group_keys`) among `read_columns`, whose chunk in the
/// scan's first unit is a small dictionary (`bc_io::small_dictionary_columns`).
///
/// Only a small dictionary pays for being kept encoded. A key of millions of values, ClickBench's
/// `URL`, is read plain, as before keys were kept at all: kept, it made ClickBench's q33 and q34
/// more than a quarter slower.
pub(super) fn kept_group_keys(
    plan: &bc_ir::RelOp,
    driving: usize,
    carrier: &[RecordBatch],
    read_columns: &[String],
    uris: &[String],
    units: &[(usize, usize)],
) -> Vec<String> {
    let strings: Vec<String> = carrier.first().map_or_else(Vec::new, |b| {
        b.schema()
            .fields()
            .iter()
            .filter(|f| f.data_type() == &DataType::Utf8)
            .map(|f| f.name().clone())
            .collect()
    });
    let keys: Vec<String> = bc_interp::dictionary_group_keys(plan, driving)
        .into_iter()
        .filter(|c| strings.contains(c) && read_columns.contains(c))
        .collect();
    match (units.first(), keys.is_empty()) {
        (Some(&(file, row_group)), false) => uris
            .get(file)
            .map(|uri| bc_io::small_dictionary_columns(uri, row_group, &keys))
            .unwrap_or_default(),
        _ => keys,
    }
}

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
