//! Repairs to how a *sliced* nested column crosses the boundary: a sparse union's children on
//! the way in, a list's offsets on the way out. Rows and types are the same on both sides.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, FixedSizeListArray, GenericListArray, OffsetSizeTrait, RecordBatch,
    StructArray, UnionArray,
};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, FieldRef, UnionMode};

/// Whether a value of type `dt` can hold a sparse union.
fn holds_sparse_union(dt: &DataType) -> bool {
    match dt {
        DataType::Union(fields, mode) => {
            *mode == UnionMode::Sparse
                || fields
                    .iter()
                    .any(|(_, f)| holds_sparse_union(f.data_type()))
        }
        DataType::Struct(fields) => fields.iter().any(|f| holds_sparse_union(f.data_type())),
        DataType::List(f) | DataType::LargeList(f) | DataType::FixedSizeList(f, _) => {
            holds_sparse_union(f.data_type())
        }
        _ => false,
    }
}

/// `arr` with each imported sparse union's children cut to its own rows, or `None` when no
/// cut is needed.
///
/// A slice crosses the C Data Interface as an offset on the parent with the children left
/// whole. `arrow-rs` applies that offset to a union's type ids and not to its children, so a
/// slice of a sparse union read its values from the first row of the *parent*: wrong rows, and
/// no error. A well-formed sparse union's children are exactly as long as it is, which is how
/// the mistake shows, and the offset is still there in how far the type ids start into their
/// buffer (one byte a row).
pub(super) fn realign_unions(arr: &ArrayRef) -> Option<ArrayRef> {
    if !holds_sparse_union(arr.data_type()) {
        return None;
    }
    match arr.data_type() {
        DataType::Union(fields, mode) => {
            let u = arr.as_any().downcast_ref::<UnionArray>()?;
            let start = u.type_ids().inner().ptr_offset();
            let mut changed = false;
            let mut children = Vec::with_capacity(fields.len());
            for (id, _) in fields.iter() {
                let mut child = u.child(id).clone();
                if *mode == UnionMode::Sparse && child.len() != u.len() {
                    child = child.slice(start, u.len());
                    changed = true;
                }
                if let Some(inner) = realign_unions(&child) {
                    child = inner;
                    changed = true;
                }
                children.push(child);
            }
            if !changed {
                return None;
            }
            let ids = u.type_ids().clone();
            let offsets = u.offsets().cloned();
            Some(Arc::new(
                UnionArray::try_new(fields.clone(), ids, offsets, children).ok()?,
            ))
        }
        DataType::Struct(fields) => {
            let s = arr.as_any().downcast_ref::<StructArray>()?;
            let fixed: Vec<Option<ArrayRef>> = s.columns().iter().map(realign_unions).collect();
            if fixed.iter().all(Option::is_none) {
                return None;
            }
            let children = fixed
                .into_iter()
                .zip(s.columns())
                .map(|(f, c)| f.unwrap_or_else(|| c.clone()))
                .collect();
            Some(Arc::new(
                StructArray::try_new(fields.clone(), children, s.nulls().cloned()).ok()?,
            ))
        }
        DataType::List(f) => realign_list::<i32>(arr, f),
        DataType::LargeList(f) => realign_list::<i64>(arr, f),
        DataType::FixedSizeList(f, width) => {
            let l = arr.as_any().downcast_ref::<FixedSizeListArray>()?;
            let values = realign_unions(l.values())?;
            Some(Arc::new(
                FixedSizeListArray::try_new(f.clone(), *width, values, l.nulls().cloned()).ok()?,
            ))
        }
        _ => None,
    }
}

/// [`realign_unions`] for the child of a `List`/`LargeList`.
fn realign_list<O: OffsetSizeTrait>(arr: &ArrayRef, field: &FieldRef) -> Option<ArrayRef> {
    let l = arr.as_any().downcast_ref::<GenericListArray<O>>()?;
    let values = realign_unions(l.values())?;
    let rebuilt = GenericListArray::<O>::try_new(
        field.clone(),
        l.offsets().clone(),
        values,
        l.nulls().cloned(),
    );
    Some(Arc::new(rebuilt.ok()?))
}

/// Rebase every list-like offsets buffer in `batches` so its first offset is zero.
///
/// **A layout adaptation, not a value change** — the rows, types and names are identical,
/// which is why it belongs beside the other boundary normalizations rather than in an
/// operator.
///
/// `arrow-rs` slices a `ListArray` by advancing its *offsets buffer* and leaving the child
/// whole, so a sliced list has `offset() == 0` and `offsets[0] != 0`. That is valid Arrow,
/// and every Rust consumer reads it correctly. Arrow C++ writes it wrongly: its IPC writer
/// trims the child to the referenced range `[offsets[0], offsets[len])` but emits the
/// offsets unrebased, so the reader sees offsets pointing past the end of a child that is
/// now `offsets[0]` elements too short.
///
/// The result is a `RecordBatch` that validates in memory, survives a row count and a
/// column-name check, and is **structurally corrupt after a round trip** — the values only
/// fail to resolve when something finally reads them. It reached the distributed join,
/// where the probe output is split into morsels and written to an IPC artifact per task:
/// a 12,000-row join over a `list<int64>` column came back with `offset for slot 489 out of
/// bounds: 1490 > 1488`. Single-node was unaffected only because nothing serialized it.
///
/// Rebasing here rather than at each writer fixes every consumer at once — the disk
/// shuffle, Flight, the spill store, and a user's own `ds.to_arrow()` followed by
/// `write_feather`. Strings and binary are **not** affected (Arrow C++ handles a non-zero
/// first offset correctly for them), so only the nested types are walked.
///
/// Costs one comparison per list-typed column when nothing needs rebasing, which is the
/// overwhelmingly common case; a rebase copies the offsets buffer and re-slices the child
/// (the child slice stays zero-copy).
pub(crate) fn rebase_nested_offsets(batches: Vec<RecordBatch>) -> Vec<RecordBatch> {
    batches.into_iter().map(rebase_batch).collect()
}

/// [`rebase_nested_offsets`] for a single batch — the mergeable-state and manifest exports
/// hand back one batch rather than a stream.
pub(crate) fn rebase_batch(batch: RecordBatch) -> RecordBatch {
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(batch.num_columns());
    let mut changed = false;
    for col in batch.columns() {
        match rebase_array(col) {
            Some(fixed) => {
                changed = true;
                columns.push(fixed);
            }
            None => columns.push(col.clone()),
        }
    }
    if !changed {
        return batch;
    }
    // The schema is unchanged (a rebase moves buffers, never types), so reuse it rather
    // than rebuilding one; on failure keep the original, since a batch that cannot be
    // rebuilt is still better than no batch.
    RecordBatch::try_new(batch.schema(), columns).unwrap_or(batch)
}

/// The rebased form of `arr`, or `None` when it is already zero-based throughout.
fn rebase_array(arr: &ArrayRef) -> Option<ArrayRef> {
    match arr.data_type() {
        DataType::List(field) => rebase_list::<i32>(arr, field),
        DataType::LargeList(field) => rebase_list::<i64>(arr, field),
        DataType::FixedSizeList(field, width) => {
            // No offsets of its own, but its child can still carry some.
            let list = arr.as_any().downcast_ref::<FixedSizeListArray>()?;
            let values = rebase_array(list.values())?;
            Some(Arc::new(
                FixedSizeListArray::try_new(field.clone(), *width, values, list.nulls().cloned())
                    .ok()?,
            ))
        }
        DataType::Struct(fields) => {
            let st = arr.as_any().downcast_ref::<StructArray>()?;
            let mut children: Vec<ArrayRef> = Vec::with_capacity(st.num_columns());
            let mut changed = false;
            for child in st.columns() {
                match rebase_array(child) {
                    Some(fixed) => {
                        changed = true;
                        children.push(fixed);
                    }
                    None => children.push(child.clone()),
                }
            }
            if !changed {
                return None;
            }
            Some(Arc::new(
                StructArray::try_new(fields.clone(), children, st.nulls().cloned()).ok()?,
            ))
        }
        _ => None,
    }
}

/// Rebase one `List`/`LargeList`, recursing into its child first.
fn rebase_list<O: OffsetSizeTrait>(arr: &ArrayRef, field: &FieldRef) -> Option<ArrayRef> {
    let list = arr.as_any().downcast_ref::<GenericListArray<O>>()?;
    let offsets = list.value_offsets();
    // An empty list array has a single trailing offset and nothing to rebase.
    let first = *offsets.first()?;
    let last = *offsets.last()?;
    let start = first.as_usize();
    let len = last.as_usize().saturating_sub(start);
    // Slice the child to exactly what the offsets address, then recurse: a nested list
    // must be rebased relative to the slice its parent keeps, not to the original child.
    let child = list.values().slice(start, len);
    let child = rebase_array(&child).unwrap_or(child);
    if first.is_zero() && Arc::ptr_eq(&child, list.values()) {
        return None;
    }
    let rebased: Vec<O> = offsets.iter().map(|o| *o - first).collect();
    Some(Arc::new(
        GenericListArray::<O>::try_new(
            field.clone(),
            OffsetBuffer::new(rebased.into()),
            child,
            list.nulls().cloned(),
        )
        .ok()?,
    ))
}
