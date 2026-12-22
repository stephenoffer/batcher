//! Row-reshaping per-batch primitives: `unnest`/`explode`, `unpivot`/`melt`, and
//! content-hash `sample`. Split out of `ops` to keep that module under the size
//! limit; these share the "change the row count of one batch, statelessly" shape and
//! are reused unchanged by the sequential, parallel, and distributed executors.

use std::collections::BinaryHeap;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, GenericListArray, Int64Array,
    LargeListArray, ListArray, OffsetSizeTrait, RecordBatch, StringArray, UInt32Array,
};
use arrow::compute::{concat, filter_record_batch, take};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::row::{OwnedRow, RowConverter, SortField};

use crate::error::InterpError;

/// Append a sequential row-index column (`alias`) starting at `offset`, numbered in
/// batch-arrival order across the whole input (Polars `with_row_index`). A single
/// counter runs over the batches, so the result matches on the sequential and
/// parallel paths whenever the upstream preserves row order.
pub(crate) fn add_row_ids(
    batches: &[RecordBatch],
    alias: &str,
    offset: i64,
) -> Result<Vec<RecordBatch>, InterpError> {
    let mut next = offset;
    let mut out = Vec::with_capacity(batches.len());
    for b in batches {
        let n = b.num_rows();
        // Written straight into the values buffer: the column is declared non-null, so there
        // is no per-row `Option` for `collect`'s adapter to unwrap.
        let ids = Int64Array::from_iter_values(next..next + n as i64);
        next += n as i64;
        // Prepend the index column (Polars `with_row_index` convention).
        let mut fields: Vec<Arc<Field>> = vec![Arc::new(Field::new(alias, DataType::Int64, false))];
        fields.extend(b.schema().fields().iter().cloned());
        let mut columns: Vec<ArrayRef> = vec![Arc::new(ids)];
        columns.extend(b.columns().iter().cloned());
        out.push(RecordBatch::try_new(
            Arc::new(Schema::new(fields)),
            columns,
        )?);
    }
    Ok(out)
}

/// Explode the list/array column `column` into one row per element, binding the
/// element values to `alias`. The named column is replaced in place; every other
/// column is gathered (repeated) once per element. Null/empty lists yield no rows
/// (DuckDB `UNNEST` semantics), so an all-empty batch produces an empty batch with
/// the post-unnest schema. Stateless and per-batch — the parallel and distributed
/// paths reuse this unchanged.
pub(crate) fn unnest_batch(
    batch: &RecordBatch,
    column: &str,
    alias: &str,
    outer: bool,
    index_alias: Option<&str>,
) -> Result<RecordBatch, InterpError> {
    let col = batch
        .column_by_name(column)
        .ok_or_else(|| InterpError::UnnestUnknownColumn(column.to_string()))?;
    let need_parent = batch.num_columns() > 1;
    let need_pos = index_alias.is_some();
    let sliced = match col.data_type() {
        DataType::List(_) if !outer => explode_contiguous(
            col.as_any().downcast_ref::<ListArray>().unwrap(),
            need_parent,
            need_pos,
        ),
        DataType::LargeList(_) if !outer => explode_contiguous(
            col.as_any().downcast_ref::<LargeListArray>().unwrap(),
            need_parent,
            need_pos,
        ),
        _ => None,
    };
    let (exploded, parent_idx, positions) = match sliced {
        Some(found) => found,
        None => gathered(col, column, outer)?,
    };
    let parent_indices = UInt32Array::from(parent_idx);

    // Output preserves input column order, replacing the exploded column in place
    // with its element values (renamed to `alias`); other columns are gathered by
    // the parent index so each repeats once per element.
    let schema = batch.schema();
    let mut fields = Vec::with_capacity(batch.num_columns());
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (i, field) in schema.fields().iter().enumerate() {
        if field.name() == column {
            fields.push(Field::new(alias, exploded.data_type().clone(), true));
            columns.push(exploded.clone());
        } else {
            let gathered = take(batch.column(i).as_ref(), &parent_indices, None)?;
            fields.push(Field::new(
                field.name(),
                gathered.data_type().clone(),
                field.is_nullable(),
            ));
            columns.push(gathered);
        }
    }
    if let Some(index_name) = index_alias {
        fields.push(Field::new(index_name, DataType::Int64, true));
        columns.push(Arc::new(Int64Array::from(positions)) as ArrayRef);
    }
    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// An explosion's three outputs: the element column, each output row's parent row, and each
/// element's 0-based position in its list (`None` for an `outer` placeholder row).
type Exploded = (ArrayRef, Vec<u32>, Vec<Option<i64>>);

/// The general explosion: an explicit gather plan, then a `take` of the child values.
fn gathered(col: &ArrayRef, column: &str, outer: bool) -> Result<Exploded, InterpError> {
    let plan = match col.data_type() {
        DataType::List(_) => explode_list(col.as_any().downcast_ref::<ListArray>().unwrap(), outer),
        DataType::LargeList(_) => explode_list(
            col.as_any().downcast_ref::<LargeListArray>().unwrap(),
            outer,
        ),
        DataType::FixedSizeList(_, _) => explode_fixed_size_list(
            col.as_any().downcast_ref::<FixedSizeListArray>().unwrap(),
            outer,
        ),
        other => {
            return Err(InterpError::UnnestNotList {
                column: column.to_string(),
                got: other.to_string(),
            })
        }
    }?;
    let ExplodePlan {
        parent_idx,
        child_idx,
        positions,
    } = plan;
    // A `None` child index gathers to NULL — which is exactly the element an `outer` row
    // that had no element must carry, so the same `take` serves both modes.
    let exploded = take(values_of(col), &UInt32Array::from(child_idx), None)?;
    Ok((exploded, parent_idx, positions))
}

/// A non-`outer` explosion that is the list's child values themselves, sliced, with no gather.
///
/// Without `outer` an explosion emits every element of every non-null list, in order, so when
/// no null row owns elements (a null list's offsets are almost always equal) the element
/// column is exactly the contiguous run of child values between the first and last offsets.
/// The gather plan this skips was an `Option<u32>` per element plus a `take` through it --
/// most of the 102 ms of CPU a 6M-element explode spent. The parent index is built only when
/// another column must repeat per element, and positions only when they are asked for.
/// `None` sends the caller to the general path.
fn explode_contiguous<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    need_parent: bool,
    need_pos: bool,
) -> Option<Exploded> {
    let offsets = list.value_offsets();
    let len = |i: usize| offsets[i + 1].as_usize() - offsets[i].as_usize();
    if let Some(nulls) = list.nulls() {
        if nulls.null_count() > 0 && nulls.iter().enumerate().any(|(i, ok)| !ok && len(i) > 0) {
            return None;
        }
    }
    let (first, last) = (offsets[0].as_usize(), offsets[list.len()].as_usize());
    let values = list.values().slice(first, last - first);
    let mut parent = Vec::with_capacity(if need_parent { last - first } else { 0 });
    let mut positions = Vec::with_capacity(if need_pos { last - first } else { 0 });
    for i in 0..list.len() {
        if need_parent {
            parent.extend(std::iter::repeat_n(i as u32, len(i)));
        }
        if need_pos {
            positions.extend((0..len(i)).map(|p| Some(p as i64)));
        }
    }
    Some((values, parent, positions))
}

/// The gather plan an explosion produces: which parent row each output row came from,
/// which child element it takes (`None` → a NULL element, only produced by `outer`), and
/// each element's 0-based position in its list (`None` for an `outer` placeholder row).
struct ExplodePlan {
    parent_idx: Vec<u32>,
    child_idx: Vec<Option<u32>>,
    positions: Vec<Option<i64>>,
}

/// The child values of a list column, whatever its offset width.
fn values_of(col: &ArrayRef) -> &dyn Array {
    match col.data_type() {
        DataType::List(_) => col
            .as_any()
            .downcast_ref::<ListArray>()
            .unwrap()
            .values()
            .as_ref(),
        DataType::LargeList(_) => col
            .as_any()
            .downcast_ref::<LargeListArray>()
            .unwrap()
            .values()
            .as_ref(),
        _ => col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .unwrap()
            .values()
            .as_ref(),
    }
}

/// Build the explode plan for a list array of either offset width.
///
/// A null or empty list contributes no rows by default (DuckDB `UNNEST`); under `outer`
/// it contributes exactly one row whose element and position are NULL.
fn explode_list<O: OffsetSizeTrait>(
    list: &GenericListArray<O>,
    outer: bool,
) -> Result<ExplodePlan, InterpError> {
    let offsets = list.value_offsets();
    // One (parent, child) pair per child element, so the vectors are bounded by the child
    // length — plus, under `outer`, at most one placeholder per parent row.
    let cap = list.values().len() + if outer { list.len() } else { 0 };
    let mut parent_idx: Vec<u32> = Vec::with_capacity(cap);
    let mut child_idx: Vec<Option<u32>> = Vec::with_capacity(cap);
    let mut positions: Vec<Option<i64>> = Vec::with_capacity(cap);
    for i in 0..list.len() {
        let (start, end) = if list.is_null(i) {
            (0, 0)
        } else {
            (offsets[i].as_usize(), offsets[i + 1].as_usize())
        };
        if start == end {
            if outer {
                parent_idx.push(i as u32);
                child_idx.push(None);
                positions.push(None);
            }
            continue;
        }
        for (pos, j) in (start..end).enumerate() {
            parent_idx.push(i as u32);
            child_idx.push(Some(j as u32));
            positions.push(Some(pos as i64));
        }
    }
    Ok(ExplodePlan {
        parent_idx,
        child_idx,
        positions,
    })
}

/// Build the (parent-row-index, exploded-values) pair for a `FixedSizeList` column.
/// Each non-null row contributes exactly `value_length` child elements (a null row
/// contributes none, matching the variable-length list semantics and DuckDB/Polars).
fn explode_fixed_size_list(
    list: &FixedSizeListArray,
    outer: bool,
) -> Result<ExplodePlan, InterpError> {
    let width = list.value_length() as usize;
    let cap = list.values().len() + if outer { list.len() } else { 0 };
    let mut parent_idx: Vec<u32> = Vec::with_capacity(cap);
    let mut child_idx: Vec<Option<u32>> = Vec::with_capacity(cap);
    let mut positions: Vec<Option<i64>> = Vec::with_capacity(cap);
    for i in 0..list.len() {
        // A fixed-size list is empty only when its declared width is 0; both that and a
        // null row take the placeholder path under `outer`.
        if list.is_null(i) || width == 0 {
            if outer {
                parent_idx.push(i as u32);
                child_idx.push(None);
                positions.push(None);
            }
            continue;
        }
        // `value_offset(i)` is the start of row `i`'s slice in `values()`, accounting
        // for any logical offset on the list array itself.
        let start = list.value_offset(i) as usize;
        for (pos, j) in (start..start + width).enumerate() {
            parent_idx.push(i as u32);
            child_idx.push(Some(j as u32));
            positions.push(Some(pos as i64));
        }
    }
    Ok(ExplodePlan {
        parent_idx,
        child_idx,
        positions,
    })
}

/// The common numeric supertype the melted `on` columns must all widen to before
/// `concat` stacks them, or `None` when they already share a type (no cast needed) or
/// have no safe numeric supertype (leave them be — `concat` then surfaces the mismatch
/// as a clean error). Mirrors the control-plane `promote` lattice: an int∪int mix meets
/// at `Int64`, any float wins (→ `Float64`, as DuckDB/Polars promote int∪float), so the
/// stacked `value` column matches the type the planner advertised in the output schema.
fn promote_value_columns(arrays: &[ArrayRef]) -> Option<DataType> {
    use DataType::{
        Float16, Float32, Float64, Int16, Int32, Int64, Int8, UInt16, UInt32, UInt64, UInt8,
    };
    let is_float = |t: &DataType| matches!(t, Float16 | Float32 | Float64);
    let is_int = |t: &DataType| {
        matches!(
            t,
            Int8 | Int16 | Int32 | Int64 | UInt8 | UInt16 | UInt32 | UInt64
        )
    };
    let first = arrays.first()?.data_type();
    if arrays.iter().all(|a| a.data_type() == first) {
        return None; // already uniform — no promotion, no cast
    }
    let numeric = |t: &DataType| is_float(t) || is_int(t);
    if arrays.iter().all(|a| numeric(a.data_type())) {
        if arrays.iter().any(|a| is_float(a.data_type())) {
            Some(Float64)
        } else {
            Some(Int64)
        }
    } else {
        None
    }
}

/// Reshape one batch wide → long (SQL `UNPIVOT` / `melt`). For `n` input rows and
/// `k` `on` columns, emits `n * k` rows: the `index` columns repeat (tiled), a
/// `variable_name` Utf8 column names the source column, and `value_name` stacks the
/// `on` columns' values (which must share a type — `concat` enforces it).
pub(crate) fn unpivot_batch(
    batch: &RecordBatch,
    index: &[String],
    on: &[String],
    variable_name: &str,
    value_name: &str,
) -> Result<RecordBatch, InterpError> {
    let n = batch.num_rows();
    let k = on.len();
    let lookup = |name: &str| {
        batch
            .column_by_name(name)
            .ok_or_else(|| InterpError::UnpivotUnknownColumn(name.to_string()))
    };

    let mut fields: Vec<Field> = Vec::with_capacity(index.len() + 2);
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(index.len() + 2);

    // Output rows are column-major -- every input row once per `on` column -- so each index
    // column is itself repeated `k` times end to end: a concatenation, where a gather
    // through a tiled `0..n` index did the same with a random read per row.
    for name in index {
        let source = lookup(name)?;
        let repeated = concat(&vec![source.as_ref(); k])?;
        fields.push(Field::new(name, repeated.data_type().clone(), true));
        columns.push(repeated);
    }

    // The `variable` column: each `on` name repeated `n` times, in `on` order, written
    // straight into its byte and offset buffers rather than through a `&str` per row.
    fields.push(Field::new(variable_name, DataType::Utf8, false));
    columns.push(Arc::new(repeated_names(on, n)?));

    // The `value` column: the `on` columns concatenated in order. `concat` requires a
    // single type, so a numeric mix (e.g. Int64 + Float64) is first promoted to a
    // common supertype — matching DuckDB/Polars, and the promoted type the control
    // plane already advertises in the output schema (`plan.types.lattice.promote`).
    let mut value_arrays: Vec<ArrayRef> = on
        .iter()
        .map(|name| lookup(name).cloned())
        .collect::<Result<_, _>>()?;
    if let Some(target) = promote_value_columns(&value_arrays) {
        for a in &mut value_arrays {
            if a.data_type() != &target {
                *a = arrow::compute::cast(a, &target)?;
            }
        }
    }
    let refs: Vec<&dyn Array> = value_arrays.iter().map(|a| a.as_ref()).collect();
    let value = concat(&refs)?;
    fields.push(Field::new(value_name, value.data_type().clone(), true));
    columns.push(value);

    Ok(RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns,
    )?)
}

/// `on[0]` repeated `n` times, then `on[1]` `n` times, and so on, as one `Utf8` array.
fn repeated_names(on: &[String], n: usize) -> Result<StringArray, InterpError> {
    use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};

    let total: usize = on.iter().map(|name| name.len() * n).sum();
    // Past a 32-bit offset the names cannot be one `Utf8` array; the `&str` build this
    // replaced panicked there, and Arrow's own error is the honest report.
    i32::try_from(total).map_err(|_| arrow::error::ArrowError::OffsetOverflowError(total))?;
    let mut bytes = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(on.len() * n + 1);
    offsets.push(0i32);
    let mut end = 0i32;
    for name in on {
        bytes.extend_from_slice(&name.as_bytes().repeat(n));
        let width = name.len() as i32;
        offsets.extend((0..n).map(|_| {
            end += width;
            end
        }));
    }
    let offsets = OffsetBuffer::new(ScalarBuffer::from(offsets));
    Ok(StringArray::try_new(
        offsets,
        Buffer::from_vec(bytes),
        None,
    )?)
}

/// Keep a `fraction` of rows by a stable per-row hash seeded with `seed`. Encoding
/// each row to comparable bytes (the same `RowConverter` the sort path uses) and
/// hashing those means the keep/drop decision depends only on row *content* and the
/// seed — never on batch boundaries or worker count — so the sample is deterministic
/// and identical single-node or distributed.
pub(crate) fn sample_batch(
    batch: &RecordBatch,
    fraction: f64,
    seed: u64,
) -> Result<RecordBatch, InterpError> {
    if fraction >= 1.0 {
        return Ok(batch.clone());
    }
    let fields: Vec<SortField> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| SortField::new(f.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;
    let rows = converter.convert_columns(batch.columns())?;
    // Threshold scales the keep-probability over the full u64 range.
    let threshold = (fraction.clamp(0.0, 1.0) * (u64::MAX as f64)) as u64;
    let keep: BooleanArray = (0..batch.num_rows())
        .map(|i| Some(fnv1a_seeded(rows.row(i).as_ref(), seed) <= threshold))
        .collect();
    Ok(filter_record_batch(batch, &keep)?)
}

/// Keep the `n` rows with the smallest per-row hash (a fixed-count sample). The
/// global n-smallest hashes are the same regardless of how the input is chunked or
/// partitioned, so this is **deterministic and partition-independent**, and it
/// merges (each partition's n-smallest, then the global n-smallest). A breaker:
/// it must see all rows. Memory is bounded to a size-`n` heap of row encodings, not
/// the whole input. Hash ties break by row content (so identical-content rows are
/// interchangeable and the output multiset is deterministic).
pub(crate) fn sample_n_batches(
    batches: &[RecordBatch],
    n: usize,
    seed: u64,
) -> Result<Vec<RecordBatch>, InterpError> {
    let total: usize = batches.iter().map(|b| b.num_rows()).sum();
    if n == 0 {
        return Ok(Vec::new());
    }
    if total <= n {
        return Ok(batches.to_vec()); // keep everything
    }
    let schema = batches[0].schema();
    let fields: Vec<SortField> = schema
        .fields()
        .iter()
        .map(|f| SortField::new(f.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;

    // Max-heap of the n smallest `(hash, row, batch, row_idx)` seen so far: the heap
    // top is the largest kept entry, evicted when a smaller one arrives.
    //
    // Built **across cores**, not in one pass. The encode + hash of every row is the whole
    // cost here (a size-`n` heap absorbs only the survivors), and running it serially left a
    // fixed-count `sample(n=...)` flat at 1.26x from 1 to 32 threads while every other
    // breaker scaled — the one operator whose own doc-comment states the property that makes
    // it splittable and then did not use it.
    //
    // Each chunk of batches keeps its OWN n-smallest and the chunk results are merged, which
    // is exactly the merge the distributed path already performs across partitions ("each
    // partition's n-smallest, then the global n-smallest"). It is identical to the serial
    // result, not merely equivalent: the heap orders whole `(hash, row, batch, row_idx)`
    // tuples, `(batch, row_idx)` is unique, so the order is *total* — and the n smallest of
    // the union of per-chunk n-smallest sets are the n smallest overall, because a globally
    // surviving row is also among its own chunk's n smallest. Peak memory is `threads x n`
    // rather than `batches x n`, so chunking (not one heap per batch) is what keeps it bounded.
    let p = rayon::current_num_threads().max(1);
    let mut heap: BinaryHeap<(u64, OwnedRow, usize, usize)> = if p > 1 && batches.len() > 1 {
        use rayon::prelude::*;
        let per_chunk = batches.len().div_ceil(p);
        let partials: Vec<BinaryHeap<(u64, OwnedRow, usize, usize)>> = batches
            .par_chunks(per_chunk)
            .enumerate()
            .map(|(ci, chunk)| -> Result<_, InterpError> {
                let mut h = BinaryHeap::with_capacity(n + 1);
                for (k, b) in chunk.iter().enumerate() {
                    sample_n_push_batch(&converter, &mut h, b, ci * per_chunk + k, n, seed)?;
                }
                Ok(h)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut merged = BinaryHeap::with_capacity(n + 1);
        for part in partials {
            for entry in part {
                sample_n_push(&mut merged, entry, n);
            }
        }
        merged
    } else {
        let mut h = BinaryHeap::with_capacity(n + 1);
        for (bi, b) in batches.iter().enumerate() {
            sample_n_push_batch(&converter, &mut h, b, bi, n, seed)?;
        }
        h
    };
    let heap = std::mem::take(&mut heap);

    // Gather the kept row indices per batch (sorted, so each output batch keeps the
    // input's relative row order).
    let mut per_batch: Vec<Vec<u32>> = vec![Vec::new(); batches.len()];
    for (_, _, bi, ri) in heap {
        per_batch[bi].push(ri as u32);
    }
    let mut out = Vec::with_capacity(batches.len());
    for (bi, b) in batches.iter().enumerate() {
        if per_batch[bi].is_empty() {
            continue;
        }
        per_batch[bi].sort_unstable();
        let idx = arrow::array::UInt32Array::from(std::mem::take(&mut per_batch[bi]));
        let cols = b
            .columns()
            .iter()
            .map(|c| take(c.as_ref(), &idx, None))
            .collect::<Result<Vec<_>, _>>()?;
        out.push(RecordBatch::try_new(b.schema(), cols)?);
    }
    Ok(out)
}

/// Encode one batch's rows and offer each to `heap`, keeping the `n` smallest.
///
/// Split out so the serial and the chunk-parallel arms of `sample_n_batches` share one
/// statement of the encode + hash + admit step: two spellings of it could disagree about a
/// tie and silently return different samples on different thread counts.
fn sample_n_push_batch(
    converter: &RowConverter,
    heap: &mut BinaryHeap<(u64, OwnedRow, usize, usize)>,
    batch: &RecordBatch,
    bi: usize,
    n: usize,
    seed: u64,
) -> Result<(), InterpError> {
    let rows = converter.convert_columns(batch.columns())?;
    for ri in 0..batch.num_rows() {
        let r = rows.row(ri);
        let hash = fnv1a_seeded(r.as_ref(), seed);
        // Own the row ONLY once it is known to beat the heap top. `r.owned()` copies the row
        // encoding onto the heap, and doing that per input row (as this loop did when the
        // entry was built before the comparison) is one allocation per row of the whole
        // relation to keep `n` of them -- 8 M allocations for a `sample(n=1000)`. Serially
        // that is merely wasteful; across threads it is the operator, because every one of
        // those allocations contends on the same allocator, which is why the first parallel
        // cut of this function ran *slower* the more cores it was given (0.63x at 32 threads).
        //
        // `Row`'s `Ord` is `self.data.cmp(other.data)` and both `Row` and `OwnedRow` expose
        // those bytes via `AsRef<[u8]>`, so comparing the borrowed row's bytes against the
        // stored top's bytes is the same comparison the `(u64, OwnedRow, usize, usize)` tuple
        // would make -- the admission decision is unchanged, only the allocation is deferred.
        if heap.len() < n {
            heap.push((hash, r.owned(), bi, ri));
            continue;
        }
        let top = heap.peek().expect("heap is full");
        let beats_top = hash
            .cmp(&top.0)
            .then_with(|| r.as_ref().cmp(top.1.as_ref()))
            .then_with(|| bi.cmp(&top.2))
            .then_with(|| ri.cmp(&top.3))
            .is_lt();
        if beats_top {
            heap.pop();
            heap.push((hash, r.owned(), bi, ri));
        }
    }
    Ok(())
}

/// Admit one already-owned entry to a bounded max-heap of the `n` smallest entries seen.
/// Used only to merge the per-chunk heaps, where every entry is owned already.
fn sample_n_push(
    heap: &mut BinaryHeap<(u64, OwnedRow, usize, usize)>,
    entry: (u64, OwnedRow, usize, usize),
    n: usize,
) {
    if heap.len() < n {
        heap.push(entry);
    } else if entry < *heap.peek().expect("heap is full") {
        heap.pop();
        heap.push(entry);
    }
}

/// A fixed, version-stable per-row hash: FNV-1a over `bytes` (seeded), then a
/// splitmix64 avalanche finalizer. The finalizer is essential — plain FNV's high
/// bits barely move for small fixed-width row encodings (e.g. a single Int64
/// column), which would skew the sample fraction; the avalanche makes every output
/// bit depend on all input bits, so a threshold on the result honors `fraction`.
fn fnv1a_seeded(bytes: &[u8], seed: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    // splitmix64 finalizer (strong avalanche).
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^= hash >> 31;
    hash
}

#[cfg(test)]
mod reshape_tests {
    use super::*;
    use arrow::array::{Float64Array, Int64Array};
    use arrow::buffer::OffsetBuffer;

    /// Row ids run on from `offset` across batches, an empty batch included, prepended as a
    /// non-null `Int64` column with no validity buffer at all.
    #[test]
    fn row_ids_run_on_across_batches() {
        let batch = |n: i64| {
            RecordBatch::try_from_iter(vec![(
                "v",
                Arc::new(Int64Array::from_iter_values(0..n)) as ArrayRef,
            )])
            .unwrap()
        };
        let out = add_row_ids(&[batch(3), batch(0), batch(2)], "i", 10).unwrap();
        let ids: Vec<i64> = out
            .iter()
            .flat_map(|b| {
                assert_eq!(b.schema().field(0).name(), "i");
                assert!(!b.schema().field(0).is_nullable());
                let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
                assert!(ids.nulls().is_none());
                ids.values().to_vec()
            })
            .collect();
        assert_eq!(ids, [10, 11, 12, 13, 14]);
        assert_eq!(
            out.iter().map(|b| b.num_columns()).collect::<Vec<_>>(),
            [2, 2, 2]
        );
    }

    /// `explode` of a `FixedSizeList` column expands each non-null row into its `width`
    /// Build `{id, xs}` with row 0 = [1,2], row 1 = [] (empty), row 2 = null, row 3 = [3].
    fn outer_fixture() -> RecordBatch {
        use arrow::array::ListArray;
        use arrow::buffer::OffsetBuffer;

        let values = Int64Array::from(vec![1, 2, 3]);
        let offsets = OffsetBuffer::new(vec![0, 2, 2, 2, 3].into());
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let nulls = arrow::buffer::NullBuffer::from(vec![true, true, false, true]);
        let list = ListArray::new(field, offsets, Arc::new(values), Some(nulls));
        let ids = Int64Array::from(vec![10, 20, 30, 40]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("xs", list.data_type().clone(), true),
        ]));
        RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(list)]).unwrap()
    }

    /// `{id, xs}` where the null row 2 still *owns* element 99 in the child buffer -- legal
    /// Arrow, and the one shape the sliced fast path cannot serve, so it must decline it.
    fn null_owning_fixture() -> RecordBatch {
        use arrow::array::ListArray;
        use arrow::buffer::OffsetBuffer;

        let values = Int64Array::from(vec![1, 2, 99, 3, 4]);
        let offsets = OffsetBuffer::new(vec![0, 2, 2, 3, 5].into());
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let nulls = arrow::buffer::NullBuffer::from(vec![true, true, false, true]);
        let list = ListArray::new(field, offsets, Arc::new(values), Some(nulls));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("xs", list.data_type().clone(), true),
        ]));
        let ids = Int64Array::from(vec![10, 20, 30, 40]);
        RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(list)]).unwrap()
    }

    /// The sliced fast path and the general gather agree, on the shapes that separate them: a
    /// null row owning elements (the fast path must decline), a batch sliced so the list's
    /// first offset is not 0, positions, and the element column alone with no parent to repeat.
    #[test]
    fn the_sliced_explode_matches_the_general_gather() {
        for batch in [
            outer_fixture(),
            null_owning_fixture(),
            null_owning_fixture().slice(1, 3),
        ] {
            for index in [None, Some("pos")] {
                let fast = unnest_batch(&batch, "xs", "xs", false, index).unwrap();
                let col = batch.column_by_name("xs").unwrap();
                let (want, parent, pos) = gathered(col, "xs", false).unwrap();
                assert_eq!(
                    i64_col(&fast, "xs"),
                    want.as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .iter()
                        .collect::<Vec<_>>()
                );
                let ids = batch
                    .column_by_name("id")
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                assert_eq!(
                    i64_col(&fast, "id"),
                    parent
                        .iter()
                        .map(|&p| Some(ids.value(p as usize)))
                        .collect::<Vec<_>>()
                );
                if index.is_some() {
                    assert_eq!(i64_col(&fast, "pos"), pos);
                }
            }
            let alone = batch.project(&[1]).unwrap();
            let out = unnest_batch(&alone, "xs", "xs", false, None).unwrap();
            assert_eq!(out.num_columns(), 1);
            assert_eq!(
                i64_col(&out, "xs"),
                i64_col(
                    &unnest_batch(&batch, "xs", "xs", false, None).unwrap(),
                    "xs"
                )
            );
        }
        let declined = null_owning_fixture();
        let list = declined
            .column_by_name("xs")
            .unwrap()
            .as_any()
            .downcast_ref::<arrow::array::ListArray>()
            .unwrap();
        assert!(explode_contiguous(list, true, false).is_none());
        let out = unnest_batch(&declined, "xs", "xs", false, None).unwrap();
        assert_eq!(
            i64_col(&out, "xs"),
            vec![Some(1), Some(2), Some(3), Some(4)]
        );
    }

    /// The `variable` column built from buffers equals the per-row build it replaced,
    /// including a zero-row batch and an empty name (zero-width entries).
    #[test]
    fn repeated_names_tile_each_name_in_order() {
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for (on, n) in [
            (names(&["ab", "", "xyz"]), 3),
            (names(&["a"]), 0),
            (names(&[]), 4),
        ] {
            let got = repeated_names(&on, n).unwrap();
            let want: Vec<&str> = on
                .iter()
                .flat_map(|s| std::iter::repeat_n(s.as_str(), n))
                .collect();
            assert_eq!(got.iter().map(Option::unwrap).collect::<Vec<_>>(), want);
            assert_eq!(got.null_count(), 0);
        }
    }

    fn i64_col(batch: &RecordBatch, name: &str) -> Vec<Option<i64>> {
        let a = batch
            .column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        (0..a.len())
            .map(|i| if a.is_null(i) { None } else { Some(a.value(i)) })
            .collect()
    }

    /// Without `outer`, an empty or null list contributes nothing — DuckDB `UNNEST`.
    #[test]
    fn unnest_default_drops_empty_and_null_lists() {
        let out = unnest_batch(&outer_fixture(), "xs", "xs", false, None).unwrap();
        assert_eq!(i64_col(&out, "id"), vec![Some(10), Some(10), Some(40)]);
        assert_eq!(i64_col(&out, "xs"), vec![Some(1), Some(2), Some(3)]);
    }

    /// With `outer`, each such row is kept once with a NULL element — the difference
    /// between a document that chunked to nothing *vanishing* and being visible.
    #[test]
    fn unnest_outer_keeps_empty_and_null_lists_as_null_rows() {
        let out = unnest_batch(&outer_fixture(), "xs", "xs", true, None).unwrap();
        assert_eq!(
            i64_col(&out, "id"),
            vec![Some(10), Some(10), Some(20), Some(30), Some(40)]
        );
        assert_eq!(
            i64_col(&out, "xs"),
            vec![Some(1), Some(2), None, None, Some(3)]
        );
    }

    /// `index_alias` emits each element's 0-based position within its own list.
    #[test]
    fn unnest_emits_the_element_position() {
        let out = unnest_batch(&outer_fixture(), "xs", "xs", false, Some("pos")).unwrap();
        assert_eq!(i64_col(&out, "pos"), vec![Some(0), Some(1), Some(0)]);
    }

    /// A row kept only by `outer` has no element, so it has no position either.
    #[test]
    fn unnest_outer_position_is_null_for_a_placeholder_row() {
        let out = unnest_batch(&outer_fixture(), "xs", "xs", true, Some("pos")).unwrap();
        assert_eq!(
            i64_col(&out, "pos"),
            vec![Some(0), Some(1), None, None, Some(0)]
        );
    }

    /// The position restarts per list, so it is usable as a chunk ordinal.
    #[test]
    fn unnest_position_restarts_for_each_parent_row() {
        use arrow::array::ListArray;
        use arrow::buffer::OffsetBuffer;

        let values = Int64Array::from(vec![1, 2, 3, 4, 5]);
        let offsets = OffsetBuffer::new(vec![0, 3, 5].into());
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let list = ListArray::new(field, offsets, Arc::new(values), None);
        let ids = Int64Array::from(vec![10, 20]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("xs", list.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(list)]).unwrap();

        let out = unnest_batch(&batch, "xs", "xs", false, Some("pos")).unwrap();
        assert_eq!(
            i64_col(&out, "pos"),
            vec![Some(0), Some(1), Some(2), Some(0), Some(1)]
        );
    }

    /// elements — previously it errored (the planner advertised a schema for it, but the
    /// interpreter only handled variable-length lists).
    #[test]
    fn unnest_fixed_size_list_expands_rows() {
        // Row 0 = [1, 2], row 1 = null, row 2 = [3, 4].
        let values = Int64Array::from(vec![Some(1), Some(2), Some(9), Some(9), Some(3), Some(4)]);
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let nulls = arrow::buffer::NullBuffer::from(vec![true, false, true]);
        let fsl = FixedSizeListArray::new(field, 2, Arc::new(values), Some(nulls));
        let ids = Int64Array::from(vec![10, 20, 30]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("xs", fsl.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(fsl)]).unwrap();
        let out = unnest_batch(&batch, "xs", "xs", false, None).unwrap();
        // The null row contributes nothing; rows 0 and 2 contribute two elements each.
        let xs = out
            .column_by_name("xs")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(xs.values(), &[1, 2, 3, 4]);
        let id = out
            .column_by_name("id")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!(id.values(), &[10, 10, 30, 30]);
    }

    /// `unpivot` over an Int64 + Float64 pair promotes both to Float64 (DuckDB/Polars
    /// semantics and the schema the planner advertises) instead of erroring in `concat`.
    #[test]
    fn unpivot_promotes_mixed_numeric_on_columns() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Float64, true),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(vec![1])),
                Arc::new(Int64Array::from(vec![10])),
                Arc::new(Float64Array::from(vec![2.5])),
            ],
        )
        .unwrap();
        let out = unpivot_batch(
            &batch,
            &["id".into()],
            &["a".into(), "b".into()],
            "variable",
            "value",
        )
        .expect("mixed int/float unpivot must promote, not error");
        let value = out.column_by_name("value").unwrap();
        assert_eq!(value.data_type(), &DataType::Float64);
        let v = value.as_any().downcast_ref::<Float64Array>().unwrap();
        assert_eq!(v.values(), &[10.0, 2.5]);
    }

    /// A variable-length `List` with a null and an empty row keeps the documented
    /// DuckDB semantics (null/empty lists drop; a null element is kept). Guards the
    /// FixedSizeList arm from regressing the generic path.
    #[test]
    fn unnest_variable_list_drops_null_and_empty() {
        let values = Int64Array::from(vec![Some(1), Some(2), Some(7)]);
        let offsets = OffsetBuffer::new(vec![0, 2, 2, 2, 3].into()); // rows: [1,2], [], [], [7]
        let field = Arc::new(Field::new("item", DataType::Int64, true));
        let nulls = arrow::buffer::NullBuffer::from(vec![true, true, false, true]);
        let list = ListArray::new(field, offsets, Arc::new(values), Some(nulls));
        let ids = Int64Array::from(vec![1, 2, 3, 4]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("xs", list.data_type().clone(), true),
        ]));
        let batch = RecordBatch::try_new(schema, vec![Arc::new(ids), Arc::new(list)]).unwrap();
        let out = unnest_batch(&batch, "xs", "xs", false, None).unwrap();
        assert_eq!(out.num_rows(), 3); // row 0 (2 elems) + row 3 (1 elem)
    }
}
