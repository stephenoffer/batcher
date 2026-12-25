//! Bloom-filter FFI for the distributed runtime join reduction.
//!
//! `build_key_bloom` builds a bloom over a side's join keys, `merge_blooms` folds
//! per-partition blooms into one, and `bloom_filter_batches` drops rows whose key
//! can't be on the other side. Keys are Arrow row-encoded so equal *values* map
//! identically regardless of which side built the bloom — the membership test thus
//! agrees with the join's equality, and (no false negatives) only ever removes
//! provably-non-matching rows.

use arrow::array::{
    Array, ArrayRef, BooleanArray, Int64Array, LargeStringArray, RecordBatch, StringArray,
};
use arrow::buffer::BooleanBuffer;
use arrow::compute::filter_record_batch;
use arrow::datatypes::DataType;
use arrow::row::{RowConverter, SortField};
use arrow_pyarrow::PyArrowType;
use bc_sketches::{hash_one, BloomFilter, Mergeable};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use rayon::prelude::*;

use crate::{to_pyerr, unwrap_batches};

/// FNV-1a 64-bit — a tiny portable hash. Computed identically by the pure-Python
/// `BloomIndex` reader (`plan/bloom_index.py`), so a column bloom built here can be
/// probed in the optimizer without calling the engine.
fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Build a data-skipping bloom over one column's values, for the optimizer to prune
/// equality/`IN` predicates a value can't satisfy. Hashes each non-null value's
/// canonical bytes (Int64 → signed 8-byte LE, Utf8 → bytes) with FNV-1a so the
/// pure-Python `BloomIndex` agrees. Returns `None` for an unindexable column type
/// (only Int64 and Utf8/LargeUtf8 are indexed; `unwrap_batches` widens narrow ints
/// to Int64 first), so non-indexed columns simply have no skip index.
#[pyfunction]
pub fn build_column_bloom(
    batches: Vec<PyArrowType<RecordBatch>>,
    col_index: usize,
    expected_items: u64,
) -> PyResult<Option<Vec<u8>>> {
    let batches = unwrap_batches(batches)?;
    let mut bloom = BloomFilter::with_params(expected_items, 0.01);
    let mut indexed = false;
    for batch in &batches {
        if col_index >= batch.num_columns() {
            continue;
        }
        let col = batch.column(col_index);
        match col.data_type() {
            DataType::Int64 => {
                let a = col.as_any().downcast_ref::<Int64Array>().unwrap();
                for i in 0..a.len() {
                    if a.is_valid(i) {
                        bloom.add_hash(fnv1a_64(&a.value(i).to_le_bytes()));
                    }
                }
                indexed = true;
            }
            DataType::Utf8 => {
                let a = col.as_any().downcast_ref::<StringArray>().unwrap();
                for i in 0..a.len() {
                    if a.is_valid(i) {
                        bloom.add_hash(fnv1a_64(a.value(i).as_bytes()));
                    }
                }
                indexed = true;
            }
            DataType::LargeUtf8 => {
                let a = col.as_any().downcast_ref::<LargeStringArray>().unwrap();
                for i in 0..a.len() {
                    if a.is_valid(i) {
                        bloom.add_hash(fnv1a_64(a.value(i).as_bytes()));
                    }
                }
                indexed = true;
            }
            _ => return Ok(None), // unindexable column type → no skip index
        }
    }
    Ok(if indexed {
        Some(bloom.to_bytes())
    } else {
        None
    })
}

/// Arrow row-encode the `key_indices` columns of `batch` (one comparable byte row
/// per record). Equal key *values* encode to identical bytes regardless of converter
/// instance, so a bloom built on one side and probed on the other agrees on equality.
fn key_rows(batch: &RecordBatch, key_indices: &[usize]) -> PyResult<arrow::row::Rows> {
    // Validate at the boundary: an out-of-range key index would otherwise index
    // `batch.column(i)` out of bounds and *panic* through the FFI (a `PanicException`,
    // which is a `BaseException` normal handlers miss). Surface a clean, catchable error.
    let ncols = batch.num_columns();
    if let Some(&bad) = key_indices.iter().find(|&&i| i >= ncols) {
        return Err(PyRuntimeError::new_err(format!(
            "key index {bad} out of range for a batch with {ncols} columns"
        )));
    }
    let fields: Vec<SortField> = key_indices
        .iter()
        .map(|&i| SortField::new(batch.column(i).data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields).map_err(to_pyerr)?;
    // Canonicalize float key columns to the engine's float identity BEFORE encoding, so a
    // `-0.0` probe key matches a `0.0` build key (and every NaN matches one NaN) — exactly
    // as the equi-join's own keys do (`bc_runtime::keys::canonicalize_float_keys`). Without
    // this the bloom is built on `0.0`'s raw bytes and probed on `-0.0`'s, reports "absent",
    // and *drops a probe row the join would have matched* — a silent distributed wrong answer.
    let cols: Vec<ArrayRef> = key_indices
        .iter()
        .map(|&i| bc_arrow::canon_float_array(batch.column(i)))
        .collect();
    converter.convert_columns(&cols).map_err(to_pyerr)
}

/// The filter hash of every row's key, in row order.
fn key_hashes(batch: &RecordBatch, key_indices: &[usize]) -> PyResult<Vec<u64>> {
    if batch.num_rows() == 0 {
        return Ok(Vec::new());
    }
    let rows = key_rows(batch, key_indices)?;
    Ok(rows.iter().map(|row| hash_one(&row)).collect())
}

/// Build a serialized bloom filter over the `key_indices` columns of `batches`.
///
/// The distributed join builds this over the *small* side's join keys and ships it
/// to the large side's mappers ([`bloom_filter_batches`]) to drop provably-
/// non-matching rows before they are shuffled. `expected_items` sizes the filter (a
/// ~1% false-positive rate); an overshoot only leaks a few extra rows, never drops a
/// match. Returns the bytes of `BloomFilter::to_bytes`.
///
/// Keys are encoded and hashed on every core, off the GIL; only setting the bits is serial,
/// since a filter per thread would cost more to merge than the adds do.
#[pyfunction]
pub fn build_key_bloom(
    py: Python<'_>,
    batches: Vec<PyArrowType<RecordBatch>>,
    key_indices: Vec<usize>,
    expected_items: u64,
) -> PyResult<Vec<u8>> {
    let batches = unwrap_batches(batches)?;
    py.detach(|| {
        let _active = bc_interp::ActiveExecution::enter();
        let mut bloom = BloomFilter::with_params(expected_items, 0.01);
        // A window of batches at a time, so what is held is a few hashes a core and not one
        // for every key of a build side.
        for window in batches.chunks(4 * rayon::current_num_threads()) {
            let hashes: Vec<Vec<u64>> = window
                .par_iter()
                .map(|batch| key_hashes(batch, &key_indices))
                .collect::<PyResult<_>>()?;
            for hash in hashes.into_iter().flatten() {
                bloom.add_hash(hash);
            }
        }
        Ok(bloom.to_bytes())
    })
}

/// Merge serialized bloom filters (built per-partition) into one — the bloom of the
/// union of their key sets. All must share dimensions (same `expected_items`). Empty
/// input or all-unparseable → `None`.
#[pyfunction]
pub fn merge_blooms(py: Python<'_>, blooms: Vec<PyBackedBytes>) -> PyResult<Option<Vec<u8>>> {
    py.detach(|| {
        let mut acc: Option<BloomFilter> = None;
        for bytes in &blooms {
            let bloom = parse(bytes)?;
            match acc {
                None => acc = Some(bloom),
                Some(ref mut a) => a.merge(&bloom),
            }
        }
        Ok(acc.map(|b| b.to_bytes()))
    })
}

fn parse(bytes: &[u8]) -> PyResult<BloomFilter> {
    BloomFilter::from_bytes(bytes)
        .ok_or_else(|| PyRuntimeError::new_err("malformed bloom-filter bytes"))
}

/// Keep only the rows of `batches` whose `key_indices` key may be in `bloom_bytes`.
///
/// A pure superset filter: the bloom has no false negatives, so every row whose key
/// is genuinely in the build side survives — the join result is unchanged, only the
/// rows shuffled shrink. Empty/unparseable blooms are an error (the caller decides
/// whether to filter at all). Keys must be encoded the same way they were built
/// (same column types), which an equi-join guarantees.
///
/// Batches are tested on every core, off the GIL, and come back in the order they were given.
/// This runs over every probe row a join reads: on one core, a filter that dropped nine rows
/// in ten of 500M still cost more than shuffling them all.
#[pyfunction]
pub fn bloom_filter_batches(
    py: Python<'_>,
    batches: Vec<PyArrowType<RecordBatch>>,
    key_indices: Vec<usize>,
    bloom_bytes: PyBackedBytes,
) -> PyResult<Vec<PyArrowType<RecordBatch>>> {
    let batches = unwrap_batches(batches)?;
    py.detach(|| {
        let _active = bc_interp::ActiveExecution::enter();
        let bloom = parse(&bloom_bytes)?;
        batches
            .par_iter()
            .map(|batch| {
                if batch.num_rows() == 0 {
                    return Ok(PyArrowType(batch.clone()));
                }
                let hashes = key_hashes(batch, &key_indices)?;
                let keep =
                    BooleanBuffer::collect_bool(hashes.len(), |i| bloom.contains_hash(hashes[i]));
                filter_record_batch(batch, &BooleanArray::new(keep, None))
                    .map(PyArrowType)
                    .map_err(to_pyerr)
            })
            .collect()
    })
}
