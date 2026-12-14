//! Native file encoders, exposed to Python as incremental writers.
//!
//! The encoding is `bc_io`'s; this only moves batches in and bytes out. Batches arrive
//! zero-copy through the Arrow C Data Interface, and each call releases the GIL while it
//! encodes, so a streaming write keeps producing the next batches meanwhile.

use std::sync::{Arc, Mutex};

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use arrow_pyarrow::PyArrowType;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::to_pyerr;

/// Encodes record batches into one Parquet file, in parallel across row groups and columns.
///
/// `write` returns the bytes encoded so far and `finish` the rest with the footer; appending
/// every result to a file, in order, gives the Parquet file. Construction fails, before any
/// byte exists, for a codec other than zstd/snappy/none or a type with no Parquet mapping, so
/// a caller can fall back to another writer.
#[pyclass]
pub(crate) struct ParquetEncoder {
    inner: Mutex<Option<bc_io::ParquetEncoder>>,
}

#[pymethods]
impl ParquetEncoder {
    #[new]
    #[pyo3(signature = (schema, compression, row_group_rows))]
    fn new(
        schema: PyArrowType<Schema>,
        compression: &str,
        row_group_rows: usize,
    ) -> PyResult<Self> {
        let inner = bc_io::ParquetEncoder::new(Arc::new(schema.0), compression, row_group_rows)
            .map_err(to_pyerr)?;
        Ok(Self {
            inner: Mutex::new(Some(inner)),
        })
    }

    /// Add `batch`'s rows; returns the bytes encoded since the last call (often none).
    fn write<'py>(
        &self,
        py: Python<'py>,
        batch: PyArrowType<RecordBatch>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let out = py
            .detach(|| {
                let mut guard = self.inner.lock().map_err(|e| e.to_string())?;
                let encoder = guard.as_mut().ok_or("the Parquet encoder is finished")?;
                encoder.write(&batch.0).map_err(|e| e.to_string())?;
                encoder.take_output().map_err(|e| e.to_string())
            })
            .map_err(to_pyerr)?;
        Ok(PyBytes::new(py, &out))
    }

    /// Encode what is still buffered and return the remaining bytes, footer included.
    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let out = py
            .detach(|| {
                let encoder = self
                    .inner
                    .lock()
                    .map_err(|e| e.to_string())?
                    .take()
                    .ok_or("the Parquet encoder is finished")?;
                encoder.finish().map_err(|e| e.to_string())
            })
            .map_err(to_pyerr)?;
        Ok(PyBytes::new(py, &out))
    }
}
