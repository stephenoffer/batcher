//! An in-memory relation imported into the engine once, for every query that scans it.
//!
//! A source the control plane holds in memory crosses the FFI as a list of `RecordBatch`es on
//! every query: pyarrow exports each batch through the Arrow C data interface and the engine
//! imports it, array by array, with the GIL held. Nothing about those batches changes between
//! queries, so every query after the first repeats that work. Measured on TPC-H sf10 held in
//! memory on a 45-core node, the crossing and setup took 2-9.5 ms of each query: 5.3 ms of
//! q6's 23.6, where `lineitem` arrives as 490 batches.
//!
//! [`ImportedRelation`] holds the imported batches. The control plane makes one per memoized
//! projection of an in-memory source (`io.source.imported`) and passes it where the batch list
//! would go, so a query after the first crosses the FFI with one object. Its batches are the
//! same arrays the list held -- the import shares the producer's buffers rather than copying
//! them -- and a call that passes the list itself (any other source, or a list the control plane
//! cannot vouch for) works exactly as before.

use arrow::array::RecordBatch;
use arrow_pyarrow::PyArrowType;
use pyo3::prelude::*;

/// Batches imported into the engine once and handed to each query that scans them.
#[pyclass(frozen, module = "batcher._native")]
pub(crate) struct ImportedRelation {
    batches: Vec<RecordBatch>,
}

#[pymethods]
impl ImportedRelation {
    /// Import `batches`; every later query that is given this object uses them as they are.
    #[new]
    fn new(batches: Vec<PyArrowType<RecordBatch>>) -> Self {
        Self {
            batches: batches.into_iter().map(|b| b.0).collect(),
        }
    }

    /// The number of batches held.
    fn __len__(&self) -> usize {
        self.batches.len()
    }
}

/// One relation of an execute call: its batches as a list, or a relation imported earlier.
#[derive(FromPyObject)]
pub(crate) enum SourceArg {
    Imported(Py<ImportedRelation>),
    Batches(Vec<PyArrowType<RecordBatch>>),
}

impl SourceArg {
    /// The relation's batches. An imported relation's are cloned by reference: each column is
    /// an `Arc`, so this copies no data.
    pub(crate) fn into_batches(self) -> Vec<RecordBatch> {
        match self {
            Self::Imported(relation) => relation.get().batches.clone(),
            Self::Batches(batches) => batches.into_iter().map(|b| b.0).collect(),
        }
    }
}
