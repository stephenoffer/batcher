//! The driving relation as a sequence of units read on demand by the workers that scan it.

use std::sync::Arc;

use arrow::array::RecordBatch;
use bc_runtime::join::KeyFilter;

use crate::InterpError;

/// A runtime join filter placed on a lazily-read scan: the probe-side column, named as the scan
/// produces it, and the build side's key digest.
pub type ScanKeyFilter = (String, Arc<KeyFilter>);

/// A driving relation read one unit at a time, on demand, by the worker that scans it.
///
/// `bc-py` implements it over Parquet row groups decoded by `bc-io`, which the interpreter
/// cannot depend on (the crate DAG points the other way). A unit is the smallest piece that is
/// read independently; units are numbered in the relation's row order, and reading them in
/// order and concatenating reproduces the relation.
pub trait UnitSource: Sync {
    /// How many units the relation has.
    fn units(&self) -> usize;
    /// The relation's total rows, if known without reading it. A Parquet footer records it;
    /// a source that returns `None` only forgoes the runtime-filter sizing that needs it.
    fn rows(&self) -> Option<usize> {
        None
    }
    /// A range every value of the integer column `column` lies in, if known without reading
    /// the relation. A Parquet footer records each file's; a source that returns `None`
    /// leaves the runtime filter to judge a composite key's columns by the build side alone
    /// (`runtime_filter::choice`).
    fn column_bounds(&self, column: &str) -> Option<(i64, i64)> {
        let _ = column;
        None
    }
    /// The rows of unit `unit`, in order.
    ///
    /// # Errors
    /// Whatever reading the unit reports.
    fn read(&self, unit: usize) -> Result<Vec<RecordBatch>, InterpError>;

    /// [`UnitSource::read`], told the runtime join filters placed on this scan's output.
    ///
    /// A source that can test a key while decoding -- before it materializes the columns only
    /// the surviving rows need -- may drop the rows `keys` refute. Dropping is optional and
    /// always sound: the executor applies the same filters to whatever this returns
    /// (`runtime_filter::apply`), and a [`KeyFilter`] never refutes a key its build side holds.
    /// `keys` is the same for every unit of one execution. The default ignores them.
    ///
    /// # Errors
    /// Whatever reading the unit reports.
    fn read_keyed(
        &self,
        unit: usize,
        keys: &[ScanKeyFilter],
    ) -> Result<Vec<RecordBatch>, InterpError> {
        let _ = keys;
        self.read(unit)
    }

    /// This relation reading only `columns`, in that order, with a [`LOCATOR`] column appended
    /// that [`UnitSource::fetch`] resolves back to the row — or `None` when it cannot locate
    /// its rows, or judges that reading `columns` first would save nothing.
    ///
    /// The narrowed view has the same units, and each unit the same rows in the same order.
    fn narrowed(&self, columns: &[String]) -> Option<Box<dyn UnitSource + '_>> {
        let _ = columns;
        None
    }

    /// The rows a narrowed view reported under `locators`, every column, in `locators`' order.
    ///
    /// # Errors
    /// Whatever reading them reports, and [`InterpError::NotChunkable`] from a source that
    /// never narrows.
    fn fetch(&self, locators: &[u64]) -> Result<Vec<RecordBatch>, InterpError> {
        let _ = locators;
        Err(InterpError::NotChunkable)
    }

    /// Whether reading a unit can wait on storage or a network, so that the time it takes is not
    /// all CPU. A source already in memory says no and is spared the clock reads.
    fn may_wait(&self) -> bool {
        true
    }

    /// Whether [`UnitSource::read_keyed`] may drop rows its keys refute, which makes the scan's
    /// row count something other than the relation's. A source that never does reports the
    /// whole relation, so its scan is not marked as runtime-filtered.
    fn drops_refuted_rows(&self) -> bool {
        true
    }
}

/// The column a [narrowed](UnitSource::narrowed) source appends: a `UInt64` naming each row.
pub const LOCATOR: &str = "__bc_locator";

/// The driving scan of one worker's pipeline, read lazily: `units` of `src` stand in for
/// `sources[source_id]`.
pub(crate) struct LazyScan<'a> {
    pub(crate) source_id: usize,
    pub(crate) src: &'a dyn UnitSource,
    pub(crate) units: std::ops::Range<usize>,
}
