//! Late materialization: decode a row group's predicate columns first, evaluate the caller's
//! own filter on them, and decode every other column only for the rows that survive.
//!
//! [`crate::row_filter`] pushes the *control plane's* predicate translation into the decode,
//! and only where it can prove arrow's comparison kernels agree with the engine's. That leaves
//! out most of what a `WHERE` clause holds — `LIKE`, a date range, anything the translation
//! cannot spell — and it never installs on a read of one row group, which is how the engine's
//! own workers read (`read_parquet_row_group`). ClickBench's
//! `SELECT * FROM hits WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10` therefore decoded
//! all 105 columns of all 10,000,000 rows to keep 646 of them.
//!
//! Here the predicate is opaque: a [`RowPredicate`] is the columns it reads and a function
//! from a batch of them to a keep mask. `bc-io` cannot evaluate the engine's expressions (the
//! crate DAG points the other way), so the caller supplies that function — `bc-py` hands in the
//! engine's own `Filter` predicate, evaluated by the same evaluator over the same normalized
//! columns the `Filter` above the scan sees. That is what makes removing rows here sound
//! without any of `row_filter`'s superset reasoning: the mask *is* the engine's mask, and the
//! engine still applies its `Filter` to whatever is returned.
//!
//! # When it pays, decided by measuring both
//!
//! Late materialization trades one straight decode of every column for a decode of the
//! predicate columns plus a selective decode of the rest. Whether that wins depends on things
//! no footer records: how many rows survive, how *scattered* they are (a fragmented selection
//! decodes more slowly per row than a straight one, and a page with one survivor is still
//! decompressed whole), and how wide the deferred columns are against the predicate's.
//! `row_filter` measured the same trade crossing over below 10 % selected on one shape, and
//! nothing about that figure carries to another.
//!
//! So the scan measures it. Until it has decided, it alternates — of the first `2 * SAMPLES`
//! row groups to start, even-numbered ones are read with the filter and odd ones without, and
//! any later one without — and times the decode per row each way. Once each
//! side has [`SAMPLES`] row groups it keeps the faster for the rest of the scan; a filter seen
//! keeping over [`CLEAR_LOSS`] of its rows is dropped without waiting. A wrong verdict costs
//! speed, never rows.
//!
//! The kept fraction cannot settle a win the same way, which is the measurement that argued
//! for timing both sides. Over ClickBench's DuckDB-written `hits`, a filter keeping *nothing*
//! still read slower than none on most shapes — 512 against 296 ns per row for
//! `URL LIKE '%google%' AND SearchPhrase <> ''`, 54 against 42 for `SearchPhrase <> ''` with
//! `ClientIP` and three integers deferred — because the selective decode still decompresses
//! every page holding a survivor, and a scattered selection leaves few pages without one. It
//! won, by 1.9x, where the deferred columns dwarf the predicate's: `SELECT *` behind a `LIKE`.
//!
//! # Prefiltering a read that does not install it
//!
//! A read without the filter installed still has the stages, and one thing a straight decode
//! does for every row is worth avoiding on its own: expanding each dictionary-encoded string
//! out of its dictionary into a fresh string buffer. Such a read ([`LateFilter::prefilter_read`])
//! decodes its small dictionary-encoded string columns as `Dictionary` (keys only), evaluates
//! every stage over the whole batch ([`LateFilter::prefilter`]), and casts only the survivors
//! back. Nothing is decoded twice and the selection never fragments, which is what loses the
//! filtered read its trade. TPC-H q12 at sf100 is the shape: `l_shipmode IN (..)` and three
//! date comparisons keep 0.5% of `lineitem`, scattered, so the filtered read lost to the plain
//! one, and the plain one spent 12% of the query's CPU in `extend_from_dictionary`.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

use arrow::array::{Array, BooleanArray, RecordBatch};
use arrow::buffer::BooleanBuffer;
use arrow::datatypes::{DataType, Field, FieldRef, Schema};
use arrow::error::ArrowError;
use parquet::arrow::arrow_reader::{
    ArrowPredicate, ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, RowFilter,
};
use parquet::basic::Encoding;
use parquet::schema::types::SchemaDescriptor;

/// A keep mask over a batch of a predicate's columns. Must return exactly one non-null value
/// per row; `true` keeps the row.
pub type MaskFn = dyn Fn(&RecordBatch) -> BooleanArray + Send + Sync;

/// One stage of a late-materialized read: the columns it decodes, and the mask it computes.
///
/// Stages run in order, each over only the rows every earlier stage kept, so a caller splitting
/// a conjunction should put the cheapest conjunct first — and must split only a conjunction
/// whose conjuncts cannot raise on the rows an earlier one removes.
#[derive(Clone)]
pub struct RowPredicate {
    /// The top-level column names the mask reads.
    pub columns: Vec<String>,
    /// The mask itself.
    pub mask: Arc<MaskFn>,
    /// Whether the mask also accepts its string columns as `Dictionary` arrays, and computes
    /// the same mask from them. See [`DictionaryRead`].
    pub dictionary: bool,
}

/// Uncompressed bytes per row above which a dictionary-encoded string chunk is decoded as plain
/// strings rather than as a `Dictionary`. A chunk under it holds at most a few thousand distinct
/// values, so a mask computed once per dictionary value is far cheaper than one per row.
const DICTIONARY_MAX_BYTES_PER_ROW: i64 = 2;

/// A row group whose dictionary-capable stages read their string columns as `Dictionary`.
///
/// Decoding a dictionary-encoded string column to plain strings copies every row's bytes out of
/// the dictionary (`OffsetBuffer::extend_from_dictionary`), which is most of what a filter on a
/// low-cardinality string costs: TPC-H's `l_shipinstruct = 'DELIVER IN PERSON' AND l_shipmode
/// IN ('AIR', 'AIR REG')` over sf100 `lineitem` spent a quarter of its CPU there. Read as a
/// `Dictionary`, the stage decodes only the keys and its mask is computed once per distinct
/// value, so the strings are copied only for the rows that survive -- and the columns are cast
/// back to the file's own types before the read returns, so a caller never sees the difference.
pub(crate) struct DictionaryRead {
    /// The file's Arrow schema with the chosen columns retyped as `Dictionary<Int32, _>`.
    pub(crate) schema: arrow::datatypes::SchemaRef,
    /// The retyped columns, by name, with the type each is cast back to.
    restore: Vec<(String, DataType)>,
    /// For a prefiltering read, the filter whose stages drop rows before the cast back.
    prefilter: Option<Arc<LateFilter>>,
}

impl DictionaryRead {
    /// Reader metadata decoding this read's columns as dictionaries, paired with `self` to cast
    /// them back; `None` when the file's metadata does not accept the retyped schema, in which
    /// case the caller keeps the plain decode.
    pub(crate) fn reader_metadata(
        self,
        amd: &ArrowReaderMetadata,
    ) -> Option<(ArrowReaderMetadata, Self)> {
        let options = ArrowReaderOptions::new().with_schema(self.schema.clone());
        ArrowReaderMetadata::try_new(amd.metadata().clone(), options)
            .ok()
            .map(|m| (m, self))
    }

    /// `batch` with every retyped column cast back to the file's type, after a prefiltering
    /// read's stages have dropped their rows ([`LateFilter::prefilter`]).
    pub(crate) fn restore(&self, batch: RecordBatch) -> Result<RecordBatch, ArrowError> {
        let batch = match &self.prefilter {
            Some(late) => late.prefilter(batch)?,
            None => batch,
        };
        let schema = batch.schema();
        let mut fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();
        let mut columns = batch.columns().to_vec();
        let mut changed = false;
        for (i, field) in schema.fields().iter().enumerate() {
            let Some((_, to)) = self.restore.iter().find(|(name, _)| name == field.name()) else {
                continue;
            };
            if field.data_type() == to {
                continue;
            }
            columns[i] = arrow::compute::cast(&columns[i], to)?;
            fields[i] = Arc::new(field.as_ref().clone().with_data_type(to.clone()));
            changed = true;
        }
        if !changed {
            return Ok(batch);
        }
        RecordBatch::try_new(
            Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
            columns,
        )
    }
}

/// Row groups each way the scan times before keeping the faster.
pub const SAMPLES: u64 = 3;

/// A kept fraction this high settles the question without sampling the unfiltered side.
/// Keeping most rows, the filter can save at most a fraction of the deferred columns' decode
/// while making all of it fragmented.
pub const CLEAR_LOSS: f64 = 0.5;

/// Rows the filtered side must have read before [`CLEAR_LOSS`] is trusted.
const CLEAR_LOSS_ROWS: u64 = 100_000;

const UNDECIDED: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;

/// What the reads taken one way have cost.
#[derive(Default)]
struct Side {
    units: AtomicU64,
    rows: AtomicU64,
    kept: AtomicU64,
    nanos: AtomicU64,
}

impl Side {
    fn add(&self, rows: u64, kept: u64, nanos: u64) {
        self.units.fetch_add(1, Ordering::Relaxed);
        self.rows.fetch_add(rows, Ordering::Relaxed);
        self.kept.fetch_add(kept, Ordering::Relaxed);
        self.nanos.fetch_add(nanos, Ordering::Relaxed);
    }

    /// Nanoseconds per row read, or `None` before any row has been.
    fn per_row(&self) -> Option<f64> {
        let rows = self.rows.load(Ordering::Relaxed);
        (rows > 0).then(|| self.nanos.load(Ordering::Relaxed) as f64 / rows as f64)
    }

    /// Nanoseconds per row removed, the rank [`LateFilter::prefilter`] runs its stages by: `0`
    /// before any row is seen, so an unmeasured stage is measured over whole batches first, and
    /// infinite while it has removed nothing.
    fn per_removed(&self) -> f64 {
        let rows = self.rows.load(Ordering::Relaxed);
        if rows == 0 {
            return 0.0;
        }
        let removed = rows.saturating_sub(self.kept.load(Ordering::Relaxed));
        if removed == 0 {
            return f64::INFINITY;
        }
        self.nanos.load(Ordering::Relaxed) as f64 / removed as f64
    }
}

/// A scan's late-materialization filter, shared by every worker reading its row groups.
pub struct LateFilter {
    predicates: Vec<RowPredicate>,
    started: AtomicU64,
    on: Side,
    off: Side,
    /// What prefiltering reads have kept ([`LateFilter::prefilter`]).
    pre: Side,
    /// What each stage has cost prefiltering reads, by its index in `predicates`.
    stage_costs: Vec<Side>,
    state: AtomicU8,
}

impl LateFilter {
    /// A filter running `predicates` in order. `None` when there is nothing to run, or when
    /// late materialization is disabled (`BATCHER_PARQUET_LATE_FILTER=0`).
    #[must_use]
    pub fn new(predicates: Vec<RowPredicate>) -> Option<Self> {
        if !enabled() || predicates.is_empty() || predicates.iter().any(|p| p.columns.is_empty()) {
            return None;
        }
        Some(Self {
            stage_costs: predicates.iter().map(|_| Side::default()).collect(),
            predicates,
            started: AtomicU64::new(0),
            on: Side::default(),
            off: Side::default(),
            pre: Side::default(),
            state: AtomicU8::new(UNDECIDED),
        })
    }

    /// Whether the next row group should be read with the filter installed.
    ///
    /// Undecided, the first `2 * SAMPLES` reads to start alternate and every later one reads
    /// without the filter. Alternating every start instead made the exploration as large as
    /// the scan's concurrency rather than [`SAMPLES`]: row groups are read in parallel, so by
    /// the time the first samples finished, half of everything already in flight had started
    /// the filtered way. On three sf10 `lineitem` files (18 row groups) TPC-H q6 read at least 8
    /// of 18 with a filter that cost ~120 ns a row against ~42 without, every query, since each
    /// scan decides afresh -- 225 ms against 130 ms with the filter disabled.
    pub(crate) fn install(&self) -> bool {
        match self.state.load(Ordering::Relaxed) {
            ON => true,
            OFF => false,
            _ => {
                let n = self.started.fetch_add(1, Ordering::Relaxed);
                n < 2 * SAMPLES && n.is_multiple_of(2)
            }
        }
    }

    /// Whether the scan is still timing both configurations, before any verdict.
    ///
    /// Only then must an uninstalled read skip the native row filter: it is the measured
    /// unfiltered side, and the native filter would make it a third configuration timed as if
    /// it were this one. Once the verdict is `OFF` the uninstalled read is simply the ordinary
    /// read, native row filter included.
    pub(crate) fn deciding(&self) -> bool {
        self.state.load(Ordering::Relaxed) == UNDECIDED
    }

    /// Record a row group of `rows` rows read in `nanos`, `installed` or not, keeping `kept`.
    pub(crate) fn record(&self, installed: bool, rows: u64, kept: u64, nanos: u64) {
        if self.state.load(Ordering::Relaxed) != UNDECIDED {
            return;
        }
        let side = if installed { &self.on } else { &self.off };
        side.add(rows, kept, nanos);
        if let Some(verdict) = self.verdict() {
            // Only the first verdict counts; a racing worker's later one is discarded.
            let _ = self.state.compare_exchange(
                UNDECIDED,
                verdict,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }

    /// The verdict the samples so far support, if any.
    fn verdict(&self) -> Option<u8> {
        let on_rows = self.on.rows.load(Ordering::Relaxed);
        let kept = self.on.kept.load(Ordering::Relaxed);
        if on_rows >= CLEAR_LOSS_ROWS && (kept as f64) > CLEAR_LOSS * on_rows as f64 {
            return Some(OFF);
        }
        if self.on.units.load(Ordering::Relaxed) < SAMPLES
            || self.off.units.load(Ordering::Relaxed) < SAMPLES
        {
            return None;
        }
        let (on, off) = (self.on.per_row()?, self.off.per_row()?);
        Some(if on <= off { ON } else { OFF })
    }

    /// Whether `rg` holds enough to defer for the filter to be worth installing on it at all.
    ///
    /// What the filter can save is the columns no stage reads; what it costs is the columns the
    /// stages do read, so the first must be at least as large as the second — deferring a narrow
    /// column behind a wide predicate can only cost. A *later* stage's columns count as read,
    /// not deferred: they are decoded under the earlier stages' selection, and a scattered
    /// selection leaves a survivor in nearly every page, so the pages are decompressed whole.
    /// ClickBench's `SearchPhrase <> '' AND Title LIKE '%Google%'` is the case: deferring
    /// `Title` behind `SearchPhrase` measured slower per row (1,846 against 1,438 ns), and only
    /// `URL` and `UserID` — a third of `Title`'s bytes — are left for the filter to skip.
    /// Measured in the footer's uncompressed bytes, which is what the decode handles. `columns`
    /// is the read's projection, `None` for every column.
    pub(crate) fn worth_deferring(
        &self,
        rg: &parquet::file::metadata::RowGroupMetaData,
        columns: Option<&[String]>,
    ) -> bool {
        let staged = |root: &String| self.predicates.iter().any(|p| p.columns.contains(root));
        let (mut decoded, mut deferred) = (0i64, 0i64);
        for chunk in rg.columns() {
            let Some(root) = chunk.column_path().parts().first() else {
                continue;
            };
            let size = chunk.uncompressed_size();
            if staged(root) {
                decoded += size;
            } else if columns.is_none_or(|cols| cols.iter().any(|c| c == root)) {
                deferred += size;
            }
        }
        deferred > 0 && deferred >= decoded
    }

    /// How row group `rg` reads its dictionary-capable stages' string columns, if any qualifies.
    ///
    /// A column qualifies when every stage reading it accepts a `Dictionary` and it qualifies
    /// for [`dictionary_read`] on `rg`.
    pub(crate) fn dictionary_read(
        &self,
        schema: &Schema,
        rg: &parquet::file::metadata::RowGroupMetaData,
    ) -> Option<DictionaryRead> {
        dictionary_read(schema, rg, |name| {
            let mut readers = self
                .predicates
                .iter()
                .filter(|p| p.columns.iter().any(|c| c == name));
            let first = readers.next();
            first.is_some_and(|p| p.dictionary) && readers.all(|p| p.dictionary)
        })
    }

    /// How a read of `rg` that does not install the filter should decode, if it should prefilter.
    ///
    /// Every string column no plain-reading stage needs, that [`dictionary_read`] accepts on
    /// `rg`: one only dictionary-accepting stages read, or one no stage reads at all, whose
    /// expansion for a rejected row is all the prefilter saves on it. `None` when no column
    /// qualifies, which leaves nothing to save, and once prefiltering reads have kept over
    /// [`CLEAR_LOSS`] of their rows, when evaluating the stages here only repeats the `Filter`.
    pub(crate) fn prefilter_read(
        self: &Arc<Self>,
        schema: &Schema,
        rg: &parquet::file::metadata::RowGroupMetaData,
    ) -> Option<DictionaryRead> {
        let rows = self.pre.rows.load(Ordering::Relaxed);
        if rows >= CLEAR_LOSS_ROWS
            && self.pre.kept.load(Ordering::Relaxed) as f64 > CLEAR_LOSS * rows as f64
        {
            return None;
        }
        let read = dictionary_read(schema, rg, |name| {
            self.predicates
                .iter()
                .filter(|p| p.columns.iter().any(|c| c == name))
                .all(|p| p.dictionary)
        })?;
        Some(DictionaryRead {
            prefilter: Some(Arc::clone(self)),
            ..read
        })
    }

    /// `batch`, as a [`Self::prefilter_read`] decoded it, without the rows a stage rejects. Run by
    /// [`DictionaryRead::restore`] ahead of its cast, so only survivors are cast back.
    ///
    /// Each stage sees its own columns, in the file's order, as the installed filter hands
    /// them over, and only the rows the stages before it kept, as the installed filter's later
    /// stages do: sound for the same reason the stages are, since a caller splits only a
    /// conjunction that cannot raise. A stage whose columns the read lacks, or whose mask does
    /// not fit, keeps every row, as [`Self::row_filter`] does: the `Filter` above still removes
    /// whatever it removes.
    ///
    /// The stages run cheapest per row removed first, as each has measured over this scan. Once
    /// the stages so far keep at most half the batch, the next is handed only its own columns at
    /// those rows and its mask is spread back over the batch ([`scatter`]); while they keep
    /// more, it reads every row and its mask is ANDed in. The batch itself is cut once, at the
    /// end, so narrowing never copies a column no stage reads. Order and narrowing change only
    /// the work, never the rows: every stage removes exactly the rows its mask rejects.
    /// Evaluating every stage over every row cost TPC-H q8 at sf100 19.3 ns a row over
    /// `lineitem`'s 600M rows, for three runtime join-key stages that keep 6.1%, 0.67% and all
    /// of them.
    pub(crate) fn prefilter(&self, batch: RecordBatch) -> Result<RecordBatch, ArrowError> {
        let rows = batch.num_rows();
        let mut order: Vec<usize> = (0..self.predicates.len()).collect();
        if order.len() > 1 {
            let ranks: Vec<f64> = self.stage_costs.iter().map(Side::per_removed).collect();
            order.sort_by(|&a, &b| ranks[a].total_cmp(&ranks[b]));
        }
        let schema = batch.schema();
        // The rows every stage so far keeps; `None` while that is all of them.
        let mut keep: Option<BooleanBuffer> = None;
        for i in order {
            let p = &self.predicates[i];
            let mut indices: Vec<usize> = p
                .columns
                .iter()
                .filter_map(|c| schema.index_of(c).ok())
                .collect();
            if indices.len() != p.columns.len() {
                continue;
            }
            indices.sort_unstable();
            let live = keep.as_ref().map_or(rows, BooleanBuffer::count_set_bits);
            if live == 0 {
                break;
            }
            let columns = batch.project(&indices)?;
            let narrow = keep.as_ref().filter(|_| live * 2 <= rows);
            let input = match narrow {
                Some(k) => arrow::compute::filter_record_batch(
                    &columns,
                    &BooleanArray::new(k.clone(), None),
                )?,
                None => columns,
            };
            let started = std::time::Instant::now();
            let mask = (p.mask)(&input);
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if mask.len() != input.num_rows() || mask.null_count() != 0 {
                continue;
            }
            self.stage_costs[i].add(input.num_rows() as u64, mask.true_count() as u64, nanos);
            let mask = mask.values();
            keep = Some(match (keep.as_ref(), narrow.is_some()) {
                (None, _) => mask.clone(),
                (Some(k), true) => scatter(k, mask),
                (Some(k), false) => k & mask,
            });
        }
        let kept = keep.as_ref().map_or(rows, BooleanBuffer::count_set_bits);
        self.pre.add(rows as u64, kept as u64, 0);
        match keep {
            Some(k) if kept < rows => {
                arrow::compute::filter_record_batch(&batch, &BooleanArray::new(k, None))
            }
            _ => Ok(batch),
        }
    }

    /// The parquet `RowFilter` running every stage, against the file's schema.
    pub(crate) fn row_filter(&self, descr: &SchemaDescriptor) -> RowFilter {
        let stages: Vec<Box<dyn ArrowPredicate>> = self
            .predicates
            .iter()
            .map(|p| {
                let projection =
                    crate::projection::exact_columns(descr, p.columns.iter().map(String::as_str));
                let mask = p.mask.clone();
                Box::new(ArrowPredicateFn::new(
                    projection,
                    move |batch: RecordBatch| {
                        let m = mask(&batch);
                        // A mask that does not fit its batch is a caller bug; keeping every row is
                        // the answer that cannot lose one.
                        Ok(if m.len() == batch.num_rows() && m.null_count() == 0 {
                            m
                        } else {
                            BooleanArray::from(vec![true; batch.num_rows()])
                        })
                    },
                )) as Box<dyn ArrowPredicate>
            })
            .collect();
        RowFilter::new(stages)
    }
}

/// `mask`, computed over the rows `keep` sets, spread back over every row `keep` covers: row
/// `i` is set when `keep` sets it and the mask set the row it became.
fn scatter(keep: &BooleanBuffer, mask: &BooleanBuffer) -> BooleanBuffer {
    let mut out = arrow::array::BooleanBufferBuilder::new(keep.len());
    out.append_n(keep.len(), false);
    for (j, i) in keep.set_indices().enumerate() {
        if mask.value(j) {
            out.set_bit(i, true);
        }
    }
    out.finish()
}

/// The prefiltering read of row group `rg` for a read `given` a filter, when `late` (the filter,
/// if worth deferring on `rg`, and whether it is installed) is not installed and the read does
/// not locate rows. See [`LateFilter::prefilter_read`].
pub(crate) fn prefiltering(
    given: Option<&Arc<LateFilter>>,
    late: Option<&(Arc<LateFilter>, bool)>,
    locate: bool,
    schema: &Schema,
    rg: Option<&parquet::file::metadata::RowGroupMetaData>,
) -> Option<DictionaryRead> {
    let installed = late.is_some_and(|(_, on)| *on);
    match (given, rg) {
        (Some(l), Some(rg)) if !installed && !locate => l.prefilter_read(schema, rg),
        _ => None,
    }
}

/// How row group `rg` reads the string columns `accepts` admits as `Dictionary`, if any.
///
/// A column qualifies when `accepts` admits it, it is a top-level `Utf8`/`LargeUtf8` column of
/// `schema` (the file's Arrow schema), and its chunk is dictionary-encoded throughout and small
/// per row (see [`DICTIONARY_MAX_BYTES_PER_ROW`]). `None` when no column qualifies.
pub(crate) fn dictionary_read(
    schema: &Schema,
    rg: &parquet::file::metadata::RowGroupMetaData,
    accepts: impl Fn(&str) -> bool,
) -> Option<DictionaryRead> {
    let rows = rg.num_rows().max(1);
    let mut fields: Vec<FieldRef> = schema.fields().iter().cloned().collect();
    let mut restore = Vec::new();
    for (i, field) in schema.fields().iter().enumerate() {
        let name = field.name();
        if !accepts(name) {
            continue;
        }
        let Some(chunk) = dictionary_chunk(field, rg) else {
            continue;
        };
        if chunk.uncompressed_size() > DICTIONARY_MAX_BYTES_PER_ROW * rows {
            continue;
        }
        fields[i] = as_dictionary(field);
        restore.push((name.clone(), field.data_type().clone()));
    }
    (!restore.is_empty()).then(|| DictionaryRead {
        schema: Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())),
        restore,
        prefilter: None,
    })
}

/// `field`'s chunk on `rg`, when `field` is a top-level `Utf8`/`LargeUtf8` column and the chunk is
/// dictionary-encoded throughout.
fn dictionary_chunk<'m>(
    field: &Field,
    rg: &'m parquet::file::metadata::RowGroupMetaData,
) -> Option<&'m parquet::file::metadata::ColumnChunkMetaData> {
    if !matches!(field.data_type(), DataType::Utf8 | DataType::LargeUtf8) {
        return None;
    }
    let name = field.name();
    let chunk = rg
        .columns()
        .iter()
        .find(|c| c.column_path().parts() == std::slice::from_ref(name))?;
    dictionary_encoded(chunk).then_some(chunk)
}

/// Whether `chunk` stores a dictionary page and encodes every data page against it.
fn dictionary_encoded(chunk: &parquet::file::metadata::ColumnChunkMetaData) -> bool {
    let all_dictionary = chunk.page_encoding_stats_mask().is_none_or(|m| {
        m.is_only(Encoding::RLE_DICTIONARY) || m.is_only(Encoding::PLAIN_DICTIONARY)
    });
    chunk.dictionary_page_offset().is_some() && all_dictionary
}

/// The `columns` whose chunk in row group `row_group` of `uri` is dictionary-encoded throughout
/// and at most [`DICTIONARY_MAX_BYTES_PER_ROW`] uncompressed bytes a row: the string group keys a
/// scan gains by handing on as a `Dictionary` rather than as plain strings.
///
/// Grouping on a key's codes spares expanding every row out of its dictionary, and it costs
/// something per row group. A chunk stored plain is encoded to a dictionary, hashing every value,
/// and each row group's codes are its own, so the groups are reconciled by value. On a key of a
/// few distinct values that cost is small and the saving real (TPC-H q1's two flags). On one like
/// ClickBench's `URL`, millions of distinct values over 100M rows, the cost is most of what
/// grouping on plain strings costs and the saving is none.
///
/// One row group stands for the scan: a scan's row groups share their writer's settings, and
/// every batch of the scan must carry one schema, so the choice cannot be made per row group.
/// An unreadable footer keeps nothing, which is the plain read the engine falls back to anyway.
pub fn small_dictionary_columns(uri: &str, row_group: usize, columns: &[String]) -> Vec<String> {
    let Ok(metas) = crate::load_metadata_many(&[uri.to_string()]) else {
        return Vec::new();
    };
    let Some(Some(meta)) = metas.into_iter().next() else {
        return Vec::new();
    };
    let Some(rg) = meta.metadata().row_groups().get(row_group) else {
        return Vec::new();
    };
    let budget = DICTIONARY_MAX_BYTES_PER_ROW * rg.num_rows().max(1);
    columns
        .iter()
        .filter(|name| {
            rg.columns()
                .iter()
                .find(|c| c.column_path().parts() == std::slice::from_ref(*name))
                .is_some_and(|c| dictionary_encoded(c) && c.uncompressed_size() <= budget)
        })
        .cloned()
        .collect()
}

/// `field` retyped `Dictionary<Int32, _>` over its own type.
fn as_dictionary(field: &Field) -> FieldRef {
    let dict = DataType::Dictionary(
        Box::new(DataType::Int32),
        Box::new(field.data_type().clone()),
    );
    Arc::new(field.clone().with_data_type(dict))
}

/// How row group `rg` decodes its strings as `Dictionary`, `None` for a locating read or one with
/// nothing to decode so.
///
/// An installed filter's stage columns, cast back before the read returns; else a prefiltering
/// read's, which replaces the native row filter; else the columns of the native row filter
/// (`native_cols`), when it installs. A locating read decodes plain: a supplied schema would
/// restate its row-number column. On top of whichever applies, the caller's `keep` columns decode
/// as `Dictionary` and are left so ([`keeping`]).
pub(crate) fn decoding(
    prefilter: Option<DictionaryRead>,
    late: Option<&(Arc<LateFilter>, bool)>,
    native_cols: Option<&[String]>,
    keep: &[String],
    schema: &Schema,
    rg: Option<&parquet::file::metadata::RowGroupMetaData>,
) -> Option<DictionaryRead> {
    let rg = rg?;
    let chosen = prefilter.or_else(|| match late {
        Some((l, true)) => l.dictionary_read(schema, rg),
        _ => native_cols
            .and_then(|cols| dictionary_read(schema, rg, |name| cols.iter().any(|c| c == name))),
    });
    keeping(chosen, keep, schema, rg)
}

/// `read` with the `keep` columns also decoded as `Dictionary` and never cast back: a caller that
/// reads a column only to group on it groups on its codes (`bc_interp::dictionary_group_keys`).
/// A column qualifies where its chunk on `rg` is dictionary-encoded throughout; one `read` already
/// retypes is dropped from its cast back.
fn keeping(
    read: Option<DictionaryRead>,
    keep: &[String],
    schema: &Schema,
    rg: &parquet::file::metadata::RowGroupMetaData,
) -> Option<DictionaryRead> {
    let kept: Vec<usize> = schema
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| keep.contains(f.name()) && dictionary_chunk(f, rg).is_some())
        .map(|(i, _)| i)
        .collect();
    if kept.is_empty() {
        return read;
    }
    let mut read = read.unwrap_or_else(|| DictionaryRead {
        schema: Arc::new(schema.clone()),
        restore: Vec::new(),
        prefilter: None,
    });
    let mut fields: Vec<FieldRef> = read.schema.fields().iter().cloned().collect();
    for i in kept {
        let field = schema.field(i);
        fields[i] = as_dictionary(field);
        read.restore.retain(|(name, _)| name != field.name());
    }
    read.schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    Some(read)
}

/// Whether late materialization is enabled (`BATCHER_PARQUET_LATE_FILTER=0` disables it).
///
/// The A/B switch it was measured with, in the shape `row_filter_enabled` already uses: one
/// binary run both ways separates the effect from a shared machine's noise where two builds
/// cannot.
fn enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("BATCHER_PARQUET_LATE_FILTER").as_deref() != Ok("0"))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Int64Array, StringArray};
    use arrow::compute::filter_record_batch;
    use arrow::datatypes::{DataType, Field, Schema};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;

    use super::*;

    /// A file of `rows` rows in row groups of `per_group`: `a` = 0..rows (every 11th null),
    /// `s` a wide text column (every 5th null), `b` = a * 3. Small pages, so a selective read
    /// can skip some.
    fn write(path: &std::path::Path, rows: i64, per_group: usize, dictionary: bool) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("b", DataType::Int64, false),
        ]));
        let a = Int64Array::from(
            (0..rows)
                .map(|i| (i % 11 != 0).then_some(i))
                .collect::<Vec<_>>(),
        );
        let s = StringArray::from(
            (0..rows)
                .map(|i| (i % 5 != 0).then(|| format!("row-{i}-{}", "x".repeat((i % 40) as usize))))
                .collect::<Vec<_>>(),
        );
        let b = Int64Array::from((0..rows).map(|i| i * 3).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(a) as ArrayRef, Arc::new(s), Arc::new(b)],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(per_group))
            .set_data_page_row_count_limit(500)
            .set_write_batch_size(500)
            .set_dictionary_enabled(dictionary)
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut w = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    /// `a % 7 == 3`, null-free, over a batch holding `a`.
    fn mask(batch: &RecordBatch) -> BooleanArray {
        let a = batch
            .column_by_name("a")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        a.iter()
            .map(|v| Some(v.is_some_and(|v| v % 7 == 3)))
            .collect()
    }

    fn filter_of(columns: &[&str]) -> LateFilter {
        LateFilter::new(vec![RowPredicate {
            columns: columns.iter().map(|c| (*c).to_string()).collect(),
            mask: Arc::new(mask),
            dictionary: false,
        }])
        .unwrap()
    }

    /// Row group `rg` of `path`, read by arrow-rs's own synchronous reader and filtered by
    /// `mask` — the oracle a late-materialized read must equal, row for row and in order.
    fn oracle(path: &std::path::Path, rg: usize) -> RecordBatch {
        let file = std::fs::File::open(path).unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .with_row_groups(vec![rg])
            .build()
            .unwrap();
        let batches: Vec<RecordBatch> = reader.map(Result::unwrap).collect();
        let all = concat(&batches);
        filter_record_batch(&all, &mask(&all)).unwrap()
    }

    fn concat(batches: &[RecordBatch]) -> RecordBatch {
        arrow::compute::concat_batches(&batches[0].schema(), batches).unwrap()
    }

    fn read(path: &std::path::Path, rg: usize, late: &Arc<LateFilter>) -> RecordBatch {
        let uri = path.to_str().unwrap();
        concat(
            &crate::read_parquet_row_group_late(uri, rg, None, 1024, None, Some(late), false, &[])
                .unwrap(),
        )
    }

    /// With the filter installed, a row group comes back as exactly the rows the mask keeps —
    /// every column, nulls and all, in file order — for plain and dictionary encodings alike.
    #[test]
    fn an_installed_filter_returns_exactly_the_masked_rows() {
        let dir = std::env::temp_dir().join(format!("bcio_late_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for dictionary in [false, true] {
            let path = dir.join(format!("t{dictionary}.parquet"));
            write(&path, 20_000, 6_000, dictionary);
            let late = Arc::new(filter_of(&["a"]));
            late.state.store(ON, Ordering::Relaxed);
            for rg in 0..4 {
                let want = oracle(&path, rg);
                assert!(want.num_rows() > 0);
                assert_eq!(
                    read(&path, rg, &late),
                    want,
                    "rg {rg}, dictionary {dictionary}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A file whose `m` is a low-cardinality string (five values, every 7th null), `u` a unique
    /// string per row, and `b` an integer payload.
    fn write_categorical(path: &std::path::Path, rows: usize, per_group: usize) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("m", DataType::Utf8, true),
            Field::new("u", DataType::Utf8, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let modes = ["AIR", "MAIL", "RAIL", "SHIP", "TRUCK"];
        let m = StringArray::from(
            (0..rows)
                .map(|i| (i % 7 != 0).then_some(modes[(i * 31 + i / 3) % 5]))
                .collect::<Vec<_>>(),
        );
        let u = StringArray::from((0..rows).map(|i| format!("u{i}")).collect::<Vec<_>>());
        let b = Int64Array::from((0..rows as i64).collect::<Vec<_>>());
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(m) as ArrayRef, Arc::new(u), Arc::new(b)],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(per_group))
            .set_data_page_row_count_limit(1_000)
            .set_write_batch_size(1_000)
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut w = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();
    }

    /// `m IN ('MAIL', 'SHIP')` as a mask over either a plain or a dictionary-encoded `m`,
    /// recording in `saw` whether it was handed a dictionary.
    fn mode_mask(saw: Arc<std::sync::atomic::AtomicBool>) -> Arc<MaskFn> {
        Arc::new(move |batch: &RecordBatch| {
            let col = batch.column_by_name("m").unwrap();
            let decoded = match col.data_type() {
                DataType::Dictionary(_, _) => {
                    saw.store(true, Ordering::Relaxed);
                    arrow::compute::cast(col, &DataType::Utf8).unwrap()
                }
                _ => col.clone(),
            };
            let s = decoded.as_any().downcast_ref::<StringArray>().unwrap();
            s.iter()
                .map(|v| Some(matches!(v, Some("MAIL" | "SHIP"))))
                .collect()
        })
    }

    /// A dictionary-capable stage reads a low-cardinality string as a `Dictionary` and returns
    /// exactly the rows the plain read keeps, with every column in the file's own type; a stage
    /// that does not accept dictionaries, or a high-cardinality column, keeps the plain decode.
    #[test]
    fn a_dictionary_stage_returns_the_plain_reads_rows_and_types() {
        let dir = std::env::temp_dir().join(format!("bcio_late_dict_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write_categorical(&path, 40_000, 10_000);
        let uri = path.to_str().unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let file_schema = builder.schema().clone();
        let meta = builder.metadata().clone();
        let all: Vec<RecordBatch> = builder.build().unwrap().map(Result::unwrap).collect();
        let all = concat(&all);
        let plain_saw = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let want_mask = mode_mask(plain_saw)(&all);
        let want = filter_record_batch(&all, &want_mask).unwrap();
        assert!(want.num_rows() > 0 && want.num_rows() < all.num_rows());

        for dictionary in [true, false] {
            let saw = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let late = Arc::new(
                LateFilter::new(vec![RowPredicate {
                    columns: vec!["m".to_string()],
                    mask: mode_mask(saw.clone()),
                    dictionary,
                }])
                .unwrap(),
            );
            late.state.store(ON, Ordering::Relaxed);
            assert_eq!(
                late.dictionary_read(&file_schema, meta.row_group(0))
                    .is_some(),
                dictionary
            );
            let got: Vec<RecordBatch> = (0..4)
                .flat_map(|rg| {
                    crate::read_parquet_row_group_late(
                        uri,
                        rg,
                        None,
                        4096,
                        None,
                        Some(&late),
                        false,
                        &[],
                    )
                    .unwrap()
                })
                .collect();
            let got = concat(&got);
            assert_eq!(got.schema(), want.schema(), "dictionary {dictionary}");
            assert_eq!(got, want, "dictionary {dictionary}");
            assert_eq!(saw.load(Ordering::Relaxed), dictionary);
        }

        // The unique column is far past the per-row budget, so a stage over it reads plain.
        let unique = LateFilter::new(vec![RowPredicate {
            columns: vec!["u".to_string()],
            mask: Arc::new(|b: &RecordBatch| BooleanArray::from(vec![true; b.num_rows()])),
            dictionary: true,
        }])
        .unwrap();
        assert!(unique
            .dictionary_read(&file_schema, meta.row_group(0))
            .is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `a` and `b`, both `0..n`.
    fn ab_batch(n: i64) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]));
        let col = || Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef;
        RecordBatch::try_new(schema, vec![col(), col()]).unwrap()
    }

    /// A stage keeping the rows of `column` that `keep` accepts, counting the rows it is handed.
    fn counted(
        column: &'static str,
        keep: fn(i64) -> bool,
        seen: &Arc<std::sync::atomic::AtomicUsize>,
    ) -> RowPredicate {
        let seen = Arc::clone(seen);
        RowPredicate {
            columns: vec![column.to_string()],
            mask: Arc::new(move |batch: &RecordBatch| {
                seen.fetch_add(batch.num_rows(), Ordering::Relaxed);
                let values = batch
                    .column(0)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap();
                values.values().iter().map(|&v| Some(keep(v))).collect()
            }),
            dictionary: false,
        }
    }

    fn a_column(batch: &RecordBatch) -> Vec<i64> {
        let a = batch.column_by_name("a").unwrap();
        a.as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .values()
            .to_vec()
    }

    /// A prefiltering read's later stages are handed only the rows the stages before them kept,
    /// and the rows returned are those every stage keeps, in order: the third stage here sees
    /// the 50 rows of 1,000 the first two keep, and its mask is spread back to the right ones.
    #[test]
    fn a_prefilter_stage_sees_only_the_rows_the_stages_before_it_kept() {
        let (first, second, third) = (Arc::default(), Arc::default(), Arc::default());
        let late = LateFilter::new(vec![
            counted("a", |v| v % 10 == 0, &first),
            counted("b", |v| v % 4 == 0, &second),
            counted("a", |v| v % 3 == 0, &third),
        ])
        .unwrap();
        let out = late.prefilter(ab_batch(1_000)).unwrap();
        assert_eq!(
            a_column(&out),
            (0..1_000).filter(|v| v % 60 == 0).collect::<Vec<_>>()
        );
        assert_eq!(first.load(Ordering::Relaxed), 1_000);
        assert_eq!(
            second.load(Ordering::Relaxed),
            100,
            "the second stage read every row"
        );
        assert_eq!(third.load(Ordering::Relaxed), 50);
    }

    /// A stage keeping most of its batch is not cut for: its mask is ANDed into the next stage's,
    /// which is handed the whole batch, and the rows returned still pass both.
    #[test]
    fn a_prefilter_stage_keeping_most_rows_is_anded_into_the_next() {
        let (first, second) = (Arc::default(), Arc::default());
        let late = LateFilter::new(vec![
            counted("a", |v| v % 10 != 0, &first),
            counted("b", |v| v % 2 == 0, &second),
        ])
        .unwrap();
        let out = late.prefilter(ab_batch(1_000)).unwrap();
        let want: Vec<i64> = (0..1_000).filter(|v| v % 10 != 0 && v % 2 == 0).collect();
        assert_eq!(a_column(&out), want);
        assert_eq!(second.load(Ordering::Relaxed), 1_000);
    }

    /// Once measured, the stage cheaper per row removed runs first, though listed second: one
    /// keeping 10% at 1 ns a row goes ahead of one keeping 1% at 20 ns, which then reads only
    /// the cheap one's survivors.
    #[test]
    fn a_prefilter_runs_the_cheaper_stage_per_row_removed_first() {
        let (dear, cheap) = (Arc::default(), Arc::default());
        let late = LateFilter::new(vec![
            counted("a", |v| v % 100 == 0, &dear),
            counted("b", |v| v % 10 == 0, &cheap),
        ])
        .unwrap();
        late.stage_costs[0].add(1_000, 10, 20_000);
        late.stage_costs[1].add(1_000, 100, 1_000);
        let out = late.prefilter(ab_batch(1_000)).unwrap();
        assert_eq!(
            a_column(&out),
            (0..1_000).filter(|v| v % 100 == 0).collect::<Vec<_>>()
        );
        assert_eq!(cheap.load(Ordering::Relaxed), 1_000);
        assert_eq!(
            dear.load(Ordering::Relaxed),
            100,
            "the dear stage ran first"
        );
    }

    /// Only a dictionary-encoded string column with a small dictionary is worth keeping as a
    /// group key: one of a few values qualifies; one of thousands of long distinct values, and
    /// one written without a dictionary, do not; a column the file lacks is dropped.
    #[test]
    fn only_a_small_dictionary_is_kept() {
        use parquet::schema::types::ColumnPath;
        let dir = std::env::temp_dir().join(format!("bcio_small_dict_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("keys.parquet");
        let rows = 4_000usize;
        let strings = |f: &dyn Fn(usize) -> String| -> ArrayRef {
            Arc::new(StringArray::from((0..rows).map(f).collect::<Vec<_>>()))
        };
        let schema = Arc::new(Schema::new(vec![
            Field::new("flag", DataType::Utf8, false),
            Field::new("url", DataType::Utf8, false),
            Field::new("plain", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                strings(&|i| ["A", "N", "R"][i % 3].to_string()),
                strings(&|i| format!("https://example.com/page/{i}/{}", "x".repeat(i % 50))),
                strings(&|i| ["F", "O"][i % 2].to_string()),
            ],
        )
        .unwrap();
        let props = WriterProperties::builder()
            .set_column_dictionary_enabled(ColumnPath::from("plain"), false)
            .build();
        let file = std::fs::File::create(&path).unwrap();
        let mut w = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        w.write(&batch).unwrap();
        w.close().unwrap();

        let uri = path.to_str().unwrap();
        let ask: Vec<String> = ["flag", "url", "plain", "missing"]
            .map(String::from)
            .to_vec();
        assert_eq!(small_dictionary_columns(uri, 0, &ask), ["flag".to_string()]);
        assert!(
            small_dictionary_columns(uri, 9, &ask).is_empty(),
            "no such row group"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Off, with no small dictionary-encoded string to spare, a row group comes back whole — a
    /// superset the caller's `Filter` reduces to the same rows.
    #[test]
    fn an_uninstalled_filter_returns_every_row() {
        let dir = std::env::temp_dir().join(format!("bcio_late_off_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write(&path, 9_000, 3_000, true);
        let late = Arc::new(filter_of(&["a"]));
        late.state.store(OFF, Ordering::Relaxed);
        let got = read(&path, 1, &late);
        assert_eq!(got.num_rows(), 3_000);
        assert_eq!(
            filter_record_batch(&got, &mask(&got)).unwrap(),
            oracle(&path, 1)
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `b % 7 == 3`, over a batch holding `b`.
    fn b_mask(batch: &RecordBatch) -> BooleanArray {
        let b = batch
            .column_by_name("b")
            .unwrap()
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        b.iter()
            .map(|v| Some(v.is_some_and(|v| v % 7 == 3)))
            .collect()
    }

    /// Off, the filter still prefilters a read with a small dictionary-encoded string to spare
    /// the expansion of: whether a stage reads it as a `Dictionary` or no stage reads it, the
    /// read keeps exactly the masked rows, each column in the file's own type. A column a plain
    /// stage reads stays plain, which leaves nothing to spare and every row returned; and once
    /// prefiltering has kept most of what it read, it stops.
    #[test]
    fn an_uninstalled_filter_prefilters_a_dictionary_read() {
        let dir = std::env::temp_dir().join(format!("bcio_late_pre_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write_categorical(&path, 40_000, 10_000);
        let uri = path.to_str().unwrap();
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(&path).unwrap()).unwrap();
        let (file_schema, meta) = (builder.schema().clone(), builder.metadata().clone());
        let all: Vec<RecordBatch> = builder.build().unwrap().map(Result::unwrap).collect();
        let all = concat(&all);
        let unseen = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let by_b = filter_record_batch(&all, &b_mask(&all)).unwrap();
        let by_m = filter_record_batch(&all, &mode_mask(unseen)(&all)).unwrap();

        let saw = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let cases: [(&str, Arc<MaskFn>, bool, &RecordBatch); 3] = [
            ("b", Arc::new(b_mask), false, &by_b),
            ("m", mode_mask(saw.clone()), true, &by_m),
            ("m", mode_mask(Arc::default()), false, &all),
        ];
        for (column, mask, dictionary, want) in cases {
            let late = Arc::new(
                LateFilter::new(vec![RowPredicate {
                    columns: vec![column.to_string()],
                    mask,
                    dictionary,
                }])
                .unwrap(),
            );
            late.state.store(OFF, Ordering::Relaxed);
            let got: Vec<RecordBatch> = (0..4)
                .flat_map(|rg| {
                    crate::read_parquet_row_group_late(
                        uri,
                        rg,
                        None,
                        4096,
                        None,
                        Some(&late),
                        false,
                        &[],
                    )
                    .unwrap()
                })
                .collect();
            let got = concat(&got);
            let case = format!("stage on {column}, dictionary {dictionary}");
            assert_eq!(got.schema(), all.schema(), "{case}");
            assert_eq!(&got, want, "{case}");
        }
        assert!(
            saw.load(Ordering::Relaxed),
            "the dictionary stage saw a plain column"
        );

        let late = Arc::new(filter_of(&["b"]));
        assert!(late
            .prefilter_read(&file_schema, meta.row_group(0))
            .is_some());
        late.pre.add(CLEAR_LOSS_ROWS, CLEAR_LOSS_ROWS, 0);
        assert!(late
            .prefilter_read(&file_schema, meta.row_group(0))
            .is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A kept column the file stores dictionary-encoded comes back as `Dictionary`, holding the
    /// values the plain read holds, and every other column comes back as it would have; without
    /// `keep` nothing changes.
    #[test]
    fn a_kept_column_comes_back_dictionary_encoded() {
        let dir = std::env::temp_dir().join(format!("bcio_late_keep_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write_categorical(&path, 40_000, 10_000);
        let uri = path.to_str().unwrap();
        let read = |keep: &[String]| -> RecordBatch {
            let got: Vec<RecordBatch> = (0..4)
                .flat_map(|rg| {
                    crate::read_parquet_row_group_late(uri, rg, None, 4096, None, None, false, keep)
                        .unwrap()
                })
                .collect();
            concat(&got)
        };
        let plain = read(&[]);
        assert!(plain
            .schema()
            .fields()
            .iter()
            .all(|f| !matches!(f.data_type(), DataType::Dictionary(..))));
        let kept = read(&["m".to_string()]);
        let m = kept.schema().index_of("m").unwrap();
        assert_eq!(
            kept.schema().field(m).data_type(),
            &DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8))
        );
        assert_eq!(
            &arrow::compute::cast(kept.column(m), &DataType::Utf8).unwrap(),
            plain.column(m)
        );
        for (i, field) in plain.schema().fields().iter().enumerate() {
            if i != m {
                assert_eq!(kept.schema().field(i), field.as_ref());
                assert_eq!(kept.column(i), plain.column(i));
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A projection the first stage already covers has nothing to defer, so the filter is not
    /// worth installing; one that adds a wide column is.
    #[test]
    fn deferring_needs_a_column_the_first_stage_does_not_read() {
        use parquet::file::reader::FileReader;
        let dir = std::env::temp_dir().join(format!("bcio_late_defer_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write(&path, 6_000, 6_000, false);
        let file = std::fs::File::open(&path).unwrap();
        let reader = parquet::file::serialized_reader::SerializedFileReader::new(file).unwrap();
        let rg = reader.metadata().row_group(0);
        let cols = |names: &[&str]| names.iter().map(|c| (*c).to_string()).collect::<Vec<_>>();
        let late = filter_of(&["a"]);
        assert!(!late.worth_deferring(rg, Some(&cols(&["a"]))));
        assert!(late.worth_deferring(rg, Some(&cols(&["a", "s"]))));
        assert!(late.worth_deferring(rg, None));
        // A wide predicate column guarding a narrow deferred one is not worth it.
        let wide = filter_of(&["s"]);
        assert!(!wide.worth_deferring(rg, Some(&cols(&["s", "b"]))));
        // Nor is a wide column read by a *later* stage: it is decoded, not deferred.
        let staged = LateFilter::new(vec![
            RowPredicate {
                columns: cols(&["a"]),
                mask: Arc::new(mask),
                dictionary: false,
            },
            RowPredicate {
                columns: cols(&["s"]),
                mask: Arc::new(mask),
                dictionary: false,
            },
        ])
        .unwrap();
        assert!(!staged.worth_deferring(rg, Some(&cols(&["a", "s", "b"]))));
        assert!(late.worth_deferring(rg, Some(&cols(&["a", "s", "b"]))));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The verdict keeps whichever side read faster per row once both have their samples, and
    /// drops a filter that keeps most of its rows without sampling the other side at all.
    #[test]
    fn the_verdict_follows_the_measurement() {
        let faster_filtered = filter_of(&["a"]);
        for _ in 0..SAMPLES {
            assert_eq!(faster_filtered.state.load(Ordering::Relaxed), UNDECIDED);
            faster_filtered.record(true, 100_000, 1_000, 1_000_000);
            faster_filtered.record(false, 100_000, 100_000, 2_000_000);
        }
        assert_eq!(faster_filtered.state.load(Ordering::Relaxed), ON);
        assert!(faster_filtered.install());

        let slower_filtered = filter_of(&["a"]);
        for _ in 0..SAMPLES {
            slower_filtered.record(true, 100_000, 1_000, 3_000_000);
            slower_filtered.record(false, 100_000, 100_000, 2_000_000);
        }
        assert_eq!(slower_filtered.state.load(Ordering::Relaxed), OFF);
        assert!(!slower_filtered.install());

        let permissive = filter_of(&["a"]);
        permissive.record(true, 200_000, 150_000, 1_000);
        assert_eq!(permissive.state.load(Ordering::Relaxed), OFF);

        // Undecided, it alternates, starting with the filter on.
        let fresh = filter_of(&["a"]);
        assert!(fresh.install());
        assert!(!fresh.install());
        assert!(fresh.install());
    }

    /// However many reads start before a verdict, exactly `SAMPLES` of them carry the filter,
    /// all among the first `2 * SAMPLES`: the exploration is bounded by the samples it needs,
    /// not by how many row groups the scan has in flight.
    #[test]
    fn an_undecided_scan_installs_only_its_samples() {
        let fresh = filter_of(&["a"]);
        let starts: Vec<bool> = (0..40).map(|_| fresh.install()).collect();
        assert_eq!(starts.iter().filter(|&&on| on).count() as u64, SAMPLES);
        let window = usize::try_from(2 * SAMPLES).unwrap();
        assert!(starts[window..].iter().all(|&on| !on));
        // The verdict still arrives from those samples, and then governs every read.
        for _ in 0..SAMPLES {
            fresh.record(true, 100_000, 1_000, 1_000_000);
            fresh.record(false, 100_000, 100_000, 2_000_000);
        }
        assert!((0..10).all(|_| fresh.install()));
    }

    /// A mask that does not fit its batch keeps every row rather than losing any.
    #[test]
    fn a_misfit_mask_keeps_every_row() {
        let dir = std::env::temp_dir().join(format!("bcio_late_misfit_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.parquet");
        write(&path, 3_000, 3_000, false);
        let late = Arc::new(
            LateFilter::new(vec![RowPredicate {
                columns: vec!["a".to_string()],
                mask: Arc::new(|_: &RecordBatch| BooleanArray::from(vec![false; 3])),
                dictionary: false,
            }])
            .unwrap(),
        );
        late.state.store(ON, Ordering::Relaxed);
        assert_eq!(read(&path, 0, &late).num_rows(), 3_000);
        std::fs::remove_dir_all(&dir).ok();
    }
}
