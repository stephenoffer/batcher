//! The vendored `parquet` (`third_party/README.md`) spreads a nullable column's packed values
//! out to their rows a validity byte at a time, where upstream moves them one at a time.
//!
//! These tests read nullable columns through the public Arrow reader, which is the code `bc-io`
//! runs, at null rates from none to all, plain and dictionary-encoded, with batch sizes that
//! start each read at every offset within a validity byte and with a selection that skips
//! runs of rows, and check every row against the arrays written. They go with
//! `third_party/parquet`: when a parquet release makes the patch unnecessary, delete them with it.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Schema};
use bytes::Bytes;
use parquet::arrow::arrow_reader::{ParquetRecordBatchReaderBuilder, RowSelection, RowSelector};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;

const ROWS: usize = 5_000;

/// A deterministic generator, so a failure reproduces.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
}

/// Three nullable columns of `ROWS` rows, each row null with probability `null_per_256 / 256`.
fn batch(null_per_256: u64, seed: u64) -> RecordBatch {
    let mut rng = Lcg(seed);
    let mut null = || rng.next() % 256 < null_per_256;
    let a: Int64Array = (0..ROWS as i64)
        .map(|i| (!null()).then_some(i * 7 % 101))
        .collect();
    let b: Float64Array = (0..ROWS)
        .map(|i| (!null()).then_some(i as f64 / 3.0))
        .collect();
    let c: Int32Array = (0..ROWS as i32).map(|i| (!null()).then_some(-i)).collect();
    let schema = Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Float64, true),
        Field::new("c", DataType::Int32, true),
    ]);
    let columns: Vec<ArrayRef> = vec![Arc::new(a), Arc::new(b), Arc::new(c)];
    RecordBatch::try_new(Arc::new(schema), columns).unwrap()
}

/// `batch` as a Parquet file with small pages and row groups, so reads cross both.
fn file(batch: &RecordBatch, dictionary: bool) -> Bytes {
    let props = WriterProperties::builder()
        .set_dictionary_enabled(dictionary)
        .set_data_page_row_count_limit(300)
        .set_write_batch_size(300)
        .set_max_row_group_row_count(Some(2_048))
        .build();
    let mut out = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut out, batch.schema(), Some(props)).unwrap();
    writer.write(batch).unwrap();
    writer.close().unwrap();
    Bytes::from(out)
}

fn read(data: &Bytes, batch_size: usize, selection: Option<RowSelection>) -> RecordBatch {
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(data.clone())
        .unwrap()
        .with_batch_size(batch_size);
    if let Some(selection) = selection {
        builder = builder.with_row_selection(selection);
    }
    let schema = builder.schema().clone();
    let batches: Vec<RecordBatch> = builder.build().unwrap().map(Result::unwrap).collect();
    concat_batches(&schema, &batches).unwrap()
}

/// Every row reads back as written -- its value where valid, null where null -- at null rates
/// from none to all, plain and dictionary-encoded, and with batch sizes that leave each read
/// starting at every offset within a validity byte.
#[test]
fn nullable_columns_read_back_row_for_row() {
    for (case, null_per_256) in [0, 13, 128, 255, 256].into_iter().enumerate() {
        let written = batch(null_per_256, 17 + case as u64);
        for dictionary in [false, true] {
            let data = file(&written, dictionary);
            for batch_size in [1, 7, 8, 9, 63, 64, 65, 1_000, 8_192] {
                let got = read(&data, batch_size, None);
                assert_eq!(
                    got, written,
                    "null rate {null_per_256}/256, dictionary {dictionary}, batch {batch_size}"
                );
            }
        }
    }
}

/// A read that skips runs of rows pads only the rows it keeps, and keeps the right ones.
#[test]
fn a_selection_reads_back_the_rows_it_keeps() {
    let written = batch(13, 99);
    let data = file(&written, false);
    let mut selectors = Vec::new();
    let mut kept = Vec::new();
    let (mut row, mut rng) = (0, Lcg(5));
    while row < ROWS {
        let run = (1 + rng.next() % 40) as usize;
        let run = run.min(ROWS - row);
        if rng.next() % 2 == 0 {
            selectors.push(RowSelector::select(run));
            kept.push(written.slice(row, run));
        } else {
            selectors.push(RowSelector::skip(run));
        }
        row += run;
    }
    let want = concat_batches(&written.schema(), &kept).unwrap();
    for batch_size in [3, 8, 100, 4_096] {
        let got = read(
            &data,
            batch_size,
            Some(RowSelection::from(selectors.clone())),
        );
        assert_eq!(got.num_rows(), want.num_rows());
        for (g, w) in got.columns().iter().zip(want.columns()) {
            assert_eq!(g.as_ref(), w.as_ref(), "batch {batch_size}");
            assert_eq!(g.null_count(), w.null_count(), "batch {batch_size}");
        }
    }
}
