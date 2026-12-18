//! A pushed predicate on a DECIMAL column prunes by the column's value, not its stored integer.
//!
//! Parquet stores a DECIMAL unscaled: `-5.00` at scale 2 is the integer `-500`, and that is what
//! its statistics, page index and bloom filter hold. A pushed predicate carries the logical value,
//! `-5`, so comparing the two directly prunes every block that holds the value. TPC-DS's
//! `ca_gmt_offset = -5` did exactly that and read no row of `customer_address`. These tests write
//! a DECIMAL column across several row groups, with page indexes and a bloom filter, and hold
//! each pruning path to the rows the predicate selects.

use std::sync::Arc;

use arrow::array::{ArrayRef, Decimal128Array, Int64Array, RecordBatch};
use arrow::datatypes::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use parquet::file::properties::{EnabledStatistics, WriterProperties};

const ROWS: usize = 4_000;
const ROW_GROUP: usize = 1_000;

/// `g` takes -8.00 .. -3.00 in steps of one, except that only the first two row groups hold
/// -5.00; `k` is the row number.
fn write(path: &std::path::Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("g", DataType::Decimal128(5, 2), true),
    ]));
    let g: Decimal128Array = (0..ROWS)
        .map(|i| {
            let whole = -8 + (i % 6) as i128;
            let whole = if whole == -5 && i >= 2 * ROW_GROUP {
                -4
            } else {
                whole
            };
            Some(whole * 100)
        })
        .collect::<Decimal128Array>()
        .with_precision_and_scale(5, 2)
        .unwrap();
    let k = Int64Array::from_iter_values(0..ROWS as i64);
    let batch =
        RecordBatch::try_new(schema.clone(), vec![Arc::new(k) as ArrayRef, Arc::new(g)]).unwrap();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(ROW_GROUP))
        .set_data_page_row_count_limit(100)
        .set_write_batch_size(100)
        .set_statistics_enabled(EnabledStatistics::Page)
        .set_bloom_filter_enabled(true)
        .build();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// How many rows of the file a predicate-pruned read returns with `g` equal to `whole`.
fn matching(uri: &str, predicate: &str, whole: i128) -> usize {
    let units = bc_io::parquet_row_groups_surviving(&[uri.to_string()], Some(predicate)).unwrap();
    units
        .iter()
        .flat_map(|&(_, rg, _)| {
            bc_io::read_parquet_row_group(uri, rg, None, 512, Some(predicate)).unwrap()
        })
        .map(|batch| {
            let g = batch
                .column_by_name("g")
                .unwrap()
                .as_any()
                .downcast_ref::<Decimal128Array>()
                .unwrap()
                .clone();
            g.iter().filter(|v| *v == Some(whole * 100)).count()
        })
        .sum()
}

#[test]
fn an_integer_literal_on_a_decimal_column_keeps_every_matching_row() {
    let dir = std::env::temp_dir().join(format!("bcio_decimal_push_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.parquet");
    write(&path);
    let uri = path.to_str().unwrap();

    // -5.00 appears in the first two row groups only: every one of those rows must come back.
    let want = (0..2 * ROW_GROUP).filter(|i| i % 6 == 3).count();
    let eq = r#"{"node":"cmp","col":"g","op":"eq","lit":-5}"#;
    assert_eq!(matching(uri, eq, -5), want);
    // A range on the same column, through the same scaling.
    let le = r#"{"node":"cmp","col":"g","op":"le","lit":-5}"#;
    assert!(matching(uri, le, -5) == want);

    // Scaled rather than declined: -7.00 is in every row group, but -9.00 in none, so `= -9`
    // prunes every group while `= -7` keeps them all.
    let none = r#"{"node":"cmp","col":"g","op":"eq","lit":-9}"#;
    assert!(
        bc_io::parquet_row_groups_surviving(&[uri.to_string()], Some(none))
            .unwrap()
            .is_empty()
    );
    let all = r#"{"node":"cmp","col":"g","op":"eq","lit":-7}"#;
    assert_eq!(
        bc_io::parquet_row_groups_surviving(&[uri.to_string()], Some(all))
            .unwrap()
            .len(),
        ROWS / ROW_GROUP
    );
    // A float literal cannot be scaled exactly, so it prunes nothing.
    let float = r#"{"node":"cmp","col":"g","op":"eq","lit":-9.5}"#;
    assert_eq!(
        bc_io::parquet_row_groups_surviving(&[uri.to_string()], Some(float))
            .unwrap()
            .len(),
        ROWS / ROW_GROUP
    );
    std::fs::remove_dir_all(&dir).ok();
}
