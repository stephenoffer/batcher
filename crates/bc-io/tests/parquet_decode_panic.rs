//! The vendored `parquet` (`third_party/README.md`) decodes plain-data values into memory it has
//! not zero-filled. What keeps that safe is that the caller's vector only grows to the count a
//! decoder reports *after* it returns, so a decoder that panics part-way leaves the vector as it
//! was. Before that was so, the length moved first, and a panic left the unwritten tail of the
//! vector readable from safe code: 3,995 of 4,096 values came back as heap garbage.
//!
//! These tests read through the public column reader, which is the code `bc-io` runs, so they
//! exercise the patched crate the engine links. They go with `third_party/parquet`: when a
//! parquet release makes the patch unnecessary, delete them with it.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use bytes::Bytes;
use parquet::basic::{Encoding, Repetition, Type as PhysicalType};
use parquet::column::page::{Page, PageMetadata, PageReader};
use parquet::column::reader::ColumnReaderImpl;
use parquet::data_type::Int32Type;
use parquet::errors::Result;
use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type};

/// A page reader that serves one page.
struct OnePage(Option<Page>);

impl Iterator for OnePage {
    type Item = Result<Page>;
    fn next(&mut self) -> Option<Result<Page>> {
        self.0.take().map(Ok)
    }
}

impl PageReader for OnePage {
    fn get_next_page(&mut self) -> Result<Option<Page>> {
        Ok(self.0.take())
    }
    fn peek_next_page(&mut self) -> Result<Option<PageMetadata>> {
        Ok(None)
    }
    fn skip_next_page(&mut self) -> Result<()> {
        self.0 = None;
        Ok(())
    }
}

/// A required INT32 column reader over one byte-stream-split page of `bytes`, all `1`, that
/// claims to hold `num_values` values.
fn reader(num_values: u32, bytes: usize) -> ColumnReaderImpl<Int32Type> {
    let column = Type::primitive_type_builder("c", PhysicalType::INT32)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap();
    let path = ColumnPath::new(vec!["c".to_string()]);
    let descr = Arc::new(ColumnDescriptor::new(Arc::new(column), 0, 0, path));
    let page = Page::DataPage {
        buf: Bytes::from(vec![1u8; bytes]),
        num_values,
        encoding: Encoding::BYTE_STREAM_SPLIT,
        def_level_encoding: Encoding::RLE,
        rep_level_encoding: Encoding::RLE,
        statistics: None,
    };
    ColumnReaderImpl::new(descr, Box::new(OnePage(Some(page))))
}

#[test]
fn a_well_formed_page_decodes_through_the_same_path() {
    // 100 values over 400 bytes: four byte streams of 100, so every value is 0x01010101.
    let mut values = Vec::new();
    let (records, _, _) = reader(100, 400)
        .read_records(100, None, None, &mut values)
        .unwrap();
    assert_eq!(records, 100);
    assert_eq!(values, vec![0x0101_0101; 100]);
}

#[test]
fn a_decoder_panic_mid_fill_leaves_the_values_untouched() {
    // 4,096 values claimed over 400 bytes: the decoder indexes past its streams and panics after
    // writing some of the values.
    let mut reader = reader(4096, 400);
    let mut values: Vec<i32> = Vec::new();
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        reader.read_records(4096, None, None, &mut values)
    }));
    assert!(
        outcome.is_err(),
        "the page no longer panics the decoder, so this tests nothing: {outcome:?}"
    );
    assert!(
        values.is_empty(),
        "{} values reachable after a panic mid-decode",
        values.len()
    );
}
