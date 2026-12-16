//! The vendored `parquet` (`third_party/README.md`) decodes a dictionary column's RLE runs in a
//! loop of its own while each run's header is one byte, and hands every other run to the
//! decoder's general path. DuckDB 1.1 writes dictionary indices as RLE runs only, so on
//! low-cardinality data almost every run is one value long: TPC-H's `l_shipmode` takes 1.71
//! bytes per value where bit-packing would take 0.375.
//!
//! These tests read such a column through the public column reader, which is the code `bc-io`
//! runs, with short runs, runs whose header takes two bytes, and bit-packed groups mixed, and
//! with reads and skips of uneven sizes that split runs. They go with `third_party/parquet`:
//! when a parquet release makes the patch unnecessary, delete them with it.

use std::sync::Arc;

use bytes::Bytes;
use parquet::basic::{Encoding, Repetition, Type as PhysicalType};
use parquet::column::page::{Page, PageMetadata, PageReader};
use parquet::column::reader::ColumnReaderImpl;
use parquet::data_type::{ByteArray, ByteArrayType};
use parquet::errors::Result;
use parquet::schema::types::{ColumnDescriptor, ColumnPath, Type};

const DICTIONARY: [&str; 7] = ["AIR", "AIR REG", "FOB", "MAIL", "RAIL", "SHIP", "TRUCK"];
const BIT_WIDTH: u8 = 3;

/// A page reader that serves its pages in order, and describes the next one to a reader that
/// asks: `skip_records` reads nothing past a page it is told is not there.
struct Pages(Vec<Page>);

impl Iterator for Pages {
    type Item = Result<Page>;
    fn next(&mut self) -> Option<Result<Page>> {
        (!self.0.is_empty()).then(|| Ok(self.0.remove(0)))
    }
}

impl PageReader for Pages {
    fn get_next_page(&mut self) -> Result<Option<Page>> {
        Ok((!self.0.is_empty()).then(|| self.0.remove(0)))
    }
    fn peek_next_page(&mut self) -> Result<Option<PageMetadata>> {
        Ok(self.0.first().map(|page| PageMetadata {
            num_rows: None,
            num_levels: Some(page.num_values() as usize),
            is_dict: matches!(page, Page::DictionaryPage { .. }),
        }))
    }
    fn skip_next_page(&mut self) -> Result<()> {
        self.0.remove(0);
        Ok(())
    }
}

/// A deterministic generator, so a failure reproduces.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

fn put_vlq(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The data page's indices: mostly one- to three-value RLE runs as DuckDB 1.1 writes them, with
/// runs of 64 or more (a two-byte header) and bit-packed groups mixed in. Returns the bytes
/// after the bit-width byte, and the indices they decode to.
fn indices(rng: &mut Lcg, runs: usize) -> (Vec<u8>, Vec<u64>) {
    let (mut bytes, mut want) = (vec![], vec![]);
    for _ in 0..runs {
        match rng.below(20) {
            0 => {
                let (v, len) = (rng.below(7), 64 + rng.below(200) as usize);
                put_vlq(&mut bytes, (len as u64) << 1);
                bytes.push(v as u8);
                want.extend(std::iter::repeat_n(v, len));
            }
            1 => {
                let groups = 1 + rng.below(3) as usize;
                put_vlq(&mut bytes, (groups as u64) << 1 | 1);
                // Eight 3-bit values pack into three bytes, least significant bit first.
                for _ in 0..groups {
                    let mut packed = 0u32;
                    for k in 0..8 {
                        let v = rng.below(7);
                        packed |= (v as u32) << (3 * k);
                        want.push(v);
                    }
                    bytes.extend_from_slice(&packed.to_le_bytes()[..3]);
                }
            }
            _ => {
                let (v, len) = (rng.below(7), 1 + rng.below(3) as usize);
                put_vlq(&mut bytes, (len as u64) << 1);
                bytes.push(v as u8);
                want.extend(std::iter::repeat_n(v, len));
            }
        }
    }
    (bytes, want)
}

/// A required string column over a dictionary page and one data page of `data` indices.
fn reader(data: &[u8], num_values: usize) -> ColumnReaderImpl<ByteArrayType> {
    let column = Type::primitive_type_builder("mode", PhysicalType::BYTE_ARRAY)
        .with_repetition(Repetition::REQUIRED)
        .build()
        .unwrap();
    let path = ColumnPath::new(vec!["mode".to_string()]);
    let descr = Arc::new(ColumnDescriptor::new(Arc::new(column), 0, 0, path));
    let mut dict = vec![];
    for s in DICTIONARY {
        dict.extend_from_slice(&(s.len() as u32).to_le_bytes());
        dict.extend_from_slice(s.as_bytes());
    }
    let mut buf = vec![BIT_WIDTH];
    buf.extend_from_slice(data);
    let pages = vec![
        Page::DictionaryPage {
            buf: Bytes::from(dict),
            num_values: DICTIONARY.len() as u32,
            encoding: Encoding::PLAIN,
            is_sorted: false,
        },
        Page::DataPage {
            buf: Bytes::from(buf),
            num_values: num_values as u32,
            encoding: Encoding::RLE_DICTIONARY,
            def_level_encoding: Encoding::RLE,
            rep_level_encoding: Encoding::RLE,
            statistics: None,
        },
    ];
    ColumnReaderImpl::new(descr, Box::new(Pages(pages)))
}

fn strings(values: &[ByteArray]) -> Vec<&str> {
    values.iter().map(|v| v.as_utf8().unwrap()).collect()
}

#[test]
fn a_column_of_short_rle_runs_reads_whole() {
    let mut rng = Lcg(7);
    let (data, want) = indices(&mut rng, 5_000);
    let want: Vec<&str> = want.iter().map(|&i| DICTIONARY[i as usize]).collect();
    let mut values = Vec::new();
    let (records, _, _) = reader(&data, want.len())
        .read_records(want.len(), None, None, &mut values)
        .unwrap();
    assert_eq!(records, want.len());
    assert_eq!(strings(&values), want);
}

#[test]
fn reads_and_skips_that_split_runs_land_on_the_right_values() {
    let mut rng = Lcg(20261215);
    let (data, want) = indices(&mut rng, 5_000);
    let want: Vec<&str> = want.iter().map(|&i| DICTIONARY[i as usize]).collect();
    let mut reader = reader(&data, want.len());
    let (mut at, mut checked) = (0, 0);
    while at < want.len() {
        let skip = rng.below(30) as usize;
        let skipped = reader.skip_records(skip).unwrap();
        assert_eq!(skipped, skip.min(want.len() - at), "skip at {at}");
        at += skipped;
        let read = 1 + rng.below(200) as usize;
        let mut values = Vec::new();
        let (records, _, _) = reader.read_records(read, None, None, &mut values).unwrap();
        assert_eq!(records, read.min(want.len() - at), "read at {at}");
        assert_eq!(strings(&values), want[at..at + records], "values at {at}");
        at += records;
        checked += records;
    }
    assert!(
        checked > want.len() / 2,
        "the skips left too little read to test"
    );
}
