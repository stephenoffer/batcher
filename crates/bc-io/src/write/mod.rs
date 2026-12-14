//! Native Parquet encoding: every column of several row groups encoded at once.
//!
//! pyarrow's `ParquetWriter` encodes one column chunk after another on the calling thread, so
//! a write is single-threaded however many cores the machine has. Seven columns of TPC-H sf1
//! `lineitem` took 1,043 ms through it on a 64-core node, against 105 ms in Polars and 115 ms
//! in DuckDB, which both encode in parallel. This encoder uses the `parquet` crate's column
//! writers (`ArrowRowGroupWriterFactory`) to encode each (row group, column) pair as its own
//! task on the engine's rayon pool, then splices the finished chunks into the file in order.
//!
//! The file is the one `ArrowWriter` would write: the same schema conversion, the Arrow
//! schema encoded under `ARROW:schema` so a reader restores the exact types, page-level
//! statistics and the page index. The Arrow schema's own metadata is also copied into the
//! footer's key-value metadata, as pyarrow does, so a key such as GeoParquet's `geo` is where
//! other readers look for it. String and binary statistics are truncated to 64 bytes, the
//! crate's default; Batcher's footer reader never treats those bounds as exact
//! (`io/stats/columnar_footer.py`), and it keeps a column of images out of the footer.
//!
//! Parquet has no seconds unit for a timestamp, and the crate writes a `timestamp[s]` column
//! as a bare INT64 that only a reader honoring the `ARROW:schema` hint restores; pyarrow,
//! DuckDB and Spark read an integer. Such a column is cast to milliseconds first, exactly what
//! pyarrow does, so it reads back as `timestamp[ms]` everywhere.
//!
//! Output accumulates in memory and the caller drains it between writes
//! ([`ParquetEncoder::take_output`]), so a streaming write holds at most the row groups being
//! encoded, never the file.

use std::collections::VecDeque;
use std::sync::Arc;

use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef, TimeUnit};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_writer::{
    compute_leaves, ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory,
};
use parquet::arrow::{add_encoded_arrow_schema_to_metadata, ArrowSchemaConverter};
use parquet::basic::{Compression, ZstdLevel};
use parquet::errors::ParquetError;
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;

use crate::IoError;

/// The most row groups encoded in one parallel step. Each one is `row_group_rows` input rows
/// held until its turn, so this bounds a streaming write's buffer.
const MAX_GROUPS_AT_ONCE: usize = 16;

/// Encodes record batches into one Parquet file, in parallel across row groups and columns.
pub struct ParquetEncoder {
    file: SerializedFileWriter<Vec<u8>>,
    factory: ArrowRowGroupWriterFactory,
    /// The schema batches arrive in.
    input: SchemaRef,
    /// The schema written: `input` with second timestamps in milliseconds.
    schema: SchemaRef,
    /// Leaf columns per top-level field, in field order: a nested field has several.
    leaves: Vec<usize>,
    row_group_rows: usize,
    groups_at_once: usize,
    pending: VecDeque<RecordBatch>,
    pending_rows: usize,
}

impl ParquetEncoder {
    /// Start a file for `schema`, compressed with `compression`, in `row_group_rows`-row
    /// row groups.
    ///
    /// `compression` is `zstd` (level 1), `snappy`, or `none`/`uncompressed`: the codecs whose
    /// default level here is pyarrow's, so choosing this encoder never changes how a file is
    /// compressed. Any other name, or a type with no Parquet mapping, is an error before
    /// anything is written, and the caller writes with pyarrow instead.
    pub fn new(
        schema: SchemaRef,
        compression: &str,
        row_group_rows: usize,
    ) -> Result<Self, IoError> {
        if let Some(field) = schema
            .fields()
            .iter()
            .find(|f| panics_converter(f.data_type()))
        {
            return Err(IoError::Arrow(format!(
                "column {:?} of type {} has no native Parquet mapping",
                field.name(),
                field.data_type()
            )));
        }
        let input = schema;
        let fields: Vec<Field> = input
            .fields()
            .iter()
            .map(|f| f.as_ref().clone().with_data_type(no_seconds(f.data_type())))
            .collect();
        let schema = Arc::new(Schema::new_with_metadata(fields, input.metadata().clone()));
        let mut props = WriterProperties::builder()
            .set_compression(codec(compression)?)
            .set_coerce_types(true)
            .set_key_value_metadata(schema_metadata(&schema))
            .build();
        let parquet_schema = ArrowSchemaConverter::new()
            .with_coerce_types(props.coerce_types())
            .convert(&schema)?;
        add_encoded_arrow_schema_to_metadata(&schema, &mut props);
        let file = SerializedFileWriter::new(
            Vec::new(),
            parquet_schema.root_schema_ptr(),
            Arc::new(props),
        )?;
        let factory = ArrowRowGroupWriterFactory::new(&file, Arc::clone(&schema));
        let mut leaves = vec![0; schema.fields().len()];
        for leaf in 0..parquet_schema.num_columns() {
            leaves[parquet_schema.get_column_root_idx(leaf)] += 1;
        }
        // Enough row groups that every thread has a column chunk to encode.
        let groups_at_once = rayon::current_num_threads()
            .div_ceil(leaves.len().max(1))
            .clamp(1, MAX_GROUPS_AT_ONCE);
        Ok(Self {
            file,
            factory,
            input,
            schema,
            leaves,
            row_group_rows: row_group_rows.max(1),
            groups_at_once,
            pending: VecDeque::new(),
            pending_rows: 0,
        })
    }

    /// Add `batch`'s rows, encoding row groups once enough of them are buffered.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<(), IoError> {
        let same = batch.schema_ref().fields().len() == self.input.fields().len()
            && batch
                .schema_ref()
                .fields()
                .iter()
                .zip(self.input.fields())
                .all(|(a, b)| a.name() == b.name() && a.data_type() == b.data_type());
        if !same {
            return Err(IoError::Arrow(format!(
                "batch schema {:?} does not match the file's {:?}",
                batch.schema_ref(),
                self.input
            )));
        }
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let batch = batch
            .columns()
            .iter()
            .zip(self.schema.fields())
            .map(|(column, field)| {
                if column.data_type() == field.data_type() {
                    Ok(Arc::clone(column))
                } else {
                    // Seconds to milliseconds; the safe cast errors rather than overflow.
                    arrow::compute::cast(column, field.data_type())
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .and_then(|columns| RecordBatch::try_new(Arc::clone(&self.schema), columns))
            .map_err(|e| IoError::Arrow(e.to_string()))?;
        self.pending_rows += batch.num_rows();
        self.pending.push_back(batch);
        let full = self.pending_rows / self.row_group_rows;
        if full >= self.groups_at_once {
            let groups = (0..full).map(|_| self.take(self.row_group_rows)).collect();
            self.encode(groups)?;
        }
        Ok(())
    }

    /// The encoded bytes not yet taken. Appending every result, then [`Self::finish`]'s, in
    /// order, gives the file.
    pub fn take_output(&mut self) -> Result<Vec<u8>, IoError> {
        self.file.flush().map_err(ParquetError::from)?;
        Ok(std::mem::take(self.file.inner_mut()))
    }

    /// Encode the rows still buffered, write the footer, and return the remaining bytes.
    pub fn finish(mut self) -> Result<Vec<u8>, IoError> {
        let mut groups = Vec::new();
        while self.pending_rows > 0 {
            let rows = self.pending_rows.min(self.row_group_rows);
            groups.push(self.take(rows));
        }
        if !groups.is_empty() {
            self.encode(groups)?;
        }
        Ok(self.file.into_inner()?)
    }

    /// The next `rows` buffered rows, slicing the batch the boundary falls in.
    fn take(&mut self, rows: usize) -> Vec<RecordBatch> {
        let mut out = Vec::new();
        let mut need = rows;
        while need > 0 {
            let Some(front) = self.pending.pop_front() else {
                break;
            };
            if front.num_rows() <= need {
                need -= front.num_rows();
                out.push(front);
            } else {
                out.push(front.slice(0, need));
                self.pending
                    .push_front(front.slice(need, front.num_rows() - need));
                need = 0;
            }
        }
        self.pending_rows -= rows - need;
        out
    }

    /// Encode `groups` (each a row group's batches) in parallel and append them in order.
    fn encode(&mut self, groups: Vec<Vec<RecordBatch>>) -> Result<(), IoError> {
        // Writers are made here, on one thread, so the factory need not be shared.
        let first = self.file.flushed_row_groups().len();
        let mut tasks = Vec::with_capacity(groups.len() * self.leaves.len());
        for g in 0..groups.len() {
            let mut writers = self.factory.create_column_writers(first + g)?.into_iter();
            for (f, &n) in self.leaves.iter().enumerate() {
                tasks.push((g, f, writers.by_ref().take(n).collect::<Vec<_>>()));
            }
        }
        let schema = &self.schema;
        let groups = &groups;
        let chunks: Vec<Vec<ArrowColumnChunk>> = tasks
            .into_par_iter()
            .map(|(g, f, mut writers)| {
                let field = schema.field(f);
                for batch in &groups[g] {
                    for (writer, leaf) in writers
                        .iter_mut()
                        .zip(compute_leaves(field, batch.column(f))?)
                    {
                        writer.write(&leaf)?;
                    }
                }
                writers.into_iter().map(ArrowColumnWriter::close).collect()
            })
            .collect::<Result<_, ParquetError>>()?;
        let mut chunks = chunks.into_iter();
        for _ in 0..groups.len() {
            let mut group = self.file.next_row_group()?;
            for field_chunks in chunks.by_ref().take(self.leaves.len()) {
                for chunk in field_chunks {
                    chunk.append_to_row_group(&mut group)?;
                }
            }
            group.close()?;
        }
        Ok(())
    }
}

/// Whether the `parquet` crate's schema converter panics on `data_type` instead of returning
/// an error: a union (`unimplemented!`, ARROW-8817) and a time in a unit its arms do not list
/// (`time32[s]` is valid Arrow and reaches an `unreachable!`). Refused before conversion, so
/// the caller gets an error it can fall back on.
fn panics_converter(data_type: &DataType) -> bool {
    match data_type {
        DataType::Union(_, _) => true,
        DataType::Time32(unit) => *unit != TimeUnit::Millisecond,
        DataType::Time64(unit) => !matches!(unit, TimeUnit::Microsecond | TimeUnit::Nanosecond),
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => panics_converter(f.data_type()),
        DataType::Struct(fields) => fields.iter().any(|f| panics_converter(f.data_type())),
        DataType::Dictionary(_, value) => panics_converter(value),
        DataType::RunEndEncoded(_, value) => panics_converter(value.data_type()),
        _ => false,
    }
}

/// `data_type` with every second-unit timestamp in it, nested ones included, in milliseconds.
fn no_seconds(data_type: &DataType) -> DataType {
    let field =
        |f: &FieldRef| Arc::new(f.as_ref().clone().with_data_type(no_seconds(f.data_type())));
    match data_type {
        DataType::Timestamp(TimeUnit::Second, tz) => {
            DataType::Timestamp(TimeUnit::Millisecond, tz.clone())
        }
        DataType::List(f) => DataType::List(field(f)),
        DataType::LargeList(f) => DataType::LargeList(field(f)),
        DataType::FixedSizeList(f, n) => DataType::FixedSizeList(field(f), *n),
        DataType::Map(f, sorted) => DataType::Map(field(f), *sorted),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(field).collect()),
        DataType::Dictionary(key, value) => {
            DataType::Dictionary(key.clone(), Box::new(no_seconds(value)))
        }
        other => other.clone(),
    }
}

/// The Parquet codec for a pyarrow codec name this encoder writes at pyarrow's level.
fn codec(name: &str) -> Result<Compression, IoError> {
    Ok(match name.to_ascii_lowercase().as_str() {
        "none" | "uncompressed" => Compression::UNCOMPRESSED,
        "snappy" => Compression::SNAPPY,
        "zstd" => Compression::ZSTD(ZstdLevel::default()),
        other => {
            return Err(IoError::Arrow(format!(
                "compression {other:?} is not encoded natively"
            )))
        }
    })
}

/// The Arrow schema's metadata as footer key-values; `ARROW:schema` is written separately.
fn schema_metadata(schema: &SchemaRef) -> Option<Vec<KeyValue>> {
    let pairs: Vec<KeyValue> = schema
        .metadata()
        .iter()
        .filter(|(key, _)| key.as_str() != parquet::arrow::ARROW_SCHEMA_META_KEY)
        .map(|(key, value)| KeyValue::new(key.clone(), value.clone()))
        .collect();
    (!pairs.is_empty()).then_some(pairs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        ArrayRef, DictionaryArray, Float64Array, Int32Array, Int64Array, ListArray, StringArray,
        StructArray,
    };
    use arrow::compute::concat_batches;
    use arrow::datatypes::{DataType, Field, Int32Type, Schema};
    use bytes::Bytes;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::HashMap;

    /// Six columns covering the shapes that encode differently: nulls, NaN and -0.0,
    /// strings, a dictionary, a list (two levels) and a struct (two leaves).
    fn batch(start: i64, rows: usize) -> RecordBatch {
        let ids: Vec<i64> = (start..start + rows as i64).collect();
        let id: ArrayRef = Arc::new(Int64Array::from(ids.clone()));
        let maybe: ArrayRef = Arc::new(Int32Array::from(
            ids.iter()
                .map(|i| (i % 3 != 0).then_some(*i as i32))
                .collect::<Vec<_>>(),
        ));
        let f: ArrayRef = Arc::new(Float64Array::from(
            ids.iter()
                .map(|i| match i % 4 {
                    0 => f64::NAN,
                    1 => -0.0,
                    _ => *i as f64 / 3.0,
                })
                .collect::<Vec<_>>(),
        ));
        let s: ArrayRef = Arc::new(StringArray::from(
            ids.iter()
                .map(|i| (i % 5 != 0).then(|| format!("v{}", i % 7)))
                .collect::<Vec<_>>(),
        ));
        let d: ArrayRef = Arc::new(
            ids.iter()
                .map(|i| ["a", "b", "c"][(*i % 3) as usize])
                .collect::<DictionaryArray<Int32Type>>(),
        );
        let list: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int32Type, _, _>(
            ids.iter()
                .map(|i| (i % 6 != 0).then(|| (0..(i % 3) as i32).map(Some).collect::<Vec<_>>())),
        ));
        let st: ArrayRef = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("x", DataType::Int64, false)),
                Arc::clone(&id),
            ),
            (
                Arc::new(Field::new("y", DataType::Utf8, true)),
                Arc::clone(&s),
            ),
        ]));
        RecordBatch::try_from_iter(vec![
            ("id", id),
            ("maybe", maybe),
            ("f", f),
            ("s", s),
            ("d", d),
            ("list", list),
            ("st", st),
        ])
        .unwrap()
    }

    /// `schema` as a Parquet reader returns it: a list's child is named `element`, as the
    /// specification requires and as pyarrow writes it.
    fn as_read(schema: &Schema) -> Schema {
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .map(|f| match f.data_type() {
                DataType::List(child) => f.as_ref().clone().with_data_type(DataType::List(
                    Arc::new(child.as_ref().clone().with_name("element")),
                )),
                _ => f.as_ref().clone(),
            })
            .collect();
        Schema::new_with_metadata(fields, schema.metadata().clone())
    }

    fn decoded(array: &ArrayRef) -> ArrayRef {
        match array.data_type() {
            DataType::Dictionary(_, value) => arrow::compute::cast(array, value).unwrap(),
            _ => Arc::clone(array),
        }
    }

    fn encode_all(batches: &[RecordBatch], rows: usize, drain: bool) -> Vec<u8> {
        let mut enc = ParquetEncoder::new(batches[0].schema(), "zstd", rows).unwrap();
        let mut out = Vec::new();
        for b in batches {
            enc.write(b).unwrap();
            if drain {
                out.extend(enc.take_output().unwrap());
            }
        }
        out.extend(enc.finish().unwrap());
        out
    }

    fn read(bytes: Vec<u8>) -> (Vec<RecordBatch>, Vec<i64>) {
        let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes)).unwrap();
        let groups = builder
            .metadata()
            .row_groups()
            .iter()
            .map(|g| g.num_rows())
            .collect();
        (
            builder.build().unwrap().map(Result::unwrap).collect(),
            groups,
        )
    }

    #[test]
    fn uneven_batches_round_trip_in_fixed_row_groups() {
        let sizes = [5, 13, 1, 40, 7, 30];
        let mut start = 0;
        let batches: Vec<_> = sizes
            .iter()
            .map(|&n| {
                let b = batch(start, n);
                start += n as i64;
                b
            })
            .collect();
        let want = concat_batches(&batches[0].schema(), &batches).unwrap();
        for drain in [false, true] {
            let (got, groups) = read(encode_all(&batches, 16, drain));
            assert_eq!(groups, vec![16, 16, 16, 16, 16, 16]);
            let got = concat_batches(&got[0].schema(), &got).unwrap();
            assert_eq!(got.schema().as_ref(), &as_read(&want.schema()));
            // NaN != NaN, so compare each column's debug rendering, which prints it. A
            // dictionary is compared decoded: concatenating the inputs repeats its values,
            // and the reader rebuilds one dictionary, so only the values are comparable.
            for (g, w) in got.columns().iter().zip(want.columns()) {
                assert_eq!(format!("{:?}", decoded(g)), format!("{:?}", decoded(w)));
            }
        }
    }

    #[test]
    fn a_file_with_no_rows_keeps_its_schema() {
        let empty = batch(0, 0);
        let (got, groups) = read(encode_all(std::slice::from_ref(&empty), 8, false));
        assert!(groups.is_empty() && got.iter().all(|b| b.num_rows() == 0));
        let bytes = encode_all(std::slice::from_ref(&empty), 8, false);
        let builder = ParquetRecordBatchReaderBuilder::try_new(Bytes::from(bytes)).unwrap();
        assert_eq!(builder.schema().as_ref(), &as_read(&empty.schema()));
    }

    #[test]
    fn schema_metadata_reaches_the_footer() {
        let b = batch(0, 3);
        let meta = HashMap::from([("geo".to_string(), "{}".to_string())]);
        let schema = Arc::new(Schema::new_with_metadata(b.schema().fields().clone(), meta));
        let b = b.with_schema(Arc::clone(&schema)).unwrap();
        let mut enc = ParquetEncoder::new(schema, "snappy", 8).unwrap();
        enc.write(&b).unwrap();
        let builder =
            ParquetRecordBatchReaderBuilder::try_new(Bytes::from(enc.finish().unwrap())).unwrap();
        let kv = builder
            .metadata()
            .file_metadata()
            .key_value_metadata()
            .unwrap();
        assert!(kv
            .iter()
            .any(|k| k.key == "geo" && k.value.as_deref() == Some("{}")));
        assert!(kv
            .iter()
            .any(|k| k.key == parquet::arrow::ARROW_SCHEMA_META_KEY));
        assert_eq!(
            builder.schema().metadata().get("geo").map(String::as_str),
            Some("{}")
        );
    }

    #[test]
    fn a_second_timestamp_is_written_in_milliseconds() {
        use arrow::array::{Array, TimestampMillisecondArray, TimestampSecondArray};
        let secs: ArrayRef = Arc::new(TimestampSecondArray::from(vec![Some(1), None, Some(-2)]));
        let list: ArrayRef = Arc::new(ListArray::new(
            Arc::new(Field::new("item", secs.data_type().clone(), true)),
            arrow::buffer::OffsetBuffer::from_lengths([2, 1, 0]),
            Arc::clone(&secs),
            None,
        ));
        let b = RecordBatch::try_from_iter(vec![("t", Arc::clone(&secs)), ("l", list)]).unwrap();
        let (got, _) = read(encode_all(std::slice::from_ref(&b), 8, false));
        let t = got[0].column(0);
        assert_eq!(
            t.data_type(),
            &DataType::Timestamp(TimeUnit::Millisecond, None)
        );
        let want = TimestampMillisecondArray::from(vec![Some(1_000), None, Some(-2_000)]);
        assert_eq!(t.as_ref(), &want as &dyn Array);
        let DataType::List(child) = got[0].column(1).data_type() else {
            panic!("not a list");
        };
        assert_eq!(
            child.data_type(),
            &DataType::Timestamp(TimeUnit::Millisecond, None)
        );
    }

    #[test]
    fn a_type_the_converter_would_panic_on_is_refused() {
        use arrow::datatypes::{UnionFields, UnionMode};
        let union = DataType::Union(
            UnionFields::try_new(vec![0], vec![Field::new("a", DataType::Int64, true)]).unwrap(),
            UnionMode::Dense,
        );
        let time_s = DataType::Time32(TimeUnit::Second);
        let nested = DataType::List(Arc::new(Field::new("item", time_s.clone(), true)));
        for dt in [union, time_s, nested] {
            let schema = Arc::new(Schema::new(vec![Field::new("c", dt, true)]));
            assert!(ParquetEncoder::new(schema, "zstd", 8).is_err());
        }
    }

    #[test]
    fn an_unknown_codec_or_a_different_batch_is_refused() {
        let b = batch(0, 3);
        assert!(ParquetEncoder::new(b.schema(), "gzip", 8).is_err());
        let mut enc = ParquetEncoder::new(b.schema(), "none", 8).unwrap();
        let other = RecordBatch::try_from_iter(vec![(
            "id",
            Arc::new(Int32Array::from(vec![1])) as ArrayRef,
        )])
        .unwrap();
        assert!(enc.write(&other).is_err());
    }
}
