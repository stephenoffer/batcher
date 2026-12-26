//! A column of encoded ROS messages in, one typed column per message field out.
//!
//! The definition is compiled once ([`super::msgdef`]) and each payload is then read
//! straight into column buffers. There is no per-message object: a `sensor_msgs/Imu` row
//! appends its numbers to the vectors that become the Arrow arrays.

use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BooleanArray, FixedSizeListArray, LargeBinaryArray, ListArray, PrimitiveArray,
    RecordBatch, StringArray, StructArray,
};
use arrow::buffer::{Buffer, OffsetBuffer, ScalarBuffer};
use arrow::datatypes::{
    ArrowPrimitiveType, DataType, Field, Fields, Float32Type, Float64Type, Int16Type, Int32Type,
    Int64Type, Int8Type, Schema, SchemaRef, TimeUnit, TimestampNanosecondType, UInt16Type,
    UInt32Type, UInt64Type, UInt8Type,
};

pub use super::msgdef::Wire;
use super::msgdef::{compile, Prim, Shape};
use super::RoboticsError;

/// A message type's decoder: its Arrow schema, and the walk that fills it.
#[derive(Debug, Clone)]
pub struct RosDecoder {
    fields: Vec<(String, Shape)>,
    schema: SchemaRef,
    wire: Wire,
}

impl RosDecoder {
    /// Compile the definition of `type_name` as a log's schema record carries it.
    ///
    /// # Errors
    ///
    /// [`RoboticsError::Definition`] when a type it uses is missing or has no column form.
    pub fn new(type_name: &str, definition: &str, wire: Wire) -> Result<Self, RoboticsError> {
        let fields = match compile(type_name, definition, wire)? {
            Shape::Struct(fields) => fields,
            // Published on its own rather than as a stamp inside a message, a time is a
            // message with these two fields.
            Shape::Time { .. } | Shape::Duration { .. } => vec![
                ("sec".to_string(), Shape::Prim(Prim::I32)),
                ("nanosec".to_string(), Shape::Prim(Prim::U32)),
            ],
            // `std_msgs/Empty`: a signal that something happened, with nothing to decode.
            _ => Vec::new(),
        };
        let schema = Arc::new(Schema::new(arrow_fields(&fields)));
        Ok(Self {
            fields,
            schema,
            wire,
        })
    }

    /// The columns a decode produces, one per field of the message.
    #[must_use]
    pub fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    /// Decode every payload in `data`.
    ///
    /// # Errors
    ///
    /// [`RoboticsError::Payload`], naming the row, when a message ends early or claims more
    /// elements than it has bytes for. A null payload is refused the same way.
    pub fn decode(&self, data: &LargeBinaryArray) -> Result<RecordBatch, RoboticsError> {
        let mut cols: Vec<Col> = self
            .fields
            .iter()
            .map(|(_, s)| Col::new(s, data.len()))
            .collect();
        for row in 0..data.len() {
            let fail = |reason: &str| RoboticsError::Payload {
                row,
                reason: reason.to_string(),
            };
            if data.is_null(row) {
                return Err(fail("the payload is null"));
            }
            let mut r = Reader::new(data.value(row), self.wire).map_err(fail)?;
            for col in &mut cols {
                col.read(&mut r).map_err(fail)?;
            }
        }
        let arrays = cols
            .into_iter()
            .zip(&self.fields)
            .filter(|(_, (_, s))| !s.is_void())
            .map(|(c, _)| c.finish())
            .collect::<Result<Vec<_>, _>>()?;
        let options = arrow::array::RecordBatchOptions::new().with_row_count(Some(data.len()));
        Ok(RecordBatch::try_new_with_options(
            self.schema(),
            arrays,
            &options,
        )?)
    }
}

fn arrow_fields(fields: &[(String, Shape)]) -> Fields {
    fields
        .iter()
        .filter(|(_, s)| !s.is_void())
        .map(|(n, s)| Field::new(n, arrow_type(s), true))
        .collect()
}

fn arrow_type(shape: &Shape) -> DataType {
    match shape {
        Shape::Prim(p) => match p {
            Prim::Bool => DataType::Boolean,
            Prim::I8 => DataType::Int8,
            Prim::U8 => DataType::UInt8,
            Prim::I16 => DataType::Int16,
            Prim::U16 => DataType::UInt16,
            Prim::I32 => DataType::Int32,
            Prim::U32 => DataType::UInt32,
            Prim::I64 => DataType::Int64,
            Prim::U64 => DataType::UInt64,
            Prim::F32 => DataType::Float32,
            Prim::F64 => DataType::Float64,
        },
        Shape::Str => DataType::Utf8,
        Shape::Time { .. } => DataType::Timestamp(TimeUnit::Nanosecond, None),
        Shape::Duration { .. } => DataType::Int64,
        Shape::Bytes { .. } => DataType::LargeBinary,
        Shape::Seq(item) => DataType::List(item_field(item)),
        Shape::Fixed(item, n) => DataType::FixedSizeList(item_field(item), *n as i32),
        Shape::Struct(fields) => DataType::Struct(arrow_fields(fields)),
        // Filtered out by `arrow_fields`, and refused as an array element.
        Shape::Empty => DataType::Null,
    }
}

fn item_field(item: &Shape) -> Arc<Field> {
    Arc::new(Field::new("item", arrow_type(item), true))
}

/// A cursor over one payload that knows its byte order and its alignment rule.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    big_endian: bool,
    wire: Wire,
}

/// Failures inside a payload are static text; [`RosDecoder::decode`] adds the row.
type Read<T> = Result<T, &'static str>;

const SHORT: &str = "the payload ends before its last field";

impl<'a> Reader<'a> {
    fn new(payload: &'a [u8], wire: Wire) -> Read<Self> {
        let (bytes, big_endian) = match wire {
            Wire::Ros1 => (payload, false),
            // The second header byte names the encapsulation. 0 and 1 are plain CDR, big-
            // and little-endian; the rest are parameter lists and XCDR2, whose alignment
            // differs, so reading one as plain CDR would return wrong numbers.
            Wire::Cdr => match payload.get(..4) {
                Some([_, kind @ (0 | 1), _, _]) => (&payload[4..], *kind == 0),
                Some(_) => return Err("the CDR encapsulation is not plain CDR"),
                None => return Err("the payload is shorter than a CDR header"),
            },
        };
        Ok(Self {
            bytes,
            pos: 0,
            big_endian,
            wire,
        })
    }

    /// The next `n` values of `size` bytes each, after any padding.
    fn take(&mut self, size: usize, n: usize) -> Read<&'a [u8]> {
        if self.wire == Wire::Cdr && n > 0 {
            self.pos = self.pos.next_multiple_of(size);
        }
        let len = size.checked_mul(n).ok_or(SHORT)?;
        let end = self.pos.checked_add(len).ok_or(SHORT)?;
        let out = self.bytes.get(self.pos..end).ok_or(SHORT)?;
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> Read<u32> {
        let b = self.take(4, 1)?;
        let raw = [b[0], b[1], b[2], b[3]];
        Ok(if self.big_endian {
            u32::from_be_bytes(raw)
        } else {
            u32::from_le_bytes(raw)
        })
    }

    /// An element count, held to what the payload could contain. Every element is at least
    /// one byte, so a larger count is damage, and catching it here is what keeps a corrupt
    /// length from being turned into an allocation or a four-billion-step loop.
    fn count(&mut self) -> Read<usize> {
        let n = self.u32()? as usize;
        if n > self.bytes.len() - self.pos {
            return Err("an array is longer than the payload that holds it");
        }
        Ok(n)
    }
}

/// A fixed-width value both wire formats store as its own bytes.
trait Wide: Copy {
    fn extend(out: &mut Vec<Self>, bytes: &[u8], big_endian: bool);
}

macro_rules! wide {
    ($($t:ty),*) => {$(
        impl Wide for $t {
            fn extend(out: &mut Vec<Self>, bytes: &[u8], big_endian: bool) {
                let (chunks, _) = bytes.as_chunks::<{ size_of::<$t>() }>();
                if big_endian {
                    out.extend(chunks.iter().map(|c| <$t>::from_be_bytes(*c)));
                } else {
                    out.extend(chunks.iter().map(|c| <$t>::from_le_bytes(*c)));
                }
            }
        }
    )*};
}
wide!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

fn extend<T: Wide>(out: &mut Vec<T>, r: &mut Reader<'_>, n: usize) -> Read<()> {
    let bytes = r.take(size_of::<T>(), n)?;
    T::extend(out, bytes, r.big_endian);
    Ok(())
}

/// One column being filled.
enum Col {
    Bool(Vec<bool>),
    I8(Vec<i8>),
    U8(Vec<u8>),
    I16(Vec<i16>),
    U16(Vec<u16>),
    I32(Vec<i32>),
    U32(Vec<u32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    F32(Vec<f32>),
    F64(Vec<f64>),
    Str(Vec<i32>, String),
    Time(Vec<i64>, bool),
    Duration(Vec<i64>, bool),
    Bytes(Vec<i64>, Vec<u8>, Option<usize>),
    Seq(Vec<i32>, Box<Col>, Arc<Field>),
    /// The element column, the width, and how many lists it holds.
    Fixed(Box<Col>, usize, usize, Arc<Field>),
    Struct(Vec<Col>, Fields),
    Empty,
}

impl Col {
    fn new(shape: &Shape, rows: usize) -> Self {
        match shape {
            Shape::Prim(p) => match p {
                Prim::Bool => Self::Bool(Vec::with_capacity(rows)),
                Prim::I8 => Self::I8(Vec::with_capacity(rows)),
                Prim::U8 => Self::U8(Vec::with_capacity(rows)),
                Prim::I16 => Self::I16(Vec::with_capacity(rows)),
                Prim::U16 => Self::U16(Vec::with_capacity(rows)),
                Prim::I32 => Self::I32(Vec::with_capacity(rows)),
                Prim::U32 => Self::U32(Vec::with_capacity(rows)),
                Prim::I64 => Self::I64(Vec::with_capacity(rows)),
                Prim::U64 => Self::U64(Vec::with_capacity(rows)),
                Prim::F32 => Self::F32(Vec::with_capacity(rows)),
                Prim::F64 => Self::F64(Vec::with_capacity(rows)),
            },
            Shape::Str => Self::Str(vec![0], String::new()),
            Shape::Time { signed } => Self::Time(Vec::with_capacity(rows), *signed),
            Shape::Duration { signed_nanos } => {
                Self::Duration(Vec::with_capacity(rows), *signed_nanos)
            }
            Shape::Bytes { fixed } => Self::Bytes(vec![0], Vec::new(), *fixed),
            Shape::Seq(item) => Self::Seq(vec![0], Box::new(Self::new(item, 0)), item_field(item)),
            Shape::Fixed(item, n) => Self::Fixed(
                // The width comes from the log, so it sizes no allocation up front.
                Box::new(Self::new(item, 0)),
                *n,
                0,
                item_field(item),
            ),
            Shape::Struct(fields) => Self::Struct(
                fields.iter().map(|(_, s)| Self::new(s, rows)).collect(),
                arrow_fields(fields),
            ),
            Shape::Empty => Self::Empty,
        }
    }

    fn read(&mut self, r: &mut Reader<'_>) -> Read<()> {
        self.read_n(r, 1)
    }

    /// Read `n` consecutive values. An array of numbers is one copy rather than `n` steps.
    fn read_n(&mut self, r: &mut Reader<'_>, n: usize) -> Read<()> {
        match self {
            Self::Bool(v) => v.extend(r.take(1, n)?.iter().map(|b| *b != 0)),
            Self::I8(v) => extend(v, r, n)?,
            Self::U8(v) => extend(v, r, n)?,
            Self::I16(v) => extend(v, r, n)?,
            Self::U16(v) => extend(v, r, n)?,
            Self::I32(v) => extend(v, r, n)?,
            Self::U32(v) => extend(v, r, n)?,
            Self::I64(v) => extend(v, r, n)?,
            Self::U64(v) => extend(v, r, n)?,
            Self::F32(v) => extend(v, r, n)?,
            Self::F64(v) => extend(v, r, n)?,
            _ => {
                for _ in 0..n {
                    self.read_one(r)?;
                }
            }
        }
        Ok(())
    }

    /// One value of a type that is not a plain number.
    fn read_one(&mut self, r: &mut Reader<'_>) -> Read<()> {
        match self {
            Self::Str(offsets, text) => {
                let n = r.count()?;
                let mut bytes = r.take(1, n)?;
                // CDR counts the terminator it writes; ROS 1 writes none.
                if r.wire == Wire::Cdr {
                    bytes = bytes.strip_suffix(&[0]).unwrap_or(bytes);
                }
                text.push_str(&String::from_utf8_lossy(bytes));
                offsets.push(i32::try_from(text.len()).map_err(|_| TOO_LONG)?);
            }
            Self::Time(out, signed) => {
                let sec = r.u32()?;
                let nanos = i64::from(r.u32()?);
                let sec = if *signed {
                    i64::from(sec as i32)
                } else {
                    i64::from(sec)
                };
                out.push(sec * NANOS + nanos);
            }
            Self::Duration(out, signed_nanos) => {
                let sec = i64::from(r.u32()? as i32);
                let raw = r.u32()?;
                let nanos = if *signed_nanos {
                    i64::from(raw as i32)
                } else {
                    i64::from(raw)
                };
                out.push(sec * NANOS + nanos);
            }
            Self::Bytes(offsets, data, fixed) => {
                let n = match fixed {
                    Some(n) => *n,
                    None => r.count()?,
                };
                data.extend_from_slice(r.take(1, n)?);
                offsets.push(data.len() as i64);
            }
            Self::Seq(offsets, item, _) => {
                let n = r.count()?;
                item.read_n(r, n)?;
                let last = offsets.last().copied().unwrap_or(0);
                let end = i32::try_from(n).ok().and_then(|n| last.checked_add(n));
                offsets.push(end.ok_or(TOO_LONG)?);
            }
            Self::Fixed(item, width, rows, _) => {
                item.read_n(r, *width)?;
                *rows += 1;
            }
            Self::Struct(cols, _) => {
                for col in cols {
                    col.read(r)?;
                }
            }
            // ROS 2 sends a placeholder byte for a type with no fields; ROS 1 sends nothing.
            Self::Empty => {
                if r.wire == Wire::Cdr {
                    r.take(1, 1)?;
                }
            }
            // Every number column is handled by `read_n`.
            _ => unreachable!("numbers are read in bulk"),
        }
        Ok(())
    }

    fn finish(self) -> Result<ArrayRef, RoboticsError> {
        fn numbers<T: ArrowPrimitiveType>(v: Vec<T::Native>) -> ArrayRef {
            Arc::new(PrimitiveArray::<T>::new(ScalarBuffer::from(v), None))
        }
        Ok(match self {
            Self::Bool(v) => Arc::new(BooleanArray::from(v)),
            Self::I8(v) => numbers::<Int8Type>(v),
            Self::U8(v) => numbers::<UInt8Type>(v),
            Self::I16(v) => numbers::<Int16Type>(v),
            Self::U16(v) => numbers::<UInt16Type>(v),
            Self::I32(v) => numbers::<Int32Type>(v),
            Self::U32(v) => numbers::<UInt32Type>(v),
            Self::I64(v) | Self::Duration(v, _) => numbers::<Int64Type>(v),
            Self::U64(v) => numbers::<UInt64Type>(v),
            Self::F32(v) => numbers::<Float32Type>(v),
            Self::F64(v) => numbers::<Float64Type>(v),
            Self::Time(v, _) => numbers::<TimestampNanosecondType>(v),
            Self::Str(offsets, text) => Arc::new(StringArray::try_new(
                OffsetBuffer::new(offsets.into()),
                Buffer::from(text.into_bytes()),
                None,
            )?),
            Self::Bytes(offsets, data, _) => Arc::new(LargeBinaryArray::try_new(
                OffsetBuffer::new(offsets.into()),
                Buffer::from(data),
                None,
            )?),
            Self::Seq(offsets, item, field) => Arc::new(ListArray::try_new(
                field,
                OffsetBuffer::new(offsets.into()),
                item.finish()?,
                None,
            )?),
            Self::Fixed(item, width, _, field) => Arc::new(FixedSizeListArray::try_new(
                field,
                width as i32,
                item.finish()?,
                None,
            )?),
            Self::Struct(cols, fields) => {
                let arrays = cols
                    .into_iter()
                    // A struct whose fields hold nothing was left out of its parent's type.
                    .filter(|c| match c {
                        Self::Empty => false,
                        Self::Struct(_, fields) => !fields.is_empty(),
                        _ => true,
                    })
                    .map(Self::finish)
                    .collect::<Result<Vec<_>, _>>()?;
                Arc::new(StructArray::try_new(fields, arrays, None)?)
            }
            Self::Empty => unreachable!("an empty type publishes no column"),
        })
    }
}

const NANOS: i64 = 1_000_000_000;
const TOO_LONG: &str = "one batch of this field passes 2 GiB";

#[cfg(test)]
mod tests {
    use arrow::array::AsArray;

    use super::*;

    const IMU: &str = "std_msgs/Header header\nQuat q\nfloat64[3] cov\nfloat32[] ranges\nuint8[] raw\n\
                       bool ok\n====\nMSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id\n\
                       ====\nMSG: a/Quat\nfloat64 x\nfloat64 w\n";

    /// Writes plain CDR the way a ROS 2 node does.
    struct W(Vec<u8>, bool);

    impl W {
        fn pad(&mut self, n: usize) {
            while !(self.0.len() - 4).is_multiple_of(n) {
                self.0.push(0);
            }
        }
        fn u32(&mut self, v: u32) -> &mut Self {
            self.pad(4);
            self.0.extend(if self.1 {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            });
            self
        }
        fn f32(&mut self, v: f32) -> &mut Self {
            self.u32(v.to_bits())
        }
        fn f64(&mut self, v: f64) -> &mut Self {
            self.pad(8);
            self.0.extend(if self.1 {
                v.to_be_bytes()
            } else {
                v.to_le_bytes()
            });
            self
        }
        fn raw(&mut self, b: &[u8]) -> &mut Self {
            self.0.extend(b);
            self
        }
    }

    fn imu(big_endian: bool) -> Vec<u8> {
        let mut w = W(vec![0, u8::from(!big_endian), 0, 0], big_endian);
        w.u32(7).u32(5).u32(5).raw(b"base\0");
        w.f64(0.25).f64(0.75).f64(1.0).f64(2.0).f64(3.0);
        w.u32(2).f32(1.5).f32(2.5).u32(3).raw(b"abc").raw(&[1]);
        w.0
    }

    #[test]
    fn both_byte_orders_decode_to_the_same_columns() {
        let d = RosDecoder::new("a/msg/T", IMU, Wire::Cdr).unwrap();
        for be in [false, true] {
            let payload = imu(be);
            let b = d
                .decode(&LargeBinaryArray::from_iter_values([&payload, &payload]))
                .unwrap();
            assert_eq!(b.num_rows(), 2);
            let header = b.column(0).as_struct();
            let stamp = header.column(0).as_primitive::<TimestampNanosecondType>();
            assert_eq!(stamp.value(1), 7_000_000_005);
            assert_eq!(header.column(1).as_string::<i32>().value(1), "base");
            let q = b.column(1).as_struct();
            assert_eq!(q.column(1).as_primitive::<Float64Type>().value(1), 0.75);
            let cov = b.column(2).as_fixed_size_list().value(1);
            assert_eq!(cov.as_primitive::<Float64Type>().values(), &[1.0, 2.0, 3.0]);
            let ranges = b.column(3).as_list::<i32>().value(1);
            assert_eq!(ranges.as_primitive::<Float32Type>().values(), &[1.5, 2.5]);
            assert_eq!(b.column(4).as_binary::<i64>().value(1), b"abc");
            assert!(b.column(5).as_boolean().value(1));
        }
    }

    #[test]
    fn ros1_values_are_packed_and_strings_carry_no_terminator() {
        let text = "Header header\nint8 a\nfloat64 b\nduration d\n====\nMSG: std_msgs/Header\n\
                    uint32 seq\ntime stamp\nstring frame_id\n";
        let mut p = Vec::new();
        for v in [9u32, 3_000_000_000, 1, 2] {
            p.extend(v.to_le_bytes());
        }
        p.extend(b"ab");
        p.push(0xff);
        p.extend(4.5f64.to_le_bytes());
        p.extend((-2i32).to_le_bytes());
        p.extend((-5i32).to_le_bytes());
        let d = RosDecoder::new("x/T", text, Wire::Ros1).unwrap();
        let b = d.decode(&LargeBinaryArray::from_iter_values([p])).unwrap();
        let h = b.column(0).as_struct();
        // Past 2038: ROS 1 seconds are unsigned.
        let stamp = h.column(1).as_primitive::<TimestampNanosecondType>();
        assert_eq!(stamp.value(0), 3_000_000_000_000_000_001);
        assert_eq!(h.column(2).as_string::<i32>().value(0), "ab");
        assert_eq!(b.column(1).as_primitive::<Int8Type>().value(0), -1);
        assert_eq!(b.column(2).as_primitive::<Float64Type>().value(0), 4.5);
        assert_eq!(
            b.column(3).as_primitive::<Int64Type>().value(0),
            -2_000_000_005
        );
    }

    #[test]
    fn a_truncated_payload_is_an_error_at_every_length() {
        let d = RosDecoder::new("a/msg/T", IMU, Wire::Cdr).unwrap();
        let payload = imu(false);
        for cut in 0..payload.len() {
            let got = d.decode(&LargeBinaryArray::from_iter_values([
                &payload[..],
                &payload[..cut],
            ]));
            assert!(
                matches!(got, Err(RoboticsError::Payload { row: 1, .. })),
                "a payload cut to {cut} bytes decoded"
            );
        }
    }

    #[test]
    fn a_corrupt_length_is_refused_before_it_is_believed() {
        let d = RosDecoder::new("a/T", "P[] ps\n====\nMSG: a/P\nstring s\n", Wire::Cdr).unwrap();
        let payload = [0, 1, 0, 0, 0xff, 0xff, 0xff, 0xff];
        assert!(d
            .decode(&LargeBinaryArray::from_iter_values([payload]))
            .is_err());
    }

    #[test]
    fn a_type_with_no_fields_takes_its_byte_and_no_column() {
        let text = "E e\nuint8 n\n====\nMSG: a/E\n";
        let d = RosDecoder::new("a/T", text, Wire::Cdr).unwrap();
        let b = d
            .decode(&LargeBinaryArray::from_iter_values([[0, 1, 0, 0, 0, 42]]))
            .unwrap();
        assert_eq!(b.num_columns(), 1);
        assert_eq!(b.column(0).as_primitive::<UInt8Type>().value(0), 42);
    }

    #[test]
    fn a_parameter_list_encapsulation_is_refused() {
        let d = RosDecoder::new("a/T", "uint8 n\n", Wire::Cdr).unwrap();
        let got = d.decode(&LargeBinaryArray::from_iter_values([[0, 3, 0, 0, 42]]));
        assert!(got.is_err());
    }

    #[test]
    fn a_time_published_on_its_own_keeps_its_value() {
        for name in [
            "builtin_interfaces/msg/Time",
            "builtin_interfaces/msg/Duration",
        ] {
            let decoder = RosDecoder::new(name, "int32 sec\nuint32 nanosec\n", Wire::Cdr).unwrap();
            let mut w = W(vec![0, 1, 0, 0], false);
            w.u32(5).u32(6);
            let out = decoder
                .decode(&LargeBinaryArray::from_iter_values([w.0]))
                .unwrap();
            assert_eq!(out.schema().field(0).name(), "sec");
            assert_eq!(out.column(0).as_primitive::<Int32Type>().value(0), 5);
            assert_eq!(out.column(1).as_primitive::<UInt32Type>().value(0), 6);
        }
    }

    #[test]
    fn a_member_that_holds_nothing_is_skipped_and_the_next_one_still_reads() {
        let text = "W w\nuint8 x\n====\nMSG: a/W\nE e\n====\nMSG: a/E\n";
        for (wire, payload) in [
            (Wire::Cdr, vec![0u8, 1, 0, 0, 0, 7]),
            (Wire::Ros1, vec![7u8]),
        ] {
            let out = RosDecoder::new("a/T", text, wire)
                .unwrap()
                .decode(&LargeBinaryArray::from_iter_values([payload]))
                .unwrap();
            assert_eq!(out.num_columns(), 1);
            assert_eq!(out.column(0).as_primitive::<UInt8Type>().value(0), 7);
        }
    }
}
