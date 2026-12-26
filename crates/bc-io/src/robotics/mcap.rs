//! One MCAP chunk in, one `RecordBatch` of its messages out.
//!
//! The container is documented at <https://mcap.dev/spec>. Every record is an opcode byte,
//! a little-endian `u64` length, and that many bytes of content. A *chunk* is a record whose
//! content is a compressed run of further records, and messages live inside chunks.

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Read;
use std::sync::Arc;

use arrow::array::{ArrayRef, Int64Array, LargeBinaryBuilder, StringBuilder};
use arrow::array::{RecordBatch, RecordBatchOptions, TimestampNanosecondArray};
use arrow::datatypes::{DataType, Field, Schema, TimeUnit};

use super::RoboticsError;

/// Opcodes of the two records this module reads. Everything else in a chunk (schemas,
/// channels) is repeated in the summary, where the caller has already read it.
const OP_MESSAGE: u8 = 0x05;
const OP_CHUNK: u8 = 0x06;

/// Bytes of a message record before its payload: channel `u16`, sequence `u32`, log time
/// `u64`, publish time `u64`.
const MESSAGE_HEADER: usize = 22;

/// The most a chunk's *declared* size may reserve up front. The size is read from the file,
/// so a damaged one must not be able to request the machine's whole memory before a single
/// byte has been decompressed; past this the buffer grows as real data arrives.
const MAX_RESERVE: usize = 64 << 20;

/// The largest chunk this reads. Recorders close a chunk after a few megabytes, and a stream
/// that expands to gigabytes from a small file is damage or an attack on the reader's memory.
const MAX_CHUNK: u64 = 2 << 30;

/// What a message row says about the channel it was recorded on.
#[derive(Debug, Clone)]
pub struct Channel {
    pub topic: String,
    pub schema_name: Option<String>,
    pub message_encoding: String,
}

/// The rows of a chunk a query wants.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    /// Messages logged at or after this many nanoseconds.
    pub start: Option<u64>,
    /// Messages logged strictly before this many nanoseconds.
    pub end: Option<u64>,
}

/// The message columns, in the order the reader publishes them.
pub const COLUMNS: [&str; 7] = [
    "topic",
    "log_time",
    "publish_time",
    "sequence",
    "schema_name",
    "message_encoding",
    "data",
];

struct Message<'a> {
    channel: &'a Channel,
    sequence: u32,
    log_time: u64,
    publish_time: u64,
    data: &'a [u8],
}

/// Decode one whole chunk record into the messages `selection` and `channels` keep.
///
/// `chunk` starts at the chunk's opcode byte, which is where a chunk index points.
/// `channels` holds the channels to keep, keyed by id; a message on any other channel is
/// skipped before its payload is copied, so a query for `/gps` does not pay for `/camera`
/// beyond decompressing the chunk they share.
///
/// Rows come back in log-time order. Messages logged at the same instant keep the order
/// they were written in, which is what the reference reader does.
///
/// # Errors
///
/// [`RoboticsError`] when the bytes are not a chunk, the codec is unknown, or a record
/// runs past the end of its container.
pub fn decode_chunk(
    chunk: &[u8],
    channels: &HashMap<u16, Channel>,
    selection: &Selection,
    columns: &[String],
) -> Result<RecordBatch, RoboticsError> {
    let records = chunk_records(chunk)?;
    let mut messages: Vec<Message<'_>> = Vec::new();
    let mut rest: &[u8] = &records;
    while !rest.is_empty() {
        let (op, content, tail) = next_record(rest)?;
        rest = tail;
        if op != OP_MESSAGE {
            continue;
        }
        if content.len() < MESSAGE_HEADER {
            return Err(RoboticsError::Mcap("a message record is truncated".into()));
        }
        let Some(channel) = channels.get(&u16::from_le_bytes([content[0], content[1]])) else {
            continue;
        };
        let log_time = le_u64(&content[6..14]);
        if selection.start.is_some_and(|s| log_time < s)
            || selection.end.is_some_and(|e| log_time >= e)
        {
            continue;
        }
        messages.push(Message {
            channel,
            sequence: u32::from_le_bytes([content[2], content[3], content[4], content[5]]),
            log_time,
            publish_time: le_u64(&content[14..22]),
            data: &content[MESSAGE_HEADER..],
        });
    }
    // Stable, so equal times keep their written order. Nearly free on the usual chunk,
    // which is already sorted.
    messages.sort_by_key(|m| m.log_time);
    build(&messages, columns)
}

/// The decompressed record stream inside a chunk record, checked against its CRC.
///
/// The reference readers leave this check off unless asked. It is on here because a flipped
/// byte in a payload is otherwise a wrong sensor reading that nothing downstream can detect.
/// A recorder that wrote no CRC wrote zero.
fn chunk_records(chunk: &[u8]) -> Result<Cow<'_, [u8]>, RoboticsError> {
    let records = decompress(chunk)?;
    // A chunk record's CRC sits after its opcode, length, two times and uncompressed size.
    let recorded = le_u32(&chunk[33..37]);
    if recorded != 0 && crc32fast::hash(&records) != recorded {
        return Err(RoboticsError::Mcap(
            "a chunk's contents do not match its checksum, so the file is damaged".into(),
        ));
    }
    Ok(records)
}

fn decompress(chunk: &[u8]) -> Result<Cow<'_, [u8]>, RoboticsError> {
    let (op, content, _) = next_record(chunk)?;
    if op != OP_CHUNK {
        return Err(RoboticsError::Mcap(format!(
            "expected a chunk record, found opcode {op:#04x}"
        )));
    }
    // start time u64, end time u64, uncompressed size u64, crc u32, then a string.
    let short = || RoboticsError::Mcap("a chunk header is truncated".into());
    let declared = le_u64(content.get(16..24).ok_or_else(short)?);
    let name_len = le_u32(content.get(28..32).ok_or_else(short)?) as usize;
    let after_name = 32usize.checked_add(name_len).ok_or_else(short)?;
    let codec = content.get(32..after_name).ok_or_else(short)?;
    let body = content.get(after_name..).ok_or_else(short)?;
    let size = usize::try_from(le_u64(body.get(..8).ok_or_else(short)?)).map_err(|_| short())?;
    let compressed = body[8..].get(..size).ok_or_else(short)?;

    let damaged =
        |e: std::io::Error| RoboticsError::Mcap(format!("chunk does not decompress: {e}"));
    let reserve = usize::try_from(declared)
        .unwrap_or(MAX_RESERVE)
        .min(MAX_RESERVE);
    if !codec.is_empty() && declared > MAX_CHUNK {
        return Err(RoboticsError::Mcap(format!(
            "a chunk declares {declared} bytes, past the {MAX_CHUNK} a reader accepts"
        )));
    }
    let mut out = Vec::with_capacity(reserve);
    match codec {
        b"" => return Ok(Cow::Borrowed(compressed)),
        // One byte past the declared size is enough to notice a stream that is longer than
        // it says, without letting a hostile one expand without limit.
        b"zstd" => zstd::stream::read::Decoder::new(compressed)
            .and_then(|d| d.take(declared.saturating_add(1)).read_to_end(&mut out))
            .map_err(damaged)?,
        b"lz4" => lz4_flex::frame::FrameDecoder::new(compressed)
            .take(declared.saturating_add(1))
            .read_to_end(&mut out)
            .map_err(damaged)?,
        other => {
            return Err(RoboticsError::Compression(
                String::from_utf8_lossy(other).into_owned(),
            ))
        }
    };
    if out.len() as u64 != declared {
        return Err(RoboticsError::Mcap(format!(
            "a chunk declares {declared} bytes and decompresses to a different size"
        )));
    }
    Ok(Cow::Owned(out))
}

/// Split the first record off `bytes`: its opcode, its content, and what follows it.
fn next_record(bytes: &[u8]) -> Result<(u8, &[u8], &[u8]), RoboticsError> {
    let short = || RoboticsError::Mcap("a record runs past the end of its container".into());
    let op = *bytes.first().ok_or_else(short)?;
    let len = usize::try_from(le_u64(bytes.get(1..9).ok_or_else(short)?)).map_err(|_| short())?;
    let body = &bytes[9..];
    if len > body.len() {
        return Err(short());
    }
    let (content, tail) = body.split_at(len);
    Ok((op, content, tail))
}

fn le_u64(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |acc, &x| (acc << 8) | u64::from(x))
}

fn le_u32(b: &[u8]) -> u32 {
    b.iter().rev().fold(0, |acc, &x| (acc << 8) | u32::from(x))
}

/// Build only the columns asked for. Payloads dominate a log's bytes, so a query that
/// counts messages per topic copies none of them.
fn build(messages: &[Message<'_>], columns: &[String]) -> Result<RecordBatch, RoboticsError> {
    let stamps = |f: fn(&Message<'_>) -> u64| -> Result<ArrayRef, RoboticsError> {
        let nanos = messages.iter().map(|m| i64::try_from(f(m)));
        let nanos: Vec<i64> = nanos.collect::<Result<_, _>>().map_err(|_| {
            RoboticsError::Mcap(
                "a message time is past the year 2262, the last one a nanosecond timestamp holds"
                    .into(),
            )
        })?;
        Ok(Arc::new(TimestampNanosecondArray::from(nanos)))
    };
    let mut fields = Vec::with_capacity(columns.len());
    let mut arrays: Vec<ArrayRef> = Vec::with_capacity(columns.len());
    for name in columns {
        let array: ArrayRef = match name.as_str() {
            "topic" => strings(messages, |m| Some(&m.channel.topic)),
            "log_time" => stamps(|m| m.log_time)?,
            "publish_time" => stamps(|m| m.publish_time)?,
            "sequence" => Arc::new(Int64Array::from_iter_values(
                messages.iter().map(|m| i64::from(m.sequence)),
            )),
            "schema_name" => strings(messages, |m| m.channel.schema_name.as_deref()),
            "message_encoding" => strings(messages, |m| Some(&m.channel.message_encoding)),
            "data" => {
                let bytes = messages.iter().map(|m| m.data.len()).sum();
                let mut b = LargeBinaryBuilder::with_capacity(messages.len(), bytes);
                for m in messages {
                    b.append_value(m.data);
                }
                Arc::new(b.finish())
            }
            other => {
                return Err(RoboticsError::Mcap(format!(
                    "no message column named {other:?}"
                )))
            }
        };
        fields.push(Field::new(name, column_type(name), true));
        arrays.push(array);
    }
    let options = RecordBatchOptions::new().with_row_count(Some(messages.len()));
    Ok(RecordBatch::try_new_with_options(
        Arc::new(Schema::new(fields)),
        arrays,
        &options,
    )?)
}

fn column_type(name: &str) -> DataType {
    match name {
        "log_time" | "publish_time" => DataType::Timestamp(TimeUnit::Nanosecond, None),
        "sequence" => DataType::Int64,
        "data" => DataType::LargeBinary,
        _ => DataType::Utf8,
    }
}

fn strings<'a>(messages: &'a [Message<'a>], f: fn(&'a Message<'a>) -> Option<&'a str>) -> ArrayRef {
    let mut b = StringBuilder::with_capacity(messages.len(), messages.len() * 16);
    for m in messages {
        b.append_option(f(m));
    }
    Arc::new(b.finish())
}

#[cfg(test)]
mod tests {
    use arrow::array::{Array, AsArray};
    use arrow::datatypes::TimestampNanosecondType;

    use super::*;

    fn record(op: u8, content: &[u8]) -> Vec<u8> {
        let mut out = vec![op];
        out.extend((content.len() as u64).to_le_bytes());
        out.extend(content);
        out
    }

    fn message(channel: u16, seq: u32, t: u64, data: &[u8]) -> Vec<u8> {
        let mut c = channel.to_le_bytes().to_vec();
        c.extend(seq.to_le_bytes());
        c.extend(t.to_le_bytes());
        c.extend(t.to_le_bytes());
        c.extend(data);
        record(OP_MESSAGE, &c)
    }

    fn chunk(codec: &str, declared: u64, body: &[u8]) -> Vec<u8> {
        let mut c = vec![0u8; 16];
        c.extend(declared.to_le_bytes());
        c.extend(0u32.to_le_bytes());
        c.extend((codec.len() as u32).to_le_bytes());
        c.extend(codec.as_bytes());
        c.extend((body.len() as u64).to_le_bytes());
        c.extend(body);
        record(OP_CHUNK, &c)
    }

    fn channels() -> HashMap<u16, Channel> {
        [(1, "/imu"), (2, "/gps")]
            .into_iter()
            .map(|(id, topic)| {
                let c = Channel {
                    topic: topic.into(),
                    schema_name: None,
                    message_encoding: "cdr".into(),
                };
                (id, c)
            })
            .collect()
    }

    fn all() -> Vec<String> {
        COLUMNS.iter().map(ToString::to_string).collect()
    }

    fn times(b: &RecordBatch) -> Vec<i64> {
        let i = b.schema().index_of("log_time").unwrap();
        b.column(i)
            .as_primitive::<TimestampNanosecondType>()
            .values()
            .to_vec()
    }

    #[test]
    fn every_codec_yields_the_same_rows_in_log_time_order() {
        let body: Vec<u8> = [
            message(1, 0, 30, b"c"),
            message(2, 1, 10, b"a"),
            message(1, 2, 10, b"b"),
        ]
        .concat();
        let n = body.len() as u64;
        let mut lz4 = lz4_flex::frame::FrameEncoder::new(Vec::new());
        std::io::Write::write_all(&mut lz4, &body).unwrap();
        let framed = [
            chunk("", n, &body),
            chunk("zstd", n, &zstd::encode_all(&body[..], 3).unwrap()),
            chunk("lz4", n, &lz4.finish().unwrap()),
        ];
        for c in framed {
            let b = decode_chunk(&c, &channels(), &Selection::default(), &all()).unwrap();
            assert_eq!(times(&b), [10, 10, 30]);
            // The tie at 10 keeps written order: `a` was written before `b`.
            let data = b.column(6).as_binary::<i64>();
            assert_eq!(
                [data.value(0), data.value(1), data.value(2)],
                [b"a", b"b", b"c"]
            );
            assert_eq!(b.column(4).null_count(), 3);
        }
    }

    #[test]
    fn the_start_is_inclusive_and_the_end_exclusive() {
        let body: Vec<u8> = (0..5)
            .flat_map(|i| message(1, i, u64::from(i), b""))
            .collect();
        let sel = Selection {
            start: Some(1),
            end: Some(3),
        };
        let c = chunk("", body.len() as u64, &body);
        let b = decode_chunk(&c, &channels(), &sel, &["log_time".into()]).unwrap();
        assert_eq!(times(&b), [1, 2]);
    }

    #[test]
    fn a_projection_of_nothing_still_counts_rows() {
        let body = message(1, 0, 5, b"payload");
        let c = chunk("", body.len() as u64, &body);
        let b = decode_chunk(&c, &channels(), &Selection::default(), &[]).unwrap();
        assert_eq!((b.num_rows(), b.num_columns()), (1, 0));
    }

    #[test]
    fn a_flipped_payload_byte_fails_the_checksum() {
        let body = message(1, 0, 5, b"abcd");
        let mut good = chunk("", body.len() as u64, &body);
        let crc = crc32fast::hash(&body).to_le_bytes();
        good[33..37].copy_from_slice(&crc);
        let read = |c: &[u8]| decode_chunk(c, &channels(), &Selection::default(), &all());
        assert_eq!(read(&good).unwrap().num_rows(), 1);
        let last = good.len() - 1;
        good[last] ^= 1;
        let error = read(&good).unwrap_err().to_string();
        assert!(error.contains("checksum"), "{error}");
    }

    #[test]
    fn damage_is_an_error_and_never_a_panic() {
        let body = [message(1, 0, 5, b"payload"), message(2, 1, 6, b"x")].concat();
        let good = chunk(
            "zstd",
            body.len() as u64,
            &zstd::encode_all(&body[..], 3).unwrap(),
        );
        for cut in 0..good.len() {
            assert!(
                decode_chunk(&good[..cut], &channels(), &Selection::default(), &all()).is_err(),
                "a chunk cut to {cut} bytes decoded"
            );
        }
        // A stream longer than it declares, which is how a decompression bomb looks.
        let bomb = chunk(
            "zstd",
            4,
            &zstd::encode_all(&vec![0u8; 1 << 20][..], 3).unwrap(),
        );
        assert!(decode_chunk(&bomb, &channels(), &Selection::default(), &all()).is_err());
        // A declared size no machine could reserve.
        let liar = chunk("zstd", u64::MAX, &zstd::encode_all(&body[..], 3).unwrap());
        assert!(decode_chunk(&liar, &channels(), &Selection::default(), &all()).is_err());
        // An honest size past the limit is refused before a byte is expanded.
        let huge = chunk(
            "zstd",
            MAX_CHUNK + 1,
            &zstd::encode_all(&body[..], 3).unwrap(),
        );
        let error = decode_chunk(&huge, &channels(), &Selection::default(), &all()).unwrap_err();
        assert!(error.to_string().contains("a reader accepts"), "{error}");
        let odd = chunk("brotli", 1, b"x");
        assert!(matches!(
            decode_chunk(&odd, &channels(), &Selection::default(), &all()),
            Err(RoboticsError::Compression(c)) if c == "brotli"
        ));
    }

    #[test]
    fn a_time_no_timestamp_can_hold_is_an_error() {
        let body = message(1, 0, u64::MAX, b"x");
        let out = decode_chunk(
            &chunk("", body.len() as u64, &body),
            &channels(),
            &Selection::default(),
            &all(),
        );
        assert!(out.is_err());
    }
}
