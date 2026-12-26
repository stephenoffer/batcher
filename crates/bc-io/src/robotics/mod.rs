//! Native decode of robot logs: MCAP chunks, and the ROS messages inside them.
//!
//! A drive log is millions of small messages. Walking it one message at a time in Python
//! builds a Python object per message and then an Arrow value from each, which is the
//! per-row work the control plane is not allowed to do. These modules do it a chunk at a
//! time instead: [`mcap`] turns one compressed chunk into one `RecordBatch`, and [`ros`]
//! turns a column of encoded payloads into typed columns.
//!
//! What stays in Python is the part that is per *file*: reading the summary index, deciding
//! which chunks a topic or time filter needs, and fetching their byte ranges from whatever
//! filesystem the log is on.

pub mod mcap;
mod msgdef;
pub mod ros;

/// Why a robot log could not be decoded.
///
/// Its own enum rather than more arms on [`crate::IoError`]: every variant here is about
/// the bytes of one log, and none of them is an object-store or Parquet failure.
#[derive(Debug, thiserror::Error)]
pub enum RoboticsError {
    /// The container is damaged: a record runs past its chunk, or a chunk past its file.
    #[error("malformed MCAP chunk: {0}")]
    Mcap(String),
    /// The chunk names a codec this build cannot decompress.
    #[error("unsupported MCAP chunk compression {0:?}; expected \"\", \"lz4\" or \"zstd\"")]
    Compression(String),
    /// The message definition cannot be compiled to a column layout.
    #[error("cannot decode ROS type {ty}: {reason}")]
    Definition { ty: String, reason: String },
    /// A payload does not match the definition it was recorded with.
    #[error("message {row} does not match its ROS definition: {reason}")]
    Payload { row: usize, reason: String },
    #[error("arrow error: {0}")]
    Arrow(#[from] arrow::error::ArrowError),
}
