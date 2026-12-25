//! Robot-log FFI: MCAP chunks to Arrow, and ROS payloads to typed columns.

use std::collections::HashMap;

use arrow::array::{Array, LargeBinaryArray, RecordBatch};
use arrow::datatypes::Schema;
use arrow_pyarrow::PyArrowType;
use bc_io::robotics::mcap::{decode_chunk, Channel, Selection};
use bc_io::robotics::ros::{RosDecoder as Decoder, Wire};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Decode one MCAP chunk record into a batch of its messages, in log-time order.
///
/// `channels` maps a channel id to its topic, schema name and message encoding, and holds
/// only the channels wanted: a message on any other is skipped. `start` is inclusive and
/// `end` exclusive, both in nanoseconds.
#[pyfunction]
#[pyo3(signature = (chunk, channels, columns, start=None, end=None))]
fn mcap_decode_chunk(
    py: Python<'_>,
    chunk: &[u8],
    channels: HashMap<u16, (String, Option<String>, String)>,
    columns: Vec<String>,
    start: Option<u64>,
    end: Option<u64>,
) -> PyResult<PyArrowType<RecordBatch>> {
    let batch = py.detach(|| {
        let channels = channels
            .into_iter()
            .map(|(id, (topic, schema_name, message_encoding))| {
                let channel = Channel {
                    topic,
                    schema_name,
                    message_encoding,
                };
                (id, channel)
            })
            .collect();
        decode_chunk(chunk, &channels, &Selection { start, end }, &columns)
    });
    batch
        .map(PyArrowType)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// One ROS message type's decoder, compiled from the definition its log carries.
#[pyclass(frozen, module = "batcher._native")]
struct RosDecoder(Decoder);

#[pymethods]
impl RosDecoder {
    /// Compile `definition`, the text of `type_name`. `ros1` selects the ROS 1 wire format
    /// over ROS 2's CDR.
    #[new]
    #[pyo3(signature = (type_name, definition, ros1=false))]
    fn new(type_name: &str, definition: &str, ros1: bool) -> PyResult<Self> {
        let wire = if ros1 { Wire::Ros1 } else { Wire::Cdr };
        Decoder::new(type_name, definition, wire)
            .map(Self)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The columns `decode` produces.
    fn schema(&self) -> PyArrowType<Schema> {
        PyArrowType(self.0.schema().as_ref().clone())
    }

    /// Decode a one-column batch of `large_binary` payloads into one column per field.
    fn decode(
        &self,
        py: Python<'_>,
        payloads: PyArrowType<RecordBatch>,
    ) -> PyResult<PyArrowType<RecordBatch>> {
        let column = payloads
            .0
            .columns()
            .first()
            .and_then(|c| c.as_any().downcast_ref::<LargeBinaryArray>())
            .ok_or_else(|| PyValueError::new_err("expected one large_binary column"))?;
        py.detach(|| self.0.decode(column))
            .map(PyArrowType)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// Register this module's functions and classes.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mcap_decode_chunk, m)?)?;
    m.add_class::<RosDecoder>()
}
