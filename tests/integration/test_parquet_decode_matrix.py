"""Batcher's native Parquet reader against pyarrow's, for every value encoding and codec.

The `parquet` crate Batcher builds is patched (`third_party/README.md`) to decode into buffers it
does not zero first. That is sound only if every decoder writes each value before anything reads
it, and this is the check: each encoding pyarrow writes, under each codec, with nulls and pages
small enough that a row group spans many, read natively and held to pyarrow's own read.

Each file is read twice: through the engine's native `read_parquet`, which is the decoder itself
and must match pyarrow exactly, and through `bt.read.parquet`. The engine widens 32-bit integers and
floats to 64 bits at its boundary, so that second read is compared with pyarrow's cast to its types.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt
from batcher._internal.native import engine

pytestmark = pytest.mark.integration

_N = 120_000

#: The encodings each case must leave in the file, so a writer that quietly fell back to
#: another encoding cannot turn a case into a repeat of the plain one.
_EXPECTED = {
    "plain": {"i64": "PLAIN", "f64": "PLAIN"},
    "dictionary": {"i64": "RLE_DICTIONARY", "f64": "RLE_DICTIONARY"},
    "delta-and-byte-stream-split": {"i64": "DELTA_BINARY_PACKED", "f64": "BYTE_STREAM_SPLIT"},
}

_ENCODINGS = {
    "plain": {"use_dictionary": False},
    "dictionary": {"use_dictionary": True},
    "delta-and-byte-stream-split": {
        "use_dictionary": False,
        "column_encoding": {
            "i64": "DELTA_BINARY_PACKED",
            "i32": "DELTA_BINARY_PACKED",
            "d": "DELTA_BINARY_PACKED",
            "f64": "BYTE_STREAM_SPLIT",
            "f32": "BYTE_STREAM_SPLIT",
        },
    },
}


def _table() -> pa.Table:
    rng = np.random.default_rng(7)

    def with_nulls(values, share: float) -> pa.Array:
        return pa.array(values, mask=rng.random(len(values)) < share)

    return pa.table(
        {
            "i64": with_nulls(rng.integers(-(10**12), 10**12, _N), 0.1),
            "i32": pa.array(rng.integers(-1000, 1000, _N).astype("int32")),
            "f64": with_nulls(rng.normal(size=_N), 0.05),
            "f32": pa.array(rng.normal(size=_N).astype("float32")),
            "b": with_nulls(rng.random(_N) < 0.5, 0.2),
            "d": pa.array(rng.integers(0, 20_000, _N).astype("int32")).cast(pa.date32()),
            "ts": pa.array(rng.integers(0, 10**15, _N)).cast(pa.timestamp("us")),
            # A run of one value, so a delta encoding takes its zero-bit-width shortcut.
            "flat": pa.array(np.full(_N, 42, dtype="int64")),
            "s": pa.array([f"k{x}" for x in rng.integers(0, 30, _N)]),
        }
    )


@pytest.mark.parametrize("compression", ["snappy", "zstd", "none"])
@pytest.mark.parametrize("encoding", sorted(_ENCODINGS))
def test_every_value_reads_back_as_pyarrow_reads_it(tmp_path, compression, encoding):
    path = tmp_path / "t.parquet"
    pq.write_table(
        _table(),
        path,
        compression=compression,
        row_group_size=40_000,
        data_page_size=16 << 10,
        **_ENCODINGS[encoding],
    )
    meta = pq.ParquetFile(path).metadata
    assert meta.num_row_groups == 3
    columns = {
        meta.row_group(0).column(i).path_in_schema: meta.row_group(0).column(i)
        for i in range(meta.num_columns)
    }
    expected_codec = "UNCOMPRESSED" if compression == "none" else compression.upper()
    assert columns["i64"].compression == expected_codec
    for name, wanted in _EXPECTED[encoding].items():
        assert wanted in columns[name].encodings, (name, columns[name].encodings)
    want = pq.read_table(path)

    native = pa.Table.from_batches(engine().read_parquet(str(path), [], None, 65_536))
    assert native.schema == want.schema
    for name in want.column_names:
        assert native.column(name).equals(want.column(name)), name

    got = bt.read.parquet(path).collect()
    assert got.num_rows == _N
    widened = want.cast(got.schema)
    for name in got.column_names:
        assert got.column(name).equals(widened.column(name)), name
