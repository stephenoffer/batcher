"""`write.parquet` through the engine's parallel encoder reads back as pyarrow's file did.

The oracle is the writer it replaced: the same table written by `pyarrow.parquet`, read back
by pyarrow and by Batcher. Every case also reads the footer's `created_by`, because a fallback
to pyarrow passes any round-trip comparison while testing nothing about the native encoder.
"""

from __future__ import annotations

import datetime as dt
import decimal
import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import batcher as bt

pytestmark = pytest.mark.integration

_N = 300_000  # three row groups at the sink's 128Ki rows: two full, one partial


def _wide(n: int) -> pa.Table:
    """Every column type the sink is commonly handed, each with nulls."""
    idx = list(range(n))

    def nulls(values):
        return [None if i % 7 == 0 else v for i, v in zip(idx, values, strict=True)]

    day = dt.date(2020, 1, 1)
    ts = dt.datetime(2021, 6, 1, 12, 30)
    return pa.table(
        {
            "i8": pa.array(nulls([i % 100 for i in idx]), pa.int8()),
            "i16": pa.array(nulls([i % 30_000 for i in idx]), pa.int16()),
            "i32": pa.array(nulls(idx), pa.int32()),
            "i64": pa.array(nulls([i * 1_000_003 for i in idx]), pa.int64()),
            "u8": pa.array(nulls([i % 250 for i in idx]), pa.uint8()),
            "u32": pa.array(nulls([i * 7 for i in idx]), pa.uint32()),
            "u64": pa.array(nulls([i * 1_000_000_007 for i in idx]), pa.uint64()),
            "f32": pa.array(nulls([i / 3 for i in idx]), pa.float32()),
            "f64": pa.array(nulls([i / 7 for i in idx]), pa.float64()),
            "b": pa.array(nulls([i % 2 == 0 for i in idx]), pa.bool_()),
            "s": pa.array(nulls([f"s{i % 1000}" for i in idx]), pa.string()),
            "ls": pa.array(nulls([f"long-{i}" * 20 for i in idx]), pa.large_string()),
            "bin": pa.array(nulls([bytes([i % 256]) * 3 for i in idx]), pa.binary()),
            "fsb": pa.array(nulls([bytes([i % 256]) * 4 for i in idx]), pa.binary(4)),
            "d32": pa.array(nulls([day + dt.timedelta(days=i % 3000) for i in idx]), pa.date32()),
            "t32": pa.array(nulls([i % 86_400_000 for i in idx]), pa.time32("ms")),
            "t64": pa.array(nulls([i * 1000 for i in idx]), pa.time64("us")),
            "ts_s": pa.array(nulls([ts + dt.timedelta(seconds=i) for i in idx]), pa.timestamp("s")),
            "ts_us": pa.array(
                nulls([ts + dt.timedelta(microseconds=i) for i in idx]), pa.timestamp("us")
            ),
            "ts_ns": pa.array(nulls([i * 1_000_000_007 for i in idx]), pa.timestamp("ns")),
            "ts_tz": pa.array(
                nulls([ts + dt.timedelta(minutes=i) for i in idx]),
                pa.timestamp("ms", tz="America/New_York"),
            ),
            "dur": pa.array(nulls(idx), pa.duration("ms")),
            "dec": pa.array(nulls([decimal.Decimal(i) / 100 for i in idx]), pa.decimal128(12, 2)),
            "dec38": pa.array(
                nulls([decimal.Decimal(i) * 10**20 for i in idx]), pa.decimal128(38, 0)
            ),
            "lst": pa.array(nulls([list(range(i % 4)) for i in idx]), pa.list_(pa.int64())),
            "llst": pa.array(
                nulls([[f"x{i % 9}"] * (i % 3) for i in idx]), pa.large_list(pa.string())
            ),
            # No null entries: pyarrow's own writer refuses a fixed-size list with one.
            "fsl": pa.array([[float(i), -float(i)] for i in idx], pa.list_(pa.float32(), 2)),
            "st": pa.array(
                nulls([{"a": i, "b": None if i % 5 == 0 else f"b{i % 11}"} for i in idx]),
                pa.struct([("a", pa.int64()), ("b", pa.string())]),
            ),
            "mp": pa.array(
                nulls([[("k", i), ("j", -i)] for i in idx]), pa.map_(pa.string(), pa.int64())
            ),
            "dict": pa.array(nulls([f"cat{i % 5}" for i in idx])).dictionary_encode(),
            "nul": pa.nulls(n),
        }
    )


def _write_both(tmp_path, table: pa.Table, **opts) -> tuple:
    """`table` written by Batcher, and by pyarrow as the table Batcher hands its sink.

    The engine widens narrow types at its boundary (int8 to int64, float32 to float64), so
    the sink never sees `table` itself; pyarrow is given what `collect()` returns instead.
    """
    ours, theirs = tmp_path / "bt.parquet", tmp_path / "pa.parquet"
    ds = bt.from_arrow(table)
    ds.write.parquet(ours, **opts)
    pq.write_table(ds.collect(), theirs, compression=opts.get("compression", "zstd"))
    return ours, theirs


def _writer(path) -> str:
    return pq.ParquetFile(path).metadata.created_by


def test_every_common_type_reads_back_as_pyarrows_file_did(tmp_path):
    table = _wide(_N)
    ours, theirs = _write_both(tmp_path, table)
    assert _writer(ours).startswith("parquet-rs"), _writer(ours)
    meta = pq.ParquetFile(ours).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [
        131_072,
        131_072,
        37_856,
    ]
    got, want = pq.read_table(ours), pq.read_table(theirs)
    assert got.schema == want.schema
    assert got.equals(want)
    got, want = bt.read.parquet(ours).collect(), bt.read.parquet(theirs).collect()
    assert got.schema == want.schema
    assert got.equals(want)


def test_float_edge_values_survive(tmp_path):
    values = [math.nan, -0.0, 0.0, math.inf, -math.inf, None, 1.5]
    table = pa.table({"f": pa.array(values * 30_000, pa.float64())})
    ours, _ = _write_both(tmp_path, table)
    assert _writer(ours).startswith("parquet-rs")
    got = pq.read_table(ours).column("f").to_pylist()
    for g, w in zip(got, values * 30_000, strict=True):
        if w is None or g is None:
            assert g is w
        elif math.isnan(w):
            assert math.isnan(g)
        else:
            assert g == w and math.copysign(1, g) == math.copysign(1, w)


@pytest.mark.parametrize("compression", ["snappy", "zstd", "none", "ZSTD"])
def test_each_native_codec_is_written_natively(tmp_path, compression):
    table = _wide(1_000)
    ours, theirs = _write_both(tmp_path, table, compression=compression)
    assert _writer(ours).startswith("parquet-rs")
    expected = "UNCOMPRESSED" if compression == "none" else compression.upper()
    assert pq.ParquetFile(ours).metadata.row_group(0).column(0).compression == expected
    assert pq.read_table(ours).equals(pq.read_table(theirs))


def test_what_the_encoder_refuses_is_written_by_pyarrow(tmp_path):
    # gzip's default level differs between the two libraries, so it stays on pyarrow.
    ours, theirs = _write_both(tmp_path, _wide(100), compression="gzip")
    assert _writer(ours).startswith("parquet-cpp")
    assert pq.read_table(ours).equals(pq.read_table(theirs))
    # `time32[s]` has no native mapping. Handed to the sink directly, because a query's engine
    # widens it before a sink ever sees it.
    from batcher.io import ParquetSink

    table = pa.table({"t": pa.array([1, None, 3], pa.time32("s")), "x": [1, 2, 3]})
    path, reference = tmp_path / "t.parquet", tmp_path / "ref.parquet"
    ParquetSink().write(table, str(path))
    pq.write_table(table, reference)
    assert _writer(path).startswith("parquet-cpp")
    assert pq.read_table(path).equals(pq.read_table(reference))


def test_an_empty_table_keeps_its_schema(tmp_path):
    table = _wide(10).slice(0, 0)
    ours, theirs = _write_both(tmp_path, table)
    assert _writer(ours).startswith("parquet-rs")
    assert pq.read_table(ours).num_rows == 0
    assert pq.read_table(ours).schema == pq.read_table(theirs).schema


def test_a_streamed_write_is_encoded_natively(tmp_path):
    # A lazy source with a row-wise plan streams batch by batch into the sink's stream writer.
    source = tmp_path / "src.parquet"
    pq.write_table(_wide(_N), source, row_group_size=50_000)
    out = tmp_path / "out.parquet"
    query = bt.read.parquet(source).filter(bt.col("i32") % 3 != 1)
    query.write.parquet(out)
    assert _writer(out).startswith("parquet-rs")
    got, want = pq.read_table(out), query.collect()
    assert got.schema == want.schema
    assert got.equals(want)


def _raw(n: int) -> pa.Table:
    """Types a query's engine would widen first, so only the sink's own API hands them over."""
    idx = list(range(n))
    day_ms = 86_400_000
    ts = dt.datetime(2022, 3, 4, 5, 6, 7)
    return pa.table(
        {
            "i8": pa.array([i % 100 for i in idx], pa.int8()),
            "u16": pa.array([i % 60_000 for i in idx], pa.uint16()),
            "u64": pa.array([2**63 + i for i in idx], pa.uint64()),
            "f32": pa.array([i / 3 for i in idx], pa.float32()),
            "d64": pa.array([(i % 4000) * day_ms for i in idx], pa.date64()),
            "ts_s": pa.array([ts + dt.timedelta(seconds=i) for i in idx], pa.timestamp("s")),
            "ts_s_tz": pa.array(idx, pa.timestamp("s", tz="UTC")),
            "t64ns": pa.array([i * 1_001 for i in idx], pa.time64("ns")),
            "sv": pa.array([f"view{i % 50}" for i in idx], pa.string_view()),
            "lb": pa.array([bytes([i % 256]) * 5 for i in idx], pa.large_binary()),
            "dec256": pa.array([decimal.Decimal(i) / 1000 for i in idx], pa.decimal256(50, 3)),
            "dict_int": pa.array([i % 9 for i in idx], pa.int64()).dictionary_encode(),
            "lst_ts_s": pa.array(
                [[ts + dt.timedelta(seconds=i)] * (i % 3) for i in idx], pa.list_(pa.timestamp("s"))
            ),
            "st_nested": pa.array(
                [{"xs": [i % 7] * (i % 2)} for i in idx], pa.struct([("xs", pa.list_(pa.int8()))])
            ),
        }
    )


def test_raw_types_through_the_sink_read_back_as_pyarrows_file_did(tmp_path):
    from batcher.io import ParquetSink

    table = _raw(5_000)
    ours, theirs = tmp_path / "bt.parquet", tmp_path / "pa.parquet"
    ParquetSink().write(table, str(ours))
    pq.write_table(table, theirs)
    assert _writer(ours).startswith("parquet-rs")
    got, want = pq.read_table(ours), pq.read_table(theirs)
    for name in want.column_names:
        assert got.schema.field(name) == want.schema.field(name), name
        assert got.column(name).equals(want.column(name)), name
