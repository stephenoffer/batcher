"""The engine's MCAP chunk decoder against the reference `mcap` library.

The chunked path replaces a loop over the library's own reader, so that reader is the
oracle: same messages, same values, same order. Order is compared exactly. A recorder
flushes chunks by size while sensors report late, so chunks overlap in time, and getting
that merge subtly wrong returns the right multiset of messages in the wrong sequence.
"""

from __future__ import annotations

import random
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pytest

pytest.importorskip("mcap")

from mcap.reader import make_reader
from mcap.writer import CompressionType, IndexType, Writer

import batcher as bt
from batcher._internal.errors import FormatError, SchemaError
from batcher.io.formats.robotics import MCAPSource, _chunks

pytestmark = pytest.mark.unit

_T0 = 1_700_000_000_000_000_000
_MS = 1_000_000


def _write(path: Path, messages, *, chunk_size=2_000, **options) -> str:
    """Write `(topic, log_time, payload)` triples in the order given."""
    with open(path, "wb") as fh:
        writer = Writer(fh, chunk_size=chunk_size, **options)
        writer.start()
        schema = writer.register_schema(name="pkg/msg/T", encoding="ros2msg", data=b"int32 x")
        channels: dict[str, int] = {}
        for i, (topic, at, payload) in enumerate(messages):
            if topic not in channels:
                # One topic with no schema: the reference reports its name as None.
                sid = 0 if topic == "/bare" else schema
                channels[topic] = writer.register_channel(topic, "cdr", sid)
            writer.add_message(channels[topic], at, payload, at + 5, i)
        writer.finish()
    return str(path)


def _late(n: int, seed: int, spread_ms: int) -> list[tuple[str, int, bytes]]:
    """A log whose messages arrive up to `spread_ms` out of order, with many equal times."""
    rng = random.Random(seed)
    topics = ["/imu", "/lidar", "/gps", "/bare"]
    return [
        (
            rng.choice(topics),
            _T0 + (i // 3 + rng.randint(-spread_ms, spread_ms)) * _MS,
            rng.randbytes(rng.choice([0, 7, 90])),
        )
        for i in range(n)
    ]


def _reference(path: str, **kwargs) -> list[tuple]:
    with open(path, "rb") as fh:
        return [
            (
                c.topic,
                m.log_time,
                m.publish_time,
                m.sequence,
                s and s.name,
                c.message_encoding,
                m.data,
            )
            for s, c, m in make_reader(fh).iter_messages(**kwargs)
        ]


def _ours(source: MCAPSource, **kwargs) -> list[tuple]:
    table = pa.Table.from_batches(list(source.iter_batches(**kwargs)), schema=source.schema())
    for name in ("log_time", "publish_time"):
        at = table.schema.get_field_index(name)
        table = table.set_column(at, name, table.column(name).cast(pa.int64()))
    return list(zip(*(c.to_pylist() for c in table.columns), strict=True))


@pytest.fixture
def native_only(monkeypatch):
    """Fail if a read falls back to the message loop, which would compare it with itself."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("fell back to the message-at-a-time path")

    monkeypatch.setattr(MCAPSource, "_batches_from", refuse)


@pytest.mark.parametrize("compression", list(CompressionType))
@pytest.mark.parametrize("spread_ms", [0, 40, 4_000])
def test_matches_the_reference_reader_message_for_message(
    tmp_path, native_only, compression, spread_ms
) -> None:
    path = _write(tmp_path / "a.mcap", _late(3_000, spread_ms, spread_ms), compression=compression)
    expected = _reference(path)
    with open(path, "rb") as fh:
        chunks = make_reader(fh).get_summary().chunk_indexes
    assert len(chunks) > 10, "one chunk would leave the merge untested"
    if spread_ms:
        starts = [c.message_start_time for c in chunks[1:]]
        ends = [c.message_end_time for c in chunks[:-1]]
        assert any(s <= e for s, e in zip(starts, ends, strict=True)), "no chunks overlap"

    assert _ours(MCAPSource(path)) == expected


@pytest.mark.parametrize("topics", [["/imu"], ["/gps", "/bare"], ["/nope"], []])
def test_a_topic_restriction_matches(tmp_path, native_only, topics) -> None:
    path = _write(tmp_path / "a.mcap", _late(2_000, 1, 60))
    assert _ours(MCAPSource(path, topics=topics)) == [
        row for row in _reference(path) if row[0] in topics
    ]


def test_time_bounds_are_half_open_like_the_reference(tmp_path) -> None:
    path = _write(tmp_path / "a.mcap", _late(2_000, 2, 60))
    # Bounds that messages sit on exactly, which is where inclusive and exclusive differ.
    recorded = sorted({r[1] for r in _reference(path, topics=["/imu"])})
    lo, hi = recorded[100], recorded[250]
    with open(path, "rb") as fh:
        plan = _chunks.plan_chunks(make_reader(fh).get_summary(), ["/imu"], lo, hi)
        times = [
            t
            for b in _chunks.chunked_batches(fh, plan, ["log_time"])
            for t in b.column(0).cast(pa.int64()).to_pylist()
        ]
    expected = [r[1] for r in _reference(path, topics=["/imu"], start_time=lo, end_time=hi)]
    assert lo in expected and hi not in expected
    assert times == expected


def test_a_projection_drops_the_time_column_it_orders_by(tmp_path, native_only) -> None:
    path = _write(tmp_path / "a.mcap", _late(2_000, 3, 60))
    batches = list(MCAPSource(path).iter_batches(["sequence", "topic"]))
    assert all(b.schema.names == ["sequence", "topic"] for b in batches)
    got = [n for b in batches for n in b.column("sequence").to_pylist()]
    assert got == [row[3] for row in _reference(path)]


def test_batches_are_bounded_and_small_chunks_are_joined(tmp_path, native_only) -> None:
    steady = [("/imu", _T0 + i * _MS, b"x" * 8) for i in range(20_000)]
    small = _write(tmp_path / "small.mcap", steady, chunk_size=1_000)
    large = _write(tmp_path / "large.mcap", steady, chunk_size=1 << 24)
    for path in (small, large):
        sizes = [b.num_rows for b in MCAPSource(path).iter_batches()]
        assert sum(sizes) == 20_000
        assert max(sizes) <= 8_192
        assert len(sizes) <= 4


@pytest.mark.parametrize(
    "options",
    [
        {"use_chunking": False},
        {"index_types": IndexType.NONE},
        {"repeat_channels": False},
        {"use_statistics": False},
    ],
    ids=["unchunked", "no-index", "no-summary-channels", "no-statistics"],
)
def test_a_file_its_summary_cannot_answer_for_is_not_planned(tmp_path, options) -> None:
    path = _write(tmp_path / "a.mcap", _late(300, 4, 5), **options)
    with open(path, "rb") as fh:
        assert _chunks.plan_chunks(make_reader(fh).get_summary(), None, None, None) is None


def test_an_unindexed_file_still_reads(tmp_path) -> None:
    path = _write(tmp_path / "a.mcap", _late(300, 4, 5), index_types=IndexType.NONE)
    assert _ours(MCAPSource(path)) == _reference(path)


def test_a_damaged_chunk_is_reported_not_skipped(tmp_path) -> None:
    path = _write(tmp_path / "a.mcap", _late(2_000, 5, 5), compression=CompressionType.ZSTD)
    with open(path, "r+b") as fh:
        chunk = make_reader(fh).get_summary().chunk_indexes[3]
        fh.seek(chunk.chunk_start_offset + chunk.chunk_length // 2)
        fh.write(b"\x00" * 40)
    with pytest.raises(FormatError, match="chunk"):
        list(MCAPSource(path).iter_batches())
    skipping = MCAPSource(path, on_error="skip")
    assert sum(b.num_rows for b in skipping.iter_batches()) < 2_000
    assert skipping.corrupt_files() == [path]


def test_a_flipped_byte_in_an_uncompressed_chunk_is_caught(tmp_path) -> None:
    path = _write(tmp_path / "a.mcap", _late(500, 6, 5), compression=CompressionType.NONE)
    with open(path, "r+b") as fh:
        chunk = make_reader(fh).get_summary().chunk_indexes[2]
        at = chunk.chunk_start_offset + chunk.chunk_length - 1
        fh.seek(at)
        last = fh.read(1)[0]
        fh.seek(at)
        fh.write(bytes([last ^ 1]))
    with pytest.raises(FormatError, match="checksum"):
        list(MCAPSource(path).iter_batches())


# ---- typed messages ----------------------------------------------------------

_IMU = """\
std_msgs/Header header
geometry_msgs/Vector3 gyro
float64[9] covariance
int32[] codes
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: geometry_msgs/Vector3
float64 x
float64 y
float64 z
"""


def _imu_log(path: Path, n: int = 50) -> str:
    ros2 = pytest.importorskip("mcap_ros2.writer")
    with open(path, "wb") as fh:
        writer = ros2.Writer(fh)
        imu = writer.register_msgdef("demo_msgs/msg/Imu", _IMU)
        note = writer.register_msgdef("std_msgs/msg/String", "string data")
        for i in range(n):
            at = _T0 + i * _MS
            message = {
                "header": {"stamp": {"sec": i, "nanosec": 7}, "frame_id": "imu" * (i % 4)},
                "gyro": {"x": i * 0.5, "y": -1.0, "z": 0.25},
                "covariance": [float(i)] * 9,
                "codes": list(range(i % 5)),
            }
            writer.write_message("/imu", imu, message, at, at, i)
            writer.write_message("/note", note, {"data": f"n{i}"}, at, at, i)
        writer.finish()
    return str(path)


def test_decoded_messages_match_the_reference_decoder(tmp_path) -> None:
    path = _imu_log(tmp_path / "a.mcap")
    from mcap_ros2.decoder import DecoderFactory

    with open(path, "rb") as fh:
        reader = make_reader(fh, decoder_factories=[DecoderFactory()])
        expected = [m for *_, m in reader.iter_decoded_messages(topics=["/imu"])]
    ds = bt.read.mcap(path, topics=["/imu"], decode=True)
    assert "data" not in ds.columns
    got = ds.collect().to_pydict()["message"]
    assert len(got) == len(expected) == 50
    for ours, theirs in zip(got, expected, strict=True):
        assert ours["header"]["frame_id"] == theirs.header.frame_id
        stamp = theirs.header.stamp
        assert ours["header"]["stamp"].value == stamp.sec * 10**9 + stamp.nanosec
        assert ours["gyro"] == {"x": theirs.gyro.x, "y": theirs.gyro.y, "z": theirs.gyro.z}
        assert ours["covariance"] == list(theirs.covariance)
        assert ours["codes"] == list(theirs.codes)


def test_a_decoded_field_is_queried_like_any_struct(tmp_path) -> None:
    path = _imu_log(tmp_path / "a.mcap")
    ds = bt.read.mcap(path, topics=["/imu"], decode=True)
    gyro = bt.col("message").struct.field("gyro").struct.field("x")
    out = ds.filter(gyro > 23.0).select("sequence", x=gyro).collect().to_pydict()
    assert out == {"sequence": [47, 48, 49], "x": [23.5, 24.0, 24.5]}


def test_reading_several_types_decoded_names_them(tmp_path) -> None:
    path = _imu_log(tmp_path / "a.mcap")
    with pytest.raises(SchemaError, match=r"/imu \(demo_msgs/msg/Imu\), /note"):
        bt.read.mcap(path, decode=True).collect()


def test_a_decoded_split_is_rebuilt_decoded(tmp_path) -> None:
    source = MCAPSource(_imu_log(tmp_path / "a.mcap"), topics=["/note"], decode=True)
    (split,) = source.splits()
    (batch,) = split.read()
    assert batch.column("message").to_pylist()[3] == {"data": "n3"}


def test_a_bound_before_1970_reads_the_whole_log(tmp_path) -> None:
    path = _write(tmp_path / "a.mcap", _late(500, 6, 60))
    log = bt.read.mcap(path)
    early = bt.lit(datetime(1969, 1, 1))
    assert log.filter(bt.col("log_time") > early).select("sequence").count() == 500
    assert log.filter(bt.col("log_time") < early).select("sequence").count() == 0


def test_memory_is_bounded_by_what_a_chunk_holds_not_what_the_index_says(
    tmp_path, monkeypatch
) -> None:
    path = _write(tmp_path / "a.mcap", _late(2_000, 7, 60))
    running, most = 0, 0

    class Counting:
        """Runs each decode at once and counts how many results are waiting to be read."""

        def __init__(self, *_, **__) -> None: ...

        def submit(self, fn, *args):
            nonlocal running, most
            running, out = running + 1, fn(*args)
            most = max(most, running)

            class Done:
                def result(self):
                    nonlocal running
                    running -= 1
                    return out

            return Done()

        def shutdown(self, **_) -> None: ...

    monkeypatch.setattr(_chunks, "ThreadPoolExecutor", Counting)
    monkeypatch.setattr(_chunks, "_INFLIGHT_BYTES", 5_000)
    with open(path, "rb") as fh:
        plan = _chunks.plan_chunks(make_reader(fh).get_summary(), None, None, None)
        for chunk in plan.chunks:
            chunk.uncompressed_size = 1
        rows = sum(b.num_rows for b in _chunks.chunked_batches(fh, plan, ["sequence"]))
    assert rows == 2_000 and len(plan.chunks) > 10
    # Full chunks pass 2,000 bytes, so 5,000 holds two, or three with the short last one.
    assert most <= 3
