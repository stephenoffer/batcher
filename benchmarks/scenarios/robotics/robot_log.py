"""What it takes to turn a robot log into training data, step by step, against the tools used now.

Four steps, each timed on its own against what a robotics team runs it with today:

1. **scan** reads every message of an MCAP log. The reference is the `mcap` library.
2. **decode** turns IMU payloads into typed values. The reference is `mcap_ros2`, which
   builds a Python object per message.
3. **sync** gives every camera frame the nearest IMU reading. The references are Polars'
   `join_asof` and DuckDB's `ASOF JOIN`, run once in each direction because it has no
   nearest mode.
4. **chunk** pairs every step with its next 16 actions. The references are DuckDB, with a
   window per offset as Batcher does, and NumPy fancy indexing over the sorted steps.

Every result is compared before its time is printed, and a mismatch exits non-zero. The
library steps hold their result as Python objects, because that is what those libraries
return; the time to build an Arrow table from them is not charged.

Run:
    python benchmarks/scenarios/robotics/robot_log.py
    python benchmarks/scenarios/robotics/robot_log.py --messages 2000000 --runs 5
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pyarrow as pa

import batcher as bt
from batcher import col
from batcher.robotics import action_chunks, synchronize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from envinfo import machine_fingerprint, require_quiet_box, require_release_build

_T0 = 1_700_000_000_000_000_000
_HORIZON = 16
_IMU = """\
std_msgs/Header header
geometry_msgs/Vector3 angular_velocity
geometry_msgs/Vector3 linear_acceleration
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


def _write_log(path: Path, messages: int) -> None:
    """A log of 200 Hz IMU messages with a 48 KiB camera frame every tenth one."""
    from mcap.writer import CompressionType, Writer

    rng = np.random.default_rng(0)
    values = rng.normal(size=(messages, 6))
    with open(path, "wb") as fh:
        writer = Writer(fh, chunk_size=4 << 20, compression=CompressionType.ZSTD)
        writer.start(profile="ros2")
        imu_type = writer.register_schema("demo_msgs/msg/Imu", "ros2msg", _IMU.encode())
        raw_type = writer.register_schema("demo_msgs/msg/Jpeg", "ros2msg", b"uint8[] data")
        imu = writer.register_channel("/imu", "cdr", imu_type)
        camera = writer.register_channel("/camera", "cdr", raw_type)
        for i in range(messages):
            at = _T0 + i * 5_000_000
            # CDR: a 4-byte header, the stamp, "imu" with its terminator, then 8-byte
            # alignment counted from the end of the header.
            payload = b"\x00\x01\x00\x00" + struct.pack(
                "<iII4s", at // 10**9, at % 10**9, 4, b"imu\0"
            )
            writer.add_message(imu, at, payload + values[i].tobytes(), at, i)
            if i % 10 == 0:
                # Fresh random bytes each time: a JPEG does not compress, and neither may this.
                frame = rng.bytes(48 << 10)
                body = b"\x00\x01\x00\x00" + struct.pack("<I", len(frame)) + frame
                writer.add_message(camera, at + 1_000_001, body, at, i)
        writer.finish()


def _best(fn: Callable[[], object], runs: int) -> tuple[float, object]:
    """Best of `runs` in milliseconds, after one untimed warm-up, plus the last result."""
    fn()
    best, result = float("inf"), None
    for _ in range(runs):
        started = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - started)
    return best * 1000, result


class Mismatch(Exception):
    """Two engines disagreed, so neither may be timed."""


def _require(same: bool, what: str) -> None:
    if not same:
        raise Mismatch(what)


def _scan(path: str, runs: int) -> dict[str, float]:
    from mcap.reader import make_reader

    def library() -> list:
        with open(path, "rb") as fh:
            return [(m.log_time, m.data) for _, _, m in make_reader(fh).iter_messages()]

    def batcher() -> pa.Table:
        return bt.read.mcap(path).select("log_time", "data").to_arrow()

    ours_ms, ours = _best(batcher, runs)
    ref_ms, ref = _best(library, runs)
    _require(ours["log_time"].cast(pa.int64()).to_pylist() == [t for t, _ in ref], "scan times")
    _require(ours["data"].to_pylist() == [d for _, d in ref], "scan payloads")
    return {"batcher": ours_ms, "mcap library": ref_ms}


def _decode(path: str, runs: int) -> dict[str, float]:
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    def library() -> list:
        with open(path, "rb") as fh:
            reader = make_reader(fh, decoder_factories=[DecoderFactory()])
            decoded = reader.iter_decoded_messages(topics=["/imu"])
            return [
                (m.angular_velocity.x, m.angular_velocity.z, m.linear_acceleration.y)
                for *_, m in decoded
            ]

    message = col("message").struct
    fields = {
        "a": message.field("angular_velocity").struct.field("x"),
        "b": message.field("angular_velocity").struct.field("z"),
        "c": message.field("linear_acceleration").struct.field("y"),
    }

    def batcher() -> pa.Table:
        return bt.read.mcap(path, topics=["/imu"], decode=True).select(**fields).to_arrow()

    ours_ms, ours = _best(batcher, runs)
    ref_ms, ref = _best(library, runs)
    _require(list(zip(*(ours[c].to_pylist() for c in "abc"), strict=True)) == ref, "decode")
    return {"batcher": ours_ms, "mcap_ros2": ref_ms}


def _sync(rows: int, runs: int) -> dict[str, float]:
    import duckdb
    import polars as pl

    rng = np.random.default_rng(1)
    # 200 robots. The camera sits on even ticks and the IMU on distinct odd ones, so no
    # frame is equally near two readings and every engine has one right answer.
    robots = 200
    each = rows // robots
    imu_t = np.cumsum(rng.integers(1, 2 * robots, (robots, each)), axis=1).ravel()
    imu = pa.table(
        {
            "robot": np.repeat(np.arange(robots), each),
            "t": imu_t * 4 + 1,
            "gyro": rng.normal(size=len(imu_t)),
        }
    )
    frames = rows // 10
    camera = pa.table(
        {"robot": rng.integers(0, robots, frames), "t": rng.integers(0, rows, frames) * 4}
    )
    ours_in, ref_in = bt.from_arrow(camera), bt.from_arrow(imu)
    left = pl.from_arrow(camera).lazy()
    right = pl.from_arrow(imu).lazy().rename({"gyro": "imu_gyro"})
    con = duckdb.connect()
    con.execute("CREATE TABLE camera AS SELECT * FROM camera")
    con.execute("CREATE TABLE imu AS SELECT * FROM imu")

    def batcher() -> pa.Table:
        out = synchronize(ours_in, {"imu": ref_in}, on="t", by="robot")
        return out.select("robot", "t", "imu_gyro").to_arrow()

    def polars() -> pa.Table:
        joined = left.sort("t").join_asof(right.sort("t"), on="t", by="robot", strategy="nearest")
        return joined.collect().to_arrow()

    def duck() -> pa.Table:
        return con.execute(
            """
            SELECT c.robot, c.t,
                   CASE WHEN a.t IS NULL OR c.t - a.t > b.t - c.t THEN b.gyro ELSE a.gyro END
                     AS imu_gyro
            FROM camera c
            ASOF LEFT JOIN imu a ON a.robot = c.robot AND a.t <= c.t
            ASOF LEFT JOIN imu b ON b.robot = c.robot AND b.t >= c.t
            """
        ).to_arrow_table()

    keys = [("robot", "ascending"), ("t", "ascending")]

    def ordered(table: pa.Table) -> list:
        return table.sort_by(keys)["imu_gyro"].to_pylist()

    times, want = {}, None
    for name, fn in (("batcher", batcher), ("polars", polars), ("duckdb", duck)):
        times[name], out = _best(fn, runs)
        got = ordered(out)
        _require(want is None or got == want, f"sync against {name}")
        want = got
    return times


def _chunk(rows: int, runs: int) -> dict[str, float]:
    import duckdb

    rng = np.random.default_rng(2)
    length = 250
    episodes = rows // length
    steps = pa.table(
        {
            "episode_index": np.repeat(np.arange(episodes), length),
            "frame_index": np.tile(np.arange(length), episodes),
            "action": rng.normal(size=episodes * length),
        }
    )
    ds = bt.from_arrow(steps)
    con = duckdb.connect()
    con.execute("CREATE TABLE steps AS SELECT * FROM steps")
    ahead = ", ".join(
        f"coalesce(lead(action, {k}) OVER w, last_value(action) OVER e)" for k in range(1, _HORIZON)
    )
    sql = f"""
        SELECT episode_index, frame_index, [action, {ahead}] AS action FROM steps
        WINDOW w AS (PARTITION BY episode_index ORDER BY frame_index),
               e AS (PARTITION BY episode_index ORDER BY frame_index
                     ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)
    """

    def numpy() -> np.ndarray:
        order = np.lexsort((steps["frame_index"].to_numpy(), steps["episode_index"].to_numpy()))
        action = steps["action"].to_numpy()[order]
        episode = steps["episode_index"].to_numpy()[order]
        last = np.searchsorted(episode, episode, side="right") - 1
        at = np.minimum(np.arange(len(action))[:, None] + np.arange(_HORIZON), last[:, None])
        return action[at]

    def batcher() -> pa.Table:
        out = action_chunks(ds, _HORIZON)
        return out.select("episode_index", "frame_index", "action").to_arrow()

    def matrix(table: pa.Table) -> np.ndarray:
        table = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
        return table["action"].combine_chunks().flatten().to_numpy().reshape(-1, _HORIZON)

    times: dict[str, float] = {}
    times["batcher"], ours = _best(batcher, runs)
    times["duckdb"], duck = _best(lambda: con.execute(sql).to_arrow_table(), runs)
    times["numpy"], want = _best(numpy, runs)
    _require(np.array_equal(matrix(ours), want), "chunk against numpy")
    _require(np.array_equal(matrix(duck), want), "chunk against duckdb")
    return times


def main() -> int:
    parser = argparse.ArgumentParser(description="Robot log to training data")
    parser.add_argument("--messages", type=int, default=200_000, help="IMU messages in the log")
    parser.add_argument("--rows", type=int, default=5_000_000, help="rows for sync and chunk")
    parser.add_argument("--runs", type=int, default=3, help="best-of-N timed repeats")
    parser.add_argument("--json", type=Path, help="also write the times here")
    args = parser.parse_args()
    require_release_build()
    print(machine_fingerprint())
    require_quiet_box()

    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "drive.mcap"
        _write_log(log, args.messages)
        print(f"log: {args.messages:,} IMU messages, {log.stat().st_size / 2**20:,.0f} MiB")
        steps = {
            "scan": lambda: _scan(str(log), args.runs),
            "decode": lambda: _decode(str(log), args.runs),
            "sync": lambda: _sync(args.rows, args.runs),
            "chunk": lambda: _chunk(args.rows, args.runs),
        }
        results: dict[str, dict[str, float]] = {}
        for name, step in steps.items():
            try:
                results[name] = step()
            except Mismatch as exc:
                print(f"MISMATCH: {exc}")
                return 1
            ours = results[name]["batcher"]
            for engine, ms in results[name].items():
                print(f"  {name:<8} {engine:<14} {ms:>10.1f} ms   batcher/{engine} {ours / ms:.3f}")
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
