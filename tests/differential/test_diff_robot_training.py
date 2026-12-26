"""What a policy trains on: decoded frames, scaled vectors, returns, and evaluation scores.

Each is held to an implementation written the obvious slow way. The videos carry their own
answer: every frame is a flat grey whose level is its number, so a frame taken from the wrong
moment is a wrong number rather than a picture that looks plausible.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import batcher as bt
from batcher import FormatError, PlanError, col
from batcher.ml.preprocessors import VectorScaler, load, save
from batcher.plan.functions.collection import struct
from batcher.robotics import (
    advantages,
    decode_frames,
    delta_windows,
    discounted_returns,
    success_rate,
)

pytestmark = pytest.mark.differential

FPS = 10


def _video(path, frames: int, *, step: int, start: int = 0) -> str:
    """`frames` flat grey frames, number ``i`` at level ``start + step * i``."""
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        codec.bit_rate, codec.gop_size = 4_000_000, 12
        for i in range(frames):
            level = np.full((48, 64, 3), start + step * i, dtype=np.uint8)
            for packet in stream.encode(av.VideoFrame.from_ndarray(level, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return str(path)


def _camera(rows: list[tuple[str | None, float]]) -> bt.Dataset:
    ds = bt.from_pydict(
        {"i": list(range(len(rows))), "p": [r[0] for r in rows], "t": [float(r[1]) for r in rows]}
    )
    cam = struct(path=col("p"), timestamp=col("t"))
    return ds.select("i", cam=bt.when(col("p").is_not_null()).then(cam).otherwise(None))


def _pixels(ds: bt.Dataset, name: str = "cam") -> tuple[np.ndarray, np.ndarray]:
    """The column as an array and its validity, in `i` order."""
    table = ds.sort("i").collect()
    column = table.column(name).combine_chunks()
    flat = np.asarray(column.drop_null().storage.flatten())
    valid = np.asarray(column.is_valid())
    return flat.reshape(-1, *column.type.shape), valid


def test_each_step_gets_the_frame_at_its_own_moment(tmp_path):
    # Within a file a neighbouring frame is 8 levels away, and across the files 4, both well
    # past what a lossy codec moves a flat grey by.
    a = _video(tmp_path / "a.mp4", 30, step=8)
    b = _video(tmp_path / "b.mp4", 30, step=8, start=4)
    rng = np.random.default_rng(0)
    # Shuffled, repeated, and from two files, past one batch and one segment.
    picks = [
        (int(f), int(n))
        for f, n in zip(rng.integers(0, 2, 150), rng.integers(0, 30, 150), strict=True)
    ]
    steps = _camera([((a, b)[f], n / FPS) for f, n in picks])
    got, valid = _pixels(decode_frames(steps, "cam", size=(24, 32)))
    assert valid.all() and got.shape == (150, 24, 32, 3)
    want = np.array([8 * n + 4 * f for f, n in picks])
    assert np.abs(got.mean(axis=(1, 2, 3)) - want).max() < 4


def test_a_window_of_moments_becomes_one_tensor(tmp_path):
    path = _video(tmp_path / "a.mp4", 20, step=10)
    steps = _camera([(path, n / FPS) for n in range(20)]).with_columns(e=bt.lit(0))
    windows = delta_windows(steps, {"cam": [-0.2, 0.0]}, fps=FPS, by="e", order_by="i")
    out = decode_frames(windows, "cam", size=(16, 16), window=2)
    # The type is declared before anything decodes, so it has to be right without the data.
    assert out.schema.field("cam").type == out.collect().schema.field("cam").type
    got, _ = _pixels(out)
    assert got.shape == (20, 2, 16, 16, 3)
    want = np.array([[10 * max(n - 2, 0), 10 * n] for n in range(20)])
    assert np.abs(got.mean(axis=(2, 3, 4)) - want).max() < 4
    with pytest.raises(PlanError, match="pass window="):
        decode_frames(windows, "cam", size=(16, 16))
    with pytest.raises(Exception, match="rows hold"):
        decode_frames(windows, "cam", size=(16, 16), window=3).collect()
    # Without padding the first two steps have a hole in their history, so they have no tensor.
    gaps = delta_windows(steps, {"cam": [-2, 0]}, by="e", order_by="i", pad="null")
    _, valid = _pixels(decode_frames(gaps, "cam", size=(16, 16), window=2))
    assert valid.tolist() == [False] * 2 + [True] * 18


def test_a_null_camera_stays_null_and_other_columns_are_untouched(tmp_path):
    path = _video(tmp_path / "a.mp4", 5, step=20)
    out = decode_frames(_camera([(path, 0.2), (None, 0.0), (path, 0.4)]), "cam", size=(8, 8))
    got, valid = _pixels(out)
    assert valid.tolist() == [True, False, True]
    assert np.abs(got.mean(axis=(1, 2, 3)) - [40, 80]).max() < 4
    assert out.sort("i").to_pydict()["i"] == [0, 1, 2]
    nothing = decode_frames(_camera([(path, 0.0)]).filter(col("i") > 5), "cam", size=(8, 8))
    assert nothing.count() == 0


def test_a_moment_the_video_does_not_have_is_an_error(tmp_path):
    path = _video(tmp_path / "a.mp4", 5, step=20)
    with pytest.raises(FormatError, match="s away"):
        decode_frames(_camera([(path, 3.0)]), "cam", size=(8, 8)).collect()
    near = decode_frames(_camera([(path, 0.13)]), "cam", size=(8, 8))
    assert abs(_pixels(near)[0].mean() - 20) < 4
    with pytest.raises(FormatError, match="s away"):
        decode_frames(_camera([(path, 0.13)]), "cam", size=(8, 8), tolerance=0.01).collect()
    with pytest.raises(PlanError, match="not a camera"):
        decode_frames(_camera([(path, 0.0)]), "i", size=(8, 8))


@pytest.mark.parametrize("kind", ["list", "fixed"])
@pytest.mark.parametrize("method", ["standard", "quantile", "min_max"])
def test_vector_scaling_matches_numpy_and_reverses(kind, method, tmp_path):
    import pyarrow as pa

    rng = np.random.default_rng(1)
    x = rng.normal(size=(500, 7)) * [1, 10, 0.01, 1e4, 1, 1, 0] + [0, 5, 0, -1e6, 1, 2, 3]
    vector = pa.list_(pa.float64(), 7) if kind == "fixed" else pa.list_(pa.float64())
    ds = bt.from_arrow(pa.table({"i": np.arange(500), "x": pa.array(x.tolist(), vector)}))
    if method == "standard":
        center, scale = x.mean(0), x.std(0)
    else:
        q = (0.01, 0.99) if method == "quantile" else (0, 1)
        low, high = np.quantile(x, q[0], axis=0), np.quantile(x, q[1], axis=0)
        center, scale = (high + low) / 2, (high - low) / 2
    scale = np.where(np.ptp(x, axis=0) == 0, 1.0, scale)

    pre = VectorScaler("x", method=method).fit(ds)
    save(pre, str(tmp_path / "scaler.json"))
    pre = load(str(tmp_path / "scaler.json"))
    scaled = pre.transform(ds)
    got = np.array(scaled.sort("i").to_pydict()["x"])
    np.testing.assert_allclose(got, (x - center) / scale, rtol=1e-6, atol=1e-6)
    back = np.array(pre.inverse_transform(scaled).sort("i").to_pydict()["x"])
    np.testing.assert_allclose(back, x, rtol=1e-9, atol=1e-9)


def test_vectors_of_different_lengths_are_refused():
    with pytest.raises(PlanError, match="one length"):
        VectorScaler("x").fit(bt.from_pydict({"x": [[1.0], [1.0, 2.0]]}))
    with pytest.raises(PlanError, match="vector column"):
        VectorScaler("x").fit(bt.from_pydict({"x": [1.0]}))


def _rollouts(seed: int = 0, long: int = 5000) -> dict[str, list]:
    """Episodes of uneven length, one of them long, with rows shuffled."""
    rng = np.random.default_rng(seed)
    lengths = [1, 2, long, *rng.integers(1, 60, 40)]
    rows = [(e, i, *rng.normal(size=3)) for e, n in enumerate(lengths) for i in range(n)]
    rng.shuffle(rows)
    e, i, r, v, b = zip(*rows, strict=True)
    return {
        "episode_index": [int(x) for x in e],
        "frame_index": [int(x) for x in i],
        "reward": [float(x) for x in r],
        "value": [float(x) for x in v],
        "after": [float(x) for x in b],
    }


def _by_step(data: dict[str, list], out: bt.Dataset, name: str) -> dict[tuple[int, int], float]:
    d = out.to_pydict()
    assert len(d[name]) == len(data["reward"])
    return dict(zip(zip(d["episode_index"], d["frame_index"], strict=True), d[name], strict=True))


@pytest.mark.parametrize("bootstrap", [None, "after"])
@pytest.mark.parametrize(
    ("gamma", "lam"), [(0.99, 0.95), (0.5, 0.0), (1.0, 1.0), (0.999, 1.0), (0.0, 0.5)]
)
def test_returns_and_advantages_match_the_backward_loop(gamma, lam, bootstrap):
    data = _rollouts()
    rows = sorted(zip(*data.values(), strict=True), reverse=True)
    returns, gae, last = {}, {}, None
    for e, i, r, v, b in rows:
        if e != last:
            total, adv, following, last = 0.0, 0.0, b if bootstrap else 0.0, e
        total = r + gamma * total
        adv = r + gamma * following - v + gamma * lam * adv
        returns[e, i], gae[e, i], following = total, adv, v
    ds = bt.from_pydict(data)
    got = _by_step(data, discounted_returns(ds, gamma=gamma), "return")
    assert all(math.isclose(got[k], returns[k], rel_tol=1e-9, abs_tol=1e-9) for k in returns)
    out = advantages(ds, gamma=gamma, lam=lam, bootstrap=bootstrap)
    got = _by_step(data, out, "advantage")
    assert all(math.isclose(got[k], gae[k], rel_tol=1e-9, abs_tol=1e-9) for k in gae)


def test_success_rate_matches_scipy_wilson_per_group():
    binomtest = pytest.importorskip("scipy.stats").binomtest
    counts = {"a": (45, 50), "b": (0, 10), "c": (7, 7), "d": (1, 3)}
    rows = [(k, i < won) for k, (won, n) in counts.items() for i in range(n)]
    rows += [("a", None), ("e", None)]
    ds = bt.from_pydict({"policy": [r[0] for r in rows], "success": [r[1] for r in rows]})
    for level in (0.95, 0.8):
        out = success_rate(ds, by="policy", confidence=level).sort("policy").to_pydict()
        assert out["policy"] == ["a", "b", "c", "d", "e"]
        for i, (won, n) in enumerate(counts.values()):
            want = binomtest(won, n).proportion_ci(level, method="wilson")
            assert (out["successes"][i], out["episodes"][i]) == (won, n)
            assert out["low"][i] == pytest.approx(want.low, abs=1e-12)
            assert out["high"][i] == pytest.approx(want.high, abs=1e-12)
        # No episode was scored, so there is no rate and no interval to give.
        assert [out[c][4] for c in ("episodes", "success_rate", "low", "high")] == [
            0,
            None,
            None,
            None,
        ]


def test_an_offset_between_two_rows_is_refused():
    ds = bt.from_pydict({"episode_index": [0], "frame_index": [0], "a": [1]})
    with pytest.raises(PlanError, match="whole number of rows"):
        delta_windows(ds, {"a": [0.05]}, fps=10)
    with pytest.raises(PlanError, match="whole number of rows"):
        delta_windows(ds, {"a": [0.5]})


def test_decoded_frames_reach_the_torch_loader(tmp_path):
    torch = pytest.importorskip("torch")
    path = _video(tmp_path / "a.mp4", 8, step=20)
    steps = _camera([(path, n / FPS) for n in range(8)]).with_columns(e=bt.lit(0))
    windows = delta_windows(steps, {"cam": [-1, 0]}, by="e", order_by="i")
    for ds, shape in (
        (decode_frames(steps, "cam", size=(16, 16)), (8, 16, 16, 3)),
        (decode_frames(windows, "cam", size=(16, 16), window=2), (8, 2, 16, 16, 3)),
    ):
        batch = next(iter(ds.sort("i").ml.iter_torch_batches(batch_size=8, device="cpu")))
        assert batch["cam"].dtype == torch.uint8
        assert tuple(batch["cam"].shape) == shape


@pytest.mark.parametrize(
    ("name", "encoder"),
    [("a.mp4", "libx265"), ("a.ts", "libx264"), ("a.ts", "mpeg4"), ("a.mkv", "mpeg4")],
)
def test_a_seek_that_lands_late_is_retried_from_further_back(tmp_path, name, encoder):
    """HEVC can land on the keyframe after, and MPEG-TS past its start or between keyframes."""
    av = pytest.importorskip("av")
    if encoder not in av.codecs_available:
        pytest.skip(f"this PyAV has no {encoder}")
    path = str(tmp_path / name)
    numbers = np.arange(120)
    with av.open(path, "w") as out:
        stream = out.add_stream(encoder, rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 64, "yuv420p", 30
        for i in numbers:
            # The frame's number in binary, as eight black or white bars.
            bars = np.repeat((i >> np.arange(8)) & 1, 8).astype(np.uint8) * 255
            image = np.broadcast_to(bars[None, :, None], (64, 64, 3)).copy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    # One step at a time, so no earlier one has already carried the decoder past the seek. The
    # tolerance is wide enough that a wrong frame would be returned rather than refused.
    steps = _camera([(path, n / FPS) for n in numbers])
    got, _ = _pixels(decode_frames(steps, "cam", size=(64, 64), batch_size=1, tolerance=5.0))
    read = ((got[:, 32, 4::8, 0] > 127) << np.arange(8)).sum(axis=1)
    assert read.tolist() == numbers.tolist()


@pytest.mark.parametrize("method", ["standard", "quantile", "min_max"])
@pytest.mark.parametrize("value", [0.1, 1e6 + 0.1, 0.0])
def test_a_dimension_that_never_changes_is_not_blown_up(method, value):
    pre = VectorScaler("x", method=method).fit(bt.from_pydict({"x": [[value]] * 30_000}))
    assert (pre.center_["x"], pre.scale_["x"]) == ([value], [1.0])


def test_a_vector_of_another_length_than_was_fitted_is_null():
    pre = VectorScaler("x", method="min_max").fit(bt.from_pydict({"x": [[0.0, 0.0], [2.0, 2.0]]}))
    out = pre.transform(bt.from_pydict({"x": [[1.0, 2.0, 99.0], [1.0], [1.0, 2.0]]}))
    assert out.to_pydict() == {"x": [None, None, [0.0, 1.0]]}


def test_a_null_reward_is_zero_and_a_null_value_is_not_hidden():
    rows = {"episode_index": [0] * 4 + [1], "frame_index": [0, 1, 2, 3, 0]}
    rows |= {"reward": [1.0, 1.0, None, 1.0, 1.0], "value": [0.0] * 5}
    kwargs = {"gamma": 0.5, "lam": 1.0}
    out = advantages(bt.from_pydict(rows), **kwargs).sort("episode_index", "frame_index")
    assert out.to_pydict()["advantage"] == pytest.approx([1.625, 1.25, 0.5, 1.0, 1.0])
    rows["value"] = [0.0, 0.0, None, 0.0, 0.0]
    out = advantages(bt.from_pydict(rows), **kwargs).sort("episode_index", "frame_index")
    assert out.to_pydict()["advantage"] == [None, None, None, 1.0, 1.0]


def test_a_container_that_does_not_time_every_frame_is_refused(tmp_path):
    path = _video(tmp_path / "a.mpg", 5, step=20)
    with pytest.raises(FormatError, match="program stream"):
        decode_frames(_camera([(path, 0.1)]), "cam", size=(8, 8)).collect()


@pytest.mark.parametrize(("suffix", "encoder"), [("ts", "mpeg4"), ("mkv", "msmpeg4")])
def test_a_recording_that_began_between_keyframes_never_shows_garbage(tmp_path, suffix, encoder):
    av = pytest.importorskip("av")
    whole, cut = str(tmp_path / f"whole.{suffix}"), str(tmp_path / f"cut.{suffix}")
    with av.open(whole, "w") as out:
        stream = out.add_stream(encoder, rate=FPS)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 64, "yuv420p", 12
        for i in range(60):
            bars = np.repeat((i >> np.arange(8)) & 1, 8).astype(np.uint8) * 255
            image = np.broadcast_to(bars[None, :, None], (64, 64, 3)).copy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    # Drop the first 15 pictures, which leaves the file opening part-way through a group.
    with av.open(whole) as source, av.open(cut, "w") as out:
        copied = out.add_stream_from_template(source.streams.video[0])
        for i, packet in enumerate(p for p in source.demux(video=0) if p.dts is not None):
            if i >= 15:
                packet.stream = copied
                out.mux(packet)
    shown = 0
    for n in range(45):
        try:
            got, _ = _pixels(decode_frames(_camera([(cut, n / FPS)]), "cam", size=(64, 64)))
        except Exception as exc:
            assert "s away" in str(exc)
            continue
        read = int(((got[0, 32, 4::8, 0] > 127) << np.arange(8)).sum())
        assert read == n + 15
        shown += 1
    assert shown >= 30


@pytest.mark.parametrize("suffix", ["mkv", "mp4"])
def test_far_apart_steps_seek_and_still_get_their_own_frame(tmp_path, monkeypatch, suffix):
    av = pytest.importorskip("av")
    from batcher.robotics import frames

    path, rate = str(tmp_path / f"clip.{suffix}"), 30
    with av.open(path, "w") as out:
        stream = out.add_stream("libx264", rate=rate)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt, codec.gop_size = 64, 64, "yuv420p", 5
        for i in range(200):
            bars = np.repeat((i >> np.arange(8)) & 1, 8).astype(np.uint8) * 255
            image = np.broadcast_to(bars[None, :, None], (64, 64, 3)).copy()
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    starts, real = [], frames._frames_from

    def counted(container, stream, moment, opened):
        starts.append(moment)
        return real(container, stream, moment, opened)

    monkeypatch.setattr(frames, "_frames_from", counted)
    steps = list(range(3, 200, 17))
    got, _ = _pixels(
        decode_frames(_camera([(path, n / rate) for n in steps]), "cam", size=(64, 64))
    )
    read = ((got[:, 32, 4::8, 0] > 127) << np.arange(8)).sum(axis=1)
    assert read.tolist() == steps
    # Every step is more than a seek's worth of frames past the one before.
    assert len(starts) == len(steps)
