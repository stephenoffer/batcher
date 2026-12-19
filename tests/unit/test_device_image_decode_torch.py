"""The device half of a GPU stage's image decode, run on torchvision's CPU decoder.

`ml.decode.device_stage.BatchDecoder` decodes with nvJPEG on a GPU worker. The code around the
decoder -- picking the JPEG rows, chunking, resizing by size, normalizing, handing back rows the
decoder cannot read, and presenting the result in the model's batch format -- is the same on
any device torchvision decodes on, so it is held here on ``"cpu"``. What this cannot see is
nvJPEG itself; that is the recorded GPU run in `benchmarks/BENCHMARK_RESULTS.md`.
"""

from __future__ import annotations

import io
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from batcher import col  # noqa: E402
from batcher.ml.decode import (  # noqa: E402
    accelerated,
    device_stage,
    placement,
)
from batcher.ml.decode.accelerated import DecodeBackend  # noqa: E402
from batcher.ml.decode.device_stage import BatchDecoder, ImageColumn  # noqa: E402
from batcher.ml.decode.placement import DecodeSplit  # noqa: E402

pytestmark = pytest.mark.unit

_CPU = DecodeBackend(name="torchvision", device="cpu", batched=True)


def _all_on_device(columns: tuple[ImageColumn, ...]) -> BatchDecoder:
    """A decoder that sends every JPEG to the device, so a test sees the device path alone."""
    return BatchDecoder(columns, _CPU, DecodeSplit(1.0))


def _jpeg(seed: int, size: tuple[int, int], quality: int = 90) -> bytes:
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]] / max(size)
    pixels = np.stack(
        [128 + 120 * np.sin(6 * xx + seed), 128 + 120 * np.cos(5 * yy), 90 + 80 * xx], -1
    )
    pixels = np.clip(pixels + rng.normal(0, 3, pixels.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _png(value: int) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    pixels = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3) + value
    Image.fromarray(pixels).save(buf, "PNG")
    return buf.getvalue()


#: JPEGs that shrink, stay and grow, a PNG the device decoder cannot read, a null, and junk.
_ROWS = [
    _jpeg(1, (500, 375)),
    _jpeg(2, (16, 16)),
    None,
    _png(3),
    b"not an image",
    _jpeg(3, (10, 8)),
    _jpeg(4, (500, 375)),
]


def _column(expr) -> ImageColumn:
    """The stage's view of a decode of the ``bytes`` column, decoded in place."""
    import dataclasses

    return ImageColumn("bytes", dataclasses.replace(expr, input=col("bytes")))


def _batch(rows=_ROWS) -> pa.RecordBatch:
    ids = pa.array(range(len(rows)), pa.int64())
    return pa.RecordBatch.from_arrays([ids, pa.array(rows, pa.binary())], names=["id", "bytes"])


def _engine(rows, expr) -> pa.Array:
    import dataclasses

    return device_stage._engine_decode(
        pa.array(rows, pa.binary()), dataclasses.replace(expr, input=col("b"))
    )


def _values(tensors: pa.Array) -> np.ndarray:
    return device_stage._host_values(tensors).reshape(len(tensors), -1).astype(np.float64)


@pytest.fixture(autouse=True)
def no_silent_host_fallback(monkeypatch):
    """Make a device-path failure fail the test instead of quietly answering on the host."""

    def refuse(_subsystem, step, exc):
        raise AssertionError(f"the device path fell back to the host: {step}") from exc

    monkeypatch.setattr(device_stage, "note_suppressed", refuse)


def test_jpeg_rows_are_found_by_their_marker():
    column = pa.array([_ROWS[0], None, _png(1), b"\xff\xd8", b"x", _ROWS[1]], pa.binary())
    assert accelerated.jpeg_rows(column).tolist() == [0, 5]
    assert accelerated.jpeg_rows(column.slice(1)).tolist() == [4]


def test_device_pixels_are_the_engine_decode_to_within_decoder_noise():
    expr = col("bytes").image.to_tensor(224, 224)
    got = _all_on_device((_column(expr),)).present(_batch(), "pyarrow").column("bytes")
    want = _engine(_ROWS, col("b").image.to_tensor(224, 224))
    assert got.type == want.type
    assert got.is_valid().to_pylist() == want.is_valid().to_pylist()
    diff = np.abs(_values(got) - _values(want))
    jpegs = [0, 1, 5, 6]
    assert diff[jpegs].mean(axis=1).max() <= 1.0, "a JPEG differs by more than decoder noise"
    assert diff[jpegs].max() <= 12
    assert diff[[2, 3, 4]].max() == 0, "a row the device cannot decode is the engine's"


def test_normalization_is_the_engine_arithmetic_bit_for_bit():
    # PNG rows reach the device as the engine's own pixels, so any difference left in the
    # floats is the normalization's alone, and there must be none.
    rows = [_png(5), None, _png(90)]
    expr = col("bytes").image.to_tensor_f32(
        12, 10, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], channels_first=True
    )
    got = BatchDecoder((_column(expr),), _CPU).present(_batch(rows), "pyarrow").column("bytes")
    want = _engine(rows, expr)
    assert got.type == want.type
    assert got.equals(want)


def test_chunked_decodes_give_the_unchunked_result_decoding_each_row_once(monkeypatch):
    import torchvision.io

    expr = col("bytes").image.to_tensor(32, 24)
    whole = _all_on_device((_column(expr),)).present(_batch(), "pyarrow")
    calls: list[int] = []
    decode = torchvision.io.decode_jpeg

    def counted(payloads, **kwargs):
        calls.append(len(payloads))
        return decode(payloads, **kwargs)

    monkeypatch.setattr(torchvision.io, "decode_jpeg", counted)
    monkeypatch.setattr(accelerated, "_DECODE_CHUNK_BYTES", 1)
    chunked = _all_on_device((_column(expr),)).present(_batch(), "pyarrow")
    assert chunked.equals(whole)
    assert calls == [1, 1, 1, 1], "one call per JPEG row at a one-byte budget, none repeated"


def test_the_torch_format_gets_the_decoded_tensor_in_column_order():
    rows = [_ROWS[0], _ROWS[1], _ROWS[5]]
    expr = col("bytes").image.to_tensor_f32(32, 24, channels_first=True)
    batch = BatchDecoder((_column(expr),), _CPU).present(_batch(rows), "torch")
    assert list(batch) == ["id", "bytes"]
    assert isinstance(batch["bytes"], torch.Tensor)
    assert batch["bytes"].shape == (3, 3, 24, 32)
    assert batch["bytes"].dtype == torch.float32


def test_a_null_row_reaches_the_torch_format_through_the_host_layout():
    expr = col("bytes").image.to_tensor(16, 16)
    want = BatchDecoder((_column(expr),), _CPU).present(_batch(), "pyarrow")
    from batcher.interop.formats import to_format

    got = BatchDecoder((_column(expr),), _CPU).present(_batch(), "torch")
    # Exact, with NaN equal only to NaN in the same place: a null row reaches torch as NaN
    # (QA01), and `torch.equal` holds NaN unequal to itself.
    assert torch.allclose(got["bytes"], to_format(want, "torch")["bytes"], 0, 0, equal_nan=True)


def test_a_jpeg_the_decoder_rejects_sends_the_column_to_the_engine(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(device_stage, "note_suppressed", lambda _s, step, _e: seen.append(step))
    truncated = _ROWS[0][: len(_ROWS[0]) // 3]
    rows = [_ROWS[1], truncated]
    expr = col("bytes").image.to_tensor(16, 16)
    got = _all_on_device((_column(expr),)).present(_batch(rows), "pyarrow").column("bytes")
    assert seen == ["decode images on the device"]
    assert got.equals(_engine(rows, expr))


def test_each_batch_reports_where_its_images_were_decoded():
    from batcher._internal import events

    seen: list[dict] = []
    stop = events.subscribe(lambda e: seen.append(dict(e.fields)) if e.kind == events.GPU else None)
    try:
        expr = col("bytes").image.to_tensor(16, 16)
        _all_on_device((_column(expr),)).present(_batch(), "pyarrow")
        BatchDecoder((_column(expr),), DecodeBackend()).present(_batch(), "pyarrow")
    finally:
        stop()
    paths = [(f["rows"], f["rows_on_device"], f["decoder"]) for f in seen]
    assert paths == [(len(_ROWS), 4, "torchvision"), (len(_ROWS), 0, "engine")]
    assert not any(events.is_gpu_sample(f) for f in seen), "a placement report is not a sample"


def test_a_split_batch_is_the_all_device_batch_with_host_rows_from_the_engine():
    expr = col("bytes").image.to_tensor(24, 24)
    columns = (_column(expr),)
    halves = BatchDecoder(columns, _CPU, DecodeSplit(0.5)).present(_batch(), "pyarrow")
    device = _all_on_device(columns).present(_batch(), "pyarrow")
    engine = _engine(_ROWS, col("b").image.to_tensor(24, 24))
    split, dev, eng = (
        _values(halves.column("bytes")),
        _values(device.column("bytes")),
        _values(engine),
    )
    jpegs = accelerated.jpeg_rows(pa.array(_ROWS, pa.binary())).tolist()
    first, rest = jpegs[:2], [r for r in range(len(_ROWS)) if r not in jpegs[:2]]
    assert (split[first] == dev[first]).all(), "the device's share is the device's pixels"
    assert (split[rest] == eng[rest]).all(), "every other row is the engine's"
    assert halves.column("bytes").is_valid().equals(engine.is_valid())


def _feed(split: DecodeSplit, rows_per_s, batches: int = 1_200) -> list[float]:
    """Feed `split` completions at `rows_per_s[share]`; return the share of every batch.

    The clock carries on from the split's previous feed, as `time.perf_counter` would.
    """
    now, shares = getattr(split, "_test_clock", 0.0), []
    for _ in range(batches):
        now += 100 / rows_per_s[split.share]
        shares.append(split.share)
        split.observe_batch(100, now=now)
    split._test_clock = now
    return shares


class TestAutoChoosesTheFasterStrategy:
    _run = staticmethod(_feed)

    def test_a_faster_device_is_chosen(self):
        shares = self._run(DecodeSplit(), {0.0: 1_000.0, 1.0: 1_500.0})
        assert sum(s == 1.0 for s in shares[-600:]) / 600 >= 0.9

    def test_a_faster_host_is_chosen(self):
        shares = self._run(DecodeSplit(), {0.0: 1_500.0, 1.0: 1_000.0})
        assert sum(s == 0.0 for s in shares[-600:]) / 600 >= 0.9

    def test_the_slower_strategy_is_still_remeasured(self):
        shares = self._run(DecodeSplit(), {0.0: 1_500.0, 1.0: 1_000.0})
        late = shares[200:]
        assert sum(s == 1.0 for s in late) > 0, "the other strategy was never re-measured"

    def test_a_change_in_the_workload_is_followed(self):
        """Within the bandit's evidence horizon, ~40 observations (`_ARM_DISCOUNT`)."""
        split = DecodeSplit()
        shares = self._run(split, {0.0: 1_500.0, 1.0: 1_000.0})
        assert sum(s == 0.0 for s in shares[-400:]) / 400 >= 0.85
        shares = self._run(split, {0.0: 500.0, 1.0: 1_000.0}, batches=2_400)
        assert sum(s == 1.0 for s in shares[-800:]) / 800 >= 0.85

    def test_completions_just_after_a_switch_are_not_counted(self):
        split = DecodeSplit()
        for k in range(DecodeSplit._SETTLE):
            split.observe_batch(100, now=float(k))
        assert split._times == [], "warm-up completions opened a window"
        _feed(split, {0.0: 1_000.0}, DecodeSplit._WINDOW + 1)
        assert split.share == 1.0, "the unmeasured device was not tried next"
        _feed(split, {1.0: 1_000.0}, DecodeSplit._SETTLE)
        assert split._times == [], "completions decoded the old way opened the new window"


def test_the_stage_decodes_ahead_of_one_forward_at_a_time():
    """Decodes overlap across the stage's in-flight calls; forwards never do."""
    import threading
    import time

    active = {"forward": 0, "peak_forward": 0}
    lock = threading.Lock()

    class Model:
        def __call__(self, batch):
            with lock:
                active["forward"] += 1
                active["peak_forward"] = max(active["peak_forward"], active["forward"])
            time.sleep(0.02)
            with lock:
                active["forward"] -= 1
            return batch

    expr = col("bytes").image.to_tensor(16, 16)
    cls = device_stage._make_stage(Model, (_column(expr),), "pyarrow")
    assert cls.batcher_pipeline_depth > 1
    stage = cls()
    stage._decoder = BatchDecoder((_column(expr),), _CPU, DecodeSplit())
    counted: list[int] = []
    observe = stage._decoder.observe_batch
    stage._decoder.observe_batch = lambda rows: (counted.append(rows), observe(rows))
    threads = [threading.Thread(target=stage, args=(_batch(),)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert active["peak_forward"] == 1
    assert counted == [len(_ROWS)] * 4, "each completed batch was reported to the split"


def _grey_jpeg(width: int = 64, height: int = 48) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    ramp = np.tile(np.arange(width, dtype=np.uint8) * 3, (height, 1))
    Image.fromarray(ramp, "L").save(buf, "JPEG")
    return buf.getvalue()


@pytest.fixture
def stand_in_nvimgcodec(monkeypatch):
    """An `nvidia.nvimgcodec` that decodes with PIL on the host, so its glue runs anywhere.

    Grey JPEGs come back with no channel axis and a row PIL cannot read comes back `None`,
    the two shapes of answer the real decoder gives that the glue has to handle.
    """
    import sys
    import types

    from PIL import Image

    seen: list = []

    class DecodeParams:
        def __init__(self, color_spec=None, apply_exif_orientation=True):
            self.color_spec, self.apply_exif_orientation = color_spec, apply_exif_orientation

    class Decoder:
        def __init__(self, device_id=0):
            self.device_id = device_id

        def decode(self, payloads, params=None):
            seen.append(params)
            out = []
            for payload in payloads:
                try:
                    image = Image.open(io.BytesIO(bytes(payload)))
                    image.load()
                except Exception:
                    out.append(None)
                    continue
                grey = image.mode == "L"
                out.append(np.asarray(image) if grey else np.asarray(image.convert("RGB")))
            return out

    module = types.ModuleType("nvidia.nvimgcodec")
    module.ColorSpec = type("ColorSpec", (), {"SRGB": "srgb"})
    module.DecodeParams, module.Decoder = DecodeParams, Decoder
    package = types.ModuleType("nvidia")
    package.nvimgcodec = module
    monkeypatch.setitem(sys.modules, "nvidia", package)
    monkeypatch.setitem(sys.modules, "nvidia.nvimgcodec", module)
    accelerated._nvimgcodec_session.cache_clear()
    yield seen
    accelerated._nvimgcodec_session.cache_clear()


def test_the_nvimgcodec_path_hands_unreadable_rows_to_the_engine(stand_in_nvimgcodec):
    truncated = _ROWS[0][: len(_ROWS[0]) // 3]
    # The 16x16 grey and colour JPEGs resize in one call, which only works once grey is RGB.
    rows = [_ROWS[0], _grey_jpeg(), truncated, None, _png(9), _ROWS[1], _grey_jpeg(16, 16)]
    expr = col("bytes").image.to_tensor(224, 224)
    backend = DecodeBackend(name="nvimgcodec", device="cpu", batched=True)
    got = BatchDecoder((_column(expr),), backend, DecodeSplit(1.0)).present(_batch(rows), "pyarrow")
    got = got.column("bytes")
    want = _engine(rows, col("b").image.to_tensor(224, 224))
    params = stand_in_nvimgcodec[0]
    assert (params.color_spec, params.apply_exif_orientation) == ("srgb", False)
    assert got.type == want.type
    assert got.is_valid().to_pylist() == want.is_valid().to_pylist()
    diff = np.abs(_values(got) - _values(want))
    assert diff[[0, 1, 5, 6]].mean(axis=1).max() <= 1.0, "decoded rows match within noise"
    assert diff[[2, 3, 4]].max() == 0, "every row the device did not read is the engine's"


def test_a_gpu_request_pins_every_jpeg_to_the_device_and_auto_chooses():
    gpu = DecodeSplit.for_device("gpu")
    assert (gpu.share, gpu.adaptive) == (1.0, False)
    for k in range(40):
        gpu.observe_batch(100, now=float(k))
    assert gpu.share == 1.0, "an explicit request is not searched away"
    auto = DecodeSplit.for_device("auto")
    assert (auto.share, auto.adaptive) == (0.0, True)


def test_a_host_share_never_touches_the_device_decoder(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the device path ran on a host share")

    monkeypatch.setattr(device_stage.BatchDecoder, "_decode_on_device", refuse)
    expr = col("bytes").image.to_tensor(32, 24)
    got = BatchDecoder((_column(expr),), _CPU, DecodeSplit(0.0)).present(_batch(), "pyarrow")
    assert got.column("bytes").equals(_engine(_ROWS, col("b").image.to_tensor(32, 24)))


def test_every_placement_hands_the_model_the_stage_device(monkeypatch):
    """``"auto"`` changes where a column decodes, never what a ``torch`` model is handed."""
    import dataclasses

    moved: list[object] = []
    to = torch.Tensor.to

    def spy(self, *args, **kwargs):
        moved.append(args[0] if args else kwargs.get("device"))
        return to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", spy)
    expr = col("bytes").image.to_tensor(32, 24, device="auto")
    column = ImageColumn("bytes", dataclasses.replace(expr, input=col("bytes")))
    on_host = BatchDecoder((column,), _CPU, DecodeSplit(0.0)).present(_batch(), "torch")
    assert moved == ["cpu"], "the host-decoded column did not go to the stage's device"
    engine = _engine(_ROWS, col("b").image.to_tensor(32, 24))
    got = on_host["bytes"].numpy()
    want = _values(engine).reshape(got.shape)
    # The engine's storage zero-fills a null row, and the model is handed NaN there (QA01),
    # so the decoded rows are compared exactly and the null ones must be NaN throughout.
    null = engine.is_null().to_numpy(zero_copy_only=False)
    assert null.any(), "the fixture lost its null rows, so the NaN check tests nothing"
    assert np.isnan(got[null]).all()
    assert np.array_equal(got[~null], want[~null])
    on_device = BatchDecoder((column,), _CPU, DecodeSplit(1.0)).present(_batch(), "torch")
    assert on_device["bytes"].shape == on_host["bytes"].shape


class TestAutoRemembersAcrossQueries:
    """A query too short to measure both strategies still converges over a few of them."""

    _RATES: ClassVar[dict[float, float]] = {0.0: 1_000.0, 1.0: 1_500.0}  # the device is faster
    _ONE_WINDOW = DecodeSplit._SETTLE + DecodeSplit._WINDOW + 1

    @pytest.fixture
    def store(self, monkeypatch):
        saved: dict[str, dict] = {}
        monkeypatch.setattr(placement, "_recall", lambda key: dict(saved.get(key, {})))

        def record(key: str, window: str) -> dict:
            saved[key] = placement._fold_window(saved.get(key, {}), window)
            return saved[key]

        monkeypatch.setattr(placement, "_record", record)
        return saved

    @staticmethod
    def _observed(**seconds_a_row: tuple[float, int]) -> dict:
        """Bandit statistics holding `n` identical observations of each named placement."""
        from batcher.kyber.learned_tuning.bandit import fold_observation

        stats: dict = {}
        for arm, (latency, n) in seconds_a_row.items():
            for _ in range(n):
                stats = fold_observation(stats, arm, latency)
        return stats

    def test_each_query_starts_where_the_last_left_off(self, store):
        first = DecodeSplit(key="stage")
        assert first.share == 0.0
        _feed(first, self._RATES, self._ONE_WINDOW)
        assert set(store["stage"]) == {"host"}, "the host observation was not kept"
        second = DecodeSplit(key="stage")
        assert second.share == 1.0, "a new query re-measured what the last one already had"
        _feed(second, self._RATES, self._ONE_WINDOW)
        assert DecodeSplit(key="stage").share == 1.0, "the faster strategy was not where it began"
        assert DecodeSplit(key="other").share == 0.0, "a different key read this one's memory"

    def test_a_requested_share_holds_and_writes_nothing(self, store):
        store["stage"] = before = self._observed(host=(1e-3, 3), device=(2e-3, 3))
        split = DecodeSplit(1.0, key="stage")
        _feed(split, self._RATES, self._ONE_WINDOW)
        assert split.share == 1.0
        assert store["stage"] == before

    def test_a_stale_copy_never_overwrites_a_fresher_observation(self, store):
        """Two stages of one query: the second must not write back what the first loaded."""
        store["stage"] = self._observed(host=(1e-3, 1))
        first, second = DecodeSplit(key="stage"), DecodeSplit(key="stage")
        assert first.share == second.share == 1.0, "the unmeasured device is tried next"
        _feed(second, {1.0: 1_500.0}, self._ONE_WINDOW)
        first.share = 0.0  # as after a switch: it measures the host
        _feed(first, {0.0: 1_000.0}, self._ONE_WINDOW)
        assert "device" in store["stage"], "the device observation was lost"

    def test_another_stages_observation_counts_in_the_next_choice(self, store):
        store["stage"] = self._observed(host=(1 / 1_000, 8), device=(1 / 900, 8))
        split = DecodeSplit(key="stage")
        assert split.share == 0.0
        store["stage"] = self._observed(host=(1 / 1_000, 8), device=(1 / 2_000, 8))
        _feed(split, {0.0: 1_000.0, 1.0: 2_000.0}, self._ONE_WINDOW)
        assert split.share == 1.0, "the choice ignored what the shared store already knew"

    def test_one_noisy_window_does_not_decide(self, store):
        store["stage"] = self._observed(host=(1 / 800, 8), device=(1 / 900, 8))
        split = DecodeSplit(key="stage")
        assert split.share == 1.0
        _feed(split, {1.0: 600.0}, self._ONE_WINDOW)  # one slow window on the device
        assert split.share == 1.0, "a single window outweighed sixteen"


def test_the_learned_placement_round_trips_through_the_store():
    key = "test_the_learned_placement_round_trips"
    windows = [placement._window("host", 1e-3), placement._window("device", 2e-3)]
    for window in windows:
        placement._record(key, window)
    assert placement._recall(key) == placement._folded(windows)
    assert set(placement._recall(key)) == {"host", "device"}
