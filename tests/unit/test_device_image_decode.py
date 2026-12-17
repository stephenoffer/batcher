"""``.image.to_tensor(..., device="gpu")`` decodes on the GPU stage that reads it.

`ml.decode.device_stage` moves a decode that asks for the device out of the projection under a
GPU `map_batches` and into the stage, so the encoded bytes reach the worker and are decoded
where the model runs. These tests hold the plan rewrite to the request and its preconditions,
and hold the stage's host path to the result the engine's decode gives: a worker without a
device decoder must compute exactly what ``device="cpu"`` computes. The device path itself
needs torch and torchvision, and is `test_device_image_decode_torch.py`.
"""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher._internal.errors import PerformanceWarning, PlanError
from batcher.ml.decode import device_stage
from batcher.plan.logical import MapBatches, Project

pytestmark = pytest.mark.unit


def _png(value: int, size: tuple[int, int] = (12, 10)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.full((size[1], size[0], 3), value, dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def _jpeg(seed: int, size: tuple[int, int]) -> bytes:
    from PIL import Image

    yy, xx = np.mgrid[0 : size[1], 0 : size[0]] / max(size)
    pixels = np.stack(
        [128 + 120 * np.sin(6 * xx + seed), 128 + 120 * np.cos(5 * yy), 90 + 80 * xx], -1
    )
    buf = io.BytesIO()
    Image.fromarray(pixels.astype(np.uint8)).save(buf, "JPEG", quality=90)
    return buf.getvalue()


#: Every kind of row a decode meets: JPEGs at and away from the target size, a PNG, a null,
#: and bytes that are not an image at all.
_ROWS = [_jpeg(1, (40, 30)), None, _png(7), b"not an image", _jpeg(2, (16, 16)), _png(200)]


class _Identity:
    """A load-once model that returns its batch, so the stage's input is its output."""

    def __call__(self, batch):
        return batch


class _Rows:
    """A numpy-format model that reports what it was handed, as a column per input."""

    def __call__(self, batch):
        shape = str(batch["image"].shape)
        return {"id": batch["id"], "shape": np.array([shape] * len(batch["id"]))}


def _images(expr_of=lambda c: c.image.to_tensor(16, 16, device="gpu")) -> bt.Dataset:
    ds = bt.from_pydict({"id": list(range(len(_ROWS))), "bytes": _ROWS})
    return ds.with_columns(image=expr_of(col("bytes")))


def _gpu_decodes(device: str) -> dict:
    return {
        "to_tensor": lambda c: c.image.to_tensor(16, 16, device=device),
        "to_tensor_f32": lambda c: c.image.to_tensor_f32(
            16, 12, mean=[0.4, 0.5, 0.6], std=[0.2, 0.25, 0.3], channels_first=True, device=device
        ),
    }


class TestTheRewrite:
    def test_the_stage_takes_the_decode_and_its_input_carries_the_bytes(self):
        stage = _images().map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage, MapBatches)
        assert stage.batch_format == "pyarrow"
        assert stage.fn.__name__ == "_IdentityWithImageDecode"
        image = stage.input.items[-1]
        assert (image.alias, image.expr.to_ir()) == ("image", col("bytes").to_ir())

    def test_the_default_device_is_chosen_by_the_stage(self):
        stage = _images(lambda c: c.image.to_tensor(16, 16)).map_batches(_Identity, num_gpus=1)
        assert stage._plan.fn.__name__ == "_IdentityWithImageDecode"
        assert col("bytes").image.to_tensor_f32(16, 16).device == "auto"

    def test_device_cpu_keeps_the_engine_decode(self):
        cpu = _images(lambda c: c.image.to_tensor(16, 16, device="cpu"))
        stage = cpu.map_batches(_Identity, num_gpus=1)
        assert isinstance(stage._plan.input, Project)
        assert stage._plan.fn is _Identity

    def test_an_auto_decode_left_on_the_host_says_nothing(self):
        import warnings

        filtered = _images(lambda c: c.image.to_tensor(16, 16)).filter(col("id") >= 0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", PerformanceWarning)
            stage = filtered.map_batches(_Identity, num_gpus=1)
        assert stage._plan.fn is _Identity

    def test_a_device_the_api_does_not_know_is_refused(self):
        with pytest.raises(PlanError, match="device must be one of"):
            col("bytes").image.to_tensor(16, 16, device="tpu")
        with pytest.raises(PlanError, match="device must be one of"):
            col("bytes").image.to_tensor_f32(16, 16, device="cuda:0")

    def test_the_request_stays_off_the_wire(self):
        cpu = col("bytes").image.to_tensor(16, 16, device="cpu").to_ir()
        for device in ("gpu", "auto"):
            assert col("bytes").image.to_tensor(16, 16, device=device).to_ir() == cpu

    def test_a_cpu_stage_keeps_the_engine_decode(self):
        stage = _images().map_batches(_Identity)._plan
        assert isinstance(stage.input, Project)
        assert stage.fn is _Identity

    def test_a_preserved_image_column_is_not_moved_and_says_so(self):
        with pytest.warns(PerformanceWarning, match=r"\['image'\]"):
            stage = _images().map_batches(_Identity, num_gpus=1, preserves_columns=["image"])
        assert isinstance(stage._plan.input, Project)

    def test_a_filter_between_keeps_the_engine_decode_and_says_so(self):
        filtered = _images().filter(col("id") >= 0)
        with pytest.warns(PerformanceWarning, match="cannot take"):
            stage = filtered.map_batches(_Identity, num_gpus=1)
        assert stage._plan.fn is _Identity, "the stage was left unwrapped"

    def test_a_declared_read_of_the_image_is_still_the_image_column(self):
        stage = _images().map_batches(_Identity, num_gpus=1, input_columns=["image", "id"])._plan
        assert stage.input_columns == ("image", "id")
        assert stage.fn.__name__ == "_IdentityWithImageDecode"

    def test_bytes_the_projection_drops_are_shipped_under_the_image_name(self):
        ds = bt.from_pydict({"id": [1], "bytes": [_ROWS[0]]})
        selected = ds.select("id", image=col("bytes").image.to_tensor(16, 16, device="gpu"))
        stage = selected.map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage.input, Project)
        shipped = stage.input.items[1]
        assert (shipped.alias, shipped.expr.to_ir()) == ("image", col("bytes").to_ir())

    def test_rebuilding_the_pipeline_gives_the_same_stage_function(self):
        first = _images().map_batches(_Identity, num_gpus=1)._plan.fn
        again = _images().map_batches(_Identity, num_gpus=1)._plan.fn
        assert first is again, "the warm actor pool is keyed on the stage function's identity"


class TestReadImagesForwardsTheRequest:
    def test_the_stretch_decode_carries_the_device(self):
        from batcher.ml.decode import image_tensor_dataset

        ds = bt.from_pydict({"bytes": [_ROWS[0]]})
        item = image_tensor_dataset(ds, size=(8, 8), device="gpu")._plan.items[-1]
        assert (item.alias, item.expr.fn, item.expr.device) == ("image", "to_tensor", "gpu")

    def test_a_fit_with_no_device_decode_is_refused(self):
        from batcher.ml.decode import image_tensor_dataset

        ds = bt.from_pydict({"bytes": [_ROWS[0]]})
        with pytest.raises(PlanError, match="fit='stretch'"):
            image_tensor_dataset(ds, size=(8, 8), fit="letterbox", device="gpu")

    def test_auto_takes_the_host_for_a_fit_with_no_device_decode(self):
        from batcher.ml.decode import image_tensor_dataset

        ds = bt.from_pydict({"bytes": [_ROWS[0]]})
        item = image_tensor_dataset(ds, size=(8, 8), fit="letterbox")._plan.items[-1]
        assert item.expr.fn == "letterbox"

    def test_read_images_passes_device_through(self, tmp_path):
        (tmp_path / "a.png").write_bytes(_png(9))
        ds = bt.read.images(str(tmp_path), size=(8, 8), device="auto")
        assert ds._plan.items[-1].expr.device == "auto"


class TestTheHostPathComputesWhatTheEngineDoes:
    @pytest.mark.parametrize("device", ["gpu", "auto"])
    @pytest.mark.parametrize("decode", ["to_tensor", "to_tensor_f32"])
    def test_same_batch_as_the_engine_decode(self, decode, device, monkeypatch):
        monkeypatch.setattr(device_stage, "image_decode_backend", device_stage.DecodeBackend)
        moved = _images(_gpu_decodes(device)[decode]).map_batches(_Identity, num_gpus=1)
        assert moved._plan.fn.__name__ == "_IdentityWithImageDecode"
        kept = _images(_gpu_decodes("cpu")[decode]).map_batches(_Identity, num_gpus=1)
        assert isinstance(kept._plan.input, Project)
        got, want = moved.to_arrow(), kept.to_arrow()
        assert got.schema == want.schema
        assert got.equals(want)

    def test_read_without_a_gpu_stage_it_decodes_on_the_host(self):
        got = _images().to_arrow()
        want = _images(lambda c: c.image.to_tensor(16, 16)).to_arrow()
        assert got.equals(want)

    def test_the_model_sees_its_own_batch_format(self, monkeypatch):
        monkeypatch.setattr(device_stage, "image_decode_backend", device_stage.DecodeBackend)
        got = _images().map_batches(_Rows, num_gpus=1, batch_format="numpy").to_pydict()
        assert set(got["shape"]) == {str((len(_ROWS), 16, 16, 3))}

    def test_an_image_inserted_mid_projection_lands_where_it_was(self):
        ds = bt.from_pydict({"id": [1, 2], "bytes": [_ROWS[0], _ROWS[2]], "k": [3, 4]})
        image = col("bytes").image.to_tensor(8, 8, device="gpu")
        projected = ds.select("id", image=image, b=col("bytes"))
        stage = projected.map_batches(_Identity, num_gpus=1)
        assert stage.to_arrow().schema.names == ["id", "image", "b"]

    def test_two_images_and_the_bytes_between_them_keep_their_places(self):
        ds = bt.from_pydict({"id": [1, 2], "bytes": [_ROWS[0], _ROWS[2]]})

        def projected(device: str) -> bt.Dataset:
            return ds.select(
                "id",
                small=col("bytes").image.to_tensor(4, 4, device=device),
                raw=col("bytes"),
                big=col("bytes").image.to_tensor_f32(8, 6, device=device),
                bytes=col("bytes"),
            )

        moved = projected("gpu").map_batches(_Identity, num_gpus=1)
        assert [c.name for c in moved._plan.fn()._decoder._columns] == ["small", "big"]
        want = projected("cpu").map_batches(_Identity, num_gpus=1).to_arrow()
        assert moved.to_arrow().equals(want)

    def test_an_empty_input_keeps_the_decoded_type(self):
        empty = pa.table({"id": pa.array([], pa.int64()), "bytes": pa.array([], pa.binary())})

        def staged(device: str) -> bt.Dataset:
            image = col("bytes").image.to_tensor(16, 16, device=device)
            return bt.from_arrow(empty).with_columns(image=image).map_batches(_Identity, num_gpus=1)

        moved = staged("gpu")
        assert moved._plan.fn.__name__ == "_IdentityWithImageDecode"
        assert moved.to_arrow().schema.names == staged("cpu").to_arrow().schema.names


def test_the_engine_decode_helper_runs_the_projection_kernel():
    data = pa.array(_ROWS, pa.binary())
    expr = col("bytes").image.to_tensor(16, 16)
    want = bt.from_pydict({"bytes": _ROWS}).select(t=expr).to_arrow().column("t").combine_chunks()
    got = device_stage._engine_decode(data, expr)
    assert got.equals(want)
