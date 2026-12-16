"""A GPU stage decodes the images beneath it, and computes what the projection did.

`ml.decode.device_stage` moves ``.image.to_tensor`` / ``.image.to_tensor_f32`` out of the
projection under a GPU `map_batches` and into the stage, so the encoded bytes reach the worker
and are decoded where the model runs. These tests hold the plan rewrite to its preconditions,
and hold the stage's host path to the result the unrewritten plan gives: a worker without a
device decoder must compute exactly what it computed before. The device path itself needs
torch and torchvision, and is `test_device_image_decode_torch.py`.
"""

from __future__ import annotations

import dataclasses
import io

import numpy as np
import pyarrow as pa
import pytest

import batcher as bt
from batcher import col
from batcher.config import active_config, config_context
from batcher.ml.decode import device_stage
from batcher.plan.logical import MapBatches, Project, Scan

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


@pytest.fixture
def torchvision_on_driver(monkeypatch):
    """The rewrite's preconditions: the field on, and a device decoder the driver can import,
    without making the gate install torchvision."""
    monkeypatch.setattr(device_stage, "_torchvision_present", lambda: True)
    cfg = active_config()
    distributed = dataclasses.replace(cfg.distributed, device_image_decode=True)
    with config_context(cfg.replace(distributed=distributed)):
        yield


def _without_device_decode():
    cfg = active_config()
    distributed = dataclasses.replace(cfg.distributed, device_image_decode=False)
    return config_context(cfg.replace(distributed=distributed))


def _images(expr_of=lambda c: c.image.to_tensor(16, 16)) -> bt.Dataset:
    ds = bt.from_pydict({"id": list(range(len(_ROWS))), "bytes": _ROWS})
    return ds.with_columns(image=expr_of(col("bytes")))


_DECODES = {
    "to_tensor": lambda c: c.image.to_tensor(16, 16),
    "to_tensor_f32": lambda c: c.image.to_tensor_f32(
        16, 12, mean=[0.4, 0.5, 0.6], std=[0.2, 0.25, 0.3], channels_first=True
    ),
}


class TestTheRewrite:
    def test_the_stage_reads_the_scan_and_decodes_itself(self, torchvision_on_driver):
        stage = _images().map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage, MapBatches)
        assert isinstance(stage.input, Scan), "an identity projection is left beneath it"
        assert stage.batch_format == "pyarrow"
        assert stage.fn.__name__ == "_IdentityWithImageDecode"

    def test_a_cpu_stage_keeps_the_engine_decode(self, torchvision_on_driver):
        stage = _images().map_batches(_Identity)._plan
        assert isinstance(stage.input, Project)
        assert stage.fn is _Identity

    def test_it_is_off_by_default(self, monkeypatch):
        monkeypatch.setattr(device_stage, "_torchvision_present", lambda: True)
        assert active_config().distributed.device_image_decode is False
        stage = _images().map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage.input, Project)
        assert stage.fn is _Identity

    def test_the_config_turns_it_off(self, torchvision_on_driver):
        with _without_device_decode():
            stage = _images().map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage.input, Project)
        assert stage.fn is _Identity

    def test_no_device_decoder_on_the_driver_keeps_the_engine_decode(
        self, torchvision_on_driver, monkeypatch
    ):
        monkeypatch.setattr(device_stage, "_torchvision_present", lambda: False)
        stage = _images().map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage.input, Project)

    def test_a_preserved_image_column_is_not_moved(self, torchvision_on_driver):
        stage = _images().map_batches(_Identity, num_gpus=1, preserves_columns=["image"])._plan
        assert isinstance(stage.input, Project)

    def test_a_column_the_stage_does_not_read_is_not_moved(self, torchvision_on_driver):
        stage = _images().map_batches(_Identity, num_gpus=1, input_columns=["id"])._plan
        assert isinstance(stage.input, Project)

    def test_a_declared_read_of_the_image_reads_its_bytes(self, torchvision_on_driver):
        stage = _images().map_batches(_Identity, num_gpus=1, input_columns=["image", "id"])._plan
        assert stage.input_columns == ("bytes", "id")

    def test_bytes_the_projection_drops_are_shipped_under_the_image_name(
        self, torchvision_on_driver
    ):
        ds = bt.from_pydict({"id": [1], "bytes": [_ROWS[0]]})
        selected = ds.select("id", image=col("bytes").image.to_tensor(16, 16))
        stage = selected.map_batches(_Identity, num_gpus=1)._plan
        assert isinstance(stage.input, Project)
        shipped = stage.input.items[1]
        assert (shipped.alias, shipped.expr.to_ir()) == ("image", col("bytes").to_ir())

    def test_rebuilding_the_pipeline_gives_the_same_stage_function(self, torchvision_on_driver):
        first = _images().map_batches(_Identity, num_gpus=1)._plan.fn
        again = _images().map_batches(_Identity, num_gpus=1)._plan.fn
        assert first is again, "the warm actor pool is keyed on the stage function's identity"


class TestTheHostPathComputesWhatTheProjectionDid:
    @pytest.mark.parametrize("decode", sorted(_DECODES))
    def test_same_batch_as_the_engine_decode(self, decode, torchvision_on_driver, monkeypatch):
        monkeypatch.setattr(device_stage, "image_decode_backend", device_stage.DecodeBackend)
        ds = _images(_DECODES[decode])
        moved = ds.map_batches(_Identity, num_gpus=1)
        assert isinstance(moved._plan.input, Scan)
        with _without_device_decode():
            kept = ds.map_batches(_Identity, num_gpus=1)
        assert isinstance(kept._plan.input, Project)
        got, want = moved.to_arrow(), kept.to_arrow()
        assert got.schema == want.schema
        assert got.equals(want)

    def test_the_model_sees_its_own_batch_format(self, torchvision_on_driver, monkeypatch):
        monkeypatch.setattr(device_stage, "image_decode_backend", device_stage.DecodeBackend)
        got = _images().map_batches(_Rows, num_gpus=1, batch_format="numpy").to_pydict()
        assert set(got["shape"]) == {str((len(_ROWS), 16, 16, 3))}

    def test_an_image_inserted_mid_projection_lands_where_it_was(self, torchvision_on_driver):
        ds = bt.from_pydict({"id": [1, 2], "bytes": [_ROWS[0], _ROWS[2]], "k": [3, 4]})
        projected = ds.select("id", image=col("bytes").image.to_tensor(8, 8), b=col("bytes"))
        stage = projected.map_batches(_Identity, num_gpus=1)
        assert stage.to_arrow().schema.names == ["id", "image", "b"]

    def test_two_images_and_the_bytes_between_them_keep_their_places(self, torchvision_on_driver):
        ds = bt.from_pydict({"id": [1, 2], "bytes": [_ROWS[0], _ROWS[2]]})
        projected = ds.select(
            "id",
            small=col("bytes").image.to_tensor(4, 4),
            raw=col("bytes"),
            big=col("bytes").image.to_tensor_f32(8, 6),
            bytes=col("bytes"),
        )
        moved = projected.map_batches(_Identity, num_gpus=1)
        assert [c.name for c in moved._plan.fn()._decoder._columns] == ["small", "big"]
        with _without_device_decode():
            want = projected.map_batches(_Identity, num_gpus=1).to_arrow()
        assert moved.to_arrow().equals(want)

    def test_an_empty_input_keeps_the_decoded_type(self, torchvision_on_driver):
        ds = _images().filter(col("id") < 0)
        with _without_device_decode():
            want = ds.map_batches(_Identity, num_gpus=1).to_arrow().schema
        assert ds.map_batches(_Identity, num_gpus=1).to_arrow().schema == want


def test_the_engine_decode_helper_runs_the_projection_kernel():
    data = pa.array(_ROWS, pa.binary())
    expr = col("bytes").image.to_tensor(16, 16)
    want = bt.from_pydict({"bytes": _ROWS}).select(t=expr).to_arrow().column("t").combine_chunks()
    got = device_stage._engine_decode(data, expr)
    assert got.equals(want)
