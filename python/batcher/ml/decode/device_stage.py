"""Decode a GPU stage's images on the stage's own device.

``col("bytes").image.to_tensor(224, 224)`` feeding ``map_batches(Model, num_gpus=1)`` is the
shape every image-inference guide teaches, and the engine runs the decode on the host. Two
costs follow. The host decodes every pixel while the device waits for them, so on a node with
four or eight cores per GPU the cores, not the model, set the pace. And a projection between
the scan and the model keeps the chain off the streaming path (`core.udf.stream`), so a fused
GPU worker reads and decodes a whole partition before its device starts on it.

`decode_images_on_device` moves the decode into the GPU stage. The projection stops decoding,
the encoded bytes travel to the stage, and the stage decodes each batch where its model runs.
It splits the JPEGs between a device decoder (`accelerated.image_decode_backend`: nvImageCodec,
else torchvision's nvJPEG) and the same engine kernel the projection would have run, at the
share `DecodeSplit` climbs to on the stage's own throughput; a worker without a device decoder
uses the engine for all of it and computes exactly what it computed before. Several batches
decode at once around one forward pass, so the decode runs ahead of the model.

**What the model receives is unchanged** except in two respects, both stated. A device decode
is not bit-identical to the host decoder: independent JPEG decoders and resize kernels differ by
a level or two on some pixels, the same order of difference `autocast_inference` already accepts
for speed. And under ``batch_format="torch"`` a device-decoded column arrives as a tensor on the
device, which is the point of decoding there; every other format gets host memory.

Only the decodes whose output is a fixed-shape tensor move: ``to_tensor`` and
``to_tensor_f32``, directly beneath the stage, on a column the stage may read and does not
declare preserved, and only with `distributed.device_image_decode` on, which it is not by
default: on the A10G nodes measured, streaming the decode on the host was faster.

Turning the encoded bytes into per-row decoder inputs is a Python loop over the batch's rows.
It builds views, one per row, and the decoding itself runs in the decoder; it is the same
per-batch assembly a model's own ``__call__`` does, not per-row computation.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import threading
from typing import Any

import pyarrow as pa

from batcher._internal.logging import note_suppressed
from batcher.config import active_config
from batcher.ml.decode.accelerated import (
    DecodeBackend,
    decode_resize_jpegs,
    image_decode_backend,
    jpeg_rows,
)
from batcher.plan.expr_ir import col
from batcher.plan.expr_ir.image import ImageFunc
from batcher.plan.expr_ir.nodes import Col
from batcher.plan.logical import MapBatches, Project, Scan
from batcher.plan.logical.relational import Projection

__all__ = ["BatchDecoder", "DecodeSplit", "ImageColumn", "decode_images_on_device"]

#: The decodes a stage can take over: each yields a fixed-shape tensor the device produces
#: directly. The others (`letterbox`, `center_crop`, the photometric ops) stay in the engine.
_DEVICE_DECODES = frozenset({"to_tensor", "to_tensor_f32"})


@dataclasses.dataclass(frozen=True, slots=True)
class ImageColumn:
    """One image column a GPU stage decodes itself rather than receiving decoded.

    Attributes:
        name: The column the model reads.
        source: The column holding the encoded bytes, which may be `name` itself.
        position: Where `name` is inserted among the stage's input columns, or `None` when
            `source` is `name` and the bytes are decoded in place.
        expr: The engine's decode, over ``col(source)``: what the host path evaluates and
            what the device path reproduces.
    """

    name: str
    source: str
    position: int | None
    expr: ImageFunc


def decode_images_on_device(node: MapBatches) -> MapBatches:
    """`node` with the image decodes directly beneath it moved into it, where that applies.

    The rewrite is the whole of the plan change, so it is decided once, here, when the stage
    is built: `distributed.device_image_decode` on, a stage holding a GPU, a synchronous
    batch `fn`, and torchvision importable on the driver, which stands in for the workers
    whose environment the driver's usually is. A worker that turns out to have no device
    decoder still answers, with the engine's own kernel.

    Args:
        node: A freshly built `map_batches` stage.

    Returns:
        `node` itself when nothing applies, otherwise an equivalent stage whose input carries
        the encoded bytes and whose `fn` decodes them before calling the original.
    """
    project = node.input
    if not (_eligible(node) and isinstance(project, Project)):
        return node
    columns, items = _split_decodes(node, project)
    if not columns:
        return node
    below = _without_identity(project, items)
    return dataclasses.replace(
        node,
        input=below,
        fn=_stage_class(node.fn, columns, node.batch_format),
        batch_format="pyarrow",
        input_columns=_reads(node.input_columns, columns),
    )


def _eligible(node: MapBatches) -> bool:
    """Whether `node` is a stage this rewrite may change at all."""
    from batcher.core.udf.async_udf import is_async_udf

    return (
        node.num_gpus > 0
        and not node.per_row
        and not node.multiprocessing
        and not is_async_udf(node.fn)
        and active_config().distributed.device_image_decode
        and _torchvision_present()
    )


def _torchvision_present() -> bool:
    """Whether the driver can import a device JPEG decoder: nvImageCodec or torchvision."""
    for module in ("nvidia.nvimgcodec", "torchvision"):
        try:
            if importlib.util.find_spec(module) is not None:
                return True
        except ModuleNotFoundError:  # `nvidia` itself absent
            continue
    return False


def _split_decodes(
    node: MapBatches, project: Project
) -> tuple[tuple[ImageColumn, ...], list[Projection]]:
    """The decodes `node` takes over, and the projection items that remain beneath it."""
    reads = None if node.input_columns is None else set(node.input_columns)
    preserved = set(node.preserves_columns or ())
    identity = {
        i.alias for i in project.items if isinstance(i.expr, Col) and i.expr.name == i.alias
    }
    columns: list[ImageColumn] = []
    items: list[Projection] = []
    for position, item in enumerate(project.items):
        expr = item.expr
        if not (
            isinstance(expr, ImageFunc)
            and expr.fn in _DEVICE_DECODES
            and (reads is None or item.alias in reads)
            and item.alias not in preserved
        ):
            items.append(item)
            continue
        source = expr.input.name if isinstance(expr.input, Col) else None
        if source is not None and source in identity:
            # The bytes already reach the stage under their own name; read them there.
            columns.append(ImageColumn(item.alias, source, position, _over(expr, source)))
        else:
            # Ship the encoded bytes under the column's own name and decode them in place.
            items.append(Projection(item.alias, expr.input))
            columns.append(ImageColumn(item.alias, item.alias, None, _over(expr, item.alias)))
    return tuple(columns), items


def _over(expr: ImageFunc, column: str) -> ImageFunc:
    """`expr` reading `column` instead of whatever sub-expression it read before."""
    return dataclasses.replace(expr, input=col(column))


def _without_identity(project: Project, items: list[Projection]):
    """`items` as a projection over `project.input`, or that input when they are the identity.

    Dropping an identity projection is what puts the stage directly on the scan, which is the
    shape `core.udf.stream.linear_map_chain` streams.
    """
    names = project.input.available_columns()
    if [i.alias for i in items] == names and all(
        isinstance(i.expr, Col) and i.expr.name == i.alias for i in items
    ):
        return project.input
    return Project(project.input, tuple(items))


def _reads(declared: tuple[str, ...] | None, columns: tuple[ImageColumn, ...]):
    """The stage's declared input columns, with each decoded column read through its source."""
    if declared is None:
        return None
    sources = {c.name: c.source for c in columns}
    return tuple(dict.fromkeys(sources.get(name, name) for name in declared))


#: Batches a decoding stage keeps in flight: three decoding while the fourth runs the model.
_PIPELINE_DEPTH = 4

#: One stage class per (model, decodes, format), so rebuilding the same pipeline hands the
#: distributed executor the same `fn` and its warm actor pool, keyed on `id(fn)`, is reused.
_STAGES: dict[tuple, type] = {}
_STAGES_LOCK = threading.Lock()


def _stage_class(fn: object, columns: tuple[ImageColumn, ...], fmt: str) -> type:
    """The memoized stage class wrapping `fn` (see `_STAGES`)."""
    shape = tuple((c.name, c.source, c.position, json.dumps(c.expr.to_ir())) for c in columns)
    try:
        key = (fn, shape, fmt)
        hash(key)
    except TypeError:
        return _make_stage(fn, columns, fmt)
    with _STAGES_LOCK:
        stage = _STAGES.get(key)
        if stage is None:
            stage = _STAGES[key] = _make_stage(fn, columns, fmt)
    return stage


def _make_stage(fn: object, columns: tuple[ImageColumn, ...], fmt: str) -> type:
    """A load-once class that decodes `columns`, then calls `fn` with a `fmt` batch."""

    class _DecodesImages:
        # Calls the engine may keep in flight (`core.udf.stream`). Each decodes outside the
        # forward lock, so this many batches decode while one forward runs: the decode runs
        # ahead of the model instead of in series with it.
        batcher_pipeline_depth = _PIPELINE_DEPTH

        def __init__(self) -> None:
            from batcher.core.udf.lifecycle import build_udf_callable

            self._model = build_udf_callable(fn)
            self._decoder = BatchDecoder(columns)
            self._forward = threading.Lock()

        def __call__(self, batch: pa.RecordBatch) -> object:
            from batcher.interop.formats import result_to_arrowable

            presented = self._decoder.present(batch, fmt)
            # One forward at a time: the device holds one batch's activations, however many
            # batches are decoding around it.
            with self._forward:
                result = self._model(presented)
            self._decoder.observe_batch(batch.num_rows)
            return result_to_arrowable(result, fmt)

        def close(self) -> None:
            self._decoder.close()
            close = getattr(self._model, "close", None)
            if callable(close):
                close()

    if getattr(fn, "batcher_autocast", True) is False:
        _DecodesImages.batcher_autocast = False  # type: ignore[attr-defined]
    name = getattr(fn, "__name__", type(fn).__name__)
    _DecodesImages.__name__ = _DecodesImages.__qualname__ = f"{name}WithImageDecode"
    return _DecodesImages


class BatchDecoder:
    """Decodes a stage's image columns per batch, on the device when it can.

    Built once per worker, in the stage's own process, which is the only place that can see
    whether a device decoder exists. Safe to call from the stage's in-flight threads: each
    thread decodes on its own CUDA stream, so one batch's decode overlaps the other's forward
    pass instead of queueing behind it.
    """

    def __init__(
        self,
        columns: tuple[ImageColumn, ...],
        backend: DecodeBackend | None = None,
        split: DecodeSplit | None = None,
    ):
        from concurrent.futures import ThreadPoolExecutor

        self._columns = columns
        self._backend = image_decode_backend() if backend is None else backend
        self._types: dict[str, pa.DataType] = {}
        self._local = threading.local()
        self._split = DecodeSplit() if split is None else split
        # One host decode per in-flight batch; each is itself parallel inside the engine.
        self._host_pool = ThreadPoolExecutor(
            max_workers=_PIPELINE_DEPTH, thread_name_prefix="image-decode"
        )
        self._rows_on_device = 0

    def close(self) -> None:
        """Stop the host decode threads; the stage calls this when its model is released."""
        self._host_pool.shutdown(wait=False)

    def observe_batch(self, rows: int) -> None:
        """Tell the split a batch finished; its throughput is what the split climbs."""
        self._split.observe_batch(rows)

    def present(self, batch: pa.RecordBatch, fmt: str) -> Any:
        """`batch` with its image columns decoded, as the `fmt` object the model takes."""
        from batcher.interop.formats import to_format

        before = self._rows_on_device
        decoded = {c.name: self._decode(batch, c) for c in self._columns}
        _report(batch.num_rows, self._rows_on_device - before, self._backend)
        if fmt == "torch" and all(not isinstance(d, pa.Array) for d in decoded.values()):
            return self._on_device(batch, decoded)
        hosted = {
            n: d if isinstance(d, pa.Array) else self._to_arrow(n, *d) for n, d in decoded.items()
        }
        return to_format(self._assemble(batch, hosted), fmt)

    def _decode(self, batch: pa.RecordBatch, column: ImageColumn) -> Any:
        """One column decoded: `(tensor, valid)` on the device, or the engine's `pa.Array`."""
        if self._backend:
            try:
                return self._decode_on_device(batch.column(column.source), column)
            except Exception as exc:  # a chunk torchvision rejects, device memory
                note_suppressed("ml", "decode images on the device", exc)
        return self._decode_on_host(batch, column)

    def _decode_on_device(self, data: pa.Array, column: ImageColumn) -> tuple[Any, Any]:
        """Decode `data` into a device tensor, the JPEGs split between the device and the host.

        The device decoder takes `self._split`'s share of the JPEG rows while the engine
        decodes the rest, and every row the device cannot read, on a helper thread; the engine
        releases the GIL, so the two run at once. Both halves land in one tensor on the
        device, normalized once.
        """
        import numpy as np
        import torch

        expr, device = column.expr, self._backend.device
        jpegs = jpeg_rows(data)
        valid = np.asarray(data.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        on_device = jpegs[: self._split.device_rows(len(jpegs))]
        on_host = np.flatnonzero(valid & ~np.isin(np.arange(len(data)), on_device))
        host = self._host_pool.submit(
            _engine_decode, data.take(pa.array(on_host, pa.int64())), _pixels_of(expr)
        )
        with self._side_stream():
            pixels = torch.zeros(
                (len(data), expr.height, expr.width, 3), dtype=torch.uint8, device=device
            )
            if len(on_device):
                decoded, read = decode_resize_jpegs(
                    data, on_device, expr.width, expr.height, device, self._backend.name
                )
                pixels[torch.as_tensor(on_device, device=device)] = decoded
                unread = on_device[~read]
            else:
                unread = on_device[:0]
        hosted = host.result()
        if len(unread):
            # Rows the device decoder could not read: the engine decodes them, nulling any it
            # cannot read either, exactly as it would have without the device.
            late = _engine_decode(data.take(pa.array(unread, pa.int64())), _pixels_of(expr))
            hosted = pa.concat_arrays([hosted, late])
            on_host = np.concatenate([on_host, unread])
        if len(on_host):
            valid[on_host] = hosted.is_valid().to_numpy(zero_copy_only=False)
            shaped = _host_values(hosted).reshape(len(on_host), expr.height, expr.width, 3)
            with self._side_stream():
                pixels[torch.as_tensor(on_host, device=device)] = torch.from_numpy(
                    shaped.copy()
                ).to(device)
        self._rows_on_device += len(on_device)
        if expr.fn == "to_tensor_f32":
            with self._side_stream():
                return _normalized(pixels, expr, valid), valid
        return pixels, valid

    def _side_stream(self) -> Any:
        """This thread's decode stream on a CUDA device, a no-op context anywhere else."""
        import contextlib

        if not self._backend.device.startswith("cuda"):
            return contextlib.nullcontext()
        return _StreamScope(self._local)

    def _decode_on_host(self, batch: pa.RecordBatch, column: ImageColumn) -> pa.Array:
        """The engine's own decode of `column`, so a host fallback changes nothing."""
        return _engine_decode(batch.column(column.source), column.expr)

    def _type(self, expr: ImageFunc) -> pa.DataType:
        """The exact Arrow type the engine gives this decode, read once from an empty run."""
        key = json.dumps(expr.to_ir())
        known = self._types.get(key)
        if known is None:
            known = self._types[key] = _engine_decode(pa.array([], pa.binary()), expr).type
        return known

    def _to_arrow(self, name: str, tensor: Any, valid: Any) -> pa.Array:
        """A device tensor as the engine's fixed-shape tensor column, nulls where invalid."""
        import numpy as np

        column = next(c for c in self._columns if c.name == name)
        ext = self._type(column.expr)
        values = pa.array(tensor.reshape(len(valid), -1).cpu().numpy().reshape(-1))
        storage = pa.FixedSizeListArray.from_arrays(
            values,
            type=ext.storage_type,
            mask=None if valid.all() else pa.array(~np.asarray(valid, dtype=bool)),
        )
        return pa.ExtensionArray.from_storage(ext, storage)

    def _assemble(self, batch: pa.RecordBatch, decoded: dict[str, pa.Array]) -> pa.RecordBatch:
        """`batch` with each decoded column replaced in place or inserted where it belongs."""
        # Ascending position by construction (`_split_decodes`), which is what puts each
        # inserted column back where the projection had it.
        for column in self._columns:
            array = decoded[column.name]
            if column.position is None:
                index = batch.schema.get_field_index(column.name)
                batch = batch.set_column(index, column.name, array)
            else:
                batch = batch.add_column(column.position, column.name, array)
        return batch

    def _on_device(self, batch: pa.RecordBatch, decoded: dict[str, tuple[Any, Any]]) -> Any:
        """The ``torch`` batch: host tensors for the other columns, device ones for images."""
        from batcher.interop.formats import to_format

        if any(not valid.all() for _, valid in decoded.values()):
            hosted = {n: self._to_arrow(n, *d) for n, d in decoded.items()}
            return to_format(self._assemble(batch, hosted), "torch")
        in_place = {c.name for c in self._columns if c.position is None}
        rest = batch.drop_columns(sorted(in_place)) if in_place else batch
        tensors = to_format(rest, "torch")
        names = list(batch.schema.names)
        for column in self._columns:
            if column.position is not None:
                names.insert(column.position, column.name)
        return {
            n: decoded[n][0] if n in decoded else tensors[n]
            for n in names
            if n in decoded or n in tensors
        }


class _StreamScope:
    """Run a decode on this thread's own CUDA stream and leave its result ready to use."""

    def __init__(self, local: threading.local) -> None:
        import torch

        stream = getattr(local, "stream", None)
        if stream is None:
            stream = local.stream = torch.cuda.Stream()
        self._stream = stream
        self._scope = torch.cuda.stream(stream)

    def __enter__(self) -> None:
        import torch

        # Decoding is not part of a forward pass, so an `autocast` the caller is under must
        # not turn the resize into half precision.
        self._autocast = torch.autocast("cuda", enabled=False)
        self._autocast.__enter__()
        self._scope.__enter__()

    def __exit__(self, *exc: object) -> None:
        self._scope.__exit__(*exc)
        self._autocast.__exit__(*exc)
        # The model runs on the caller's stream; wait for the decode rather than race it.
        self._stream.synchronize()


def _report(rows: int, rows_on_device: int, backend: DecodeBackend) -> None:
    """Say where this batch's images were decoded, on the `GPU` event kind.

    Asking for a device decode and getting one are different events: a worker without a
    device decoder, a corpus of PNGs, a decoder error and a host that out-decodes the device all
    answer on the host with the same rows, so the placement is reported rather than assumed.
    Counted per decoded column-row. Skipped when nothing is listening.
    """
    from batcher._internal import events

    if not events.listening():
        return
    events.publish(
        events.GPU,
        name="image_decode",
        event="decode_path",
        rows=rows,
        rows_on_device=rows_on_device,
        decoder=backend.name or "engine",
        device=backend.device,
    )


class DecodeSplit:
    """The share of a batch's JPEGs the device decodes, climbed on the stage's own throughput.

    Where the device decodes best is not a property of the device alone. Its decoder runs on
    the GPU the model runs on, so a row it takes is model time lost unless the host could not
    have kept up; on a part with no hardware JPEG engine that costs more than it saves, and on
    one with them it costs nearly nothing. Measured on A10G nodes with eight cores, any fixed
    device share lost to decoding on the host. So the share is not computed from the
    decoders' rates, which under concurrent batches measure contention as much as speed. It
    is climbed on what the stage delivers: rows a second over each window of batches.

    The climb starts on the host. After each window it keeps moving the way that raised
    throughput and turns back, at half the step, the way that lowered it. The step never
    falls below `_MIN_STEP`, so the share keeps probing and follows a change in either side.
    """

    _WINDOW = 8
    _MIN_STEP = 0.05

    def __init__(self, share: float = 0.0, step: float = 0.2) -> None:
        self.share = share
        self._step = step
        self._direction = 1.0
        self._last: float | None = None
        self._times: list[float] = []
        self._rows = 0
        self._lock = threading.Lock()

    def device_rows(self, jpegs: int) -> int:
        """How many of `jpegs` rows the device takes this batch."""
        return min(jpegs, round(self.share * jpegs))

    def observe_batch(self, rows: int, now: float | None = None) -> None:
        """Count one completed batch, and move the share at the end of each window."""
        import time

        now = time.perf_counter() if now is None else now
        with self._lock:
            if self._times:
                self._rows += rows  # the first completion only opens the window
            self._times.append(now)
            if len(self._times) <= self._WINDOW:
                return
            throughput = self._rows / max(now - self._times[0], 1e-9)
            self._times, self._rows = [now], 0
            if self._last is not None and throughput < self._last:
                self._direction = -self._direction
                self._step = max(self._MIN_STEP, self._step / 2)
            self._last = throughput
            self.share = min(1.0, max(0.0, self.share + self._direction * self._step))


def _pixels_of(expr: ImageFunc) -> ImageFunc:
    """The RGB8 decode `expr` normalizes, which is `expr` itself for ``to_tensor``.

    The engine's ``to_tensor_f32`` is ``to_tensor`` followed by `_normalized`'s arithmetic, so
    a row the device cannot decode is decoded to pixels here and normalized with the rest.
    """
    return ImageFunc("to_tensor", expr.input, width=expr.width, height=expr.height)


def _normalized(pixels: Any, expr: ImageFunc, valid: Any) -> Any:
    """The engine's `to_tensor_f32` arithmetic, ``(x / 255 - mean) * (1 / std)``, in float32.

    The same operations in the same order as `bc-expr`'s kernel, so the same pixels give the
    same floats bit for bit, and a null row is zeros as the kernel leaves it.
    """
    import torch

    device = pixels.device
    mean = torch.tensor(expr.mean or (0.0, 0.0, 0.0), dtype=torch.float32, device=device)
    std = torch.tensor(expr.std or (1.0, 1.0, 1.0), dtype=torch.float32, device=device)
    out = pixels.to(torch.float32).div_(255.0).sub_(mean).mul_(1.0 / std)
    if not valid.all():
        out[torch.as_tensor(~valid, device=device)] = 0.0
    return out.permute(0, 3, 1, 2).contiguous() if expr.channels_first else out


def _host_values(tensors: pa.Array) -> Any:
    """The flat values of a fixed-shape tensor column, null slots included, as NumPy."""
    import numpy as np

    storage = tensors.storage
    width = storage.type.list_size
    values = storage.values.to_numpy(zero_copy_only=False)
    return np.asarray(values[storage.offset * width : (storage.offset + len(storage)) * width])


def _engine_decode(data: pa.Array, expr: ImageFunc) -> pa.Array:
    """The engine's decode `expr` over `data` alone, in one native call."""
    from batcher._internal.native import engine
    from batcher.plan.schema import SchemaRef

    source = expr.input.name
    batch = pa.RecordBatch.from_arrays([data], names=[source])
    plan = Project(Scan(0, SchemaRef.from_arrow(batch.schema)), (Projection(source, expr),))
    cfg = active_config().engine_config_json()
    out = list(engine().execute_plan(json.dumps(plan.to_ir()), [[batch]], cfg))
    chunks = [b.column(0) for b in out]
    return chunks[0] if len(chunks) == 1 else pa.concat_arrays(chunks)
