"""Decoding on the device, so the bus carries compressed bytes instead of pixels.

The default image path decodes in the Rust data plane, on the host, and hands the model a
tensor. That is the right default and it pays a cost nobody sees, because the cost is not in
the decode — it is in what the decode *produces*.

A 500 KB JPEG is 6 MB of RGB8 at 1440x1440. Decoding on the host and copying the result to the
device moves the 6 MB. Copying the JPEG and decoding on the device moves the 500 KB. Same
pixels, same model, **twelve times less traffic across PCIe**, and on a node with eight devices
sharing a host link that ratio is frequently the difference between a stage that is
transfer-bound and one that is not. The decode itself also stops competing for the host cores
that are feeding seven other devices.

The same argument holds harder for video, where NVDEC is a *separate block* from the SMs: a
clip decoded there costs the model nothing at all, while a clip decoded on the SMs is taking
capacity directly from the thing it is being decoded for.

**Four backends, none of them required.** For images, NVIDIA's `nvidia.nvimgcodec`
(``nvidia-nvimgcodec-cu12``) is preferred and torchvision's `decode_jpeg(device="cuda")` is the
fallback; `torchcodec` and `PyNvVideoCodec` reach NVDEC for video. When none is present this
module reports so and the caller keeps the host path. A GPU `map_batches` stage over
`.image.to_tensor` reaches the image path through `device_stage`, which decodes each batch
with `decode_resize_jpegs`.

**Confirming it worked is a separate question from asking for it.** Requesting a device decode
and getting one are different events: a build of torchvision without nvJPEG silently falls back
to the CPU decoder, and the result is identical pixels arriving the slow way with nothing to
say so. `hardware_decode_confirmed` answers it from the device's own fixed-function counters,
which is the only source that can.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

__all__ = [
    "DecodeBackend",
    "decode_jpeg_batch",
    "decode_resize_jpegs",
    "hardware_decode_confirmed",
    "image_decode_backend",
    "jpeg_rows",
    "reset_decode_backend_probe",
    "transfer_saving_ratio",
    "video_decode_backend",
]

#: Encoded bytes handed to one decoder call. A decode materializes every image at full
#: resolution before the resize shrinks it, so a batch of 12-megapixel photos holds ~36 MB of
#: device memory per image until the resize runs. A JPEG is usually 5-15x smaller than its
#: pixels, so bounding the encoded bytes per call bounds that peak to a few hundred MB, and
#: each call's full-size images are released before the next call decodes.
_DECODE_CHUNK_BYTES = 32 << 20

#: Image-decode backends in preference order, as `(module path, backend name)`. Each has a
#: decode path in `decode_resize_jpegs`; listing one without it would resolve a backend the
#: decode then declines, returning every caller to the host decoder while reporting a device
#: backend. `nvidia.dali` is left out for that reason.
_IMAGE_BACKENDS = (("nvidia.nvimgcodec", "nvimgcodec"), ("torchvision.io", "torchvision"))

#: Video-decode backends in preference order. Both reach NVDEC; `torchcodec` is the maintained
#: path and `PyNvVideoCodec` is what a deployment pinned to an older CUDA stack will have.
_VIDEO_BACKENDS = (
    ("torchcodec", "torchcodec"),
    ("PyNvVideoCodec", "pynvvideocodec"),
)

#: Bytes of RGB8 per pixel. Used only to size the saving in a report; nothing decides on it.
_RGB_BYTES_PER_PIXEL = 3


@dataclass(frozen=True, slots=True)
class DecodeBackend:
    """A resolved device-decode path, or the absence of one.

    Attributes:
        name: Backend identifier: `"dali"`, `"torchvision"`, `"torchcodec"`,
            `"pynvvideocodec"`, or `""` when none is available.
        device: The device string decoding would target, `""` when there is no device.
        batched: Whether the backend decodes a whole batch in one call. A per-image call into
            a device decoder is usually *slower* than the host decoder it replaced, because the
            launch overhead dominates a single small image — so this is a correctness-relevant
            property of the plan, not a performance footnote.
    """

    name: str = ""
    device: str = ""
    batched: bool = False

    @property
    def available(self) -> bool:
        """Whether device decode can be attempted at all."""
        return bool(self.name and self.device)

    def __bool__(self) -> bool:
        """A falsey backend is an unavailable one, so `if backend:` reads correctly."""
        return self.available


def _cuda_device() -> str:
    """`"cuda"` when a CUDA device is usable in this process, `""` otherwise.

    Asked through torch because every backend here needs torch's CUDA context anyway, and
    because `nvml_available` is a weaker condition: NVML answers on a host whose driver is
    present and whose container was never given a device.
    """
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else ""
    except Exception:
        return ""


def _importable(path: str) -> bool:
    """Whether a module imports, without keeping a reference to it."""
    import importlib

    try:
        importlib.import_module(path)
    except Exception:
        return False
    return True


@functools.lru_cache(maxsize=1)
def image_decode_backend() -> DecodeBackend:
    """The best available on-device image decoder, or an unavailable backend.

    Memoized: the answer is an import probe and a CUDA handshake, neither of which changes
    within a process, and the question is asked once per decode stage.

    Returns:
        A `DecodeBackend`. Falsey when there is no device or no installed decoder, in which
        case the caller keeps the host path rather than failing.
    """
    device = _cuda_device()
    if not device:
        return DecodeBackend()
    for path, name in _IMAGE_BACKENDS:
        if _importable(path):
            return DecodeBackend(name=name, device=device, batched=True)
    return DecodeBackend()


@functools.lru_cache(maxsize=1)
def video_decode_backend() -> DecodeBackend:
    """The best available NVDEC-backed video decoder, or an unavailable backend.

    Returns:
        A `DecodeBackend`. Falsey when there is no device or no installed decoder, in which
        case `video_dataset`'s PyAV path continues to serve, on the host.
    """
    device = _cuda_device()
    if not device:
        return DecodeBackend()
    for path, name in _VIDEO_BACKENDS:
        if _importable(path):
            # Per-clip rather than batched: a video decoder is stateful across frames, so
            # there is no batch call to make, and the win comes from NVDEC being a separate
            # block rather than from amortizing a launch.
            return DecodeBackend(name=name, device=device, batched=False)
    return DecodeBackend()


def reset_decode_backend_probe() -> None:
    """Forget the resolved decode backends so the next call re-probes.

    The hook a test faking an installed library needs; nothing in a running process can change
    the answer otherwise.
    """
    image_decode_backend.cache_clear()
    video_decode_backend.cache_clear()


def decode_jpeg_batch(payloads, backend: DecodeBackend | None = None):
    """Decode a batch of JPEG payloads straight into device memory.

    Whole-batch by construction. A per-image call into a device decoder loses to the host
    decoder it replaced — the kernel launch dominates one small image — so a caller with one
    image should not reach for this, and a caller with a batch should not loop.

    Args:
        payloads: A sequence of `bytes`, one JPEG each. A null or empty entry is skipped
            rather than failing the batch, matching the multimodal convention the rest of
            `decode` follows.
        backend: The backend to use, or `None` to resolve it. Passed explicitly by a stage
            that resolved it once rather than per batch.

    Returns:
        A list of decoded ``(3, h, w)`` RGB `uint8` tensors on the device, in input order with
        skipped entries omitted, or `None` when no device decoder is available *or* the decode
        failed. `None`
        is the signal to use the host path; it is never a partial result, because a batch half
        on the device and half on the host is worse than either.
    """
    resolved = image_decode_backend() if backend is None else backend
    if not resolved:
        return None
    usable = [p for p in payloads if p]
    if not usable:
        return []
    try:
        import numpy as np

        # One buffer and offsets, the shape both decoders take a whole batch in: passing the
        # images one call at a time is the mistake this signature exists to prevent.
        data = np.frombuffer(b"".join(usable), dtype=np.uint8)
        ends = np.cumsum([len(p) for p in usable]).tolist()
        decode = _nvimgcodec_decode if resolved.name == "nvimgcodec" else _torchvision_decode
        images = decode(data, [0, *ends[:-1]], ends, resolved.device)
    except Exception:
        # A build of torchvision without nvJPEG raises here rather than falling back, which is
        # the outcome to prefer: a silent fallback would leave the caller believing the bus
        # saving happened.
        return None
    return None if any(image is None for image in images) else images


def _binary_layout(column):
    """`(offsets, data)` of a binary or large-binary Arrow array, as zero-copy NumPy views."""
    import numpy as np
    import pyarrow as pa

    width = np.int64 if pa.types.is_large_binary(column.type) else np.int32
    _validity, offsets, data = column.buffers()
    offsets = np.frombuffer(offsets, dtype=width)[column.offset : column.offset + len(column) + 1]
    data = np.frombuffer(data, dtype=np.uint8) if data is not None else np.zeros(0, np.uint8)
    return offsets.astype(np.int64, copy=False), data


def jpeg_rows(column):
    """The positions of the rows of a binary column that hold a JPEG.

    A JPEG is recognized by its start-of-image marker and the marker after it
    (``FF D8 FF``), read from the column's data buffer for every row at once rather than
    row by row. Null rows and rows too short to carry the marker are not JPEGs.

    Args:
        column: A ``binary`` or ``large_binary`` `pyarrow.Array` of encoded images.

    Returns:
        A NumPy ``int64`` array of row positions, ascending.
    """
    import numpy as np

    offsets, data = _binary_layout(column)
    starts, lengths = offsets[:-1], np.diff(offsets)
    valid = np.asarray(column.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
    rows = np.flatnonzero(valid & (lengths >= 3))
    at = starts[rows]
    marker = (data[at] == 0xFF) & (data[at + 1] == 0xD8) & (data[at + 2] == 0xFF)
    return rows[marker]


def decode_resize_jpegs(column, rows, width: int, height: int, device: str, decoder: str):
    """Decode the JPEG rows of a binary column on `device` and resize each to one shape.

    The device half of a GPU stage's image decode (`ml.decode.device_stage`). The JPEGs go to
    the decoder as encoded bytes, a chunk per call, and come back as full-size images on the
    device; images of one size are then resized together, bilinear with antialiasing, and
    rounded back to 8 bits. That is the filter the engine's host kernel resizes with, so the
    two paths differ only by what independent JPEG decoders and resize kernels always differ
    by, a level or two on some pixels.

    Two decoders. ``"nvimgcodec"`` is NVIDIA's nvImageCodec, which splits the work between
    its own host threads and the device and uses hardware JPEG engines where the part has
    them: measured on one A10G, 3,544 images a second against 613 through torchvision's
    nvJPEG path and 1,391 for the engine on the node's eight cores. ``"torchvision"`` is the
    fallback where only torchvision is installed, and runs on any device torchvision decodes
    on, which is what lets the host test the batching on ``"cpu"``.

    Args:
        column: A ``binary`` or ``large_binary`` `pyarrow.Array`.
        rows: The positions to decode, as `jpeg_rows` returns them.
        width: Output width in pixels.
        height: Output height in pixels.
        device: Where to decode, ``"cuda"`` on a GPU.
        decoder: ``"nvimgcodec"`` or ``"torchvision"``.

    Returns:
        ``(pixels, decoded)``: a ``(len(rows), height, width, 3)`` ``uint8`` tensor on
        `device` in the order of `rows`, and a NumPy mask of the rows the decoder read. A row
        it could not read is zeros and ``False``, for the caller to decode another way.

    Raises:
        RuntimeError: From torchvision, which rejects a whole chunk rather than one row.
    """
    import numpy as np
    import torch

    offsets, data = _binary_layout(column)
    starts, ends = offsets[rows].tolist(), offsets[rows + 1].tolist()
    out = torch.zeros((len(starts), height, width, 3), dtype=torch.uint8, device=device)
    decoded = np.ones(len(starts), dtype=bool)
    decode = _nvimgcodec_decode if decoder == "nvimgcodec" else _torchvision_decode
    for chunk in _byte_chunks(starts, ends):
        images = decode(data, [starts[p] for p in chunk], [ends[p] for p in chunk], device)
        kept = [(p, image) for p, image in zip(chunk, images, strict=True) if image is not None]
        decoded[[p for p, image in zip(chunk, images, strict=True) if image is None]] = False
        _resize_into(out, [p for p, _ in kept], [image for _, image in kept], height, width)
        if decoder == "nvimgcodec" and out.device.type == "cuda":
            # The decoder owns the full-size images; finish reading them before they go.
            torch.cuda.current_stream(out.device).synchronize()
    return out, decoded


def _byte_chunks(starts: list[int], ends: list[int]):
    """Positions grouped so each group's encoded bytes reach `_DECODE_CHUNK_BYTES`."""
    chunk: list[int] = []
    pending = 0
    for position, (start, end) in enumerate(zip(starts, ends, strict=True)):
        chunk.append(position)
        pending += end - start
        if pending >= _DECODE_CHUNK_BYTES:
            yield chunk
            chunk, pending = [], 0
    if chunk:
        yield chunk


def _torchvision_decode(data, starts: list[int], ends: list[int], device: str) -> list:
    """``(3, h, w)`` images from torchvision's batched decode; it raises on a bad row."""
    import warnings

    import torch
    from torchvision.io import ImageReadMode, decode_jpeg

    with warnings.catch_warnings():
        # torch warns that the Arrow buffer is read-only; the decoder only reads it.
        warnings.simplefilter("ignore", UserWarning)
        encoded = torch.from_numpy(data)
    payloads = [encoded[a:b] for a, b in zip(starts, ends, strict=True)]
    return list(decode_jpeg(payloads, mode=ImageReadMode.RGB, device=device))


def _nvimgcodec_decode(data, starts: list[int], ends: list[int], device: str) -> list:
    """``(3, h, w)`` images from nvImageCodec, ``None`` where it could not read a row."""
    import torch

    decoder, params, lock, takes_stream = _nvimgcodec_session(torch.device(device).index or 0)
    payloads = [data[a:b] for a, b in zip(starts, ends, strict=True)]
    with lock:
        if takes_stream:
            stream = torch.cuda.current_stream(device).cuda_stream
            images = decoder.decode(payloads, params=params, cuda_stream=stream)
        else:
            images = decoder.decode(payloads, params=params)
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)
    return [
        None if image is None else _rgb_chw(torch.as_tensor(image, device=device))
        for image in images
    ]


def _rgb_chw(image):
    """An ``(h, w)``, ``(h, w, 1)``, ``(h, w, 3)`` or ``(h, w, 4)`` image as ``(3, h, w)``."""
    if image.ndim == 2:
        image = image[..., None]
    if image.shape[-1] == 1:
        image = image.expand(-1, -1, 3)
    return image[..., :3].permute(2, 0, 1)


@functools.cache
def _nvimgcodec_session(device_index: int):
    """One nvImageCodec decoder per device and process, built on first use.

    It parallelizes a batch internally, so the stage's in-flight calls take turns at it
    rather than each building their own, under one lock because its thread-safety is not
    documented. The parameters ask for RGB under whichever name this release uses and leave
    EXIF orientation off, which is what the engine's decoder does.

    Returns:
        ``(decoder, params, lock, takes_stream)``.
    """
    import inspect
    import threading

    from nvidia import nvimgcodec

    spec = next(
        (
            getattr(nvimgcodec.ColorSpec, n)
            for n in ("RGB", "SRGB")
            if hasattr(nvimgcodec.ColorSpec, n)
        ),
        None,
    )
    kwargs = {} if spec is None else {"color_spec": spec}
    try:
        params = nvimgcodec.DecodeParams(apply_exif_orientation=False, **kwargs)
    except TypeError:
        params = nvimgcodec.DecodeParams(**kwargs)
    try:
        decoder = nvimgcodec.Decoder(device_id=device_index)
    except TypeError:
        decoder = nvimgcodec.Decoder()
    try:
        takes_stream = "cuda_stream" in str(inspect.signature(decoder.decode))
    except (TypeError, ValueError):
        takes_stream = "cuda_stream" in (getattr(decoder.decode, "__doc__", "") or "")
    return decoder, params, threading.Lock(), takes_stream


def _resize_into(out, positions: list[int], images, height: int, width: int) -> None:
    """Resize decoded ``(3, h, w)`` images into `out` at `positions`, one call per size."""
    import torch
    import torch.nn.functional as F

    by_size: dict[tuple[int, int], list[int]] = {}
    for k, image in enumerate(images):
        by_size.setdefault((int(image.shape[-2]), int(image.shape[-1])), []).append(k)
    for (h, w), members in by_size.items():
        pixels = torch.stack([images[k] for k in members])
        if (h, w) != (height, width):
            pixels = F.interpolate(
                pixels.float(),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            pixels = pixels.round_().clamp_(0, 255).to(torch.uint8)
        index = torch.as_tensor([positions[k] for k in members], device=out.device)
        out[index] = pixels.permute(0, 2, 3, 1)


def hardware_decode_confirmed() -> bool | None:
    """Whether the device's fixed-function decoders are actually doing work.

    The check to run once after a decode stage has started, because *asking* for a device
    decode and *getting* one are different events. A torchvision build without nvJPEG, a codec
    NVDEC does not implement, and a driver too old for the path all produce identical pixels
    arriving the slow way, with nothing in the pipeline's own timings to say which happened.

    Returns:
        True when NVDEC or NVJPG reported activity, False when the counters were readable and
        idle, and `None` when the part publishes no engine counters at all — which is not
        evidence either way and must not be reported as a failure.
    """
    try:
        from batcher._internal.hardware.telemetry.engines import device_engines

        readings = device_engines()
    except Exception:
        return None
    if not any(r.readable for r in readings):
        return None
    return any(r.decoder > 0.0 or r.jpeg > 0.0 for r in readings)


def transfer_saving_ratio(width: int, height: int, compressed_bytes: int) -> float:
    """How much less the bus carries when the decode happens on the device.

    The number that justifies the whole module, computed from the actual image geometry rather
    than asserted. A caller sizing a multimodal stage should look at this before deciding
    whether the extra dependency is worth taking on: below about 3x it rarely is, and above
    10x it usually decides whether the stage is transfer-bound.

    Args:
        width: Decoded image width in pixels.
        height: Decoded image height in pixels.
        compressed_bytes: Size of the encoded payload.

    Returns:
        Decoded bytes divided by compressed bytes, so `12.0` means the host path moves twelve
        times as much across PCIe. `0.0` when either figure is missing, rather than a guess.
    """
    if width <= 0 or height <= 0 or compressed_bytes <= 0:
        return 0.0
    return (width * height * _RGB_BYTES_PER_PIXEL) / compressed_bytes
