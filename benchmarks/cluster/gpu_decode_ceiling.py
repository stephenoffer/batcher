"""What one GPU node can do at each step of an image-inference pipeline, measured alone.

`gpu_image_decode.py` reports what the pipelines achieve. This reports what the pieces they
are made of can achieve, one at a time, on one GPU node and one batch of the same photographs:
the device decode (torchvision's nvJPEG path, then the full `device_stage` decode and resize),
the engine's host decode across the node's cores, PIL on one core, and a half-precision
ResNet-50 forward over the decoded batch. A pipeline slower than the slowest of these is
losing time between them, and one at the slowest of them is done.

Run on a GPU cluster whose nodes carry the `gpu_image_decode.py` corpus:

    python benchmarks/cluster/gpu_decode_ceiling.py
"""

from __future__ import annotations

import functools
import io
import os
import sys
import time
from pathlib import Path

from _ray_env import init_batcher_ray

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envinfo import machine_fingerprint, require_release_build

print = functools.partial(print, flush=True)

_DIR = os.environ.get("BENCH_DECODE_DIR", "/mnt/local_storage/gpu_image_decode")
_BATCH = int(os.environ.get("BENCH_DECODE_BATCH", "256"))
_REPEATS = 5


def _best(fn, repeats: int = _REPEATS) -> float:
    """The fastest of `repeats` calls of `fn` after one warm call, in seconds."""
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def ceilings(directory: str, batch: int) -> dict[str, float]:
    """Images per second for each step, on this node, over the first `batch` photos."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch
    import torchvision

    from batcher import col
    from batcher.ml.decode import device_stage
    from batcher.ml.decode.accelerated import DecodeBackend, decode_resize_jpegs, jpeg_rows

    shard = sorted(Path(directory).glob("*.parquet"))[0]
    column = pq.read_table(shard, columns=["jpeg"]).column("jpeg").combine_chunks()[:batch]
    rows = jpeg_rows(column)
    out: dict[str, float] = {"images": float(len(column))}
    sync = torch.cuda.synchronize

    def device_decode() -> None:
        decode_resize_jpegs(column, rows, 224, 224, "cuda")
        sync()

    out["device decode+resize"] = len(column) / _best(device_decode)

    payloads = [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in column.to_pylist()]

    def nvjpeg_only() -> None:
        torchvision.io.decode_jpeg(payloads, device="cuda")
        sync()

    out["nvjpeg decode only"] = len(column) / _best(nvjpeg_only)
    out.update(_nvimgcodec(column.to_pylist()))

    expr = col("bytes").image.to_tensor(224, 224)
    decoder = device_stage.BatchDecoder(
        (device_stage.ImageColumn("bytes", "bytes", None, device_stage._over(expr, "bytes")),),
        DecodeBackend(name="torchvision", device="cuda", batched=True),
    )
    as_batch = pa.RecordBatch.from_arrays([column], names=["bytes"])

    def stage_decode() -> None:
        decoder.present(as_batch, "torch")
        sync()

    out["device_stage present(torch)"] = len(column) / _best(stage_decode)
    out["engine host decode (all cores)"] = len(column) / _best(
        lambda: device_stage._engine_decode(column, device_stage._over(expr, "bytes"))
    )

    from PIL import Image

    blobs = column.to_pylist()[:32]

    def pil() -> None:
        for data in blobs:
            Image.open(io.BytesIO(data)).convert("RGB").resize((224, 224), Image.BILINEAR)

    out["PIL decode+resize (1 core)"] = len(blobs) / _best(pil, 3)

    model = torchvision.models.resnet50(weights=None).cuda().half().eval()
    x = torch.rand(len(column), 3, 224, 224, device="cuda").half()

    def forward() -> None:
        with torch.inference_mode():
            model(x).argmax(1)
        sync()

    out["resnet50 fp16 forward"] = len(column) / _best(forward)
    model = model.to(memory_format=torch.channels_last)
    x = x.to(memory_format=torch.channels_last)
    out["resnet50 fp16 channels_last"] = len(column) / _best(forward)
    out["cores"] = float(os.cpu_count() or 0)
    out["gpu"] = torch.cuda.get_device_name()
    return {k: (v if isinstance(v, str) else round(v, 1)) for k, v in out.items()}


def _nvimgcodec(blobs: list[bytes]) -> dict[str, float | str]:
    """NVIDIA nvImageCodec's batched decode of the same photos, where the package is installed.

    The candidate replacement for torchvision's path: it splits the work between host threads
    and the device and reaches the hardware JPEG engines on parts that have them.
    """
    import torch

    try:
        from nvidia import nvimgcodec

        decoder = nvimgcodec.Decoder()
        # The enum's spelling has moved between releases; take whichever RGB name this one has.
        spec = next(
            (
                getattr(nvimgcodec.ColorSpec, n)
                for n in ("RGB", "SRGB")
                if hasattr(nvimgcodec.ColorSpec, n)
            ),
            None,
        )
        params = (
            nvimgcodec.DecodeParams(color_spec=spec)
            if spec is not None
            else nvimgcodec.DecodeParams()
        )
        print(
            "nvimgcodec ColorSpec members:",
            [m for m in dir(nvimgcodec.ColorSpec) if not m.startswith("_")],
        )

        def decode() -> None:
            images = decoder.decode(blobs, params=params)
            [torch.as_tensor(image, device="cuda") for image in images]
            torch.cuda.synchronize()

        return {"nvimgcodec decode only": len(blobs) / _best(decode)}
    except Exception as exc:
        return {"nvimgcodec decode only": f"unavailable: {type(exc).__name__}: {exc}"[:200]}


def main() -> int:
    require_release_build()
    print(machine_fingerprint())
    init_batcher_ray()
    import ray

    probe = ray.remote(num_gpus=1, num_cpus=0)(ceilings)
    result = ray.get(probe.remote(_DIR, _BATCH))
    for key, value in result.items():
        print(f"{key:<34}{value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
