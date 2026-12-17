"""GPU image inference against Ray Data, with the decode on the host or on the device.

The workload every image-inference guide is written around: JPEG bytes in Parquet, decode,
resize to 224, normalize, ResNet-50 on every GPU in the cluster. Four arms, each scoring the
same shards with the same model class at the same precision:

- ``ray``: Ray Data as its guides write it. A CPU ``map_batches`` decodes and resizes with
  PIL, and a GPU actor pool runs the model.
- ``batcher-udf``: Batcher running that same PIL function as its CPU stage. Identical input
  pixels to ``ray``, so the two differ only in scheduling and their predictions must agree
  exactly.
- ``batcher``: Batcher as its own docs write it, and its default. ``.image.to_tensor(224,
  224)`` beneath the model stage, decoded by the engine on the host, streamed per chunk.
- ``batcher-gpu``: the same with ``device="gpu"``, so each GPU stage decodes every JPEG on its
  own device.
- ``batcher-auto``: the same with ``device="auto"``, so each GPU stage decodes on its device
  or its host cores, whichever it measures faster, and remembers the answer for the next run.
- ``daft``: Daft as its docs write it. ``decode_image`` and ``resize`` in its native kernels,
  then the model as a GPU UDF with one actor per device. It runs last on purpose: Daft's Ray
  runner keeps its actors, devices included, for the life of the process.

**The model runs in half precision in every arm, by its own hand**, and opts out of Batcher's
automatic mixed precision (`batcher_autocast = False`). Otherwise Batcher's default autocast
would be measured against Ray Data's FP32 and the ratio would describe a precision choice.

Predictions are compared, not just counted. ``batcher-udf`` against ``ray`` must agree on
every image. The two engine-decode arms see pixels from other decoders (nvJPEG, or the
engine's own) and agree on most images rather than all, which is reported, not hidden.

Alongside wall time, a per-node probe samples GPU utilization, the JPEG-engine duty cycle
(non-zero only where the part has hardware JPEG decoders and the decode used them), and the
host CPU, which is where a device decode shows up as cores no longer spent.

Each GPU node writes its own copy of the corpus to local disk, at the path the driver lists,
so no shared mount sits in the measurement.

Run on a GPU cluster, from an environment carrying ray, torch and torchvision:

    python benchmarks/cluster/gpu_image_decode.py
    BENCH_DECODE_ARMS=batcher,ray BENCH_DECODE_COPIES=8 \
        python benchmarks/cluster/gpu_image_decode.py
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import functools
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
from _ray_env import init_batcher_ray, with_timeout

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from envinfo import machine_fingerprint, require_release_build

print = functools.partial(print, flush=True)

_HW = 224
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)
#: Ray's public example bucket: imagenette, full-size ImageNet photographs (~110 KB JPEGs).
_CORPUS = "air-example-data-2/imagenette2/train"
_ARMS = ("ray", "batcher-udf", "batcher", "batcher-gpu", "batcher-auto", "daft")


def _cfg() -> dict:
    return {
        "arms": [a for a in os.environ.get("BENCH_DECODE_ARMS", ",".join(_ARMS)).split(",") if a],
        "copies": int(os.environ.get("BENCH_DECODE_COPIES", "8")),
        "rows_per_shard": int(os.environ.get("BENCH_DECODE_SHARD_ROWS", "512")),
        "batch": int(os.environ.get("BENCH_DECODE_BATCH", "256")),
        "dir": os.environ.get("BENCH_DECODE_DIR", "/mnt/local_storage/gpu_image_decode"),
        "runs": int(os.environ.get("BENCH_RUNS", "2")),
        "timeout": float(os.environ.get("BENCH_ENGINE_TIMEOUT", "1800")),
    }


# --------------------------------------------------------------------------- corpus
def _photos() -> list[bytes]:
    """Every JPEG of the imagenette train split, read with anonymous S3 access."""
    from pyarrow import fs

    s3 = fs.S3FileSystem(anonymous=True, region="us-west-2")
    infos = s3.get_file_info(fs.FileSelector(_CORPUS, recursive=True))
    paths = sorted(i.path for i in infos if i.type == fs.FileType.File and i.path.endswith(".JPEG"))

    def read(path: str) -> bytes:
        with s3.open_input_stream(path) as f:
            return f.read()

    with concurrent.futures.ThreadPoolExecutor(64) as pool:
        return list(pool.map(read, paths))


def write_corpus(directory: str, copies: int, rows_per_shard: int) -> str:
    """Write the photos `copies` times over as Parquet shards of `(id, jpeg)`.

    Deterministic, so every node that runs it writes the same files at the same path.
    """
    import pyarrow.parquet as pq

    if os.path.isdir(directory) and os.listdir(directory):
        return f"kept {directory}"
    os.makedirs(directory, exist_ok=True)
    photos = _photos()
    payload = [p for _ in range(copies) for p in photos]
    for s, lo in enumerate(range(0, len(payload), rows_per_shard)):
        hi = min(lo + rows_per_shard, len(payload))
        table = pa.table(
            {
                "id": pa.array(np.arange(lo, hi, dtype=np.int64)),
                "jpeg": pa.array(payload[lo:hi], pa.binary()),
            }
        )
        pq.write_table(table, os.path.join(directory, f"shard_{s:05d}.parquet"))
    size = sum(len(p) for p in payload) / 2**30
    return f"{len(payload)} photos ({len(photos)} distinct, {size:.2f} GiB) -> {directory}"


# --------------------------------------------------------------------------- the stages
def pil_decode(batch: pa.RecordBatch) -> dict:
    """JPEG bytes to ``(B, 224, 224, 3)`` uint8 with PIL: what the Ray Data guides use."""
    from PIL import Image

    jpegs = batch.column("jpeg").to_pylist()
    out = np.empty((len(jpegs), _HW, _HW, 3), dtype=np.uint8)
    for i, data in enumerate(jpegs):
        image = Image.open(io.BytesIO(data)).convert("RGB")
        out[i] = np.asarray(image.resize((_HW, _HW), Image.BILINEAR))
    return {"id": batch.column("id").to_numpy(), "image": out}


class Classifier:
    """ResNet-50, half precision, ImageNet weights: the same in every arm.

    Takes ``image`` as ``(B, 224, 224, 3)`` uint8 in whatever container the engine hands it,
    NumPy or a tensor already on the device, and returns the top-1 class per row.
    """

    batcher_autocast = False  # the model chooses its precision; see the module docstring

    def __init__(self) -> None:
        import torch
        import torchvision

        self._torch = torch
        self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        except Exception:  # no route to the weights: seeded random ones still time the same
            torch.manual_seed(0)
            model = torchvision.models.resnet50(weights=None)
        dtype = torch.float16 if self._dev.type == "cuda" else torch.float32
        self._model = model.to(self._dev, dtype=dtype).eval()
        self._dtype = dtype
        shape = (1, 3, 1, 1)
        self._mean = torch.tensor(_MEAN, device=self._dev, dtype=dtype).view(shape) * 255
        self._std = torch.tensor(_STD, device=self._dev, dtype=dtype).view(shape) * 255

    def __call__(self, batch) -> dict:
        torch = self._torch
        image = batch["image"]
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.ascontiguousarray(image))
        ids = batch["id"]
        ids = ids.cpu().numpy() if isinstance(ids, torch.Tensor) else np.asarray(ids)
        with torch.inference_mode():
            x = image.to(self._dev, non_blocking=True).permute(0, 3, 1, 2).to(self._dtype)
            x = (x - self._mean) / self._std
            pred = self._model(x).argmax(1).cpu().numpy()
        return {"id": ids, "pred": pred}


class WhereDecoded:
    """Reports the device each batch's image tensor arrived on, one row per batch."""

    batcher_autocast = False

    def __call__(self, batch) -> dict:
        image = batch["image"]
        device = str(image.device) if hasattr(image, "device") else "host"
        return {"device": np.array([device]), "rows": np.array([len(image)])}


def placement(cfg: dict) -> dict[str, int]:
    """Images per device the ``batcher-gpu`` arm's model was handed, over the first shards."""
    import batcher as bt
    from batcher import col

    shards = sorted(Path(cfg["dir"]).glob("*.parquet"))[: 4 * _gpus()]
    scored = (
        bt.read.parquet([str(p) for p in shards])
        .with_columns(image=col("jpeg").image.to_tensor(_HW, _HW, device="gpu"))
        .map_batches(
            WhereDecoded,
            output_columns=["device", "rows"],
            batch_format="torch",
            num_gpus=1,
            concurrency=_gpus(),
            batch_size=cfg["batch"],
        )
    )
    out = scored.collect(distributed=True).to_pydict()
    counts: dict[str, int] = {}
    for device, rows in zip(out["device"], out["rows"], strict=True):
        counts[device] = counts.get(device, 0) + int(rows)
    return counts


# --------------------------------------------------------------------------- the arms
def batcher_thunk(arm: str, cfg: dict):
    import batcher as bt
    from batcher import col

    ds = bt.read.parquet(f"{cfg['dir']}/*.parquet")
    if arm == "batcher-udf":
        ds = ds.map_batches(pil_decode, output_columns=["id", "image"])
        fmt = "numpy"
    else:
        device = {"batcher-gpu": "gpu", "batcher-auto": "auto"}.get(arm, "cpu")
        ds = ds.with_columns(image=col("jpeg").image.to_tensor(_HW, _HW, device=device))
        fmt = "torch"
    scored = ds.map_batches(
        Classifier,
        output_columns=["id", "pred"],
        batch_format=fmt,
        num_gpus=1,
        concurrency=_gpus(),
        batch_size=cfg["batch"],
    )
    return lambda: _signature(scored.collect(distributed=True))


def ray_thunk(cfg: dict):
    import ray.data as rd

    ds = (
        rd.read_parquet(cfg["dir"])
        .map_batches(pil_decode, batch_format="pyarrow", batch_size=cfg["batch"], num_cpus=1)
        .map_batches(
            Classifier,
            batch_format="numpy",
            batch_size=cfg["batch"],
            num_gpus=1,
            num_cpus=0,
            concurrency=_gpus(),
        )
    )

    def run():
        # Ray Data's pyarrow batches are Tables, not RecordBatches.
        tables = [t for t in ds.iter_batches(batch_format="pyarrow", batch_size=None) if t.num_rows]
        return _signature(pa.concat_tables(tables))

    return run


def _write_on_every_node(cfg: dict) -> list[str]:
    """The same corpus on each GPU node's local disk, at the path the driver lists.

    Every engine plans on the driver and reads on the workers, so the files must exist at
    one path everywhere. A local copy per node keeps a shared mount's bandwidth, which an
    earlier entry measured at 0.9 GiB/s, out of a measurement about decode placement.
    """
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    write = ray.remote(num_cpus=0)(write_corpus)
    nodes = [n for n in ray.nodes() if n.get("Alive") and n["Resources"].get("GPU")]
    refs = [
        write.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False)
        ).remote(cfg["dir"], cfg["copies"], cfg["rows_per_shard"])
        for n in nodes
    ]
    return ray.get(refs)


def daft_thunk(cfg: dict):
    import daft

    with contextlib.suppress(Exception):
        daft.set_runner_ray(noop_if_initialized=True)

    @daft.udf(return_dtype=daft.DataType.int64(), num_gpus=1, batch_size=cfg["batch"])
    class DaftClassifier:
        def __init__(self) -> None:
            self._model = Classifier()

        def __call__(self, images):
            pixels = np.stack([np.asarray(x) for x in images.to_pylist()])
            return self._model({"image": pixels, "id": np.zeros(len(pixels))})["pred"]

    score = DaftClassifier.with_concurrency(_gpus())

    def run():
        df = daft.read_parquet(f"{cfg['dir']}/*.parquet")
        df = df.with_column("image", daft.col("jpeg").decode_image(mode="RGB").resize(_HW, _HW))
        df = df.with_column("pred", score(daft.col("image")))
        return _signature(df.select("id", "pred").to_arrow())

    return run


def _gpus() -> int:
    import ray

    return max(1, int(ray.cluster_resources().get("GPU", 1)))


def _signature(table) -> dict:
    table = table if isinstance(table, pa.Table) else pa.Table.from_batches(table)
    ids = table.column("id").to_numpy()
    preds = table.column("pred").to_numpy()
    return {"rows": table.num_rows, "preds": dict(zip(ids.tolist(), preds.tolist(), strict=True))}


def _agreement(a: dict, b: dict) -> float:
    common = a["preds"].keys() & b["preds"].keys()
    return sum(a["preds"][k] == b["preds"][k] for k in common) / max(1, len(common))


# --------------------------------------------------------------------------- the probe
def _probe_class():
    import ray

    @ray.remote(num_cpus=0)
    class NodeProbe:
        """Samples GPU utilization, the JPEG engines and host CPU on one node."""

        def __init__(self) -> None:
            self._rows: list[tuple[float, float, float]] = []
            self._on = False

        def ready(self) -> bool:
            return True

        def start(self, every: float) -> None:
            import threading

            import psutil

            self._rows, self._on = [], True
            psutil.cpu_percent(None)

            def loop() -> None:
                while self._on:
                    time.sleep(every)
                    self._rows.append((*_gpu_and_jpeg(), psutil.cpu_percent(None)))

            threading.Thread(target=loop, daemon=True).start()

        def stop(self) -> list[tuple[float, float, float]]:
            self._on = False
            return self._rows

    return NodeProbe


def _gpu_and_jpeg() -> tuple[float, float]:
    """Mean GPU busy % and the highest JPEG-engine duty % across this node's devices."""
    try:
        import pynvml

        from batcher._internal.hardware.telemetry.engines import device_engines

        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        busy = [
            float(pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(i)).gpu)
            for i in range(count)
        ]
        jpeg = max((r.jpeg for r in device_engines()), default=0.0) * 100
        return (sum(busy) / len(busy) if busy else 0.0), jpeg
    except Exception:
        return 0.0, 0.0


class ClusterProbe:
    def __init__(self) -> None:
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        probe = _probe_class()
        nodes = [n for n in ray.nodes() if n.get("Alive") and n["Resources"].get("GPU")]
        self._probes = [
            probe.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False)
            ).remote()
            for n in nodes
        ]
        ray.get([p.ready.remote() for p in self._probes])

    def start(self) -> None:
        import ray

        ray.get([p.start.remote(0.5) for p in self._probes])

    def stop(self) -> dict:
        import ray

        rows = [r for rs in ray.get([p.stop.remote() for p in self._probes]) for r in rs]
        if not rows:
            return {}
        gpu, jpeg, cpu = (np.array(c) for c in zip(*rows, strict=True))
        return {"gpu": gpu.mean(), "jpeg": jpeg.max(), "cpu": cpu.mean()}

    def close(self) -> None:
        import ray

        for p in self._probes:
            ray.kill(p)


class ActorCensus:
    """The most live actors of each class seen while a run is in flight.

    A pipeline's pool sizes are the engine's choice and are not in its result, so they are
    read off the cluster: how many producers and how many model actors an arm actually ran
    with is the first thing to know when one arm is slower than another.
    """

    def __init__(self) -> None:
        import threading

        self._seen: dict[str, int] = {}
        self._on = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        from collections import Counter

        from ray.util.state import list_actors

        while self._on:
            with contextlib.suppress(Exception):
                live = list_actors(filters=[("state", "=", "ALIVE")], limit=10_000)
                for name, count in Counter(a.class_name for a in live).items():
                    self._seen[name] = max(self._seen.get(name, 0), count)
            time.sleep(2.0)

    def stop(self) -> dict[str, int]:
        self._on = False
        self._thread.join(timeout=5)
        return dict(sorted(self._seen.items()))


# --------------------------------------------------------------------------- driver
def _release_batcher() -> None:
    with contextlib.suppress(Exception):
        from batcher.dist.executors.map import release_inference_pools

        release_inference_pools()
    with contextlib.suppress(Exception):
        from batcher.dist.fleet import release_session_fleet

        release_session_fleet()


def bench(cfg: dict, n: int) -> dict:
    out: dict = {}
    for arm in cfg["arms"]:
        build = {"ray": ray_thunk, "daft": daft_thunk}.get(arm) or functools.partial(
            batcher_thunk, arm
        )
        probe = None
        try:
            run = with_timeout(build(cfg), cfg["timeout"])
            started = time.perf_counter()
            sig = run()  # warm: model load, weight download, pool spawn
            print(f"  [{arm}] warm run {time.perf_counter() - started:.1f}s rows={sig['rows']}")
            probe = ClusterProbe()
            best, load = float("inf"), {}
            for i in range(cfg["runs"]):
                if i == 0:
                    probe.start()
                    census = ActorCensus()
                t0 = time.perf_counter()
                sig = run()
                dt = time.perf_counter() - t0
                if i == 0:
                    load = probe.stop()
                    print(f"  [{arm}] actors: {census.stop()}")
                best = min(best, dt)
                print(f"  [{arm}] run {i}: {dt:.2f}s ({n / dt:.0f} img/s)")
                if arm == "batcher-auto":
                    print(f"  [{arm}] learned after run {i}: {_learned_placement()}")
            out[arm] = {"s": best, "sig": sig, "load": load}
        except Exception as exc:
            out[arm] = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"  [{arm}] ERROR {out[arm]['error']}")
        finally:
            if probe is not None:
                probe.close()
            if arm.startswith("batcher"):
                _release_batcher()
    return out


def _learned_placement() -> str:
    """What ``device="auto"`` has saved on this cluster: rows a second per placement, per class."""
    from ray.experimental import internal_kv

    entries = []
    for key in internal_kv._internal_kv_list("ml.image_decode"):
        scope = key.decode().split("/", 1)[0]
        entries.append(f"{scope} {internal_kv._internal_kv_get(key).decode()}")
    return "; ".join(entries) or "nothing"


def main() -> int:
    require_release_build()  # a dev-profile engine is 8-60x slower; refuse to time one
    print(machine_fingerprint())
    cfg = _cfg()
    # A diagnostic pin on "auto" (`BATCHER_IMAGE_DECODE_PIN`) has to reach the workers.
    init_batcher_ray(forward=("BATCHER_IMAGE_DECODE_PIN",))
    import pyarrow.parquet as pq
    import ray

    print("corpus:", write_corpus(cfg["dir"], cfg["copies"], cfg["rows_per_shard"]))
    print("on every GPU node:", _write_on_every_node(cfg))
    shards = sorted(f for f in os.listdir(cfg["dir"]) if f.endswith(".parquet"))
    n = sum(pq.read_metadata(os.path.join(cfg["dir"], f)).num_rows for f in shards)
    gpu_nodes = [x for x in ray.nodes() if x.get("Alive") and x["Resources"].get("GPU")]
    cpus = sum(x["Resources"].get("CPU", 0) for x in gpu_nodes)
    print(f"cluster: {_gpus()} GPU on {len(gpu_nodes)} nodes, {cpus:.0f} CPU on those nodes")
    print(f"corpus: {n} images in {len(shards)} shards; batch {cfg['batch']}\n")
    if "batcher-gpu" in cfg["arms"]:
        try:
            print(f"placement of the batcher-gpu arm's images: {placement(cfg)}")
        except Exception as exc:
            print(f"placement check failed: {type(exc).__name__}: {exc}")
        _release_batcher()
    res = bench(cfg, n)
    print(f"\n{'arm':<14}{'time_s':>8}{'img/s':>8}{'gpu%':>7}{'jpeg%':>7}{'cpu%':>7}  vs ray")
    ray_s = res.get("ray", {}).get("s")
    for arm in cfg["arms"]:
        r = res[arm]
        if "error" in r:
            print(f"{arm:<14}{r['error']}")
            continue
        load = r["load"]
        ratio = f"{ray_s / r['s']:.2f}x" if ray_s else "-"
        print(
            f"{arm:<14}{r['s']:>8.2f}{n / r['s']:>8.0f}{load.get('gpu', 0):>7.0f}"
            f"{load.get('jpeg', 0):>7.0f}{load.get('cpu', 0):>7.0f}  {ratio}"
        )
    base = res.get("ray", {}).get("sig") or res.get("batcher-udf", {}).get("sig")
    for arm in cfg["arms"]:
        sig = res[arm].get("sig")
        if sig and base and sig is not base:
            print(f"agreement {arm} vs pil-decoded: {_agreement(sig, base):.2%} rows={sig['rows']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
