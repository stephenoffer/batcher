"""Drive `InferencePool` into a genuine CUDA out-of-memory on one device, and check what it learns.

The pool's out-of-memory handling is tested in CI against a fake worker that raises an
out-of-memory error by message. That never reaches what a device decides: whether torch's
allocator calls the failure fragmentation or size (`classify_oom`), whether releasing the cache
lets a smaller batch run, and what `torch.cuda` reports as reserved when the first attempt fails.
This runs one Ray task on a GPU node. A worker holds a 1 GiB "model" and allocates
``rows * per_row`` bytes of device memory per call, with ``per_row`` set so that five rows fit
and six do not.

Checked, and printed as JSON:

* every input row comes back, in order;
* the pool descends once and never fails again at the limit it found (I2, I3);
* the ladder's event has a fit below its failure, and a reserved reading at least the model.

Usage, on a GPU shape:
    python benchmarks/cluster/anyscale/submit.py --name oom-ladder --shape gpu4small \\
        --step "sh python benchmarks/cluster/anyscale/inference_oom_ladder.py"
"""

from __future__ import annotations

import json
import sys

import ray


@ray.remote(num_gpus=1)
def _ladder() -> dict:
    import pyarrow as pa
    import torch

    from batcher.ml.inference import InferencePool

    model = torch.empty(1 << 30, dtype=torch.uint8, device="cuda")  # held for the whole run
    free, _total = torch.cuda.mem_get_info()
    per_row = int(free * 0.9) // 5
    calls: list[tuple[int, bool]] = []

    def worker(batch: pa.RecordBatch) -> pa.RecordBatch:
        try:
            scratch = torch.empty(batch.num_rows * per_row, dtype=torch.uint8, device="cuda")
        except torch.cuda.OutOfMemoryError:
            calls.append((batch.num_rows, False))
            raise
        scratch[0] = 1
        del scratch
        calls.append((batch.num_rows, True))
        return batch

    pool = InferencePool(
        lambda: worker,
        num_workers=1,
        max_inflight=1,
        prefetch=0,
        objective="throughput",
        target_batch_rows=16,
        vram_sampler=lambda: None,
    )
    events = []
    note = pool._note_oom

    def recorded(event):
        events.append(event)
        note(event)

    pool._note_oom = recorded
    inputs = [pa.record_batch({"x": list(range(i * 16, i * 16 + 16))}) for i in range(8)]
    out = list(pool.run(inputs))
    rows = [v for b in out for v in b.column("x").to_pylist()]
    del model
    return {
        "device": torch.cuda.get_device_name(),
        "per_row_bytes": per_row,
        "calls": calls,
        "events": [
            {
                "rows": e.rows,
                "failed": e.failed,
                "fit": e.fit,
                "retry_ms": round(e.retry_ms, 1),
                "reserved_bytes": e.reserved_bytes,
            }
            for e in events
        ],
        "rows_in_order": rows == list(range(128)),
    }


def _verdict(report: dict) -> list[str]:
    """What the report shows went wrong; empty when every check holds."""
    problems = []
    if not report["rows_in_order"]:
        problems.append("rows were lost, duplicated or reordered")
    events = report["events"]
    if len(events) != 1:
        problems.append(f"expected one ladder, saw {len(events)}")
    elif events[0]["fit"] is None or events[0]["fit"] >= events[0]["failed"]:
        problems.append(f"the ladder found no fit below its failure: {events[0]}")
    elif (events[0]["reserved_bytes"] or 0) < 1 << 30:
        problems.append(f"the reserved reading missed the 1 GiB model: {events[0]}")
    done = 0
    for i, (rows, ran) in enumerate(report["calls"]):
        done += rows if ran else 0
        if done >= 16:
            later = report["calls"][i + 1 :]
            failed = [c for c in later if not c[1]]
            if failed:
                problems.append(f"failed again after the first ladder: {failed}")
            break
    return problems


def main() -> int:
    from batcher.dist.executors.ray_runtime import _ensure_ray

    # Batcher's own bring-up rather than a bare `ray.init`: it ships the driver's package to
    # the workers (`py_modules`), without which the task cannot import `batcher` at all.
    _ensure_ray(1)
    if ray.cluster_resources().get("GPU", 0) < 1:
        print("no GPU in this cluster", file=sys.stderr)
        return 2
    report = ray.get(_ladder.remote())
    report["problems"] = _verdict(report)
    print(json.dumps(report, indent=2))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
