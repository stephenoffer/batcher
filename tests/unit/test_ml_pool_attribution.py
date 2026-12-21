"""Each completion is credited to the batch it was sent as, or to nothing (I4).

With several batches in flight, a batch cut at one size could finish after the controller had
moved to another, and was then credited to the new size. The pool also measured throughput by
the rows a worker *returned*, so a model that filters its output read as half as fast as it
ran, and the final, short remainder of a stream was fed in as a sample of the full size.

These run a throughput pool under randomized completion order, with every batch reporting the
same latency, so the rows a sample was credited with can be read back from the throughput the
controller received.
"""

from __future__ import annotations

import random
import time

import pyarrow as pa
import pytest

from batcher.ml.inference import InferencePool
from batcher.ml.inference import pool as pool_module

pytestmark = pytest.mark.unit

_LATENCY_MS = 10.0


def _run(monkeypatch, *, seed: int, workers: int, inflight: int, keep_every: int, total: int):
    """Run `total` rows; return (rows each sample was credited with, size held then), rows sent."""
    rng = random.Random(seed)
    sent: list[tuple[int, int]] = []  # (first value, rows) of each batch a worker received

    def run_with_retry(worker, batch, on_oom, *, batch_id):
        sent.append((batch.column("x")[0].as_py(), batch.num_rows))
        time.sleep(rng.uniform(0.0, 0.004))  # completions land out of order
        return worker(batch), _LATENCY_MS

    monkeypatch.setattr(pool_module, "_run_with_oom_retry", run_with_retry)

    def worker(batch: pa.RecordBatch) -> pa.RecordBatch:
        keep = pa.array([v % keep_every == 0 for v in batch.column("x").to_pylist()])
        return batch.filter(keep)

    pool = InferencePool(
        lambda: worker,
        num_workers=workers,
        max_inflight=inflight,
        prefetch=0,
        objective="throughput",
        target_batch_rows=8,
        vram_sampler=lambda: None,
    )
    ctl = pool._throughput_ctl
    update = ctl.update
    credited: list[tuple[int, int]] = []

    def recorded(throughput, vram=None):
        credited.append((round(throughput * _LATENCY_MS / 1000.0), ctl.current()))
        return update(throughput, vram)

    monkeypatch.setattr(ctl, "update", recorded)
    inputs = [
        pa.record_batch({"x": pa.array(range(i, i + 10), pa.int64())}) for i in range(0, total, 10)
    ]
    out = [v for b in pool.run(inputs) for v in b.column("x").to_pylist()]
    assert out == list(range(0, total, keep_every))
    return credited, [rows for _first, rows in sorted(sent)]


@pytest.mark.parametrize("seed", range(6))
def test_a_sample_is_the_rows_sent_at_the_size_still_held(monkeypatch, seed):
    credited, sent = _run(monkeypatch, seed=seed, workers=4, inflight=8, keep_every=2, total=100)
    assert sum(sent) == 100
    assert credited, "nothing reached the controller, so the rule was never exercised"
    for rows, held in credited:
        # The rows the batch was sent with, not the half the worker returned, and a batch cut
        # at the size the controller holds now rather than one it has since moved from.
        assert rows == held, f"credited {rows} rows while the controller held {held}"
    # Control: some whole batch went uncredited, so the refusal itself was exercised. Every
    # batch but the last is a whole cut here, and before the fix every one of them was fed.
    assert len(credited) < len(sent) - 1


def test_the_short_remainder_of_a_stream_is_not_a_sample(monkeypatch):
    # One batch in flight, so each is cut at the size its predecessor's sample chose and none
    # is ever stale: the only batch left out is the remainder.
    credited, sent = _run(monkeypatch, seed=0, workers=1, inflight=1, keep_every=1, total=70)
    assert sent[-1] < sent[-2], f"the stream ended on a whole cut, nothing to test: {sent}"
    assert [rows for rows, _held in credited] == sent[:-1]
