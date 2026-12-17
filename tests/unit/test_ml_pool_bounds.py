"""Every batch an `InferencePool` dispatches is inside its bounds, from the first one on (I1).

The pool built its batcher from `target_batch_rows` before it built a controller, so the
first batches ignored `max_batch_rows`, `min_batch_rows` and a learned seed alike, and the
fixed-size mode ignored the bounds for the whole run. An out-of-memory set a lasting ceiling
only under the throughput objective: the fixed mode never lowered its size, and the latency
mode's next update put back a size near the one that had just failed.

One 64-row input batch is drained in a single pass at whatever target the batcher starts
from, so these runs show the starting target exactly, with no timing involved.
"""

from __future__ import annotations

import threading

import pyarrow as pa
import pytest

from batcher._internal.errors import PlanError
from batcher.metadata.hardware_scope import scoped
from batcher.ml.autobatch import _LEARN_NS
from batcher.ml.inference import InferencePool

MODES = {
    "fixed": {},
    "latency": {"target_latency_ms": 5.0},
    "throughput": {"objective": "throughput"},
}


def _rows(n: int, start: int = 0) -> pa.RecordBatch:
    return pa.record_batch({"x": pa.array(range(start, start + n), pa.int64())})


def _values(out: list[pa.RecordBatch]) -> list[int]:
    return pa.Table.from_batches(out)["x"].to_pylist()


class _Worker:
    """Records the size of every batch it is handed, and fails any larger than `fits`."""

    def __init__(self, fits: int | None = None) -> None:
        self.sizes: list[int] = []
        self.failures = 0
        self._fits = fits
        self._lock = threading.Lock()

    def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        with self._lock:
            self.sizes.append(batch.num_rows)
            if self._fits is not None and batch.num_rows > self._fits:
                self.failures += 1
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return batch


class _Hub:
    def __init__(self, stored: dict) -> None:
        self._s = dict(stored)

    def get_keyed_param(self, ns: str, sig: str):
        return self._s.get((ns, sig))

    def update_keyed_param(self, ns: str, sig: str, fn) -> None:
        self._s[(ns, sig)] = fn(self._s.get((ns, sig)))


@pytest.mark.parametrize("mode", MODES)
def test_no_batch_exceeds_max_batch_rows(mode):
    worker = _Worker()
    pool = InferencePool(
        lambda: worker, num_workers=1, target_batch_rows=16, max_batch_rows=4, **MODES[mode]
    )
    out = list(pool.run([_rows(64)]))
    assert _values(out) == list(range(64))
    assert worker.sizes == [4] * 16


@pytest.mark.parametrize("mode", MODES)
def test_no_batch_falls_below_min_batch_rows(mode):
    worker = _Worker()
    pool = InferencePool(
        lambda: worker, num_workers=1, target_batch_rows=2, min_batch_rows=8, **MODES[mode]
    )
    out = list(pool.run([_rows(64)]))
    assert _values(out) == list(range(64))
    assert worker.sizes == [8] * 8


def test_a_learned_seed_governs_the_first_submission():
    hub = _Hub({(scoped(_LEARN_NS), "embed-job"): {"size": 4}})
    worker = _Worker()
    pool = InferencePool(
        lambda: worker,
        num_workers=1,
        target_batch_rows=16,
        objective="throughput",
        learned_hub=hub,
        learned_signature="embed-job",
    )
    out = list(pool.run([_rows(64)]))
    assert _values(out) == list(range(64))
    assert worker.sizes[0] == 4
    assert worker.sizes == [4] * 16


@pytest.mark.parametrize("mode", MODES)
def test_an_out_of_memory_ceiling_holds_for_the_rest_of_the_run(mode):
    # The worker fits 4 rows. With one batch in flight, the first two 16-row batches are cut
    # before any failure is reported, and each fails three times on the way down (16, 8, 8).
    # Every batch cut after that must fit. Without a lasting ceiling all 16 batches fail.
    # The throughput objective already kept one and passes this unchanged.
    worker = _Worker(fits=4)
    pool = InferencePool(
        lambda: worker, num_workers=1, max_inflight=1, target_batch_rows=16, **MODES[mode]
    )
    out = list(pool.run(_rows(1, i) for i in range(256)))
    assert _values(out) == list(range(256))
    assert worker.failures <= 8


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(("low", "high"), [(8, 4), (0, 4)])
def test_bounds_that_cannot_hold_are_refused(mode, low, high):
    with pytest.raises(PlanError, match="min_batch_rows"):
        InferencePool(lambda: _Worker(), min_batch_rows=low, max_batch_rows=high, **MODES[mode])
