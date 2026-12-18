"""Every batch an `InferencePool` dispatches is inside its bounds, from the first one on (I1, I2).

The pool built its batcher from `target_batch_rows` before it built a controller, so the
first batches ignored `max_batch_rows`, `min_batch_rows` and a learned seed alike, and the
fixed-size mode ignored the bounds for the whole run. An out-of-memory set a lasting ceiling
only under the throughput objective: the fixed mode never lowered its size, and the latency
mode's next update put back a size near the one that had just failed.

A fixed size cuts every batch at its bounded target. The adaptive modes move the target once
results come back, so for them these assert the first batch and the bounds, not later sizes.

The pool also cut every batch its buffer held the moment an input arrived, before waiting for
a free slot (I2). A batch cut before an out-of-memory was then sent at the size that had just
failed, however long it waited. And it coalesced by rows alone, so a target sized for narrow
rows buffered and sent wide ones by the hundred megabytes.
"""

from __future__ import annotations

import itertools
import random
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
        self.nbytes: list[int] = []
        self.failures = 0
        self._fits = fits
        self._lock = threading.Lock()

    def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        with self._lock:
            self.sizes.append(batch.num_rows)
            self.nbytes.append(batch.nbytes)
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
    assert worker.sizes[0] == 8
    # Every batch but the last: the input's final rows are sent as they are, not padded.
    assert min(worker.sizes[:-1]) >= 8
    if mode == "fixed":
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


@pytest.mark.parametrize("mode", ["fixed", "latency"])
def test_after_an_out_of_memory_only_the_running_batch_exceeds_the_lowered_size(mode):
    # One 256-row input, one slot. The first 16-row batch fails on the way down (16, 8, 8) and
    # proves 4 fits. Every later batch is cut after that, so every one is 4. The old pool cut
    # all sixteen batches when the input arrived, so all sixteen were sent at 16 and failed.
    worker = _Worker(fits=4)
    pool = InferencePool(
        lambda: worker, num_workers=1, max_inflight=1, target_batch_rows=16, **MODES[mode]
    )
    out = list(pool.run([_rows(256)]))
    assert _values(out) == list(range(256))
    assert worker.sizes == [16, 8, 4, 4, 8, 4, 4] + [4] * 60


def test_after_an_out_of_memory_the_throughput_ceiling_applies_to_the_next_cut():
    # The throughput controller backs off by its own ratio, so the next size is not exactly 4;
    # what holds is that failures stop within a batch or two instead of recurring on all 16.
    worker = _Worker(fits=4)
    pool = InferencePool(
        lambda: worker, num_workers=1, max_inflight=1, target_batch_rows=16, objective="throughput"
    )
    out = list(pool.run([_rows(256)]))
    assert _values(out) == list(range(256))
    assert worker.failures <= 4


@pytest.mark.parametrize("mode", MODES)
def test_retargeting_from_other_threads_keeps_every_row_once_and_in_order(mode):
    # Worker threads move the target while the consumer cuts batches, as an out-of-memory
    # report does. Each cut must read the target once: rows must come back exactly once each,
    # in input order, whatever sizes they were cut at.
    sizes = [random.Random(7 + i).randint(1, 50) for i in range(200)]
    starts = list(itertools.accumulate([0, *sizes]))
    total = starts[-1]
    pool_box: list[InferencePool] = []

    def make_worker():
        def work(batch: pa.RecordBatch) -> pa.RecordBatch:
            pool_box[0]._batcher.set_target(1 + batch["x"][0].as_py() % 37)
            return batch

        return work

    pool = InferencePool(make_worker, num_workers=4, target_batch_rows=16, **MODES[mode])
    pool_box.append(pool)
    out = list(pool.run(_rows(n, start) for n, start in zip(sizes, starts, strict=False)))
    assert _values(out) == list(range(total))


def _wide(n: int, start: int = 0) -> pa.RecordBatch:
    blob = pa.array([b"\0" * 1024] * n, pa.binary())
    return pa.record_batch({"x": pa.array(range(start, start + n), pa.int64()), "blob": blob})


def test_a_batch_of_wide_rows_is_cut_by_bytes_before_it_reaches_the_row_target():
    worker = _Worker()
    pool = InferencePool(
        lambda: worker, num_workers=1, target_batch_rows=64, max_batch_bytes=8 * 1024
    )
    out = list(pool.run([_wide(64)]))
    assert _values(out) == list(range(64))
    assert max(worker.nbytes) <= 8 * 1024
    assert len(worker.sizes) > 1


def test_narrow_inputs_are_coalesced_only_up_to_the_byte_bound():
    # A thousand one-row inputs against a target of 1024 rows: by rows alone the pool held all
    # of them, about a megabyte, and sent one batch. By bytes it sends as soon as 8 KiB is held.
    worker = _Worker()
    pool = InferencePool(
        lambda: worker, num_workers=1, target_batch_rows=1024, max_batch_bytes=8 * 1024
    )
    out = list(pool.run(_wide(1, i) for i in range(1000)))
    assert _values(out) == list(range(1000))
    assert max(worker.nbytes) <= 8 * 1024


def test_without_a_byte_bound_the_rows_alone_decide():
    worker = _Worker()
    pool = InferencePool(lambda: worker, num_workers=1, target_batch_rows=64)
    out = list(pool.run([_wide(64)]))
    assert _values(out) == list(range(64))
    assert worker.sizes == [64]


@pytest.mark.parametrize("budget", [0, -1])
def test_a_byte_bound_below_one_is_refused(budget):
    with pytest.raises(PlanError, match="max_batch_bytes"):
        InferencePool(lambda: _Worker(), max_batch_bytes=budget)
