"""An out-of-memory ladder teaches the pool the size that ran, not a guess below the failure (I3).

Against a model that accepts four rows, a 16-row batch fails, both 8-row halves fail, and the
four 4-row quarters run: 16, 8, 4, 4, 8, 4, 4. The ladder told the controller only that 8
failed. The throughput climb backed off to 6, which failed again. The merged 16 rows were then
credited to the climb as one success, at a size the device never ran. The next run, given the
same store, repeated the whole descent from the top, because the store learned 6.

These hold the ladder to reporting the largest size that ran as well as the smallest that
failed, the pool to running at that size afterwards, the climb to learning nothing from a
batch it had to split, and a second run to starting at the size that ran.
"""

from __future__ import annotations

import time

import pyarrow as pa
import pytest

from batcher._internal import events
from batcher.ml import autobatch
from batcher.ml.autobatch import ThroughputController, learned_batch_size
from batcher.ml.inference import InferencePool, oom
from batcher.ml.inference.oom import _run_with_oom_retry

MODES = {
    "fixed": {},
    "latency": {"target_latency_ms": 5.0},
    "throughput": {"objective": "throughput", "vram_sampler": lambda: None},
}


def _rows(n: int, start: int = 0) -> pa.RecordBatch:
    return pa.record_batch({"x": pa.array(range(start, start + n), pa.int64())})


class _Model:
    """Runs any batch of up to `fits` rows and fails anything larger, recording each call."""

    def __init__(self, fits: int, fail_ms: float = 0.0) -> None:
        self.calls: list[tuple[int, bool]] = []
        self._fits = fits
        self._fail_s = fail_ms / 1000.0

    @property
    def failures(self) -> int:
        return sum(1 for _, ran in self.calls if not ran)

    def __call__(self, batch: pa.RecordBatch) -> pa.RecordBatch:
        ran = batch.num_rows <= self._fits
        self.calls.append((batch.num_rows, ran))
        if not ran:
            time.sleep(self._fail_s)
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return batch

    def after_first_ladder(self, first: int) -> list[tuple[int, bool]]:
        """The calls made once the first input's `first` rows had all run."""
        done = 0
        for i, (rows, ran) in enumerate(self.calls):
            done += rows if ran else 0
            if done >= first:
                return self.calls[i + 1 :]
        return []


class _Hub:
    def __init__(self) -> None:
        self.stored: dict = {}

    def get_keyed_param(self, ns: str, sig: str):
        return self.stored.get((ns, sig))

    def update_keyed_param(self, ns: str, sig: str, fn) -> None:
        self.stored[(ns, sig)] = fn(self.stored.get((ns, sig)))


def _pool(model: _Model, **kwargs) -> InferencePool:
    return InferencePool(lambda: model, num_workers=1, max_inflight=1, prefetch=0, **kwargs)


def _inputs(size: int, count: int) -> list[pa.RecordBatch]:
    return [_rows(size, i * size) for i in range(count)]


def _values(out: list[pa.RecordBatch]) -> list[int]:
    return pa.Table.from_batches(out)["x"].to_pylist()


def test_the_ladder_reports_its_tightest_failure_and_its_largest_fit():
    reported: list[oom.OomEvent] = []
    model = _Model(fits=4, fail_ms=5.0)
    out, latency_ms = _run_with_oom_retry(model, _rows(16), reported.append, batch_id=7)

    assert out.column("x").to_pylist() == list(range(16))
    ladder = [(16, False), (8, False), (4, True), (4, True), (8, False), (4, True), (4, True)]
    assert model.calls == ladder
    assert len(reported) == 1, f"one ladder reported {len(reported)} events"
    event = reported[0]
    assert (event.rows, event.failed, event.fit, event.batch) == (16, 8, 4, 7)
    # The whole ladder's time, the three failed attempts included: the halves' sum alone
    # left out exactly the cost the ladder exists to report.
    assert event.retry_ms >= 15.0
    assert latency_ms == pytest.approx(event.retry_ms, abs=1.0)


def test_an_uneven_split_reports_the_larger_half_that_ran():
    reported: list[oom.OomEvent] = []
    _run_with_oom_retry(_Model(fits=5), _rows(9), reported.append)
    assert [(e.failed, e.fit) for e in reported] == [(9, 5)]


def test_a_ladder_with_nothing_that_ran_reports_no_fit():
    reported: list[oom.OomEvent] = []
    with pytest.raises(RuntimeError, match="out of memory"):
        _run_with_oom_retry(_Model(fits=0), _rows(4), reported.append)
    assert [(e.failed, e.fit) for e in reported] == [(1, None)]


def test_the_device_memory_held_is_read_once_before_the_cache_is_released(monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(oom, "_reserved_bytes", lambda: order.append("read") or 123)
    monkeypatch.setattr(oom, "_empty_cuda_cache", lambda: order.append("release"))
    reported: list[oom.OomEvent] = []
    _run_with_oom_retry(_Model(fits=4), _rows(16), reported.append)

    assert reported[0].reserved_bytes == 123
    assert order[0] == "read", "the reading came after the release, so it saw freed memory"
    assert order.count("read") == 1


@pytest.mark.parametrize(("first", "fits"), [(16, 4), (9, 5)])
@pytest.mark.parametrize("mode", MODES)
def test_after_one_ladder_the_pool_never_fails_again_at_an_unchanged_limit(mode, first, fits):
    model = _Model(fits=fits)
    pool = _pool(model, target_batch_rows=first, **MODES[mode])
    out = list(pool.run(_inputs(first, 8)))

    assert _values(out) == list(range(first * 8))
    later = model.after_first_ladder(first)
    assert later, "the run ended with the first ladder, so nothing after it was tested"
    assert all(ran for _, ran in later), f"failed again after learning {fits} fits: {later}"


def test_a_fixed_size_drops_to_the_size_that_ran_not_to_half_the_failure():
    # 9 fails; its halves, 4 and 5, both run. Halving the failure gives 4, which throws away
    # a fifth of every later batch to stay under a limit the ladder already measured.
    model = _Model(fits=5)
    list(_pool(model, target_batch_rows=9).run(_inputs(9, 4)))
    sizes = [rows for rows, _ in model.after_first_ladder(9)]
    assert sizes[:-1] and set(sizes[:-1]) == {5}, sizes


def test_a_batch_the_ladder_split_is_never_credited_to_the_throughput_climb(monkeypatch):
    credited: list[int] = []
    update = ThroughputController.update

    def spy(self, throughput, vram_fraction=None):
        credited.append(self.current())
        return update(self, throughput, vram_fraction)

    monkeypatch.setattr(ThroughputController, "update", spy)
    throughput = MODES["throughput"]

    # The control: a batch that ran whole is credited, so the spy can see a credit at all.
    list(_pool(_Model(fits=64), target_batch_rows=16, **throughput).run([_rows(16)]))
    assert credited == [16]

    credited.clear()
    list(_pool(_Model(fits=4), target_batch_rows=16, **throughput).run([_rows(16)]))
    assert credited == [], f"a split 16-row batch was credited at {credited}"


def test_a_second_run_starts_at_the_size_that_fit_and_does_not_fail():
    hub = _Hub()
    learned = {"learned_hub": hub, "learned_signature": "model-a", "target_batch_rows": 16}

    first = _Model(fits=4)
    list(_pool(first, **MODES["throughput"], **learned).run(_inputs(16, 4)))
    assert first.failures == 3  # 16 and both 8s: the one descent that cannot be avoided

    plateau = learned_batch_size(hub, "model-a")
    assert plateau is not None and plateau <= 4, f"the store learned {plateau} rows"

    second = _Model(fits=4)
    out = list(_pool(second, **MODES["throughput"], **learned).run(_inputs(16, 4)))
    assert _values(out) == list(range(64))
    assert second.calls[0][0] == 4
    assert second.failures == 0, f"the second run descended again: {second.calls}"


def test_the_size_that_fit_and_the_throughput_optimum_are_stored_apart():
    hub = _Hub()
    autobatch.record_batch_size(hub, "m", 32)
    autobatch.record_safe_batch_size(hub, "m", 4)
    autobatch.record_batch_size(hub, "m", 32)

    assert autobatch.learned_safe_batch_size(hub, "m") == 4
    assert learned_batch_size(hub, "m") == 32
    # The climb starts under the size that fit, though its optimum is higher.
    assert ThroughputController(initial=256, hub=hub, signature="m").current() == 4


def test_the_inference_event_carries_what_the_ladder_learned():
    seen: list[events.Event] = []
    unsubscribe = events.subscribe(seen.append)
    try:
        list(_pool(_Model(fits=4), target_batch_rows=16).run(_inputs(16, 2)))
    finally:
        unsubscribe()
    infer = [e.fields for e in seen if e.kind == events.INFER]
    laddered = [f for f in infer if "oom_failed" in f]
    assert len(laddered) == 1, infer
    fields = laddered[0]
    assert (fields["oom_failed"], fields["oom_fit"], fields["oom_batch"]) == (8, 4, 0)
    assert fields["oom_retry_ms"] >= 0.0
    assert all("oom_failed" not in f for f in infer if f is not fields)
