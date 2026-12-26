"""A failed run is kept as failure evidence, and never as a success (audit F5).

The acceptance: an out-of-memory run cannot disappear as missing data or become a fast sample,
and a cancelled or unfinished run cannot strengthen a learned statistic. Before this, a relational
run that raised left nothing behind, because every success closer runs after a run returns, while
four recorders that fold in a `finally` folded whatever a failed run had reached as an ordinary
sample.
"""

from __future__ import annotations

import dataclasses
import math
import time

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.errors import MemoryBudgetExceededError, QueryCancelledError
from batcher.api.orchestration import prepared
from batcher.api.orchestration.run import execute as run_execute
from batcher.api.orchestration.run import relational
from batcher.config import active_config, set_config
from batcher.core.runtime import default_hub
from batcher.core.udf import sizing
from batcher.core.udf.stream import _apply_udf_stream
from batcher.kyber.column_tables import STATS_NAMESPACE
from batcher.kyber.ols import fit_ols, ols_update
from batcher.kyber.signature import plan_signature
from batcher.metadata.hardware_scope import scoped

pytestmark = pytest.mark.unit


def _join() -> bt.Dataset:
    left = bt.from_pydict({"k": [1, 2, 3, 4], "a": [1.0, 2.0, 3.0, 4.0]})
    right = bt.from_pydict({"k": [1, 2, 3, 5], "b": [10, 20, 30, 50]})
    return left.join(right, on="k")


@pytest.fixture(params=["ordinary", "fast path"])
def route(request):
    """Both single-node routes that optimize and execute a relational plan."""
    cfg = active_config()
    on = request.param == "fast path"
    set_config(cfg.replace(execution=dataclasses.replace(cfg.execution, fast_path=on)))
    prepared.clear()
    try:
        yield request.param
    finally:
        set_config(cfg)
        prepared.clear()


def _failing(monkeypatch, exc: BaseException) -> list[int]:
    """Make the engine raise `exc` where it would execute; count how often it was reached."""
    reached: list[int] = []

    def boom(*_args, **_kwargs):
        reached.append(1)
        raise exc

    monkeypatch.setattr(relational, "_execute_in_memory", boom)
    monkeypatch.setattr(run_execute, "_execute_in_memory", boom)
    return reached


def _risk(family: str) -> dict:
    """Every failure kept for `family`, across all of its keys."""
    return default_hub().load_keyed_params(scoped(f"risk.{family}"))


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (MemoryBudgetExceededError("injected: the hash table did not fit"), "oom"),
        (MemoryError(), "oom"),
        (QueryCancelledError("injected"), "cancelled"),
    ],
)
def test_a_failed_join_is_kept_as_failure_evidence(route, monkeypatch, exc, kind):
    query = _join()
    reached = _failing(monkeypatch, exc)
    with pytest.raises(type(exc)):
        query.collect()
    assert reached, f"the {route} route never reached the engine, so nothing was tested"

    from batcher.metadata.failure_evidence import load_failures

    whole = load_failures(default_hub(), "query", plan_signature(query._plan))
    assert whole["*"][kind]["n"] == 1.0
    assert whole["*"][kind]["ms"] > 0.0
    arms = [kinds for entry in _risk("join").values() for kinds in entry.values()]
    assert arms, "the join's strategy was not charged with the failure"
    assert all(kinds[kind]["n"] == 1.0 for kinds in arms)


def test_the_failure_is_not_a_success_sample(route, monkeypatch):
    """Nothing a successful run teaches is written by a failed one."""
    query = _join()
    _failing(monkeypatch, MemoryBudgetExceededError("injected"))
    with pytest.raises(MemoryBudgetExceededError):
        query.collect()
    hub = default_hub()
    assert hub.get_keyed_param(STATS_NAMESPACE, plan_signature(query._plan)) is None
    assert not hub.load_keyed_params(scoped("tuning.join_arm_v3"))
    assert not hub.load_keyed_params(scoped("tuning.sortmerge_xover"))


def test_a_repeated_failure_is_counted_each_time(monkeypatch):
    query = _join()
    _failing(monkeypatch, MemoryBudgetExceededError("injected"))
    for _ in range(2):
        with pytest.raises(MemoryBudgetExceededError):
            query.collect()
    from batcher.metadata.failure_evidence import load_failures

    whole = load_failures(default_hub(), "query", plan_signature(query._plan))
    assert whole["*"]["oom"]["n"] == 2.0


def test_a_run_that_finishes_keeps_no_failure(route):
    """The control: the closers above see a success as a success."""
    query = _join()
    assert query.collect().num_rows == 3
    assert not _risk("query")
    assert not _risk("join")


# --- recorders that folded in a `finally` -----------------------------------------------------


class _Source:
    def identity(self) -> str:
        return "id:test-scan"


def _batches(n: int, fail_at: int | None = None):
    for i in range(n):
        if i == fail_at:
            raise MemoryError("injected mid-read")
        yield pa.record_batch({"x": list(range(100))})


def _throughput() -> float | None:
    return sizing._read_ema(sizing._SCAN_TPUT_NS, "id:test-scan")


def test_a_read_that_finishes_is_a_throughput_sample():
    assert sum(b.num_rows for b in sizing.timed_source(_Source(), _batches(3))) == 300
    assert _throughput() is not None


def test_a_slow_consumer_does_not_make_the_source_look_slow():
    """A model that takes its time over each morsel used to read as a slow disk.

    The next run then deepened its read-ahead to fetch faster for a stage that could not keep up.
    """
    for _ in sizing.timed_source(_Source(), _batches(3)):
        time.sleep(0.05)
    assert _throughput() > 300 / 0.05  # the consumer alone took 0.15 s


def test_a_read_that_ran_out_of_memory_is_not_a_throughput_sample():
    with pytest.raises(MemoryError):
        for _ in sizing.timed_source(_Source(), _batches(3, fail_at=2)):
            pass
    assert _throughput() is None


def test_a_read_its_consumer_abandoned_is_not_a_throughput_sample():
    reader = sizing.timed_source(_Source(), _batches(3))
    next(reader)
    reader.close()
    assert _throughput() is None


def _stage(batch: pa.RecordBatch) -> pa.RecordBatch:
    return batch


def _broken_stage(batch: pa.RecordBatch) -> pa.RecordBatch:
    raise MemoryError("injected: the model did not fit")


def _run_gpu_stage(fn) -> object:
    """Stream three morsels through a one-GPU `map_batches` stage; the batch size it taught.

    Driven through `_apply_udf_stream`, the function the streaming executor calls, because a
    small `collect()` does not take the streaming route and would test nothing.
    """
    op = bt.from_pydict({"x": [1]}).map_batches(fn, num_gpus=1)._plan
    morsels = [pa.record_batch({"x": list(range(1000))}) for _ in range(3)]
    for _ in _apply_udf_stream(iter(morsels), op):
        pass
    return default_hub().get_keyed_param(scoped(sizing._GPU_BATCH_NS), sizing.stage_sig(op))


def test_a_gpu_stage_that_finishes_teaches_its_batch_size():
    hint = _run_gpu_stage(_stage)
    assert hint is not None and hint["n"] == 1 and hint["ema"] > 0


def test_a_gpu_stage_that_ran_out_of_memory_teaches_no_batch_size():
    with pytest.raises(MemoryError, match="did not fit"):
        _run_gpu_stage(_broken_stage)
    op = bt.from_pydict({"x": [1]}).map_batches(_broken_stage, num_gpus=1)._plan
    hint = default_hub().get_keyed_param(scoped(sizing._GPU_BATCH_NS), sizing.stage_sig(op))
    assert hint is None


def test_energy_is_learned_only_from_a_block_that_completed(monkeypatch):
    from batcher.api.session.accelerators import energy

    learned: list[object] = []
    monkeypatch.setattr(energy, "_learn_from", learned.append)
    with pytest.raises(MemoryError), bt.measure_energy():
        raise MemoryError("injected")
    assert learned == []
    with bt.measure_energy():
        pass
    assert len(learned) == 1


def _measured(stage: str, rows: int) -> object:
    from batcher.plan.energy import StageEnergy

    return StageEnergy(stage, "A10G", device_count=1, joules=100.0, rows=rows, measured=True)


def _spy_efficiency(monkeypatch) -> list[int]:
    """The row counts of every stage folded into the learned efficiency, in order."""
    import batcher.kyber.gpu as gpu

    learned: list[int] = []
    monkeypatch.setattr(
        gpu, "record_measured_efficiency", lambda _hub, _dev, _j, n, *, kind: learned.append(n)
    )
    return learned


def test_a_nested_block_that_raised_is_not_learned_through_the_outer_one(monkeypatch):
    learned = _spy_efficiency(monkeypatch)
    with bt.measure_energy() as outer:
        outer.record(_measured("Outer#0", 1))
        with pytest.raises(MemoryError), bt.measure_energy() as inner:
            inner.record(_measured("Inner#0", 2))
            raise MemoryError("injected")
    # The outer block caught the failure and completed. Its total still counts what the
    # failed stage drew; its learning does not.
    assert len(outer.stages) == 2
    assert learned == [1]


def test_a_nested_stage_is_learned_once(monkeypatch):
    learned = _spy_efficiency(monkeypatch)
    with bt.measure_energy() as outer:
        outer.record(_measured("Outer#0", 1))
        with bt.measure_energy() as inner:
            inner.record(_measured("Inner#0", 2))
        assert learned == [2]
    assert sorted(learned) == [1, 2]


# --- non-finite values ------------------------------------------------------------------------


def test_a_nan_timing_leaves_a_learned_line_as_it_was():
    line: dict = {}
    for i in range(1, 21):
        line = ols_update(line, 1e5 * i, 20.0 + 1e-4 * 1e5 * i)
    before = fit_ols(line)
    assert before is not None
    after = ols_update(line, 5e5, math.nan)
    assert after == line
    assert fit_ols(ols_update(line, math.inf, 70.0)) == before


def test_a_nan_flap_rate_is_not_recorded_as_a_run_that_never_flapped():
    from batcher.carbonite.memory.pressure import load_flap_rate, record_flap_rate

    record_flap_rate(default_hub(), math.nan)
    assert load_flap_rate(default_hub()) is None
    record_flap_rate(default_hub(), 0.25)
    assert load_flap_rate(default_hub()) == pytest.approx(0.25)
