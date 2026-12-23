"""Learned observations merge without losing one, and a replayed one counts once (F1, AI01).

Every learning loop reads a learned entry, folds one observation into it and writes it back.
Two queries doing that at once both read the old value, and the second write discarded the
first's observation: two bandit arms recorded together left one. Each race here forces that
interleaving with a barrier placed just after the store's read, so every thread has read before
any writes. With the fold atomic, a second thread cannot read until the first has written: the
barrier times out instead, and every observation counts.
"""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Callable
from typing import Any

import pytest

import batcher as bt
from batcher.core import default_hub
from batcher.kyber.learned_tuning import bandit
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend
from batcher.metadata.hardware_scope import scoped
from batcher.metadata.params import LearnedParams
from batcher.ml.decode import placement
from batcher.ml.decode.placement import DecodeSplit
from batcher.plan.execution import execution_scope

_NS = "test.f1.arms"
# Long enough that every thread of an unserialized race reaches the barrier; a serialized one
# pays it once, when the barrier breaks, and every later wait returns at once.
_RACE_TIMEOUT_S = 0.5


def _race(monkeypatch: pytest.MonkeyPatch, *records: Callable[[], object]) -> None:
    """Run `records` at once, each pausing after every read of the store until all have read."""
    barrier = threading.Barrier(len(records), timeout=_RACE_TIMEOUT_S)
    read = LearnedParams.get_keyed

    def get_keyed(self: LearnedParams, namespace: str, key: str) -> Any:
        value = read(self, namespace, key)
        with contextlib.suppress(threading.BrokenBarrierError):
            barrier.wait()
        return value

    monkeypatch.setattr(LearnedParams, "get_keyed", get_keyed)
    threads = [threading.Thread(target=record) for record in records]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    monkeypatch.setattr(LearnedParams, "get_keyed", read)


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


def _arms(hub: MetadataHub) -> dict[str, Any]:
    return hub.get_keyed_param(scoped(_NS), "sig")


class TestTheBandit:
    def test_two_arms_recorded_at_once_both_survive(self, monkeypatch):
        hub = _hub()
        _race(
            monkeypatch,
            lambda: bandit.record_arm(hub, _NS, "sig", "hash", 4.0),
            lambda: bandit.record_arm(hub, _NS, "sig", "broadcast", 6.0),
        )
        assert {"hash", "broadcast"} <= set(_arms(hub)), "one arm's observation was lost"

    def test_two_records_of_one_arm_at_once_match_a_serial_fold(self, monkeypatch):
        hub = _hub()
        _race(
            monkeypatch,
            lambda: bandit.record_arm(hub, _NS, "sig", "hash", 4.0),
            lambda: bandit.record_arm(hub, _NS, "sig", "hash", 6.0),
        )
        fold = bandit.fold_observation
        serial = [fold(fold({}, "hash", a), "hash", b) for a, b in ((4.0, 6.0), (6.0, 4.0))]
        assert _arms(hub) in serial
        assert _arms(hub)["hash"]["n"] == 1.975  # 0.975 + 1: both counted, one discounted

    def test_two_routes_first_run_at_once_both_spend_their_cold_sample(self, monkeypatch):
        hub = _hub()
        _race(
            monkeypatch,
            lambda: bandit.record_adaptive_route(hub, "sig", "staged", 40.0),
            lambda: bandit.record_adaptive_route(hub, "sig", "one_shot", 30.0),
        )
        spent = hub.get_keyed_param(scoped(bandit._NS_ROUTE_COLD), "sig")
        assert spent == {"staged": 1, "one_shot": 1}, "a route's cold marker was lost"

    def test_a_replayed_observation_leaves_the_counts_unchanged(self):
        hub = _hub()
        with execution_scope("q-replay"):
            bandit.record_arm(hub, _NS, "sig", "hash", 4.0)
            once = _arms(hub)
            bandit.record_arm(hub, _NS, "sig", "hash", 4.0)
        assert _arms(hub) == once
        assert once["hash"]["n"] == 1.0

    def test_another_measurement_in_the_same_query_still_counts(self):
        """A query id alone does not name an observation: a scope can span a whole operation."""
        hub = _hub()
        with execution_scope("q-two-runs"):
            bandit.record_arm(hub, _NS, "sig", "hash", 4.0)
            bandit.record_arm(hub, _NS, "sig", "hash", 5.0)
        assert _arms(hub)["hash"]["n"] == 1.975

    def test_a_record_outside_any_query_is_never_refused(self):
        hub = _hub()
        bandit.record_arm(hub, _NS, "sig", "hash", 4.0)
        bandit.record_arm(hub, _NS, "sig", "hash", 4.0)
        assert _arms(hub)["hash"]["n"] == 1.975
        assert "_seen" not in _arms(hub)

    def test_the_replay_memory_is_bounded_and_no_reader_sees_it(self):
        hub = _hub()
        with execution_scope("q-many"):
            for i in range(bandit._SEEN_MAX + 8):
                bandit.record_arm(hub, _NS, "sig", ("hash", "broadcast")[i % 2], 4.0 + i)
        stats = _arms(hub)
        assert len(stats["_seen"]) == bandit._SEEN_MAX
        arms_only = {a: s for a, s in stats.items() if a != "_seen"}
        for min_total in (1, 10_000):
            assert bandit._chosen_arm(stats, bandit.JOIN_ARMS, min_total=min_total) == (
                bandit._chosen_arm(arms_only, bandit.JOIN_ARMS, min_total=min_total)
            )
        assert bandit._chosen_arm(stats, bandit.JOIN_ARMS, min_total=1) is not None


def _count_is_two(field: str) -> Callable[[dict], bool]:
    return lambda entry: entry[field] == 2


def _ols_counts_two(entry: dict) -> bool:
    """An OLS line discounts each run before the next (`kyber.ols._FORGET`): two weigh 1 + it."""
    from batcher.kyber.ols import _FORGET

    return entry["n"] == 1.0 + _FORGET


def _recorders() -> dict[str, tuple[Callable[[MetadataHub, int], object], str, Callable]]:
    """Each learned store: how to record observation `i`, its namespace, and a both-counted check.

    Every in-process read-fold-write of a learned entry, the batch-size and timing stores
    included: the fold, not the bandit, was what lost the update.
    """
    from batcher.core.udf.sizing import fold_ema
    from batcher.core.udf.strategy import _persist_strategy
    from batcher.dist.adaptive_sizing.sizing import _ema
    from batcher.kyber.column_tables import NDV_KEY, STATS_NAMESPACE, merge_column_table
    from batcher.kyber.gpu.adaptive import record_backend_timing, record_device_throughput
    from batcher.kyber.gpu.energy import record_measured_efficiency
    from batcher.kyber.learned_tuning.crossover import record_broadcast_timing
    from batcher.kyber.learned_tuning.priors import record_partition_rows
    from batcher.kyber.learning import _NAMESPACE, record_execution
    from batcher.metadata.smoothed import record_smoothed_scalar
    from batcher.ml.autobatch import record_batch_size

    plan = bt.from_pydict({"a": [1, 2, 3]})._plan  # one plan, so both runs share its signature
    return {
        "smoothed scalar": (
            lambda hub, i: record_smoothed_scalar(hub, "test.f1.smoothed", "k", 1.0 + i),
            "test.f1.smoothed",
            _count_is_two("n"),
        ),
        "backend timing": (
            lambda hub, i: record_backend_timing(hub, "cpu", 1_000 * (i + 1), 5.0 + i),
            scoped("gpu_backend_xover"),
            _ols_counts_two,
        ),
        "device throughput": (
            lambda hub, i: record_device_throughput(hub, "A10G", 1_000, 1.0 + i),
            scoped("gpu_device_throughput"),
            _count_is_two("n"),
        ),
        "work per joule": (
            lambda hub, i: record_measured_efficiency(hub, "A10G", 10.0 + i, 100),
            scoped("gpu_work_per_joule"),
            _count_is_two("n"),
        ),
        "batch size": (
            lambda hub, i: record_batch_size(hub, "model", 8 * (i + 1)),
            scoped("udf_throughput_batch"),
            lambda entry: 8 < entry["size"] < 16,  # a blend of both, not either one alone
        ),
        "partition sizing ema": (
            lambda hub, i: _ema(hub, "test.f1.ema", "k", 1.0 + i),
            scoped("test.f1.ema"),
            _count_is_two("n"),
        ),
        "udf sizing ema": (
            lambda hub, i: fold_ema("test.f1.udf", "k", 1.0 + i),
            scoped("test.f1.udf"),
            _count_is_two("n"),
        ),
        "udf strategy": (
            lambda hub, i: _persist_strategy("k", **{f"probe{i}": True}),
            scoped("udf_strategy"),
            lambda entry: {"probe0", "probe1"} <= set(entry),
        ),
        "column table": (
            lambda hub, i: merge_column_table(hub, NDV_KEY, {f"t.c{i}": 10}),
            STATS_NAMESPACE,
            lambda entry: {"t.c0", "t.c1"} <= set(entry),
        ),
        "scalar prior": (
            lambda hub, i: record_partition_rows(hub, "sig", 100.0 + i),
            "tuning.partition_rows",
            _count_is_two("n_obs"),
        ),
        "crossover fit": (
            lambda hub, i: record_broadcast_timing(hub, "broadcast", 1e6 * (i + 1), 5.0 + i),
            scoped("tuning.broadcast_xover"),
            _ols_counts_two,
        ),
        "learned row count": (
            lambda hub, i: record_execution(hub, plan, 100 + i),
            _NAMESPACE,
            _count_is_two("n_obs"),
        ),
    }


@pytest.mark.parametrize("store", sorted(_recorders()))
def test_two_observations_recorded_at_once_both_count(store, monkeypatch):
    record, namespace, both_counted = _recorders()[store]
    hub = default_hub()  # some recorders reach only the process-wide hub
    _race(monkeypatch, lambda: record(hub, 0), lambda: record(hub, 1))
    entries = hub.load_keyed_params(namespace)
    assert entries, f"{store}: nothing was recorded"
    assert all(both_counted(entry) for entry in entries.values()), (
        f"{store}: an observation was lost: {entries}"
    )


def _window_closes(split: DecodeSplit, rows_per_s: float) -> None:
    """Feed `split` exactly one counted window at `rows_per_s`."""
    now = 0.0
    for _ in range(DecodeSplit._SETTLE + DecodeSplit._WINDOW + 1):
        now += 100 / rows_per_s
        split.observe_batch(100, now=now)


class TestTheDecodePlacement:
    """`DecodeSplit` shares windows across stages: the decode store the audit names (AI01)."""

    @pytest.fixture(autouse=True)
    def _in_process(self, monkeypatch):
        """The in-process store, even when an earlier test left Ray running in this process.

        Then `_cluster_kv` answers with the real cluster's store, which keeps every window
        any test in the run has saved: a window saved twice read `n == 2.93` there.
        """
        monkeypatch.setattr(placement, "_cluster_kv", lambda: None)

    def test_two_stages_closing_a_window_at_once_both_count(self, monkeypatch):
        first, second = DecodeSplit(key="stage"), DecodeSplit(key="stage")
        _race(
            monkeypatch,
            lambda: _window_closes(first, 1_000.0),
            lambda: _window_closes(second, 1_000.0),
        )
        # Two equal windows under the current discount: 0.975 + 1.
        assert placement._recall("stage")["host"]["n"] == 1.975

    def test_a_window_saved_twice_counts_once(self):
        window = placement._window("host", 1e-3)
        placement._record("stage", window)
        placement._record("stage", window)
        assert placement._recall("stage")["host"]["n"] == 1.0


class _ClusterStore:
    """Ray's internal key-value calls, as `placement` uses them: put-if-absent, list, delete."""

    def __init__(self) -> None:
        self.data: dict[bytes, bytes] = {}
        self._lock = threading.Lock()

    def _internal_kv_put(self, key: bytes, value: bytes, overwrite: bool = True) -> bool:
        with self._lock:
            existed = key in self.data
            if overwrite or not existed:
                self.data[key] = value
            return existed

    def _internal_kv_list(self, prefix: bytes) -> list[bytes]:
        with self._lock:
            return [k for k in self.data if k.startswith(prefix)]

    def _internal_kv_del(self, key: bytes) -> int:
        with self._lock:
            return int(self.data.pop(key, None) is not None)


class TestTheDecodePlacementOnACluster:
    @pytest.fixture
    def kv(self, monkeypatch) -> _ClusterStore:
        store = _ClusterStore()
        monkeypatch.setattr(placement, "_cluster_kv", lambda: store)
        return store

    def test_thirty_two_stages_and_their_replays_each_count_once(self, kv):
        windows = [placement._window("host", 1e-3) for _ in range(32)]
        start = threading.Barrier(32)

        def stage(window: str) -> None:
            start.wait()
            placement._record("stage", window)
            placement._record("stage", window)  # the same window, saved again

        threads = [threading.Thread(target=stage, args=(w,)) for w in windows]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert placement._recall("stage") == placement._folded(windows)
        assert placement._recall("stage")["host"]["n"] == pytest.approx(
            sum(0.975**k for k in range(32))
        )

    def test_only_the_newest_windows_are_kept(self, kv, monkeypatch):
        monkeypatch.setattr(placement, "_WINDOWS_KEPT", 3)
        windows = [f"{t:017.6f}/{t:012d}/host/0.001" for t in range(5)]
        for window in windows:
            placement._record("stage", window)
        assert placement._recall("stage") == placement._folded(windows[-3:])
        assert len(kv.data) == 3, "the dropped windows were not deleted"
