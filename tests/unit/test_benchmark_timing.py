"""Interleaved, paired timing recovers a known regression that block timing misattributes.

Review action EV06. The harness used to time each engine's repetitions back to back, so a
machine that changed speed partway through a case charged the change to whichever engine
ran second. These tests run the timing loop on a simulated clock, with no real time and no
engine, so each is exact and cannot flake: a machine that becomes 30% slower halfway through,
two engines one of which is 10% slower, and seeded noise. Interleaved rounds recover the 10%
under every shuffle seed; the same machine timed in blocks does not, which is what makes the
first test a test. Also pinned: no p95 from fewer than twenty runs, an interval for a median
only where one exists, an engine that fails sitting out the rounds after, and `compare`
timing in blocks exactly when an engine holds the cluster.
"""

from __future__ import annotations

import itertools
import math
import random
import sys
from pathlib import Path

import pyarrow as pa
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
if str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))

import engines as engines_mod  # noqa: E402
from harness import compare  # noqa: E402
from harness.timing import (  # noqa: E402
    P95_MIN_SAMPLES,
    Timing,
    geomean_interval,
    interleaved_samples,
    paired_ratio,
)

pytestmark = pytest.mark.unit

ROUNDS = 12
REGRESSION = 1.10


class _Machine:
    """A clock for timed calls on a box that becomes 30% slower halfway through."""

    def __init__(self, seed: str, switch_after: int) -> None:
        self.calls = 0
        self.switch_after = switch_after
        self.noise = random.Random(seed)

    def call(self, cost) -> tuple[None, float, float]:
        self.calls += 1
        slower = 1.3 if self.calls > self.switch_after else 1.0
        wall = cost() * slower * self.noise.uniform(0.98, 1.02)
        return None, wall, wall


def _engines() -> dict:
    return {"batcher": lambda: 100.0 * REGRESSION, "duckdb": lambda: 100.0}


def test_interleaved_rounds_recover_a_known_regression_under_every_shuffle() -> None:
    for case in (f"q{i}" for i in range(20)):
        machine = _Machine(case, switch_after=ROUNDS + 1)  # half of the (1 + ROUNDS) x 2 calls
        timings, errors = interleaved_samples(_engines(), ROUNDS, case, call=machine.call)
        paired = paired_ratio(timings["batcher"], timings["duckdb"])
        assert not errors
        assert paired is not None and paired.rounds == ROUNDS
        assert paired.median == pytest.approx(REGRESSION, rel=0.03), case
        assert paired.low is not None and paired.high is not None
        assert 1.0 < paired.low <= REGRESSION <= paired.high, case


def test_timing_in_blocks_charges_the_drift_to_the_engine_timed_second() -> None:
    machine = _Machine("q0", switch_after=ROUNDS + 1)
    first, _ = interleaved_samples(
        {"batcher": _engines()["batcher"]}, ROUNDS, "q0", call=machine.call
    )
    second, _ = interleaved_samples(
        {"duckdb": _engines()["duckdb"]}, ROUNDS, "q0", call=machine.call
    )
    paired = paired_ratio(first["batcher"], second["duckdb"])
    assert paired is not None and paired.high is not None
    assert paired.high < 1.0  # a 10% regression reads as a win


def test_each_round_is_shuffled_from_the_seed() -> None:
    def orders(seed: str) -> list[tuple[str, ...]]:
        seen: list[str] = []
        names = {name: (lambda: None) for name in "abcd"}
        interleaved_samples(names, 8, seed, on_start=seen.append, call=lambda fn: (fn(), 1.0, 1.0))
        return [tuple(seen[i : i + 4]) for i in range(0, len(seen), 4)]

    rounds = orders("q1")
    assert len(set(rounds)) > 1  # not one fixed order
    assert orders("q1") == rounds  # and reproducible


def test_a_p95_needs_twenty_runs() -> None:
    assert Timing(list(map(float, range(P95_MIN_SAMPLES - 1)))).p95 is None
    assert Timing(list(map(float, range(P95_MIN_SAMPLES)))).p95 == 18.0


def test_a_median_interval_needs_six_rounds() -> None:
    def ratios(n: int):
        return paired_ratio(Timing([float(i + 1) for i in range(n)]), Timing([1.0] * n))

    five, six = ratios(5), ratios(6)
    assert (five.low, five.high, five.median) == (None, None, 3.0)
    assert (six.low, six.high) == (1.0, 6.0)


def test_an_engine_that_fails_sits_out_the_rounds_after() -> None:
    calls: list[str] = []

    def failing() -> None:
        calls.append("bad")
        if calls.count("bad") == 3:
            raise RuntimeError("boom")

    def good() -> None:
        calls.append("good")

    timings, errors = interleaved_samples({"bad": failing, "good": good}, 5, "q1")
    assert list(errors) == ["bad"] and "bad" not in timings
    assert calls.count("bad") == 3
    assert len(timings["good"].wall_ms) == 5


def test_the_suite_interval_is_seeded_and_holds_the_geomean() -> None:
    ratios = [0.8, 0.9, 1.1, 1.3, 0.7]
    low, high = geomean_interval(ratios, seed="duckdb")
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
    assert low < mean < high
    assert geomean_interval(ratios, seed="duckdb") == (low, high)
    assert geomean_interval([0.9], seed="duckdb") is None


@pytest.mark.parametrize("holds", [False, True])
def test_compare_times_in_blocks_exactly_when_an_engine_holds_the_cluster(
    holds: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(engines_mod.get("batcher"), "holds_cluster", holds)
    log: list[str] = []

    def answer(name: str):
        def run() -> pa.Table:
            log.append(name)
            return pa.table({"x": [1]})

        return run

    compare("q1", {e: answer(e) for e in ("batcher", "duckdb")}, ["batcher", "duckdb"], runs=4)
    timed = log[2:]  # after each engine's correctness run
    switches = sum(a != b for a, b in itertools.pairwise(timed))
    if holds:
        assert switches == 1  # every batcher call, then every duckdb call
    else:
        assert switches > 1  # rounds
