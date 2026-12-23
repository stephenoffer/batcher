"""A learned line notices when the regime it was fitted on ends, and only then (audit F4).

The traces are seeded replays through the real `ols_update`/`fit_ols`. A line of
`20 ms + 1e-4 ms/row` is learned over 200 runs at 10^5 to 10^6 rows, then the regime changes.
Before the drift detector, a cumulative fit recovered from none of the three shifts below in
400 runs on any of 40 seeds: the blend of two regimes failed the R² gate, so the threshold sat
on its default for good. Measured with it, at 5% multiplicative noise over 40 seeds:

| Shift | Alarm, runs after the change | Within 15% of the new line |
|---|---|---|
| 4x slower | 4 | 11 |
| 4x faster | 4 | 11 |
| Slope reversal | 5 (worst 7) | 12 (worst 24) |

At 15% noise the alarm times are unchanged and the median recovery is 11 to 14 runs, with a
worst case of 141 that is estimation, not detection: one reset each. Over 40 stationary traces
of 2,000 runs per noise model there were 2 false alarms, both under additive noise as large as a
quarter of the response at small inputs, at runs 25 and 60 while the line was young. A false
alarm costs about 8 runs on the default.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import pytest

from batcher.kyber.learned_tuning.crossover import (
    learned_sort_merge_min_rows,
    record_sort_merge_timing,
)
from batcher.kyber.ols import fit_ols, ols_update
from batcher.metadata import MetadataHub
from batcher.metadata.backends.in_process import InProcessBackend

pytestmark = pytest.mark.unit


def _before(x: float) -> float:
    return 20.0 + 1e-4 * x


_SHIFTS: dict[str, Callable[[float], float]] = {
    "4x slower": lambda x: 4.0 * _before(x),
    "4x faster": lambda x: _before(x) / 4.0,
    # The same time at 750,000 rows, with the slope's sign flipped.
    "slope reversal": lambda x: 130.0 - 1e-4 * x,
}


def _rows(rng: random.Random) -> float:
    return 10 ** rng.uniform(5.0, 6.0)


def _timed(rng: random.Random, y: float, noise: str = "5%") -> float:
    if noise == "additive":
        return y + rng.gauss(0.0, 7.5)
    if noise == "stragglers":
        return y * (3.0 if rng.random() < 0.02 else 1.0) * math.exp(rng.gauss(0.0, 0.05))
    return y * math.exp(rng.gauss(0.0, {"5%": 0.05, "15%": 0.15}[noise]))


def _within(stats: dict, truth: Callable[[float], float]) -> bool:
    """Whether the fitted line is within 15% of `truth` across the observed range."""
    fit = fit_ols(stats)
    if fit is None:
        return False
    return all(abs(fit[0] + fit[1] * x - truth(x)) <= 0.15 * truth(x) for x in (1e5, 3e5, 1e6))


@pytest.mark.parametrize("shift", sorted(_SHIFTS))
def test_a_shift_reverts_to_the_default_and_is_relearned(shift):
    after = _SHIFTS[shift]
    for seed in range(20):
        rng = random.Random(seed)
        stats: dict = {}
        for _ in range(200):
            x = _rows(rng)
            stats = ols_update(stats, x, _timed(rng, _before(x)))
        assert _within(stats, _before), f"seed {seed}: the first regime was never learned"

        alarm = relearned = None
        for run in range(1, 61):
            x = _rows(rng)
            stats = ols_update(stats, x, _timed(rng, after(x)))
            if alarm is None and stats.get("resets", 0):
                alarm = run
                # The caller is back on its default until the new regime has enough runs.
                assert fit_ols(stats) is None
            if relearned is None and _within(stats, after):
                relearned = run
        assert alarm is not None and alarm <= 8, f"seed {seed}: alarm at run {alarm}"
        assert relearned is not None and relearned <= 30, f"seed {seed}: relearned at {relearned}"


def test_the_learned_crossover_follows_a_4x_per_row_cost_change():
    """The same, read the way a plan reads it: the sort-merge threshold, through the hub.

    Hash at `20 + 1e-4 * rows` ms against sort-merge at `60 + 0.5e-4 * rows` crosses at 800,000
    rows. Hash's per-row cost quadruples, and the crossover moves to 114,286. Before the
    detector the learned threshold fell back to its default after 12 to 32 runs, and stayed
    there: none of 20 seeds came within 15% of the new crossover in 200 runs.
    """
    default = 300_000.0
    truth_before, truth_after = 800_000.0, 40.0 / 3.5e-4
    for seed in range(10):
        rng = random.Random(seed)
        hub = MetadataHub(InProcessBackend())

        def run(hash_per_row: float, rng: random.Random = rng, hub: MetadataHub = hub) -> None:
            x = _rows(rng)
            arm = rng.choice(("hash", "sort_merge"))
            y = 20.0 + hash_per_row * x if arm == "hash" else 60.0 + 0.5e-4 * x
            record_sort_merge_timing(hub, arm, x, _timed(rng, y))

        for _ in range(400):
            run(1e-4)
        learned = learned_sort_merge_min_rows(hub, default)
        assert learned is not None and abs(learned - truth_before) <= 0.15 * truth_before

        on_default = relearned = None
        for n in range(1, 61):
            run(4e-4)
            learned = learned_sort_merge_min_rows(hub, default)
            if on_default is None and learned is None:
                on_default = n
            if relearned is None and learned and abs(learned - truth_after) <= 0.15 * truth_after:
                relearned = n
        assert on_default is not None and on_default <= 16, (
            f"seed {seed}: back on the default at run {on_default}"
        )
        assert relearned is not None and relearned <= 40, f"seed {seed}: relearned at {relearned}"


@pytest.mark.parametrize("noise", ["additive", "5%", "15%", "stragglers"])
def test_a_stationary_trace_raises_at_most_one_alarm_in_20000_runs(noise):
    alarms = 0
    for seed in range(10):
        rng = random.Random(1000 + seed)
        stats: dict = {}
        for _ in range(2000):
            x = _rows(rng)
            stats = ols_update(stats, x, _timed(rng, _before(x), noise))
        assert _within(stats, _before)
        alarms += stats.get("resets", 0)
    assert alarms <= 1


def test_a_passing_straggler_is_merged_back_as_if_never_held():
    """Two 3x stragglers are held out of the line, then folded back in with their own weights."""
    from batcher.kyber.ols import _FORGET

    rng = random.Random(7)
    stats: dict = {}
    xs: list[float] = []
    ys: list[float] = []
    most_held = 0
    for run in range(150):
        x = _rows(rng)
        y = _timed(rng, _before(x)) * (3.0 if run in (100, 101) else 1.0)
        xs.append(x)
        ys.append(y)
        stats = ols_update(stats, x, y)
        most_held = max(most_held, stats.get("held_n", 0))
    assert most_held >= 2, "the stragglers were never held apart from the line"
    assert stats["resets"] == 0
    assert stats["held_n"] == 0

    weights = [_FORGET ** (len(xs) - 1 - i) for i in range(len(xs))]
    total = sum(weights)
    mx = sum(w * x for w, x in zip(weights, xs, strict=True)) / total
    my = sum(w * y for w, y in zip(weights, ys, strict=True)) / total
    pairs = list(zip(weights, xs, ys, strict=True))
    assert stats["n"] == pytest.approx(total, rel=1e-12)
    assert stats["mx"] == pytest.approx(mx, rel=1e-12)
    assert stats["my"] == pytest.approx(my, rel=1e-12)
    assert stats["m2x"] == pytest.approx(sum(w * (x - mx) ** 2 for w, x, _ in pairs), rel=1e-9)
    assert stats["m2y"] == pytest.approx(sum(w * (y - my) ** 2 for w, _, y in pairs), rel=1e-9)
    assert stats["cxy"] == pytest.approx(
        sum(w * (x - mx) * (y - my) for w, x, y in pairs), rel=1e-9
    )
