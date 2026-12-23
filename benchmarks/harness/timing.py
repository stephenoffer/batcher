"""How engines' queries are timed against each other, and what is kept of the timings.

A minimum is an optimistic tail rather than a typical latency: it rewards the one quiet run.
So every repetition is kept, the headline is the median of *paired* per-round ratios, and
best-of-N stays beside it as a description, not a claim.

**Engines are timed in rounds.** Timing one engine's repetitions back to back lets a slow
drift, such as another tenant, thermal throttling or a filling cache, land on one engine's
samples and not the other's. `interleaved_samples` instead times every engine once per round,
each round in a fresh seeded shuffle, so they share conditions and no position in a round
favours one engine. Round *i* of one engine pairs with round *i* of another, and the ratio
within a round is what the drift largely cancels out of (`paired_ratio`). An engine that holds
the cluster between calls is still timed in blocks, by the caller (`compare`).

**Each phase is kept apart.** The *first* call is the correctness run, the only cold one in an
isolated child (`--isolate`). The next is an untimed warm-up whose time is kept as `warm_ms`,
the first run on a warm plan. The rounds after it are the steady state. A 95th percentile needs
`P95_MIN_SAMPLES` of them: below that, nearest-rank p95 is simply the slowest run, so none is
given.

The CPU figure is `time.process_time`, which sees every thread of *this* process and nothing
outside it: an engine whose work runs in another process (a Spark JVM, Ray workers)
under-reports, and the figure is labelled in-process for that reason.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass, field

__all__ = [
    "P95_MIN_SAMPLES",
    "Paired",
    "Timing",
    "bench",
    "bench_samples",
    "geomean_interval",
    "interleaved_samples",
    "paired_ratio",
    "timed_call",
]

#: Fewer timed runs than this and a nearest-rank 95th percentile is just the slowest one.
P95_MIN_SAMPLES = 20

#: A call: ``fn -> (result, wall_ms, in_process_cpu_ms)``. Swappable so tests can drive a clock.
Call = Callable[[Callable[[], object]], tuple[object, float, float]]


@dataclass
class Timing:
    """Every repetition of one engine's query, wall and in-process CPU, in milliseconds."""

    wall_ms: list[float] = field(default_factory=list)
    cpu_ms: list[float] = field(default_factory=list)
    warm_ms: float | None = None

    @property
    def best(self) -> float:
        return min(self.wall_ms) if self.wall_ms else math.inf

    def quantile(self, q: float) -> float | None:
        """The `q` quantile of the wall times (nearest-rank), or ``None`` with no samples."""
        if not self.wall_ms:
            return None
        ordered = sorted(self.wall_ms)
        rank = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
        return ordered[rank]

    @property
    def p95(self) -> float | None:
        """The 95th percentile, or ``None`` with fewer than `P95_MIN_SAMPLES` runs."""
        return self.quantile(0.95) if len(self.wall_ms) >= P95_MIN_SAMPLES else None


def timed_call(fn: Callable[[], object]) -> tuple[object, float, float]:
    """Call `fn` once. Returns ``(result, wall_ms, in_process_cpu_ms)``."""
    c0, t0 = time.process_time(), time.perf_counter()
    out = fn()
    wall = (time.perf_counter() - t0) * 1000.0
    return out, wall, (time.process_time() - c0) * 1000.0


def bench_samples(fn: Callable[[], object], runs: int = 5, warmup: bool = True) -> Timing:
    """Time `fn` `runs` times, after one untimed warm-up unless `warmup` is false."""
    timings, errors = interleaved_samples({"fn": fn}, runs, seed="", warmup=warmup)
    if errors:
        raise errors["fn"]
    return timings["fn"]


def bench(fn: Callable[[], object], runs: int = 5) -> float:
    """Time ``fn`` best-of-``runs`` in milliseconds (one warm-up first)."""
    return bench_samples(fn, runs).best


def interleaved_samples(
    fns: dict[str, Callable[[], object]],
    runs: int,
    seed: str,
    *,
    warmup: bool = True,
    on_start: Callable[[str], None] | None = None,
    call: Call = timed_call,
) -> tuple[dict[str, Timing], dict[str, Exception]]:
    """Time every function once per round, each round in an order shuffled from `seed`.

    Args:
        fns: Each engine's query, by engine name.
        runs: How many rounds.
        seed: Seeds the shuffles, so a case is timed in the same orders on every run.
        warmup: Whether each engine first makes one untimed call, kept as `warm_ms`.
        on_start: Called with an engine's name before each of its calls.
        call: Times one call.

    Returns:
        Each engine's timings, and the exception of any engine whose call raised. An engine
        that raises sits out the remaining rounds; the others carry on.
    """
    timings = {name: Timing() for name in fns}
    errors: dict[str, Exception] = {}
    shuffle = random.Random(seed).shuffle
    for round_no in range(runs + (1 if warmup else 0)):
        order = [name for name in fns if name not in errors]
        shuffle(order)
        for name in order:
            if on_start is not None:
                on_start(name)
            try:
                _, wall, cpu = call(fns[name])
            except Exception as exc:  # recorded per engine; the round carries on
                errors[name] = exc
                continue
            if warmup and round_no == 0:
                timings[name].warm_ms = wall
            else:
                timings[name].wall_ms.append(wall)
                timings[name].cpu_ms.append(cpu)
    return {n: t for n, t in timings.items() if n not in errors}, errors


@dataclass(frozen=True)
class Paired:
    """The median of per-round ratios ``a/b``, with a 95% interval when the rounds allow one."""

    median: float
    low: float | None
    high: float | None
    rounds: int


def paired_ratio(a: Timing, b: Timing) -> Paired | None:
    """The median of ``a``'s time over ``b``'s, round by round, or ``None`` with no rounds.

    The interval is the distribution-free one for a median: the order statistics a binomial
    count puts at least 95% coverage between. It needs six rounds; with fewer, none exists
    and none is given.
    """
    ratios = sorted(x / y for x, y in zip(a.wall_ms, b.wall_ms, strict=False) if y > 0)
    if not ratios:
        return None
    n, k = len(ratios), 0
    while math.fsum(math.comb(n, i) for i in range(k + 1)) / 2**n <= 0.025:
        k += 1
    low, high = (ratios[k - 1], ratios[n - k]) if k else (None, None)
    return Paired(statistics.median(ratios), low, high, n)


def geomean_interval(ratios: list[float], seed: str = "") -> tuple[float, float] | None:
    """A 95% bootstrap interval for the geomean of `ratios`, resampling the cases.

    This measures how much a suite's figure depends on which queries it holds, which across
    a suite outweighs the noise in any one of them. Seeded, so a record re-renders the same.
    """
    if len(ratios) < 2:
        return None
    logs = [math.log(r) for r in ratios]
    pick = random.Random(seed).choices
    means = sorted(math.fsum(pick(logs, k=len(logs))) / len(logs) for _ in range(2000))
    return math.exp(means[49]), math.exp(means[1949])
