"""Shared OLS sufficient statistics for Kyber's learned crossover models.

Several learned thresholds are the solution of "where does line A overtake line B" —
the GPU/CPU backend crossover (`kyber.gpu.adaptive`) and the broadcast / sort-merge
crossovers (`kyber.learned_tuning.crossover`). Each folds `(x, y)` observations into
the same running statistics plus an observed x-range, then fits a line.

Only the *pure* halves live here: `ols_update` builds the new statistics dict and
`fit_ols` solves it. Each caller keeps its own write sink (one folds through
`hub.update_keyed_param`, the other through `plan_cache.record_write` so a learned
write invalidates cached plans), because *where* the statistics are persisted is a
per-model decision — but *how a line is identified from them* must not be.

That split is the point. These two `_fit` bodies were copies, and they diverged: the
relative-spread guard below was added to one after a measured failure and never
reached the other, so the same clustered-sample garbage fit that had been diagnosed
and fixed in one model was still live in the other. One implementation, one guard.

A line is also only true of the regime that drew it. A cumulative fit never forgets: after a
4x throughput change or a slope reversal it stayed a blend of both regimes, and its R² fell
under the trust gate, so the threshold sat on its default for good. Replayed over 40 seeds,
none recovered within 400 runs. So every update first holds the new run against the current
line (`_drift_score`). A run the line cannot explain waits apart from it until the evidence
rules: a sustained shift restarts the line, so every reader falls back as though it had never
existed (to a broader line, or to its default) until the new regime has `MIN_SAMPLES` runs, and
a passing outlier is merged back. Older runs are also discounted (`_FORGET`), which retires a
regime the detector missed. `tests/unit/test_ols_drift.py` replays the shifts and the
stationary traces.
"""

from __future__ import annotations

import math

__all__ = ["MIN_SAMPLES", "fit_ols", "ols_update"]

# Trust a fit only after enough spread-out samples — single-run timings are noisy, so a
# handful of points can swing the intercept wildly. This keeps the (already well-chosen)
# config default in charge until there is real evidence, and the loop stays conservative.
MIN_SAMPLES = 8

# The x-spread a bucket needs, as a fraction of its magnitude, before a line is identifiable
# from it. 1% of the largest observed input: enough that the samples describe genuinely
# different input sizes rather than one size measured repeatedly.
_MIN_RELATIVE_SPREAD = 0.01

# The fraction of the response's variance the line must explain before it is trusted.
#
# Spread in `x` makes a slope *identifiable*; it does not make it *real*. Eight runs spread
# across a decade of input sizes whose times are dominated by unrelated noise still produce a
# line, and that line's intercept is the whole numerator of a crossover threshold. R² is the
# direct measure of whether the line explains anything: at 0.5 the input size accounts for
# half the variation in time, which for a cost model that is *claiming* time is linear in rows
# is a low bar to clear — and a bucket that cannot clear it should not be moving a threshold.
_MIN_R_SQUARED = 0.5

# Each run discounts every earlier one by this factor, so a fit weighs roughly its last 512
# runs. The horizon is long on purpose. It is the backstop for a shift the detector misses,
# not the way a shift is found. On a stationary two-arm crossover, a 64-run horizon moved the
# threshold across a decision step 4 to 8 times as often as an unweighted fit; 512 runs, within
# 15% as often.
_FORGET = 1.0 - 1.0 / 512.0

# The drift detector: a one-sided CUSUM over each run's squared standardized prediction error.
#
# A line is tested only once it has this many runs, so its residual variance has 14 degrees of
# freedom. Testing at `MIN_SAMPLES`, with 6, raised false alarms on a freshly fitted line.
_DRIFT_MIN_SAMPLES = 2 * MIN_SAMPLES
# A run counts for at most this squared error (three standard errors), so one straggler cannot
# raise an alarm alone. The slack is twice what a run on the line scores on average (a
# chi-squared variable with one degree of freedom has mean 1), so evidence drains between
# stragglers. At 25, an alarm takes at least four runs far off the line in a row.
_SCORE_CAP = 9.0
_SCORE_SLACK = 2.0
_DRIFT_ALARM = 25.0
# A prediction error under this fraction of the prediction is never evidence of a shift,
# however tight the noise: it is too small to move a threshold, and an exactly linear series
# has a residual variance of rounding error, against which any error is enormous. The same
# 10% the learning loop calls material.
_MATERIAL_ERROR = 0.10

# The fields that describe the line itself, as opposed to the detector's state around it.
_LINE_FIELDS = ("n", "mx", "my", "m2x", "m2y", "cxy", "xmin", "xmax")


def _weight_of(runs: int) -> float:
    """The weight `runs` consecutive runs carry under `_FORGET`, summed the way `_fold` sums it."""
    weight = 0.0
    for _ in range(runs):
        weight = weight * _FORGET + 1.0
    return weight


# The gates count runs, while `n` holds their discounted weight: 8 runs weigh 7.95, so compared
# with the count itself the gate would quietly want a ninth. Less a rounding margin, because a
# line with held runs merged back sums the same weights in another order.
_MIN_WEIGHT = _weight_of(MIN_SAMPLES) - 1e-9
_DRIFT_MIN_WEIGHT = _weight_of(_DRIFT_MIN_SAMPLES) - 1e-9


def ols_update(s: dict, x: float, y: float) -> dict:
    """The OLS statistics in `s` extended by one `(x, y)` observation.

    Pure — returns a new dict for the caller to persist through its own sink. `xmin`/`xmax`
    track the observed x-range so `fit_ols` can tell a genuinely spread-out sample from a
    cluster of runs at one input size, which cannot identify a slope however many there are.

    The accumulated state is **centered** (running means and co-moments), not the textbook
    power sums `(Σx, Σy, Σx², Σxy)`. Power sums are mergeable and compact, but recovering the
    slope from them requires forming `n·Σx² - (Σx)²` — a subtraction of two numbers that agree
    to fourteen digits whenever the runs are clustered, so the difference is float noise and
    the fitted line is noise scaled by it. This is the same cancellation the variance and
    covariance aggregates were rewritten to avoid, and the same fix: accumulate the centered
    quantity directly, with West's weighted-update form so the state stays streaming.

    A dict in the old power-sum shape is not upgraded in place (its centered moments cannot
    be recovered without cancellation, which is the whole point); it is discarded and the
    bucket restarts. A learned threshold is an optimization, so a rebuild costs a few runs of
    the config default — never a wrong answer.

    Beside the line, the state carries the drift detector: `cusum`, its evidence of a shift;
    `held`, the runs since that evidence started, kept out of the line (`held_n` counts them);
    and `resets`, how many shifts it has acted on.

    A run with a non-finite `x` or `y` is not evidence and leaves the state as it was: the
    callers' `<= 0` guards let a NaN through, and one NaN in the moments is a NaN in every
    later fit of the line.

    Args:
        s: The prior statistics, or an empty dict to start a new bucket.
        x: The observation's independent value (typically a row count).
        y: The observation's dependent value (typically a wall time in ms).

    Returns:
        The updated statistics dict.
    """
    if not (math.isfinite(x) and math.isfinite(y)):
        return dict(s)
    prior = s if _is_centered(s) else {}
    line = {k: prior[k] for k in _LINE_FIELDS if k in prior}
    held = prior.get("held") or {}
    held_n = int(prior.get("held_n", 0))
    resets = int(prior.get("resets", 0))
    score = _drift_score(line, x, y)
    # With no line to test against there is nothing to have drifted from.
    cusum = (
        0.0 if score is None else max(0.0, float(prior.get("cusum", 0.0)) + score - _SCORE_SLACK)
    )
    if cusum > _DRIFT_ALARM:
        # A material shift. The line restarts from this run alone and is untrusted until it has
        # `MIN_SAMPLES` runs, so its readers fall back as though it did not exist. Not from the
        # held runs: evidence can start building on ordinary noise a run before the change, and
        # one pre-change run in a fresh line held it under the R² gate for over a hundred runs.
        line, held, held_n, cusum, resets = _fold({}, x, y), {}, 0, 0.0, resets + 1
    elif cusum > 0.0:
        held, held_n = _fold(held, x, y), held_n + 1
    else:
        line, held, held_n = _fold(_merged(line, held, held_n), x, y), {}, 0
    return {**line, "cusum": cusum, "held": held, "held_n": held_n, "resets": resets}


def fit_ols(s: dict) -> tuple[float, float] | None:
    """`(intercept, slope)` from the accumulated statistics, or `None` when unidentifiable.

    Returns `None` rather than a garbage line whenever the samples cannot support a fit, so
    every caller falls back to its config default. Three things must hold:

    * **enough samples** — a handful of single-run timings can swing an intercept wildly;
    * **enough spread in `x`** — runs clustered at one input size cannot identify a slope
      however many of them there are. Measured: 8 runs at ~10M rows spread over 3 rows, with
      ±0.5 ms of ordinary jitter on a 100 ms measurement, fit an intercept of 954,873 (true
      100) and a sign-flipped slope;
    * **the line must explain the data** — `R² = C_xy² / (M2x·M2y)`, the fraction of the
      response's variance attributable to `x`. Spread makes a slope identifiable; it does not
      make it real, and a threshold moved by a line that explains nothing is worse than the
      default it replaced.

    Runs the drift detector is holding apart (`ols_update`) are not part of the fit.

    Args:
        s: The accumulated statistics, as produced by `ols_update`.

    Returns:
        The fitted `(intercept, slope)`, or `None` if the data cannot identify a line.
    """
    if not _is_centered(s):
        return None  # legacy power-sum state: rebuild rather than fit from it
    n = float(s.get("n", 0.0))
    xmin, xmax = float(s.get("xmin", 0.0)), float(s.get("xmax", 0.0))
    if n < _MIN_WEIGHT or xmax <= xmin:
        return None
    if xmax - xmin < _MIN_RELATIVE_SPREAD * abs(xmax):
        return None
    m2x = float(s.get("m2x", 0.0))
    m2y = float(s.get("m2y", 0.0))
    cxy = float(s.get("cxy", 0.0))
    if m2x <= 0.0:
        return None
    if m2y > 0.0 and (cxy * cxy) / (m2x * m2y) < _MIN_R_SQUARED:
        return None
    slope = cxy / m2x
    return float(s.get("my", 0.0)) - slope * float(s.get("mx", 0.0)), slope


def _drift_score(line: dict, x: float, y: float) -> float | None:
    """How far `(x, y)` falls off `line`, as a capped squared standardized error.

    The error is standardized by the line's prediction variance at `x`, which grows with the
    distance from the observed mean, so a run outside the observed range is not mistaken for a
    shift merely because the line is less certain there. `None` when `line` is too young or too
    weak to test against.
    """
    if float(line.get("n", 0.0)) < _DRIFT_MIN_WEIGHT:
        return None
    fit = fit_ols(line)
    if fit is None:
        return None
    n, mx, m2x = float(line["n"]), float(line["mx"]), float(line["m2x"])
    residual = max(float(line["m2y"]) - float(line["cxy"]) ** 2 / m2x, 0.0) / (n - 2.0)
    predicted = fit[0] + fit[1] * x
    variance = residual * (1.0 + 1.0 / n + (x - mx) ** 2 / m2x)
    variance = max(variance, (_MATERIAL_ERROR * predicted) ** 2)
    error = y - predicted
    if variance <= 0.0:
        return _SCORE_CAP if error else 0.0
    return min(error * error / variance, _SCORE_CAP)


def _fold(s: dict, x: float, y: float) -> dict:
    """`s`'s line, discounted by `_FORGET`, with `(x, y)` added at weight one.

    Welford's update in West's weighted form: discounting scales the weight and the
    co-moments and leaves the means, and each co-moment then gains the deviation from the
    *old* mean times the deviation from the *new* one, which is exact and never forms a
    difference of large sums.
    """
    n = float(s.get("n", 0.0)) * _FORGET + 1.0
    mx = float(s.get("mx", 0.0))
    my = float(s.get("my", 0.0))
    dx = x - mx
    dy = y - my
    mx += dx / n
    my += dy / n
    return {
        "n": n,
        "mx": mx,
        "my": my,
        "m2x": float(s.get("m2x", 0.0)) * _FORGET + dx * (x - mx),
        "m2y": float(s.get("m2y", 0.0)) * _FORGET + dy * (y - my),
        "cxy": float(s.get("cxy", 0.0)) * _FORGET + dx * (y - my),
        "xmin": min(float(s.get("xmin", x)), x),
        "xmax": max(float(s.get("xmax", x)), x),
    }


def _merged(line: dict, held: dict, held_n: int) -> dict:
    """`line` with the `held_n` runs in `held` folded back in, as if never held apart.

    The pairwise combination of two centered accumulators (Chan et al.), with `line`
    discounted once for each held run first, which gives every run the weight sequential
    folding would have.
    """
    if not held:
        return line
    if not line:
        return held
    decay = _FORGET**held_n
    n_line, n_held = float(line["n"]) * decay, float(held["n"])
    n = n_line + n_held
    dx = float(held["mx"]) - float(line["mx"])
    dy = float(held["my"]) - float(line["my"])
    pooled = n_line * n_held / n
    return {
        "n": n,
        "mx": float(line["mx"]) + dx * n_held / n,
        "my": float(line["my"]) + dy * n_held / n,
        "m2x": float(line["m2x"]) * decay + float(held["m2x"]) + dx * dx * pooled,
        "m2y": float(line["m2y"]) * decay + float(held["m2y"]) + dy * dy * pooled,
        "cxy": float(line["cxy"]) * decay + float(held["cxy"]) + dx * dy * pooled,
        "xmin": min(float(line["xmin"]), float(held["xmin"])),
        "xmax": max(float(line["xmax"]), float(held["xmax"])),
    }


def _is_centered(s: dict) -> bool:
    """Whether `s` carries the centered state (as opposed to a legacy power-sum dict)."""
    return "m2x" in s and "cxy" in s
