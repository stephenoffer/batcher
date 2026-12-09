"""`kyber.estimate_is_reliable` asks the question the adaptive loop re-plans on.

A signature is reliable when no recorded q-error would have made a stage boundary re-plan,
and the re-plan test is a symmetric q-error within a factor of `1 + reoptimize_error`
(`api.adaptive.gating._estimate_accurate`, 3x at the default). The reliability gate used to
bound by `reoptimize_error` itself (2x), so a history every re-plan would have accepted still
read as unproven, and the route bandit kept paying to explore staging on it.
"""

from __future__ import annotations

import math
from collections import deque

import pytest

import batcher.kyber.learning as learning
from batcher.config import Config, OptimizerConfig, config_context
from batcher.kyber import estimate_is_reliable

pytestmark = pytest.mark.unit


def _history(monkeypatch: pytest.MonkeyPatch, *ratios: float) -> None:
    samples = deque(math.log(r) for r in ratios)
    monkeypatch.setattr(learning, "q_error_window", lambda _hub, _sig, _window: samples)


@pytest.mark.parametrize("ratio", [2.5, 1 / 2.5])
def test_a_miss_the_loop_would_not_replan_on_is_reliable(monkeypatch, ratio):
    _history(monkeypatch, ratio, ratio)
    with config_context(Config().replace(optimizer=OptimizerConfig(reoptimize_error=2.0))):
        assert estimate_is_reliable(object(), "sig")


@pytest.mark.parametrize("ratio", [3.5, 1 / 3.5])
def test_a_miss_past_the_replan_band_is_not(monkeypatch, ratio):
    _history(monkeypatch, 1.0, ratio)
    with config_context(Config().replace(optimizer=OptimizerConfig(reoptimize_error=2.0))):
        assert not estimate_is_reliable(object(), "sig")


def test_a_tolerance_below_one_still_means_a_band(monkeypatch):
    """`reoptimize_error=0.5` is a 1.5x band, not "nothing is ever reliable"."""
    _history(monkeypatch, 1.2, 1 / 1.2)
    with config_context(Config().replace(optimizer=OptimizerConfig(reoptimize_error=0.5))):
        assert estimate_is_reliable(object(), "sig")
