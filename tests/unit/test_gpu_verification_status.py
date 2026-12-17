"""A device result earns device credit only when nothing replaced or failed to check it.

Audit items A2 and G2. `shadow_verify` returned a table and nothing else, so the route could
not tell a verified device answer from the CPU engine's replacement. A deliberately wrong
device table was replaced by the CPU's answer, and the route still wrote a successful GPU
timing for the crossover learner and counted a device run in the ledger the GPU benchmark
reads `on_device` from. A check the CPU engine could not run was no different: the unchecked
device answer was learned from as though it had been verified.
"""

from __future__ import annotations

from types import SimpleNamespace

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.errors import BackendError
from batcher.api import executors
from batcher.api.terminal.gpu_backend import route
from batcher.api.terminal.gpu_backend.audit import gpu_ledger, reset_gpu_ledger
from batcher.api.terminal.gpu_backend.verify import ACCEPTED, FAILED, REPLACED, shadow_verify
from batcher.config import option_context
from batcher.kyber.gpu.policy import GpuDecision

pytestmark = pytest.mark.unit

_RIGHT = {"k": [1, 2], "s": [3.0, 3.0]}
_WRONG = {"k": [1, 2], "s": [5.0, 6.0]}
_REPLACED = "shadow verify replaced the device result"


@pytest.fixture
def query():
    return (
        bt.from_pydict({"k": [1, 1, 2], "v": [1.0, 2.0, 3.0]})
        .group_by("k")
        .agg(s=bt.col("v").sum())
    )


@pytest.fixture
def device(monkeypatch):
    """A one-GPU cluster whose device answers `device.table`, and the timings it records."""
    state = SimpleNamespace(table=pa.table(_RIGHT), timings=[])
    # `route` rather than the package: `try_gpu_collect` resolves these from its own module
    # globals, so patching the facade would be a no-op that still passes.
    monkeypatch.setattr(route, "_cluster_gpu_count", lambda: 1)
    monkeypatch.setattr(route, "_warm_fleet", lambda: None)
    monkeypatch.setattr(route, "_translated", lambda *_a, **_k: state.table)
    monkeypatch.setattr(
        "batcher.kyber.gpu.policy.decide_gpu_backend",
        lambda *_a, **_k: GpuDecision(True, False, "test", 3, 1),
    )
    monkeypatch.setattr(route, "_record_gpu_timing", lambda *a, **_k: state.timings.append(a))
    reset_gpu_ledger()
    yield state
    reset_gpu_ledger()


def _oracle_down(monkeypatch) -> None:
    def boom(*_args, **_kwargs):
        raise RuntimeError("the CPU engine is unavailable")

    monkeypatch.setattr(executors, "select", boom)


def _run(query, *, force: bool = True) -> pa.Table:
    out = route.try_gpu_collect(query._plan, query._sources, None, force=force)
    assert out is not None
    return out.sort_by("k")


def test_a_wrong_device_answer_is_replaced_and_earns_no_device_credit(query, device):
    device.table = pa.table(_WRONG)
    with option_context("distributed.gpu_shadow_verify", True):
        assert _run(query).to_pydict() == _RIGHT
    assert device.timings == []
    assert gpu_ledger().ran == 0
    assert gpu_ledger().declined == {_REPLACED: 1}


def test_an_answer_the_cpu_engine_could_not_check_is_not_learned_from(query, device, monkeypatch):
    _oracle_down(monkeypatch)
    with option_context("distributed.gpu_shadow_verify", True):
        assert _run(query).to_pydict() == _RIGHT
    # Still the device's answer, so still a device run -- but not evidence it is right.
    assert device.timings == []
    assert gpu_ledger().ran == 1


def test_a_verified_device_answer_is_learned_from_and_counted(query, device):
    """The positive control: the same route, with nothing wrong, records one of each."""
    with option_context("distributed.gpu_shadow_verify", True):
        assert _run(query).to_pydict() == _RIGHT
    assert len(device.timings) == 1
    assert gpu_ledger().ran == 1


def test_an_unchecked_device_answer_is_still_learned_from(query, device):
    """Shadow-verify is off by default, so this is every production device run."""
    assert _run(query).to_pydict() == _RIGHT
    assert len(device.timings) == 1
    assert gpu_ledger().ran == 1


def test_under_gpu_require_a_replaced_answer_fails_the_query(query, device):
    device.table = pa.table(_WRONG)
    with (
        option_context("distributed.gpu_shadow_verify", True),
        option_context("distributed.gpu_require", True),
        pytest.raises(BackendError, match=_REPLACED),
    ):
        route.try_gpu_collect(query._plan, query._sources, None, force=True)
    assert device.timings == []
    assert gpu_ledger().declined == {_REPLACED: 1}


def test_under_gpu_require_auto_still_takes_the_replacement(query, device):
    """`backend="auto"` asks for Kyber's choice, not for the device, so it never raises."""
    device.table = pa.table(_WRONG)
    with (
        option_context("distributed.gpu_shadow_verify", True),
        option_context("distributed.gpu_require", True),
    ):
        assert _run(query, force=False).to_pydict() == _RIGHT
    assert device.timings == []


@pytest.mark.parametrize(
    ("device_answer", "oracle_up", "expected", "status"),
    [
        (_RIGHT, True, _RIGHT, ACCEPTED),
        (_WRONG, True, _RIGHT, REPLACED),
        (_WRONG, False, _WRONG, FAILED),
    ],
)
def test_shadow_verify_says_which_answer_it_returned(
    query, monkeypatch, device_answer, oracle_up, expected, status
):
    if not oracle_up:
        _oracle_down(monkeypatch)
    out, got = shadow_verify(query._plan, query._sources, [], pa.table(device_answer))
    assert (out.sort_by("k").to_pydict(), got) == (expected, status)
