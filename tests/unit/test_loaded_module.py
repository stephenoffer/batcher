"""A module another thread is still importing is not loaded yet.

Seven guards asked ``sys.modules.get("torch")`` to learn whether torch was there without paying
for an import. A module enters `sys.modules` when its import starts, so a second thread that
looked mid-import got a half-built module, and a GPU stage's no-autograd wrapper raised
``AttributeError: partially initialized module 'torch' has no attribute 'no_grad'`` -- seen on
a stage whose model imported torch in its first call while the stage's second call ran.
`batcher._internal.optional.loaded` answers that case as "not loaded", which is what it is.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types

import pytest

from batcher._internal.optional import loaded
from batcher.ml.gpu import inference_mode_call

pytestmark = pytest.mark.unit


def _half_imported(name: str) -> types.ModuleType:
    """A module as `sys.modules` holds it while its import is still running."""
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    module.__spec__._initializing = True
    return module


def test_a_finished_module_is_loaded():
    import json

    assert loaded("json") is json


def test_an_absent_module_is_not_loaded():
    assert loaded("batcher_no_such_module") is None


def test_a_module_mid_import_is_not_loaded(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _half_imported("torch"))
    assert loaded("torch") is None


def test_a_gpu_call_runs_while_torch_is_still_importing(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", _half_imported("torch"))
    calls: list[str] = []

    def model(batch):
        calls.append(batch)
        return batch

    assert inference_mode_call(model)("batch") == "batch"
    assert calls == ["batch"]
