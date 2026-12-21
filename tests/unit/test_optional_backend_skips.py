"""The suite's absent-backend skip must convert only failures an absent backend caused.

`tests/conftest.py` turns a test failure into a skip when an optional backend CI does not
install (Ray, torch, ...) is the reason. A skip is a green result, so a matcher that fires
on the wrong failure hides a real one: it matched the backend's name as a *substring*, so
with Ray absent any `BackendError` mentioning an "ndarray" was skipped, and it probed
"cuda" as an importable module, which it never is, so a CUDA-mentioning failure was
skipped even on a host with a GPU.

The root conftest is loaded under a name of its own for the same reason `_harness` exists:
``import conftest`` binds to whichever directory's conftest was imported first.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

from batcher._internal.errors import BackendError, MissingDependencyError

pytestmark = pytest.mark.unit

_CONFTEST = pathlib.Path(__file__).resolve().parents[1] / "conftest.py"


@pytest.fixture
def skips(monkeypatch):
    """The root conftest as a module, with Ray, torch and CUDA recorded as absent."""
    spec = importlib.util.spec_from_file_location("_root_conftest_under_test", _CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_MISSING_BACKENDS", frozenset({"ray", "torch", "cuda"}))
    return module


@pytest.mark.parametrize(
    "message",
    [
        "cannot convert an ndarray of dtype object",
        "expected a pyarrow Array, got a ChunkedArray",
        "array_agg over an empty group",
        "torch_predictor needs a zero-arg factory",
    ],
)
def test_a_word_containing_a_backend_name_is_a_real_failure(skips, message):
    assert skips._absent_backend(BackendError(message)) is None


@pytest.mark.parametrize(
    ("error", "backend"),
    [
        (
            BackendError("distributed execution requires Ray: pip install 'batcher-engine[ray]'"),
            "ray",
        ),
        (BackendError("gpu_groupby_agg needs a CUDA-capable torch on a GPU device"), "torch"),
        (MissingDependencyError("ray.data interop requires ray, which is not installed"), "ray"),
    ],
)
def test_an_error_naming_an_absent_backend_is_skipped_as_that_backend(skips, error, backend):
    assert skips._absent_backend(error) == backend


def test_a_missing_module_is_matched_by_its_import_name(skips):
    assert skips._absent_backend(ModuleNotFoundError("no ray", name="ray.util")) == "ray"
    assert skips._absent_backend(ModuleNotFoundError("no rayon", name="rayon")) is None


def test_a_backend_error_wrapping_the_missing_import_is_skipped(skips):
    try:
        try:
            raise ModuleNotFoundError("No module named 'ray'", name="ray")
        except ImportError as missing:
            raise BackendError("distributed execution is unavailable") from missing
    except BackendError as wrapped:
        assert skips._absent_backend(wrapped) == "ray"


def test_cuda_is_present_wherever_the_gpu_driver_is(skips, monkeypatch):
    monkeypatch.setattr(skips.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert skips._backend_available("cuda")
    monkeypatch.setattr(skips.shutil, "which", lambda name: None)
    assert not skips._backend_available("cuda")
