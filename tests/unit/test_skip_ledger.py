"""A lane missing a backend it installs fails, and every skip lands in a ledger with its reason.

Review action QA05. Each case runs a child pytest session with the repository's own
`tests/conftest.py` loaded as a plugin, so what is tested is the wiring a real run uses:

* ``BATCHER_EXPECTED_BACKENDS`` naming a module that is absent stops the run before any test,
  where it used to let every test needing it skip and the lane read green.
* One that is present changes nothing.
* ``BATCHER_SKIP_LEDGER`` records a module skipped at collection with the module it names,
  a test that skipped itself with its reason, and a failure the conftest turned into a skip
  marked as converted. An expected failure (``xfail``) is not a skip and is not recorded.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_TESTS = Path(__file__).resolve().parents[1]
_PYTHON = _TESTS.parent / "python"
_ABSENT = "batcher_absent_backend_zz"

_COLLECT_SKIP = f"""
import pytest

pytest.importorskip("{_ABSENT}")


def test_never_collected():
    pass
"""

_RUNTIME = """
import pytest


def test_passes():
    pass


def test_skips_itself():
    pytest.skip("not on this host")


@pytest.mark.xfail(strict=True)
def test_fails_as_expected():
    assert False


def test_reaches_an_absent_backend():
    raise ModuleNotFoundError("No module named '{backend}'", name="{backend}")
"""


def _absent_backend() -> str:
    """An optional backend the conftest will find absent here, so it has a failure to convert."""
    absent = [
        b for b in ("vllm", "tensorflow", "torch", "ray") if importlib.util.find_spec(b) is None
    ]
    assert absent, "every optional backend is installed here, so no failure can be converted"
    return absent[0]


def _run(tmp_path: Path, backend: str = "vllm", **env: str) -> subprocess.CompletedProcess:
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "test_collect_skip.py").write_text(_COLLECT_SKIP)
    (suite / "test_runtime.py").write_text(_RUNTIME.format(backend=backend))
    environ = {**os.environ, "PYTHONPATH": os.pathsep.join([str(_TESTS), str(_PYTHON)]), **env}
    for name in ("BATCHER_EXPECTED_BACKENDS", "BATCHER_SKIP_LEDGER"):
        if name not in env:
            environ.pop(name, None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(suite),
            "-q",
            "-p",
            "conftest",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_a_missing_expected_backend_stops_the_lane(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.json"
    run = _run(
        tmp_path, BATCHER_EXPECTED_BACKENDS=f"json,{_ABSENT}", BATCHER_SKIP_LEDGER=str(ledger)
    )
    assert run.returncode == pytest.ExitCode.USAGE_ERROR, run.stdout + run.stderr
    assert f"this lane expects {_ABSENT} installed" in run.stderr
    assert "passed" not in run.stdout  # no test ran
    environment = json.loads(ledger.read_text())["environment"]
    assert environment["missing_expected_backends"] == [_ABSENT]


def test_an_expected_backend_that_is_present_changes_nothing(tmp_path: Path) -> None:
    run = _run(tmp_path, BATCHER_EXPECTED_BACKENDS="json")
    assert run.returncode == pytest.ExitCode.OK, run.stdout + run.stderr


def test_the_ledger_records_every_skip_and_why(tmp_path: Path) -> None:
    backend = _absent_backend()
    ledger = tmp_path / "ledger.json"
    run = _run(tmp_path, backend, BATCHER_SKIP_LEDGER=str(ledger))
    assert run.returncode == pytest.ExitCode.OK, run.stdout + run.stderr
    assert "3 skip(s), by missing module:" in run.stdout
    for counted in (f"{_ABSENT}: 1", f"{backend}: 1", "none named: 1"):
        assert counted in run.stdout
    recorded = json.loads(ledger.read_text())
    skips = {Path(s["nodeid"]).name: s for s in recorded["skips"]}
    assert set(skips) == {
        "test_collect_skip.py",
        "test_runtime.py::test_skips_itself",
        "test_runtime.py::test_reaches_an_absent_backend",
    }
    collected = skips["test_collect_skip.py"]
    assert (collected["when"], collected["missing_module"]) == ("collect", _ABSENT)
    itself = skips["test_runtime.py::test_skips_itself"]
    assert "not on this host" in itself["reason"] and not itself["converted"]
    converted = skips["test_runtime.py::test_reaches_an_absent_backend"]
    assert (converted["converted"], converted["missing_module"]) == (True, backend)
    assert recorded["environment"]["optional_backends"][backend] is False
