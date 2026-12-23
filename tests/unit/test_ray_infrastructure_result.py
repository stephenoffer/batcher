"""A Ray that cannot start is one infrastructure result; a wrong answer is still a failure.

Review action QA06. Each distributed test module brings Ray up through `_ray_cluster`'s
fixture, and each used to retry a Ray that could not start and then error every test it
held, so one refused GCS connection read as hundreds of query failures. These tests run a
child pytest session against a stand-in ``ray`` package, so they need no Ray and run in CI:

* GCS refuses the connection: the run fails, the failure is printed once naming its stage,
  and every dependent test is skipped as unverified, in each module, with no retry.
* Ray comes up but a task cannot run: the failure names the ``task`` stage.
* Ray works and a test asserts a wrong answer: that test fails as itself, and no
  infrastructure failure is reported.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_TESTS = Path(__file__).resolve().parents[1]
_PYTHON = _TESTS.parent / "python"

_FAKE_RAY = """
import os

MODE = os.environ["FAKE_RAY_MODE"]
_up = False


def is_initialized():
    return _up


def init(*args, **kwargs):
    global _up
    with open(os.environ["FAKE_RAY_LOG"], "a") as log:
        print("init", file=log)
    if MODE == "gcs_down":
        raise ConnectionError("Failed to connect to GCS at address 127.0.0.1:1")
    _up = True


def shutdown():
    global _up
    _up = False


def cluster_resources():
    return {"CPU": 4.0}


class util:  # the preflight's Flight probe advertises the node's address
    @staticmethod
    def get_node_ip_address():
        return "127.0.0.1"


class _Ref:
    def __init__(self, thunk):
        self.thunk = thunk


def get(ref, timeout=None):
    return ref.thunk()


def kill(actor):
    pass


class _Remote:
    def __init__(self, target):
        self.target = target

    def remote(self, *args, **kwargs):
        if isinstance(self.target, type):
            return _Actor(self.target(*args, **kwargs))
        if MODE == "task_fails":
            def die():
                raise RuntimeError("the worker died")
            return _Ref(die)
        return _Ref(lambda: self.target(*args, **kwargs))


class _Actor:
    def __init__(self, obj):
        self.obj = obj

    def __getattr__(self, name):
        return _Remote(getattr(self.obj, name))


def remote(target):
    return _Remote(target)
"""

_CONFTEST = """
from _ray_cluster import fail_session_on_ray_infrastructure, report_ray_infrastructure


def pytest_terminal_summary(terminalreporter):
    report_ray_infrastructure(terminalreporter)


def pytest_sessionfinish(session, exitstatus):
    fail_session_on_ray_infrastructure(session)
"""

_MODULE = """
import ray
from _ray_cluster import ray_session_fixture

_ray_session = ray_session_fixture(4)


def test_one():
    assert ray.is_initialized()


def test_two():
    assert {answer}
"""


def _run(tmp_path: Path, mode: str, answer: str = "True") -> subprocess.CompletedProcess:
    (tmp_path / "fake" / "ray").mkdir(parents=True)
    (tmp_path / "fake" / "ray" / "__init__.py").write_text(_FAKE_RAY)
    (tmp_path / "suite").mkdir()
    (tmp_path / "suite" / "conftest.py").write_text(_CONFTEST)
    for name in ("test_first.py", "test_second.py"):
        (tmp_path / "suite" / name).write_text(_MODULE.format(answer=answer))
    path = os.pathsep.join(str(p) for p in (tmp_path / "fake", _TESTS, _PYTHON))
    log = tmp_path / "inits.log"
    env = {**os.environ, "FAKE_RAY_MODE": mode, "FAKE_RAY_LOG": str(log), "PYTHONPATH": path}
    env.pop("RAY_ADDRESS", None)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(tmp_path / "suite"),
            "-q",
            "-rs",
            "-p",
            "no:cacheprovider",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_a_refused_gcs_connection_is_one_infrastructure_result(tmp_path: Path) -> None:
    run = _run(tmp_path, "gcs_down")
    out = run.stdout
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, out
    assert out.count("! Ray infrastructure failed at init: ConnectionError") == 1, out
    assert "2 module(s) unverified" in out, out
    assert "4 skipped" in out and "failed" not in out.splitlines()[-1], out
    assert out.count("unverified: Ray infrastructure failed at init") == 4, out  # every test
    # One bring-up: a local start and the attach fallback. The second module does not retry.
    assert (tmp_path / "inits.log").read_text().count("init") == 2


def test_a_failure_past_init_names_its_stage(tmp_path: Path) -> None:
    run = _run(tmp_path, "task_fails")
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, run.stdout
    assert "Ray infrastructure failed at task: RuntimeError: the worker died" in run.stdout


def test_a_wrong_answer_from_a_working_ray_is_a_failing_test(tmp_path: Path) -> None:
    run = _run(tmp_path, "ok", answer="1 == 2")
    out = run.stdout
    assert run.returncode == pytest.ExitCode.TESTS_FAILED, out
    assert "2 failed, 2 passed" in out, out
    assert "Ray infrastructure failed" not in out, out
