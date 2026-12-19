"""A compatibility lane moves one package and says which test and Batcher path it broke.

Review action QA04. `.github/workflows/compat.yml` moves exactly one package off the lock per
lane, so a red lane names its cause; `tools/compat_lane.py` decides where the package moves to
and reads what broke. These tests pin the two parts a lane cannot check for itself: that the
floor is the declared lower bound rather than an upper one, and that the report names every
failing test with the deepest frame of Batcher's own code it reached.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from tools import compat_lane

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("package", compat_lane.PACKAGES)
def test_a_floor_is_the_declared_lower_bound(package: str) -> None:
    spec = Requirement(compat_lane.floor(package))
    [pin] = spec.specifier
    lower = next(s.version for s in compat_lane.declared(package).specifier if s.operator == ">=")
    assert (spec.name, pin.operator, pin.version) == (package, "==", f"{lower}.*")


def test_an_upper_bound_never_becomes_the_floor() -> None:
    assert compat_lane.floor("sqlglot") == "sqlglot==30.30.*"  # declared ">=30.30,<31"


def test_each_bound_moves_only_its_package() -> None:
    assert compat_lane.install_args("duckdb", "latest") == ["--upgrade", "duckdb"]
    assert compat_lane.install_args("duckdb", "next") == ["--upgrade", "--pre", "duckdb"]


_JUNIT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites><testsuite name="pytest">
  <testcase classname="tests.unit.test_interop" name="test_null_tensor">
    <failure message="ValueError: cannot convert">tests/unit/test_interop.py:40: in test_null_tensor
    out = to_numpy(column)
python/batcher/interop/frames.py:88: in to_numpy
    return _flat(column)
python/batcher/interop/arrays.py:177: in _flat
    return column.to_numpy_ndarray()
E   ValueError: cannot convert</failure>
  </testcase>
  <testcase classname="tests.differential.test_diff_x" name="test_fetch">
    <error message="AttributeError: fetchone">tests/differential/test_diff_x.py:12: in test_fetch
E   AttributeError: 'DuckDBPyRelation' object has no attribute 'fetchone'</error>
  </testcase>
  <testcase classname="tests.unit.test_fine" name="test_ok"/>
</testsuite></testsuites>
"""


def test_the_report_names_each_failing_test_and_its_deepest_batcher_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text(_JUNIT)
    monkeypatch.setattr(compat_lane.importlib.metadata, "version", lambda package: "26.0.1")
    report = compat_lane.report("pyarrow", junit)
    assert report.startswith("**pyarrow 26.0.1** broke 2 test(s)")
    rows = report.splitlines()[4:]
    assert rows == [
        "| `tests.unit.test_interop::test_null_tensor` | `python/batcher/interop/arrays.py:177` |",
        "| `tests.differential.test_diff_x::test_fetch` | none |",
    ]


def test_a_lane_with_no_failure_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuite><testcase classname="t" name="ok"/></testsuite>')
    monkeypatch.setattr(compat_lane.importlib.metadata, "version", lambda package: "1.0")
    assert compat_lane.report("numpy", junit) == "**numpy 1.0**: no test failed."
