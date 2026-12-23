"""Which tests a run skipped and why, and whether a backend the lane installs was missing.

Review action QA05. A skipped test did not run, and a lane that skipped every suite needing a
backend reads as green exactly like one that ran them. Two settings make that auditable:

* ``BATCHER_EXPECTED_BACKENDS`` names the optional backends a lane installs, such as
  ``torch,torchvision,tensorflow`` in ``ml-frameworks.yml``. One that cannot be imported
  stops the run before any test, instead of letting every test that needs it skip.
* ``BATCHER_SKIP_LEDGER`` names a JSON file the run writes at its end: the environment, and
  every skip with its reason, the module it names as missing, and whether
  `tests/conftest.py` turned it from a failure into a skip.

This lives in a uniquely named module, as `_harness` does, so the conftest and a child pytest
session in a test import the same code.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import re
import sys
from collections import Counter

import pytest

#: The missing module a skip reason names: `importorskip`'s wording, and a bare import's.
# `importorskip`'s and Python's spellings, then the one `conftest.py` gives a converted failure.
_MISSING = re.compile(
    r"(?:could not import|No module named) '([\w.]+)'|optional backend not installed \(([\w.]+)\)"
)

_SKIPS: list[dict[str, object]] = []


def expected_backends() -> list[str]:
    """The backends ``BATCHER_EXPECTED_BACKENDS`` says this lane installs."""
    raw = os.environ.get("BATCHER_EXPECTED_BACKENDS", "")
    return [name.strip() for name in raw.split(",") if name.strip()]


def _importable(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def require_expected_backends(backends: dict[str, bool]) -> None:
    """Stop the run if an expected backend is missing; write the ledger first if asked."""
    missing = [name for name in expected_backends() if not _importable(name)]
    if missing:
        write(backends, missing)
        raise pytest.UsageError(
            f"this lane expects {', '.join(missing)} installed (BATCHER_EXPECTED_BACKENDS), "
            "and it is not: every test needing it would skip and the lane would read green"
        )


def record(report: pytest.TestReport | pytest.CollectReport, converted: bool = False) -> None:
    """Note `report` if it is a skip: of a test, or of a whole module at collection."""
    if not report.skipped or hasattr(report, "wasxfail"):
        return
    longrepr = report.longrepr
    reason = longrepr[2] if isinstance(longrepr, tuple) else str(longrepr)
    found = _MISSING.search(reason)
    _SKIPS.append(
        {
            "nodeid": report.nodeid,
            "when": getattr(report, "when", "collect"),
            "reason": reason,
            "missing_module": (found.group(1) or found.group(2)) if found else None,
            "converted": converted,
        }
    )


def summary(terminalreporter) -> None:
    """One line counting the skips by the module each says is missing."""
    if not _SKIPS:
        return
    counts = Counter(str(skip["missing_module"] or "none named") for skip in _SKIPS)
    by_module = ", ".join(f"{name}: {n}" for name, n in counts.most_common())
    terminalreporter.write_line(f"{len(_SKIPS)} skip(s), by missing module: {by_module}")


def write(backends: dict[str, bool], missing_expected: list[str] | None = None) -> None:
    """Write the ledger to ``BATCHER_SKIP_LEDGER``, if it names a file."""
    path = os.environ.get("BATCHER_SKIP_LEDGER")
    if not path:
        return
    ledger = {
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "optional_backends": backends,
            "expected_backends": expected_backends(),
            "missing_expected_backends": missing_expected or [],
        },
        "skips": _SKIPS,
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=1)
        fh.write("\n")
