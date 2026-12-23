"""Every pending capability has a command that runs it, and only a live pass earns a badge.

Review action CN01. `tests/PENDING_VERIFICATION.md` lists the capabilities that have passed only
against fakes. `tools/support_status.py` checks that each entry's command names a test file that
exists and sets only variables that file reads, so the command runs the test rather than skipping
it, and renders `tests/SUPPORT_STATUS.md`. These tests pin that the list stays runnable, that the
page is current, and the badge rule: ``live-verified`` comes only from a recorded run of the
entry's own live test that passed with nothing skipped, and lapses after `EXPIRES_DAYS`.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from tools import support_status

pytestmark = pytest.mark.unit

_QDRANT = support_status.Entry(
    "AP-457",
    "Qdrant connector",
    ("BATCHER_LIVE_QDRANT_URL=... pytest tests/integration/live/test_live_qdrant.py",),
    None,
)


def test_every_entry_has_a_runnable_command_or_a_stated_missing_fixture() -> None:
    found = support_status.entries()
    listed = [
        line for line in support_status.PENDING.read_text().splitlines() if line.startswith("- AP-")
    ]
    assert found and len(found) == len(listed) == len({e.id for e in found})
    assert [p for entry in found for p in support_status.problems(entry)] == []


def test_a_command_that_would_only_skip_its_test_is_caught() -> None:
    unread = support_status.Entry(
        "AP-1",
        "x",
        ("BATCHER_LIVE_NOT_READ=1 pytest tests/integration/live/test_live_qdrant.py",),
        None,
    )
    assert support_status.problems(unread) == [
        "AP-1: tests/integration/live/test_live_qdrant.py never reads BATCHER_LIVE_NOT_READ, "
        "so the command skips it"
    ]
    nothing = support_status.Entry("AP-2", "y", (), None)
    assert support_status.problems(nothing) == ["AP-2: no command and no missing fixture"]
    assert support_status.problems(support_status.Entry("AP-3", "z", (), "needs a tenant")) == []


def test_the_status_page_is_current() -> None:
    assert support_status.STATUS.read_text() == support_status.render()


def _evidence(root: Path, classname: str, outcome: str, ran: dt.date) -> Path:
    body = {"passed": "", "skipped": "<skipped/>", "failed": "<failure/>"}[outcome]
    root.mkdir(parents=True, exist_ok=True)
    (root / "AP-457.xml").write_text(
        f'<testsuites><testsuite name="pytest" timestamp="{ran.isoformat()}T10:00:00">'
        f'<testcase classname="{classname}" name="test_round_trip">{body}</testcase>'
        "</testsuite></testsuites>"
    )
    return root


def test_no_recorded_run_is_fakes_only(tmp_path: Path) -> None:
    assert (
        support_status.badge(_QDRANT, dt.date(2026, 12, 20), tmp_path)[0]
        == "unverified: fakes only"
    )


def test_a_pass_against_fakes_never_earns_the_badge(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 20)
    runs = _evidence(tmp_path, "tests.unit.test_vector_connectors", "passed", today)
    assert support_status.badge(_QDRANT, today, runs)[0].startswith("unverified")


def test_a_live_test_that_skipped_never_earns_the_badge(tmp_path: Path) -> None:
    today = dt.date(2026, 12, 20)
    runs = _evidence(tmp_path, "tests.integration.live.test_live_qdrant", "skipped", today)
    assert support_status.badge(_QDRANT, today, runs)[0].startswith("unverified")


def test_a_live_pass_earns_the_badge_until_it_expires(tmp_path: Path) -> None:
    ran = dt.date(2026, 12, 1)
    runs = _evidence(tmp_path, "tests.integration.live.test_live_qdrant", "passed", ran)
    assert support_status.badge(_QDRANT, ran, runs) == ("live-verified", "2026-12-01")
    late = ran + dt.timedelta(days=support_status.EXPIRES_DAYS + 1)
    assert support_status.badge(_QDRANT, late, runs) == (
        "expired: live run 2026-12-01",
        "2026-12-01",
    )
