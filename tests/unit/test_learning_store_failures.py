"""A learning store that raises never breaks the query that consults it.

`first_join_run`, `learned_safe_batch_size` and `record_safe_batch_size` each read or write the
metadata hub inside a guard that logs the failure and answers as if nothing were stored. Each
test drives that guard with a hub whose every call raises, and holds the answer to the one a
missing record gives; the control beside it shows a working hub answering differently, so the
failure path is the one being exercised.
"""

from __future__ import annotations

import pytest

from batcher.kyber.learned_tuning.bandit import first_join_run
from batcher.metadata import MetadataHub
from batcher.metadata.backends import InProcessBackend
from batcher.ml.autobatch import learned_safe_batch_size, record_safe_batch_size

pytestmark = pytest.mark.unit


class _BrokenHub:
    """A hub whose store fails on every read and write."""

    def get_keyed_param(self, *_args, **_kwargs):
        raise OSError("store unavailable")

    def update_keyed_param(self, *_args, **_kwargs):
        raise OSError("store unavailable")


def test_a_join_shape_first_run_reports_nothing_when_the_store_fails():
    assert first_join_run(_BrokenHub(), "shape") is False


def test_control_a_working_store_reports_the_first_run_once():
    hub = MetadataHub(InProcessBackend())
    assert first_join_run(hub, "shape") is True
    assert first_join_run(hub, "shape") is False


def test_a_safe_batch_size_reads_as_unknown_when_the_store_fails():
    assert learned_safe_batch_size(_BrokenHub(), "model") is None


def test_recording_a_safe_batch_size_into_a_failing_store_does_not_raise():
    assert record_safe_batch_size(_BrokenHub(), "model", 64) is None


def test_control_a_working_store_returns_the_recorded_safe_size():
    hub = MetadataHub(InProcessBackend())
    record_safe_batch_size(hub, "model", 64)
    assert learned_safe_batch_size(hub, "model") == 64
