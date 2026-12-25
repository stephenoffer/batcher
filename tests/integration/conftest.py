"""Fixtures for the integration suites."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def every_worker_writes(monkeypatch):
    """Cut a write into a shard per worker however little it holds.

    A small write is one shard, and the tests here write a few rows to check what several
    shards do. `test_distributed_write_layout.py` overrides this to test the real floor.
    """
    from batcher.dist.executors.partition_io import shard_sizing

    monkeypatch.setattr(shard_sizing, "_MIN_SHARD_BYTES", 1)
