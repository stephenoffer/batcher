"""`distributed.transport` picks the shuffle for a call that does not pick one itself."""

from __future__ import annotations

import dataclasses

import pytest

from batcher.config import Config, config_context
from batcher.dist.executors.ray_runtime import readiness

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def topology(monkeypatch):
    """What `"auto"` sees, with no Ray behind it."""
    seen = {"nodes": 1}
    monkeypatch.setattr(readiness, "_may_run_elsewhere", lambda: seen["nodes"] > 1)
    monkeypatch.setattr(readiness, "verify_disk_reach", lambda: None)
    monkeypatch.setattr("batcher.dist.executors.ray_runtime.lifecycle._ensure_ray", lambda _n: None)
    return seen


@pytest.mark.parametrize(
    ("argument", "configured", "nodes", "expected"),
    [
        ("auto", "auto", 1, "disk"),
        ("auto", "auto", 3, "flight"),
        ("auto", "flight", 1, "flight"),
        ("auto", "disk", 3, "disk"),
        ("disk", "flight", 3, "disk"),
        ("flight", "disk", 1, "flight"),
    ],
)
def test_the_call_outranks_the_config_which_outranks_the_topology(
    topology, argument, configured, nodes, expected
):
    topology["nodes"] = nodes
    base = Config()
    cfg = base.replace(distributed=dataclasses.replace(base.distributed, transport=configured))
    with config_context(cfg):
        assert readiness.resolve_transport(argument, 4) == expected
