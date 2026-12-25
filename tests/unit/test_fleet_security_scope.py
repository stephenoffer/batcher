"""A warm shuffle fleet is lent only to a query configured with the security it was started with.

The fleet outlives the query that spawned it, and its workers' token and certificates are fixed
when they start. `require_secure_shuffle` was checked only at a spawn, so one unsecured query
left behind a plaintext fleet that every later query used, including those requiring encryption.
"""

from __future__ import annotations

import dataclasses

import pytest

from batcher._internal.errors import ConfigError
from batcher.config import Config, ShuffleTlsConfig, config_context
from batcher.dist.executors.ray_runtime import scheduling
from batcher.dist.fleet import _fleet

pytestmark = pytest.mark.unit

TLS = ShuffleTlsConfig(
    enabled=True, ca_cert_path="ca.pem", server_cert_path="s.pem", server_key_path="s.key"
)


def _with(**distributed) -> Config:
    base = Config()
    return base.replace(distributed=dataclasses.replace(base.distributed, **distributed))


def _new_fleet() -> _fleet.ShuffleFleet:
    return _fleet.ShuffleFleet([object()], None, [""], 1, "{}", 1, session="here")


@pytest.fixture
def warm(monkeypatch):
    """A fleet left warm by a query with no TLS; returns it and the fleets torn down since."""
    monkeypatch.delenv("BATCHER_SHUFFLE_TOKEN", raising=False)
    monkeypatch.setattr(scheduling, "ray_session_key", lambda: "here")
    with config_context(_with()):
        fleet = _new_fleet()
    torn_down: list = []
    monkeypatch.setattr(_fleet, "_SESSION", fleet)
    monkeypatch.setattr(_fleet, "_SESSION_LEASES", 0)
    monkeypatch.setattr(_fleet, "_session_fleet_alive", lambda _f: True)
    monkeypatch.setattr(_fleet.ShuffleFleet, "cleanup", lambda self: torn_down.append(self))
    monkeypatch.setattr(_fleet.ShuffleFleet, "spawn", classmethod(lambda cls, *a: _new_fleet()))
    return fleet, torn_down


@pytest.mark.parametrize("change", [{"tls": TLS}, {"shuffle_token": "another-secret"}])
def test_a_query_secured_differently_gets_a_fleet_of_its_own(warm, change):
    fleet, torn_down = warm
    with config_context(_with(**change)):
        got = _fleet._acquire_session_fleet(1, 1, "{}")
    assert got is not fleet
    assert torn_down == [fleet]


def test_the_same_security_reuses_the_warm_fleet(warm):
    fleet, torn_down = warm
    with config_context(_with(task_max_retries=9)):
        assert _fleet._acquire_session_fleet(1, 1, "{}") is fleet
    assert torn_down == []


def test_requiring_security_refuses_a_warm_unsecured_fleet(warm):
    """The config describes the very fleet that is warm, so nothing differs but the demand."""
    with (
        config_context(_with(require_secure_shuffle=True)),
        pytest.raises(ConfigError, match="TLS"),
    ):
        _fleet._acquire_session_fleet(1, 1, "{}")
    assert _fleet._SESSION_LEASES == 0


def test_a_fleet_another_query_is_using_is_neither_shared_nor_torn_down(warm, monkeypatch):
    _, torn_down = warm
    monkeypatch.setattr(_fleet, "_SESSION_LEASES", 1)
    with config_context(_with(tls=TLS)), pytest.raises(ConfigError, match="still using"):
        _fleet._acquire_session_fleet(1, 1, "{}")
    assert torn_down == []
    assert _fleet._SESSION_LEASES == 1


def test_work_that_does_not_shuffle_leaves_a_differently_secured_fleet_alone(warm):
    fleet, torn_down = warm
    with config_context(_with(shuffle_token="another-secret")):
        assert _fleet.borrow_warm_session_fleet() is None
    assert _fleet._SESSION_LEASES == 0
    with config_context(_with()):
        assert _fleet.borrow_warm_session_fleet() == list(fleet.actors)
    assert torn_down == []
