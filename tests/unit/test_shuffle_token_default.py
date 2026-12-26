"""A shuffle fleet's Flight servers demand a secret even when none is configured.

Every `_FlightWorker` binds its Flight server on all interfaces, and a ticket is five small
integers. A fleet spawned with no `shuffle_token` therefore served any partition to anything
that could reach its port. The driver now ships every worker a random per-process secret
instead, and a configured token still wins.

These tests drive the real `spawn_flight_workers` with the actor class swapped for a recorder
(no Ray cluster) and read what each worker would have been constructed with. The refusal on
the wire is pinned in `tests/integration/test_shuffle_token_on_the_wire.py`.
"""

from __future__ import annotations

import dataclasses
import inspect
import logging

import pyarrow as pa
import pytest

pytest.importorskip("ray", reason="the fleet actor lives behind the optional ray extra")

import batcher.dist.flight_worker as fw
from batcher._internal import events
from batcher.carbonite.transfer import ShuffleTicket
from batcher.config import Config, active_config, config_context

pytestmark = pytest.mark.unit

#: Where `token` sits among the actor's positional constructor arguments, read from the
#: signature rather than counted by hand.
_TOKEN_ARG = (
    list(
        inspect.signature(fw._FlightWorker.__ray_metadata__.modified_class.__init__).parameters
    ).index("token")
    - 1  # `self`
)


@pytest.fixture
def spawn(monkeypatch):
    """`spawn_flight_workers` with the actor recorded instead of started; returns the args."""
    import batcher.dist.executors.ray_runtime as rt

    monkeypatch.delenv("BATCHER_SHUFFLE_TOKEN", raising=False)
    calls: list[tuple] = []

    class _Handle:
        def options(self, **_opts):
            return self

        def remote(self, *args, **_kwargs):
            calls.append(args)
            return object()

    monkeypatch.setattr(fw, "_FlightWorker", _Handle())
    monkeypatch.setattr(rt, "current_envelope", lambda: None)
    monkeypatch.setattr(rt, "create_worker_placement", lambda *_a, **_k: None)
    monkeypatch.setattr(rt, "fleet_actor_options", lambda _pg, n: [{}] * n)
    monkeypatch.setattr(fw, "_slot_engine_configs", lambda _env, n, cfg, _pg: [cfg] * n)

    def _spawn(workers: int = 3) -> list[tuple]:
        start = len(calls)
        fw.spawn_flight_workers(workers, 4, "{}", plan_id=7)
        return calls[start:]

    return _spawn


def _shipped_token(calls: list[tuple]) -> str:
    tokens = {args[_TOKEN_ARG] for args in calls}
    assert len(tokens) == 1, "every worker of a fleet must expect the same secret"
    return tokens.pop()


def _with_token(token: str) -> Config:
    base = Config()
    return dataclasses.replace(
        base, distributed=dataclasses.replace(base.distributed, shuffle_token=token)
    )


def test_an_unconfigured_fleet_still_gets_a_secret(spawn) -> None:
    assert active_config().distributed.shuffle_token is None
    token = _shipped_token(spawn())
    # `secrets.token_urlsafe(32)`: 256 random bits, 43 URL-safe characters.
    assert len(token) >= 43


def test_every_fleet_one_driver_spawns_shares_the_secret(spawn) -> None:
    """A stage left on one fleet is read by the next stage's workers, which may be another
    fleet; they can only read it if both fleets expect the same secret."""
    assert _shipped_token(spawn()) == _shipped_token(spawn(2))


def test_a_configured_token_wins(spawn) -> None:
    with config_context(_with_token("s3cret")):
        assert _shipped_token(spawn()) == "s3cret"


def test_the_environment_wins_over_the_config(spawn, monkeypatch) -> None:
    monkeypatch.setenv("BATCHER_SHUFFLE_TOKEN", "from-env")
    with config_context(_with_token("s3cret")):
        assert _shipped_token(spawn()) == "from-env"


def test_the_generated_secret_stays_out_of_the_config_and_the_logs(spawn, caplog) -> None:
    from batcher._internal.logging import get_logger

    seen: list[str] = []
    unsubscribe = events.subscribe(lambda event: seen.append(repr(event.to_dict())))
    batcher_log = logging.getLogger("batcher")  # does not propagate to caplog's root handler
    batcher_log.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.DEBUG, logger="batcher"):
            calls = spawn()
            # Positive controls: both captures see what the engine emits while spawning.
            get_logger("dist").debug("probe-log")
            events.publish("probe", name="probe-event")
    finally:
        batcher_log.removeHandler(caplog.handler)
        unsubscribe()
    assert "probe-log" in caplog.text
    assert any("probe-event" in text for text in seen)
    token = _shipped_token(calls)
    assert token

    # And the config probes below see a token that *is* on a config.
    assert "s3cret" in repr(_with_token("s3cret").to_dict(redact_secrets=False))
    shipped = calls[0][-1]
    assert isinstance(shipped, Config)
    for cfg in (active_config(), shipped):
        assert cfg.distributed.shuffle_token is None
        assert token not in repr(cfg)
        assert token not in repr(cfg.to_dict(redact_secrets=False))
        assert token not in repr(cfg.non_defaults())
    assert token not in caplog.text
    assert not any(token in text for text in seen)


def test_an_intermediate_carries_the_secret_to_its_readers_and_hides_it(spawn) -> None:
    """The driver and plain Ray tasks read a stage left on the fleet without a shuffle session
    of their own, so each split must carry the secret its holder expects."""
    from batcher.dist.fleet import FlightMaterializedSource

    token = _shipped_token(spawn())
    schema = pa.schema([("k", pa.int64())])
    source = FlightMaterializedSource(
        [("10.0.0.1:5005", ShuffleTicket(7, 0, 0, 0), 3)], schema, None, None
    )
    (split,) = source.splits()
    assert split.token == token
    assert token not in repr(split)
    assert token not in split.identity()
