"""A Redis server that stops answering costs a cache miss, not the query."""

from __future__ import annotations

import socket
import threading

import pytest

pytest.importorskip("redis", reason="the redis extra is not installed")

from batcher.carbonite.cache_shared import redis as redis_cache

pytestmark = pytest.mark.unit


def test_a_server_that_never_answers_fails_the_lookup(monkeypatch):
    """The caller reads the failure as a miss; what matters is that there is one."""
    monkeypatch.setattr(redis_cache, "_SOCKET_TIMEOUT_S", 0.1, raising=False)
    outcome: list[object] = []

    def lookup(uri: str) -> None:
        try:
            outcome.append(redis_cache.RedisSharedCache(uri).get("key"))
        except Exception as exc:
            outcome.append(exc)

    # Accepts connections and never says anything.
    with socket.create_server(("127.0.0.1", 0), backlog=16) as server:
        uri = f"redis://127.0.0.1:{server.getsockname()[1]}"
        thread = threading.Thread(target=lookup, args=(uri,), daemon=True)
        thread.start()
        thread.join(timeout=20.0)

    assert outcome, "the lookup was still waiting on the server"
    assert "timed out" in str(outcome[0]).lower() or "timeout" in str(outcome[0]).lower()
