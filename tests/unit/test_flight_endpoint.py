"""The streamed pipeline's Flight servers obey the shuffle's network settings.

A producer and a relay each open a Flight server on the node's routable address. They opened it
themselves, with the driver's token and nothing else: a deployment that mounted certificates
and set `require_secure_shuffle` still streamed its rows in plaintext, on a port outside the
range its firewall opened, at an address `BATCHER_ADVERTISE_HOST` was set to replace.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import pickle
import socket
import subprocess
import sys
import threading

import pyarrow as pa
import pytest

pytest.importorskip("ray", reason="ray not installed")
pytest.importorskip("batcher._native", reason="native engine not built")

from _tls_certs import shuffle_tls
from batcher._internal.errors import ConfigError, TransportError
from batcher._internal.native import engine
from batcher.config import Config, config_context
from batcher.dist.fleet import FlightMaterializedSource
from batcher.dist.fleet.endpoint import FlightEndpoint
from batcher.dist.streaming.pipeline import driver

pytestmark = pytest.mark.unit

TICKET = "7/1/0/0/0"


def _with(**distributed) -> Config:
    base = Config()
    return base.replace(distributed=dataclasses.replace(base.distributed, **distributed))


@pytest.fixture(autouse=True)
def loopback(monkeypatch):
    monkeypatch.setenv("BATCHER_ADVERTISE_HOST", "127.0.0.1")
    for name in ("BATCHER_SHUFFLE_TOKEN", "BATCHER_SHUFFLE_PORT_RANGE"):
        monkeypatch.delenv(name, raising=False)
    # What an earlier test set this process up to dial with would hide a reader that sets nothing.
    engine().set_flight_client_tls("", "")


def test_a_pipeline_that_must_be_secured_is_refused_without_tls():
    """Before any actor starts: the pipeline has no stages here, and is refused all the same."""
    with (
        config_context(_with(require_secure_shuffle=True)),
        pytest.raises(ConfigError, match="TLS"),
    ):
        driver._build_pools([], [], credits=2)


def test_its_servers_bind_inside_the_operators_port_range():
    with config_context(_with(shuffle_port_range=(41800, 41850))):
        endpoint = pickle.loads(pickle.dumps(FlightEndpoint.from_driver()))  # as Ray ships it
    session = endpoint.serve(2)
    host, _, port = session.addr.rpartition(":")
    assert host.endswith("127.0.0.1")
    assert 41800 <= int(port) <= 41850


def test_the_secret_stays_out_of_the_endpoints_repr():
    with config_context(_with(shuffle_token="hunter2-hunter2")):
        endpoint = FlightEndpoint.from_driver()
    assert endpoint.token == "hunter2-hunter2"
    assert "hunter2" not in repr(endpoint)


_SERVE = """
import pickle, sys
import pyarrow as pa
session = pickle.load(open(sys.argv[1], "rb")).serve(2)
session.publish(sys.argv[2], [pa.record_batch({"x": [1, 2, 3]})])
print(session.addr, flush=True)
sys.stdin.read()
"""

_FETCH = """
import pickle, sys
from batcher.carbonite.transfer.lifecycle import process_client
endpoint = pickle.load(open(sys.argv[1], "rb"))
if sys.argv[4] == "tls":
    endpoint.connect()
rows = process_client().fetch(sys.argv[3], sys.argv[2], token=endpoint.token, required=True)
print(rows[0].to_pydict())
"""

_READ_SPLIT = """
import pickle, sys
print(pickle.load(open(sys.argv[1], "rb")).read()[0].to_pydict())
"""


def test_a_configured_certificate_encrypts_the_pipelines_servers(tmp_path):
    """Each side in a process of its own: a client's TLS is set for the whole process."""
    cfg = _with(tls=shuffle_tls(tmp_path))
    with config_context(cfg):
        (tmp_path / "endpoint").write_bytes(pickle.dumps(FlightEndpoint.from_driver()))
    args = [str(tmp_path / "endpoint"), TICKET]

    def fetch(how: str) -> subprocess.CompletedProcess:
        command = [sys.executable, "-c", _FETCH, *args, addr, how]
        return subprocess.run(command, capture_output=True, text=True, timeout=60)

    with subprocess.Popen(
        [sys.executable, "-c", _SERVE, *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        addr = server.stdout.readline().strip()
        encrypted, plaintext = fetch("tls"), fetch("plain")
        # A reader of a result left on the workers: a write task or the driver, which nothing
        # has set up for TLS beyond what the split it was handed carries.
        with config_context(cfg):
            schema = pa.schema({"x": pa.int64()})
            split = FlightMaterializedSource([(addr, TICKET, 3)], schema, None, None).splits()[0]
        (tmp_path / "split").write_bytes(pickle.dumps(split))
        command = [sys.executable, "-c", _READ_SPLIT, str(tmp_path / "split")]
        reader = subprocess.run(command, capture_output=True, text=True, timeout=60)
        server.stdin.close()

    assert encrypted.stdout.strip() == "{'x': [1, 2, 3]}", encrypted.stderr
    assert plaintext.returncode != 0, "a plaintext client was served"
    assert reader.stdout.strip() == "{'x': [1, 2, 3]}", reader.stderr


def test_a_consumer_places_itself_where_a_producer_on_its_node_advertises(monkeypatch):
    """Same-node hand-off matches the two as strings, so they have to be the same address."""
    import batcher._internal.hardware.fabric as fabric
    from batcher.dist.executors.map import _MapActor

    monkeypatch.delenv("BATCHER_ADVERTISE_HOST")
    monkeypatch.setattr(fabric, "fabric_interface_address", lambda: "127.0.0.2")
    with config_context(_with(prefer_fabric_interface=True)):
        endpoint = FlightEndpoint.from_driver()
    cls = getattr(_MapActor, "__ray_actor_class__", _MapActor)
    consumer = cls.__new__(cls)
    consumer._endpoint = endpoint
    assert consumer.node_host() == endpoint.host() == "127.0.0.2"


@contextlib.contextmanager
def _serving(directory, cfg):
    """A fleet's Flight server in a process of its own, and the split naming its one bucket."""
    with config_context(cfg):
        (directory / "endpoint").write_bytes(pickle.dumps(FlightEndpoint.from_driver()))
    with subprocess.Popen(
        [sys.executable, "-c", _SERVE, str(directory / "endpoint"), TICKET],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        addr = server.stdout.readline().strip()
        try:
            with config_context(cfg):
                schema = pa.schema({"x": pa.int64()})
                source = FlightMaterializedSource([(addr, TICKET, 3)], schema, None, None)
            yield source.splits()[0]
        finally:
            server.stdin.close()


def _rows(split):
    return split.read()[0].to_pydict()["x"]


def test_one_reader_follows_each_fleets_own_tls(tmp_path):
    """A driver outlives its fleets, and a new fleet can bind a port an old one served in clear.

    The reader is this one process throughout. It used to keep what the last fleet set up: a
    pooled plaintext connection was redialed to an encrypted server, token and all.
    """
    clear = _with(shuffle_port_range=(41873, 41873))
    certified = _with(shuffle_port_range=(41873, 41873), tls=shuffle_tls(tmp_path))
    with _serving(tmp_path, clear) as split:
        assert _rows(split) == [1, 2, 3]
    with _serving(tmp_path, certified) as split:
        assert _rows(split) == [1, 2, 3]
    with _serving(tmp_path, clear) as split:
        assert _rows(split) == [1, 2, 3]
    shuffle_tls(tmp_path)  # rotated: a new CA and certificate at the same paths
    with _serving(tmp_path, certified) as split:
        assert _rows(split) == [1, 2, 3]


@pytest.mark.parametrize("has_a_session", [False, True], ids=["plain_task", "fleet_worker"])
def test_a_reader_for_an_encrypted_fleet_never_speaks_plaintext(tmp_path, has_a_session):
    """A listener that records what it is sent stands in for the reused port."""
    secret = "canary-canary-canary"
    heard = []
    with config_context(_with()):  # a worker of a fleet that is not encrypted, or no worker
        session = FlightEndpoint.from_driver().serve(2) if has_a_session else None
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(20)

        def record():
            with contextlib.suppress(OSError):
                peer, _ = listener.accept()
                with peer:
                    heard.append(peer.recv(4096))

        thread = threading.Thread(target=record, daemon=True)
        thread.start()
        addr = f"127.0.0.1:{listener.getsockname()[1]}"
        with config_context(_with(shuffle_token=secret, tls=shuffle_tls(tmp_path))):
            source = FlightMaterializedSource([(addr, TICKET, 3)], pa.schema({}), None, None)
        with pytest.raises(TransportError):
            source.splits()[0].read()
        thread.join(timeout=20)
    assert heard and heard[0][0] == 0x16, "the first bytes were not a TLS handshake"
    assert secret.encode() not in b"".join(heard)
    del session


def test_the_token_is_not_readable_by_others_in_a_split_manifest(tmp_path):
    from batcher.dist.executors.partition_io._sources import _partition_source

    with config_context(_with(shuffle_token="hunter2-hunter2")):
        schema = pa.schema({"x": pa.int64()})
        source = FlightMaterializedSource([("127.0.0.1:9", TICKET, 3)], schema, None, None)
        paths = _partition_source(source, 1, str(tmp_path), tag="P")
    assert paths[0].endswith(".splits")
    assert os.stat(paths[0]).st_mode & 0o077 == 0


def test_no_repr_of_the_config_shows_a_secret():
    from batcher.config import Config, ObservabilityConfig

    dc = dataclasses.replace(Config().distributed, shuffle_token="hunter2-hunter2")
    assert "hunter2" not in repr(dc)
    assert "hunter2" not in repr(ObservabilityConfig(openlineage_api_key="hunter2"))
