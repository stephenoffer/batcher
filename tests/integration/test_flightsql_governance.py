"""The Flight SQL service governs each call as the principal its bearer token names.

`bt.security()` lives in a `ContextVar`, and the gRPC threads that answer Flight calls do not
inherit one. So a `security()` block around `serve` governed nothing: a catalog table read
inside a statement came back raw, DML on one was never checked, and every client was the same
identity. These tests drive real calls through a localhost server, the way
`test_flightsql_service.py` does, and check what each caller can see and write.

The governed table is a storage-backed catalog table, because that is what a statement reads
*inside* the call. A `Dataset` registered on the session was read when it was registered and
keeps the policy it was read under, which these tests do not exercise.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pyarrow as pa
import pytest

import batcher as bt
from batcher._internal.errors import PlanError
from batcher.governance.authn import HmacTokenVerifier
from batcher.integrations import flightsql
from batcher.integrations.flightsql import proto

flight = pytest.importorskip("pyarrow.flight")

pytestmark = pytest.mark.integration

_VERIFIER = HmacTokenVerifier(key="flight-test-key", issuer="gateway")
_RAW = ["123-45-6789", "987-65-4321"]


def _auth(token: str) -> flight.FlightCallOptions:
    return flight.FlightCallOptions(headers=[(b"authorization", f"Bearer {token}".encode())])


ANALYST = _auth(_VERIFIER.mint("ana", roles=["analyst"]))
ADMIN = _auth(_VERIFIER.mint("root", roles=["admin"]))


@pytest.fixture
def table_path(tmp_path: Path) -> str:
    return str(tmp_path / "wh" / "main" / "people")


@pytest.fixture
def session(tmp_path: Path) -> bt.Session:
    """A session whose current catalog holds one storage-backed table, `people`."""
    lake = bt.Catalog.from_directory(str(tmp_path / "wh"), name="wh")
    lake.create_table("people", bt.from_pydict({"id": [1, 2], "ssn": _RAW}))
    s = bt.Session()
    s.catalog.attach(lake)
    s.sql("USE wh.main")
    return s


@pytest.fixture
def policy(table_path: str) -> bt.SecurityCatalog:
    """Analysts read `ssn` masked; admins read it raw; only admins may write."""
    return (
        bt.SecurityCatalog()
        .grant("analyst", on=table_path)
        .grant("admin", on=table_path)
        .grant("admin", on=table_path, privilege="INSERT")
        .mask_column(table_path, "ssn", lambda c: bt.mask(c, show_last=4), exempt=["admin"])
    )


@pytest.fixture
def client(session: bt.Session, policy: bt.SecurityCatalog) -> Iterator[flight.FlightClient]:
    server = flightsql.serve(session, catalog=policy, principal_for=_VERIFIER.verify)
    client = flight.FlightClient(f"grpc://127.0.0.1:{server.port}")
    try:
        yield client
    finally:
        client.close()
        server.shutdown()


def _command(message: str, fields: dict) -> flight.FlightDescriptor:
    return flight.FlightDescriptor.for_command(proto.pack_any(message, fields))


def _query(client: flight.FlightClient, sql: str, options: flight.FlightCallOptions) -> dict:
    info = client.get_flight_info(_command("CommandStatementQuery", {1: sql}), options)
    return client.do_get(info.endpoints[0].ticket, options).read_all().to_pydict()


def _update(client: flight.FlightClient, sql: str, options: flight.FlightCallOptions) -> None:
    writer, reader = client.do_put(
        _command("CommandStatementUpdate", {1: sql}), pa.schema([]), options
    )
    writer.done_writing()
    reader.read()
    writer.close()


_SSN = "SELECT ssn FROM people ORDER BY id"


def test_each_caller_reads_the_table_as_itself(client) -> None:
    """One server, two tokens, two answers: the identity is per call, not per server."""
    assert _query(client, _SSN, ANALYST) == {"ssn": ["XXXXXXX6789", "XXXXXXX4321"]}
    assert _query(client, _SSN, ADMIN) == {"ssn": _RAW}


def test_a_prepared_statement_runs_as_its_caller(client) -> None:
    body = proto.pack_any(
        "ActionCreatePreparedStatementRequest", {1: "SELECT ssn FROM people WHERE id = ?"}
    )
    (result,) = [
        r.body.to_pybytes()
        for r in client.do_action(flight.Action("CreatePreparedStatement", body), ANALYST)
    ]
    handle = proto.unpack_any(result)[1][1]
    descriptor = _command("CommandPreparedStatementQuery", {1: handle})
    params = pa.table({"p": [1]})
    writer, reader = client.do_put(descriptor, params.schema, ANALYST)
    writer.write_table(params)
    writer.done_writing()
    reader.read()
    writer.close()
    info = client.get_flight_info(descriptor, ANALYST)
    table = client.do_get(info.endpoints[0].ticket, ANALYST).read_all()
    assert table.to_pydict() == {"ssn": ["XXXXXXX6789"]}


def test_a_prepared_statement_belongs_to_the_principal_that_prepared_it(client) -> None:
    """Another caller holding the handle can neither rebind, run nor close it."""
    body = proto.pack_any(
        "ActionCreatePreparedStatementRequest", {1: "SELECT ssn FROM people WHERE id = ?"}
    )
    (result,) = [
        r.body.to_pybytes()
        for r in client.do_action(flight.Action("CreatePreparedStatement", body), ANALYST)
    ]
    handle = proto.unpack_any(result)[1][1]
    descriptor = _command("CommandPreparedStatementQuery", {1: handle})
    params = pa.table({"p": [2]})
    writer, reader = client.do_put(descriptor, params.schema, ADMIN)
    writer.write_table(params)
    writer.done_writing()
    with pytest.raises(pa.ArrowInvalid, match="unknown prepared statement handle"):
        reader.read()
        writer.close()
    with pytest.raises(pa.ArrowInvalid, match="unknown prepared statement handle"):
        client.get_flight_info(descriptor, ADMIN)
    close = proto.pack_any("ActionClosePreparedStatementRequest", {1: handle})
    list(client.do_action(flight.Action("ClosePreparedStatement", close), ADMIN))
    # Still the analyst's: unbound, closed by nobody, and it runs governed as the analyst.
    writer, reader = client.do_put(descriptor, pa.table({"p": [1]}).schema, ANALYST)
    writer.write_table(pa.table({"p": [1]}))
    writer.done_writing()
    reader.read()
    writer.close()
    info = client.get_flight_info(descriptor, ANALYST)
    assert client.do_get(info.endpoints[0].ticket, ANALYST).read_all().to_pydict() == {
        "ssn": ["XXXXXXX6789"]
    }


@pytest.mark.parametrize(
    "statement",
    [
        "CREATE TABLE leak AS SELECT ssn FROM people",
        "CREATE OR REPLACE VIEW leak AS SELECT ssn FROM people",
        "DROP VIEW IF EXISTS leak",
        "INSERT INTO scratch SELECT ssn FROM people",
        "DELETE FROM scratch",
        "USE other.main",
        "SET threads = 4",
    ],
    ids=["ctas", "create-view", "drop", "insert-session", "delete-session", "use", "set"],
)
def test_a_client_cannot_change_what_every_caller_shares(client, session, statement) -> None:
    """A CTAS or an INSERT into a session table run by the admin bound the admin's raw rows
    to a name any analyst then read; USE and DROP changed what every caller resolves."""
    session.register("scratch", bt.from_pydict({"ssn": ["kept"]}))
    with pytest.raises(flight.FlightUnauthorizedError, match="governed Flight SQL"):
        _update(client, statement, ADMIN)
    with pytest.raises(PlanError):
        session.table("leak")
    assert session.table("scratch").to_pydict() == {"ssn": ["kept"]}


def test_a_stream_is_cancelled_only_by_its_owner(client) -> None:
    from batcher.integrations.flightsql.server import _CANCELLED, _NOT_CANCELLABLE

    def cancel(info, options) -> int:
        action = flight.Action("CancelFlightInfo", proto.encode({1: info.serialize()}))
        (result,) = list(client.do_action(action, options))
        return proto.decode(result.body.to_pybytes()).get(1, 0)

    info = client.get_flight_info(_command("CommandStatementQuery", {1: _SSN}), ADMIN)
    assert cancel(info, ANALYST) == _NOT_CANCELLABLE
    assert client.do_get(info.endpoints[0].ticket, ADMIN).read_all().to_pydict() == {"ssn": _RAW}
    info = client.get_flight_info(_command("CommandStatementQuery", {1: _SSN}), ADMIN)
    assert cancel(info, ADMIN) == _CANCELLED


def test_a_refreshed_token_still_owns_its_ticket(client) -> None:
    """Ownership is the caller's identity, not one token's expiry."""
    info = client.get_flight_info(_command("CommandStatementQuery", {1: _SSN}), ADMIN)
    refreshed = _auth(_VERIFIER.mint("root", roles=["admin"], ttl_seconds=7200))
    assert client.do_get(info.endpoints[0].ticket, refreshed).read_all().to_pydict() == {
        "ssn": _RAW
    }


def test_a_refreshed_token_that_lost_a_role_does_not_own_the_ticket(client) -> None:
    """The ticket holds a plan governed under the admin role, so the role is part of it."""
    info = client.get_flight_info(_command("CommandStatementQuery", {1: _SSN}), ADMIN)
    demoted = _auth(_VERIFIER.mint("root", roles=["analyst"], ttl_seconds=7200))
    with pytest.raises(pa.ArrowInvalid, match="unknown or already-read ticket"):
        client.do_get(info.endpoints[0].ticket, demoted).read_all()


def test_dml_on_a_catalog_table_is_checked_against_the_caller(client, session) -> None:
    with pytest.raises(flight.FlightUnauthorizedError, match="INSERT"):
        _update(client, "INSERT INTO people VALUES (3, '555-55-5555')", ANALYST)
    _update(client, "INSERT INTO people VALUES (3, '555-55-5555')", ADMIN)
    assert session.sql("SELECT COUNT(*) AS n FROM people").to_pydict() == {"n": [3]}


def test_a_ticket_is_not_readable_by_another_principal(client) -> None:
    """A ticket holds a plan governed for whoever asked for it."""
    info = client.get_flight_info(_command("CommandStatementQuery", {1: _SSN}), ADMIN)
    with pytest.raises(pa.ArrowInvalid, match="unknown or already-read ticket"):
        client.do_get(info.endpoints[0].ticket, ANALYST).read_all()
    assert client.do_get(info.endpoints[0].ticket, ADMIN).read_all().to_pydict() == {"ssn": _RAW}


@pytest.mark.parametrize(
    "options",
    [
        flight.FlightCallOptions(),
        _auth("not-a-token"),
        _auth(HmacTokenVerifier(key="other-key").mint("root", roles=["admin"])),
        _auth(_VERIFIER.mint("ana", roles=["analyst"], ttl_seconds=-120)),
    ],
    ids=["no-token", "garbage", "wrong-key", "expired"],
)
def test_a_call_without_a_verifiable_token_is_refused(client, options) -> None:
    with pytest.raises(flight.FlightUnauthenticatedError):
        _query(client, _SSN, options)


def test_serving_inside_a_security_block_without_a_mapping_is_refused(session, policy) -> None:
    """The block would not reach the gRPC threads, so serving would be serving raw data."""
    with (
        bt.security(policy, bt.Principal("ana", roles=["analyst"])),
        pytest.raises(PlanError, match="inside a security"),
    ):
        flightsql.serve(session)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"catalog": bt.SecurityCatalog()},
        {"principal_for": _VERIFIER.verify},
        {"auth": "t", "catalog": bt.SecurityCatalog(), "principal_for": _VERIFIER.verify},
        {"catalog": object(), "principal_for": _VERIFIER.verify},
    ],
    ids=["catalog-alone", "mapping-alone", "with-shared-token", "not-a-catalog"],
)
def test_an_incoherent_governance_configuration_is_refused(session, kwargs) -> None:
    with pytest.raises(PlanError, match=r"serve\(\)"):
        flightsql.serve(session, **kwargs)
