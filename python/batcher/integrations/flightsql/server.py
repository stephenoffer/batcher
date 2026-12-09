"""A Flight SQL service over a Batcher `Session`: statements, bound parameters, cancellation.

`serve` starts a pyarrow Flight server that answers the Flight SQL commands a client needs to
run SQL and read Arrow back:

* ``CommandStatementQuery`` (``GetFlightInfo``, then ``DoGet`` on its ticket), for a query;
* ``CommandStatementUpdate`` (``DoPut``), for a statement run for its effect;
* ``CreatePreparedStatement`` / ``ClosePreparedStatement`` (``DoAction``), with parameters
  bound by ``DoPut`` on ``CommandPreparedStatementQuery`` and run by ``GetFlightInfo`` /
  ``DoGet``, or ``DoPut`` on ``CommandPreparedStatementUpdate``;
* ``CancelFlightInfo`` (``DoAction``), which stops a result stream at its next batch.

Parameters bind through `Session.sql`'s ``params=``: the first row of the bound batch fills
the statement's ``?`` placeholders by position. Results stream from `Dataset.iter_batches`,
one Arrow batch per Flight message, so the server never holds a whole result.

**What it does not do.** There are no transactions: ``BeginTransaction`` and any command
carrying a ``transaction_id`` are refused. Catalog-metadata commands (``GetSqlInfo``,
``GetTables``, ``GetCatalogs`` and the rest) are refused as unimplemented; query
``information_schema`` instead. An update reports a record count of -1, Flight SQL's
"unknown", because a Batcher DML statement does not count rows when it runs.

**Authentication** is either one shared bearer token or a token per caller. A shared token
(``auth=``) is checked on every call against the ``authorization: Bearer <token>`` header
with a constant-time comparison, and may be a secret reference (``env:NAME``,
``file:PATH``) resolved once when the server starts. Use TLS (a ``grpc+tls://`` location with
a certificate) for anything beyond localhost: a bearer token over plaintext gRPC is readable
by anyone on the path.

**Governance** is per call. With ``catalog=`` and ``principal_for=``, each call's bearer
token is mapped to the `Principal` it runs as, and every engine call the server makes for
it (building the plan, streaming its batches, running DML) runs inside
``security(catalog, principal)``. That has to be opened by the server: `security()` lives in
a `ContextVar`, and the gRPC threads that answer calls do not inherit one, so a block around
`serve` governed nothing, and every client shared one identity. Starting the server inside
a `security()` block without them is therefore refused rather than served ungoverned.

Not yet verified against a live Flight SQL client such as the ADBC or JDBC driver; see
tests/PENDING_VERIFICATION.md.

This is the `integrations` layer.
"""

from __future__ import annotations

import hmac
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pyarrow as pa
from typing_extensions import override

from batcher._internal.errors import (
    AccessDeniedError,
    BatcherError,
    PlanError,
    SQLUnsupportedError,
)
from batcher._internal.optional import require
from batcher.api.security import current_security, security
from batcher.governance import Principal, SecurityCatalog
from batcher.governance.authn import AuthenticationError
from batcher.integrations.flightsql import proto

if TYPE_CHECKING:
    from batcher.api.dataset import Dataset
    from batcher.api.sql_session import Session

flight = require(
    "pyarrow.flight",
    feature="The Flight SQL service",
    provides="pyarrow with Flight",
    extra="flightsql",
)

__all__ = ["serve"]

#: Flight SQL's ``CancelStatus`` values (``Flight.proto``).
_CANCELLED, _NOT_CANCELLABLE = 1, 3


@dataclass
class _Prepared:
    """A prepared statement: its text, the parameter row bound to it, and its owner.

    Owned like a query ticket: only the principal that prepared it may bind, run or close it,
    so a caller holding another's handle cannot rebind the parameters it will run with.
    """

    query: str
    params: list[Any] | None = None
    principal: Principal | None = None


@dataclass
class _Run:
    """One ticket the server issued: what it reads, who asked, and the flag that cancels it."""

    query: str
    params: list[Any] | None
    principal: Principal | None = None
    dataset: Dataset | None = None
    started: bool = False
    cancelled: threading.Event = field(default_factory=threading.Event)


def _authorization(headers: dict[str, list[Any]]) -> list[bytes]:
    """The call's ``authorization`` header values, as bytes."""
    values = headers.get("authorization") or headers.get("Authorization") or []
    return [value.encode() if isinstance(value, str) else bytes(value) for value in values]


class _BearerAuthFactory(flight.ServerMiddlewareFactory):
    """Refuse every call whose ``authorization`` header is not ``Bearer <token>``."""

    def __init__(self, token: str) -> None:
        super().__init__()
        self._expected = f"Bearer {token}".encode()

    @override
    def start_call(self, info: Any, headers: dict[str, list[Any]]) -> None:
        for given in _authorization(headers):
            if hmac.compare_digest(given, self._expected):
                return None
        raise flight.FlightUnauthenticatedError("a valid bearer token is required")


class _CallerIdentity(flight.ServerMiddleware):
    """The `Principal` one call was authenticated as, read back by the handlers."""

    def __init__(self, principal: Principal) -> None:
        super().__init__()
        self.principal = principal


class _PrincipalAuthFactory(flight.ServerMiddlewareFactory):
    """Map each call's bearer token to the `Principal` it runs as, or refuse the call."""

    def __init__(self, principal_for: Callable[[str], Principal]) -> None:
        super().__init__()
        self._principal_for = principal_for

    @override
    def start_call(self, info: Any, headers: dict[str, list[Any]]) -> _CallerIdentity:
        token = next((v[7:] for v in _authorization(headers) if v.startswith(b"Bearer ")), None)
        if not token:
            raise flight.FlightUnauthenticatedError("a bearer token is required")
        try:
            principal = self._principal_for(token.decode(errors="replace"))
        except Exception as exc:
            # Mapped rather than left to propagate: pyarrow sends an unmapped exception's
            # Python traceback to the client.
            raise _flight_error(exc) from exc
        if not isinstance(principal, Principal):
            raise flight.FlightInternalError(
                f"principal_for returned {type(principal).__name__}, not a bt.Principal"
            )
        return _CallerIdentity(principal)


def _flight_error(exc: Exception) -> Exception:
    """The Flight error a client should see for an engine failure, carrying its message."""
    if isinstance(exc, AuthenticationError):
        return flight.FlightUnauthenticatedError(str(exc))
    if isinstance(exc, AccessDeniedError):
        return flight.FlightUnauthorizedError(str(exc))
    if isinstance(exc, SQLUnsupportedError | NotImplementedError):
        return pa.ArrowNotImplementedError(str(exc))
    if isinstance(exc, PlanError):
        return pa.ArrowInvalid(str(exc))
    if isinstance(exc, BatcherError):
        return flight.FlightServerError(str(exc))
    return flight.FlightInternalError(f"{type(exc).__name__}: {exc}")


def _owner(principal: Principal | None) -> tuple | None:
    """Whose a ticket or prepared handle is: everything that governs the caller but expiry.

    Not the whole `Principal`, which carries the token's `expires_at`: a client that
    refreshed its token between preparing and executing was told its own handle did not
    exist. But roles and attributes stay in, because a ticket holds a plan governed under
    them: a refreshed token that lost a role must not read what the role allowed.
    """
    if principal is None:
        return None
    attrs = tuple(sorted(principal.attrs.items()))
    return (principal.issuer, principal.name, frozenset(principal.roles), attrs)


def _refuse_transaction(fields: dict[int, Any]) -> None:
    if fields.get(2):
        raise pa.ArrowNotImplementedError(
            "Batcher has no transactions; send the command without a transaction_id"
        )


def _text(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else ""


class _Server(flight.FlightServerBase):
    """The Flight SQL service; built by `serve`."""

    def __init__(
        self,
        session: Session,
        location: str,
        token: str | None,
        catalog: SecurityCatalog | None,
        principal_for: Callable[[str], Principal] | None,
        **kwargs: Any,
    ):
        middleware = None
        if principal_for is not None:
            middleware = {"auth": _PrincipalAuthFactory(principal_for)}
        elif token:
            middleware = {"auth": _BearerAuthFactory(token)}
        super().__init__(location, middleware=middleware, **kwargs)
        self._session = session
        self._catalog = catalog
        # A `Session` is not locked; Flight calls arrive on many threads. Building a plan is
        # serialized here, and the batches stream outside the lock.
        self._session_lock = threading.Lock()
        self._lock = threading.Lock()
        self._runs: dict[bytes, _Run] = {}
        self._prepared: dict[bytes, _Prepared] = {}

    # --- governance -------------------------------------------------------------
    def _caller(self, context: Any) -> Principal | None:
        """The principal this call runs as, or None when the server governs nothing."""
        if self._catalog is None:
            return None
        return context.get_middleware("auth").principal

    def _governed(self, principal: Principal | None) -> AbstractContextManager[None]:
        """The `security()` block one engine call runs in; a no-op when ungoverned."""
        if principal is None or self._catalog is None:
            return nullcontext()
        return security(self._catalog, principal)

    # --- statements -------------------------------------------------------------
    def _sql(self, query: str, params: list[Any] | None, principal: Principal | None) -> Dataset:
        try:
            if self._catalog is not None:
                self._refuse_shared_ddl(query)
            with self._session_lock, self._governed(principal):
                return self._session.sql(query, params=params or None)
        except Exception as exc:
            raise _flight_error(exc) from exc

    def _refuse_shared_ddl(self, query: str) -> None:
        """On a governed server, refuse a statement that changes what every caller shares.

        Every caller shares the session. ``CREATE TABLE ... AS`` and DML on a session table
        bind rows governed for one caller to a name the others read; ``CREATE OR REPLACE``,
        ``DROP`` and ``USE`` redefine what the others resolve. Queries and DML on catalog
        tables still run, each checked against the caller's policy
        (`statements.shared_state_change` is the allow-list).
        """
        from batcher.api.sql_session.statements import shared_state_change

        change = shared_state_change(self._session, query)
        if change is not None:
            raise AccessDeniedError(
                f"{change} is not allowed through a governed Flight SQL server: it would "
                "change what every caller shares, under one caller's policy.",
                hint="Define tables, views and the current catalog on the Session before "
                "serving it.",
            )

    @override
    def get_flight_info(self, context: Any, descriptor: Any) -> Any:
        name, fields = self._command(descriptor)
        principal = self._caller(context)
        if name == "CommandStatementQuery":
            _refuse_transaction(fields)
            run = _Run(_text(fields.get(1)), None, principal)
        elif name == "CommandPreparedStatementQuery":
            prepared = self._prepared_for(fields.get(1), principal)
            run = _Run(prepared.query, prepared.params, principal)
        else:
            raise pa.ArrowNotImplementedError(f"Flight SQL command {name} is not supported")
        run.dataset = self._sql(run.query, run.params, principal)
        ticket = proto.pack_any("TicketStatementQuery", {1: uuid.uuid4().bytes})
        with self._lock:
            self._runs[ticket] = run
        endpoint = flight.FlightEndpoint(ticket, [])
        return flight.FlightInfo(run.dataset.schema, descriptor, [endpoint], -1, -1)

    @override
    def do_get(self, context: Any, ticket: Any) -> Any:
        key = ticket.ticket
        principal = self._caller(context)
        with self._lock:
            run = self._runs.get(key)
            # A ticket holds a plan governed for the principal that asked for it, so another
            # principal presenting it is answered as if it did not exist.
            if (
                run is None
                or run.dataset is None
                or run.started
                or _owner(run.principal) != _owner(principal)
            ):
                raise pa.ArrowInvalid("unknown or already-read ticket; call GetFlightInfo first")
            run.started = True
        if run.cancelled.is_set():
            self._forget(key)
            raise flight.FlightCancelledError("the statement was cancelled")
        schema = run.dataset.schema
        return flight.GeneratorStream(schema, self._stream(key, run, schema))

    def _forget(self, key: bytes) -> None:
        with self._lock:
            self._runs.pop(key, None)

    def _stream(self, key: bytes, run: _Run, schema: pa.Schema) -> Iterator[pa.RecordBatch]:
        """Yield the run's batches, checking its cancel flag before each one.

        The run stays registered while it streams, so `CancelFlightInfo` can still find
        it, and is forgotten however the stream ends.

        Each batch is pulled inside its own `security()` block rather than one block held
        across the ``yield``: a `ContextVar` set in a generator stays set on the consuming
        thread between batches, and must be reset in the context that set it.
        """
        batches: Iterator[pa.RecordBatch] = iter(())
        try:
            with self._governed(run.principal):
                if run.dataset is not None:
                    batches = iter(run.dataset.iter_batches())
            while (batch := self._pull(batches, run.principal)) is not None:
                if run.cancelled.is_set():
                    raise flight.FlightCancelledError("the statement was cancelled")
                if batch.schema.equals(schema):
                    yield batch
                else:
                    yield from pa.Table.from_batches([batch]).cast(schema).to_batches()
        except flight.FlightCancelledError:
            raise
        except Exception as exc:
            raise _flight_error(exc) from exc
        finally:
            self._forget(key)
            close = getattr(batches, "close", None)
            if close is not None:
                close()

    def _pull(
        self, batches: Iterator[pa.RecordBatch], principal: Principal | None
    ) -> pa.RecordBatch | None:
        with self._governed(principal):
            return next(batches, None)

    @override
    def do_put(self, context: Any, descriptor: Any, reader: Any, writer: Any) -> None:
        name, fields = self._command(descriptor)
        principal = self._caller(context)
        if name == "CommandStatementUpdate":
            _refuse_transaction(fields)
            self._sql(_text(fields.get(1)), None, principal)
            writer.write(pa.py_buffer(proto.encode({1: -1})))
        elif name == "CommandPreparedStatementQuery":
            prepared = self._prepared_for(fields.get(1), principal)
            prepared.params = self._first_row(reader)
            writer.write(pa.py_buffer(proto.encode({1: fields.get(1)})))
        elif name == "CommandPreparedStatementUpdate":
            prepared = self._prepared_for(fields.get(1), principal)
            rows = self._rows(reader) or [None]
            for row in rows:
                self._sql(prepared.query, row, principal)
            writer.write(pa.py_buffer(proto.encode({1: -1})))
        else:
            raise pa.ArrowNotImplementedError(f"Flight SQL command {name} is not supported")

    # --- actions ------------------------------------------------------------------
    @override
    def list_actions(self, context: Any) -> list[tuple[str, str]]:
        return [
            ("CreatePreparedStatement", "Prepare a statement with ? placeholders."),
            ("ClosePreparedStatement", "Release a prepared statement."),
            ("CancelFlightInfo", "Stop a result stream at its next batch."),
        ]

    @override
    def do_action(self, context: Any, action: Any) -> Iterator[Any]:
        body = action.body.to_pybytes() if action.body is not None else b""
        if action.type == "CreatePreparedStatement":
            _, fields = proto.unpack_any(body)
            _refuse_transaction(fields)
            handle = uuid.uuid4().bytes
            with self._lock:
                self._prepared[handle] = _Prepared(
                    _text(fields.get(1)), principal=self._caller(context)
                )
            result = proto.pack_any("ActionCreatePreparedStatementResult", {1: handle})
            return iter([flight.Result(pa.py_buffer(result))])
        if action.type == "ClosePreparedStatement":
            _, fields = proto.unpack_any(body)
            key, caller = bytes(fields.get(1) or b""), self._caller(context)
            with self._lock:
                prepared = self._prepared.get(key)
                if prepared is not None and _owner(prepared.principal) == _owner(caller):
                    del self._prepared[key]
            return iter([])
        if action.type == "CancelFlightInfo":
            info = flight.FlightInfo.deserialize(proto.decode(body).get(1, b""))
            status = self._cancel(info, self._caller(context))
            return iter([flight.Result(pa.py_buffer(proto.encode({1: status})))])
        if action.type in ("BeginTransaction", "EndTransaction", "BeginSavepoint"):
            raise pa.ArrowNotImplementedError("Batcher has no transactions")
        raise pa.ArrowNotImplementedError(f"action {action.type!r} is not supported")

    def _cancel(self, info: Any, caller: Principal | None) -> int:
        cancelled = False
        with self._lock:
            for endpoint in info.endpoints:
                run = self._runs.get(endpoint.ticket.ticket)
                # Only the principal that owns a stream may stop it, as only it may read it.
                if run is not None and _owner(run.principal) == _owner(caller):
                    run.cancelled.set()
                    cancelled = True
        return _CANCELLED if cancelled else _NOT_CANCELLABLE

    # --- helpers -------------------------------------------------------------------
    @staticmethod
    def _command(descriptor: Any) -> tuple[str, dict[int, Any]]:
        if descriptor.descriptor_type != flight.DescriptorType.CMD:
            raise pa.ArrowInvalid("Flight SQL expects a command descriptor, not a path")
        try:
            return proto.unpack_any(descriptor.command)
        except ValueError as exc:
            raise pa.ArrowInvalid(str(exc)) from exc

    def _prepared_for(self, handle: Any, principal: Principal | None) -> _Prepared:
        with self._lock:
            prepared = self._prepared.get(bytes(handle or b""))
        # Another principal's handle is answered as if it did not exist, like a ticket.
        if prepared is None or _owner(prepared.principal) != _owner(principal):
            raise pa.ArrowInvalid("unknown prepared statement handle")
        return prepared

    @staticmethod
    def _rows(reader: Any) -> list[list[Any]]:
        table = reader.read_all()
        columns = [column.to_pylist() for column in table.columns]
        return [list(row) for row in zip(*columns, strict=True)]

    def _first_row(self, reader: Any) -> list[Any] | None:
        rows = self._rows(reader)
        if len(rows) > 1:
            raise pa.ArrowInvalid(
                f"a prepared query binds one parameter row; {len(rows)} were sent"
            )
        return rows[0] if rows else None


def serve(
    session: Session | None = None,
    location: str = "grpc://127.0.0.1:0",
    *,
    auth: str | None = None,
    catalog: SecurityCatalog | None = None,
    principal_for: Callable[[str], Principal] | None = None,
    **kwargs: Any,
) -> Any:
    """Start a Flight SQL service for `session` at `location`, and return the running server.

    The server is listening when this returns. Its `port` attribute is the bound port (use
    port 0 to let the OS pick one), `serve()` on it blocks until it stops, and `shutdown()`
    stops it. Every client runs against the one `session`, so tables registered on it are
    visible to every client. Not yet verified against a live Flight SQL client; see
    tests/PENDING_VERIFICATION.md.

    To govern each client as itself, pass `catalog` and `principal_for` together. Every call
    then presents its own bearer token, `principal_for` turns that token into the `Principal`
    the call runs as, and each engine call the server makes for it runs inside
    ``bt.security(catalog, principal)``. A table the statement reads from the session's
    catalog is governed for that caller; a `Dataset` registered with `Session.register`
    keeps the policy it was read under when it was registered. Calling `serve` inside a
    `security()` block without them is refused, because that block does not reach the
    threads that answer calls and every call would run ungoverned.

    Args:
        session: The session to serve. None serves `bt.current_session()`.
        location: The gRPC URI to listen on, such as ``"grpc://0.0.0.0:31337"`` or a
            ``grpc+tls://`` URI together with ``tls_certificates=`` in `kwargs`.
        auth: A bearer token every call must present, or a secret reference to one
            (``env:NAME``, ``file:PATH``). None accepts unauthenticated calls, which is only
            appropriate on a trusted interface. Not combined with `principal_for`.
        catalog: The policies each call is governed by. Requires `principal_for`.
        principal_for: Called with the bearer token each call presents, and returns the
            `Principal` the call runs as. It must verify the token, raising
            `AuthenticationError` to refuse it: the verify method of a verifier, or
            `bt.authenticate` with one installed. Requires `catalog`.
        **kwargs: Passed to `pyarrow.flight.FlightServerBase`, such as
            ``tls_certificates``.

    Returns:
        The running `pyarrow.flight.FlightServerBase`.

    Raises:
        PlanError: `session` is not a `bt.Session`; `catalog` and `principal_for` are not
            given together, or `principal_for` is given with `auth`; or the call is inside
            a `security()` block and no `catalog` is given.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.governance.authn import HmacTokenVerifier
            >>> from batcher.integrations import flightsql
            >>> s = bt.Session()
            >>> _ = s.register("t", bt.from_pydict({"v": [1, 2, 3]}))
            >>> server = flightsql.serve(s, auth="s3cret")
            >>> server.port > 0
            True
            >>> server.shutdown()

            Govern each client as the identity its token carries:

            >>> verifier = HmacTokenVerifier(key="s3cret", issuer="gateway")
            >>> server = flightsql.serve(
            ...     s, catalog=bt.SecurityCatalog(), principal_for=verifier.verify
            ... )
            >>> server.shutdown()

            A `security()` block around `serve` would govern nothing, so it is refused:

            >>> try:
            ...     with bt.security(bt.SecurityCatalog(), bt.Principal("ops")):
            ...         flightsql.serve(s)
            ... except bt.PlanError:
            ...     print("refused")
            refused
    """
    from batcher.api.session.sql import current_session
    from batcher.api.sql_session import Session
    from batcher.io.credentials import resolve_secret

    if session is None:
        session = current_session()
    if not isinstance(session, Session):
        raise PlanError(f"serve() expects a bt.Session, got {type(session).__name__}")
    _check_governance(auth, catalog, principal_for)
    token = resolve_secret(auth, what="Flight SQL bearer token")
    return _Server(session, location, token, catalog, principal_for, **kwargs)


def _check_governance(
    auth: str | None,
    catalog: SecurityCatalog | None,
    principal_for: Callable[[str], Principal] | None,
) -> None:
    """Refuse a governance configuration that would serve a call ungoverned or ambiguously."""
    if principal_for is not None and auth is not None:
        raise PlanError(
            "serve() takes auth= or principal_for=, not both: principal_for authenticates each "
            "call itself, from the bearer token the client sends"
        )
    if (catalog is None) != (principal_for is None):
        raise PlanError(
            "serve() needs catalog= and principal_for= together: the catalog says what each "
            "caller may read, and principal_for says who the caller is"
        )
    if catalog is not None and not isinstance(catalog, SecurityCatalog):
        raise PlanError(f"serve() expects catalog= to be a bt.SecurityCatalog, got {catalog!r}")
    if principal_for is not None and not callable(principal_for):
        raise PlanError(f"serve() expects principal_for= to be callable, got {principal_for!r}")
    if catalog is None and current_security() is not None:
        raise PlanError(
            "serve() was called inside a security() block, which does not reach the threads "
            "that answer Flight calls, so every call would run ungoverned",
            hint="Pass catalog= and principal_for= to govern each call as its own caller.",
        )
