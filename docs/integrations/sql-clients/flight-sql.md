# Flight SQL

{py:func}`batcher.integrations.flightsql.serve` starts an Arrow Flight SQL service over a {py:class}`Session <batcher.Session>`, so a remote client sends SQL and reads Arrow back over gRPC. It's a pilot covering statements, bound parameters, streamed results, cancellation, token authentication, and per-caller governance.

:::{warning}
Not yet verified against a live Flight SQL client such as the ADBC or JDBC driver; see tests/PENDING_VERIFICATION.md. The tests run a localhost round trip with a pyarrow Flight client, and check the protobuf encoding against the protobuf runtime.
:::

## Start a server

`serve` returns a running pyarrow Flight server. Its `port` attribute is the bound port, `serve()` blocks until it stops, and `shutdown()` stops it. Every client runs against the one session, so a table registered on it is visible to all of them. The `flightsql` extra names pyarrow with Flight, which pyarrow's PyPI wheels already include.

```python
import batcher as bt
from batcher.integrations import flightsql

session = bt.Session()
session.register("orders", bt.from_pydict({"id": [1, 2, 3]}))
server = flightsql.serve(session, "grpc://127.0.0.1:0", auth="s3cret-token")
print(server.port > 0)
# True
server.shutdown()
```

`auth` is one shared bearer token. Every call must send it as an `authorization: Bearer <token>` header, and the server compares it in constant time. It may be a secret reference such as `env:NAME` or `file:PATH`, resolved once at startup. With `auth=None` the server accepts every call, which is only appropriate on a trusted interface. Over anything but localhost, listen on a `grpc+tls://` location and pass `tls_certificates=`, because a bearer token over plaintext gRPC is readable on the path.

## Govern each caller

A shared token makes every client the same identity. To run each call as its own {py:class}`Principal <batcher.Principal>` under a governance policy, pass `catalog=` and `principal_for=` instead of `auth=`:

```python
from batcher.governance.authn import HmacTokenVerifier

verifier = HmacTokenVerifier(key="s3cret-signing-key", issuer="gateway")
policy = bt.SecurityCatalog().mask_column(
    "/lake/main/people", "ssn", lambda c: bt.mask(c, show_last=4), exempt=["admin"]
)
server = flightsql.serve(session, catalog=policy, principal_for=verifier.verify)
print(server.port > 0)
# True
server.shutdown()
```

Each client sends its own bearer token, here one minted by `verifier.mint(...)`. `principal_for` receives that token and returns the principal the call runs as. It must verify the token and raise `AuthenticationError` to refuse it, so pass a verifier's `verify` method, or {py:obj}`bt.authenticate <batcher.authenticate>` with a verifier installed. A call with no token, a token that fails verification, or an expired one gets an unauthenticated error.

The server then opens {py:obj}`bt.security(catalog, principal) <batcher.security>` around every engine call it makes for that caller: building the plan, streaming its batches, and running DML. It has to, because {py:obj}`bt.security() <batcher.security>` is scoped to the thread that opens it, and the gRPC threads that answer calls don't inherit it. A read or write the policy denies gets an unauthorized error. A ticket from `GetFlightInfo`, a prepared statement, and a cancellation are answered only for the principal that created them, identified by issuer, name, roles and attributes, so a refreshed token keeps its tickets and one that lost a role does not.

Every caller shares the session, so a governed server refuses any statement that would change what the others see: `CREATE`, `DROP` and `ALTER`, `INSERT`, `UPDATE`, `DELETE` and `MERGE` into a table registered on the session, and `USE`, `SET` and similar session commands. A `CREATE TABLE ... AS` run by an administrator would otherwise bind the administrator's rows to a name every analyst then reads. Queries, `DESCRIBE`, `SHOW`, `EXPLAIN` of an allowed statement, and DML on a catalog table still run, each checked against the caller's own policy. Define tables, views and the current catalog on the `Session` before serving it.

Governance applies where a table is read. A table a statement names from the session's catalog, such as one attached with `session.catalog.attach(bt.Catalog.from_directory(...))`, is read during the call and governed for that caller. A `Dataset` registered with `session.register` was read when it was registered, so it keeps whatever policy it was read under. Keep governed tables in a catalog.

`catalog=` and `principal_for=` go together, and `principal_for=` replaces `auth=` rather than adding to it. Calling `serve` inside a {py:obj}`bt.security() <batcher.security>` block without them raises `PlanError`, because that block would not reach the threads that answer calls and every call would run ungoverned.

## What a client can do

The service answers these Flight SQL commands:

| Command | Flight call | Effect |
|---|---|---|
| `CommandStatementQuery` | `GetFlightInfo`, then `DoGet` | Runs a query and streams the result |
| `CommandStatementUpdate` | `DoPut` | Runs a statement for its effect |
| `CreatePreparedStatement`, `ClosePreparedStatement` | `DoAction` | Holds a statement with `?` placeholders |
| `CommandPreparedStatementQuery` | `DoPut` binds, then `GetFlightInfo` and `DoGet` run | Runs a prepared query with its bound row |
| `CommandPreparedStatementUpdate` | `DoPut` | Runs a prepared statement once per bound row |
| `CancelFlightInfo` | `DoAction` | Stops a result stream at its next batch |

Parameters bind through `Session.sql`'s `params=`: the bound batch's first row fills the `?` placeholders by position, as typed values. A result streams from {py:obj}`Dataset.iter_batches <batcher.Dataset.iter_batches>`, one Arrow batch per Flight message. A cancelled stream ends with a cancellation error, never with a short result that looks complete. Each `DoGet` ticket is read once.

## Requirements and limitations

There are no transactions. `BeginTransaction` and any command carrying a `transaction_id` are refused. An update reports a record count of `-1`, Flight SQL's "unknown".

Catalog metadata commands such as `GetSqlInfo`, `GetTables`, and `GetCatalogs` are refused as unimplemented. Query `information_schema` instead. A client that requires `GetSqlInfo` on connect won't work with the pilot. A prepared statement doesn't report its parameter or result schema when it's created.

Cancellation is checked between batches, so a query computing its first batch notices only once that batch is ready.

## See also

- {doc}`dbapi`: the in-process adapter for Python clients.
- {doc}`/api/operations/sql-clients`: the reference for `serve`.
