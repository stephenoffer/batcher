"""Durable offset + commit logs for streaming-query checkpointing.

Both reuse the `SeenStore` pattern — a single small SQLite table with **eager
commit** so a crash never loses a recorded fact — over stdlib ``sqlite3`` (no extra
dependency). The shared `_LogTable` base owns the connection and schema; `OffsetLog`
records, per micro-batch, the source positions read (write-ahead, before
processing); `CommitLog` records which batches durably reached the sink. The
in-flight batch to replay on restart is the one present in the offset log but absent
from the commit log.
"""

from __future__ import annotations

import json
from types import TracebackType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3

__all__ = ["CommitLog", "OffsetLog"]


def _tune(conn: sqlite3.Connection) -> None:
    """Put a checkpoint log in write-ahead-log mode with relaxed sync.

    Every micro-batch commits to both logs, so the default rollback journal charged a
    stream two journal rewrites and fsyncs per epoch — at a 50ms trigger, forty fsyncs a
    second spent on bookkeeping rather than on data. WAL appends instead.

    ``synchronous=NORMAL`` is the right durability point rather than a shortcut, and the
    reason is the direction in which this log is allowed to be wrong. Under WAL it survives
    a *process* crash intact; an OS-level crash can lose the last few commits. Losing an
    offset row means the epoch is re-read; losing a commit row means a published epoch is
    replayed. Both land in the sink's idempotency check — which is precisely the mechanism
    the whole two-phase design exists to lean on — so the worst case is repeated work. The
    failure this log must never produce is the opposite one, recording a batch as committed
    before its rows are durable, and that ordering is enforced by the caller, not by fsync.
    """
    import sqlite3

    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    except sqlite3.Error:  # pragma: no cover - filesystem-dependent
        pass


class _LogTable:
    """A SQLite-backed log table with eager commit (the `SeenStore` pattern)."""

    __slots__ = ("_conn",)

    def __init__(self, path: str, schema: str) -> None:
        # Imported here and not at module scope, as `seen_store` beside this already does:
        # `sqlite3` is not loadable on a common Anaconda install with a pip-installed
        # pyarrow (pyarrow binds the system `libstdc++` first, after which Anaconda's
        # `_sqlite3` cannot load its ICU dependency). Eagerly, that made the stdlib module
        # a precondition of *importing* the checkpoint package rather than of writing a
        # checkpoint, so `tests/unit/test_checkpoint.py` failed at collection on such a box
        # and a streaming query that never checkpoints paid for one that does. The metadata
        # backends were moved off the same hazard; this package's logs were missed.
        import sqlite3

        # The streaming-query loop runs on a background thread, so the connection is
        # used from a different thread than it was opened on. Access is serialized
        # (recovery on the main thread before the loop starts, then only the loop
        # thread), so disabling the same-thread check is safe here.
        self._conn = sqlite3.connect(path, check_same_thread=False)
        _tune(self._conn)
        self._conn.execute(schema)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> _LogTable:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


_OFFSET_SCHEMA = """
CREATE TABLE IF NOT EXISTS offsets (
    batch_id  INTEGER NOT NULL,
    source_id INTEGER NOT NULL,
    position  TEXT    NOT NULL,
    PRIMARY KEY (batch_id, source_id)
)
"""


class OffsetLog(_LogTable):
    """Per-micro-batch source positions (write-ahead: recorded before processing).

    `position` is the opaque JSON a `Checkpointable` source returns from
    ``snapshot_position()`` — the log never interprets it.
    """

    def __init__(self, path: str) -> None:
        super().__init__(path, _OFFSET_SCHEMA)

    def record(self, batch_id: int, source_id: int, position: dict[str, Any]) -> None:
        """Record (idempotently) the position consumed for ``(batch_id, source_id)``."""
        self._conn.execute(
            "INSERT INTO offsets(batch_id, source_id, position) VALUES(?, ?, ?) "
            "ON CONFLICT(batch_id, source_id) DO UPDATE SET position = excluded.position",
            (batch_id, source_id, json.dumps(position)),
        )
        self._conn.commit()

    def latest_batch(self) -> int | None:
        """The highest batch id recorded, or ``None`` if the log is empty."""
        row = self._conn.execute("SELECT MAX(batch_id) FROM offsets").fetchone()
        return row[0] if row is not None else None

    def position_at(self, batch_id: int) -> dict[int, dict[str, Any]]:
        """The ``{source_id: position}`` recorded for ``batch_id`` (empty if none)."""
        cur = self._conn.execute(
            "SELECT source_id, position FROM offsets WHERE batch_id = ?", (batch_id,)
        )
        return {sid: json.loads(pos) for sid, pos in cur.fetchall()}

    def prune(self, keep_through: int) -> None:
        """Delete offset rows for batches strictly before ``keep_through``.

        Recovery only ever seeks to the *last committed* batch's position, so every earlier
        offset row is dead weight. Without this the offset log grew one row per source per
        micro-batch forever — a per-second stream accumulates millions of rows over a month.
        ``keep_through`` is the last committed batch, whose row must survive for recovery.
        """
        self._conn.execute("DELETE FROM offsets WHERE batch_id < ?", (keep_through,))
        self._conn.commit()


_COMMIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS commits (
    batch_id     INTEGER PRIMARY KEY,
    sink_token   TEXT,
    state_head   TEXT
)
"""


class CommitLog(_LogTable):
    """Which micro-batches completed and were durably written to the sink."""

    def __init__(self, path: str) -> None:
        super().__init__(path, _COMMIT_SCHEMA)
        # A log written before commits named their state has no such column. Its rows read
        # as None, which recovery takes as "find the chain by name", as it always did.
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(commits)")}
        if "state_head" not in columns:
            self._conn.execute("ALTER TABLE commits ADD COLUMN state_head TEXT")
            self._conn.commit()

    def commit(
        self,
        batch_id: int,
        sink_token: str | None = None,
        state_head: tuple[int, int] | None = None,
    ) -> None:
        """Mark ``batch_id`` durably committed (idempotent), with the state it depends on.

        `state_head` is the newest file of the running state's chain, as ``(batch_id,
        crc32)``; recovery rebuilds the chain back from it (`StateStore.restore_chain`).
        """
        head = json.dumps(list(state_head)) if state_head is not None else None
        self._conn.execute(
            "INSERT INTO commits(batch_id, sink_token, state_head) VALUES(?, ?, ?) "
            "ON CONFLICT(batch_id) DO UPDATE SET sink_token = excluded.sink_token, "
            "state_head = excluded.state_head",
            (batch_id, sink_token, head),
        )
        self._conn.commit()

    def state_head(self, batch_id: int) -> tuple[int, int] | None:
        """The state chain's newest file as `batch_id` committed it, or None if it named none."""
        cur = self._conn.execute("SELECT state_head FROM commits WHERE batch_id = ?", (batch_id,))
        row = cur.fetchone()
        if row is None or row[0] is None:
            return None
        bid, crc = json.loads(row[0])
        return int(bid), int(crc)

    def last_committed(self) -> int | None:
        """The highest committed batch id, or ``None`` if none committed yet."""
        row = self._conn.execute("SELECT MAX(batch_id) FROM commits").fetchone()
        return row[0] if row is not None else None

    def sink_token(self, batch_id: int) -> str | None:
        """What the sink reported writing for `batch_id`, or `None`.

        The read counterpart of the token `commit` records. Without it the column was
        write-only, which is not a record: the log could be asked *whether* a batch
        committed and never *what* the sink did for it — the difference between an audit
        trail a `foreachBatch` sink can dedup against and a list of batch ids.

        Args:
            batch_id: The committed micro-batch to look up.

        Returns:
            The sink's token, or `None` when the batch is absent or wrote nothing.
        """
        cur = self._conn.execute("SELECT sink_token FROM commits WHERE batch_id = ?", (batch_id,))
        row = cur.fetchone()
        return row[0] if row is not None else None

    def is_committed(self, batch_id: int) -> bool:
        """Whether ``batch_id`` has been committed."""
        cur = self._conn.execute("SELECT 1 FROM commits WHERE batch_id = ?", (batch_id,))
        return cur.fetchone() is not None

    def prune(self, keep_through: int) -> None:
        """Delete commit rows for batches strictly before ``keep_through``.

        Recovery reads only ``last_committed()`` (the max) and the in-flight batch's
        absence, so older commit rows are never consulted. Keeping the ``keep_through`` row
        preserves the max; earlier rows are pruned to bound the commit log the same way the
        offset log and state store are bounded.
        """
        self._conn.execute("DELETE FROM commits WHERE batch_id < ?", (keep_through,))
        self._conn.commit()
