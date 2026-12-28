"""Keep a node-local SQLite learned-stats file in step with one snapshot object.

`backend="sqlite"` with a remote `uri` (``s3://…/metadata.db``, ``gs://…``, ``file://…``)
works on a local copy of the database and treats the remote object as its durable home: it
is pulled when the store opens on a node with no local copy yet, and pushed every few
minutes while the store has changed and once more when the process exits. Every read and
write stays a local SQLite operation. The per-key object store this replaces as the cluster
default put a network round trip on the driver for each operator a query recorded, and on a
stock Ray image it could not open at all, because `fsspec` has no `s3fs` there; the transfer
here goes through `pyarrow.fs`, which pyarrow ships with.

A push merges the snapshot in before it uploads, so what another node pushed survives it: the
driver and its workers each keep a copy on their own node, and an upload of the copy alone let
whichever process pushed last erase everything the others had learned. Learned statistics
tolerate what is still given up: a driver that dies between pushes loses what it learned since
the last one, and two pushes that overlap in time can drop what the first one added.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import sqlite3
import tempfile
import threading
from collections.abc import Iterable
from typing import TYPE_CHECKING

from batcher._internal.logging import note_suppressed

if TYPE_CHECKING:
    from pyarrow import fs as pafs

__all__ = ["PUSH_EVERY_S", "SnapshotPusher", "is_remote", "local_copy_path", "pull"]

#: Seconds between pushes of a changed store. A driver preempted mid-run loses at most this
#: much learning; a push is one object, so the network cost of a short interval is small.
PUSH_EVERY_S = 300.0


def is_remote(uri: str) -> bool:
    """Whether `uri` names a snapshot object rather than a local database file."""
    return "://" in uri


def local_copy_path(uri: str, home: str) -> str:
    """The node-local working copy for the snapshot at `uri`, under the directory `home`."""
    digest = hashlib.sha1(uri.encode(), usedforsecurity=False).hexdigest()[:16]
    return os.path.join(home, f"metadata-{digest}.db")


def pull(uri: str, path: str) -> None:
    """Seed `path` from the snapshot at `uri`, when there is a snapshot and no local copy yet.

    A copy already on this node is newer than or as new as the snapshot it was seeded from,
    so it is kept. A snapshot that does not open as a database is left unused rather than
    becoming a store every query then fails to read.
    """
    if os.path.exists(path):
        return
    try:
        from pyarrow import fs as pafs

        filesystem, remote = pafs.FileSystem.from_uri(uri)
        fetched = _fetch(filesystem, remote, os.path.dirname(path))
        if fetched is not None:
            os.replace(fetched, path)
    except Exception as exc:  # a snapshot that cannot be fetched costs learning, not a query
        note_suppressed("metadata", "pull the learned-stats snapshot", exc)


def _fetch(filesystem: pafs.FileSystem, remote: str, directory: str) -> str | None:
    """Download the snapshot at `remote` into `directory`: its path, or None if there is none.

    A snapshot that does not open as a database is deleted and reported, never returned.
    """
    from pyarrow import fs as pafs

    if filesystem.get_file_info(remote).type == pafs.FileType.NotFound:
        return None
    with (
        filesystem.open_input_stream(remote) as src,
        tempfile.NamedTemporaryFile(dir=directory, delete=False) as dst,
    ):
        while chunk := src.read(8 << 20):
            dst.write(chunk)
    if _opens(dst.name):
        return dst.name
    os.unlink(dst.name)
    note_suppressed("metadata", "use a learned-stats snapshot", ValueError(remote))
    return None


def _merge(conn: sqlite3.Connection, snapshot: str, written: set[tuple[str, str]]) -> None:
    """Take every row of `snapshot` except those this process wrote since its last push.

    So another node's keys survive this push, and a value this node only read from an older
    snapshot gives way to the newer one. A key both wrote keeps this node's: the later push.
    """
    src = sqlite3.connect(snapshot)
    try:
        rows = src.execute("SELECT tbl, key, value FROM kv").fetchall()
    finally:
        src.close()
    with conn:
        conn.executemany(
            "INSERT OR REPLACE INTO kv (tbl, key, value) VALUES (?, ?, ?)",
            [row for row in rows if (row[0], row[1]) not in written],
        )


def _opens(path: str) -> bool:
    """Whether `path` is a SQLite database that passes `quick_check`."""
    try:
        conn = sqlite3.connect(path)
        try:
            return conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        finally:
            conn.close()
    except sqlite3.Error:
        return False


class SnapshotPusher:
    """Pushes a consistent copy of a SQLite store to its snapshot when the store has changed.

    The snapshot is merged into the store first (`_merge`), so the keys this process did not
    write come from the newest push. The copy comes from SQLite's backup API under the store's
    own lock, so it is a committed state of the database however busy its writers are. Pushes
    run on a daemon thread every `every_s` and once at interpreter exit; `close` stops both and
    pushes a last time.
    """

    def __init__(
        self, conn: sqlite3.Connection, lock: threading.Lock, uri: str, every_s: float
    ) -> None:
        self._conn, self._lock, self._uri = conn, lock, uri
        self._dirty = False
        # `(table, encoded key)` written or deleted since the last push. Read and swapped
        # under the store's lock, which is also where the store calls `mark`.
        self._written: set[tuple[str, str]] = set()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, args=(every_s,), name="metadata-snapshot", daemon=True
        )
        self._thread.start()
        atexit.register(self.push)

    def mark(self, rows: Iterable[tuple[str, str]]) -> None:
        """Note that the store changed since the last push, at `(table, encoded key)` `rows`."""
        self._written.update(rows)
        self._dirty = True

    def push(self) -> bool:
        """Upload the store if it changed since the last push; whether it uploaded."""
        if not self._dirty:
            return False
        self._dirty = False
        written: set[tuple[str, str]] = set()
        try:
            from pyarrow import fs as pafs

            filesystem, remote = pafs.FileSystem.from_uri(self._uri)
            with tempfile.TemporaryDirectory() as scratch:
                theirs = _fetch(filesystem, remote, scratch)
                copy = os.path.join(scratch, "metadata.db")
                target = sqlite3.connect(copy)
                try:
                    with self._lock:
                        written, self._written = self._written, set()
                        if theirs is not None:
                            _merge(self._conn, theirs, written)
                        self._conn.backup(target)
                finally:
                    target.close()
                parent = remote.rsplit("/", 1)[0]
                if parent != remote:
                    filesystem.create_dir(parent, recursive=True)
                partial = f"{remote}.partial"
                with open(copy, "rb") as src, filesystem.open_output_stream(partial) as dst:
                    while chunk := src.read(8 << 20):
                        dst.write(chunk)
                filesystem.move(partial, remote)
            return True
        except Exception as exc:  # the next push retries what this one missed
            with self._lock:
                self._written |= written
            self._dirty = True
            note_suppressed("metadata", "push the learned-stats snapshot", exc)
            return False

    def close(self) -> None:
        """Stop the periodic pushes and push what changed since the last one."""
        self._stop.set()
        atexit.unregister(self.push)
        self.push()

    def _loop(self, every_s: float) -> None:
        while not self._stop.wait(every_s):
            self.push()
