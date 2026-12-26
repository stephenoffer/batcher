"""Keep a node-local SQLite learned-stats file in step with one snapshot object.

`backend="sqlite"` with a remote `uri` (``s3://…/metadata.db``, ``gs://…``, ``file://…``)
works on a local copy of the database and treats the remote object as its durable home: it
is pulled when the store opens on a node with no local copy yet, and pushed every few
minutes while the store has changed and once more when the process exits. Every read and
write stays a local SQLite operation. The per-key object store this replaces as the cluster
default put a network round trip on the driver for each operator a query recorded, and on a
stock Ray image it could not open at all, because `fsspec` has no `s3fs` there; the transfer
here goes through `pyarrow.fs`, which pyarrow ships with.

Learned statistics tolerate what this gives up: a driver that dies between pushes loses what
it learned since the last one, and two clusters pushing the same object keep the last push.
"""

from __future__ import annotations

import atexit
import hashlib
import os
import sqlite3
import tempfile
import threading

from batcher._internal.logging import note_suppressed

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
        if filesystem.get_file_info(remote).type == pafs.FileType.NotFound:
            return
        with (
            filesystem.open_input_stream(remote) as src,
            tempfile.NamedTemporaryFile(dir=os.path.dirname(path), delete=False) as dst,
        ):
            while chunk := src.read(8 << 20):
                dst.write(chunk)
        if _opens(dst.name):
            os.replace(dst.name, path)
        else:
            os.unlink(dst.name)
            note_suppressed("metadata", "use a learned-stats snapshot", ValueError(uri))
    except Exception as exc:  # a snapshot that cannot be fetched costs learning, not a query
        note_suppressed("metadata", "pull the learned-stats snapshot", exc)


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

    The copy comes from SQLite's backup API under the store's own lock, so it is a committed
    state of the database however busy its writers are. Pushes run on a daemon thread every
    `every_s` and once at interpreter exit; `close` stops both and pushes a last time.
    """

    def __init__(
        self, conn: sqlite3.Connection, lock: threading.Lock, uri: str, every_s: float
    ) -> None:
        self._conn, self._lock, self._uri = conn, lock, uri
        self._dirty = False
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, args=(every_s,), name="metadata-snapshot", daemon=True
        )
        self._thread.start()
        atexit.register(self.push)

    def mark(self) -> None:
        """Note that the store changed since the last push."""
        self._dirty = True

    def push(self) -> bool:
        """Upload the store if it changed since the last push; whether it uploaded."""
        if not self._dirty:
            return False
        self._dirty = False
        try:
            from pyarrow import fs as pafs

            filesystem, remote = pafs.FileSystem.from_uri(self._uri)
            with tempfile.TemporaryDirectory() as scratch:
                copy = os.path.join(scratch, "metadata.db")
                target = sqlite3.connect(copy)
                try:
                    with self._lock:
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
