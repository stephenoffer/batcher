"""A SQLite learned-stats store with a remote `uri` is a local file kept in step with a snapshot.

On a managed cluster the default store was one object-storage object per key, which on a stock
Ray image could not open at all (no `s3fs`), so every process learned alone. Now it is SQLite
on the driver's node, seeded from `<shared root>/metadata.db` when a node has no copy yet and
pushed back while it changes and at exit. Each test plays a node by pointing `$BATCHER_HOME`
at its own directory, and a `file://` URL stands in for the shared root.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from batcher.metadata.backends.sqlite import SQLiteBackend

pytestmark = pytest.mark.unit


@pytest.fixture
def node(tmp_path, monkeypatch):
    """Open the store as a node with its own `$BATCHER_HOME`; closed at the end of the test."""
    opened: list[SQLiteBackend] = []

    def open_as(name: str, uri: str) -> SQLiteBackend:
        home = tmp_path / name
        home.mkdir(exist_ok=True)
        monkeypatch.setenv("BATCHER_HOME", str(home))
        backend = SQLiteBackend(uri)
        opened.append(backend)
        return backend

    yield open_as
    for backend in opened:
        backend.close()


def test_a_new_node_starts_from_what_another_node_pushed(node, tmp_path):
    shared = f"file://{tmp_path}/shared/metadata.db"
    first = node("a", shared)
    first.put("learned_params", ("ns", "k"), b"42")
    assert first.push()
    assert node("b", shared).get("learned_params", ("ns", "k")) == b"42"
    # The control: a node pointed at another snapshot learned nothing from this one.
    other = node("c", f"file://{tmp_path}/elsewhere/metadata.db")
    assert other.get("learned_params", ("ns", "k")) is None


def test_an_unchanged_store_does_not_push(node, tmp_path):
    store = node("a", f"file://{tmp_path}/shared/metadata.db")
    assert not store.push()  # nothing written yet
    store.batch_put("t", [(("x",), b"1")])
    assert store.push()
    assert not store.push()  # nothing written since


def test_close_pushes_what_changed_since_the_last_push(node, tmp_path):
    shared = f"file://{tmp_path}/shared/metadata.db"
    store = node("a", shared)
    store.put("t", ("x",), b"1")
    store.close()
    assert node("b", shared).get("t", ("x",)) == b"1"


def test_a_snapshot_that_is_not_a_database_is_not_used(node, tmp_path):
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "metadata.db").write_bytes(b"not a sqlite database at all")
    store = node("a", f"file://{tmp_path}/shared/metadata.db")
    assert store.get("t", ("x",)) is None
    store.put("t", ("x",), b"1")  # and the store it opened instead works
    assert store.get("t", ("x",)) == b"1"


def test_a_plain_path_keeps_no_snapshot(node, tmp_path):
    store = node("a", str(tmp_path / "local.db"))
    store.put("t", ("x",), b"1")
    assert not store.push()


def test_a_later_push_keeps_what_an_earlier_push_saved(node, tmp_path):
    # Two nodes on one snapshot, each with its own copy: the driver pushes first and a worker
    # last. A push that uploaded its copy whole would drop the driver's key.
    shared = f"file://{tmp_path}/shared/metadata.db"
    driver, worker = node("driver", shared), node("worker", shared)
    driver.put("t", ("driver",), b"1")
    assert driver.push()
    worker.put("t", ("worker",), b"2")
    assert worker.push()
    fresh = node("fresh", shared)
    assert fresh.get("t", ("driver",)) == b"1"
    assert fresh.get("t", ("worker",)) == b"2"


def test_a_stale_copy_does_not_undo_a_newer_push(node, tmp_path):
    # The worker seeded its copy before the driver's update, and never wrote that key itself,
    # so its push must not put the old value back.
    shared = f"file://{tmp_path}/shared/metadata.db"
    driver = node("driver", shared)
    driver.put("t", ("k",), b"old")
    assert driver.push()
    worker = node("worker", shared)
    assert worker.get("t", ("k",)) == b"old"
    driver.put("t", ("k",), b"new")
    assert driver.push()
    worker.put("t", ("other",), b"x")
    assert worker.push()
    assert node("fresh", shared).get("t", ("k",)) == b"new"


def test_a_key_both_nodes_wrote_keeps_the_last_push(node, tmp_path):
    shared = f"file://{tmp_path}/shared/metadata.db"
    driver, worker = node("driver", shared), node("worker", shared)
    driver.put("t", ("k",), b"driver")
    assert driver.push()
    worker.put("t", ("k",), b"worker")
    assert worker.push()
    assert node("fresh", shared).get("t", ("k",)) == b"worker"


def test_importing_batcher_alone_loads_neither_sqlite3_nor_pyarrow():
    # On a conda Python pyarrow must not be in the process before sqlite3, because pyarrow's
    # libstdc++ lacks the symbol version sqlite3's ICU needs. The pre-load that orders them
    # (`config.profiles.preload_learned_store`) runs at the first public name, so a bare import
    # stays the three-module facade even on a managed cluster, where the store will be SQLite.
    code = "import sys, batcher; print('sqlite3' in sys.modules, 'pyarrow' in sys.modules)"
    env = {**os.environ, "BATCHER_RAY_CLUSTER": "1"}
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    assert out.stdout.split() == ["False", "False"]
