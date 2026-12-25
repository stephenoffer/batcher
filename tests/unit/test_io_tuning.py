"""I/O hardware-utilization tuning: filesystem reuse + read concurrency.

These are result-invariant knobs that cut the many-small-files object-store tax — a
memoized filesystem (no per-split credential re-walk) and a lifted pyarrow IO thread pool.
"""

from __future__ import annotations

import pyarrow as pa
import pytest

from batcher.io import filesystem as fsmod

pytestmark = pytest.mark.unit


def test_resolve_filesystem_is_memoized_per_authority(monkeypatch):
    # Two object keys in the same bucket resolve to the *same* filesystem façade, and the
    # expensive `from_uri` (credential walk + connection pool) runs once — not per split.
    calls = {"n": 0}

    class _FS:
        type_name = "s3"
        region = "us-west-2"

    class _FakeFS:
        @staticmethod
        def from_uri(p):
            calls["n"] += 1
            return _FS(), p.split("://", 1)[1].rstrip("/")

    monkeypatch.setattr(fsmod.pafs, "FileSystem", _FakeFS)
    fsmod._resolve_uri_fs.cache_clear()
    a = fsmod.resolve_filesystem("s3://bucket/a.parquet")
    b = fsmod.resolve_filesystem("s3://bucket/b.parquet")
    assert a is b  # same cached façade for two keys in one bucket
    assert calls["n"] == 1  # the credential walk ran once, not per object path
    fsmod._resolve_uri_fs.cache_clear()


def test_ensure_io_threads_lifts_the_default_cap():
    from batcher.io.filesystem import ensure_io_threads

    before = pa.io_thread_count()
    try:
        pa.set_io_thread_count(4)  # simulate pyarrow's low default
        ensure_io_threads.cache_clear()
        ensure_io_threads()
        assert pa.io_thread_count() >= 8  # a wide S3 read is no longer throttled to 8
    finally:
        pa.set_io_thread_count(max(1, before))
        ensure_io_threads.cache_clear()


def test_cap_arrow_cpu_threads_lowers_to_usable_cores(monkeypatch):
    from batcher._internal import hardware
    from batcher.io.filesystem import cap_arrow_cpu_threads

    before = pa.cpu_count()
    try:
        # Container throttled to 4 usable cores on a wider host: pyarrow's compute/decode
        # pool must not stay at the host count and over-subscribe onto cores it can't run on.
        monkeypatch.setattr(hardware, "available_cpu_count", lambda: 4)
        pa.set_cpu_count(64)  # simulate pyarrow's host-sized default
        cap_arrow_cpu_threads()
        assert pa.cpu_count() == 4
        # Never *raises* above a caller's lower explicit choice.
        pa.set_cpu_count(2)
        cap_arrow_cpu_threads()
        assert pa.cpu_count() == 2
    finally:
        pa.set_cpu_count(max(1, before))


def test_batcher_io_never_grows_pyarrows_cpu_pool_behind_acero(tmp_path):
    """Growing pyarrow's CPU pool after Acero has run breaks every later Acero query.

    Acero fixes its per-thread state count the first time it runs, from the pool sizes then.
    A larger pool afterwards puts a thread index past that count, and pyarrow raises
    `thread index 10 is out of range [0, 10)`: what a full operator benchmark hit under Ray's
    `OMP_NUM_THREADS=1` once Batcher's first read grew the pool to the usable cores. So
    Batcher only ever lowers it. Run in a fresh interpreter, because the count is fixed once
    per process.
    """
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        f"""
        import numpy as np, pyarrow as pa
        from batcher.io import filesystem as fs
        t = pa.table({{"k": np.arange(2_000_000) % 400_000, "v": np.arange(2_000_000) * 1.0}})
        t.group_by("k").aggregate([("v", "list")])
        before = pa.cpu_count()
        # Every place Batcher touches pyarrow's pools (`grep set_cpu_count python/`).
        fs.resolve_filesystem({str(tmp_path)!r})
        fs.ensure_io_threads()
        fs.cap_arrow_cpu_threads()
        assert pa.cpu_count() <= before, (before, pa.cpu_count())
        t.group_by("k").aggregate([("v", "list")])
        print("ok")
        """
    )
    env = {**__import__("os").environ, "OMP_NUM_THREADS": "1"}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().endswith("ok")
