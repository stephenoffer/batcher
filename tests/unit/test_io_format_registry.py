"""The IO format registry is complete — every built-in format is registered.

`io/formats/` is the grouped-by-family + registry scaffolding: a new format is one
file that registers a `SourceFormat`/`SinkFormat`. This guards that the three
built-ins stay wired (a missing registration would silently drop a format).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, wait

import batcher.io  # noqa: F401 -- import triggers format registration
from batcher._internal.registry import Registry
from batcher.io.formats.base import SINKS, SOURCES

BUILTIN_FORMATS = {"parquet", "csv", "json"}


def test_builtin_sources_registered():
    assert set(SOURCES.names()) >= BUILTIN_FORMATS


def test_builtin_sinks_registered():
    assert set(SINKS.names()) >= BUILTIN_FORMATS


def test_registered_formats_resolve():
    for name in BUILTIN_FORMATS:
        assert SOURCES.get(name) is not None
        assert SINKS.get(name) is not None


def test_a_lookup_waits_for_another_threads_load():
    """A second thread was told a format did not exist while the first was still loading it."""
    loading, finish = threading.Event(), threading.Event()

    def load() -> None:
        loading.set()
        assert finish.wait(10)
        assert "late" not in registry, "a lookup from inside the hook answers, not recurses"
        registry.add("late", 1)

    registry: Registry[int] = Registry("thing", on_miss=load)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(registry.get, "late")
        assert loading.wait(10)
        second = pool.submit(registry.get, "late")
        wait([second], timeout=0.2)  # long enough for an unguarded lookup to miss
        finish.set()
        assert (first.result(10), second.result(10)) == (1, 1)
