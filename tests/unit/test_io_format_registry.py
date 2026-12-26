"""The IO format registry is complete — every built-in format is registered.

`io/formats/` is the grouped-by-family + registry scaffolding: a new format is one
file that registers a `SourceFormat`/`SinkFormat`. This guards that the three
built-ins stay wired (a missing registration would silently drop a format).
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor, wait

import pytest

import batcher.io  # noqa: F401 -- import triggers format registration
from batcher._internal.errors import BatcherError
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


def test_an_interrupted_load_is_finished_by_the_next_lookup():
    """A cancelled Ray task left its worker unable to find any format it had not yet loaded."""
    attempts = []

    def define():
        class Early:
            pass

        return Early

    def load() -> None:
        attempts.append(1)
        registry.add("early", define())
        if len(attempts) == 1:
            raise KeyboardInterrupt
        registry.add("late", 1)

    registry: Registry[object] = Registry("thing", on_miss=load)
    with pytest.raises(KeyboardInterrupt):
        registry.get("late")
    assert registry.get("late") == 1
    assert registry.names() == ["early", "late"]
    assert len(attempts) == 2, "a finished load is not repeated"


def test_a_name_taken_by_something_else_is_still_refused():
    registry: Registry[object] = Registry("thing")
    registry.add("taken", Registry)
    with pytest.raises(BatcherError, match="already registered"):
        registry.add("taken", ThreadPoolExecutor)
    registry.add("value", 1)
    with pytest.raises(BatcherError, match="already registered"):
        registry.add("value", 1)


def test_two_lambdas_of_one_module_are_not_the_same_definition():
    registry: Registry[object] = Registry("thing")
    registry.add("taken", lambda: 1)
    with pytest.raises(BatcherError, match="already registered"):
        registry.add("taken", lambda: 2)
