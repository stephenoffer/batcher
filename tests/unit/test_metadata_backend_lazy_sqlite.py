"""A query must not require `sqlite3` unless the SQLite metadata backend was chosen.

The executor imports `batcher.metadata.backends` to build its default in-process store, and
that package used to import `SQLiteBackend` — and with it the stdlib `sqlite3` — eagerly. That
made `sqlite3` a precondition of every query, and it is not always loadable: on a common
Anaconda install with a pip-installed `pyarrow`, pyarrow binds the system `libstdc++` first and
Anaconda's `_sqlite3` then fails to load its ICU dependency (`CXXABI_1.3.15 not found`). Every
query and every example failed there, on a deployment that had never asked for SQLite.

The checks run in a subprocess, because "was `sqlite3` imported" is a property of a whole
process and any earlier test in this one may already have imported it.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from batcher.config import profiles

pytestmark = pytest.mark.unit

#: Every variable that makes the environment choose a SQLite store: the managed-cluster markers
#: (`resolve_learned_store`) and the spot ones (the spot profile). Anyscale sets two of them on
#: every node, so a suite run there must clear them to test the default store.
_STORE_SIGNALS = (
    *profiles._MANAGED_AUTOSCALE_VARS,
    *profiles._SPOT_FLAG_VARS,
    *profiles._SPOT_LIFECYCLE_VARS,
)


def _run(code: str, **signals: str) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k not in _STORE_SIGNALS} | signals
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env
    )


def test_a_default_query_never_imports_sqlite3() -> None:
    result = _run(
        "import sys, batcher as bt\n"
        "assert bt.from_pydict({'a': [1, 2]}).agg(s=bt.col('a').sum()).to_pydict() == {'s': [3]}\n"
        "print('sqlite3' in sys.modules)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False", (
        "a query on the default in_process backend imported sqlite3, so it fails wherever "
        "sqlite3 cannot load"
    )


@pytest.mark.parametrize(
    "signal", [{"BATCHER_RAY_CLUSTER": "1"}, {"ANYSCALE_CLUSTER_ID": "c"}, {"BATCHER_SPOT": "1"}]
)
def test_where_the_store_will_be_sqlite_sqlite3_loads_before_pyarrow(signal) -> None:
    """On a managed or spot cluster the store is SQLite, and on a conda Python it opens only then.

    Once pyarrow has loaded the system libstdc++, a conda `_sqlite3` cannot load its ICU
    (`CXXABI_1.3.15`), so the first public name must load `sqlite3` before it imports
    pyarrow. The conflict is Linux's, so the platform gate is lifted to test this anywhere.
    """
    result = _run(
        "import sys, batcher as bt\n"
        "import batcher.config.profiles as profiles\n"
        "profiles._PRELOAD_SQLITE = True\n"
        "bt.from_pydict({'a': [1]})\n"
        "names = list(sys.modules)\n"
        "print(repr(('sqlite3' in names, 'pyarrow' in names)))\n"
        "print('sqlite3' in names and names.index('sqlite3') < names.index('pyarrow'))\n",
        **signal,
    )
    assert result.returncode == 0, result.stderr
    loaded, ordered = result.stdout.strip().splitlines()
    assert loaded == "(True, True)", f"sqlite3 and pyarrow loaded: {loaded}"
    assert ordered == "True", "pyarrow loaded before sqlite3, so a conda node cannot open SQLite"


def test_the_facade_still_exports_the_sqlite_backend() -> None:
    """Lazy, not removed: `from batcher.metadata.backends import SQLiteBackend` keeps working."""
    result = _run(
        "import sqlite3\n"  # loaded first, so this checks the facade rather than the environment
        "from batcher.metadata.backends import SQLiteBackend, __all__\n"
        "assert 'SQLiteBackend' in __all__\n"
        "print(SQLiteBackend.__name__)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "SQLiteBackend"


def test_choosing_sqlite_where_it_cannot_load_is_a_config_error_not_a_crash(monkeypatch) -> None:
    """The failure moves to the one place that asked for SQLite, and it names the setting."""
    import builtins

    from batcher._internal.errors import ConfigError
    from batcher.metadata.backends import factory

    real_import = builtins.__import__

    def refuse_sqlite(name, *args, **kwargs):
        if name == "batcher.metadata.backends.sqlite" or name == "sqlite3":
            raise ImportError("simulated: sqlite3 cannot load")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "batcher.metadata.backends.sqlite", raising=False)
    monkeypatch.setattr(builtins, "__import__", refuse_sqlite)
    with pytest.raises(ConfigError, match=r"metadata\.backend='sqlite'"):
        factory.make_backend("sqlite", ":memory:")
