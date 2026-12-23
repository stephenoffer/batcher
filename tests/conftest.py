"""Suite-wide fixtures.

The one cross-cutting concern every test shares: the process-global `MetadataHub`.
It accumulates learned statistics (cardinalities, selectivities, GPU utilization)
across executions so plans improve with use — but in a test process that makes
outcomes *order-dependent*: a test asserting on cardinality- or cost-driven plan
shape (join build-side choice, adaptive cardinalities, approximate quantiles) can be
perturbed by stats an earlier test recorded. Resetting the hub before each test makes
the suite deterministic regardless of collection order, without changing production
behavior (the reset only drops the cached in-process handle).

Learning *within* a single test (multiple `collect()`s in one function) is preserved
— the reset happens only between tests.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import socket
import sys
import tempfile
from pathlib import Path

import pytest

import _skip_ledger

_DOCS_TESTS = Path(__file__).parent / "docs"

# The heavy optional backends `ci.yml` deliberately does NOT install (it runs `.[dev]`):
# its own comment says the tests that need them "skip via importorskip", so the
# deterministic core gate must stay green with them absent. Any test that reaches one of
# these only at runtime — `collect(distributed=True)`, a `torch` autocast helper, a bare
# `import ray` in the body — fails instead of skipping unless guarded, and many are not.
_OPTIONAL_BACKENDS = ("ray", "torch", "tensorflow", "vllm", "cuda")


def _backend_available(name: str) -> bool:
    # CUDA is a driver, not a module: no `import cuda` ever succeeds, so probing it like the
    # others recorded it absent on every host and skipped GPU failures on GPU hosts too.
    if name == "cuda":
        return shutil.which("nvidia-smi") is not None
    # `find_spec` rather than import (these are heavy) and tolerate a blocking meta-path
    # finder raising instead of returning None.
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


_MISSING_BACKENDS = frozenset(b for b in _OPTIONAL_BACKENDS if not _backend_available(b))

#: Which optional backends this environment has, as the skip ledger records it (`_skip_ledger`).
_BACKENDS = {b: b not in _MISSING_BACKENDS for b in _OPTIONAL_BACKENDS}

#: Node ids of the failures `pytest_runtest_makereport` turned into skips this session.
_CONVERTED_SKIPS: list[str] = []


def _absent_backend(exc: BaseException | None) -> str | None:
    """The absent optional backend `exc`, or an error it wraps, says is not installed, if any.

    Three shapes reach here: a bare ``import torch``/``import ray`` raises
    ``ModuleNotFoundError`` (``.name`` set by the import system); ``collect(distributed=True)``
    and the ML autocast/loader paths raise batcher's typed ``BackendError`` /
    ``MissingDependencyError`` naming the extra; and the same wrapped as the cause of a
    later error. Matched by class name + module name so this file imports nothing from
    ``batcher``. Only backends confirmed *absent* count, so a test failing for a real reason
    while the backend is installed is never silently skipped.
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ModuleNotFoundError):
            root = (exc.name or "").split(".")[0]
            if root in _MISSING_BACKENDS:
                return root
        if type(exc).__name__ in {"BackendError", "MissingDependencyError"}:
            # Whole words only: as a substring, "ray" matched every "array" and "ndarray",
            # and "torch" matched a `torch_predictor` usage error, skipping real failures.
            msg = str(exc).lower()
            for backend in _OPTIONAL_BACKENDS:
                if backend in _MISSING_BACKENDS and re.search(rf"\b{backend}\b", msg):
                    return backend
        exc = exc.__cause__ or exc.__context__
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Turn an absent-optional-backend failure into a skip, per ci.yml's stated intent.

    The distributed / GPU / autoscale / torch-loader tests need a heavy backend `ci.yml`
    does not install. Most guard with ``importorskip``, but the ones that reach the backend
    only at runtime (``collect(distributed=True)``, a torch autocast helper, a bare
    ``import ray``) do not, so without it they *fail* rather than skip — reddening the exact
    core gate ci.yml runs. Converting that one error class to a skip here covers every such
    test (including modules that mix single-node and distributed cases, where a module-level
    ``importorskip`` would wrongly skip the single-node ones) from one place. It keys off
    backends *proven absent* at startup, so it is inert wherever the backend is installed —
    the dev env, the bench lineup, CI's own backend-bearing jobs — and a real regression
    there still fails.
    """
    outcome = yield
    if not _MISSING_BACKENDS or call.excinfo is None:
        return
    backend = _absent_backend(call.excinfo.value)
    if backend is None:
        return
    report = outcome.get_result()
    if report.outcome == "failed":
        report.outcome = "skipped"
        reason = f"Skipped: optional backend not installed ({backend})"
        report.longrepr = (str(item.fspath), item.location[1] or 0, reason)
        _CONVERTED_SKIPS.append(item.nodeid)


def pytest_sessionstart(session):
    """Stop a lane whose expected backend is missing before it can skip its way to green."""
    _skip_ledger.require_expected_backends(_BACKENDS)


def pytest_runtest_logreport(report):
    """Record every skipped test for the ledger, marking those this file converted."""
    _skip_ledger.record(report, converted=report.nodeid in _CONVERTED_SKIPS)


def pytest_collectreport(report):
    """Record a module skipped whole at collection, such as by a top-level `importorskip`."""
    _skip_ledger.record(report)


def pytest_terminal_summary(terminalreporter):
    """Say how many failures became skips, so a converted failure is never silent."""
    _skip_ledger.summary(terminalreporter)
    if _CONVERTED_SKIPS:
        terminalreporter.write_sep(
            "-", f"{len(_CONVERTED_SKIPS)} failure(s) skipped: an optional backend is absent"
        )
        for nodeid in _CONVERTED_SKIPS:
            terminalreporter.write_line(nodeid)
    if ray_cluster := sys.modules.get("_ray_cluster"):  # imported only if a test used Ray
        ray_cluster.report_ray_infrastructure(terminalreporter)


def pytest_sessionfinish(session, exitstatus):
    """Write the skip ledger, and fail the run when Ray never came up."""
    _skip_ledger.write(_BACKENDS)
    if ray_cluster := sys.modules.get("_ray_cluster"):
        ray_cluster.fail_session_on_ray_infrastructure(session)


def pytest_configure(config):
    """Drop the platform's injected Ray runtime-env hook before any test starts Ray.

    A managed workspace (Anyscale) exports ``RAY_RUNTIME_ENV_HOOK``, and that hook merges
    the workspace's cluster-wide pip list into *every* runtime env Ray builds. If any entry
    in that list is unresolvable, every Ray worker dies in `RuntimeEnvSetupError` before it
    runs a line — and one entry is reliably unresolvable, because installing this project
    the way its own docs say to (``pip install 'batcher-engine[delta]'``) registers
    ``batcher-engine[delta]`` as a cluster dependency that no index can serve.

    The engine already pins ``pip: None`` in the runtime env it builds itself
    (`dist/executors/ray_runtime/lifecycle.py::_self_ship_runtime_env`), but the hook runs
    on *any* ``ray.init``, including the implicit one Ray Data does inside
    `bt.from_ray_dataset`. So the interop and distributed tests inherited the broken list
    from a code path the engine never sees.

    Dropping the hook for the test process only. Workers then use the node's base image,
    which is where the workspace's packages already live, so nothing is lost. This is the
    same defence the engine applies to a hook whose module is missing.
    """
    for var in ("RAY_RUNTIME_ENV_HOOK", "RAY_RUNTIME_ENV_PLUGINS"):
        os.environ.pop(var, None)


@pytest.fixture(autouse=True)
def _docs_run_like_a_reader(request, monkeypatch):
    """Doc examples execute the way a reader runs them: one process, no attached cluster.

    `resolve_distributed("auto", ...)` consults the *live* Ray session, which makes the docs
    suite order-dependent. Run it alone and every example executes locally, exactly as a
    reader sees it; run it after a suite that happened to start Ray (the io and distributed
    tests do) and the same examples suddenly route to a multi-node cluster.

    That is not hypothetical. A doc example that defines its own `Source` — the custom
    connector guide does, and it is the whole point of that page — cannot report a row
    count, so "auto" takes the *unknown size means assume large* branch and distributes it.
    The class is defined in the doc block, so it exists on no worker, and the page fails for
    a reason that has nothing to do with the page.

    Scoped by path here rather than in a `tests/docs/conftest.py`, because a second
    top-level module named `conftest` can shadow `tests/differential/conftest.py` for any
    code that imports it by bare name.
    """
    if _DOCS_TESTS not in request.path.parents:
        return
    try:
        import ray
    except ImportError:
        return
    monkeypatch.setattr(ray, "is_initialized", lambda: False)


@pytest.fixture(autouse=True)
def _disable_event_log():
    """Turn the per-query event log off for the suite (env is import-time, so use config).

    The event log is on by default in production, but writing a JSON document per query
    to ``~/.batcher/logs`` would pollute the developer's home directory and add file I/O
    to every test. Disabling it keeps the suite fast and hermetic; a test that exercises
    the event log explicitly re-enables it against ``tmp_path``. No-op where the engine
    config can't be imported.
    """
    try:
        import dataclasses

        from batcher.config import active_config, set_config
    except Exception:
        yield
        return
    prev = active_config()
    set_config(prev.replace(observability=dataclasses.replace(prev.observability, event_log=False)))
    yield
    set_config(prev)


@pytest.fixture(autouse=True)
def _isolate_metadata_hub():
    """Reset the process-wide MetadataHub around every test for deterministic order.

    No-op (yields cleanly) in a pure-Python environment where Core can't be imported,
    so tests that don't touch the engine still run.
    """
    try:
        from batcher.core import reset_default_hub
    except Exception:
        yield
        return
    reset_default_hub()
    yield
    reset_default_hub()


@pytest.fixture(autouse=True)
def _isolate_cpu_probe():
    """Drop the windowed CPU-contention reading around every test.

    `hardware.cpu.cpu_contention` reuses its reading for `_CONTENTION_TTL_S` (50 ms), because
    every signal in it is a one-minute load average or a counter ratio and the ~30 microsecond
    `/proc` parse sits on the per-query control path. A test that stubs `os.getloadavg` or the
    cgroup readers and then asks for the level runs in well under 50 ms, so without this it is
    answered from whatever the *previous* test measured — the same hazard, and the same fix, as
    `_isolate_topology_cache` below.

    Looked up in `sys.modules` rather than imported, for the reason given there: only code that
    already imported the module can have populated the window.
    """
    yield
    cpu = sys.modules.get("batcher._internal.hardware.cpu")
    if cpu is not None:
        cpu.reset_cpu_probe()


@pytest.fixture(autouse=True)
def _isolate_ray_task_wrapping():
    """Un-wrap the Ray-remote task functions after any test that caused them to be wrapped.

    `ray_runtime._wrap_tasks` rebinds module-level names in place — `aggregate._reduce_task`
    and eighteen others become `RemoteFunction`s the moment anything brings Ray up — and the
    binding outlives the test that caused it. A later test in the same worker that calls one
    of those functions *directly* then fails with `TypeError: Remote functions cannot be
    called directly`, from a module it never touched.

    That makes the failure a function of test order, and under `pytest-xdist` test order is a
    function of the worker count: the same suite on the same binary read 0, 17 and 45 failures
    across three runs, every one of them in a file that passes on its own. Restoring the
    originals between tests removes the coupling rather than the symptom.

    Looked up in `sys.modules` rather than imported, for the reason `_isolate_topology_cache`
    gives below: only code that already imported the module can have wrapped anything.
    """
    yield
    lifecycle = sys.modules.get("batcher.dist.executors.ray_runtime.lifecycle")
    if lifecycle is not None:
        lifecycle.restore_unwrapped_tasks()


@pytest.fixture(autouse=True)
def _isolate_topology_cache():
    """Drop the windowed cluster-shape reads around every test.

    `scaling._LIVE_TTL_S` reuses `ray.nodes()` and the per-node free-CPU figures for 50 ms,
    which is what keeps a distributed query from making nineteen O(nodes) GCS round trips.
    A unit test stubs the topology and asserts on what the scheduler decides, and it runs in
    well under 50 ms — so without this the second test to stub a *different* cluster would be
    answered from the first one's snapshot. That is a test reading process state rather than
    the code under test, and it fails in whichever order happens to run second.

    Looked up in `sys.modules` rather than imported, for two reasons. Importing it would pull
    the whole package into a pure-Python test that never asked for it (half a second, once per
    session). And it cannot be needed: only code that imported the module can have populated
    the window, so clearing it after each test that did is enough to keep it out of the next.
    """
    yield
    scaling = sys.modules.get("batcher.dist.executors.ray_runtime.scaling")
    if scaling is not None:
        scaling._reset_topology_cache()


@pytest.fixture(autouse=True)
def _isolate_host_hardware(monkeypatch, tmp_path_factory):
    """Describe every test's host as unidentified and fabric-less, unless the test says otherwise.

    The site and fabric probes read the real machine: the firmware's DMI strings, and
    `/sys/class/infiniband` and `/sys/class/net`. On a laptop all three read as nothing, so a
    test that assumed "no cloud, no fabric" passed. A GitHub runner is an Azure VM with two
    active RDMA ports, so the same tests asked the AWS metadata service a question the probe
    no longer sent (the firmware said Azure), and priced a shuffled byte at the runner's
    20 Gb/s (`net` weight 8.0, not the default 2.0). They failed because of where they ran.

    Pointing the sysfs roots at a directory that does not exist is the same "absent" stand-in
    the fabric tests already use, so a test that builds its own fake sysfs, or restores the
    real DMI probe, overrides this with its own `monkeypatch` exactly as before.
    """
    from batcher._internal.hardware.fabric import ethernet, rdma
    from batcher._internal.site import provider

    absent = str(tmp_path_factory.getbasetemp() / "no-such-sysfs")
    monkeypatch.setattr(rdma, "RDMA_SYSFS_ROOT", absent)
    monkeypatch.setattr(ethernet, "ETHERNET_SYSFS_ROOT", absent)
    monkeypatch.setattr(provider, "dmi_identity", lambda: ("", "", None))

    def _forget() -> None:
        rdma.reset_fabric_probes()
        provider.reset_provider_probe()
        # Only code that already imported the cost model can have memoized a weight.
        fabric = sys.modules.get("batcher.kyber.cost.fabric")
        if fabric is not None:
            fabric.reset_fabric_weight()

    _forget()
    yield
    _forget()


#: Env var naming a directory mounted on **every** node of the Ray cluster under test.
#: Takes precedence over the conventional mounts below.
SHARED_DIR_ENV = "BATCHER_TEST_SHARED_DIR"

#: Conventional cluster-wide mounts to fall back on when the env var is unset. These are the
#: shared volumes a managed Ray cluster provides; on a laptop and in CI neither exists, so the
#: fixtures below get `tmp_path` and behave exactly as they always did.
_SHARED_DIR_CANDIDATES = ("/mnt/cluster_storage", "/mnt/shared_storage")


def _shared_base() -> Path | None:
    """A directory every worker node can read, or `None` if there is no reason to think so.

    Existence plus writability is the whole test. It is a heuristic — a path that exists on
    the driver is not *proof* the workers mount it — but the failure mode is bounded: the
    worst case is the `FileNotFoundError` these tests already produced, so a wrong guess is
    never worse than not guessing.
    """
    for candidate in (os.environ.get(SHARED_DIR_ENV), *_SHARED_DIR_CANDIDATES):
        if not candidate:
            continue
        path = Path(candidate)
        if path.is_dir() and os.access(path, os.W_OK):
            return path
    return None


def _process_owner() -> str:
    """A directory component unique to this pytest process: xdist worker, host and pid.

    Named per *test* or per *worker* alone, two pytest processes running at once — the
    normal state of a tree several sessions test in — shared one directory, and whichever
    cleared it first deleted the other's corpus mid-query. Dead processes' directories on
    this host are pruned here, since a killed run skips its teardown and a pid-named
    directory would otherwise never be reused or removed.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    host = socket.gethostname()
    owner = _safe_dirname(f"{worker}-{host}-{os.getpid()}")
    base = _shared_base()
    if base is not None:
        _prune_dead_owners(base, _safe_dirname(host))
    return owner


def _prune_dead_owners(base, host: str) -> None:
    """Remove scratch left by processes on this host that no longer exist."""
    candidates = [
        *base.glob(f"batcher-tests-session-*-{host}-*"),
        *base.glob(f"batcher-tests/*-{host}-*"),
    ]
    for path in candidates:
        pid = path.name.rsplit("-", 1)[-1]
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            shutil.rmtree(path, ignore_errors=True)
        except PermissionError:
            continue  # alive, owned by someone else


def _safe_dirname(name: str) -> str:
    """A test id turned into a directory component that is safe to *glob*.

    A parametrized test is named `test_x[flight]`, and the readers under test open their
    input through a glob — where `[...]` is a character class, not two literal brackets. A
    directory named after the raw id therefore reads back as "matched no files", which is a
    confusing way to say "your path had metacharacters in it".
    """
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120]


@pytest.fixture
def cluster_tmp_path(tmp_path, request):
    """A scratch directory every Ray worker can open — `tmp_path` when they all share one.

    A distributed test that writes its fixture to pytest's `tmp_path` is writing to
    **driver-local** disk. On a single-node Ray that is fine, because the workers are the
    same machine. On a genuine multi-node cluster it is not: the worker opens a path that
    does not exist on its node and the test dies with `FileNotFoundError` from inside a Ray
    task, which reads like an engine defect and is not one.

    The cost of that is not hypothetical. `tests/integration/test_distributed.py` had never
    been run against a multi-node cluster — CI installs no Ray, and a local single-node Ray
    is the most it had ever seen. The first real-cluster run surfaced **two genuine defects**
    (a silently zero-row `iter_batches(distributed=True)` over Flight, and five monkeypatches
    dead since `_broadcast_max_bytes` gained a parameter) underneath **21** failures of
    exactly this fixture kind, which is a good way to have real findings dismissed as noise.
    With a cluster-visible directory the same file goes from 40 failed / 56 passed to 96
    passed.

    Set `BATCHER_TEST_SHARED_DIR` to override the mount chosen.

    **Cleared on the way in as well as on the way out**, for the reason `cluster_scratch`
    states beside it: the teardown does not run when a run is killed, and killed runs are
    normal here (a hung distributed test, an OOM, a session that stopped a suite). Unlike
    `tmp_path`, whose per-run directory is unique, this one is named after the *test*, so a
    re-run inherited whatever the killed run left behind. That surfaces as a wrong answer
    rather than a missing file: `test_each_micro_batch_is_exactly_one_transaction` read
    `[2] == [1]`, having counted the previous run's transaction alongside its own.
    """
    base = _shared_base()
    if base is None:
        yield tmp_path
        return
    scratch = base / "batcher-tests" / _process_owner() / _safe_dirname(request.node.name)
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


@pytest.fixture(scope="session")
def cluster_tmp_dir(tmp_path_factory):
    """Session-scoped [`cluster_tmp_path`], for a corpus a whole module builds once.

    Same contract and same reason; separate only because `tmp_path_factory` is
    session-scoped and a function-scoped fixture cannot be consumed from one.

    The directory is named per **xdist worker**, which the sibling above gets for free by
    naming itself after the test. Under `-n N` there are N worker *processes*, each with its
    own pytest session, so a single fixed name gave all of them one directory — and the first
    one to finish ran this teardown's `rmtree` on a corpus the others were still reading. It
    surfaced as `FileNotFoundError` on someone else's parquet, from inside a distributed sort,
    which reads exactly like an engine defect and is not one. Isolated per worker, the
    teardown can only ever remove that worker's own files.

    The same collision exists between separate pytest *processes*, and in a tree several
    sessions test at once it is the common case: every non-xdist run is worker ``main``, so
    two concurrent runs shared ``batcher-tests-session-main`` and whichever finished first
    deleted the other's corpus mid-query. So the name also carries the host and the pid.
    """
    base = _shared_base()
    if base is None:
        yield tmp_path_factory.mktemp("cluster")
        return
    scratch = base / f"batcher-tests-session-{_process_owner()}"
    scratch.mkdir(parents=True, exist_ok=True)
    yield scratch
    shutil.rmtree(scratch, ignore_errors=True)


@pytest.fixture(scope="session")
def cluster_scratch(cluster_tmp_dir):
    """Make a fresh, cluster-visible directory by name -- the session-scoped `mktemp`.

    [`cluster_tmp_dir`] is one directory per xdist worker, so a module wanting several
    corpora has to name them apart, and a module that is re-run has to cope with the
    previous run's files still being there: the teardown that removes them does not run
    when a run is killed, and killed runs are normal here (a hung distributed test, an
    OOM). Writing a second corpus on top of the first gives a partitioned table with every
    partition twice, which fails as a *wrong aggregate* rather than as a missing file --
    much harder to read than the `FileNotFoundError` this whole family exists to prevent.
    So the directory handed back is always empty.

    That makes it a drop-in for the `tmp_path_factory.mktemp(name)` these fixtures used
    before, with the one difference that matters: every worker node can read it.

    Args:
        cluster_tmp_dir: The per-worker cluster-visible root to allocate under.

    Returns:
        A callable taking a directory name and returning the empty `Path` it made.
    """

    def make(name: str) -> Path:
        scratch = cluster_tmp_dir / _safe_dirname(name)
        shutil.rmtree(scratch, ignore_errors=True)
        try:
            scratch.mkdir(parents=True)
        except FileExistsError:
            # The old directory could not be emptied. On the NFS mounts these tests use, a
            # file some process still holds open -- a long-lived Ray worker, or this driver,
            # that read the previous corpus -- is renamed to `.nfsXXXX` instead of unlinked,
            # and `rmtree` cannot remove the directory around it until that handle closes.
            # Asking for the same name twice in one session (two tests sharing a `_write`
            # helper) raised here. A fresh sibling is just as empty and leaves the held files
            # alone; the session teardown, or a later run's `_prune_dead_owners`, removes both.
            scratch = Path(tempfile.mkdtemp(prefix=f"{scratch.name}-", dir=cluster_tmp_dir))
        return scratch

    return make
