"""Ray bring-up/tear-down for the distributed integration tests.

Bringing up Ray for a test has to survive a *managed* environment (some platforms,
Kubernetes) that exports a runtime-env hook pointing at a plugin module absent
from this process (e.g. ``cgroup_runtime_plugin``), which makes a bare
``ray.init`` raise ``ModuleNotFoundError`` before any test runs — and that
already has a cluster running, so ``num_cpus`` can't be pinned. `init_test_ray`
reuses the engine's neutralize-the-broken-hook fix and falls back to attaching to
the running cluster, so the distributed suite runs both on a laptop (a fresh local
cluster) and against a managed cluster (attach) instead of erroring at setup.

These live in a uniquely-named module rather than a `conftest` for the same reason
`tests/_harness.py` exists: a `conftest` is imported under the bare name ``conftest``,
so ``from conftest import init_test_ray`` binds to whichever `conftest` pytest imported
first. In a run spanning `tests/differential` and `tests/integration` that is the wrong
module, and the import fails. A uniquely-named module is unambiguous from anywhere.

**A Ray that cannot start is one infrastructure result, not a failure per test.**
`bring_up` starts Ray and, once per session, proves it can do what a distributed test needs:
run a task, run an actor, and serve a Flight shuffle partition from that actor to the
driver, each bounded by a timeout. A failure is a `RayInfrastructureError` naming its stage,
cached for the session: every later module skips at once as *unverified* instead of retrying,
`report_ray_infrastructure` prints the failure once, and `fail_session_on_ray_infrastructure`
fails the session, so a run of skips cannot read as green. A wrong answer from a Ray that came
up is still an ordinary test failure.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import pytest

from batcher.dist.executors.ray_runtime.lifecycle import _platform_env_hook_disabled

__all__ = [
    "RayInfrastructureError",
    "bring_up",
    "fail_session_on_ray_infrastructure",
    "init_test_ray",
    "local_ray_resources",
    "op_stats_all_classes",
    "ray_session_fixture",
    "report_ray_infrastructure",
    "shutdown_test_ray",
]

#: How long the preflight waits for one task, one actor call or one Flight fetch.
_CALL_TIMEOUT_S = 60.0


class RayInfrastructureError(RuntimeError):
    """Ray could not be brought to the point a distributed test needs, at a named stage."""

    def __init__(self, stage: str, cause: BaseException | str) -> None:
        self.stage = stage
        super().__init__(f"Ray infrastructure failed at {stage}: {cause}")


@dataclass
class _Session:
    failure: RayInfrastructureError | None = None
    verified: bool = False
    unverified: list[str] = field(default_factory=list)


_SESSION = _Session()


#: The managed-workspace variable that pins the resources of every Ray node started in this
#: process. The Anyscale head exports it with `"CPU": 0` so no work lands on the head.
_RESOURCE_OVERRIDE = "RAY_OVERRIDE_RESOURCES"


@contextlib.contextmanager
def local_ray_resources() -> Iterator[None]:
    """Let a test's own `ray.init(address="local", num_cpus=N)` really get its `N` CPUs.

    A managed head exports `RAY_OVERRIDE_RESOURCES={"CPU": 0, ...}`, and Ray applies it to
    *every* node started in the process, a local one included — so the local instance a test
    asked for came back advertising no CPU, and anything submitted to it pended forever. That
    is why `tests/migrate/test_executed_ray_data.py` hung for 600 s per case on a groupby of
    three rows, and why the local fan-out in `test_gpu_fanout.py` skipped. With the variable
    unset the same groupby finishes in about 6 s.

    The variable is restored on exit: a later module attaching to the session's cluster does
    not start a node, so it never read the override, but leaving the process environment as it
    was found keeps modules order-independent.
    """
    prior = os.environ.pop(_RESOURCE_OVERRIDE, None)
    try:
        yield
    finally:
        if prior is not None:
            os.environ[_RESOURCE_OVERRIDE] = prior


def init_test_ray(num_cpus: int) -> bool:
    """Start a local Ray of `num_cpus` cpus, or attach to a cluster already running.

    Returns whether this call *started* Ray (so the fixture knows whether to shut it
    down — a pre-existing / attached cluster is shared and must be left running).
    """
    import ray

    if ray.is_initialized():
        return False
    with _platform_env_hook_disabled():
        try:
            ray.init(
                num_cpus=num_cpus,
                include_dashboard=False,
                logging_level="ERROR",
                ignore_reinit_error=True,
            )
        except (ValueError, ConnectionError):
            # A cluster is already running but wants to be attached to (no local pinning).
            ray.init(address="auto", ignore_reinit_error=True)
    _require_schedulable_cpu(ray, num_cpus)
    return True


def _require_schedulable_cpu(ray, num_cpus: int) -> None:
    """Refuse a Ray that advertises no CPU, loudly, instead of letting the suite hang on it.

    **A Ray with no `CPU` resource does not fail a distributed test, it hangs it.** Every task
    the engine submits asks for `num_cpus > 0`, so on such an instance they all pend forever
    with nothing running: `ray status` shows zero usage and no pending demands, and the driver
    sits in the shuffle barrier's `ray.wait` until the suite is killed. Nothing about that
    reads as "the wrong Ray" — it reads as a deadlock in the engine, and attributing it cost
    this session hours across `test_distributed_unordered_limit`, `test_result_cache` and
    several others, all of which resume failing *fast* once this fires.

    It is reachable because `ray.init()` above resolves its own address when none is given. On
    a managed workspace that can land on an instance the platform started with `num_cpus=0`
    precisely so no work runs on the head — measured here as `cluster_resources()` carrying
    `memory`, `object_store_memory` and node labels and **no `CPU` key at all**, while the
    real 1,024-core cluster ran on a different port.

    Deliberately an error rather than a repair: a helper that silently substitutes some other
    cluster would be worse than one that says what it got. A local Ray on such a head came back
    with `CPU: None` only because the platform's `RAY_OVERRIDE_RESOURCES` pins every node
    started there to zero CPUs; a test that wants a local instance starts it under
    [`local_ray_resources`].

    The fix is an address, and it is verified rather than suggested: with `RAY_ADDRESS` set to
    the scheduling cluster, `test_distributed_unordered_limit` goes from hanging indefinitely
    to **4 passed in 5.9 s**.

    Args:
        ray: The imported `ray` module.
        num_cpus: What the caller asked for, named in the error.

    Raises:
        RuntimeError: When the attached Ray advertises no schedulable CPU.
    """
    if float(ray.cluster_resources().get("CPU", 0.0)) > 0:
        return
    raise RuntimeError(
        f"the Ray this suite attached to advertises no CPU resource (asked for {num_cpus}); "
        "every distributed task would pend forever rather than fail. Set `RAY_ADDRESS` to a "
        "cluster that schedules work — on a managed workspace the head often runs with "
        "`num_cpus=0`, so both a bare `ray.init()` and a local one land on an instance that "
        "cannot run a task. `ray status` names the instances it can see."
    )


def bring_up(num_cpus: int) -> bool:
    """Start (or attach to) Ray, and once per session prove it can run distributed work.

    Returns:
        Whether this call started Ray, as `init_test_ray` reports it.

    Raises:
        RayInfrastructureError: Naming the stage that failed: ``init``, ``task``, ``actor`` or
            ``flight``. The first failure is kept, and every later call raises it at once.
    """
    if _SESSION.failure is not None:
        raise _SESSION.failure
    try:
        started = _stage("init", lambda: init_test_ray(num_cpus))
        if not _SESSION.verified:
            _preflight()
            _SESSION.verified = True
    except RayInfrastructureError as exc:
        _SESSION.failure = exc
        with contextlib.suppress(Exception):  # tear a half-started Ray down once
            import ray

            ray.shutdown()
        raise
    return started


def _stage(stage: str, step: Callable[[], object]) -> object:
    try:
        return step()
    except Exception as exc:
        raise RayInfrastructureError(stage, f"{type(exc).__name__}: {exc}") from exc


def _preflight() -> None:
    """One task, one actor, and one Flight partition served by that actor to the driver."""
    import pyarrow as pa
    import ray

    from batcher.carbonite.transfer import FlightShuffleServer, ShuffleTicket, fetch

    ticket = ShuffleTicket(1, 0, 0, 0)

    @ray.remote
    def one() -> int:
        return 1

    @ray.remote
    class Probe:
        def ping(self) -> int:
            return 1

        def serve(self) -> str:
            # The address a worker advertises by default (`dist/flight_worker.py`). With
            # none the server stays on loopback, which the driver cannot dial once the
            # actor lands on another node: a refused connection on every multi-node cluster.
            host = os.environ.get("BATCHER_ADVERTISE_HOST") or ray.util.get_node_ip_address()
            self.server = FlightShuffleServer(advertise_host=host)
            self.server.publish(ticket, [pa.record_batch({"k": [1, 2, 3]})])
            return self.server.addr

    _stage("task", lambda: ray.get(one.remote(), timeout=_CALL_TIMEOUT_S))
    # The probe holds Batcher objects, so a worker must be able to import Batcher, which it
    # gets the way the engine's own actors do when another `ray.init` ran first: shipped per
    # actor (`worker_runtime_env`). Without it the probe failed to unpickle on any worker
    # whose image lacks Batcher, and every distributed module skipped as unverified.
    env = _worker_env()
    probe = _stage("actor", lambda: (Probe.options(runtime_env=env) if env else Probe).remote())
    _stage("actor", lambda: ray.get(probe.ping.remote(), timeout=_CALL_TIMEOUT_S))
    addr = _stage("flight", lambda: ray.get(probe.serve.remote(), timeout=_CALL_TIMEOUT_S))
    rows = _stage("flight", lambda: sum(b.num_rows for b in fetch(addr, ticket)))
    if rows != 3:
        raise RayInfrastructureError("flight", f"fetched {rows} rows of the 3 served")
    ray.kill(probe)


def _worker_env() -> dict | None:
    """The per-actor runtime env that ships Batcher to workers, or None when not needed."""
    try:
        from batcher.dist.executors.ray_runtime.scheduling import worker_runtime_env

        return worker_runtime_env()
    except Exception:  # a stand-in Ray has none; the probe then reports what it can
        return None


def report_ray_infrastructure(terminalreporter) -> None:
    """Print the session's Ray infrastructure failure once, with what it left unverified."""
    if _SESSION.failure is None:
        return
    terminalreporter.write_sep("!", str(_SESSION.failure))
    modules = ", ".join(_SESSION.unverified)
    terminalreporter.write_line(f"{len(_SESSION.unverified)} module(s) unverified: {modules}")


def fail_session_on_ray_infrastructure(session: pytest.Session) -> None:
    """Fail a session whose Ray never came up, however many of its tests were skipped."""
    if _SESSION.failure is not None and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def shutdown_test_ray(started: bool) -> None:
    """Shut Ray down only if `init_test_ray` started it (never tear down a shared one)."""
    if started:
        import ray

        ray.shutdown()


def ray_session_fixture(num_cpus: int) -> Callable[[], Iterator[None]]:
    """Return a module-scoped, autouse fixture holding Ray up for the whole test module.

    Bind it to the name `_ray_session` at module level so pytest collects it:
    ``_ray_session = ray_session_fixture(4)``. The fixture starts (or attaches to) Ray
    with `init_test_ray(num_cpus)` before the module's first test and calls
    `shutdown_test_ray` after its last one.
    """

    @pytest.fixture(scope="module", autouse=True)
    def _ray_session(request: pytest.FixtureRequest) -> Iterator[None]:
        try:
            started = bring_up(num_cpus)
        except RayInfrastructureError as exc:
            _SESSION.unverified.append(request.module.__name__)
            pytest.skip(f"unverified: {exc}")
        yield
        shutdown_test_ray(started)

    return _ray_session


def op_stats_all_classes() -> dict[str, list[dict]]:
    """Every machine class's operator feedback in the process hub, merged by `kind`.

    A worker stamps its own fingerprint on every row it ships, and `op_stats_by_kind` reads
    one class -- this process's, or the class a `planning_for` scope names. A test asserting
    that a distributed measurement *arrived* has to read them all. Reading any single class
    fails on an ordinary cluster in two ways, both observed on the Anyscale fleet this was
    written on: the driver is a different instance type from its workers, so its own class
    holds no worker row; and one node group mixes CPU models, so a two-reducer shuffle join
    filed 18 of its 32 build rows under one worker class and 14 under another. The per-class
    view is the hub's own (`MetadataHub._by_fp`). There is no public accessor, deliberately:
    every *planning* reader must name the class it plans for.

    Returns:
        `{kind: rows}` across every class, each list a fresh copy.
    """
    from batcher.core import default_hub

    hub = default_hub()
    views = hub._by_fp if hub._by_fp is not None else hub._load_views()[0]
    merged: dict[str, list[dict]] = {}
    for kinds in views.values():
        for kind, rows in kinds.items():
            merged.setdefault(kind, []).extend(rows)
    return merged
