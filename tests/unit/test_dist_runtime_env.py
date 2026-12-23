"""Unit tests for the distributed Ray-init kwargs + self-ship runtime_env.

These cover the control-plane decision of *how* batcher attaches to Ray and ships
its data plane to workers — pure kwargs construction, no Ray process required. The
flight-worker actors import `batcher` + its native extension to run; on a cluster
whose image doesn't already carry batcher (a source/editable install) that import
fails unless the package is uploaded via `runtime_env={"py_modules": [...]}`.
"""

from __future__ import annotations

import dataclasses
import os
from fnmatch import fnmatch

import pytest

from batcher.config import active_config, set_config
from batcher.dist.executors.ray_runtime import lifecycle

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _outside_a_ray_job(monkeypatch):
    """Pin the driver outside a Ray job unless a test says otherwise.

    Inside a job (`ray job submit`, an Anyscale job) Ray hands the driver the job's config in
    `RAY_JOB_CONFIG_JSON_ENV_VAR`, and the self-shipped env yields every field the job sets.
    Run under such a job, these assertions would read the job's fields instead of Batcher's
    defaults. The test of that path sets the variable itself.
    """
    monkeypatch.delenv("RAY_JOB_CONFIG_JSON_ENV_VAR", raising=False)


@pytest.fixture
def restore_config():
    saved = active_config()
    yield
    set_config(saved)


def _with_distributed(**overrides):
    cfg = active_config()
    set_config(cfg.replace(distributed=dataclasses.replace(cfg.distributed, **overrides)))


# Managed-cluster / address signals that route `_ray_init_kwargs` to attach vs local.
_CLUSTER_SIGNAL_VARS = ("RAY_ADDRESS", "ANYSCALE_SESSION_ID", "ANYSCALE_CLUSTER_ID")


@pytest.fixture
def _no_cluster_signal(monkeypatch):
    """A plain host with no address/managed-cluster signal — the genuine local path."""
    for var in _CLUSTER_SIGNAL_VARS:
        monkeypatch.delenv(var, raising=False)
    return monkeypatch


_EXCLUDES = list(lifecycle._BUILD_ARTIFACT_EXCLUDES)

#: One representative path per exclude pattern, so every pattern has to say what it is
#: there to keep out of the upload. Keyed by the pattern; the keys are held against the
#: production tuple below, which is what makes a newly added pattern fail here rather
#: than ship unexercised.
_REGENERABLE_PATH = {
    "**/target/debug/**": "repo/target/debug/libbc_expr.rlib",
    "**/target/release/**": "repo/target/release/lib_native.so",
    "**/docs/_build/**": "repo/docs/_build/html/index.html",
    "**/.git/**": "repo/.git/objects/ab/cdef0123456789",
    "**/__pycache__/**": "repo/python/batcher/__pycache__/api.cpython-312.pyc",
    "**/.pytest_cache/**": "repo/.pytest_cache/v/cache/nodeids",
    "**/node_modules/**": "repo/docs/ui/node_modules/react/index.js",
    "**/.venv/**": "repo/.venv/lib/python3.12/site-packages/numpy/__init__.py",
}

#: Paths the upload exists to ship. No exclude may match one of these -- an over-broad
#: pattern here does not fail `ray.init`, it produces a `ModuleNotFoundError` on a worker
#: for a package the driver plainly has, which is the harder failure to read.
_SHIPPED_PATHS = (
    "repo/python/batcher/api/dataset/frame.py",
    "repo/python/batcher/_native.abi3.so",
    "repo/python/batcher/dist/executors/ray_runtime/lifecycle.py",
    "repo/crates/bc-expr/src/lib.rs",
)


def test_every_build_artifact_exclude_names_what_it_excludes():
    """A pattern added to the production tuple must be classified, or this fails."""
    assert sorted(_REGENERABLE_PATH) == sorted(lifecycle._BUILD_ARTIFACT_EXCLUDES)


@pytest.mark.parametrize("pattern", lifecycle._BUILD_ARTIFACT_EXCLUDES)
def test_each_exclude_matches_the_build_output_it_names(pattern):
    """The positive control: the pattern actually excludes the thing it was added for.

    A pattern that matches nothing costs nothing to write and silently restores the
    512 MiB `ray.init` failure it was added to prevent.
    """
    assert fnmatch(_REGENERABLE_PATH[pattern], pattern)


@pytest.mark.parametrize("pattern", lifecycle._BUILD_ARTIFACT_EXCLUDES)
@pytest.mark.parametrize("shipped", _SHIPPED_PATHS)
def test_no_exclude_matches_a_path_the_upload_must_carry(pattern, shipped):
    """The negative control, and the one with teeth: source is never excluded."""
    assert not fnmatch(shipped, pattern)


def test_self_ship_uploads_a_source_install(monkeypatch):
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    env = lifecycle._self_ship_runtime_env()
    # Ships the driver's package and pins pip off — workers use their base env for other
    # deps, and a managed hook can't inject an unresolvable per-job pip (e.g. batcher-engine).
    assert env == {
        "py_modules": ["/repo/python/batcher"],
        "pip": None,
        "excludes": _EXCLUDES,
    }


def test_self_ship_uploads_a_site_packages_install_too(monkeypatch):
    # A pip/site-packages install is shipped too: a driver that pip-installed batcher and
    # attached to an arbitrary cluster cannot assume that cluster's image carries a compatible
    # batcher, so shipping guarantees driver==worker code (the old skip-for-site-packages
    # heuristic produced a silent ModuleNotFoundError on the local-install → remote-cluster case).
    monkeypatch.setattr(
        lifecycle,
        "package_dir",
        lambda: "/opt/conda/lib/python3.12/site-packages/batcher",
    )
    assert lifecycle._self_ship_runtime_env() == {
        "py_modules": ["/opt/conda/lib/python3.12/site-packages/batcher"],
        "pip": None,
        "excludes": _EXCLUDES,
    }


def test_self_ship_skipped_only_when_cluster_image_is_trusted(monkeypatch, restore_config):
    # The one opt-out: a production image that bakes a matching batcher into every node. No
    # upload, but pip is still pinned off so a managed hook can't inject a broken per-job pip
    # — and build output is still excluded from the working_dir the platform injects.
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _with_distributed(trust_cluster_image=True)
    assert lifecycle._self_ship_runtime_env() == {"pip": None, "excludes": _EXCLUDES}


def test_self_ship_excludes_build_output_from_the_injected_working_dir(monkeypatch):
    """Batcher sets no `working_dir` — but a managed workspace injects one (the whole
    project dir), and Ray zips it on every `ray.init` under a hard 512 MiB cap. A project
    built in place carries its build output there: a `cargo` `target/` runs to gigabytes
    and fails `ray.init` outright ("Package size exceeds the maximum size of 512.00MiB")
    before any work starts — from a distributed query, for a reason unrelated to it.
    """
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    excludes = lifecycle._self_ship_runtime_env()["excludes"]
    # Every pattern the production tuple carries reaches the env, in order. What each of
    # them *means* is pinned by the classified pair of tests above.
    assert excludes == list(lifecycle._BUILD_ARTIFACT_EXCLUDES)
    assert excludes, "an empty excludes list would pass every containment check"


def test_init_kwargs_attach_auto_ships_when_runtime_env_unset(monkeypatch, restore_config):
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _with_distributed(ray_address="auto", runtime_env=None)
    kwargs = lifecycle._ray_init_kwargs(workers=4)
    assert kwargs["address"] == "auto"
    assert "num_cpus" not in kwargs  # never pin CPUs against a real cluster
    assert kwargs["runtime_env"] == {
        "py_modules": ["/repo/python/batcher"],
        "pip": None,
        "excludes": _EXCLUDES,
    }


def test_explicit_runtime_env_wins_over_auto_ship(monkeypatch, restore_config):
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    explicit = {"pip": ["numpy"]}
    _with_distributed(ray_address="auto", runtime_env=explicit)
    assert lifecycle._ray_init_kwargs(workers=4)["runtime_env"] == explicit


def test_local_cluster_does_not_auto_ship(_no_cluster_signal, restore_config):
    _no_cluster_signal.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _with_distributed(ray_address=None, runtime_env=None)
    kwargs = lifecycle._ray_init_kwargs(workers=3)
    # Spinning a local in-process cluster: cap CPUs, ship nothing (workers are local).
    assert kwargs["num_cpus"] == 3
    assert "runtime_env" not in kwargs


def test_managed_cluster_attaches_without_ray_address(_no_cluster_signal, restore_config):
    # A managed workspace (Anyscale) that exports no RAY_ADDRESS must still ATTACH to the
    # running cluster — a bare local start would strand a distributed job on one node.
    _no_cluster_signal.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _no_cluster_signal.setenv("ANYSCALE_SESSION_ID", "ses_abc")
    _with_distributed(ray_address=None, runtime_env=None)
    kwargs = lifecycle._ray_init_kwargs(workers=3)
    assert kwargs["address"] == "auto"
    assert "num_cpus" not in kwargs  # never pin CPUs against a real cluster
    assert kwargs["runtime_env"] == {
        "py_modules": ["/repo/python/batcher"],
        "pip": None,
        "excludes": _EXCLUDES,
    }


def test_ray_address_env_value_is_the_address_not_just_a_signal(_no_cluster_signal, monkeypatch):
    """`RAY_ADDRESS` names *which* cluster to attach to. Collapsing it to `"auto"` discards
    the only disambiguation Ray has when a host runs more than one instance (a managed
    cluster plus a stray local Ray from a colocated test run), and `ray.init(address="auto")`
    then dies with "Found multiple active Ray instances ... set the RAY_ADDRESS environment
    variable" — the very thing the user had already set.
    """
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    monkeypatch.setenv("RAY_ADDRESS", "10.0.3.113:6379")
    _with_distributed(ray_address=None, runtime_env=None)
    assert lifecycle._ray_init_kwargs(workers=4)["address"] == "10.0.3.113:6379"


def test_managed_cluster_without_ray_address_still_uses_auto(_no_cluster_signal, restore_config):
    _no_cluster_signal.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _no_cluster_signal.setenv("ANYSCALE_SESSION_ID", "ses_abc")
    _with_distributed(ray_address=None, runtime_env=None)
    assert lifecycle._ray_init_kwargs(workers=4)["address"] == "auto"


def test_platform_env_hook_is_disabled_across_our_ray_init(monkeypatch):
    """Ray applies `RAY_RUNTIME_ENV_HOOK` to the runtime_env *after* we build it, so a
    managed platform's hook rewrites the env `_self_ship_runtime_env` just constructed: it
    substitutes the workspace's tracked pip list for our `pip: None` (Ray's `RuntimeEnv`
    drops falsey values, so the hook sees no `pip` key) and zips the project dir as a
    `working_dir` before our `excludes` are ever applied. Both are fatal — an unresolvable
    requirement makes every worker's runtime-env build fail, and a `cargo target/` blows
    Ray's package cap. Neutralize the hook for the duration of our own `ray.init`.
    """
    monkeypatch.setenv("RAY_RUNTIME_ENV_HOOK", "platform_plugin._hook")
    with lifecycle._platform_env_hook_disabled():
        assert "RAY_RUNTIME_ENV_HOOK" not in os.environ
    # Scoped, not global: any other Ray user in the process still gets the platform's hook.
    assert os.environ["RAY_RUNTIME_ENV_HOOK"] == "platform_plugin._hook"


def test_platform_env_hook_restored_even_when_ray_init_raises(monkeypatch):
    monkeypatch.setenv("RAY_RUNTIME_ENV_HOOK", "platform_plugin._hook")
    with pytest.raises(RuntimeError), lifecycle._platform_env_hook_disabled():
        raise RuntimeError("ray.init blew up")
    assert os.environ["RAY_RUNTIME_ENV_HOOK"] == "platform_plugin._hook"


def test_platform_env_hook_absent_is_a_no_op(monkeypatch):
    monkeypatch.delenv("RAY_RUNTIME_ENV_HOOK", raising=False)
    with lifecycle._platform_env_hook_disabled():
        assert "RAY_RUNTIME_ENV_HOOK" not in os.environ
    assert "RAY_RUNTIME_ENV_HOOK" not in os.environ


def test_force_local_overrides_managed_detection(_no_cluster_signal, restore_config):
    # The reachability fallback: even on a managed workspace, `force_local` starts a local
    # single-node Ray (used when `address="auto"` found no reachable cluster).
    _no_cluster_signal.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    _no_cluster_signal.setenv("ANYSCALE_SESSION_ID", "ses_abc")
    _with_distributed(ray_address="auto", runtime_env=None)
    kwargs = lifecycle._ray_init_kwargs(workers=5, force_local=True)
    assert "address" not in kwargs
    assert kwargs["num_cpus"] == 5


# --- The self-shipped package is cached per Ray SESSION, not per process ---------


def _reset_rt_cache(scheduling):
    scheduling._WORKER_RT_ENV = None
    scheduling._WORKER_RT_ENV_SESSION = None


def test_worker_runtime_env_reuploads_after_a_ray_session_change(monkeypatch, restore_config):
    """A reconnect must re-upload: a `gcs://` URI is only valid in the GCS that stored it.

    The cache used to be keyed by nothing, on the reasoning that the driver's batcher
    package is fixed per run. The package is, but the *cluster it was uploaded to* is not.
    A driver that outlives one Ray session — a cluster restart, a `ray.shutdown()` and
    reconnect — would then hand every task a package URI the new cluster cannot resolve,
    and every remote fails in runtime_env setup rather than in anything the user wrote.
    """
    from batcher.dist.executors.ray_runtime import scheduling

    _with_distributed(trust_cluster_image=False)
    monkeypatch.setattr(scheduling, "_JOB_SHIPS_BATCHER", False)
    _reset_rt_cache(scheduling)

    uploads: list[str] = []

    def _fake_upload(rt, include_gitignore=False):
        uploads.append(rt["py_modules"][0])
        return {"py_modules": [f"gcs://_ray_pkg_{len(uploads)}.zip"]}

    monkeypatch.setattr(
        "ray._private.runtime_env.py_modules.upload_py_modules_if_needed", _fake_upload
    )

    session = {"id": "job-1"}
    monkeypatch.setattr(scheduling, "ray_session_key", lambda: session["id"])

    first = scheduling.worker_runtime_env()
    assert first == {"py_modules": ["gcs://_ray_pkg_1.zip"]}
    # Same session: cached, no second upload.
    assert scheduling.worker_runtime_env() is first
    assert len(uploads) == 1

    # A new Ray session invalidates the URI, so the package is uploaded again.
    session["id"] = "job-2"
    second = scheduling.worker_runtime_env()
    assert second == {"py_modules": ["gcs://_ray_pkg_2.zip"]}
    assert len(uploads) == 2

    _reset_rt_cache(scheduling)


def test_worker_runtime_env_is_none_when_the_job_already_ships_batcher(monkeypatch):
    """The common case — batcher initialized Ray — attaches no per-remote runtime_env."""
    from batcher.dist.executors.ray_runtime import scheduling

    monkeypatch.setattr(scheduling, "_JOB_SHIPS_BATCHER", True)
    monkeypatch.setattr(scheduling, "_JOB_SHIPS_SESSION", scheduling.ray_session_key())
    assert scheduling.worker_runtime_env() is None


def test_a_ray_started_elsewhere_ships_batcher_before_batcher_adopts_it(
    monkeypatch, restore_config
):
    """The answer is about one Ray session, and a session nothing recorded was not Batcher's.

    `_ensure_ray` records whether the job ships Batcher, but the hardware probe and a test's
    preflight submit remotes before it runs. They read the process default, True, sent no
    package, so on a Ray someone else had started a worker could not import Batcher. On dist8
    (`prodjob_xh7nk6crqmk3xubfepee93xj4y`) the preflight's probe actor failed that way and every
    distributed module skipped as unverified.
    """
    from batcher.dist.executors.ray_runtime import scheduling

    _with_distributed(trust_cluster_image=False)
    monkeypatch.setattr(scheduling, "_JOB_SHIPS_BATCHER", True)  # the process default
    monkeypatch.setattr(scheduling, "_JOB_SHIPS_SESSION", None)
    monkeypatch.setattr(scheduling, "ray_session_key", lambda: "02000000@node-a")
    monkeypatch.setattr(
        "ray._private.runtime_env.py_modules.upload_py_modules_if_needed",
        lambda rt, include_gitignore=False: {"py_modules": ["gcs://_ray_pkg_1.zip"]},
    )
    _reset_rt_cache(scheduling)
    try:
        assert scheduling.worker_runtime_env() == {"py_modules": ["gcs://_ray_pkg_1.zip"]}
        # The control: once Batcher records that it started this session, nothing is shipped.
        scheduling.set_job_ships_batcher(True)
        assert scheduling.worker_runtime_env() is None
    finally:
        _reset_rt_cache(scheduling)


def test_ray_session_key_is_none_when_ray_is_down_or_the_api_drifts(monkeypatch):
    """An unknown session must degrade to `None`, never propagate out of scheduling.

    The key is only used to scope caches, so losing it costs a redundant upload — while
    letting the exception escape would break scheduling on a Ray version whose
    runtime-context API moved.
    """
    import ray

    from batcher.dist.executors.ray_runtime import scheduling

    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    assert scheduling.ray_session_key() is None

    def _boom():
        raise AttributeError("get_runtime_context moved")

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "get_runtime_context", _boom)
    assert scheduling.ray_session_key() is None


def test_ray_session_key_differs_across_clusters_that_reuse_a_job_id(monkeypatch):
    """Job ids restart at `01000000` on every cluster, so they cannot key a session alone.

    Two sessions that share a job id but not a node — a reconnect to a restarted or a
    different cluster — must produce different keys, or the upload cache serves the first
    cluster's `gcs://` URI to the second and every task fails runtime-env setup.
    """
    import ray

    from batcher.dist.executors.ray_runtime import scheduling

    node = {"id": "node-a"}

    class _Ctx:
        @staticmethod
        def get_job_id():
            return "01000000"

        @staticmethod
        def get_node_id():
            return node["id"]

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: _Ctx())
    first = scheduling.ray_session_key()
    assert first == scheduling.ray_session_key()  # stable within one session
    node["id"] = "node-b"
    assert scheduling.ray_session_key() != first


def test_self_ship_yields_the_fields_an_enclosing_ray_job_already_sets(monkeypatch):
    """Inside a Ray job that declared `pip`, the self-shipped `pip: None` made `ray.init` fail.

    Ray refuses to merge a job's `runtime_env` with a driver's when both set a field, so the
    self-shipped env must leave the job's own fields alone and still ship the package.
    """
    import json

    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    job = {"runtime_env": {"working_dir": "s3://pkg.zip", "pip": {"packages": ["duckdb"]}}}
    monkeypatch.setenv("RAY_JOB_CONFIG_JSON_ENV_VAR", json.dumps(job))
    env = lifecycle._self_ship_runtime_env()
    assert "pip" not in env, "the job's pip must win; setting it too makes ray.init refuse"
    assert env["py_modules"] == ["/repo/python/batcher"], "the package is still shipped"
    assert env["excludes"] == _EXCLUDES


def test_self_ship_is_unchanged_outside_a_ray_job(monkeypatch):
    monkeypatch.setattr(lifecycle, "package_dir", lambda: "/repo/python/batcher")
    monkeypatch.delenv("RAY_JOB_CONFIG_JSON_ENV_VAR", raising=False)
    assert lifecycle._self_ship_runtime_env()["pip"] is None
