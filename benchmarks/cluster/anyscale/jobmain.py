"""Head-node entrypoint for an Anyscale benchmark job: get the engine, run the plan, report.

Submitted by ``submit.py`` next to this file, which uploads the working tree and passes the
benchmark command lines in ``BT_PLAN`` (one ``benchmarks/run.py`` argument string per line).
This script then:

1. Obtains the Linux engine. The release ``.so`` is keyed by a hash of every input to the Rust
   build (``crates/``, ``third_party/``, ``Cargo.toml``, ``Cargo.lock``,
   ``rust-toolchain.toml``, ``.cargo/config.toml``) and cached in the cloud's artifact storage,
   so a job whose Rust is unchanged downloads a ~150 MB file instead of spending minutes
   compiling. A miss builds it with a fresh ``rustup`` and uploads it for the next job.
2. Installs the competitor engines and Batcher's pure-Python dependencies, and puts the
   working tree's ``python/`` first on ``PYTHONPATH``. Batcher ships that package directory,
   ``.so`` included, to Ray workers on its own (``worker_runtime_env``); what the workers need
   beyond the image, ``submit.py`` installs on every node (``NODE_REQUIREMENTS``).
3. Runs each plan line, a ``bench`` line with ``--json-out`` and only once the head's load has
   settled, streaming its output to the job log, and prints each JSON record between
   ``BT-JSON-BEGIN``/``BT-JSON-END`` markers. Results are read back with
   ``anyscale job logs``; a copy goes to ``$ANYSCALE_ARTIFACT_STORAGE/batcher-bench/``.

It deliberately does not ``pip install -e .``: that runs maturin, which recompiles the engine
on every job even when the cached build is identical.
"""

from __future__ import annotations

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LOCAL = Path("/mnt/local_storage") if Path("/mnt/local_storage").is_dir() else Path("/tmp")
NATIVE = ROOT / "python" / "batcher" / "_native.abi3.so"
PIP_DEPS = [
    # The SQL translator walks sqlglot's AST, which changes shape between minor releases, so
    # this is uv.lock's version (pyproject bounds it to >=30.30,<31; 30.40 breaks
    # `cardinality()`). Move it together with the lock.
    "sqlglot==30.39.0",
    "psutil>=5.9",
    "typing_extensions>=4.7",
    "duckdb>=1.0",
    "polars>=1.0",
    "daft>=0.3",
    "pytest>=8",
    "pytest-timeout>=2",
    "hypothesis>=6",
]


# `stage <src-uri> <local-dir>`: copy a dataset to local NVMe before timing, so a scan-mode
# benchmark measures the engines rather than S3. pyarrow is in every Ray image; awscli is not.
_STAGE = """
import sys, time, pyarrow.fs as fs
src, dst = sys.argv[1], sys.argv[2]
t0 = time.time()
fs.copy_files(src, dst, use_threads=True, chunk_size=64 << 20)
print(f"staged {src} -> {dst} in {time.time() - t0:.0f}s", flush=True)
"""

# Run before every `bench` step: wait (at most 15 minutes) for the head's load to fall below
# the harness's own threshold, with a margin, because the harness refuses to time on a box
# whose 1-minute load is still raised by the previous step (a build, a test run, a stage).
_QUIET = """
import time
from envinfo import QUIET_LOAD_PER_CORE, load_per_core
t0 = time.time()
while (load := load_per_core() or 0.0) > 0.75 * QUIET_LOAD_PER_CORE and time.time() - t0 < 900:
    time.sleep(15)
print(f"load {load:.2f} per core after waiting {time.time() - t0:.0f}s", flush=True)
"""


def log(msg: str) -> None:
    """Print one timestamped line, flushed, so the job log interleaves correctly."""
    print(f"[jobmain {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str] | str, **kw: object) -> None:
    """Run a command, echoing it, and raise on a non-zero exit."""
    log(f"$ {cmd if isinstance(cmd, str) else shlex.join(cmd)}")
    subprocess.run(cmd, check=True, shell=isinstance(cmd, str), **kw)  # type: ignore[call-overload]


def engine_key() -> str:
    """A hash of every file the Rust build reads, so the cache key moves only with the engine."""
    h = hashlib.sha256()
    files = [ROOT / "Cargo.toml", ROOT / "Cargo.lock", ROOT / "rust-toolchain.toml"]
    # The build's rustflags (the ISA floor) live here, so a change to them is a new engine.
    files += [p for p in [ROOT / ".cargo" / "config.toml"] if p.is_file()]
    # `third_party/` too: the vendored, patched crates there are compiled into the engine, and
    # a key blind to them would hand a job the engine built before a patch changed.
    files += sorted(
        p
        for top in ("crates", "third_party")
        for p in (ROOT / top).rglob("*")
        if p.is_file() and "target" not in p.parts
    )
    for p in files:
        h.update(str(p.relative_to(ROOT)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:20]


def artifact_fs():
    """The artifact-storage filesystem and base path, or ``(None, None)`` off Anyscale."""
    uri = os.environ.get("ANYSCALE_ARTIFACT_STORAGE")
    if not uri:
        return None, None
    import pyarrow.fs as pafs

    fs, base = pafs.FileSystem.from_uri(uri)
    return fs, base.rstrip("/")


def fetch_engine(key: str) -> bool:
    """Download a cached engine build for `key` into the package; True on a hit."""
    fs, base = artifact_fs()
    if fs is None:
        return False
    import pyarrow.fs as pafs

    src = f"{base}/batcher-engine/{key}/_native.abi3.so"
    if fs.get_file_info(src).type != pafs.FileType.File:
        return False
    with fs.open_input_stream(src) as fin, NATIVE.open("wb") as fout:
        shutil.copyfileobj(fin, fout, 16 << 20)
    log(f"engine cache hit {key} ({NATIVE.stat().st_size >> 20} MiB)")
    return True


def upload(local: Path, rel: str) -> None:
    """Copy a local file to ``$ANYSCALE_ARTIFACT_STORAGE/<rel>``, best effort."""
    fs, base = artifact_fs()
    if fs is None:
        return
    try:
        dst = f"{base}/{rel}"
        fs.create_dir(dst.rsplit("/", 1)[0], recursive=True)
        with local.open("rb") as fin, fs.open_output_stream(dst) as fout:
            shutil.copyfileobj(fin, fout, 16 << 20)
    except Exception as exc:  # an upload failure must not cost the run its results
        log(f"upload of {local} failed: {exc!r}")


def ensure_build_tools() -> None:
    """Install a C toolchain and cmake when missing; aws-lc-sys and zstd-sys need both."""
    if shutil.which("cc") and shutil.which("cmake"):
        return
    run("sudo apt-get update -qq && sudo apt-get install -y -qq build-essential cmake >/dev/null")


def build_engine(key: str) -> None:
    """Compile the release engine with a fresh rustup and cache it under `key`."""
    ensure_build_tools()
    env = dict(os.environ)
    env["CARGO_HOME"] = str(LOCAL / "cargo")
    env["RUSTUP_HOME"] = str(LOCAL / "rustup")
    env["CARGO_TARGET_DIR"] = str(LOCAL / "target")
    env["PATH"] = f"{env['CARGO_HOME']}/bin:{env['PATH']}"
    if not Path(env["CARGO_HOME"], "bin", "cargo").exists():
        run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs"
            " | sh -s -- -y --no-modify-path --profile minimal",
            env=env,
        )
    t0 = time.time()
    run(
        ["cargo", "build", "--release", "-p", "bc-py", "--features", "pyo3/extension-module"],
        cwd=ROOT,
        env=env,
    )
    shutil.copyfile(LOCAL / "target" / "release" / "lib_native.so", NATIVE)
    log(f"engine built in {time.time() - t0:.0f}s")
    upload(NATIVE, f"batcher-engine/{key}/_native.abi3.so")


def install_python_deps() -> None:
    """Install the competitor engines and Batcher's pure-Python dependencies."""
    extra = [d for d in os.environ.get("BT_EXTRA_PIP", "").split() if d]
    run([sys.executable, "-m", "pip", "install", "-q", *PIP_DEPS, *extra])


def make_repository() -> None:
    """Commit the uploaded copy, for the tests that create worktrees of the checkout they run in."""
    git = ["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost"]
    run(["git", "init", "-q", "-b", "main"])
    run(["git", "add", "-A"])
    run([*git, "commit", "-q", "-m", "the submitted tree"])


def run_plan(run_name: str) -> int:
    """Run every plan line; return the number of lines that exited non-zero."""
    lines = [ln.strip() for ln in os.environ.get("BT_PLAN", "").splitlines() if ln.strip()]
    outdir = LOCAL / "bt-results" / run_name
    outdir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'python'}:{ROOT / 'benchmarks'}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    failures = 0
    for i, line in enumerate(lines):
        kind, _, rest = line.partition(" ")
        json_path = outdir / f"step{i:02d}.json"
        log_path = outdir / f"step{i:02d}.log"
        if kind == "bench":
            subprocess.run([sys.executable, "-c", _QUIET], cwd=ROOT, env=env, check=False)
            cmd = [
                sys.executable,
                "benchmarks/run.py",
                *shlex.split(rest),
                "--json-out",
                str(json_path),
            ]
        elif kind == "pytest":
            cmd = [sys.executable, "-m", "pytest", *shlex.split(rest)]
        elif kind == "sh":
            cmd = ["bash", "-c", rest]
        elif kind == "stage":
            src, dst = shlex.split(rest)
            cmd = [sys.executable, "-c", _STAGE, src, dst]
        else:
            cmd = shlex.split(line)
        log(f"=== step {i}: {shlex.join(cmd)}")
        t0 = time.time()
        with log_path.open("w") as lf:
            # `errors="replace"`: a step that prints a byte sequence cut mid-character (a
            # `cut -c` over a box-drawn plan, say) must not take the job runner down with a
            # `UnicodeDecodeError` before the remaining steps run.
            proc = subprocess.Popen(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            assert proc.stdout is not None
            for out in proc.stdout:
                sys.stdout.write(out)
                lf.write(out)
            code = proc.wait()
        log(f"=== step {i} exit {code} in {time.time() - t0:.0f}s")
        failures += code != 0
        upload(log_path, f"batcher-bench/{run_name}/{log_path.name}")
        if json_path.exists():
            upload(json_path, f"batcher-bench/{run_name}/{json_path.name}")
            print(f"BT-JSON-BEGIN step{i:02d}", flush=True)
            print(json_path.read_text(), flush=True)
            print(f"BT-JSON-END step{i:02d}", flush=True)
    return failures


def main() -> int:
    run_name = os.environ.get("BT_RUN", "adhoc")
    log(f"run {run_name} on {os.uname().nodename}, {os.cpu_count()} cpus, root {ROOT}")
    key = engine_key()
    if not fetch_engine(key):
        build_engine(key)
    install_python_deps()
    if os.environ.get("BT_GIT"):
        make_repository()
    failures = run_plan(run_name)
    log(f"done: {failures} failing step(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
