"""Submit a benchmark plan to a dedicated Anyscale job, from a laptop or a workspace.

Stages the working tree (tracked files plus untracked, non-ignored ones, so uncommitted
changes are what runs), writes a job config for one of the named cluster shapes, and calls
``anyscale job submit``. The plan is one line per step, run in order by ``jobmain.py``:

    sh aws s3 sync --quiet s3://ray-benchmark-data/tpch/parquet/sf100 /mnt/local_storage/tpch/sf100
    bench --benchmark tpch --scale 100 --scan --engines batcher,duckdb,polars
    pytest tests/integration/test_distributed.py -q

Usage:
    python benchmarks/cluster/anyscale/submit.py --name tpch-sf100 --shape single64 \\
        --step "bench --benchmark tpch --scale 100 --scan --engines batcher,duckdb"

Read results back with ``anyscale job logs --id <id>`` (``fetch.py`` extracts the JSON).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))

from envinfo import short_source, source_identity  # noqa: E402

CLOUD = "anyscale_v2_default_cloud"
CPU_IMAGE = "anyscale/ray:2.58.0-py311"
GPU_IMAGE = "anyscale/ray:2.58.0-py311-cu128"

# Head-only shapes run the benchmark on the head node; cluster shapes give the head no CPUs
# so every task lands on a worker, which is the shape a distributed result is claimed for.
SHAPES: dict[str, dict] = {
    "single64": {"head_node": {"instance_type": "m6id.16xlarge"}, "worker_nodes": []},
    "single32": {"head_node": {"instance_type": "m6id.8xlarge"}, "worker_nodes": []},
    "single16": {"head_node": {"instance_type": "m6id.4xlarge"}, "worker_nodes": []},
    "dist4": {
        "head_node": {"instance_type": "m6i.2xlarge", "resources": {"CPU": 0}},
        "worker_nodes": [
            {
                "instance_type": "m6id.4xlarge",
                "min_nodes": 4,
                "max_nodes": 4,
                "market_type": "ON_DEMAND",
            }
        ],
    },
    # Starts at one worker and may grow to four, for what a query does while nodes arrive.
    "scale4": {
        "head_node": {"instance_type": "m6i.2xlarge", "resources": {"CPU": 0}},
        "worker_nodes": [
            {
                "instance_type": "m6id.4xlarge",
                "min_nodes": 1,
                "max_nodes": 4,
                "market_type": "ON_DEMAND",
            }
        ],
    },
    "dist8": {
        "head_node": {"instance_type": "m6i.2xlarge", "resources": {"CPU": 0}},
        "worker_nodes": [
            {
                "instance_type": "m5d.4xlarge",
                "min_nodes": 8,
                "max_nodes": 8,
                "market_type": "ON_DEMAND",
            }
        ],
    },
    # dist8 with the network-optimized variant of its worker: the same 16 vCPUs, 64 GB and
    # local NVMe, at 16.25 Gbps sustained against m5d.4xlarge's 5.0 (AWS's baseline figures),
    # to measure what the engine does with its CPUs when S3 is not capped by the link.
    "dist8n": {
        "head_node": {"instance_type": "m6i.2xlarge", "resources": {"CPU": 0}},
        "worker_nodes": [
            {
                "instance_type": "m5dn.4xlarge",
                "min_nodes": 8,
                "max_nodes": 8,
                "market_type": "ON_DEMAND",
            }
        ],
    },
}


def _gpu_fleet(instance_type: str, nodes: int = 4) -> dict:
    """A CPU-less head and `nodes` GPU workers, so every task and actor lands on a GPU node."""
    return {
        "head_node": {"instance_type": "m5.2xlarge", "resources": {"CPU": 0}},
        "worker_nodes": [
            {
                "instance_type": instance_type,
                "min_nodes": nodes,
                "max_nodes": nodes,
                "market_type": "ON_DEMAND",
            }
        ],
    }


# A10G with 8 cores each; A10G with 4, the ratio where a host decode runs out of cores first;
# and L4 with 4, the one of the three with hardware JPEG decoders.
SHAPES["gpu4"] = _gpu_fleet("g5.2xlarge")
SHAPES["gpu4small"] = _gpu_fleet("g5.xlarge")
SHAPES["gpu4l4"] = _gpu_fleet("g6.xlarge")

# Installed on every node, on top of the image. Distributed workers receive only Batcher's
# `python/` (as `py_modules`), so anything the package needs at a newer version than the
# image ships has to be here, not in `jobmain.py`'s head-only install. uv.lock's version.
NODE_REQUIREMENTS = ["pyarrow==24.0.0"]
# The GPU image ships no torch. Every GPU node gets the build for the image's CUDA (12.8), and
# the NVML bindings the benchmarks' utilization probes read.
GPU_NODE_REQUIREMENTS = [
    "--extra-index-url https://download.pytorch.org/whl/cu128",
    "torch",
    "torchvision",
    "nvidia-ml-py",
    "nvidia-nvimgcodec-cu12",
    # On every node so Daft's Ray runner can start its workers; installed with the cluster,
    # so no engine's timed run pays for it.
    "daft",
]

# Directories the job never reads; leaving them out keeps the upload small.
EXCLUDE_TOP = {"docs", "paper", "packaging", "examples"}
# The one dot-directory the job does read: `.cargo/config.toml` sets the x86-64-v2 ISA floor the
# shipped wheels are built with. Leaving it out built every job's engine for plain SSE2, so
# `floor` and `rint` were libm calls per element and POPCNT was off -- not the engine users run.
INCLUDE_DOT_TOP = {".cargo"}
# What a run of the test suite needs besides the engine. Tests read these directories so that a
# rule and its source cannot drift, and `test_agentic_runner` and `test_bound_decls` run git and
# ruff. The Iceberg writer is imported by the workers, so it is on every node.
TEST_TOP = {"docs", "examples", ".github", ".claude"}
TEST_REQUIREMENTS = ["pyiceberg", "ruff==0.15.18"]


def stage(dest: Path, also: set[str]) -> None:
    """Copy the worktree's unignored files into `dest`, and the excluded directories in `also`."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    ).stdout.decode()
    skip = EXCLUDE_TOP - also
    for rel in filter(None, out.split("\0")):
        top = rel.split("/", 1)[0]
        src = ROOT / rel
        if top in skip or (top.startswith(".") and top not in INCLUDE_DOT_TOP | also):
            continue
        if not src.is_file():
            continue
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--name", required=True, help="job name suffix (prefixed with bt-)")
    p.add_argument("--shape", choices=sorted(SHAPES), default="single64")
    p.add_argument("--step", action="append", required=True, help="one plan line (repeatable)")
    p.add_argument("--env", action="append", default=[], help="KEY=VALUE for the job (repeatable)")
    p.add_argument("--pip", default="", help="extra pip requirements, space separated")
    p.add_argument("--image", help="image to run on, for a job that needs another Ray version")
    p.add_argument("--timeout-h", type=float, default=6.0)
    p.add_argument("--examples", action="store_true", help="also upload examples/")
    p.add_argument("--docs", action="store_true", help="also upload docs/")
    p.add_argument("--tests", action="store_true", help="also upload what the test suite reads")
    p.add_argument("--dry-run", action="store_true", help="write the config and print it")
    args = p.parse_args()

    # The staged copy has no `.git`, so the job learns which code it runs from here.
    source = source_identity()
    run_name = f"{args.name}-{short_source(source)}"
    shape = SHAPES[args.shape]
    env = {
        "BT_RUN": run_name,
        "BT_PLAN": "\n".join(args.step),
        "BT_EXTRA_PIP": args.pip,
        "BT_SHAPE": args.shape,
        "BT_SOURCE_SHA": str(source["sha"]),
        "BT_SOURCE_DIRTY_DIGEST": source["dirty_digest"] or "",
    }
    if args.tests:
        env["BT_GIT"] = "1"
    env.update(kv.split("=", 1) for kv in args.env)

    work = Path(tempfile.mkdtemp(prefix="bt-job-"))
    also = {top for top in ("docs", "examples") if getattr(args, top)}
    stage(work, also | TEST_TOP if args.tests else also)
    config = {
        "name": f"bt-{run_name}",
        "image_uri": args.image or (GPU_IMAGE if args.shape.startswith("gpu") else CPU_IMAGE),
        "compute_config": {"cloud": CLOUD, **shape},
        "working_dir": str(work),
        "requirements": NODE_REQUIREMENTS
        + (GPU_NODE_REQUIREMENTS if args.shape.startswith("gpu") else [])
        + (TEST_REQUIREMENTS if args.tests else []),
        "entrypoint": "python benchmarks/cluster/anyscale/jobmain.py",
        "env_vars": env,
        "max_retries": 0,
        "timeout_s": int(args.timeout_h * 3600),
    }
    cfg_path = work.parent / f"{work.name}.yaml"
    cfg_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"staged {work} ({sum(1 for _ in work.rglob('*'))} entries); config {cfg_path}")
    if args.dry_run:
        print(cfg_path.read_text())
        return
    # `anyscale job submit` has uploaded the staged copy by the time it returns, so it is garbage
    # afterwards, whether or not the submit succeeded. Kept, it is a copy of the worktree per job
    # in the system temp directory: 298 of them held 10 GB on one machine, enough to fill its
    # disk and fail spilling tests with ENOSPC.
    try:
        subprocess.run(["anyscale", "job", "submit", "-f", str(cfg_path)], check=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        cfg_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
