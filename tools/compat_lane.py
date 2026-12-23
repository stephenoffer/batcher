"""Move one package off the lock for a compatibility lane, and say what broke when it moved.

The CI gate (`.github/workflows/ci.yml`) tests the set `uv.lock` pins, so a release cannot
turn it red without a commit that relocks. `.github/workflows/compat.yml` is the other half:
each of its lanes moves exactly one package Batcher's results depend on, to the floor
``pyproject.toml`` allows, to its newest release, or to its newest pre-release, and runs the
deterministic suite. One package per lane is what lets a red lane name its cause, and the
report names the rest: each failing test, and the deepest frame of Batcher's own code in its
traceback, the path a user calling that API would hit.

Usage:
    python tools/compat_lane.py move <package> floor|latest|next
    python tools/compat_lane.py report <package> <junit.xml>
"""

from __future__ import annotations

import argparse
import importlib.metadata
import re
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parent.parent

#: The packages a lane moves: the ones whose behaviour reaches a result or its oracle.
PACKAGES = ("pyarrow", "numpy", "sqlglot", "polars", "duckdb")

_FRAME = re.compile(r"(python/batcher/[\w/]+\.py):(\d+)")


def declared(package: str) -> Requirement:
    """`package`'s requirement as ``pyproject.toml`` states it, core or dev extra."""
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    for line in [*project["dependencies"], *project["optional-dependencies"]["dev"]]:
        requirement = Requirement(line)
        if requirement.name == package:
            return requirement
    raise SystemExit(f"{package} is not declared in pyproject.toml")


def floor(package: str) -> str:
    """The pip spec for the oldest release series ``pyproject.toml`` admits for `package`."""
    lows = [s.version for s in declared(package).specifier if s.operator in (">=", "~=", "==")]
    if not lows:
        raise SystemExit(f"{package} declares no lower bound, so it has no floor to test")
    return f"{package}=={lows[0]}.*"


def install_args(package: str, bound: str) -> list[str]:
    """The ``pip install`` arguments that move `package` to `bound` and nothing else."""
    if bound == "floor":
        return [floor(package)]
    if bound == "latest":
        return ["--upgrade", package]
    if bound == "next":
        return ["--upgrade", "--pre", package]
    raise SystemExit(f"unknown bound {bound!r}: floor, latest or next")


def failures(junit: Path) -> list[tuple[str, str | None]]:
    """Each failed or errored test in `junit`, with the deepest Batcher frame it reached."""
    out = []
    for case in ET.parse(junit).getroot().iter("testcase"):
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is None:
                continue
            frames = _FRAME.findall(f"{node.get('message') or ''}\n{node.text or ''}")
            where = f"{frames[-1][0]}:{frames[-1][1]}" if frames else None
            out.append((f"{case.get('classname')}::{case.get('name')}", where))
    return out


def report(package: str, junit: Path) -> str:
    """A Markdown summary of what the lane that moved `package` broke."""
    version = importlib.metadata.version(package)
    found = failures(junit)
    if not found:
        return f"**{package} {version}**: no test failed."
    lines = [
        f"**{package} {version}** broke {len(found)} test(s), with every other package locked.",
        "",
        "| Test | Deepest Batcher frame |",
        "|---|---|",
    ]
    lines += [f"| `{test}` | {f'`{at}`' if at else 'none'} |" for test, at in found]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    move = sub.add_parser("move")
    move.add_argument("package", choices=PACKAGES)
    move.add_argument("bound", choices=("floor", "latest", "next"))
    rep = sub.add_parser("report")
    rep.add_argument("package", choices=PACKAGES)
    rep.add_argument("junit", type=Path)
    args = parser.parse_args()
    if args.command == "move":
        cmd = [sys.executable, "-m", "pip", "install", *install_args(args.package, args.bound)]
        subprocess.run(cmd, check=True)
        print(f"{args.package} {importlib.metadata.version(args.package)} ({args.bound})")
    else:
        print(report(args.package, args.junit))
    return 0


if __name__ == "__main__":
    sys.exit(main())
