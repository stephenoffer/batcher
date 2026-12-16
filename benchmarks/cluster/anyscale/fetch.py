"""Read an Anyscale benchmark job's log and extract the per-step JSON records `jobmain.py` printed.

Usage:
    python benchmarks/cluster/anyscale/fetch.py <job-id> [--out DIR] [--tail N]

Writes ``<out>/<job-id>/stepNN.json`` and ``job.log``, and prints the log's last `--tail` lines.
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

_BLOCK = re.compile(r"^BT-JSON-BEGIN (\S+)\n(.*?)\nBT-JSON-END \1$", re.S | re.M)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("job_id")
    p.add_argument("--out", default="bt-job-results")
    p.add_argument("--tail", type=int, default=40)
    args = p.parse_args()
    log = subprocess.run(
        ["anyscale", "job", "logs", "--id", args.job_id],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    out = Path(args.out) / args.job_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "job.log").write_text(log)
    for step, body in _BLOCK.findall(log):
        (out / f"{step}.json").write_text(body)
        print(f"wrote {out / f'{step}.json'}")
    if args.tail > 0:  # `[-0:]` would be the whole log
        print("\n".join(log.splitlines()[-args.tail :]))


if __name__ == "__main__":
    main()
