"""Where the control plane's time goes: fold a `py-spy record -f raw` profile by function.

cProfile charges every call a fixed overhead, which inflates a control plane made of thousands
of small calls past recognition. Sampling does not, so this reads `py-spy`'s raw format (one
`frame;frame;... count` line per distinct stack) and prints each function's share of all
samples, by its own time and by everything under it:

    py-spy record -r 2000 -f raw -o /tmp/py.txt -- python .../qprofile.py ...
    python benchmarks/cluster/anyscale/pyspy_fold.py /tmp/py.txt --drop qprofile.py
"""

from __future__ import annotations

import argparse
from collections import Counter


def _name(frame: str) -> str:
    """`function (package/file.py)` for a py-spy frame `function (/abs/path/file.py:line)`."""
    function, _, where = frame.partition(" (")
    path = where.rsplit(":", 1)[0]
    parts = path.split("/")
    return f"{function} ({'/'.join(parts[-2:])})"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("raw", help="a `py-spy record -f raw` output file")
    p.add_argument("--drop", action="append", default=[], help="frames to ignore, by substring")
    p.add_argument("--top", type=int, default=40)
    args = p.parse_args()
    own: Counter[str] = Counter()
    under: Counter[str] = Counter()
    total = 0
    with open(args.raw) as f:
        for line in f:
            stack, _, count = line.rstrip().rpartition(" ")
            if not count.isdigit():
                continue
            n = int(count)
            total += n
            frames = [_name(x) for x in stack.split(";") if not any(d in x for d in args.drop)]
            if not frames:
                continue
            own[frames[-1]] += n
            under.update(dict.fromkeys(frames, n))
    total = total or 1
    print(f"samples {total}")
    for title, counts in (("own", own), ("under", under)):
        print(f"== {title}")
        for name, n in counts.most_common(args.top):
            print(f"{100 * n / total:6.2f}%  {name[:130]}")


if __name__ == "__main__":
    main()
