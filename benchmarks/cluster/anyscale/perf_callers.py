"""Who calls a hot leaf function: fold `perf script` call stacks by their first engine frame.

A flat profile says `memmove` is 20% of a query; it cannot say whether the copy is the Parquet
decoder filling a buffer, a filter compacting its survivors, or a concatenation, and each wants
a different fix. Recorded with frame pointers (`perf record -g` against an engine built with
`-C force-frame-pointers=yes`), every sample carries its stack, and this script attributes each
sample of the named leaves to the nearest frame of the caller's own code.

    perf script -i q1.data | python benchmarks/cluster/anyscale/perf_callers.py \
        --leaf memmove --leaf snap..decompress --skip libc --depth 2

`--inclusive` instead prints the share of all samples under each function anywhere on the
stack, the view in which a decode, a filter and an aggregate each own what they call.

`--serial MS:CORES:HZ` keeps only the samples in time buckets of `MS` milliseconds holding no
more than `CORES` cores' worth of samples at the recording frequency `HZ`: what a query does
while it runs on about that many cores. Counting threads instead misses a serial stretch, since
an idle pool thread or an I/O thread waking inside the bucket adds one. With `--inclusive`,
that is the view to read a serial stretch of a query's timeline in.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter

_FRAME = re.compile(r"^\s+[0-9a-f]+\s+(.+?)\s+\((.*)\)\s*$")
_HEADER = re.compile(r"^\s*\S.*?\s(?:\d+/)?(\d+)\s+(?:\[\d+\]\s+)?(\d+\.\d+):")
_HASH = re.compile(r"::h[0-9a-f]{16}$|17h[0-9a-f]{16}E$")


def _symbol(raw: str) -> str:
    """A frame's symbol with its offset and hash dropped, demangled names shortened."""
    name = raw.split("+0x")[0]
    name = _HASH.sub("", name)
    return name[:140]


def _samples(lines) -> list[tuple[tuple[int, float], list[tuple[str, str]]]]:
    """Each sample's `(thread, seconds)` and stack, leaf first, as `(symbol, dso)` pairs."""
    out: list[tuple[tuple[int, float], list[tuple[str, str]]]] = []
    head, stack = (0, 0.0), []
    for line in lines:
        if not line.strip():
            if stack:
                out.append((head, stack))
            stack = []
            continue
        m = _FRAME.match(line)
        if m:
            stack.append((_symbol(m.group(1)), m.group(2).rsplit("/", 1)[-1]))
        elif h := _HEADER.match(line):
            head = (int(h.group(1)), float(h.group(2)))
    if stack:
        out.append((head, stack))
    return out


def _serial(samples, spec: str) -> list[list[tuple[str, str]]]:
    """The stacks of samples in buckets where few cores were busy (see `--serial`)."""
    ms, cores, hz = (float(x) for x in spec.split(":"))
    most = cores * ms * hz / 1000.0
    buckets: dict[int, list] = {}
    for (_tid, t), stack in samples:
        buckets.setdefault(int(t * 1000.0 / ms), []).append(stack)
    return [stack for members in buckets.values() if len(members) <= most for stack in members]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--leaf", action="append", default=[], help="regex for the leaf symbol")
    p.add_argument("--skip", action="append", default=[], help="dso substrings to look past")
    p.add_argument("--depth", type=int, default=1, help="caller frames to report per sample")
    p.add_argument("--top", type=int, default=25)
    p.add_argument("--inclusive", action="store_true", help="share under each function")
    p.add_argument("--serial", default=None, help="MS:CORES:HZ: only near-serial time buckets")
    args = p.parse_args()
    timed = _samples(sys.stdin)
    samples = _serial(timed, args.serial) if args.serial else [stack for _, stack in timed]
    if args.serial:
        print(f"serial buckets hold {len(samples)} of {len(timed)} samples")
    total = len(samples) or 1
    if args.inclusive:
        under: Counter[str] = Counter()
        for stack in samples:
            under.update({sym for sym, _ in stack})
        for sym, n in under.most_common(args.top):
            print(f"{100 * n / total:6.2f}%  {sym}")
        return
    for leaf in args.leaf:
        pattern = re.compile(leaf)
        hits = [s for s in samples if s and pattern.search(s[0][0])]
        callers: Counter[str] = Counter()
        for stack in hits:
            frames = [sym for sym, dso in stack[1:] if not any(skip in dso for skip in args.skip)][
                : args.depth
            ]
            callers[" <- ".join(frames) or "(unknown)"] += 1
        print(f"== {leaf}: {100 * len(hits) / total:.2f}% of samples")
        for chain, n in callers.most_common(args.top):
            print(f"  {100 * n / total:6.2f}%  {chain}")


if __name__ == "__main__":
    main()
