"""Time Snappy decoders against each other on page-sized blocks of real column bytes.

A Parquet scan's CPU is a third to a half Snappy, and a decoder comparison read through two
different Parquet readers mixes in everything else those readers do. This compresses columns of
one Parquet file the way a writer does -- each column's plain bytes cut into blocks of a data
page's size -- and decompresses every block with each decoder, single-threaded:

- ``snap``: the pure-Rust crate the engine's parquet reader uses, through ``cramjam``;
- ``snappy``: Google's C++ library, through ``python-snappy``.

    sh python benchmarks/cluster/anyscale/snappy_decoders.py --file <a lineitem .parquet>

(with ``--pip "cramjam python-snappy"`` on the job).
"""

from __future__ import annotations

import argparse
import time

import pyarrow as pa
import pyarrow.parquet as pq

_PAGE = 1 << 20


def _blocks(path: str) -> dict[str, list[bytes]]:
    """Each column's raw value bytes, cut into page-sized blocks."""
    table = pq.read_table(path)
    out: dict[str, list[bytes]] = {}
    for name in table.column_names:
        col = table.column(name).combine_chunks()
        if pa.types.is_string(col.type) or pa.types.is_binary(col.type):
            # A dictionary-encoded string page holds its indices; a plain one its bytes. Both
            # are measured through the values buffer, which is what a plain page compresses.
            data = col.buffers()[2]
        else:
            data = col.buffers()[1]
        raw = memoryview(data).tobytes()
        out[name] = [raw[i : i + _PAGE] for i in range(0, len(raw), _PAGE)]
    return out


def main() -> None:
    import cramjam
    import snappy

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--file", required=True)
    p.add_argument("--repeat", type=int, default=5)
    args = p.parse_args()
    for name, blocks in _blocks(args.file).items():
        raw = sum(len(b) for b in blocks)
        if raw == 0:
            continue  # an all-empty column has nothing to decompress
        packed = [snappy.compress(b) for b in blocks]
        ratio = raw / max(1, sum(len(b) for b in packed))
        best: dict[str, float] = {}
        for label, decode in (
            ("snap", cramjam.snappy.decompress_raw),
            ("snappy", snappy.uncompress),
        ):
            for b, want in zip(packed[:3], blocks[:3], strict=True):
                assert bytes(decode(b)) == want, f"{label} decoded {name} wrongly"
            t = float("inf")
            for _ in range(args.repeat):
                t0 = time.perf_counter()
                for b in packed:
                    decode(b)
                t = min(t, time.perf_counter() - t0)
            best[label] = raw / t / 1e9
        print(
            f"SNAPPY {name:12s} ratio={ratio:4.2f} snap={best['snap']:.2f} GB/s "
            f"snappy={best['snappy']:.2f} GB/s cpp/rust={best['snappy'] / best['snap']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
