"""The conditions a learned outcome was measured under, as a bounded key with fallbacks.

A learned timing answers "how long did this take", and the answer depends on more than the
workload's shape and the machine. The same join over resident batches and over files read at
query time costs different amounts for reasons no strategy controls. A per-row cost measured on
16-byte rows says little about 2-kilobyte rows. A run over a thousand rows and one over a
billion meet different cache and spill regimes. A store that files all of them under one key
fits one model through several populations and is right for none of them.

So each outcome is keyed by the shape *and* the conditions, split into two kinds:

* **Hard** conditions are never crossed. The machine class is already in the namespace
  (`hardware_scope.scoped`). The engine version is in every key here, so timings measured by
  one release are not read by the next, whose operators may cost differently. The objective
  is the namespace's own: each learned family stores one kind of reward.
* **Soft** conditions are bucketed and *backed off*. The reader tries the most specific key
  first and drops conditions one at a time while a key has too little evidence, so a new
  combination starts from what the coarser key already knows rather than from nothing.

The buckets bound the key space: residency has two values, row width is a power of two capped
at `_MAX_WIDTH_BUCKET`, and scale a power of ten capped at `_MAX_SCALE_BUCKET`. A shape
therefore owns at most `2 * 21 * 13` most-specific keys whatever its runs look like.

Every key is a digest. The shape it names is already one (`kyber.signature.plan_signature`
hashes a plan with its literal values normalized), and nothing about the data, such as a
path, a column name or a value, is ever part of the material, so a shared store does not
expose the workload that wrote it.

Exact facts about the data, such as a source's row count at a version, are not outcomes and
are not keyed here: they describe the data whatever measured them, and they transfer.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from batcher._internal.logging import note_suppressed

__all__ = ["OutcomeContext", "outcome_keys", "residency_of"]

#: The largest row-width bucket: 2**20 bytes per row. Wider rows share it.
_MAX_WIDTH_BUCKET = 20
#: The largest scale bucket: 10**12 rows. Larger runs share it.
_MAX_SCALE_BUCKET = 12


@dataclass(frozen=True)
class OutcomeContext:
    """The soft conditions of one measured outcome, bucketed, in back-off order.

    A field left `None` is not part of the family's key at all, rather than an unknown
    value. A family whose shape already implies a condition, or whose x-axis *is* that
    condition, leaves it out.

    Attributes:
        residency: `"resident"` when every input was already in memory, `"read"` when any
            was read at query time. Dropped last, because it moves the fixed cost of a run
            and nothing else stands in for it.
        width: `floor(log2(bytes per row))` of the input that sets the cost, capped.
        scale: `floor(log10(rows))` of the run, capped. Dropped first.
    """

    residency: str | None = None
    width: int | None = None
    scale: int | None = None

    @classmethod
    def measure(
        cls,
        *,
        residency: str | None = None,
        rows: float | None = None,
        row_bytes: float | None = None,
    ) -> OutcomeContext:
        """Bucket raw measurements into a context; a missing or non-positive one is left out.

        Args:
            residency: `"resident"` or `"read"`, from `residency_of`.
            rows: The run's row count, for the scale bucket.
            row_bytes: Bytes per row of the input that sets the cost, for the width bucket.

        Returns:
            The bucketed context.
        """
        return cls(
            residency=residency,
            width=_log_bucket(row_bytes, math.log2, _MAX_WIDTH_BUCKET),
            scale=_log_bucket(rows, math.log10, _MAX_SCALE_BUCKET),
        )


def residency_of(sources: Iterable[object]) -> str:
    """`"resident"` when every source is already in memory, else `"read"`.

    Read from the `resident` flag a source declares, the one `api.terminal.routing` already
    routes on, so the two cannot disagree about which inputs cost a read.

    Args:
        sources: The bound inputs of the run.

    Returns:
        The residency condition.
    """
    listed = list(sources)
    return "resident" if listed and all(getattr(s, "resident", False) for s in listed) else "read"


def outcome_keys(shape: str, context: OutcomeContext | None = None) -> tuple[str, ...]:
    """The store keys for `shape` under `context`, most specific first.

    One key per back-off level: all of `context`'s conditions, then without `scale`, then
    without `width`, ending with the key that names the shape and the hard conditions alone.
    A writer folds an outcome into every one of them, so each coarser key holds the union of
    its finer ones; a reader takes the first with enough evidence.

    Args:
        shape: What the outcome is about: a plan signature, or an arm name for a family with
            no shape. Hashed into the key, never stored as written.
        context: The soft conditions, or `None` for a family that keys by shape alone.

    Returns:
        The keys, from the most specific to the shape-only one.
    """
    kept = [
        (name, value)
        for name, value in (
            ("residency", getattr(context, "residency", None)),
            ("width", getattr(context, "width", None)),
            ("scale", getattr(context, "scale", None)),
        )
        if value is not None
    ]
    return tuple(_digest(shape, kept[:level]) for level in range(len(kept), -1, -1))


def _digest(shape: str, conditions: list[tuple[str, object]]) -> str:
    material = json.dumps([shape, _algorithm_version(), conditions], separators=(",", ":"))
    return hashlib.sha1(material.encode(), usedforsecurity=False).hexdigest()[:16]


def _log_bucket(value: float | None, log: Callable[[float], float], cap: int) -> int | None:
    # `log2`/`log10` rather than `log(value, base)`, which puts 1000 in bucket 2.
    if value is None or not math.isfinite(value) or value <= 0.0:
        return None
    return min(cap, max(0, math.floor(log(value))))


@functools.cache
def _algorithm_version() -> str:
    """The engine's version: timings measured by one release are not read by another."""
    try:
        from batcher._internal.native import engine

        return str(getattr(engine(), "__engine_version__", "") or "")
    except Exception as exc:  # an outcome key never fails a query; an unversioned key works
        note_suppressed("metadata", "read the engine version for outcome keys", exc)
        return ""
