"""Out-of-core window: grace-partition by the PARTITION BY keys so each bucket holds
*complete* partitions, run the window kernel per bucket, and yield — bounded by one bucket.

A keyless (global) window has no splittable partition, so it has no spill path here.
"""

from __future__ import annotations

import json

from batcher._internal.native import engine
from batcher.config import active_config
from batcher.dist.executor import _relabel_single_source, _single_source
from batcher.dist.spill import (
    _fd_safe,
    map_predicate,
    map_projection,
)
from batcher.dist.spill.buckets import (
    GRACE_DEPTH,
    GRACE_SUB_BUCKETS,
    BucketWriters,
    over_envelope,
    regrace,
    reserved_bucket,
    retry_salt,
    spill_scratch,
    split_salt,
)
from batcher.dist.spill.scratch import iter_spill_chunks, spill_chunk_bytes
from batcher.io.source import Source
from batcher.plan.expr_ir import Col
from batcher.plan.ir_specs import unary_task_ir
from batcher.plan.logical import Window


def supports_spilling_window(window: Window) -> bool:
    """A PARTITION BY window over plain-column keys can grace-partition by those keys.

    A keyless (global) window has a single partition that cannot be split, so it has
    no bounded-memory spill path (it stays in-memory / materialized).

    The input must also name a *single* source, for exactly the reason
    `supports_spilling_sort` records for `ORDER BY` above a join: `stream_spilling_window`
    calls `_relabel_single_source`, which **raises** on a multi-source input rather than
    declining. So a window over a join answered `collect()` fine and died under
    `collect(spill=True)` with `PlanError: expected a single-source subplan to relabel` --
    a predicate that answers *whether* a path applies must never raise when the answer is
    "no". `supports_spilling_join`'s docstring already claimed "Sort and Window already gate
    this way"; Sort did, Window did not.
    """
    # A `map_batches` anywhere beneath the breaker makes the plan unserialisable: the operator
    # runs a Python callable and `to_ir()` raises by design, so every path here that ships the
    # plan to the engine dies inside `json.dumps`. Answering "yes" and letting the executor
    # discover that is exactly the shape `test_spill_predicates_never_raise` exists to stop —
    # `iter_batches()` on `map_batches(...).sort(...)` surfaced as
    # `NotImplementedError: map_batches is executed in Python, not lowered to the engine IR`.
    from batcher.core.udf import has_map_batches

    if has_map_batches(window):
        return False
    if not (bool(window.partition_keys) and all(isinstance(k, Col) for k in window.partition_keys)):
        return False
    return _single_source(window.input)


def supports_bounded_window(window: Window) -> bool:
    """Whether a window has any bounded-memory route: grace by key, or ordered buckets.

    The two routes cut on different keys -- a `PARTITION BY` window by its partition keys
    (`supports_spilling_window`), a global one by the range partitioner on its leading
    `ORDER BY` key (`dist.global_window.supports_ordered_bucket_offsets`) -- and a caller
    deciding whether a hoisted rewrite (`plan.logical.hoist_window_keys`) is worth keeping
    needs the union, not either half. Asking only the first half is how a computed global
    order key was hoisted, declined, and then materialized from `iter_batches()`.

    Args:
        window: The window operator to classify.

    Returns:
        True when one of the two bounded routes accepts `window` as it stands.
    """
    if supports_spilling_window(window):
        return True
    from batcher.dist.global_window import supports_ordered_bucket_offsets

    return not window.partition_keys and supports_ordered_bucket_offsets(window)


def stream_spilling_window(
    window: Window,
    sources: list[Source],
    num_partitions: int = 16,
    spill_dir: str | None = None,
):
    """Window out-of-core by grace-partitioning on the PARTITION BY keys, yielding each
    bucket's windowed output as it is produced — bounded by one bucket, not the whole
    input. Equal partition keys hash to the same bucket, so each bucket holds *complete*
    partitions and the window kernel computes the same values per bucket that it would
    single-node; the union of the buckets equals single-node. Plain-column keys only."""
    nat = engine()

    cfg_json = active_config().engine_config_json()
    cols = window.input.available_columns()
    pk_indices = [cols.index(k.name) for k in window.partition_keys]
    map_plan, sid = _relabel_single_source(window.input)
    map_ir = json.dumps(map_plan.to_ir())
    # The reduce runs the window over its bucket as a single in-memory source 0.
    # `unary_task_ir` builds that from `Window.shape_ir()`. Never by re-rooting `to_ir()`'s
    # result in place: it **memoizes per node and hands back the plan's own dict**, so doing
    # so does not build a second plan — it edits the caller's, permanently. Streaming a
    # window once and then touching the same `Dataset` again then ran a plan whose window
    # had lost whatever produced its input: `ds.with_columns(x=...).window(..., functions on
    # x)` came back as `window <- scan`, and the next `collect()` either returned the wrong
    # rows or raised `unknown column: x`.
    win_json = json.dumps(unary_task_ir(window))
    n_buckets = _fd_safe(num_partitions)
    source = sources[sid]

    with spill_scratch("batcher_win_spill_", spill_dir) as store:
        writers = BucketWriters(store, "win_bucket")
        for chunk in iter_spill_chunks(
            source, map_projection(window, sid), map_predicate(window, sid), spill_chunk_bytes()
        ):
            rows = nat.execute_plan(map_ir, [chunk], cfg_json)
            if rows:
                writers.add(nat.partition_batches(rows, pk_indices, n_buckets))
        handles = writers.close_dense(n_buckets)

        for b in range(n_buckets):
            if handles[b] is None:
                continue
            yield from _window_bucket(nat, store, handles[b], win_json, cfg_json, pk_indices, 0)


# The grace recursion is `dist.spill.buckets`': same depth bound, same width, same salt as the
# aggregate's and the join's. A window's correctness condition is the strictest of the three —
# a PARTITION BY value split across two sub-buckets would be *ranked twice*, not merely joined
# more slowly — and it is met the same way, by re-splitting on the same keys.
_MAX_WINDOW_SPLIT_DEPTH = GRACE_DEPTH
_WINDOW_SUB_BUCKETS = GRACE_SUB_BUCKETS


def _window_bucket(nat, store, handle, win_json, cfg_json, pk_indices, depth):
    """Run the window kernel over one bucket, re-splitting it first if it does not fit.

    The bucket count is sized from the caller's `num_partitions`, which is a constant, so a
    skewed PARTITION BY leaves one bucket far over the envelope — and the kernel needs its
    bucket materialized, so that bucket would OOM at exactly the point spilling was meant to
    prevent it. The handle is measured *before* being read, which is what lets the split
    happen without first pulling in the thing that does not fit.
    """
    if over_envelope(handle, depth, max_depth=_MAX_WINDOW_SPLIT_DEPTH):
        subs = regrace(
            nat,
            store,
            handle,
            pk_indices,
            split_salt(depth),
            f"win_d{depth}_{id(handle):x}",
            n_sub=_WINDOW_SUB_BUCKETS,
        )
        if len(subs) == 1:  # one piece: retry once, then it goes to the floor (`retry_salt`)
            subs = regrace(
                nat,
                store,
                next(iter(subs.values())),
                pk_indices,
                retry_salt(depth),
                f"win_d{depth}r_{id(handle):x}",
                n_sub=_WINDOW_SUB_BUCKETS,
            )
        level = _MAX_WINDOW_SPLIT_DEPTH if len(subs) == 1 else depth + 1
        for sb in range(_WINDOW_SUB_BUCKETS):
            h = subs.get(sb)
            if h is not None:
                yield from _window_bucket(nat, store, h, win_json, cfg_json, pk_indices, level)
        return

    # Released once consumed, so peak scratch is the outstanding buckets rather than the whole
    # spilled input. Each bucket holds complete partitions and is read exactly once.
    try:
        with reserved_bucket(store, handle) as bucket:
            out = nat.execute_plan(win_json, [bucket], cfg_json) if bucket else []
    finally:
        store.release(handle)
    yield from (rb for rb in out if rb.num_rows)
