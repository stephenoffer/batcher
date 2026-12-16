"""Learned UDF execution policy: the threads-vs-processes verdict and the per-row cost that
sizes the thread batch are persisted to the hub, so a recurring `map_batches` `fn` starts tuned
across runs instead of re-probing every session.

Result-invariance is the headline gate: the verdict and the batch size are *scheduling* choices —
threads vs processes and coarse vs fine batches compute byte-identical output — so a query run with
a seeded (warm) policy must equal the same query run cold.
"""

from __future__ import annotations

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import batcher as bt
from batcher.config import active_config
from batcher.core import default_hub
from batcher.core.udf import strategy as strat
from batcher.metadata.hardware_scope import scoped
from batcher.metadata.udf_stats import record_udf_row_seconds

pytestmark = pytest.mark.unit


def _double(b: pa.RecordBatch) -> pa.RecordBatch:
    """A vectorized (module-level, picklable) UDF — cheap per row, so it probes as *light*."""
    return b.append_column("y", pc.multiply(b.column("x"), 2))


def _heavy_marker(b: pa.RecordBatch) -> pa.RecordBatch:
    """Identical work to `_double`; a second identity to seed a *heavy* measurement under."""
    return b.append_column("y", pc.multiply(b.column("x"), 2))


def _op_for(fn) -> object:
    """A real `MapBatches` node for `fn` (built via the public API)."""
    t = pa.table({"x": list(range(300_000))})
    return bt.from_arrow(t).map_batches(fn)._plan


def _clear_caches() -> None:
    strat._PROC_PROBE_CACHE.clear()
    strat._FN_ROW_SECONDS.clear()


def _seed_row_cost(key: str, seconds: float) -> None:
    """Seed the measured per-row cost where it now lives.

    It moved out of Core's private `_LEARN_NS` entry into neutral `metadata.udf_stats`,
    because Kyber's cost model spends the same number (`_measured_map_factor`) and a fact two
    subsystems read cannot live inside one of them. The threads-vs-processes verdict stayed
    private — which pool to dispatch on is Core's mechanism and nothing else's.
    """
    record_udf_row_seconds(default_hub(), key, seconds)


# --- threads-vs-processes verdict is persisted / seeded ----------------------------------


def test_process_verdict_seeds_from_hub_without_probing(monkeypatch):
    op = _op_for(_double)
    key = strat._fn_probe_key(op.fn)
    assert key is not None
    _clear_caches()
    default_hub().put_keyed_param(scoped(strat._LEARN_NS), key, {"proc": True})

    # If the persisted verdict is honored, the probe never runs — make it explode to prove it.
    monkeypatch.setattr(
        strat, "_run_proc_probe", lambda *a, **k: (_ for _ in ()).throw(AssertionError("probed"))
    )
    assert strat._prefer_processes(op, total_rows=2_000_000, current=[]) is True
    assert strat._PROC_PROBE_CACHE[key] is True  # and it seeded the in-process cache


def test_process_verdict_persisted_after_a_cold_probe():
    op = _op_for(_double)
    key = strat._fn_probe_key(op.fn)
    _clear_caches()
    assert default_hub().get_keyed_param(scoped(strat._LEARN_NS), key) is None  # cold

    current = pa.table({"x": list(range(300_000))}).to_batches()
    verdict = strat._prefer_processes(op, total_rows=2_000_000, current=current)
    stored = default_hub().get_keyed_param(scoped(strat._LEARN_NS), key) or {}
    assert stored.get("proc") == verdict  # the cold probe wrote its verdict back


# --- per-row cost seeds the thread batch size --------------------------------------------


def test_learned_row_cost_changes_the_thread_batch_size():
    """Two *different* callables, because the store smooths rather than overwrites.

    Seeding one key twice would blend the second observation into the first (that is what
    makes a single contended run unable to jerk the figure), so the "light" seed would read
    back as half of the "heavy" one. Distinct `fn`s give each seed its own first observation,
    which is also the situation being modelled: a heavy UDF and a light one.
    """
    heavy_op, light_op = _op_for(_heavy_marker), _op_for(_double)
    current = pa.table({"x": list(range(300_000))}).to_batches()
    morsel = 16_384

    _clear_caches()
    # HEAVY (per-row cost above the light threshold): the batch keeps the per-worker split
    # (floor stays at the morsel), so with many workers the target collapses toward the morsel.
    _seed_row_cost(strat._fn_probe_key(heavy_op.fn), 1.0)
    _seed_row_cost(strat._fn_probe_key(light_op.fn), 1e-12)

    heavy = strat.thread_batch_target(
        heavy_op, 4_000_000, num_workers=256, morsel=morsel, current=current
    )
    light = strat.thread_batch_target(
        light_op, 4_000_000, num_workers=256, morsel=morsel, current=current
    )

    assert heavy < light  # the learned per-row cost steered the batch size
    assert light >= strat._THREAD_LIGHT_COARSE_ROWS


def test_learned_row_cost_is_persisted_after_measuring():
    op = _op_for(_double)
    key = strat._fn_probe_key(op.fn)
    from batcher.metadata.udf_stats import load_udf_row_seconds

    _clear_caches()
    current = pa.table({"x": list(range(300_000))}).to_batches()
    strat.thread_batch_target(op, 4_000_000, num_workers=8, morsel=16_384, current=current)
    stored = load_udf_row_seconds(default_hub(), key)
    assert isinstance(stored, (int, float))  # measured cost written back


# --- result-invariance: a warm vs cold policy gives identical output ---------------------


def test_batch_size_policy_is_result_invariant():
    t = pa.table({"x": list(range(300_000))})
    op = bt.from_arrow(t).map_batches(_double)._plan
    key = strat._fn_probe_key(op.fn)

    _clear_caches()
    _seed_row_cost(key, 1.0)  # heavy -> fine batches
    heavy = bt.from_arrow(t).map_batches(_double).to_pydict()

    _clear_caches()
    _seed_row_cost(key, 1e-12)  # light -> coarse
    light = bt.from_arrow(t).map_batches(_double).to_pydict()

    assert heavy == light  # batch size only shards — byte-identical result


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))


# --- the byte bound on the coarsened thread batch ----------------------------------------


def test_wide_rows_get_fewer_rows_than_the_light_target():
    """A row count cannot bound memory, so the target is reduced by measured row width.

    The same 1 M rows is ~29 MB of narrow numerics and gigabytes of decoded frames. Without
    this bound, coarsening onto the light-`fn` optimum would hand a multimodal batch a target
    it cannot hold — which is what a row-only cap was protecting against by keeping *every*
    `fn` narrow.
    """
    op = _op_for(_double)
    morsel = 16_384
    narrow = pa.table({"x": list(range(300_000))}).to_batches()
    # ~4 KB per row, the shape the bound exists for.
    wide = pa.table({"blob": pa.array([b"x" * 4096] * 40_000, pa.large_binary())}).to_batches()

    _clear_caches()
    default_hub().put_keyed_param(scoped(strat._LEARN_NS), strat._fn_probe_key(op.fn), {})
    narrow_target = strat.thread_batch_target(
        op, 8_000_000, num_workers=8, morsel=morsel, current=narrow
    )
    _clear_caches()
    default_hub().put_keyed_param(scoped(strat._LEARN_NS), strat._fn_probe_key(op.fn), {})
    wide_target = strat.thread_batch_target(
        op, 8_000_000, num_workers=8, morsel=morsel, current=wide
    )

    assert wide_target < narrow_target
    # Both stay at or above the morsel: shrinking past it would trade the memory bound for
    # per-call overhead the plain morsel path already accepts.
    assert wide_target >= morsel
    # And the wide batch stays inside the byte budget.
    per_row = sum(b.nbytes for b in wide) // sum(b.num_rows for b in wide)
    assert wide_target * per_row <= max(strat._THREAD_COARSE_BATCH_BYTES, morsel * per_row)


def test_a_row_too_wide_for_a_row_morsel_still_gets_the_byte_budget():
    """A morsel is 16,384 rows *or* 1 MiB, and the byte half is the one wide rows trip.

    Flooring at the row half alone handed 16 KiB rows a 16,384-row batch: 256 MiB, twice the
    budget, which a plain `map_batches` over image rows multiplied into gigabytes per call.
    """
    wide = pa.table({"blob": pa.array([b"x" * 16_384] * 64, pa.large_binary())}).to_batches()
    per_row = sum(b.nbytes for b in wide) // sum(b.num_rows for b in wide)

    target = strat._byte_bounded(262_144, 16_384, wide)

    assert target * per_row <= strat._THREAD_COARSE_BATCH_BYTES
    # Still at least one engine morsel's worth of bytes, so the per-call overhead stays paid
    # down the way the morsel path pays it.
    assert target * per_row >= active_config().execution.morsel_bytes


def test_byte_bound_passes_the_target_through_with_no_sample():
    # Nothing to measure a row width from, so the caller's target stands.
    assert strat._byte_bounded(500_000, 16_384, []) == 500_000
