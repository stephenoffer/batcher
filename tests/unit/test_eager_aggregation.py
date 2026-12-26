"""Plan-shape unit tests for `eager_aggregation`."""

from __future__ import annotations

import batcher as bt
from batcher import col
from batcher.config import active_config
from batcher.kyber.pass_base import OptimizerContext
from batcher.kyber.registry import DEFAULT_REGISTRY
from batcher.kyber.rules.agg_pushdown import eager_aggregation
from batcher.kyber.stats.estimator import StatsEstimator
from batcher.plan.logical import Aggregate, Join


def _emp():
    # 40 rows over 3 departments so a pushed pre-aggregate (group by dept_id, ndv 3) clears the
    # ~13x reduction the cost guard now requires — the rewrite is only worth its hash table on a
    # large fan-out per key. (A 5-row toy could not express any reduction the guard would accept.)
    dept = [1, 2, 3] * 13 + [1]
    return bt.from_pydict({"dept_id": dept, "sal": list(range(len(dept)))})


def _dept():
    return bt.from_pydict({"dept_id": [1, 2, 3], "name": ["eng", "sales", "ops"]})


def _ctx(ds, ndv=None):
    learned = {"__column_ndv__": ndv} if ndv else {}
    est = StatsEstimator(ds._sources, learned=learned)
    return OptimizerContext(config=active_config(), sources=ds._sources, hub=None, estimator=est)


def _grouped_max():
    return _emp().join(_dept(), on="dept_id").group_by("name").agg(top=col("sal").max())


def test_rule_registered():
    assert "eager_aggregation" in {r.name for r in DEFAULT_REGISTRY.rules()}


def test_pushes_partial_aggregate_below_join():
    ds = _grouped_max()
    out = eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0}))
    assert isinstance(out, Aggregate)
    assert isinstance(out.input, Join)
    assert isinstance(out.input.left, Aggregate)  # the pushed partial aggregate


def test_no_fire_without_reduction():
    # ndv == row count → grouping does not shrink the side → not worth pushing.
    ds = _grouped_max()
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 40.0})) is None


def test_no_fire_on_marginal_reduction():
    # A near-unique key gives only a small reduction (here 40/10 = 4x): building the pre-aggregate's
    # hash table costs more than the join input it shrinks, so the guard must decline. This is the
    # `SUM(...) FROM lineitem JOIN orders` regression in miniature (l_orderkey, ~4 rows/key).
    ds = _grouped_max()
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 10.0})) is None


def test_no_fire_without_stats():
    # No ndv → the estimator can't prove a reduction → conservative no-op.
    ds = _grouped_max()
    assert eager_aggregation(ds._plan, _ctx(ds)) is None


def test_sum_not_pushed():
    # SUM is not fan-out-safe → never pushed.
    ds = _emp().join(_dept(), on="dept_id").group_by("name").agg(total=col("sal").sum())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is None


def test_right_side_aggregate_not_pushed():
    # The aggregate input is a right column → not a left-side push.
    ds = _emp().join(_dept(), on="dept_id").group_by("dept_id").agg(top=col("name").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is None


def test_outer_join_not_pushed():
    ds = _emp().join(_dept(), on="dept_id", how="left").group_by("name").agg(top=col("sal").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is None


def test_idempotent():
    ds = _grouped_max()
    ctx = _ctx(ds, ndv={"dept_id": 3.0})
    once = eager_aggregation(ds._plan, ctx)
    # The pushed side is already reduced; a second push finds no further reduction.
    assert eager_aggregation(once, ctx) is None


def _measured(
    hub, signature: str, groups: int, rows: int, kind: str = "aggregate", **extra
) -> None:
    """Record what Core records for one aggregate run, enough times to clear the fold's gate."""
    from batcher.plan.feedback import OperatorFeedback
    from batcher.plan.ids import OpId

    for _ in range(active_config().optimizer.cardinality_correction_min_samples + 1):
        hub.record(
            OperatorFeedback(
                op_id=OpId(0),
                kind=kind,
                n_actual=groups,
                t_op_ms=1.0,
                m_peak_bytes=0,
                selectivity=groups / rows,
                batch_size=16384,
                n_input=rows,
                signature=signature,
                **extra,
            )
        )


def test_a_measured_non_reducing_pre_aggregate_withdraws_the_push():
    """The rule asks Core's measurement of the partial aggregate it would build.

    Core records every aggregate it runs, with its `rows_out / rows_in`, under the signature
    `annotate_ops` stamps on it. The rule looks the partial aggregate up under the same
    signature (`StatsEstimator.signature_of`), so a run in which the push fired is what teaches
    the next one. It used to read a ratio recorded only for a plan rooted at the group-by, under
    the signature of the aggregate above the join, and the two keys never met.

    The veto never *licenses* a push: `_reduces_enough` approves it from the estimator's `ndv`
    first, so a stale measurement can only skip a beneficial rewrite. Result-invariant either
    way (the pre-aggregate is an algebraic identity).
    """
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends.in_process import InProcessBackend

    ds = _grouped_max()
    est = StatsEstimator(ds._sources, learned={"__column_ndv__": {"dept_id": 3.0}})

    def push(hub):
        ctx = OptimizerContext(config=active_config(), sources=ds._sources, hub=hub, estimator=est)
        return eager_aggregation(ds._plan, ctx)

    cold = push(MetadataHub(InProcessBackend()))  # no measurement: the ndv decides
    assert cold is not None
    pre_aggregate = cold.input.left
    assert isinstance(pre_aggregate, Aggregate)
    signature = est.signature_of(pre_aggregate)

    flat = MetadataHub(InProcessBackend())
    _measured(flat, signature, groups=990, rows=1000)  # it collapsed almost nothing
    assert push(flat) is None

    strong = MetadataHub(InProcessBackend())
    _measured(strong, signature, groups=3, rows=1000)  # the control: it collapsed a lot
    assert push(strong) is not None

    elsewhere = MetadataHub(InProcessBackend())
    _measured(elsewhere, "another-aggregate", groups=990, rows=1000)  # not this one's
    assert push(elsewhere) is not None


def test_only_grouped_aggregates_unreduced_by_a_join_filter_measure_a_reduction():
    from batcher.kyber.measured_selectivity import measured_group_reductions
    from batcher.metadata import MetadataHub
    from batcher.metadata.backends.in_process import InProcessBackend

    hub = MetadataHub(InProcessBackend())
    _measured(hub, "grouped", groups=10, rows=1000)
    _measured(hub, "global", groups=1, rows=1000)  # one output row says nothing of grouping
    _measured(hub, "filtered", groups=10, rows=1000, runtime_filtered=True)
    _measured(hub, "a-filter", groups=10, rows=1000, kind="filter")
    assert measured_group_reductions(hub) == {"grouped": 0.01}


def _wide_emp():
    """1,000 rows over 100 departments — a 10x reduction, enough to clear the ratio gate."""
    dept = [i % 100 for i in range(1000)]
    return bt.from_pydict({"dept_id": dept, "sal": list(range(len(dept)))})


def _one_dept():
    """A single department — so the join keeps ~1/100th of the left side."""
    return bt.from_pydict({"dept_id": [7], "name": ["eng"]})


def test_a_more_selective_join_vetoes_the_push():
    """The ratio gate is blind to what the join does with the side it shrank.

    `_reduces_enough` prices the push only against the input it reduces, so a large ratio
    over a huge table sails through even when the join downstream is the far stronger
    reducer. Pre-aggregating in front of one is pure added work: the group-by still reads
    every source row, and the join then emits fewer rows than the group-by produced.

    This is TPC-H Q17 in miniature. There, lineitem pre-aggregated 6,001,215 rows to 201,152
    groups — 29.8x, comfortably past the gate — to feed a join against 195 filtered parts
    whose output was 5,514 rows, and the query went 12 ms -> 242 ms. Here 1,000 rows reduce
    10x to 100 groups to feed a join that emits ~10.
    """
    ds = _wide_emp().join(_one_dept(), on="dept_id").group_by("name").agg(top=col("sal").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 100.0})) is None


def test_a_fanning_join_still_pushes():
    """The veto must not fire when the join preserves rows — the classic eager-aggregation win.

    Same reduction as the vetoed case above; the only difference is that every left row finds
    a match, so the join's output is far larger than the pre-aggregate's and the push pays.
    Without this, the guard above would be indistinguishable from disabling the rule.
    """
    dept = bt.from_pydict({"dept_id": list(range(100)), "name": [f"d{i}" for i in range(100)]})
    ds = _wide_emp().join(dept, on="dept_id").group_by("name").agg(top=col("sal").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 100.0})) is not None


def test_a_global_aggregate_over_a_non_amplifying_join_does_not_push():
    """The gate that measurement added: an ungrouped aggregate has nothing to gain here.

    Every other case in this file groups above the join, so the outer aggregate builds a hash
    table either way and the only question is which input it reads. A **global** aggregate does
    not: without the push it is a streaming reduction with `O(1)` state, the cheapest thing the
    engine can do. Pushing replaces it with a *grouped* hash aggregate over the same rows, and
    the join it shrinks emits no more rows than it reads, so nothing downstream is saved.

    Measured on H2O `x JOIN medium USING (id2)` — 10 M probe rows against a unique 10,000-row
    build side, a ~1000x reduction that clears every other gate by two orders of magnitude:
    `sum(v1)` took **20.3 ms pushed against 9.1 ms not pushed**, and `min(v1)` 21.0 against 9.8.
    """
    ds = _emp().join(_dept(), on="dept_id").agg(top=col("sal").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is None


def test_a_global_aggregate_over_an_amplifying_join_still_pushes():
    """And the veto must not become "never push for a global aggregate".

    When the join *duplicates* the side being pre-aggregated, collapsing rows before the
    multiplication is the classic eager-aggregation win and it applies to an ungrouped
    aggregate exactly as it does to a grouped one. The only difference from the case above is
    that the right side holds many rows per key, so the join emits far more rows than it reads.
    """
    dept = bt.from_pydict({"dept_id": [1, 2, 3] * 20, "name": [f"d{i}" for i in range(60)]})
    ds = _emp().join(dept, on="dept_id").agg(top=col("sal").max())
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is not None


def test_the_grouped_push_is_untouched_by_the_global_gate():
    """The gate keys on the *outer* aggregate having no group keys, so grouped plans are unchanged.

    Pinned separately because the veto reads `node.group_keys` and a future refactor that lost
    that condition would silently disable the rule on its main shape rather than fail loudly.
    """
    ds = _grouped_max()
    assert eager_aggregation(ds._plan, _ctx(ds, ndv={"dept_id": 3.0})) is not None
