"""Per-source statistics collection for the conductor.

The conductor collects each bound source's `SourceStatistics` at plan-build time and
threads it into Kyber's estimator (zone-map pruning, cardinality). This module owns that
collection — the session cache keyed by data-stable source identity, the resident-source
fast path that skips the O(rows) zone-map scan when the plan carries no predicate to use
it, and the write-side persistence that lets a footerless format read back exact stats it
was written with.

It lives in `api` (like `orchestration`, which re-exports the public names) because it
composes `io` (source statistics), `metadata` (the persisted-stats store), and `core`
(sketching a written result) — the conductor's privilege. Split out of `orchestration` so
each stays within the module-size budget; the import path is preserved by re-export.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import pyarrow as pa

from batcher._internal.logging import note_suppressed
from batcher._internal.native import engine
from batcher.io.source import Source
from batcher.plan.ir_tags import RUNNING_AGGREGATES
from batcher.plan.types import logical_bytes

if TYPE_CHECKING:
    from batcher.metadata.hub import MetadataHub
    from batcher.plan.logical import LogicalPlan

__all__ = [
    "build_estimator",
    "collect_source_stats",
    "column_bounds_needed",
    "invalidate_source_stats",
    "persist_written_source_stats",
    "planning_source_stats",
    "with_exact_join_keys",
]

#: The aggregate functions whose *input column's* statistics a rule reads, and therefore the only
#: ones whose input is worth fetching. Each has a named consumer:
#:
#:   `min`/`max`  -> `global_min_max_from_exact_bounds` (the bound *is* the answer) and
#:                   `min_max_of_constant_column`;
#:   `sum`/`mean` -> `sum_of_constant_column` / `mean_of_constant_column`, which need min == max;
#:   `count`      -> `count_of_non_null_column`, which turns `count(x)` into `count(*)` once the
#:                   column's null count is known to be an exact zero.
#:
#: Kept to that list on purpose rather than "every aggregate" — see `column_bounds_needed`, where
#: fetching a column for one aggregate was found to change what an `approx_*` terminal on the *same*
#: column returns.

# Session cache of per-source statistics, keyed by source identity (see collect_source_stats).
_SOURCE_STATS_CACHE: dict[str, object] = {}

# Per-instance memo of the *narrowed* resident view (`_resident_subset_stats`), keyed by the
# source object itself and, within it, by the exact set of columns whose bounds were asked for.
#
# The shared `_SOURCE_STATS_CACHE` above deliberately excludes resident sources, because an
# in-memory `identity()` is shape-based and two different relations of the same shape collide
# on it. Keying on the *object* has no such failure mode: an `InMemorySource` holds a fixed
# list of Arrow batches from construction, so its statistics cannot change, and two distinct
# relations are two distinct keys however alike their schemas are. The nested key is the
# requested column set, which preserves the property the un-memoized version had — a later
# query needing a *different* column's bounds still computes them.
#
# It is weak-keyed so an entry dies with its source; a benchmark or a notebook that builds a
# relation per iteration must not accumulate their statistics forever.
#
# The "keyed on the object" argument rests on the lookup being by *identity*, and a
# `WeakKeyDictionary` looks up by `==`. That is identity here because no source class defines
# `__eq__` (`InMemorySource` is the only `resident` one and does not), so the default
# identity comparison applies. A source that gave itself value equality would silently make
# two relations share an entry — which for zone-map bounds is a wrong answer, not a slow plan.
#
# What it removes is quadratic in the wrong variable. The view is rebuilt on every `collect()`,
# and building it costs one `ColumnStat` per column of the *source* — not per column the query
# reads. On ClickBench's 105-column `hits` that is 105 objects per query, then re-digested by
# the plan cache and re-derived by the estimator, for a query naming one column.
_RESIDENT_SUBSET_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

# Per-source memo of `with_exact_join_keys`' output, keyed by the join-key set and valid only
# for the very statistics object it was computed from (see `_exact_keys_memoized`).
_EXACT_KEYS_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def build_estimator(
    sources: list[Source], hub: MetadataHub | None, plan: LogicalPlan | None = None
):
    """A `CardinalityEstimator` configured exactly as the optimizer configures its own.

    Anything in the conductor that wants to *reason* about a plan's size before executing
    it — the adaptive gate, the common-subplan analysis — has to read the same numbers
    Kyber will plan with, or it is deciding against a different query than the one that
    runs. That means the same learned corrections, the same cardinality config, and the
    same per-source statistics, which is three couplings and exactly the kind of thing
    that drifts when it is spelled out twice.

    Given the `plan` it will estimate, a fresh in-memory source bounds only the columns that
    plan reads (`required_columns_per_source`): four of lineitem's sixteen for a `CUBE` over it,
    each bounds pass ~46 ms at 10M rows. The estimator consults no other column, so its
    estimates are those of the full collection. Narrowing further, to the columns
    `column_bounds_needed` names, is not equivalent: it leaves a `DISTINCT`'s columns unbounded,
    which moves its estimated rows, and it ran TPC-DS q87 and q73 10-13% slower at sf1.
    Without a plan it bounds every column.

    Args:
        sources: The plan's bound inputs.
        hub: The metadata hub, or `None` for a cold estimator with no learned corrections.
        plan: The plan the estimator will be asked about, when the caller has it.

    Returns:
        The estimator, ready to `estimate(node)`.
    """
    from batcher.config import active_config
    from batcher.kyber import load_learned_stats, required_columns_per_source
    from batcher.kyber.cardinality import CardinalityEstimator

    cfg = active_config()
    learned = load_learned_stats(hub) if hub is not None else {}
    read = None if plan is None else set().union(*required_columns_per_source(plan).values())
    stats = collect_source_stats(sources, hub, need_columns=read)
    return CardinalityEstimator(sources, learned, cfg.optimizer.cardinality, source_stats=stats)


def collect_source_stats(
    sources: list[Source], hub: MetadataHub | None, *, need_columns: set[str] | None = None
) -> list:
    """Per-source `SourceStatistics`, from the source itself or the metadata cache.

    A source's own `statistics()` (footer/manifest/catalog) is authoritative for
    the file as it exists now. When a source declares none (a footerless CSV/JSON),
    fall back to statistics Batcher persisted when it *wrote* that path — but marked
    advisory (`exact_rows=False`), since the file may have changed since: cached
    stats sharpen cost and cardinality, they never answer an exact `count()`.

    A **resident** (in-memory) source has no footer, so its `statistics()` *scans every
    row* to build the per-column min/max zone maps (~46 ms at 10M rows, per column — the
    single biggest cost of a fresh-source query). Those bounds only feed predicate pruning
    and range-selectivity, so `need_columns` (the column names whose bounds the plan can
    actually use — see `column_bounds_needed`) restricts the scan to exactly those: an
    empty set keeps only the cheap exact row count, and a small set over a wide relation
    scans a handful of columns instead of all of them. `None` (the default, for callers
    that cannot narrow it) keeps the full scan. Column NDV, which join ordering uses, is
    learned separately and lazily (`seed_column_ndv`), so it is unaffected. File sources
    always take the full path — their footer stats are already cheap.
    """

    from batcher.io.source import source_statistics

    out = []
    for s in sources:
        # Footer/manifest statistics are stable for a source's (immutable) file set, but a
        # source's `statistics()` re-reads + re-processes every row-group footer on each
        # call — ~9s for a 100-file TPC-H sf100 read, paid PER QUERY and dwarfing the actual
        # distributed run. Memoize by source identity for the session. The memo is only
        # sound while the path's contents do not change: a column's min/max is a zone map
        # the optimizer uses to prune predicates and join sides, so a *stale* entry yields a
        # wrong answer, not merely a slower plan. `invalidate_source_stats` drops the entry
        # whenever Batcher rewrites the path. Sources without an identity are not cached.
        # In-memory `identity()` is only shape-based, so different data collides; keep its
        # stats out of the shared cache (it self-memoizes). File identities are data-stable.
        stable = getattr(s, "stable_stats_identity", True)
        ident = _source_identity(s)
        # The memo key carries the source's content *version*, not just its identity.
        # Keyed on identity alone it survives the path being rewritten — and this memo
        # holds zone maps, so a stale entry prunes against bounds the data no longer has
        # and returns wrong rows rather than a slow plan. `invalidate_source_stats` covers
        # Batcher's own writes; nothing covered an external writer, which is the ordinary
        # case (the upstream job, a Spark run, a compaction). A source that cannot supply
        # a version cheaply keeps the identity-only key it had before.
        key = _cache_key(s, ident)
        if stable and key and key in _SOURCE_STATS_CACHE:
            out.append(_SOURCE_STATS_CACHE[key])
            continue
        narrowed = _resident_subset_stats(s, need_columns) if need_columns is not None else None
        if narrowed is not None:
            # A row-count + only-needed-columns view; not cached, so a later query needing
            # a different column's bounds on the same source still computes them.
            out.append(narrowed)
            continue
        stats = source_statistics(s)
        if hub is not None:
            stats = _with_persisted(stats, hub, ident, key)
        if stable and key:
            _SOURCE_STATS_CACHE[key] = stats
        out.append(stats)
    return out


#: Column facets a connector's own `statistics()` can never supply, so a persisted entry is
#: the only place they can come from. Deliberately *not* `min`/`max`/`null_count`/row
#: counts: the live source is authoritative for those, and blending a remembered bound into
#: a footer-derived one would let a stale extreme decide a prune.
_PERSISTED_ONLY_FACETS = ("ndv", "bloom", "mcv", "quantiles", "avg_bytes")


def _with_persisted(stats, hub: MetadataHub, identity: str, key: str | None):
    """`stats`, enriched with the facets Batcher remembered from writing this path.

    Two things reach the optimizer only this way, and until the merge below neither
    reached it at all:

    * the **membership bloom** (`optimizer.build_bloom_index`), which is the one index that
      can refute a point lookup *inside* `[min, max]` — the case a zone map is blind to;
    * a measured **distinct count** for a footerless format, which no CSV or JSON header
      carries and which join ordering degrades to `max(|L|, |R|)` without.

    They were stranded by a fallback that only fired when the source declared *nothing*:
    ``if stats is None``. That was true when only Parquet and ORC implemented
    `statistics()`, and stopped being true when the `FileSource` base gained a generic one —
    every file source now declares at least a byte size, so the branch became unreachable
    and the persisted entry was never read again for any format. Nothing failed; the index
    was simply built on every write and consulted on none.

    Merging rather than substituting is what fixes it: the live statistics stay
    authoritative for everything they know (row count, byte size, bounds, null counts,
    ordering), and the persisted entry contributes only `_PERSISTED_ONLY_FACETS`, for
    columns it has and the live statistics do not.

    **The merge is version-gated and the fallback is not**, which is the asymmetry to keep.
    A bloom is consulted to *prove absence*, so a bloom describing a previous version of the
    path deletes rows that exist — a wrong answer, not a slow plan. `key` carries the
    source's content version (`_cache_key`), so requiring the entry to have been saved under
    that exact version makes a stale index simply invisible. The no-statistics fallback
    keeps its old unversioned behaviour because what it yields there is marked
    `exact_rows=False` and informs cost only.
    """
    from dataclasses import replace

    from batcher.metadata.source_stats_store import load_source_stats
    from batcher.plan.stats import Provenance

    if stats is None:
        cached = load_source_stats(hub, identity)
        return replace(cached, exact_rows=False) if cached is not None else None
    if key is None or "@" not in key:
        return stats  # no content version to pin the entry to → nothing safe to merge
    remembered = load_source_stats(hub, identity, require_version=key.rsplit("@", 1)[1])
    if remembered is None or not remembered.columns:
        return stats
    merged = dict(stats.columns)
    changed = False
    for name, extra in remembered.columns.items():
        live = merged.get(name)
        fill = {
            facet: getattr(extra, facet)
            for facet in _PERSISTED_ONLY_FACETS
            if getattr(extra, facet) is not None and (live is None or getattr(live, facet) is None)
        }
        if not fill:
            continue
        # A remembered distinct count is an HLL estimate whatever the live bundle's tag
        # says, so it carries its own SKETCH tag and can never answer a `count_distinct`.
        if "ndv" in fill:
            fill["ndv_provenance"] = Provenance.SKETCH
        merged[name] = replace(live, **fill) if live is not None else replace(extra, **fill)
        changed = True
    return replace(stats, columns=merged) if changed else stats


def _resident_subset_stats(source: Source, need_columns: set[str]):
    """Row-count + bounds-for-`need_columns`-only `SourceStatistics` for a resident source.

    Returns `None` — so the caller takes the full `statistics()` path — for a non-resident
    source, one without a cheap row count, or one that cannot compute per-column bounds on
    demand (no `column_bounds`). A resident source computes the exact row count (cheap) and
    the min/max of only the requested columns, skipping the O(rows) pass over every other
    column that the plan's predicates never read.

    What is narrowed away is the **bounds pass**, not the column. Every other column still
    reports the facts Arrow already knows — its null count and its average width — because
    those are buffer-field reads, not a scan. Narrowing them away too meant a plan whose
    predicates name no columns at all, a `group_by` or a plain scan, received no column
    statistics whatsoever and priced every row from a type prior: a `group_by` over a column
    of 2 KB documents was sized at the 36-byte string prior, 56x under, while the identical
    source under a `filter` reported the true width.

    The result is memoized per (source instance, requested column set) — see
    `_RESIDENT_SUBSET_CACHE` for why that is sound where the identity-keyed session cache is
    not, and for the per-query cost it removes on a wide relation.
    """
    if not getattr(source, "resident", False):
        return None
    row_count = getattr(source, "row_count", None)
    if not callable(row_count):
        return None
    # Per-instance memo (`_RESIDENT_SUBSET_CACHE`): the answer is a pure function of the
    # source's fixed batches and the requested column set, so recomputing it once per
    # `collect()` rebuilds an object identical to the one it just discarded.
    memo_key = frozenset(need_columns)
    try:
        by_columns = _RESIDENT_SUBSET_CACHE.setdefault(source, {})
    except TypeError:  # not weak-referenceable — compute it every time, as before
        by_columns = None
    if by_columns is not None and memo_key in by_columns:
        return by_columns[memo_key]
    rc = row_count()
    if rc is None:
        return None
    from batcher.plan.source_stats import SourceStatistics

    column_bounds = getattr(source, "column_bounds", None)
    if need_columns and not callable(column_bounds):
        return None  # can't narrow — let the caller take the full path
    have = set(source.schema().names) if hasattr(source, "schema") else set()
    columns = {}
    for name in need_columns & have:
        stat = column_bounds(name)
        if stat is not None:
            columns[name] = stat
    cheap_stat = getattr(source, "column_cheap_stat", None)
    if callable(cheap_stat):
        for name in have - columns.keys():
            stat = cheap_stat(name)
            if stat is not None:
                columns[name] = stat
    # Only among the columns with bounds: the estimator narrows one ascending column's range
    # from another's (`kyber.stats.comonotone`), which needs both ranges.
    ascending_of = getattr(source, "column_ascending", None)
    ascending = (
        tuple(
            sorted(
                n
                for n in need_columns & have
                if n in columns and columns[n].min is not None and ascending_of(n)
            )
        )
        if callable(ascending_of)
        else ()
    )
    stats = SourceStatistics(row_count=rc, columns=columns, ascending=ascending)
    if by_columns is not None:
        by_columns[memo_key] = stats
    return stats


#: The largest in-memory relation whose integer join keys are counted exactly before planning.
#: A count is one hash pass (~4 ns a row) memoized on the immutable source, so it is paid once
#: per relation, never per query; the cap keeps a first query over a fact table from paying
#: it for a key that is almost never unique there (`l_orderkey`, `ss_customer_sk`).
_EXACT_KEY_MAX_ROWS = 4_000_000


def planning_source_stats(
    sources: list[Source], hub: MetadataHub | None, plan: LogicalPlan, collected: list | None = None
) -> list:
    """The per-source statistics Kyber plans `plan` with: bounds it can use, exact join keys.

    One definition for the two places that plan a query, execution and `explain`, so the
    plan `explain` shows is the plan that runs.

    Args:
        sources: The plan's bound sources.
        hub: The metadata hub, or None.
        plan: The plan about to be optimized.
        collected: Statistics a caller already collected for these sources, reused as-is.

    Returns:
        The statistics, index-aligned with `sources`.
    """
    if collected is None:
        collected = collect_source_stats(sources, hub, need_columns=column_bounds_needed(plan))
    return with_exact_join_keys(sources, collected, plan)


def with_exact_join_keys(sources: list[Source], stats: list, plan: LogicalPlan) -> list:
    """`stats`, with an EXACT distinct count for each in-memory source's integer join keys.

    A key's *uniqueness* is what licenses the additive aggregate rewrites — pushing a `SUM`
    below a join (`kyber.rules.agg_pushdown.pre_aggregation_through_join`) is correct only when
    the other side matches each partial row once — and uniqueness must be proven, never
    estimated: an HLL count overshoots near the row count and once turned a non-unique key
    into a "proof" that halved a `SUM`. An immutable in-memory relation can prove it by
    counting, so this counts: only integer columns a join names, only below
    `_EXACT_KEY_MAX_ROWS`, and memoized on the source (`InMemorySource.column_ndv`). A file
    source, an ephemeral stage intermediate, and a column that already carries an exact count
    are left as they are.

    Measured on TPC-DS q4's `year_total` branch at sf1: the rewrite it enables groups the fact
    join by `(ss_customer_sk, d_year)` before `customer`'s seven string attributes are gathered
    and row-encoded, 96 ms -> 69 ms a branch.

    Args:
        sources: The plan's bound sources.
        stats: Their `SourceStatistics`, index-aligned with `sources`.
        plan: The plan whose join keys are counted.

    Returns:
        A new statistics list; `stats` is not mutated.
    """
    from batcher.io.source import InMemorySource
    from batcher.plan.logical.base import memoize_by_content

    keys = memoize_by_content(plan, "join_key_base_columns", _join_key_base_columns)
    if not keys:
        return stats
    out = list(stats)
    for i, (src, st) in enumerate(zip(sources, stats, strict=False)):
        if st is None or not isinstance(src, InMemorySource) or getattr(src, "ephemeral", False):
            continue
        if not st.row_count or st.row_count > _EXACT_KEY_MAX_ROWS:
            continue
        out[i] = _exact_keys_memoized(src, st, keys)
    return out


def _exact_keys_memoized(src: Source, st, keys: frozenset[str]):
    """`_exact_keys` for one source, the *same object* for the same inputs on every query.

    Identity matters as much as the work saved: the plan cache digests source statistics and
    memoizes that digest by object, so a fresh-but-equal statistics object per query re-digested
    every column on every warm run -- 0.3 -> 1.6 ms of `plan_cache.cache_key` on TPC-DS q92,
    a query that runs in 5 ms.
    """
    try:
        by_input = _EXACT_KEYS_CACHE.setdefault(src, {})
    except TypeError:  # not weak-referenceable
        return _exact_keys(src, st, keys)
    hit = by_input.get(keys)
    if hit is not None and hit[0] is st:
        return hit[1]
    result = _exact_keys(src, st, keys)
    by_input[keys] = (st, result)
    return result


def _exact_keys(src: Source, st, keys: frozenset[str]):
    """`st` with an EXACT `ndv` on each of `keys` that is an integer column of `src`."""
    from dataclasses import replace

    from batcher.plan.stats import ColumnStat, Provenance

    schema = src.schema()
    columns = dict(st.columns)
    for name in keys & set(schema.names):
        have = columns.get(name)
        if have is not None and have.ndv is not None and have.ndv_is_exact:
            continue
        if not pa.types.is_integer(schema.field(name).type):
            continue
        ndv = src.column_ndv(name)
        if ndv is None:
            continue
        base = have if have is not None else ColumnStat(provenance=Provenance.DEFAULT)
        columns[name] = replace(base, ndv=ndv, ndv_provenance=Provenance.EXACT)
    return replace(st, columns=columns) if columns != st.columns else st


def _join_key_base_columns(plan: LogicalPlan) -> frozenset[str]:
    """Every join key of `plan`, resolved through renaming projections to its base column.

    Read off the plan *before* Kyber, where a SQL `FROM a, b WHERE a.k = b.k` is still a cross
    product under a filter, so a `column = column` conjunct counts as a key as well as a
    `Join`'s own keys.
    """
    from batcher.plan.expr_ir import Binary, Col
    from batcher.plan.expr_rewrite.algebra import split_conjuncts
    from batcher.plan.logical import Filter, Join
    from batcher.plan.visitor import NO_BASE, walk_with_base_names

    keys: set[str] = set()
    for node, base in walk_with_base_names(plan):
        if isinstance(node, Join):
            keys.update(base.get(k, k) for k in (*node.left_keys, *node.right_keys))
        elif isinstance(node, Filter):
            for term in split_conjuncts(node.predicate):
                if (
                    isinstance(term, Binary)
                    and term.op == "eq"
                    and isinstance(term.left, Col)
                    and isinstance(term.right, Col)
                ):
                    keys.update(base.get(c.name, c.name) for c in (term.left, term.right))
    keys.discard(NO_BASE)
    return frozenset(keys)


def column_bounds_needed(plan: LogicalPlan) -> set[str]:
    """The column names whose per-column statistics the plan could consume.

    Four kinds of operator read a source's column statistics on the execution path, and every
    one of them must be listed here or the rules that depend on it go quietly blind:

    * a `Filter`, for zone-map pruning, range selectivity, and the sargable transposition that
      needs a column's range to prove its arithmetic cannot wrap — the union of its predicate's
      referenced columns;
    * a **`Join`**, for the disjointness proof. If the two sides' key ranges do not overlap,
      no pair can be equal and an inner/semi join emits nothing — provable from four numbers,
      with neither side read (`join_disjoint_keys_to_empty`, `no_match_join_to_preserved_side`);
    * an **`Aggregate`**, whose global `MIN`/`MAX` *is* an exact bound
      (`global_min_max_from_exact_bounds`) — so the whole scan collapses to a literal — and whose
      group key is droppable when the column is constant (`drop_constant_group_key`), and whose
      `count(x)` becomes `count(*)` once the column has a known-zero null count
      (`count_of_non_null_column`). Only the inputs of the aggregates that read them
      (`RUNNING_AGGREGATES`), deliberately: see the caveat below;
    * a **`Sort`**, whose key is droppable when the column is constant
      (`prune_constant_sort_keys`), when an earlier key is already unique
      (`prune_sort_keys_after_unique_key`), or when the relation holds one row
      (`skip_sort_of_single_row`).

    The join half used to be missing, and the omission was self-concealing: the rules were
    written, tested, and correct, but the bounds they needed were never *fetched*, so on a real
    query they had nothing to reason about and a join whose key ranges provably cannot overlap
    ran a full shuffle. A rule that cannot see is indistinguishable from a rule that is absent.

    The aggregate and sort halves were missing the same way and for longer, with a sharper
    symptom: `SELECT min(x), max(x) FROM t` over a resident relation has *no* filter and *no*
    join, so this returned the empty set, the narrowing then dropped every column's min/max, and
    the rule that exists to answer the query from metadata declined and scanned instead. The
    guard against a fifth recurrence is
    `tests/unit/test_source_stats_needed.py::test_every_metadata_shortcut_still_fires_when_narrowed`,
    which drives each shortcut through the *narrowed* statistics the execution path really passes.

    Computing a column the optimizer does not read only wastes a little footer work; omitting one
    only forgoes an optimization, so a superset is *almost* always right.

    **The one exception, and the reason the aggregate half names only `min`/`max`.** Requesting a
    column's bounds materializes its whole `ColumnStat`, quantile grid included, and the
    `kyber.shortcuts.approx` family answers from a sketch **when one exists** — `None` there means
    "nothing measured yet", not "not provable". So making a sketch available can change what an
    `approx_*` terminal returns: `ds.approx_percentile("x", 50)` over `[1, 2, 3, 4]` falls back to
    exact `2.5` with no grid and answers the grid's `2.0` with one. Both are within that API's
    contract, but which one a query gets should not depend on whether an unrelated rule wanted
    bounds. Requesting every aggregate's input column did exactly that, so this asks only for what
    the consumer above actually reads.

    Memoized on the plan's content (`memoize_by_content`): the conductor asks on every
    execution, and a re-issued query is a new tree with the same answer.
    """
    from batcher.plan.logical.base import memoize_by_content

    return set(memoize_by_content(plan, "column_bounds_needed", _column_bounds_needed))


def _column_bounds_needed(plan: LogicalPlan) -> frozenset[str]:
    """`column_bounds_needed`, uncached."""
    from batcher.plan.expr_ir import Col, referenced_columns
    from batcher.plan.logical import Aggregate, AsofJoin, Filter, Join, Sort
    from batcher.plan.visitor import NO_BASE, walk_with_base_names

    # Names come off the plan and are looked up in a *source's* schema, so each is resolved
    # back through renaming projections first — otherwise every aliased or self-joined table
    # (`date_dim d1, date_dim d2`) contributes names no source carries and all four rules
    # above go blind on it. See `walk_with_base_names`.
    needed: set[str] = set()
    for node, base in walk_with_base_names(plan):
        found: set[str] = set()
        if isinstance(node, Filter):
            found = referenced_columns(node.predicate)
        elif isinstance(node, Join):
            found = set(node.left_keys) | set(node.right_keys)
        elif isinstance(node, AsofJoin):
            # The `on` key is an ordering column (a range bound prunes the right side), and the
            # `by` keys are equi-keys like a hash join's.
            found = {node.left_on, node.right_on} | set(node.left_by) | set(node.right_by)
        elif isinstance(node, Aggregate):
            for key in node.group_keys:
                found |= referenced_columns(key.expr)
            for spec in node.aggregates:
                if spec.agg.func in RUNNING_AGGREGATES and spec.agg.input is not None:
                    found |= referenced_columns(spec.agg.input)
        elif isinstance(node, Sort):
            found = {k.expr.name for k in node.keys if isinstance(k.expr, Col)}
        needed |= {base.get(name, name) for name in found}
    needed.discard(NO_BASE)
    return frozenset(needed)


def invalidate_source_stats(path: str, fmt: str) -> None:
    """Drop the session's cached statistics for a path Batcher has just rewritten.

    A column's min/max is a zone map the optimizer prunes predicates and join sides with,
    and some terminals are answered from statistics without executing — so serving an
    entry that describes a *previous* version of a path yields a wrong answer, not a slow
    plan. Every copy-on-write pattern (`write.merge`, `ds.scd.*`) rewrites a path it reads.

    The cache is keyed by the source's `identity()`, which for a lakehouse table carries a
    version suffix (``delta:/t@7``) — so popping the bare ``fmt:path`` matched nothing and
    this never once fired for one. Every key *for this path* is dropped instead, whatever
    version it names.
    """
    prefix = f"{fmt}:{path}"
    for key in [k for k in _SOURCE_STATS_CACHE if k == prefix or k.startswith(prefix + "@")]:
        _SOURCE_STATS_CACHE.pop(key, None)


def _cache_key(source: Source, identity: str) -> str | None:
    """The memo key for `source`: its identity qualified by its content version.

    A source that cannot version itself keeps the identity-only key here, which is the one
    place that answer differs from the shared result cache's: this memo lives and dies with
    the process, so the worst an unversioned entry can do is be stale for one session,
    where a shared entry would be stale for every later one.
    """
    from batcher.plan.source_stats import content_version

    if not identity:
        return None
    version = content_version(source)
    return identity if version is None else f"{identity}@{version}"


def _source_identity(source: Source) -> str:
    """A source's identity, through the neutral spelling every layer shares.

    Kyber reads back what this writes (a learned read throughput is keyed on it) and the two
    cannot import each other, so the definition lives in `plan` and both call it. Two
    spellings of a key is a store that silently never hits.
    """
    from batcher.plan.source_stats import source_identity

    return source_identity(source)


def _value_bearing_columns_to_redact(table: str, columns: list[str]) -> set[str]:
    """Columns whose *values* must not be persisted into the shared statistics store.

    Some statistics are cardinalities — a row count, a null count, a distinct estimate.
    Those describe the shape of the data and leak nothing about it. Others carry the data:
    `min`/`max` are literally two values out of the column, and a **bloom filter is a
    membership oracle** — holding one for an `ssn` column lets anyone test whether a
    specific SSN is present, without ever reading the table.

    The `MetadataHub` those land in is not necessarily private. Its backends include Redis
    and object storage, which is the whole point (a learned-stats store shared across a
    fleet), so anything written there is readable by everyone with hub access — including
    principals the catalog would never let read the column itself.

    So under an active `security()` block, a column that is masked or invisible to the
    running principal keeps only its cardinalities. Outside one, nothing changes: an
    ungoverned deployment behaves exactly as before.

    Args:
        table: The governed table name — the bare path, which is what `_binding.table_name`
            keys on and what a policy author writes before the table has ever been read.
        columns: The column names about to have statistics persisted.

    Returns:
        The subset of `columns` whose value-bearing statistics must be dropped.
    """
    from batcher.api.security._context import current_security

    context = current_security()
    if context is None:
        return set()
    if not context.catalog.governs(table):
        return set()
    visible = set(context.catalog.visible_columns(table, columns, context.principal))
    redact = {c for c in columns if c not in visible}
    redact |= {
        c for c in columns if context.catalog.mask_for(table, c, context.principal) is not None
    }
    return redact


def persist_written_source_stats(table: pa.Table, path: str, fmt: str) -> None:
    """Persist a freshly-written result's statistics for a future read of `path`.

    Keyed by the read-side identity (`<fmt>:<path>`), so a later `read.<fmt>(path)`
    over a footerless format still finds an exact row count and per-column distinct
    estimates. Best-effort; never breaks a write.

    The **content version** of what was just written is recorded alongside, because the
    reader's merge (`_with_persisted`) requires one before it will trust a membership
    bloom: an index describing a previous version of a path proves the absence of values
    that are now present, which deletes rows. Recording it here is what makes the entry
    usable at all — an entry with no version is readable but can only serve the weaker,
    cost-only fallback.

    Value-bearing statistics for governed columns are dropped first — see
    `_value_bearing_columns_to_redact`.
    """
    from batcher import core
    from batcher.metadata.source_stats_store import save_source_stats
    from batcher.plan.source_stats import SourceStatistics
    from batcher.plan.stats import ColumnStat, Provenance

    try:
        from batcher.config import active_config

        cols = table.schema.names
        # Distinct counts only: they are all this records. `column_statistics` also builds a
        # KLL quantile sketch per column, ~7x the HLL's cost, over every row written, and its
        # quantiles and widths were discarded here. Profiled on Anyscale, writing seven
        # `lineitem` columns spent about a third of its CPU in those sketches. The HLL is the
        # same one, so the counts are bit-identical.
        ndv = core.column_ndv(table.to_batches(), cols)
        index_on = active_config().optimizer.build_bloom_index
        blooms = _build_bloom_index(table, cols) if index_on else {}
        # A bloom over a governed column is a membership oracle for its values, so it must
        # not reach a shared statistics store. The distinct *count* is a cardinality and
        # stays — the optimizer still gets to order joins on this table.
        redacted = _value_bearing_columns_to_redact(path, list(cols))
        columns = {
            name: ColumnStat(
                ndv=float(ndv[name]) if ndv.get(name) else None,
                provenance=Provenance.SKETCH,
                bloom=None if name in redacted else blooms.get(name),
            )
            for name in cols
            if ndv.get(name) or (blooms.get(name) and name not in redacted)
        }
        stats = SourceStatistics(
            row_count=table.num_rows,
            byte_size=logical_bytes(table),
            columns=columns,
            exact_rows=True,
        )
        save_source_stats(
            core.default_hub(), f"{fmt}:{path}", stats, version=_written_version(path)
        )
    except Exception as exc:  # pragma: no cover - persistence must never break a write
        note_suppressed("api", "persist source statistics", exc)


def _written_version(path: str) -> str | None:
    """The content version of what was just written to `path`, as the reader will see it.

    Computed through `files_version`, the same function `FileSource.stats_version` calls, so
    the token the writer stores is the token the reader compares against by construction
    rather than by two implementations agreeing. `path` is a single file here — this is only
    reached on the single-file write branch, the partitioned one writing many — so the
    one-element listing is the whole relation.

    A path that cannot be identified yields None, and the entry is then saved without a
    version, which makes it unusable for the merge and leaves it serving cost only.
    """
    try:
        from batcher.io.filesystem import resolve_filesystem
        from batcher.io.stats.file_identity import files_version

        return files_version([path], resolve_filesystem(path))
    except Exception:
        return None


def _build_bloom_index(table: pa.Table, cols: list[str]) -> dict[str, bytes]:
    """A per-column membership bloom for each indexable (int/text) column — the
    data-skipping index `zonemap_prune_filter` consults for equality/`IN`. Built in
    Rust over the result already in memory; unindexable columns yield no entry."""
    nat = engine()
    batches = table.to_batches()
    out: dict[str, bytes] = {}
    for i, name in enumerate(cols):
        bloom = nat.build_column_bloom(batches, i, max(1, table.num_rows))
        if bloom is not None:
            out[name] = bloom
    return out
