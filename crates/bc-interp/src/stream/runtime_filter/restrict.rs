//! Restrict one join's build side to another build side's key set before it is hashed.
//!
//! A build row whose key no probe row can carry is dead weight in the hash table. When two joins
//! on one probe spine constrain the same probe value, the build side of one can drop the rows the
//! other's keys refute before it is prepared; see [`restrict_builds`] for when that holds.

use std::sync::Arc;

use arrow::array::RecordBatch;
use bc_ir::{JoinType, RelOp};
use bc_runtime::join::KeyFilter;

use super::{build_column, sink_target, switch, Gauge, PendingFilter, SourceRows, Switch};

/// A join on the probe spine, seen by [`restrict_builds`] before any build side is prepared.
pub(crate) struct SpineJoin<'a> {
    /// The join's probe (left) input.
    pub(crate) probe: &'a RelOp,
    /// The join's build (right) input.
    pub(crate) build: &'a RelOp,
    pub(crate) left_keys: &'a [String],
    pub(crate) right_keys: &'a [String],
    pub(crate) join_type: JoinType,
}

/// One build side restricted to another's key set before it is hashed (see [`restrict_builds`]).
pub(crate) struct BuildRestriction {
    /// The index, in the list handed to [`restrict_builds`], of the build whose keys restrict.
    pub(crate) provider: usize,
    /// The provider's own build-side key column.
    pub(crate) provider_key: String,
    /// The restricted build side's key column the provider's keys are tested against.
    pub(crate) column: String,
}

impl BuildRestriction {
    /// The provider's key set, digested, as a filter over the restricted build's `column`.
    ///
    /// `None` when the provider's key column is not a selective `Int64` set (see
    /// [`KeyFilter::build_once`]): the build side is then prepared unrestricted, which is always
    /// correct.
    pub(crate) fn digest(&self, provider_side: &RecordBatch) -> Option<PendingFilter> {
        let col = provider_side.column_by_name(&self.provider_key)?;
        let filter = KeyFilter::build_once(col)?;
        Some(PendingFilter {
            column: self.column.clone(),
            filter: Arc::new(filter),
            gauge: Gauge::default(),
            force: switch() == Switch::Force,
        })
    }
}

/// Build rows a build side must scan before it is worth delaying behind another one.
const MIN_RESTRICTED_BUILD_ROWS: usize = 16 * bc_arrow::DEFAULT_MORSEL_ROWS;

/// How many times larger than its provider a build side must scan to be restricted by it.
const MIN_RESTRICTED_PER_PROVIDER_ROW: usize = 4;

/// Which of a spine's build sides to restrict to another build side's key set before hashing.
///
/// Two joins on one probe spine whose probe keys trace to **the same column of the same node**
/// (by [`sink_target`]) test one value per probe row against two key sets, and an `Inner` or
/// `Semi` join keeps a probe row only if its value is in both. So a build row whose key is
/// absent from the *other* join's key set can only ever match probe rows the other join drops:
/// it is dead weight in the hash table, and removing it before the table is built changes no
/// answer. [`sink_target`]'s own argument is what makes the trace sound — it crosses only nodes
/// that neither recompute the column nor make one row's fate depend on another's — so it holds
/// whichever of the two joins sits higher on the spine.
///
/// TPC-H q9 is the shape this exists for. `lineitem` probes the 5% of `part` named "green" on
/// `l_partkey`, then all of `partsupp` on `(l_partkey, l_suppkey)`: 800M `partsupp` rows at
/// sf1000 hashed into a table whose rows outside those parts can never be reached. Restricted by
/// the `part` key set it is ~43M rows. At sf1000 the unrestricted builds were 78 GB against a
/// 65 GB envelope; the plan was refused and run in passes, then killed.
///
/// A probe key can also be one that a lower join on the spine takes from its build rows
/// ([`build_column`]). It then holds only values that build side holds in that column, which
/// restricts in the same way. TPC-H q5 is that shape: its join on `(c_custkey, c_nationkey)`
/// probes with an `s_nationkey` carried up from the `supplier ⋈ nation ⋈ region` build, whose
/// 199,889 rows at sf100 hold the five nations of ASIA, so the 15M-row `customer` build needs
/// only the fifth of its rows in those nations.
///
/// The cost is ordering: a restricted build waits for its provider instead of being prepared
/// beside it. So only a build side that scans [`MIN_RESTRICTED_PER_PROVIDER_ROW`] times its
/// provider's rows, and at least [`MIN_RESTRICTED_BUILD_ROWS`], is delayed; scanned rows are an
/// upper bound known before anything runs, the only size available here. The one exception is a
/// larger build restricting a smaller one on a column it hands up ([`restrict_by_larger`]). A
/// provider is never itself restricted, so the delay is one level deep. A build side may be
/// restricted by several providers at once.
pub(crate) fn restrict_builds(
    joins: &[SpineJoin<'_>],
    sources: &[Vec<RecordBatch>],
) -> Vec<Vec<BuildRestriction>> {
    let mut out: Vec<Vec<BuildRestriction>> = joins.iter().map(|_| Vec::new()).collect();
    let switch = switch();
    if switch == Switch::Off || joins.len() < 2 {
        return out;
    }
    let force = switch == Switch::Force;
    let rows = SourceRows {
        sources,
        driving: None,
        meter: None,
        force,
    };
    let traced: Vec<Vec<Option<(&RelOp, String)>>> = joins
        .iter()
        .map(|j| {
            j.left_keys
                .iter()
                .map(|k| {
                    matches!(j.join_type, JoinType::Inner | JoinType::Semi)
                        .then(|| sink_target(j.probe, k))
                })
                .collect()
        })
        .collect();
    let size: Vec<usize> = joins.iter().map(|j| rows.scanned(j.build)).collect();
    let mut order: Vec<usize> = (0..joins.len()).collect();
    order.sort_by_key(|&i| (size[i], i));
    for (rank, &t) in order.iter().enumerate() {
        if !force && size[t] < MIN_RESTRICTED_BUILD_ROWS {
            continue;
        }
        // Only a smaller build provides, and one that is not itself restricted: ascending order
        // means a provider's own restriction, if any, was already decided. *Every* such build
        // provides, not the first: which key set is selective is not knowable until it is built.
        // TPC-H q9's `partsupp` shares a probe column with both `supplier` (every key kept) and
        // the green `part` rows (one in twenty), and the smaller of the two is `supplier`.
        // `apply` runs the filters most selective first and copies only for one that removes
        // enough, so a provider that removes nothing costs a mask, not a copy.
        let restrictions: Vec<BuildRestriction> = order[..rank]
            .iter()
            .filter(|&&f| out[f].is_empty())
            .filter(|&&f| {
                force || size[f].saturating_mul(MIN_RESTRICTED_PER_PROVIDER_ROW) <= size[t]
            })
            .filter_map(|&f| shared_key(joins, &traced, f, t))
            .collect();
        out[t] = restrictions;
    }
    restrict_by_larger(joins, &traced, &order, &size, force, &mut out);
    out
}

/// Let a *larger* build restrict a smaller one, on a column it hands up the spine only
/// ([`handed_up_key`]), where neither already takes part in a restriction.
///
/// [`restrict_builds`] lets only a smaller build provide: a large key set seldom refutes much of a
/// small build, so waiting for it rarely pays. A column handed up the spine is the exception,
/// because the larger build is often a dimension already reduced by a join of its own. TPC-H q5,
/// planned with `customer` joined to `nation` first, probes the 1M-row `supplier` build with a
/// `c_nationkey` carried up from the `customer ⋈ nation ⋈ region` build, which scans 15M rows and
/// holds five nations. Unrestricted, `supplier`'s keys refute no `lineitem` row and the scan
/// emitted 91M rows at sf100; restricted, its runtime filter keeps a fifth of them.
///
/// That filter is on `l_suppkey`, a key whose values do not come from the larger build, and only a
/// build with such a key is restricted here. One keyed on the handed-up column alone gains a
/// smaller hash table and nothing at the scan: TPC-H q10's `customer`, keyed on an `o_custkey`
/// handed up from the larger `orders` build, ran 5% slower at sf100 restricted.
///
/// What it costs is the smaller build's own preparation, moved to after the larger one's. A build
/// that already provides is never restricted here, and a build restricted here never provides, so
/// the delay stays one level deep.
fn restrict_by_larger(
    joins: &[SpineJoin<'_>],
    traced: &[Vec<Option<(&RelOp, String)>>],
    order: &[usize],
    size: &[usize],
    force: bool,
    out: &mut [Vec<BuildRestriction>],
) {
    let mut provides = vec![false; joins.len()];
    for restriction in out.iter().flatten() {
        provides[restriction.provider] = true;
    }
    for (rank, &t) in order.iter().enumerate() {
        if !out[t].is_empty() || provides[t] || (!force && size[t] < MIN_RESTRICTED_BUILD_ROWS) {
            continue;
        }
        let restrictions: Vec<BuildRestriction> = order[rank + 1..]
            .iter()
            .filter(|&&f| out[f].is_empty())
            .filter(|&&f| {
                let (probe, build) = (joins[t].probe, joins[f].build);
                (joins[t].left_keys.iter()).any(|k| build_column(probe, k, build).is_none())
            })
            .filter_map(|&f| handed_up_key(joins, traced, f, t))
            .collect();
        for restriction in &restrictions {
            provides[restriction.provider] = true;
        }
        out[t] = restrictions;
    }
}

/// The first key position of join `t` traced to the same node and column as one of join `f`'s,
/// or, failing that, the first whose value an inner join on `t`'s probe side takes from `f`'s
/// build rows ([`build_column`]).
fn shared_key(
    joins: &[SpineJoin<'_>],
    traced: &[Vec<Option<(&RelOp, String)>>],
    f: usize,
    t: usize,
) -> Option<BuildRestriction> {
    for (j, tt) in traced[t].iter().enumerate() {
        let Some((t_node, t_col)) = tt else { continue };
        for (i, ft) in traced[f].iter().enumerate() {
            let Some((f_node, f_col)) = ft else { continue };
            if std::ptr::eq(*t_node, *f_node) && t_col == f_col {
                return Some(BuildRestriction {
                    provider: f,
                    provider_key: joins[f].right_keys[i].clone(),
                    column: joins[t].right_keys[j].clone(),
                });
            }
        }
    }
    handed_up_key(joins, traced, f, t)
}

/// The first key position of reducible join `t` whose value an inner join on its probe side takes
/// from `f`'s build rows ([`build_column`]), as a restriction by that column.
fn handed_up_key(
    joins: &[SpineJoin<'_>],
    traced: &[Vec<Option<(&RelOp, String)>>],
    f: usize,
    t: usize,
) -> Option<BuildRestriction> {
    // `None` in `traced` marks a join that may not be reduced, so `t` must not be here either.
    for (j, key) in joins[t].left_keys.iter().enumerate() {
        if traced[t][j].is_none() {
            continue;
        }
        if let Some(provider_key) = build_column(joins[t].probe, key, joins[f].build) {
            return Some(BuildRestriction {
                provider: f,
                provider_key,
                column: joins[t].right_keys[j].clone(),
            });
        }
    }
    None
}
