"""Known semantic differences between two engines — recorded, cited, and never hidden.

The correctness gate compares Batcher against a reference engine and calls any difference
``FAILED``. That is the right default and it is not the whole truth: **a divergence from
DuckDB is evidence about the pair, not about Batcher.** Four cases established that in a
single day of auditing, and they point in three different directions:

* TPC-H q6 — Polars and Daft fold ``0.06 + 0.01`` in IEEE double to the value one ulp below
  ``0.07`` and drop every ``l_discount = 0.07`` row. *They* are wrong; Batcher and DuckDB
  agree with the published TPC-H answer.
* ``var_samp`` over ``{2^53, 2^53+2}`` — Batcher returns 2.0, DuckDB returns 4.0, and the
  exact rational answer is 2.0. *The oracle* is wrong.
* ``SELECT * FROM a JOIN b USING (k)`` — Batcher puts the coalesced key first, per
  SQL:2016 §7.7 (and PostgreSQL); DuckDB keeps the key at its left-table index. *The oracle*
  is off-standard, and a positional column check recorded 49 failures against Batcher for
  being correct before this was understood.
* A tied ``ORDER BY`` feeding ``rank``/``row_number`` — which tied row gets which number is
  undefined in SQL, so two correct engines legitimately disagree. *Neither* is wrong.

Without somewhere to record these, each one costs the same rediscovery, and the pressure at
the end of it is to change Batcher to match a comparator's deviation. That is the failure
this module exists to prevent, and it is not hypothetical: ``compare``'s ``_ORACLE_PREFERENCE``
carries a scar from the same shape.

## This is a disclosure mechanism, not an escape hatch

Adding an entry makes a red row *visible and explained*. It does not make it green:

* the row is reported ``DIVERGENT``, which is its own status and never ``OK``;
* the ``b/<engine>`` ratio is still withheld, because two engines that computed different
  answers were not doing the same work and dividing their times asserts that they were;
* the reason and its citation print beneath the table on every run.

Every entry needs a `reason` naming *which side is right and why*, and a `citation` a reader
can check — a spec clause, a published answer set, or a measurement. An entry that says only
"these differ" is the thing this module is meant to stop, so :func:`_validate` refuses one.

**Never add an entry to make a failing change pass.** If Batcher's answer moved and you do
not know which engine is right, the entry is not the fix — finding out is. `CLAUDE.md` puts
it as "never weaken or delete a differential test to make a change pass", and this is the
same act one level up. The list is a ratchet in the same sense the layer-debt list is: it may
shrink, and it grows only with evidence attached.
"""

from __future__ import annotations

from dataclasses import dataclass

from .promotions import DIALECT

__all__ = ["KNOWN_DIVERGENCES", "Divergence", "explain"]


@dataclass(frozen=True)
class Divergence:
    """One recorded semantic difference between two engines on a class of query.

    An entry must match on **three** axes — the case, the engine pair, and the shape of the
    difference itself. The third is what keeps this a disclosure mechanism: an entry keyed
    on the pair alone would silence every future Batcher-vs-DuckDB failure, which is the
    escape hatch this module's docstring promises it is not. The first draft of this file
    did exactly that, which is why the constraint is stated here rather than assumed.

    Attributes:
        case: Substring matched against the benchmark case name (``"tpch-q6"``), or ``""``
            when the difference is a property of the engines rather than of one query — in
            which case `signature` must be correspondingly specific.
        engine: The engine that is the odd one out — the one whose answer differs from the
            others'. Named this way rather than as a pair because the comparison is made
            against whichever oracle `_ORACLE_PREFERENCE` picked, which is not knowable
            when the entry is written: on TPC-H q6 Polars differs from Batcher *and* from
            DuckDB, and an entry keyed on ``("batcher", "polars")`` silently never fires
            because the oracle is DuckDB. That was this module's first bug.
        versus: The specific counterpart, when the difference is genuinely a property of
            one pair (Batcher against DuckDB's `USING` column order), or ``None`` when the
            engine differs from every correct implementation.
        signature: A substring that must appear in the mismatch message `rowsets_match`
            produced. This is what pins the entry to the difference it documents rather
            than to every difference those two engines might ever have.
        verdict: Which side the evidence favours — ``"batcher"``, ``"reference"``, or
            ``"undefined"`` when the query does not determine an answer.
        reason: What differs and why, naming the side that is right.
        citation: Where a reader can check it.
    """

    case: str
    engine: str
    versus: str | None
    signature: str
    verdict: str
    reason: str
    citation: str

    def matches(self, case: str, ref: str, other: str, message: str) -> bool:
        """Whether this entry covers this specific mismatch.

        All three axes must agree. `message` is the diff `rowsets_match` returned, and
        requiring `signature` to appear in it is what stops a recorded difference from
        absorbing an unrelated one involving the same engine.

        Engines are compared by `DIALECT`, so an entry naming DuckDB covers `duckdb_arrow`,
        DuckDB reading Arrow instead of its own storage. Matched by name alone, every DuckDB
        entry stopped applying on the like-for-like lineup and its rows read FAILED.
        """
        pair = {DIALECT.get(ref, ref), DIALECT.get(other, other)}
        if DIALECT.get(self.engine, self.engine) not in pair:
            return False
        if self.versus is not None and DIALECT.get(self.versus, self.versus) not in pair:
            return False
        return (not self.case or self.case in case) and self.signature in message


_VERDICTS = ("batcher", "reference", "undefined")

# How the comparator begins every message of one kind. A suite-wide entry signed with one of
# these matches every such failure on every query, so it is refused. The `USING` join's key
# order was once recorded that way, and once columns were paired by name rather than by
# position it no longer matched the reordering it described, only genuinely different column
# sets, each of which then read DIVERGENT instead of FAILED.
_GENERIC_SIGNATURES = ("column mismatch", "comparator error")


def _validate(entries: tuple[Divergence, ...]) -> tuple[Divergence, ...]:
    """Refuse an entry that records a difference without recording what is known about it.

    An entry with no citation, or a one-word reason, is indistinguishable from silencing a
    failure — which is the one thing this module must not become. Checked at import so a
    malformed entry cannot reach a run.
    """
    for d in entries:
        if d.verdict not in _VERDICTS:
            raise ValueError(f"divergence {d.case!r}: verdict must be one of {_VERDICTS}")
        if not d.engine or d.engine == d.versus:
            raise ValueError(
                f"divergence {d.case!r}: `engine` names the odd one out and `versus`, when "
                "given, must be a different engine"
            )
        if len(d.reason.split()) < 5 or not d.citation.strip():
            raise ValueError(
                f"divergence {d.case!r}: needs a reason naming which side is right and a "
                "checkable citation. An entry that only says 'these differ' hides a failure."
            )
        if not d.signature.strip():
            raise ValueError(
                f"divergence {d.case!r}: needs a `signature` pinning it to the specific "
                "difference. Without one the entry matches every mismatch between these "
                "two engines and silences failures nobody has looked at."
            )
        if not d.case and d.signature.strip() in _GENERIC_SIGNATURES:
            raise ValueError(
                f"divergence {d.signature!r}: a suite-wide entry signed with the comparator's "
                "own prefix matches every failure of that kind. Name the case, or sign it "
                "with the specific difference."
            )
        if not d.case and len(d.signature) < 8:
            raise ValueError(
                f"divergence {d.case!r}: an entry with no `case` applies suite-wide, so its "
                f"`signature` must be specific; {d.signature!r} is too broad."
            )
    return entries


#: The recorded differences. Each one costs a reader nothing and saves the next person the
#: rediscovery; each one is also a claim, so each carries its evidence.
KNOWN_DIVERGENCES: tuple[Divergence, ...] = _validate(
    (
        Divergence(
            case="tpcds-q67",
            engine="batcher",
            versus="duckdb",
            signature="'rk'",
            verdict="undefined",
            reason=(
                "`rk` is `rank() OVER (PARTITION BY i_category ORDER BY sumsales DESC)` and "
                "`sumsales` is `sum(ss_sales_price*ss_quantity)` under a ROLLUP -- an integer "
                "derived from a float reduction, which is the one shape this harness's float "
                "tolerance cannot reach. Measured: of 100 rows, 8 ranks differ while every "
                "`sumsales` matches to within 1.2e-16 relative (two ulps: 119982.95000000003 "
                "against 119982.95000000001). Neither engine is wrong -- `combine` is "
                "associative in exact arithmetic and IEEE addition is not, so the partition "
                "count decides the last bits, which is the reassociation `.claude/rules/"
                "python-control-plane.md` states as a bound rather than a defect. Ranking "
                "*amplifies* it into an integer: one ulp anywhere in a partition shifts every "
                "rank below it, so row 18 gets 90 against 91 while its own sumsales matches "
                "**exactly**. Worth knowing before treating this as an engine bug: the "
                "difference is manufactured by the harness itself. TPC-DS declares "
                "`ss_sales_price` as `decimal(7,2)` and `ss_quantity` as an integer, so the "
                "product and its sum are exact in decimal and the ranks would agree -- "
                "`sources/tables.py::_normalize_types` casts every decimal to float64 'for "
                "cross-engine parity', and this is what that costs."
            ),
            citation=(
                "scratchpad q67.py, 2026-09-11: 8 of 100 ranks differ, max sumsales "
                "relative difference 1.2e-16; sources/tables.py::_normalize_types; "
                ".claude/rules/python-control-plane.md on float reassociation"
            ),
        ),
        Divergence(
            case="tpcds-q67",
            engine="batcher",
            versus="duckdb",
            signature="column '",
            verdict="batcher",
            reason=(
                "The same float-rank instability as the entry above, surfacing in a *grouping* "
                "column rather than in `rk`: the query keeps `rk <= 100`, so a rank that float "
                "noise moves across 100 changes which rows survive, and the first mismatch then "
                "lands on whatever column misaligns first (`d_year` row 32: None vs 2000 at SF10). "
                "Here the evidence favours Batcher: recomputed in exact DECIMAL arithmetic from "
                "the parquet (`ss_sales_price` is DECIMAL(7,2)), the four `shirts` rollup rows "
                "tie at rank 30 and the three `amalgscholar #2` rows at rank 44 -- the ranks "
                "Batcher returns -- while DuckDB, summing the harness's float64 cast, splits them "
                "to 32 and 46."
            ),
            citation=(
                "TPC-DS SF10, 2026-09-30: DuckDB rank() over the exact DECIMAL sums read from "
                "the parquet (ties at 30 and 44); the benchmark's own tables through both "
                "engines, rows 24/74/75 (Batcher 44/30/30, DuckDB 46/32/32); "
                "sources/tables.py::_normalize_types"
            ),
        ),
        Divergence(
            case="tpcds-q44",
            engine="duckdb",
            versus="batcher",
            signature="column 'rnk' row 7: 9 vs 8",
            verdict="batcher",
            reason=(
                "`rnk` is `rank() OVER (ORDER BY avg(ss_net_profit))`, and at SF10 items 66772 "
                "(one row) and 91091 (three rows) both average exactly -759.56, so they share "
                "rank 8. `sources/tables.py::_normalize_types` casts `ss_net_profit` from "
                "DECIMAL(7,2) to float64 for in-memory runs, after which the tie survives only "
                "if 91091's three values are summed in one particular order. DuckDB sums them "
                "on 60 threads in an order that varies: in 40 runs it returned -759.56 for "
                "91091 ten times against -759.5600000000001 for 66772, and ranked 91091 ninth "
                "in 13 of them. Batcher kept the tie in all 40, and in 12 fresh processes as "
                "`--isolate` runs them. The tie is the exact answer, which both engines return "
                "on the DECIMAL columns of a Parquet scan. Signed with DuckDB's 9 against "
                "Batcher's 8 so that Batcher breaking the tie would still fail."
            ),
            citation=(
                "TPC-DS SF10 in memory, 2026-12-25: q44-oracle prodjob_pxfllzlswbpytz7vuibq8as27m "
                "(40 runs per engine), q44-fresh prodjob_ftd74ajb2aeiv1we775a3xasv1, q44-diag2 "
                "prodjob_v41y33sa2pmq23jb5aj5e3kmlu (exact averages), q44-bisect "
                "prodjob_w7wqhxgsl2smx4y492x2kl8niv (fails on main da5f98fa too)"
            ),
        ),
        Divergence(
            case="tpch-q6",
            engine="polars",
            versus=None,
            signature="revenue",
            verdict="batcher",
            reason=(
                "Polars folds the SQL literal `0.06 + 0.01` in IEEE double to "
                "0.06999999999999999, one ulp below 0.07, so it drops every "
                "`l_discount = 0.07` row and returns a low revenue. Batcher and DuckDB "
                "both fold to exactly 0.07 and match the published answer."
            ),
            citation="TPC-H spec 2.4.6 validation output; engines/polars.py module docstring",
        ),
        Divergence(
            case="tpch-q6",
            engine="daft",
            versus=None,
            signature="revenue",
            verdict="batcher",
            reason=(
                "Daft folds `0.06 + 0.01` in IEEE double exactly as Polars does, dropping "
                "every `l_discount = 0.07` row. Batcher and DuckDB match the published "
                "TPC-H answer for q6."
            ),
            citation="TPC-H spec 2.4.6 validation output; docs/benchmarks/methodology.md",
        ),
        Divergence(
            case="",
            engine="duckdb",
            versus="batcher",
            signature="var_samp",
            verdict="batcher",
            reason=(
                "`var_samp` over values near 2^53 differs: over {2^53, 2^53+2} Batcher "
                "returns 2.0 and DuckDB returns 4.0, where the exact rational answer is "
                "2.0. Batcher's Chan/Welford accumulation is the more accurate one, so the "
                "oracle is the side that is wrong here."
            ),
            citation="Chan, Golub & LeVeque (1983); measured on this tree, 2026-08-26",
        ),
        Divergence(
            case="op-window-first-last-lead",
            engine="polars",
            versus=None,
            signature="column 'l'",
            verdict="reference",
            reason=(
                "`LAST_VALUE(x) OVER (PARTITION BY ... ORDER BY ... ROWS BETWEEN UNBOUNDED "
                "PRECEDING AND UNBOUNDED FOLLOWING)` is the partition's last row. Polars' SQL "
                "front-end ignores the frame clause and returns the current row's value, so "
                "its sum is the plain sum of `l_extendedprice` (229,577,310,901.2 at sf1) "
                "where DuckDB and Batcher both return 229,571,638,914.6. Polars is the side "
                "that is wrong; the other columns of the case agree."
            ),
            citation=(
                "ISO/IEC 9075-2:2016 7.11 <window clause> (window frame extent); measured "
                "on polars 1.40.0, sf1, 2026-10-07"
            ),
        ),
        Divergence(
            case="tpcds-q78",
            engine="batcher",
            versus="duckdb",
            signature="column 'ratio'",
            verdict="batcher",
            reason=(
                "`ratio` is `round((ss_qty*1.00)/(coalesce(ws_qty,0)+coalesce(cs_qty,0)),2)`, "
                "a round of a DOUBLE. Batcher keeps DuckDB 1.5's rule: scale by 100 in double "
                "arithmetic, round half away from zero, scale back, so 71/40, 61/40, 53/40 and "
                "78/80 give 1.78, 1.53, 1.33 and 0.98. DuckDB 2.0 rounds the double's exact "
                "binary value, which sits a hair under each tie, and gives 1.77, 1.52, 1.32 "
                "and 0.97. Every other column agrees. Batcher's rule is the decided policy "
                "(review action UX10, 2026-12-20); against DuckDB 1.5.4, the version the test "
                "oracle pins, the two agree and this entry never fires."
            ),
            citation=(
                "tests/differential/test_diff_round_policy.py; DuckDB 2.0.1 on TPC-DS sf10, "
                "BENCHMARK_RESULTS.md (2026-12-16 and 2026-12-18 boards)"
            ),
        ),
    )
)


def explain(case: str, ref: str, other: str, message: str) -> Divergence | None:
    """The recorded divergence covering a `ref` vs `other` mismatch on `case`, if any.

    Args:
        case: The benchmark case name.
        ref: The reference (oracle) engine's name.
        other: The engine under test.
        message: The mismatch diff, which the entry's `signature` must appear in.

    Returns:
        The matching :class:`Divergence`, or ``None`` when this difference is not a
        recorded one — in which case it is a failure and must be reported as one.
    """
    for entry in KNOWN_DIVERGENCES:
        if entry.matches(case, ref, other, message):
            return entry
    return None
