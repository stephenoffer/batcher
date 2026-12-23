"""Rendering a run's results, and running each case in its own process.

``print_table`` renders the aligned per-engine table. ``emit_result`` / ``_parse_result``
are the one-line wire format an isolated child uses to hand a result back, built on
``case_payload``, which ``write_run_record`` shares for the ``--json-out`` file, and
``run_isolated`` is what keeps a case that *kills its process* from taking the whole suite's
report with it.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
from typing import TYPE_CHECKING, Any

from .compare import ENGINE_MARK, CompareResult, EngineResult, _lost_check
from .promotions import UNEXPLAINED

if TYPE_CHECKING:  # `summary` imports this module for `cell_status`
    from .summary import Summary

# Reporting
# --------------------------------------------------------------------------- #
#: Error-text markers of an allocation failure. An out-of-memory engine and a query an
#: engine cannot express are different findings, and one ``ERR`` for both hid which it was.
_OOM_MARKERS = ("MemoryError", "out of memory", "OutOfMemory", "ResourceExhausted", "OOM")


def cell_status(er: EngineResult) -> str:
    """The code a missing timing cell prints, so the reason for the gap travels with it.

    ``n/a`` the engine has no form of this query, ``OOM`` it ran out of memory, ``ERR`` it
    raised, ``-`` it was not measured. None of these is a wrong answer; a wrong answer keeps
    its timing and loses its ratio (``n/c``).
    """
    if er.error == "n/a":
        return "n/a"
    if er.error and er.error.startswith(TIMED_OUT):
        return "T/O"
    if er.error:
        return "OOM" if any(m in er.error for m in _OOM_MARKERS) else "ERR"
    return "-"


def _fmt_ms(er: EngineResult) -> str:
    if er.error or er.ms is None:
        return cell_status(er)
    return f"{er.ms:.1f}"


#: Printed in a ratio cell whose two timings exist but must not be divided, because at
#: least one of them belongs to a result that failed, or never had, the correctness gate.
NOT_COMPARABLE = "n/c"

#: Row statuses whose ratios are withheld even where every engine on the row matched.
_NO_RATIO = ("DIVERGENT", "DEGENERATE", "UNVERIFIED")


def _ratio(b: EngineResult, other: EngineResult, status: str = "OK") -> str:
    """The ``b/<engine>`` cell — or a refusal, when the division would assert something false.

    ``compare()`` deliberately times an engine even when its result disagreed with the
    oracle, because "how fast is the wrong answer" is real diagnostic signal. Dividing the
    two is a different act: a ratio is the suite's claim, and printing one for a row the
    gate rejected states that claim anyway. The status column says ``FAILED`` right beside
    it, which is enough in a terminal and is not enough anywhere else — a number and its
    disqualification travel separately the moment either is copied into a document, and
    ``docs/benchmarks/methodology.md`` promises a reader that a query whose result does not
    match "contributes no number".

    So the timings stay (they are still printed in the ``*_ms`` columns) and the ratio is
    withheld. The check is per engine rather than per row because ``correct`` is set per
    engine: one comparator disagreeing, or one engine failing the sort-order check, must not
    void the ratios of the engines that agreed.

    A ratio needs a *verified pair*: both results checked and both matched. Not merely
    "neither failed", because a result nothing checked has ``correct is None``, and a record
    parsed from an older run may not carry the field at all.
    """
    if b.correct is False or other.correct is False or status in _NO_RATIO:
        return NOT_COMPARABLE
    if not b.ms or not other.ms:
        return "-"
    if b.correct is not True or other.correct is not True:
        return NOT_COMPARABLE
    return f"{b.ms / other.ms:.2f}x"


def print_table(results: list[CompareResult], engines: list[str]) -> None:
    """Print an aligned table: query | per-engine ms | batcher/<engine> ratios | status.

    Columns are driven by ``engines`` (the resolved lineup), so the table adapts to
    whatever single-node or multi-node engines were selected. A ``b/<engine>`` ratio
    is shown for every comparator when Batcher is in the lineup — except where the
    correctness gate rejected one of the two results, which prints ``n/c`` (see
    :func:`_ratio`).
    """
    has_batcher = "batcher" in engines
    comparators = [e for e in engines if e != "batcher"]
    headers = ["query"] + [f"{e}_ms" for e in engines]
    if has_batcher:
        headers += [f"b/{e}" for e in comparators]
    headers += ["status"]

    rows = []
    for r in results:
        cells = [r.name] + [_fmt_ms(r.engines.get(e, EngineResult())) for e in engines]
        if has_batcher:
            b = r.engines.get("batcher", EngineResult())
            for e in comparators:
                cells.append(_ratio(b, r.engines.get(e, EngineResult()), r.status))
        cells.append(r.status)
        rows.append(cells)

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        out = []
        for i, cell in enumerate(cells):
            if i == 0:
                out.append(cell.ljust(widths[i]))
            else:
                out.append(cell.rjust(widths[i]))
        return "  ".join(out)

    line = "-" * (sum(widths) + 2 * (len(widths) - 1))
    print(fmt_row(headers))
    print(line)
    for row in rows:
        print(fmt_row(row))

    # Footnotes for any failed / partial rows.
    notes = [r for r in results if r.note]
    if notes:
        print()
        for r in notes:
            print(f"[{r.status}] {r.name}: {r.note}")

    print_type_differences(results)

    # Say what the refusal means, but only when one is on screen — an unexplained `n/c`
    # reads as a missing timing, which is the one thing it is not.
    print_distribution(results, engines)

    if any(NOT_COMPARABLE in row for row in rows):
        print()
        print(
            f"{NOT_COMPARABLE} = not comparable: the timings are shown but the ratio is "
            "withheld. The row's status says why — FAILED is a defect, DIVERGENT a recorded\n"
            "      semantic difference, DEGENERATE an agreement between results carrying no "
            "information (the engines agree; nothing was compared), UNVERIFIED a result\n"
            "      nothing checked."
        )


def print_type_differences(results: list[CompareResult]) -> None:
    """Count the columns typed differently from the reference, and list any no policy explains.

    A type difference never fails a row (`promotions`), so without this line a column that
    changed type would pass unseen. Silent when there are none.
    """
    found = [
        (r.name, engine, diff)
        for r in results
        for engine, er in r.engines.items()
        for diff in er.type_differences
    ]
    if not found:
        return
    unexplained = [f for f in found if f[2].endswith(f"({UNEXPLAINED})")]
    print()
    print(
        f"type differences from the reference: {len(found) - len(unexplained)} permitted by a "
        f"policy in harness/promotions.py, {len(unexplained)} unexplained"
    )
    for case, engine, diff in unexplained:
        print(f"  {case} {engine}: {diff}")


def run_failures(results: list[CompareResult]) -> list[CompareResult]:
    """The cases that make a run exit non-zero.

    A wrong answer, a case no engine answered, and a case that took its process down fail
    the run. So does an ``UNVERIFIED`` case whose lineup had a check to make and lost it to an
    engine that raised: the comparison was required and did not happen. A lineup with nothing
    to check against, ``--engines batcher`` alone or a case every other engine marks ``n/a``,
    stays ``UNVERIFIED`` without failing the run, because no check was ever on offer.

    Args:
        results: Every case's comparison result.

    Returns:
        The failing cases, in their original order.
    """
    return [
        r
        for r in results
        if r.status in ("FAILED", "ERROR", "KILLED")
        or (r.status == "UNVERIFIED" and any(_lost_check(er) for er in r.engines.values()))
    ]


def print_distribution(results: list[CompareResult], engines: list[str]) -> None:
    """Print each phase of every engine's timing: first call, warm-up, best, median, p95, CPU.

    The main table is best-of-N, the optimistic tail. This one is what a reader needs to
    judge it: the cold first call (the only run that meets empty caches and no learned
    state), the warm-up (the first run on a warm plan), the median and 95th percentile of the
    timed rounds, and the CPU time the best run used in this process: a wall-clock win bought
    with more cores shows up here. The p95 is ``-`` below `P95_MIN_SAMPLES` rounds.
    """
    rows = []
    for r in results:
        for e in engines:
            er = r.engines.get(e)
            if er is None or not er.samples_ms:
                continue
            cells = [er.first_ms, er.warm_ms, er.ms, er.median_ms, er.p95_ms, er.cpu_ms]
            rows.append([r.name, e, *("-" if v is None else f"{v:.1f}" for v in cells)])
    if not rows:
        return
    headers = ["query", "engine", "first_ms", "warm_ms", "best_ms", "median_ms", "p95_ms", "cpu_ms"]
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    print()
    print("timing distribution (cpu_ms is in-process only; out-of-process engines under-report):")
    for row in [headers, *rows]:
        cells = zip(row, widths, strict=True)
        print("  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(cells)))


# --------------------------------------------------------------------------- #
# Per-case process isolation, so a query that kills the process costs one row
# --------------------------------------------------------------------------- #
#
# ``compare()`` catches an exception per engine, so a query that *raises* is already one
# ``ERROR`` row in a table that still reports every other query. Nothing catches a signal.
# A query the OOM killer takes, or one that aborts inside a native kernel, ends the whole
# runner — and with it every result after it, including the ones already computed.
#
# That is not a hypothetical failure mode here. On the Join Order Benchmark a per-query
# survey found 24 of the first 85 queries dying by ``SIGKILL`` rather than raising, spread
# through the suite rather than clustered, so no ``--skip`` list makes a full run reachable
# and the suite reports nothing instead of the three quarters that work.
#
# `run_isolated` runs each case in its own subprocess. The child does exactly what the
# in-process loop would do for that one case and prints its ``CompareResult`` as JSON; the
# parent reads it back. A child that dies without printing one becomes a ``KILLED`` row
# carrying the signal that killed it, which is the same shape ``ERROR`` already has and
# reports the same fact the survey had to reconstruct by hand.
#
# Two properties are deliberate:
#
# **Isolation is per case, not per engine.** The comparison is the unit of meaning — a
# timing without the oracle's answer beside it is not a result — so a child runs the whole
# lineup for one query.
#
# **There is no timeout.** A wall clock cannot distinguish a hang from a query that is
# merely slow, and this suite has both: TPC-DS q72 legitimately takes ~30 s single-node and
# scale-factor runs take minutes. Marking a slow-but-correct query as failed would be a
# worse error than the one this module fixes, so a hang still needs ``--skip`` or a human.

#: Marks the one stdout line a child uses to hand its result back. A prefix rather than
#: "parse the last line" because the engines print freely and a native library may write
#: to the same stream after the result is known.
RESULT_PREFIX = "__BENCH_RESULT__ "

#: The error text of an engine dropped from a case for overrunning ``BENCH_CASE_TIMEOUT_S``.
TIMED_OUT = "timed out"


def case_payload(result: CompareResult) -> dict[str, Any]:
    """One case as plain JSON: its status, note, and every engine's raw timings.

    The single definition of a case's serialized form, shared by the child's wire line and
    the ``--json-out`` run record, so the two cannot drift apart into a file that silently
    lacks a field the wire carries.
    """
    return {
        "name": result.name,
        "status": result.status,
        "note": result.note,
        "engines": {
            name: {
                "ms": er.ms,
                "error": er.error,
                "correct": er.correct,
                "first_ms": er.first_ms,
                "warm_ms": er.warm_ms,
                "samples_ms": er.samples_ms,
                "cpu_ms": er.cpu_ms,
                "checks": er.checks,
                "type_differences": er.type_differences,
                "plan": er.plan,
            }
            for name, er in result.engines.items()
        },
    }


def emit_result(result: CompareResult) -> None:
    """Print `result` on the wire the parent reads. Called in the child."""
    print(RESULT_PREFIX + json.dumps(case_payload(result)), flush=True)


def write_run_record(
    path: str | os.PathLike[str],
    *,
    fingerprint: dict[str, Any],
    args: dict[str, Any],
    runs: list[list[CompareResult]],
    summaries: list[list[Summary]],
    manifest: dict[str, Any] | None = None,
) -> None:
    """Write a whole run -- machine, arguments, and every case of every repeat -- as JSON.

    The printed table is a rendering, and once the terminal scrolls nothing a reviewer can
    recompute an aggregate from survives it. This file keeps the inputs to every aggregate:
    each repeat's cases with their per-sample timings, *including* the ``FAILED``, ``ERROR``
    and ``KILLED`` rows a geomean leaves out, because a denominator nobody can see is the
    thing a published ratio is most often wrong about.

    `manifest` is what else a reader needs to reproduce the run (see ``manifest.py``). A
    plan is stored once under ``plans``, keyed by its SHA-256, and each case names its plan
    by that key: repeats and recurring plans would otherwise copy the same text many times.
    """
    plans: dict[str, str] = {}
    cases = [[case_payload(r) for r in run] for run in runs]
    for engine in (e for run in cases for case in run for e in case["engines"].values()):
        if engine["plan"] is not None:
            key = hashlib.sha256(engine["plan"].encode()).hexdigest()
            plans[key], engine["plan"] = engine["plan"], key
    record = {
        "fingerprint": fingerprint,
        "args": args,
        "manifest": {**(manifest or {}), "plans": plans},
        "runs": cases,
        "summaries": [[dataclasses.asdict(s) for s in run] for run in summaries],
    }
    with open(path, "w", encoding="utf-8") as fh:
        # `default=str` because an argparse value or a fingerprint field can be a path or
        # another non-JSON scalar; losing the run over one would defeat the point.
        json.dump(record, fh, indent=2, default=str)
        fh.write("\n")


def _parse_result(line: str) -> CompareResult:
    """Rebuild a `CompareResult` from the child's wire line."""
    payload = json.loads(line[len(RESULT_PREFIX) :])
    result = CompareResult(
        name=payload["name"], status=payload["status"], note=payload.get("note", "")
    )
    for name, er in payload.get("engines", {}).items():
        result.engines[name] = EngineResult(
            ms=er.get("ms"),
            error=er.get("error"),
            correct=er.get("correct"),
            first_ms=er.get("first_ms"),
            samples_ms=list(er.get("samples_ms") or []),
            warm_ms=er.get("warm_ms"),
            cpu_ms=er.get("cpu_ms"),
            checks=dict(er.get("checks") or {}),
            type_differences=list(er.get("type_differences") or []),
            plan=er.get("plan"),
        )
    return result


def _child_argv(case: str, engines: list[str] | None = None) -> list[str]:
    """This process's command line, aimed at exactly one case.

    Rebuilt from ``sys.argv`` rather than from the parsed namespace so every flag the
    parent was given — engines, scale, source, memory cap, spill dir — reaches the child
    without this module having to know the CLI. Only ``--isolate`` is dropped, or the
    child would recurse.
    """
    argv = [a for a in sys.argv[1:] if a != "--isolate"]
    if engines is not None:
        argv = [*_without_engines(argv), "--engines", ",".join(engines)]
    return [sys.executable, sys.argv[0], *argv, "--isolate-case", case]


def _without_engines(argv: list[str]) -> list[str]:
    """`argv` with any ``--engines X`` / ``--engines=X`` removed."""
    out: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
        elif a == "--engines":
            skip = True
        elif not a.startswith("--engines="):
            out.append(a)
    return out


def _running_engine(output: str | bytes | None) -> str | None:
    """The engine a killed child was running: the last ``ENGINE_MARK`` it printed."""
    if isinstance(output, bytes):
        output = output.decode(errors="replace")
    marks = [ln for ln in (output or "").splitlines() if ln.startswith(ENGINE_MARK)]
    return marks[-1][len(ENGINE_MARK) :].strip() if marks else None


def _death(returncode: int) -> str:
    """Describe how a child that printed no result died."""
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:  # pragma: no cover - an unknown signal number
            name = f"signal {-returncode}"
        return f"killed by {name}"
    return f"exited {returncode} without a result"


def run_isolated(case_names: list[str], engines: list[str] | None = None) -> list[CompareResult]:
    """Run each named case in its own subprocess and collect the results.

    A child that dies without printing a result yields a ``KILLED`` row rather than
    ending the run. The child's own output is forwarded on failure only, because that
    is where the traceback or the allocator's last words are, and forwarding it always
    would bury the table.

    ``BENCH_CASE_TIMEOUT_S`` bounds each child. A child over budget is killed, and the engine
    it was running -- each child announces every engine as it starts it -- is dropped from
    that case, which then runs again without it: the engine's cell reads ``T/O`` and the
    rest of the lineup still gets a row. Killing the child is what makes this sound where a
    timer inside one process is not: an abandoned call keeps its threads and its memory
    (PyArrow's ``group_by`` over 1,024 small files held 65 GB for four hours), and every
    timing after it would be taken on a machine it was still loading.

    Args:
        case_names: Case names to run, in report order. The caller has already applied
            ``--family`` / ``--only`` / ``--skip``, so every name here is meant to run.
        engines: The resolved lineup, in report order -- what a re-run narrows. Without it
            an overrunning case is killed whole, as before.

    Returns:
        One result per name, in the same order.
    """
    # `BENCH_CASE_TIMEOUT_S` bounds each case: at sf1000 one query that will not finish would
    # otherwise hold every case after it, and the run reports nothing at all.
    raw = os.environ.get("BENCH_CASE_TIMEOUT_S")
    budget = float(raw) if raw else None
    env = {**os.environ, "BENCH_ENGINE_MARKS": "1"}
    results: list[CompareResult] = []
    for i, case in enumerate(case_names, start=1):
        print(f"[{i}/{len(case_names)}] {case} ...", flush=True)
        remaining = list(engines or [])
        dropped: list[str] = []
        result: CompareResult | None = None
        while result is None:
            try:
                proc = subprocess.run(
                    _child_argv(case, remaining if dropped else None),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=budget,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                culprit = _running_engine(exc.stdout)
                note = f"{TIMED_OUT} after {budget:.0f}s (BENCH_CASE_TIMEOUT_S)"
                print(f"    {culprit or 'case'} {note}", flush=True)
                if culprit is None or culprit not in remaining or len(remaining) == 1:
                    result = CompareResult(name=case, status="KILLED", note=note)
                    break
                remaining.remove(culprit)
                dropped.append(culprit)
                continue
            line = next(
                (ln for ln in proc.stdout.splitlines() if ln.startswith(RESULT_PREFIX)), None
            )
            if line is None:
                note = _death(proc.returncode)
                print(f"    {note}", flush=True)
                tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
                for entry in tail:
                    print(f"    | {entry}", flush=True)
                result = CompareResult(name=case, status="KILLED", note=note)
                break
            result = _parse_result(line)
        for engine in dropped:
            result.engines[engine] = EngineResult(
                error=f"{TIMED_OUT} after {budget:.0f}s (BENCH_CASE_TIMEOUT_S)"
            )
        if dropped and result.status == "OK":
            result.status = "PARTIAL"
            result.note = "; ".join(filter(None, [result.note, f"timed out: {', '.join(dropped)}"]))
        results.append(result)
    print()
    return results
