"""What the benchmark harness records and reports beside the best-of-N headline.

A best-of-N minimum is an optimistic tail, a geomean hides where the time goes, and a gap
in the table can mean four different things. These tests pin the parts of the harness that
keep each of those visible: every repetition and the first call are recorded, the timing
order rotates per case, an untimed case is counted rather than dropped, and a gap says why.

They also pin what may carry a ratio at all. A ratio is printed only for a *verified pair*:
two results that were each checked and each matched. A known mismatch stays a mismatch
whatever fails after it, and a result nothing checked reads ``UNVERIFIED``, never ``OK``.
The concurrency clients check each repeat with the gate's own comparator, so a change
anywhere in a result fails it, and what the gate accepts (tied rows, signed zero, last-bit
noise) passes it.
"""

from __future__ import annotations

import itertools
import math
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"
if str(_BENCHMARKS) not in sys.path:
    sys.path.insert(0, str(_BENCHMARKS))

from harness import (  # noqa: E402
    RESULT_PREFIX,
    AcceptedResult,
    CompareResult,
    EngineResult,
    case_ratios,
    column_classes,
    compare,
    emit_result,
    summarize,
    timing_order,
)
from harness.report import (  # noqa: E402
    NOT_COMPARABLE,
    _parse_result,
    _ratio,
    cell_status,
    run_failures,
)

pytestmark = pytest.mark.unit


def _const(values: list[float]):
    return lambda: pa.table({"x": values})


def test_compare_keeps_every_repetition_and_the_first_call() -> None:
    fns = {"duckdb": _const([1.0, 2.0]), "batcher": _const([2.0, 1.0])}
    result = compare("q1", fns, ["batcher", "duckdb"], runs=4)
    assert result.status == "OK"
    for er in result.engines.values():
        assert len(er.samples_ms) == 4
        assert er.ms == min(er.samples_ms)
        assert er.first_ms is not None
        assert er.cpu_ms is not None
        assert er.median_ms is not None
        assert er.warm_ms is not None
        # Four runs: a nearest-rank p95 would just be the slowest one, so none is given.
        assert er.p95_ms is None


def test_a_wrong_infinite_answer_fails_the_row() -> None:
    fns = {"duckdb": _const([1.0]), "batcher": _const([float("inf")])}
    result = compare("q1", fns, ["batcher", "duckdb"], runs=1)
    assert result.status == "FAILED"
    assert result.engines["batcher"].correct is False


def test_timing_order_rotates_across_cases_and_is_stable() -> None:
    lineup = ["batcher", "duckdb", "polars"]
    firsts = {timing_order(f"q{i}", lineup)[0] for i in range(40)}
    assert firsts == set(lineup)
    assert timing_order("q7", lineup) == timing_order("q7", lineup)
    assert sorted(timing_order("q7", lineup)) == sorted(lineup)


def test_an_untimed_case_is_counted_not_dropped() -> None:
    ok = CompareResult(name="q1")
    ok.engines = {
        "batcher": EngineResult(ms=10.0, correct=True),
        "duckdb": EngineResult(ms=5.0, correct=True),
    }
    fast = CompareResult(name="q2")
    fast.engines = {
        "batcher": EngineResult(ms=2.0, correct=True),
        "duckdb": EngineResult(ms=4.0, correct=True),
    }
    unsupported = CompareResult(name="q3")
    unsupported.engines = {
        "batcher": EngineResult(ms=3.0, correct=True),
        "duckdb": EngineResult(error="n/a"),
    }
    (s,) = summarize([ok, fast, unsupported], ["batcher", "duckdb"])
    assert s.included == 2
    assert s.excluded == {"duckdb n/a": 1}
    assert s.provenance() == "2 of 3 cases (1 duckdb n/a)"
    # The geomean says 1.0x; the totals say Batcher took 12 ms against 9 ms.
    assert s.value == pytest.approx(1.0)
    assert s.batcher_total_ms == 12.0
    assert s.engine_total_ms == 9.0
    assert s.worst == ("q1", 2.0)
    assert "ratio of totals 1.33x" in s.weight()


def test_a_gap_says_why() -> None:
    assert cell_status(EngineResult(error="n/a")) == "n/a"
    assert cell_status(EngineResult(error="MemoryError: allocation failed")) == "OOM"
    assert cell_status(EngineResult(error="RuntimeError: boom")) == "ERR"
    assert cell_status(EngineResult()) == "-"


def test_the_distribution_survives_the_isolated_child(capsys: pytest.CaptureFixture) -> None:
    original = CompareResult(name="q1")
    original.engines["batcher"] = EngineResult(
        ms=1.0, correct=True, first_ms=9.0, samples_ms=[1.0, 2.0, 3.0], cpu_ms=4.0
    )
    emit_result(original)
    line = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith(RESULT_PREFIX))
    back = _parse_result(line).engines["batcher"]
    assert (back.first_ms, back.samples_ms, back.cpu_ms) == (9.0, [1.0, 2.0, 3.0], 4.0)


_RIGHT, _WRONG = [1.0, 2.0], [1.0, 3.0]


def _raises() -> pa.Table:
    raise RuntimeError("the engine fell over")


def _then_raises(values: list[float]):
    """Answers once, then raises on every later call: an error while being timed."""
    calls: list[int] = []

    def fn() -> pa.Table:
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("the engine fell over while being timed")
        return pa.table({"x": values})

    return fn


@pytest.mark.parametrize("error_when", ["first call", "while timed"])
@pytest.mark.parametrize("roles", list(itertools.permutations(("right", "wrong", "error"))))
def test_no_ratio_is_printed_beside_a_known_mismatch(roles, error_when) -> None:
    lineup = ["batcher", "duckdb", "polars"]
    role = dict(zip(lineup, roles, strict=True))
    erroring = _raises if error_when == "first call" else _then_raises(_RIGHT)
    fns = {
        e: {"right": _const(_RIGHT), "wrong": _const(_WRONG), "error": erroring}[role[e]]
        for e in lineup
    }
    result = compare("q", fns, lineup, runs=1)
    assert result.status == "FAILED", result.note
    for other in ("duckdb", "polars"):
        cell = _ratio(result.engines["batcher"], result.engines[other], result.status)
        if cell.endswith("x"):
            assert "wrong" not in (role["batcher"], role[other]), (role, other, cell)


def test_an_error_while_timing_does_not_erase_a_mismatch() -> None:
    fns = {"duckdb": _const(_RIGHT), "batcher": _then_raises(_WRONG)}
    result = compare("q", fns, ["batcher", "duckdb"], runs=1)
    assert result.status == "FAILED"
    assert result.engines["batcher"].correct is False
    assert result.engines["batcher"].error


def test_a_lone_engine_is_unverified_not_ok() -> None:
    result = compare("q", {"batcher": _const(_RIGHT)}, ["batcher"], runs=1)
    assert result.status == "UNVERIFIED"
    assert result.engines["batcher"].correct is None


def test_the_last_engine_standing_is_unverified_not_partial() -> None:
    fns = {"duckdb": _raises, "batcher": _const(_RIGHT)}
    result = compare("q", fns, ["batcher", "duckdb"], runs=1)
    assert result.status == "UNVERIFIED"
    assert "duckdb" in result.note


def test_a_lone_engine_that_breaks_its_sort_still_fails() -> None:
    fns = {"batcher": _const([2.0, 1.0])}
    result = compare("q", fns, ["batcher"], runs=1, ordered_by=[("x", False)])
    assert result.status == "FAILED"


def test_a_ratio_needs_both_results_checked() -> None:
    checked, unchecked = EngineResult(ms=2.0, correct=True), EngineResult(ms=1.0)
    assert _ratio(checked, unchecked) == NOT_COMPARABLE
    assert _ratio(unchecked, checked) == NOT_COMPARABLE
    assert _ratio(checked, EngineResult(ms=1.0, correct=True)) == "2.00x"


def test_the_geomean_counts_only_verified_pairs() -> None:
    unchecked = CompareResult(name="q1")
    unchecked.engines = {
        "batcher": EngineResult(ms=1.0, correct=True),
        "duckdb": EngineResult(ms=2.0),
    }
    verified = CompareResult(name="q2")
    verified.engines = {
        "batcher": EngineResult(ms=1.0, correct=True),
        "duckdb": EngineResult(ms=4.0, correct=True),
    }
    (s,) = summarize([unchecked, verified], ["batcher", "duckdb"])
    assert s.included == 1
    assert s.excluded == {"UNVERIFIED": 1}
    assert case_ratios([[unchecked, verified]], "duckdb") == {"q2": [0.25]}


def test_a_comparison_lost_to_an_error_fails_the_run() -> None:
    lost = compare(
        "q1", {"duckdb": _raises, "batcher": _const(_RIGHT)}, ["batcher", "duckdb"], runs=1
    )
    alone = compare("q2", {"batcher": _const(_RIGHT)}, ["batcher"], runs=1)
    native = compare(
        "q3", {"duckdb": None, "batcher": _const(_RIGHT)}, ["batcher", "duckdb"], runs=1
    )
    assert [r.status for r in (lost, alone, native)] == ["UNVERIFIED"] * 3
    assert run_failures([lost, alone, native]) == [lost]


def test_compare_hands_back_the_results_it_verified() -> None:
    outputs: dict[str, pa.Table] = {}
    fns = {"duckdb": _const(_RIGHT), "batcher": _const(list(reversed(_RIGHT)))}
    compare("q", fns, ["batcher", "duckdb"], runs=1, keep_outputs=outputs)
    assert {e: t.column("x").to_pylist() for e, t in outputs.items()} == {
        "batcher": [2.0, 1.0],
        "duckdb": [1.0, 2.0],
    }


def _hundred_and_one() -> dict[str, list]:
    keys = list(range(101))
    return {"k": keys, "v": [k * 1.5 for k in keys]}


def _duplicate_row_49(d: dict[str, list]) -> None:
    d["k"][50], d["v"][50] = d["k"][49], d["v"][49]


_INTERIOR_CHANGES = {
    "a changed value": lambda d: d["v"].__setitem__(50, 999.0),
    "a duplicate standing in for a row": _duplicate_row_49,
    "a null where a value was": lambda d: d["v"].__setitem__(50, None),
}


@pytest.mark.parametrize("change", _INTERIOR_CHANGES)
def test_a_repeat_check_catches_a_change_anywhere_in_the_result(change) -> None:
    good = pa.table(_hundred_and_one())
    data = _hundred_and_one()
    _INTERIOR_CHANGES[change](data)
    accepted = AcceptedResult.of(good)
    assert not accepted.check(pa.table(data))[0]
    assert accepted.check(good) == (True, "ok")


def test_a_repeat_check_holds_an_ordered_query_to_its_order() -> None:
    good = pa.table(_hundred_and_one())
    data = _hundred_and_one()
    for column in data.values():
        column[10], column[11] = column[11], column[10]
    swapped = pa.table(data)
    assert not AcceptedResult.of(good, [("k", False)]).check(swapped)[0]
    # Without an ORDER BY the same rows in another order are the same answer.
    assert AcceptedResult.of(good).check(swapped) == (True, "ok")


def test_a_repeat_check_accepts_what_the_gate_accepts() -> None:
    """Ties under an ORDER BY, signed zero, and last-bit noise are all the same answer.

    An exact digest rejected each of these, so a correct repeat read as a WRONG ANSWER and
    failed the concurrency run.
    """
    tied = pa.table({"k": [1, 1, 2], "s": ["a", "b", "c"]})
    assert AcceptedResult.of(tied, [("k", False)]).check(tied.take([1, 0, 2])) == (True, "ok")
    signed = AcceptedResult.of(pa.table({"x": [-0.0, 1.0]}))
    assert signed.check(pa.table({"x": [0.0, 1.0]})) == (True, "ok")
    x = 56586554400.73005
    noisy = AcceptedResult.of(pa.table({"x": [x]}))
    assert noisy.check(pa.table({"x": [math.nextafter(x, math.inf)]})) == (True, "ok")


def test_a_repeat_check_survives_the_trip_to_a_client_process(tmp_path) -> None:
    table = pa.table(
        {
            "k": [1, 2, 3],
            "d": [Decimal("1.10"), Decimal("2.25"), None],
            "b": [b"\x00", None, b"\xff"],
            "day": [date(2020, 1, 1), None, date(2021, 6, 30)],
            "f": [float("nan"), 1.0, float("inf")],
        }
    )
    path = tmp_path / "accepted.arrow"
    with pa.OSFile(str(path), "wb") as sink, pa.ipc.new_file(sink, table.schema) as writer:
        writer.write_table(table)
    received = AcceptedResult.of(pa.ipc.open_file(str(path)).read_all())
    assert received.check(table.take([2, 1, 0])) == (True, "ok")
    changed = table.set_column(1, "d", pa.array([Decimal("1.11"), Decimal("2.25"), None]))
    assert not received.check(changed)[0]


def test_a_result_that_is_not_a_table_is_a_lost_check() -> None:
    fns = {"duckdb": lambda: [1, 2], "batcher": _const(_RIGHT)}
    result = compare("q", fns, ["batcher", "duckdb"], runs=1)
    assert result.status == "UNVERIFIED"
    assert "duckdb" in result.note
    assert run_failures([result]) == [result]


def test_a_verified_pair_on_a_failed_row_keeps_its_ratio() -> None:
    """The positive control for the no-ratio tests: what a printed ratio looks like."""
    fns = {"batcher": _const(_RIGHT), "duckdb": _const(_RIGHT), "polars": _const(_WRONG)}
    result = compare("q", fns, ["batcher", "duckdb", "polars"], runs=1)
    assert result.status == "FAILED"
    engines = result.engines
    assert _ratio(engines["batcher"], engines["duckdb"], result.status).endswith("x")
    assert _ratio(engines["batcher"], engines["polars"], result.status) == NOT_COMPARABLE


def _registry(monkeypatch, fns: dict, ordered_by: tuple = ()) -> None:
    """Serve one case, `q`, whose callables are `fns`, in place of the benchmark registry."""
    case = SimpleNamespace(build=lambda ctx: fns, ordered_by=ordered_by)
    registry = SimpleNamespace(REGISTRY=SimpleNamespace(select=lambda **kw: [case]))
    monkeypatch.setitem(sys.modules, "registry", registry)


def _gate(monkeypatch, answers: dict[str, list], divergent: frozenset[str] = frozenset()):
    """Run the real concurrency gate, and the real `compare`, over one case.

    Only the divergence record is stood in for, so a mismatch by an engine in `divergent`
    reads as a recorded difference rather than a failure.
    """
    import concurrency.run as concurrency_run

    def explain(name, ref, engine, msg):
        return SimpleNamespace(reason="recorded", citation="test") if engine in divergent else None

    monkeypatch.setattr(sys.modules["harness.compare"], "explain", explain)
    _registry(monkeypatch, {e: _const(v) for e, v in answers.items()})
    return concurrency_run._gate(None, ["q"], list(answers), "tpch")


def test_the_concurrency_gate_times_only_answers_another_engine_matched(monkeypatch) -> None:
    references, timed = _gate(
        monkeypatch,
        {"batcher": _RIGHT, "duckdb": _RIGHT, "polars": _WRONG},
        divergent=frozenset({"polars"}),
    )
    assert timed == {"batcher": ["q"], "duckdb": ["q"]}
    assert references["q"][0].column("x").to_pylist() == _RIGHT
    # The control: when every engine agrees, every engine is timed.
    _, timed = _gate(monkeypatch, {"batcher": _RIGHT, "duckdb": _RIGHT, "polars": _RIGHT})
    assert sorted(timed) == ["batcher", "duckdb", "polars"]


def test_a_two_engine_divergence_times_neither_engine(monkeypatch) -> None:
    """The reference "matched" only itself, and the record may say it is the wrong one."""
    references, timed = _gate(
        monkeypatch, {"batcher": _WRONG, "duckdb": _RIGHT}, divergent=frozenset({"batcher"})
    )
    assert (references, timed) == ({}, {})


def test_the_concurrency_gate_refuses_a_case_where_nothing_was_compared(monkeypatch) -> None:
    with pytest.raises(SystemExit, match="correctness gate failed"):
        _gate(monkeypatch, {"batcher": [], "duckdb": []})


def test_a_repeat_is_checked_against_the_gates_reference_not_its_own_answer(monkeypatch) -> None:
    """Tolerance must not stack: the repeat is compared with the oracle, as the gate did."""
    from concurrency.client import build_requests

    references, timed = _gate(monkeypatch, {"batcher": [1e9 + 0.9], "duckdb": [1e9]})
    assert timed == {"batcher": ["q"], "duckdb": ["q"]}
    _registry(monkeypatch, {"batcher": _const([1e9 + 0.9])})
    ((_, _, check),) = build_requests("tpch", None, "batcher", ["q"], references)
    assert check.check(pa.table({"x": [1e9 + 0.9]})) == (True, "ok")
    assert not check.check(pa.table({"x": [1e9 + 1.8]}))[0]
    assert check.check(pa.table({"x": [1e9 - 0.9]})) == (True, "ok")


def test_requests_carry_the_cases_order_keys(monkeypatch) -> None:
    from concurrency.client import build_requests

    good = pa.table(_hundred_and_one())
    swapped = good.take([1, 0, *range(2, 101)])
    _registry(monkeypatch, {"batcher": lambda: good, "duckdb": None}, ordered_by=(("k", False),))
    references = {"q": (good, column_classes([good]))}
    ((name, _, check),) = build_requests("tpch", None, "batcher", ["q"], references)
    assert name == "q"
    assert check.check(good) == (True, "ok")
    assert not check.check(swapped)[0]
    # An engine that cannot express the case gets no request for it.
    assert build_requests("tpch", None, "duckdb", ["q"], references) == []


def test_process_clients_receive_the_gates_references_exactly(monkeypatch) -> None:
    import concurrency.run as concurrency_run
    from concurrency.client import load_references

    letters = pa.chunked_array(
        [pa.array(["a"]).dictionary_encode(), pa.array(["b"]).dictionary_encode()]
    )
    references = {
        "q1": (pa.table({"d": [Decimal("1.10"), None], "b": [b"\x00", b"\xff"]}), {"d": "str"}),
        "q2": (pa.table({"x": [float("nan"), -0.0]}), {"x": "float"}),
        "q3": (pa.table({"s": letters}), {"s": "str"}),
    }
    received = {}

    def fake_spawn(args, engine, cases, payload, n):
        received.update(load_references(payload))
        return []

    monkeypatch.setattr(concurrency_run, "_spawn_clients", fake_spawn)
    concurrency_run._run_processes(SimpleNamespace(), "batcher", list(references), references, 2)
    assert received.keys() == references.keys()
    for name, (table, classes) in references.items():
        got, got_classes = received[name]
        assert got_classes == classes
        # `repr` rather than `Table.equals`, which holds NaN unequal to itself; it keeps NaN,
        # -0.0, the decimal scale and the bytes all distinct.
        assert got.schema == table.schema
        assert repr(got.to_pylist()) == repr(table.to_pylist())
