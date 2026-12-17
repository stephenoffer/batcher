"""A3: a pin is never silently dropped, a contradictory pair fails before dispatch, and a hint
is negotiated rather than refused.

Two halves. `negotiate` is the vocabulary: hard caps, reservations and pins bind; desired
values and soft triggers are moved into what binds. `Dataset.collect` is the entry point that
uses it: `num_workers=4` beside `distributed=False` used to run in this process with the
worker count ignored, and now raises before anything is dispatched.
"""

from __future__ import annotations

import math
import warnings

import pytest

import batcher as bt
from batcher._internal.errors import PlanError
from batcher.api.dataset import frame
from batcher.plan.resource import Constraint, negotiate

pytestmark = pytest.mark.unit


def _cap(high: float, source: str = "cap", reason: str = "") -> Constraint:
    return Constraint(
        "devices", "hard_cap", high=high, unit="devices", source=source, reason=reason
    )


def _pin(value: float, source: str = "pin") -> Constraint:
    return Constraint("devices", "pin", value, value, unit="devices", source=source)


class TestNegotiate:
    def test_a_pin_above_a_hard_cap_is_refused_naming_both(self) -> None:
        with pytest.raises(PlanError) as err:
            negotiate([_pin(4, "num_gpus=4"), _cap(1, "healthy devices", "3 failed")], func="f")
        message = str(err.value)
        assert "num_gpus=4 needs 4 devices" in message
        assert "healthy devices allows at most 1 device (3 failed)" in message

    def test_two_pins_that_disagree_are_refused(self) -> None:
        with pytest.raises(PlanError, match="a=2 needs 2 devices, but b=1 allows 1 device"):
            negotiate([_pin(2, "a=2"), _pin(1, "b=1")], func="f")

    def test_a_reservation_the_cap_cannot_hold_is_refused(self) -> None:
        reserve = Constraint("memory", "reservation", low=8, unit="bytes", source="per task")
        cap = Constraint("memory", "hard_cap", high=4, unit="bytes", source="node memory")
        with pytest.raises(PlanError, match="per task needs at least 8 bytes"):
            negotiate([reserve, cap], func="f")

    def test_a_pin_inside_the_cap_settles_on_the_pin(self) -> None:
        settled = negotiate([_pin(2), _cap(4)], func="f")["devices"]
        assert (settled.low, settled.high) == (2, 2)

    def test_a_hint_above_the_cap_is_negotiated_down_not_refused(self) -> None:
        hint = Constraint("devices", "desired", 4, 4, unit="devices", source="fill")
        settled = negotiate([hint, _cap(1)], func="f")["devices"]
        assert [(c.source, c.low, c.high) for c in settled.negotiated] == [("fill", 1, 1)]

    def test_a_hint_yields_to_a_pin(self) -> None:
        hint = Constraint("devices", "desired", 8, 8, unit="devices", source="fill")
        settled = negotiate([hint, _pin(3)], func="f")["devices"]
        assert [(c.low, c.high) for c in settled.negotiated] == [(3, 3)]

    def test_a_soft_trigger_never_refuses(self) -> None:
        trigger = Constraint("memory", "soft_trigger", 9, 9, unit="bytes", source="spill at")
        cap = Constraint("memory", "hard_cap", high=4, unit="bytes", source="budget")
        settled = negotiate([trigger, cap], func="f")["memory"]
        assert [(c.kind, c.high) for c in settled.negotiated] == [("soft_trigger", 4)]

    def test_resources_settle_independently(self) -> None:
        other = Constraint("memory", "pin", 1, 1, unit="bytes", source="m")
        settled = negotiate([_pin(2), other], func="f")
        assert {name: (s.low, s.high) for name, s in settled.items()} == {
            "devices": (2, 2),
            "memory": (1, 1),
        }

    def test_nothing_binding_leaves_the_range_open(self) -> None:
        hint = Constraint("devices", "desired", 5, 5, unit="devices", source="fill")
        settled = negotiate([hint], func="f")["devices"]
        assert (settled.low, settled.high) == (0, math.inf)
        assert settled.negotiated == (hint,)

    def test_an_inverted_constraint_is_a_programming_error(self) -> None:
        with pytest.raises(ValueError, match="low 2 > high 1"):
            Constraint("devices", "pin", 2, 1)


@pytest.fixture
def dispatched(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Every call that got past the pin check to the executor, with its arguments."""
    calls: list[dict] = []

    def record(plan, sources, columns, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(kwargs)
        return None

    monkeypatch.setattr(frame, "_collect", record)
    return calls


def _ds() -> bt.Dataset:
    return bt.from_pydict({"k": [1, 2, 1], "v": [1, 2, 3]})


class TestCollectPins:
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"distributed": False, "num_workers": 4},
                "num_workers=4 needs 4 cluster workers, but distributed=False allows 0 "
                "cluster workers (it runs the query in this process)",
            ),
            (
                {"distributed": False, "transport": "flight"},
                "transport='flight' needs at least 1 cluster worker (a transport carries data "
                "between cluster workers), but distributed=False allows 0 cluster workers",
            ),
            (
                {"distributed": False, "adaptive": True, "spill": True},
                "spill=True needs at least 1 forced spill, but adaptive=True allows 0 forced "
                "spills (the staged loop spills a stage only under measured memory pressure)",
            ),
        ],
    )
    def test_a_conflicting_pin_is_refused_before_dispatch(
        self, dispatched: list[dict], kwargs: dict, expected: str
    ) -> None:
        with pytest.raises(PlanError) as err:
            _ds().collect(**kwargs)
        assert expected in str(err.value)
        assert dispatched == []

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"num_workers": 0}, "num_workers must be >= 1, got 0"),
            ({"num_workers": True}, "num_workers must be an integer"),
            ({"num_partitions": 0}, "num_partitions must be >= 1, got 0"),
            ({"transport": "carrier-pigeon"}, "transport must be one of"),
            ({"distributed": "never"}, "distributed must be True, False or 'auto'"),
            ({"adaptive": "yes"}, "adaptive must be True, False or 'auto'"),
        ],
    )
    def test_a_pin_outside_its_unit_is_refused_before_dispatch(
        self, dispatched: list[dict], kwargs: dict, expected: str
    ) -> None:
        with pytest.raises(PlanError, match=expected):
            _ds().collect(**kwargs)
        assert dispatched == []

    @pytest.mark.parametrize("distributed", ["auto", True])
    def test_a_cluster_pin_beside_a_route_that_allows_it_goes_through(
        self, dispatched: list[dict], distributed: bool | str
    ) -> None:
        """`"auto"` is negotiable, so a worker count beside it waits for the cluster route."""
        _ds().collect(distributed=distributed, num_workers=4, transport="flight")
        assert [(c["distributed"], c["num_workers"], c["transport"]) for c in dispatched] == [
            (distributed, 4, "flight")
        ]

    def test_a_forced_spill_beside_auto_adaptivity_goes_through(
        self, dispatched: list[dict]
    ) -> None:
        _ds().collect(distributed=False, spill=True, adaptive="auto")
        assert [(c["spill"], c["adaptive"]) for c in dispatched] == [(True, "auto")]

    @pytest.mark.parametrize(
        ("kwargs", "ignored"),
        [
            ({"num_partitions": 4}, ["num_partitions=4"]),
            ({"distributed": True, "num_partitions": 4}, ["num_partitions=4"]),
            ({"distributed": True, "spill": True}, ["spill=True"]),
            (
                {"distributed": True, "spill": True, "num_partitions": 4},
                ["num_partitions=4", "spill=True"],
            ),
        ],
    )
    def test_a_pin_that_does_nothing_where_callers_pass_it_warns(
        self, dispatched: list[dict], kwargs: dict, ignored: list[str]
    ) -> None:
        with pytest.warns(FutureWarning) as record:
            _ds().collect(**kwargs)
        said = sorted(str(w.message).removeprefix("collect(): ") for w in record)
        assert [m.split(" has no effect here")[0] for m in said] == ignored
        assert len(dispatched) == 1


def test_num_partitions_with_a_forced_spill_spills_and_does_not_warn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: where the argument does act, it reaches the spill and nothing warns."""
    import batcher.dist.spill as spill

    buckets: list[int] = []
    real = spill.spill_collect

    def spy(plan, sources, num_partitions):  # type: ignore[no-untyped-def]
        buckets.append(num_partitions)
        return real(plan, sources, num_partitions)

    monkeypatch.setattr(spill, "spill_collect", spy)
    query = _ds().group_by("k").agg(s=bt.col("v").sum()).sort("k")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        table = query.collect(distributed=False, spill=True, num_partitions=4)
    assert buckets == [4]
    assert table.to_pydict() == {"k": [1, 2], "s": [4, 2]}
