"""The per-signature priors describe data, so they must not be split per machine class.

`metadata.hardware_scope` draws the line at what a stored value *describes*: scope a
machine-unit measurement, and never scope a statement about data, because scoping those
"would fragment the statistics that took the most work to collect, turning a well-calibrated
fleet into N poorly-calibrated ones for no gain".

Both priors here are on the data side of that line — a breaker's shuffled row count and an
aggregate's `groups / input_rows` ratio — and each is
recorded on the *driver* from the whole query's figures, never per shard. So the same query
planned single-node and then distributed was writing two entries for identical data, and
neither run could inform the other.
"""

from __future__ import annotations

import pytest

from batcher.kyber.learned_tuning.priors import learned_shuffle_rows, record_partition_rows
from batcher.kyber.measured_selectivity import measured_group_reductions
from batcher.metadata import MetadataHub
from batcher.metadata.backends.in_process import InProcessBackend
from batcher.metadata.hardware_scope import planning_for

pytestmark = pytest.mark.unit


def _hub() -> MetadataHub:
    return MetadataHub(InProcessBackend())


def test_measured_shuffle_rows_are_visible_from_another_machine_class() -> None:
    hub = _hub()
    for _ in range(8):  # clear the reader's confidence gate
        record_partition_rows(hub, "sig", 8_000_000.0)
    local = learned_shuffle_rows(hub, "sig")
    assert local is not None, "the writer's own reader must see it"
    with planning_for("worker-class"):
        assert learned_shuffle_rows(hub, "sig") == local


def test_a_measured_group_reduction_is_visible_from_another_machine_class() -> None:
    from batcher.plan.feedback import OperatorFeedback
    from batcher.plan.ids import OpId

    hub = _hub()
    for _ in range(8):  # clear the fold's confidence gate
        hub.record(
            OperatorFeedback(
                op_id=OpId(0),
                kind="aggregate",
                n_actual=10,
                t_op_ms=1.0,
                m_peak_bytes=0,
                selectivity=10 / 1_000_000,
                batch_size=16384,
                n_input=1_000_000,
                signature="sig",
                hw_fingerprint="driver-class",
            )
        )
    local = measured_group_reductions(hub).get("sig")
    assert local is not None, "the writer's own reader must see it"
    with planning_for("worker-class"):
        assert measured_group_reductions(hub).get("sig") == local
