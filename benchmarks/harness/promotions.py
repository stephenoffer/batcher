"""Why two engines type the same answer differently: the permitted promotions, by dialect.

The correctness gate compares values after reconciling types (`classes.column_classes`),
because engines legitimately type one answer differently: DuckDB returns an integer `SUM` as
``HUGEINT`` where Batcher returns ``int64``, and the rows are the same rows. So a type
difference across engines is never a failure. It is still a difference, and an unnamed one
is how a real change of type slips past a reader. Each difference the gate sees is therefore
reported with a disposition: the policy below that permits it, or ``unexplained``.

A policy says only that the *types* may differ this way. It never excuses a value: the value
comparison runs whatever this module says, so no entry here can hide a row mismatch.

Entries are measured, not anticipated: each policy is here because a run needed it, and it
states the documented rule behind the difference rather than only the instance seen. Each
names the reference dialect, the two types, why the difference is legitimate and a citation
a reader can check. A pair no policy covers reads ``unexplained`` in the run's output until
someone establishes why.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pyarrow as pa

from .names import canonical_names

__all__ = [
    "DIALECT",
    "PERMITTED_PROMOTIONS",
    "UNEXPLAINED",
    "Promotion",
    "disposition",
    "type_differences",
]

#: The SQL dialect each reference engine speaks. Two bindings of one engine share one.
DIALECT = {"duckdb": "duckdb", "duckdb_arrow": "duckdb"}

#: What a type difference without a policy reads as.
UNEXPLAINED = "unexplained"


@dataclass(frozen=True)
class Promotion:
    """One way the reference dialect and Batcher may type the same column differently."""

    name: str
    dialect: str
    reference: Callable[[pa.DataType], bool]
    other: Callable[[pa.DataType], bool]
    reason: str
    citation: str

    def permits(self, dialect: str, reference: pa.DataType, other: pa.DataType) -> bool:
        return dialect == self.dialect and self.reference(reference) and self.other(other)


def _narrow_int(t: pa.DataType) -> bool:
    return pa.types.is_int8(t) or pa.types.is_int16(t) or pa.types.is_int32(t)


def _narrow_float(t: pa.DataType) -> bool:
    return pa.types.is_float16(t) or pa.types.is_float32(t)


PERMITTED_PROMOTIONS: tuple[Promotion, ...] = (
    Promotion(
        name="hugeint-sum",
        dialect="duckdb",
        reference=lambda t: t == pa.decimal128(38, 0),
        other=pa.types.is_int64,
        reason=(
            "DuckDB widens an integer SUM to HUGEINT, which reaches Arrow as decimal128(38, 0). "
            "Batcher keeps int64 and raises on overflow instead of widening."
        ),
        citation="tests/differential/test_diff_spill_numeric_edges.py, module docstring",
    ),
    Promotion(
        name="boundary-widening",
        dialect="duckdb",
        reference=lambda t: _narrow_int(t) or _narrow_float(t),
        other=lambda t: pa.types.is_int64(t) or pa.types.is_float64(t),
        reason=(
            "Batcher normalizes Int8/16/32 to Int64 and Float16/32 to Float64 once, at the "
            "engine boundary, so a narrow input column comes back wide."
        ),
        citation=".claude/rules/python-control-plane.md, 'The FFI boundary'",
    ),
)


def disposition(reference_engine: str, reference: pa.DataType, other: pa.DataType) -> str:
    """The policy permitting `other` where the reference engine returned `reference`.

    Args:
        reference_engine: The engine the result was compared against.
        reference: That engine's Arrow type for the column.
        other: The engine under test's Arrow type for the column.

    Returns:
        The permitting policy's name, or ``"unexplained"`` when none does.
    """
    dialect = DIALECT.get(reference_engine, reference_engine)
    for promotion in PERMITTED_PROMOTIONS:
        if promotion.permits(dialect, reference, other):
            return promotion.name
    return UNEXPLAINED


def _type_pairs(reference: pa.Table, other: pa.Table) -> list[tuple[str, pa.DataType, pa.DataType]]:
    """``(name, reference type, other type)`` for every column typed differently, by name."""
    ref_types = dict(zip(canonical_names(reference), reference.schema.types, strict=True))
    oth_types = dict(zip(canonical_names(other), other.schema.types, strict=True))
    return [
        (name, ref_types[name], oth_types[name])
        for name in sorted(ref_types.keys() & oth_types.keys())
        if ref_types[name] != oth_types[name]
    ]


def type_differences(reference: pa.Table, other: pa.Table) -> list[str]:
    """Every column whose Arrow type differs between two results, by canonical name.

    The value comparison reconciles types on purpose (DuckDB's ``Decimal`` against
    Batcher's ``int64`` is the same answer), so it cannot by itself support a claim that
    two paths return identical *types*. This is the separate schema check that can.

    Args:
        reference: The reference result.
        other: The result under test.

    Returns:
        ``"<column>: <ref type> vs <other type>"`` per differing column, in name order.
    """
    return [f"{name}: {a} vs {b}" for name, a, b in _type_pairs(reference, other)]
