"""The comparison class each engine's column type reconciles to, across the whole lineup.

Engines type one answer differently (DuckDB's ``Decimal`` sum against Batcher's ``int64``), so
the gate compares values in a class wide enough for every engine's type rather than in any one
engine's type. `compare` casts each column into its class before comparing; `promotions` says
which of the underlying type differences are expected.
"""

from __future__ import annotations

import pyarrow as pa

from .names import canonical_names

# Comparison classes a column can be reconciled to, in widening order: a column's class
# across engines is the widest any engine assigns it.
_INT, _FLOAT, _BOOL, _STR = "int", "float", "bool", "str"
# A decimal class carries its scale, ``"dec:<scale>"``, and compares *exactly*. Routing a
# decimal through float64 made ``10000000000000000.01`` equal ``.02``: float64 has ~16
# significant digits and that value needs 19. Two decimals, or a decimal and an integer
# (DuckDB's ``Decimal`` sum against Batcher's ``int64``), are compared as decimal256 at the
# wider scale, which represents both sides without rounding.
_DEC = "dec:"
_DEC_PRECISION = 76
_DEC_MAX_SCALE = 38  # keeps 38 integer digits free: every decimal128 and every int64 fits


def _is_dec(cls: str) -> bool:
    return cls.startswith(_DEC)


def _scale(cls: str) -> int:
    return int(cls[len(_DEC) :])


def _class_of(dtype: pa.DataType) -> str:
    """The comparison class of one engine's column type."""
    if pa.types.is_boolean(dtype):
        return _BOOL
    if pa.types.is_integer(dtype):
        return _INT
    if pa.types.is_decimal(dtype):
        return f"{_DEC}{min(dtype.scale, _DEC_MAX_SCALE)}"
    if pa.types.is_floating(dtype):
        return _FLOAT
    return _STR


def _widen(a: str, b: str) -> str:
    """Reconcile two engines' classes for the same column.

    Exact classes stay exact where both sides can be represented without rounding: two
    decimals widen to the larger scale, and an integer joins a decimal at its scale. Only a
    genuine float on either side makes the column tolerance-compared, and anything mixed
    with a non-numeric class falls back to string equality.
    """
    if a == b:
        return a
    if _is_dec(a) and _is_dec(b):
        return f"{_DEC}{max(_scale(a), _scale(b))}"
    if _is_dec(a) and b == _INT:
        return a
    if _is_dec(b) and a == _INT:
        return b
    numeric = {_INT, _FLOAT}
    if (a in numeric or _is_dec(a)) and (b in numeric or _is_dec(b)):
        return _FLOAT
    return _STR


def _is_exact(cls: str) -> bool:
    """Is `cls` compared exactly (as opposed to within a float tolerance)?"""
    return cls != _FLOAT


def column_classes(tables: list[pa.Table]) -> dict[str, str]:
    """The comparison class of every column, reconciled across all engines' outputs.

    Columns are keyed by `canonical_column_name`: SQL identifiers are case-insensitive, and
    for a *derived* column the engines invent different names for the same expression.

    Args:
        tables: Every engine's result for one query.

    Returns:
        Canonical column name mapped to its comparison class.
    """
    classes: dict[str, str] = {}
    for table in tables:
        for key, col_field in zip(canonical_names(table), table.schema, strict=True):
            cls = _class_of(col_field.type)
            classes[key] = _widen(classes[key], cls) if key in classes else cls
    return classes
