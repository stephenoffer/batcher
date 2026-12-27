"""`Dataset.shuffle`: a seeded permutation that is the same however the plan was run.

A row's place comes from hashing something that names the row. Over a plain scan that is its
position in the source, which every worker split and retry preserves. Nothing else has a
position to rely on: a group-by or a join hands its rows on in whatever order the hash tables
and the shuffle left them, so numbering them would give each run its own permutation. There the
row is named by its content, and equal rows by a count among themselves. Equal rows cannot be
told apart, so which of them takes which count does not show.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa

if TYPE_CHECKING:
    from batcher.api.dataset.frame import Dataset
    from batcher.plan.expr_ir import Expr

_KEY, _ROW, _A, _B = (f"__bc_shuffle_{part}" for part in ("key", "row", "a", "b"))


def build_shuffle(ds: Dataset, seed: int) -> Dataset:
    """`ds` in the order `seed` selects."""
    from batcher.api.dataset._build.core import position_draw
    from batcher.plan.expr_ir import Col
    from batcher.plan.expr_ir.constructors import hash_rows
    from batcher.plan.expr_ir.nodes import row_number
    from batcher.plan.logical.transforms import is_streamable

    content = None if is_streamable(ds._plan) else _content(ds)
    if content is None:
        # The position breaks the ties of a 31-bit key, so no run's arrival order does.
        keyed = ds.with_row_index(_ROW).with_columns(**{_KEY: position_draw(_ROW, seed)})
        return keyed.sort([_KEY, _ROW]).drop(_KEY, _ROW)
    # Two digests, because one of 64 bits collides somewhere in a few billion rows.
    named = ds.with_columns(**{_A: hash_rows(*content), _B: hash_rows(*content, seed=1)})
    counted = named.with_columns(**{_ROW: row_number().over(partition_by=[_A, _B], order_by=[_A])})
    keyed = counted.with_columns(**{_KEY: hash_rows(Col(_A), Col(_B), Col(_ROW), seed=seed)})
    return keyed.sort([_KEY, _A, _B, _ROW]).drop(_KEY, _A, _B, _ROW)


def _content(ds: Dataset) -> list[Expr] | None:
    """Expressions that together hold every value of a row, or None if one cannot be hashed."""
    from batcher.plan.expr_ir import Col

    out: list[Expr] = []
    for field in ds.schema:
        parts = _hashable(Col(field.name), field.type)
        if parts is None:
            return None
        out += parts
    return out or None


def _hashable(value: Expr, dtype: pa.DataType) -> list[Expr] | None:
    """`value` as what `hash_rows` accepts: a struct by its fields, a map or its like not at all."""
    if pa.types.is_struct(dtype):
        out = [value.is_null()]
        for field in dtype:
            parts = _hashable(value.struct.field(field.name), field.type)
            if parts is None:
                return None
            out += parts
        return out
    element = dtype
    while pa.types.is_list(element) or pa.types.is_large_list(element):
        element = element.value_type
    return None if pa.types.is_nested(element) else [value]
