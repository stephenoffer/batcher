"""A result the correctness gate accepted, held so later repeats can be checked against it.

`compare` judges a case once. A harness that repeats the case, the concurrency benchmark,
has to judge every repeat, and must judge it exactly as `compare` did: a stricter check
reports a correct answer as wrong, and a looser one lets a wrong answer through.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pyarrow as pa

from .classes import column_classes
from .compare import RowSet, _guarded_match, to_rowset
from .names import canonical_names
from .order import order_violation

__all__ = ["AcceptedResult"]


@dataclass(frozen=True)
class AcceptedResult:
    """A result the correctness gate accepted, kept to check later repeats of the same query.

    The concurrency harness checks every response, not only the first, because a wrong
    answer that appears only at 16-way concurrency is exactly what a QPS number hides. It
    checks with the gate's own comparator rather than an exact digest. One engine repeating
    a parallel float sum can move the last bits between runs, and rows tied under an
    ``ORDER BY`` can come back in either order. The gate accepts both, so a stricter repeat
    check would report a correct answer as wrong. The reference is canonicalized once, here,
    so each check canonicalizes only the response.
    """

    names: tuple[str, ...]
    classes: dict[str, str]
    rows: RowSet
    ordered_by: tuple = ()

    @classmethod
    def of(
        cls, table: pa.Table, ordered_by: Sequence = (), classes: dict[str, str] | None = None
    ) -> AcceptedResult:
        """Hold `table`, the gate's reference answer, with the query's ``ORDER BY`` keys.

        Pass the ``classes`` `compare` reconciled across the lineup (`CompareResult.classes`)
        to check a repeat exactly as the gate checked the first answer; without them the
        classes are read off `table` alone.
        """
        classes = classes or column_classes([table])
        names = tuple(sorted(canonical_names(table)))
        return cls(names, classes, to_rowset(table, classes), tuple(ordered_by))

    def check(self, table: pa.Table) -> tuple[bool, str]:
        """Whether `table` is the accepted answer again, judged as the gate judged it."""
        names = tuple(sorted(canonical_names(table)))
        if names != self.names:
            return False, f"column mismatch: {list(self.names)} vs {list(names)}"
        ok, why = _guarded_match(self.rows, table, self.classes)
        if not ok:
            return False, why
        violation = order_violation(table, list(self.ordered_by))
        return (True, "ok") if violation is None else (False, violation)
