"""Numeric scalers — fit summary statistics, transform with an `Expr` projection.

Every scaler's `fit` is a single global aggregate (mean / min / max / quantiles) over
the existing mergeable runtime, and `transform` is an ordinary arithmetic `Expr` added
with `with_columns` — so the scaled column is computed in the engine, distributed and
spillable, never in per-row Python. Statistics are read back to the driver once and
become constants in the transform expression.
"""

from __future__ import annotations

import functools
import math
import operator
from typing import TYPE_CHECKING

from batcher._internal.errors import PlanError
from batcher.ml.preprocessors.base import (
    Preprocessor,
    columns_arg,
    fit_aggregate,
    nan_as_null,
    output_columns_arg,
    output_pairs,
)
from batcher.plan.expr_ir import col, when
from batcher.plan.expr_ir.constructors import array

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from batcher.api.dataset import Dataset
    from batcher.plan.expr_ir import Expr

__all__ = [
    "MaxAbsScaler",
    "MinMaxScaler",
    "Normalizer",
    "RobustScaler",
    "StandardScaler",
    "VectorScaler",
]


def _check_columns(columns: str | Sequence[str]) -> list[str]:
    """Normalize a scaler's `columns`, accepting a single name or a sequence."""
    return columns_arg(columns, what="a scaler")


class StandardScaler(Preprocessor):
    """Standardize columns to zero mean and unit variance: ``(x - mean) / std``.

    `std` is the **population** standard deviation (``ddof=0``, matching
    scikit-learn), derived from the engine's numerically stable (Welford) variance
    aggregate rather than the naive ``E[x^2] - E[x]^2``, which loses all precision
    to catastrophic cancellation on a large-magnitude column (e.g. values near
    ``1e8`` gave ``std=sqrt(2)`` instead of the true ``sqrt(1.25)``). A constant
    column (zero variance) scales by 1.0 (the column becomes its centered value),
    never dividing by zero.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import StandardScaler
            >>> ds = bt.from_pydict({"x": [1.0, 3.0]})
            >>> StandardScaler(["x"]).fit_transform(ds).to_pydict()
            {'x': [-1.0, 1.0]}

            >>> StandardScaler("x", output_columns="x_std").fit_transform(ds).to_pydict()
            {'x': [1.0, 3.0], 'x_std': [-1.0, 1.0]}

    Args:
        columns: the numeric columns to standardize (replaced in place).
        with_mean: subtract the mean (center) when True.
        with_std: divide by the standard deviation (scale) when True.
        output_columns: write each result to this column instead of over its input, one
            name per column in order, keeping the inputs (Ray Data's ``output_columns``).
            ``None`` (the default) rewrites the columns in place.
    """

    numeric_only = True

    __slots__ = ("columns", "mean_", "output_columns", "scale_", "with_mean", "with_std")

    def __init__(
        self,
        columns: str | Sequence[str],
        *,
        with_mean: bool = True,
        with_std: bool = True,
        output_columns: str | Sequence[str] | None = None,
    ) -> None:
        self.columns = _check_columns(columns)
        self.output_columns = output_columns_arg(
            self.columns, output_columns, what="StandardScaler"
        )
        self.with_mean = with_mean
        self.with_std = with_std
        self.mean_: dict[str, float] = {}
        self.scale_: dict[str, float] = {}

    def fit(self, ds: Dataset) -> StandardScaler:
        """Learn each column's mean and population standard deviation from `ds`.

        Unlike `transform`, which only builds a lazy plan, `fit` executes: it runs a
        query over `ds` now and reads the learned state back to the driver.

        Both come from one mergeable pass: `mean_[c]` is ``E[x]`` and `scale_[c]` is
        the population standard deviation from the engine's stable variance aggregate
        (1.0 for a zero-variance column).

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import StandardScaler
                >>> pre = StandardScaler(["x"]).fit(bt.from_pydict({"x": [1.0, 3.0]}))
                >>> pre.mean_, pre.scale_
                ({'x': 2.0}, {'x': 1.0})

        Args:
            ds: The dataset to compute the per-column mean and std from.

        Returns:
            ``self``, fitted.
        """
        self._check_numeric(ds)
        ds = nan_as_null(ds, self.columns)
        aggs = {}
        for c in self.columns:
            aggs[f"{c}__m"] = col(c).mean()
            # Sample variance (ddof=1) + count → population variance, using the engine's
            # numerically stable (Welford) aggregate. The old `E[x^2] - E[x]^2` form
            # cancelled catastrophically on large-magnitude columns (x^2 overflows f64's
            # 2^53 exact-integer range), yielding a badly wrong std.
            aggs[f"{c}__v"] = col(c).var()
            aggs[f"{c}__n"] = col(c).count()
        cell = fit_aggregate(ds, aggs)
        for c in self.columns:
            mean = cell[f"{c}__m"]
            svar = cell[f"{c}__v"]
            n = cell[f"{c}__n"]
            mean = 0.0 if mean is None else float(mean)
            # Convert sample variance (n-1 denominator) to population variance (n),
            # matching scikit-learn's ddof=0; a column with <2 values has zero variance.
            if svar is None or n is None or int(n) < 2:
                var = 0.0
            else:
                n = int(n)
                var = max(float(svar) * (n - 1) / n, 0.0)
            self.mean_[c] = mean
            self.scale_[c] = math.sqrt(var) if (self.with_std and var > 0.0) else 1.0
        self._fitted = True
        return self

    def transform(self, ds: Dataset) -> Dataset:
        """Replace each column with its standardized value ``(x - mean) / std``.

        Uses the statistics learned in `fit`; only the fitted columns are rewritten,
        all others pass through unchanged.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import StandardScaler
                >>> ds = bt.from_pydict({"x": [1.0, 3.0]})
                >>> pre = StandardScaler(["x"]).fit(ds)
                >>> pre.transform(bt.from_pydict({"x": [2.0, 4.0]})).to_pydict()
                {'x': [0.0, 2.0]}

        Args:
            ds: The dataset to standardize.

        Returns:
            A new lazy `Dataset` with the fitted columns standardized in place.
        """
        self._require_fitted()
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            expr = col(c)
            if self.with_mean:
                expr = expr - self.mean_[c]
            if self.with_std and self.scale_[c] != 1.0:
                expr = expr / self.scale_[c]
            new[out] = expr
        return ds.with_columns(**new)

    def inverse_transform(self, ds: Dataset) -> Dataset:
        """Undo the standardization: ``x = z * std + mean``, written back to each source column.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import StandardScaler
                >>> pre = StandardScaler("x").fit(bt.from_pydict({"x": [1.0, 3.0]}))
                >>> pre.inverse_transform(bt.from_pydict({"x": [-1.0, 0.0]})).to_pydict()
                {'x': [1.0, 2.0]}

        Args:
            ds: A dataset holding the standardized (output) columns.

        Returns:
            A new lazy `Dataset` with each source column restored.
        """
        self._require_fitted()
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            expr = col(out)
            if self.with_std and self.scale_[c] != 1.0:
                expr = expr * self.scale_[c]
            if self.with_mean:
                expr = expr + self.mean_[c]
            new[c] = expr
        return ds.with_columns(**new)


class MinMaxScaler(Preprocessor):
    """Scale columns into ``feature_range`` (default ``[0, 1]``) by min and max.

    ``x' = (x - min) / (max - min) * (hi - lo) + lo``. A constant column maps to
    `lo` (range collapses), never dividing by zero.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import MinMaxScaler
            >>> ds = bt.from_pydict({"x": [0.0, 5.0, 10.0]})
            >>> MinMaxScaler(["x"]).fit_transform(ds).to_pydict()
            {'x': [0.0, 0.5, 1.0]}

            >>> MinMaxScaler("x", output_columns=["x01"]).fit_transform(ds).to_pydict()
            {'x': [0.0, 5.0, 10.0], 'x01': [0.0, 0.5, 1.0]}

    Args:
        columns: the numeric columns to scale (replaced in place).
        feature_range: the ``(lo, hi)`` target range (``hi`` must exceed ``lo``).
        output_columns: write each result to this column instead of over its input, one
            name per column in order, keeping the inputs (Ray Data's ``output_columns``).
            ``None`` (the default) rewrites the columns in place.
    """

    numeric_only = True

    __slots__ = ("columns", "data_max_", "data_min_", "feature_range", "output_columns")

    def __init__(
        self,
        columns: str | Sequence[str],
        *,
        feature_range: tuple[float, float] = (0.0, 1.0),
        output_columns: str | Sequence[str] | None = None,
    ) -> None:
        self.columns = _check_columns(columns)
        self.output_columns = output_columns_arg(self.columns, output_columns, what="MinMaxScaler")
        lo, hi = feature_range
        if hi <= lo:
            raise PlanError(f"feature_range must be (lo, hi) with hi > lo, got {feature_range}")
        self.feature_range = (float(lo), float(hi))
        self.data_min_: dict[str, float] = {}
        self.data_max_: dict[str, float] = {}

    def fit(self, ds: Dataset) -> MinMaxScaler:
        """Learn each column's min and max from `ds` (one mergeable aggregate).

        Unlike `transform`, which only builds a lazy plan, `fit` executes: it runs a
        query over `ds` now and reads the learned state back to the driver.

        Stored as `data_min_[c]` / `data_max_[c]`; `transform` reads them as constants.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MinMaxScaler
                >>> pre = MinMaxScaler(["x"]).fit(bt.from_pydict({"x": [0.0, 5.0, 10.0]}))
                >>> pre.data_min_, pre.data_max_
                ({'x': 0.0}, {'x': 10.0})

        Args:
            ds: The dataset to compute the per-column min and max from.

        Returns:
            ``self``, fitted.
        """
        self._check_numeric(ds)
        ds = nan_as_null(ds, self.columns)
        aggs = {}
        for c in self.columns:
            aggs[f"{c}__min"] = col(c).min()
            aggs[f"{c}__max"] = col(c).max()
        cell = fit_aggregate(ds, aggs)
        for c in self.columns:
            lo = cell[f"{c}__min"]
            hi = cell[f"{c}__max"]
            self.data_min_[c] = 0.0 if lo is None else float(lo)
            self.data_max_[c] = 0.0 if hi is None else float(hi)
        self._fitted = True
        return self

    def transform(self, ds: Dataset) -> Dataset:
        """Rescale each fitted column into ``feature_range`` in place.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MinMaxScaler
                >>> ds = bt.from_pydict({"x": [0.0, 5.0, 10.0]})
                >>> MinMaxScaler(["x"]).fit(ds).transform(ds).to_pydict()
                {'x': [0.0, 0.5, 1.0]}

        Args:
            ds: The dataset to rescale.

        Returns:
            A new lazy `Dataset` with the fitted columns rescaled in place.
        """
        self._require_fitted()
        lo, hi = self.feature_range
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            span = self.data_max_[c] - self.data_min_[c]
            if span == 0.0:
                new[out] = col(c) * 0.0 + lo
            else:
                scaled = (col(c) - self.data_min_[c]) / span
                new[out] = scaled * (hi - lo) + lo if (hi - lo) != 1.0 or lo != 0.0 else scaled
        return ds.with_columns(**new)

    def inverse_transform(self, ds: Dataset) -> Dataset:
        """Undo the rescaling back to each column's fitted ``[min, max]``.

        A constant column (``min == max``) maps every value back to that constant, which is
        the only value it ever held.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MinMaxScaler
                >>> pre = MinMaxScaler("x").fit(bt.from_pydict({"x": [0.0, 10.0]}))
                >>> pre.inverse_transform(bt.from_pydict({"x": [0.25, 1.0]})).to_pydict()
                {'x': [2.5, 10.0]}

        Args:
            ds: A dataset holding the rescaled (output) columns.

        Returns:
            A new lazy `Dataset` with each source column restored.
        """
        self._require_fitted()
        lo, hi = self.feature_range
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            span = self.data_max_[c] - self.data_min_[c]
            if span == 0.0:
                new[c] = col(out) * 0.0 + self.data_min_[c]
            else:
                new[c] = (col(out) - lo) / (hi - lo) * span + self.data_min_[c]
        return ds.with_columns(**new)


class MaxAbsScaler(Preprocessor):
    """Scale each column by its maximum absolute value into ``[-1, 1]``.

    ``x' = x / max(|x|)``; preserves sparsity (no centering). An all-zero column is
    left unchanged (scale 1.0).

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import MaxAbsScaler
            >>> ds = bt.from_pydict({"x": [-2.0, 1.0, 4.0]})
            >>> MaxAbsScaler(["x"]).fit_transform(ds).to_pydict()
            {'x': [-0.5, 0.25, 1.0]}

            >>> MaxAbsScaler("x", output_columns="x_abs").fit_transform(ds).to_pydict()
            {'x': [-2.0, 1.0, 4.0], 'x_abs': [-0.5, 0.25, 1.0]}

    Args:
        columns: the numeric columns to scale (replaced in place).
        output_columns: write each result to this column instead of over its input, one
            name per column in order, keeping the inputs (Ray Data's ``output_columns``).
            ``None`` (the default) rewrites the columns in place.
    """

    numeric_only = True

    __slots__ = ("columns", "max_abs_", "output_columns")

    def __init__(
        self, columns: str | Sequence[str], *, output_columns: str | Sequence[str] | None = None
    ) -> None:
        self.columns = _check_columns(columns)
        self.output_columns = output_columns_arg(self.columns, output_columns, what="MaxAbsScaler")
        self.max_abs_: dict[str, float] = {}

    def fit(self, ds: Dataset) -> MaxAbsScaler:
        """Learn each column's maximum absolute value from `ds`.

        Unlike `transform`, which only builds a lazy plan, `fit` executes: it runs a
        query over `ds` now and reads the learned state back to the driver.

        Computed as ``max(|min|, |max|)`` (stored in `max_abs_`) so `fit` reuses the
        mergeable min/max aggregates.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MaxAbsScaler
                >>> pre = MaxAbsScaler(["x"]).fit(bt.from_pydict({"x": [-2.0, 1.0, 4.0]}))
                >>> pre.max_abs_
                {'x': 4.0}

        Args:
            ds: The dataset to compute each column's max absolute value from.

        Returns:
            ``self``, fitted.
        """
        self._check_numeric(ds)
        ds = nan_as_null(ds, self.columns)
        aggs = {}
        for c in self.columns:
            aggs[f"{c}__min"] = col(c).min()
            aggs[f"{c}__max"] = col(c).max()
        cell = fit_aggregate(ds, aggs)
        for c in self.columns:
            lo = cell[f"{c}__min"]
            hi = cell[f"{c}__max"]
            lo = 0.0 if lo is None else float(lo)
            hi = 0.0 if hi is None else float(hi)
            self.max_abs_[c] = max(abs(lo), abs(hi))
        self._fitted = True
        return self

    def transform(self, ds: Dataset) -> Dataset:
        """Divide each fitted column by its max absolute value in place.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MaxAbsScaler
                >>> ds = bt.from_pydict({"x": [-2.0, 1.0, 4.0]})
                >>> MaxAbsScaler(["x"]).fit(ds).transform(ds).to_pydict()
                {'x': [-0.5, 0.25, 1.0]}

        Args:
            ds: The dataset to scale.

        Returns:
            A new lazy `Dataset` with the fitted columns scaled into ``[-1, 1]``.
        """
        self._require_fitted()
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            scale = self.max_abs_[c]
            new[out] = col(c) / scale if scale != 0.0 else col(c)
        return ds.with_columns(**new)

    def inverse_transform(self, ds: Dataset) -> Dataset:
        """Undo the scaling: ``x = x' * max(|x|)``, written back to each source column.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import MaxAbsScaler
                >>> pre = MaxAbsScaler("x").fit(bt.from_pydict({"x": [-2.0, 4.0]}))
                >>> pre.inverse_transform(bt.from_pydict({"x": [-0.5, 1.0]})).to_pydict()
                {'x': [-2.0, 4.0]}

        Args:
            ds: A dataset holding the scaled (output) columns.

        Returns:
            A new lazy `Dataset` with each source column restored.
        """
        self._require_fitted()
        new = {}
        for c, out in output_pairs(self.columns, self.output_columns):
            scale = self.max_abs_[c]
            new[c] = col(out) * scale if scale != 0.0 else col(out)
        return ds.with_columns(**new)


class RobustScaler(Preprocessor):
    """Scale columns by the median and interquartile range (outlier-robust).

    ``x' = (x - median) / (q75 - q25)``. A zero-IQR column scales by 1.0.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import RobustScaler
            >>> ds = bt.from_pydict({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
            >>> RobustScaler(["x"]).fit_transform(ds).to_pydict()
            {'x': [-1.0, -0.5, 0.0, 0.5, 1.0]}

    Args:
        columns: the numeric columns to scale (replaced in place).
        quantile_range: the ``(lo, hi)`` percentiles bounding the IQR (default 25/75).
    """

    numeric_only = True

    __slots__ = ("center_", "columns", "iqr_", "quantile_range")

    def __init__(
        self, columns: str | Sequence[str], *, quantile_range: tuple[float, float] = (25.0, 75.0)
    ) -> None:
        self.columns = _check_columns(columns)
        lo, hi = quantile_range
        if not (0.0 <= lo < hi <= 100.0):
            raise PlanError(f"quantile_range must be 0 <= lo < hi <= 100, got {quantile_range}")
        self.quantile_range = (lo / 100.0, hi / 100.0)
        self.center_: dict[str, float] = {}
        self.iqr_: dict[str, float] = {}

    def fit(self, ds: Dataset) -> RobustScaler:
        """Learn each column's median (`center_`) and interquartile range (`iqr_`).

        Unlike `transform`, which only builds a lazy plan, `fit` executes: it runs a
        query over `ds` now and reads the learned state back to the driver.

        Both come from one mergeable quantile aggregate; a zero-IQR column keeps a
        scale of 1.0.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import RobustScaler
                >>> ds = bt.from_pydict({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
                >>> pre = RobustScaler(["x"]).fit(ds)
                >>> pre.center_, pre.iqr_
                ({'x': 3.0}, {'x': 2.0})

        Args:
            ds: The dataset to compute each column's median and IQR from.

        Returns:
            ``self``, fitted.
        """
        self._check_numeric(ds)
        ds = nan_as_null(ds, self.columns)
        q_lo, q_hi = self.quantile_range
        aggs = {}
        for c in self.columns:
            aggs[f"{c}__med"] = col(c).median()
            aggs[f"{c}__lo"] = col(c).quantile(q_lo)
            aggs[f"{c}__hi"] = col(c).quantile(q_hi)
        cell = fit_aggregate(ds, aggs)
        for c in self.columns:
            med = cell[f"{c}__med"]
            lo = cell[f"{c}__lo"]
            hi = cell[f"{c}__hi"]
            self.center_[c] = 0.0 if med is None else float(med)
            iqr = 0.0 if (lo is None or hi is None) else float(hi) - float(lo)
            self.iqr_[c] = iqr
        self._fitted = True
        return self

    def transform(self, ds: Dataset) -> Dataset:
        """Center each fitted column by its median and scale by its IQR in place.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import RobustScaler
                >>> ds = bt.from_pydict({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
                >>> RobustScaler(["x"]).fit(ds).transform(ds).to_pydict()
                {'x': [-1.0, -0.5, 0.0, 0.5, 1.0]}

        Args:
            ds: The dataset to scale.

        Returns:
            A new lazy `Dataset` with the fitted columns robustly scaled in place.
        """
        self._require_fitted()
        new = {}
        for c in self.columns:
            expr = col(c) - self.center_[c]
            if self.iqr_[c] != 0.0:
                expr = expr / self.iqr_[c]
            new[c] = expr
        return ds.with_columns(**new)

    def inverse_transform(self, ds: Dataset) -> Dataset:
        """Undo the scaling: ``x = x' * IQR + median``, in place.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import RobustScaler
                >>> ds = bt.from_pydict({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
                >>> pre = RobustScaler("x").fit(ds)
                >>> pre.inverse_transform(pre.transform(ds)).to_pydict()
                {'x': [1.0, 2.0, 3.0, 4.0, 5.0]}

        Args:
            ds: A dataset holding the scaled columns.

        Returns:
            A new lazy `Dataset` with each column restored.
        """
        self._require_fitted()
        new = {}
        for c in self.columns:
            expr = col(c)
            if self.iqr_[c] != 0.0:
                expr = expr * self.iqr_[c]
            new[c] = expr + self.center_[c]
        return ds.with_columns(**new)


class Normalizer(Preprocessor):
    """Scale each **row** to unit norm across the given columns (sklearn ``Normalizer``).

    A per-row operation, so it is **stateless** (no `fit`). ``norm="l2"`` (default)
    divides each value by ``sqrt(Σ xᵢ²)`` over the row's columns; ``"l1"`` by
    ``Σ|xᵢ|``; ``"max"`` by ``max|xᵢ|``. A zero-norm row (all zeros) is left unchanged.
    The whole transform is one `Expr` per column — no per-row Python.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import Normalizer
            >>> ds = bt.from_pydict({"a": [3.0, 0.0], "b": [4.0, 0.0]})
            >>> Normalizer(["a", "b"]).fit_transform(ds).to_pydict()
            {'a': [0.6, 0.0], 'b': [0.8, 0.0]}

            >>> unit = Normalizer(["a", "b"], output_columns=["a_n", "b_n"])
            >>> unit.fit_transform(ds).to_pydict()
            {'a': [3.0, 0.0], 'b': [4.0, 0.0], 'a_n': [0.6, 0.0], 'b_n': [0.8, 0.0]}

    Args:
        columns: the numeric columns that together form each row's vector.
        norm: the norm to divide by — ``"l1"``, ``"l2"``, or ``"max"``.
        output_columns: write each result to this column instead of over its input, one
            name per column in order, keeping the inputs (Ray Data's ``output_columns``).
            ``None`` (the default) rewrites the columns in place.
    """

    numeric_only = True

    __slots__ = ("columns", "norm", "output_columns")
    _irreversible = "scaling a row to unit norm discards the row's norm, which it does not keep"

    def __init__(
        self,
        columns: str | Sequence[str],
        *,
        norm: str = "l2",
        output_columns: str | Sequence[str] | None = None,
    ) -> None:
        self.columns = _check_columns(columns)
        self.output_columns = output_columns_arg(self.columns, output_columns, what="Normalizer")
        if norm not in ("l1", "l2", "max"):
            raise PlanError(f"norm must be 'l1', 'l2', or 'max', got {norm!r}")
        self.norm = norm
        self._fitted = True  # stateless

    def transform(self, ds: Dataset) -> Dataset:
        """Divide each column by the row's norm across all the given columns.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import Normalizer
                >>> ds = bt.from_pydict({"a": [3.0, 0.0], "b": [4.0, 0.0]})
                >>> Normalizer(["a", "b"]).transform(ds).to_pydict()
                {'a': [0.6, 0.0], 'b': [0.8, 0.0]}

        Args:
            ds: The dataset whose rows to normalize.

        Returns:
            A new lazy `Dataset` with each column divided by the per-row norm.
        """
        cols = [col(c) for c in self.columns]
        if self.norm == "l2":
            norm = functools.reduce(operator.add, (c * c for c in cols)).sqrt()
        elif self.norm == "l1":
            norm = functools.reduce(operator.add, (c.abs() for c in cols))
        else:  # max
            from batcher.plan.expr_ir.constructors import greatest

            norm = greatest(*(c.abs() for c in cols))
        # Guard a zero-norm row: divide by 1 so the (all-zero) values stay unchanged.
        divisor = when(norm == 0.0).then(1.0).otherwise(norm)
        pairs = output_pairs(self.columns, self.output_columns)
        return ds.with_columns(**{out: col(c) / divisor for c, out in pairs})


class VectorScaler(Preprocessor):
    """Scale each dimension of a vector column by its own statistics.

    A robot's state and action are vectors whose dimensions have nothing in common: joint
    angles in radians beside a gripper opening in metres. The scalers for plain columns see one
    list; this one learns a center and a scale per position.

    ``"standard"`` gives each dimension zero mean and unit variance. ``"quantile"`` maps the
    range between two quantiles onto -1 to 1, so a few wild readings do not squash the rest, and
    values outside the range land outside -1 to 1. ``"min_max"`` maps the full range the same
    way. A dimension that never changes is centered and left unscaled.

    Fit on single steps, before `batcher.robotics.action_chunks` groups them.

    Examples:
        .. doctest::

            >>> import batcher as bt
            >>> from batcher.ml.preprocessors import VectorScaler
            >>> ds = bt.from_pydict({"action": [[1.0, 100.0], [3.0, 300.0]]})
            >>> VectorScaler("action").fit_transform(ds).to_pydict()
            {'action': [[-1.0, -1.0], [1.0, 1.0]]}

    Args:
        columns: The vector columns to scale, replaced in place.
        method: ``"standard"``, ``"quantile"`` or ``"min_max"``.
        quantiles: The lower and upper quantile ``"quantile"`` maps to -1 and 1.
    """

    __slots__ = ("center_", "columns", "method", "quantiles", "scale_")

    def __init__(
        self,
        columns: str | Sequence[str],
        *,
        method: str = "standard",
        quantiles: tuple[float, float] = (0.01, 0.99),
    ) -> None:
        if method not in ("standard", "quantile", "min_max"):
            raise PlanError(f'method must be "standard", "quantile" or "min_max", got {method!r}')
        low, high = quantiles
        if not 0.0 <= low < high <= 1.0:
            raise PlanError(f"quantiles must ascend within 0 to 1, got {quantiles}")
        self.columns = _check_columns(columns)
        self.method = method
        self.quantiles = (float(low), float(high))
        self.center_: dict[str, list[float]] = {}
        self.scale_: dict[str, list[float]] = {}

    def fit(self, ds: Dataset) -> VectorScaler:
        """Learn each dimension's center and scale from `ds`, in one pass.

        Runs a query over `ds` now. Null and NaN elements are left out of the statistics.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import VectorScaler
                >>> ds = bt.from_pydict({"a": [[0.0, 5.0], [4.0, 5.0]]})
                >>> pre = VectorScaler("a", method="min_max").fit(ds)
                >>> pre.center_, pre.scale_
                ({'a': [2.0, 5.0]}, {'a': [2.0, 1.0]})

        Args:
            ds: The training steps, one vector per row.

        Returns:
            ``self``, fitted.

        Raises:
            PlanError: If a column's vectors are empty or differ in length.
        """
        widths = self._widths(ds)
        flat = {
            f"{i}_{d}": col(c).list.get(d).cast("float64")
            for i, c in enumerate(self.columns)
            for d in range(widths[c])
        }
        dims = nan_as_null(ds.select(**flat), list(flat))
        aggs = {}
        for name in flat:
            x = col(name)
            parts = {"min": x.min(), "max": x.max()}
            if self.method == "standard":
                parts |= {"m": x.mean(), "s": x.std(ddof=0)}
            elif self.method == "quantile":
                low, high = self.quantiles
                parts |= {"l": x.quantile(low), "h": x.quantile(high)}
            aggs |= {f"{name}_{part}": agg for part, agg in parts.items()}
        cell = {k: 0.0 if v is None else float(v) for k, v in fit_aggregate(dims, aggs).items()}
        for i, c in enumerate(self.columns):
            pairs = [self._statistics(cell, f"{i}_{d}") for d in range(widths[c])]
            self.center_[c] = [center for center, _ in pairs]
            self.scale_[c] = [scale if scale > 0.0 else 1.0 for _, scale in pairs]
        self._fitted = True
        return self

    def _statistics(self, cell: dict[str, float], key: str) -> tuple[float, float]:
        """One dimension's center and scale."""
        low, high = cell[f"{key}_min"], cell[f"{key}_max"]
        if low == high:
            # Asked of the extremes, because the variance of a constant rounds to a tiny number
            # rather than zero, and dividing by that turns noise into enormous values.
            return low, 0.0
        if self.method == "standard":
            return cell[f"{key}_m"], cell[f"{key}_s"]
        if self.method == "quantile":
            low, high = cell[f"{key}_l"], cell[f"{key}_h"]
        return (high + low) / 2.0, (high - low) / 2.0

    def _widths(self, ds: Dataset) -> dict[str, int]:
        """Each column's vector length, which must be the same on every row."""
        import pyarrow as pa

        for c in self.columns:
            kind = ds.schema.field(c).type if c in ds.columns else None
            if kind is None or not (
                pa.types.is_list(kind)
                or pa.types.is_large_list(kind)
                or pa.types.is_fixed_size_list(kind)
            ):
                raise PlanError(f"VectorScaler needs a vector column, and {c!r} is not one")
        bounds = {}
        for i, c in enumerate(self.columns):
            bounds |= {f"{i}_lo": col(c).list.len().min(), f"{i}_hi": col(c).list.len().max()}
        cell = fit_aggregate(ds, bounds)
        widths = {}
        for i, c in enumerate(self.columns):
            low, high = cell[f"{i}_lo"], cell[f"{i}_hi"]
            if not low or low != high:
                raise PlanError(
                    f"{c!r} must hold vectors of one length, got lengths from {low} to {high}"
                )
            widths[c] = int(high)
        return widths

    def transform(self, ds: Dataset) -> Dataset:
        """Replace each vector with its scaled value.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import VectorScaler
                >>> pre = VectorScaler("a").fit(bt.from_pydict({"a": [[1.0], [3.0]]}))
                >>> pre.transform(bt.from_pydict({"a": [[2.0], None]})).to_pydict()
                {'a': [[0.0], None]}

        Args:
            ds: The dataset to scale.

        Returns:
            A new lazy `Dataset` with the fitted columns scaled. A null vector stays
            null, and one of a different length than was fitted becomes null.
        """
        return self._rewrite(ds, lambda x, center, scale: (x - center) / scale)

    def inverse_transform(self, ds: Dataset) -> Dataset:
        """Undo the scaling, which turns a policy's output back into a command.

        Examples:
            .. doctest::

                >>> import batcher as bt
                >>> from batcher.ml.preprocessors import VectorScaler
                >>> pre = VectorScaler("a").fit(bt.from_pydict({"a": [[1.0], [3.0]]}))
                >>> pre.inverse_transform(bt.from_pydict({"a": [[1.0]]})).to_pydict()
                {'a': [[3.0]]}

        Args:
            ds: A dataset holding the scaled columns.

        Returns:
            A new lazy `Dataset` in the original units.
        """
        return self._rewrite(ds, lambda x, center, scale: x * scale + center)

    def _rewrite(self, ds: Dataset, rule: Callable[[Expr, float, float], Expr]) -> Dataset:
        self._require_fitted()
        new = {}
        for c in self.columns:
            pairs = zip(self.center_[c], self.scale_[c], strict=True)
            parts = [
                rule(col(c).list.get(d).cast("float64"), m, s) for d, (m, s) in enumerate(pairs)
            ]
            new[c] = when(col(c).list.len() == len(parts)).then(array(*parts)).otherwise(None)
        return ds.with_columns(**new)
