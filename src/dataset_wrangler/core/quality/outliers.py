"""Outlier detection: IQR, Z-score, and Isolation Forest.

Two of the three methods (IQR, Z-score) reduce to symmetric ``[lower, upper]`` bounds and are
expressed as pure Polars expressions, so detection *and* the corresponding fix stay lazy and
stream over multi-GB data. Isolation Forest is inherently non-streaming; it materialises the
target column (capped by ``max_rows``) and is best used on small/medium data.

The bounds/mask are always recomputed from the data at apply time — never hard-coded — so a saved
pipeline stays correct when re-applied to a new data version.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr

# Methods that reduce to symmetric numeric bounds (and are therefore fully lazy).
BOUNDED_METHODS = ("iqr", "zscore")
ALL_METHODS = ("iqr", "zscore", "isolation_forest")

# Isolation Forest fits/predicts in memory; cap the row count it will pull.
DEFAULT_MAX_ROWS = 200_000


@dataclass
class OutlierResult:
    """Summary of an outlier scan on one column."""

    column: str
    method: str
    n_total: int = 0
    n_outliers: int = 0
    lower: float | None = None
    upper: float | None = None
    sample_values: list[float] = field(default_factory=list)
    #: True when Isolation Forest was fit on a capped sample rather than the full column.
    sampled: bool = False

    @property
    def fraction(self) -> float:
        return (self.n_outliers / self.n_total) if self.n_total else 0.0

    def summary(self) -> str:
        pct = f"{self.fraction * 100:.2f}%"
        text = tr("outliers.summary", method=self.method.upper(), column=self.column,
                  n=self.n_outliers, pct=pct)
        if self.lower is not None and self.upper is not None:
            text += tr("outliers.bounds", lo=f"{self.lower:.4g}", hi=f"{self.upper:.4g}")
        return text


def _bounds_exprs(column: str, method: str, k: float, z_threshold: float) -> tuple[pl.Expr, pl.Expr]:
    """Return ``(lower_expr, upper_expr)`` for a bounded method (broadcast aggregations)."""
    col = pl.col(column)
    if method == "iqr":
        q1 = col.quantile(0.25)
        q3 = col.quantile(0.75)
        iqr = q3 - q1
        return q1 - k * iqr, q3 + k * iqr
    if method == "zscore":
        mean = col.mean()
        std = col.std()
        return mean - z_threshold * std, mean + z_threshold * std
    raise ValueError(f"{method!r} is not a bounded method")


def _bounded_mask_expr(column: str, lower: pl.Expr, upper: pl.Expr) -> pl.Expr:
    """A boolean expression that is True for outlier rows (nulls stay False)."""
    col = pl.col(column)
    return (col.is_not_null()) & ((col < lower) | (col > upper))


def outlier_mask(
    dataset: Dataset,
    column: str,
    *,
    method: str = "iqr",
    k: float = 1.5,
    z_threshold: float = 3.0,
    contamination: float | str = "auto",
    max_rows: int = DEFAULT_MAX_ROWS,
) -> pl.Series:
    """Return a boolean Series (aligned to full row order) flagging outliers in ``column``.

    Used by :class:`HandleOutliers` to act on the detected rows. For bounded methods this collects
    only the boolean column; for Isolation Forest it materialises the target column.
    """
    _require_numeric(dataset, column)
    if method in BOUNDED_METHODS:
        lower, upper = _bounds_exprs(column, method, k, z_threshold)
        mask = _bounded_mask_expr(column, lower, upper)
        return dataset.frame.select(mask.alias("__outlier")).collect().get_column("__outlier")
    if method == "isolation_forest":
        return _isolation_forest_mask(dataset, column, contamination, max_rows)
    raise ValueError(f"Unknown outlier method: {method!r}")


def detect_outliers(
    dataset: Dataset,
    column: str,
    *,
    method: str = "iqr",
    k: float = 1.5,
    z_threshold: float = 3.0,
    contamination: float | str = "auto",
    max_rows: int = DEFAULT_MAX_ROWS,
    sample_limit: int = 20,
) -> OutlierResult:
    """Scan ``column`` for outliers and return a summary (counts, bounds, example values)."""
    _require_numeric(dataset, column)

    if method in BOUNDED_METHODS:
        lower_e, upper_e = _bounds_exprs(column, method, k, z_threshold)
        mask_e = _bounded_mask_expr(column, lower_e, upper_e)
        agg = dataset.frame.select(
            pl.len().alias("n_total"),
            mask_e.sum().alias("n_out"),
            lower_e.alias("lower"),
            upper_e.alias("upper"),
        ).collect().row(0, named=True)

        samples = (
            dataset.frame.filter(mask_e)
            .select(column)
            .head(sample_limit)
            .collect()
            .get_column(column)
            .to_list()
        )
        return OutlierResult(
            column=column,
            method=method,
            n_total=int(agg["n_total"]),
            n_outliers=int(agg["n_out"] or 0),
            lower=_as_float(agg["lower"]),
            upper=_as_float(agg["upper"]),
            sample_values=samples,
        )

    if method == "isolation_forest":
        return _isolation_forest_detect(dataset, column, contamination, max_rows, sample_limit)

    raise ValueError(f"Unknown outlier method: {method!r}")


# --------------------------------------------------------------------------------------------
# Isolation Forest
# --------------------------------------------------------------------------------------------


def _isolation_forest_predict(
    values: pl.Series, contamination: float | str, max_rows: int
) -> tuple[pl.Series, bool]:
    """Return (bool mask over the non-null values, sampled?) using Isolation Forest."""
    from sklearn.ensemble import IsolationForest

    sampled = values.len() > max_rows
    fit_values = values.head(max_rows) if sampled else values
    x_fit = fit_values.to_numpy().reshape(-1, 1)
    clf = IsolationForest(contamination=contamination, random_state=0)
    clf.fit(x_fit)
    # Predict over ALL non-null values so the mask covers every row, even if fit was sampled.
    x_all = values.to_numpy().reshape(-1, 1)
    preds = clf.predict(x_all)  # -1 == outlier
    return pl.Series("__pred", preds == -1), sampled


def _isolation_forest_mask(
    dataset: Dataset, column: str, contamination: float | str, max_rows: int
) -> pl.Series:
    frame = dataset.frame.select(column).collect()
    col = frame.get_column(column)
    not_null = col.is_not_null()
    values = col.drop_nulls()
    if values.len() == 0:
        return pl.Series("__outlier", [False] * col.len())
    pred_mask, _ = _isolation_forest_predict(values, contamination, max_rows)
    # Scatter the predictions for non-null rows back into full-length order (nulls -> False).
    full = pl.Series("__outlier", [False] * col.len())
    idx = not_null.arg_true()
    full[idx] = pred_mask
    return full


def _isolation_forest_detect(
    dataset: Dataset,
    column: str,
    contamination: float | str,
    max_rows: int,
    sample_limit: int,
) -> OutlierResult:
    frame = dataset.frame.select(column).collect()
    col = frame.get_column(column)
    values = col.drop_nulls()
    n_total = col.len()
    if values.len() == 0:
        return OutlierResult(column=column, method="isolation_forest", n_total=n_total)
    pred_mask, sampled = _isolation_forest_predict(values, contamination, max_rows)
    outlier_values = values.filter(pred_mask)
    return OutlierResult(
        column=column,
        method="isolation_forest",
        n_total=n_total,
        n_outliers=int(pred_mask.sum()),
        sample_values=outlier_values.head(sample_limit).to_list(),
        sampled=sampled,
    )


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------


def _require_numeric(dataset: Dataset, column: str) -> None:
    if column not in dataset.columns:
        raise ValueError(tr("error.column_missing", column=column))
    if not dataset.dtype_of(column).is_numeric():
        raise ValueError(tr("error.not_numeric", column=column, dtype=dataset.dtype_of(column)))


def _as_float(value: object) -> float | None:
    try:
        return None if value is None else float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
