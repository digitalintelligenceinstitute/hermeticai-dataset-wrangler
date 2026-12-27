"""Orchestrate model-based imputation of a single column while preserving laziness.

Only three small pieces of data are ever materialised: the selected feature/target columns, a
capped sample of complete rows (the model's context), and the rows whose target is missing. The
imputed column is merged back with a **lazy left-join**, so every other column of a multi-GB frame
stays lazy and untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.impute.backends import ImputeBackendError, get_backend
from dataset_wrangler.core.progress import Cancelled

_ROW_ID = "__dw_row_id"
_PRED = "__dw_pred"


class ImputeError(RuntimeError):
    """Raised when imputation cannot proceed (bad target/features, no complete rows, …)."""


@dataclass
class ImputeResult:
    """Summary of an imputation run."""

    column: str
    backend: str
    task: str
    n_imputed: int = 0
    n_train: int = 0
    n_features: int = 0

    def summary(self) -> str:
        return (
            f"Imputed {self.n_imputed} missing value(s) in '{self.column}' "
            f"({self.task}, {self.backend}, learned from {self.n_train} rows)"
        )


def detect_task(dtype: pl.DataType) -> str:
    """Regression for numeric targets, classification otherwise."""
    return "regression" if dtype.is_numeric() else "classification"


def impute_column(
    dataset: Dataset,
    column: str,
    *,
    backend: str = "hgb",
    feature_columns: list[str] | None = None,
    task: str | None = None,
    max_train_rows: int = 4000,
) -> tuple[pl.LazyFrame, ImputeResult]:
    """Return ``(new_lazyframe, result)`` with ``column``'s missing values model-imputed.

    ``new_lazyframe`` is the original frame with only the target column changed; if there is
    nothing to impute it is returned unchanged.
    """
    if column not in dataset.columns:
        raise ImputeError(f"Column {column!r} not found.")

    schema = dataset.schema
    features = feature_columns or [c for c in dataset.columns if c != column]
    features = [f for f in features if f in schema and f != column]
    if not features:
        raise ImputeError("At least one feature column is required for imputation.")

    task = task or detect_task(schema[column])
    target_dtype = schema[column]

    indexed = dataset.frame.with_row_index(_ROW_ID)
    sub = indexed.select([_ROW_ID, column, *features])

    n_missing = int(sub.select(pl.col(column).is_null().sum()).collect().item())
    empty = ImputeResult(column, backend, task, 0, 0, len(features))
    if n_missing == 0:
        return dataset.frame, empty

    # Context (complete rows), capped so in-context models fit in memory/context window.
    train = sub.filter(pl.col(column).is_not_null()).head(max_train_rows).collect()
    if train.height == 0:
        raise ImputeError(f"No complete rows in '{column}' to learn from.")

    # Rows to predict (target missing).
    predict = sub.filter(pl.col(column).is_null()).collect()

    x_train = train.select(features).to_pandas()
    y_train = train.get_column(column).to_pandas()
    x_pred = predict.select(features).to_pandas()

    model = get_backend(backend)
    try:
        model.fit(x_train, y_train, task)
        raw_preds = model.predict(x_pred)
    except (ImputeBackendError, Cancelled):
        raise
    except Exception as exc:  # surface model errors as ImputeError
        raise ImputeError(f"Imputation model failed: {exc}") from exc

    pred_series = _to_target_dtype(pl.Series(_PRED, list(raw_preds)), target_dtype)
    pred_df = pl.DataFrame({_ROW_ID: predict.get_column(_ROW_ID), _PRED: pred_series})

    new_lf = (
        indexed.join(pred_df.lazy(), on=_ROW_ID, how="left")
        .with_columns(pl.coalesce([pl.col(column), pl.col(_PRED)]).alias(column))
        .drop([_PRED, _ROW_ID])
    )
    result = ImputeResult(column, backend, task, n_missing, train.height, len(features))
    return new_lf, result


def _to_target_dtype(series: pl.Series, target_dtype: pl.DataType) -> pl.Series:
    """Coerce raw model output back to the target column's dtype (rounding for integers)."""
    if target_dtype.is_integer():
        return series.cast(pl.Float64, strict=False).round(0).cast(target_dtype, strict=False)
    return series.cast(target_dtype, strict=False)
