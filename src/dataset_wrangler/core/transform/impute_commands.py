"""The AI-imputation command.

Model-based imputation is a normal :class:`Command`, so it participates in undo/redo, history, and
pipeline export like any other step. Re-running the pipeline on a new data version re-fits the
model — the imputed values are model-dependent by design, which is noted in the generated code.
"""

from __future__ import annotations

from typing import Any, ClassVar

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.impute.imputer import impute_column
from dataset_wrangler.core.transform.base import Command, register_command


@register_command
class AIImpute(Command):
    """Fill missing values in ``column`` by predicting them from the other columns.

    ``backend`` is ``"hgb"`` (built-in gradient boosting) or ``"tabfm"`` (foundation model, if
    installed). ``task`` is auto-detected (regression/classification) unless given.
    """

    type_name: ClassVar[str] = "ai_impute"
    heavy: ClassVar[bool] = True  # fits a model at apply time

    def __init__(
        self,
        column: str,
        backend: str = "hgb",
        feature_columns: list[str] | None = None,
        task: str | None = None,
        max_train_rows: int = 4000,
    ) -> None:
        self.column = column
        self.backend = backend
        self.feature_columns = list(feature_columns) if feature_columns else None
        self.task = task
        self.max_train_rows = max_train_rows

    def apply(self, dataset: Dataset) -> Dataset:
        new_frame, _ = impute_column(
            dataset,
            self.column,
            backend=self.backend,
            feature_columns=self.feature_columns,
            task=self.task,
            max_train_rows=self.max_train_rows,
        )
        return dataset.with_frame(new_frame)

    def describe(self) -> str:
        return f"AI-impute missing values in '{self.column}' ({self.backend})"

    # -- codegen: an approximate, self-documenting scikit-learn equivalent ----------------

    def _feature_expr(self, frame_var: str) -> str:
        if self.feature_columns:
            return repr(self.feature_columns)
        return f"[c for c in {frame_var}.columns if c != {self.column!r}]"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"# Model-based imputation of '{self.column}' (backend: {self.backend}).\n"
            f"# Re-fitting on new data will produce data-dependent values.\n"
            f"import pandas as pd\n"
            f"from sklearn.ensemble import HistGradientBoostingRegressor, "
            f"HistGradientBoostingClassifier\n"
            f"_feat = {self._feature_expr(frame_var)}\n"
            f"_pdf = {frame_var}.select([{self.column!r}, *_feat]).to_pandas()\n"
            f"_train = _pdf[_pdf[{self.column!r}].notna()]\n"
            f"_miss = _pdf[_pdf[{self.column!r}].isna()]\n"
            f"if len(_miss):\n"
            f"    _num = _train[_feat].select_dtypes('number')\n"
            f"    _M = (HistGradientBoostingClassifier() if _pdf[{self.column!r}].dtype==object "
            f"else HistGradientBoostingRegressor())\n"
            f"    _M.fit(_num, _train[{self.column!r}])\n"
            f"    _pred = _M.predict(_miss[_feat].select_dtypes('number'))\n"
            f"    # ... assign _pred back into the '{self.column}' nulls ...\n"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"# Model-based imputation of '{self.column}' (backend: {self.backend}).\n"
            f"from sklearn.ensemble import HistGradientBoostingRegressor, "
            f"HistGradientBoostingClassifier\n"
            f"_feat = {self.feature_columns!r} or [c for c in {frame_var}.columns "
            f"if c != {self.column!r}]\n"
            f"_mask = {frame_var}[{self.column!r}].isna()\n"
            f"_M = (HistGradientBoostingClassifier() if {frame_var}[{self.column!r}].dtype==object "
            f"else HistGradientBoostingRegressor())\n"
            f"_M.fit({frame_var}.loc[~_mask, _feat].select_dtypes('number'), "
            f"{frame_var}.loc[~_mask, {self.column!r}])\n"
            f"{frame_var}.loc[_mask, {self.column!r}] = "
            f"_M.predict({frame_var}.loc[_mask, _feat].select_dtypes('number'))"
        )

    def params(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "backend": self.backend,
            "feature_columns": self.feature_columns,
            "task": self.task,
            "max_train_rows": self.max_train_rows,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "AIImpute":
        return cls(
            column=params["column"],
            backend=params.get("backend", "hgb"),
            feature_columns=params.get("feature_columns"),
            task=params.get("task"),
            max_train_rows=params.get("max_train_rows", 4000),
        )
