"""The AI-imputation command.

Model-based imputation is a normal :class:`Command`, so it participates in undo/redo, history, and
pipeline export like any other step. Re-running the pipeline on a new data version re-fits the
model — the imputed values are model-dependent by design, which is noted in the generated code.
"""

from __future__ import annotations

from typing import Any, ClassVar

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.impute.backends import download_bytes
from dataset_wrangler.core.impute.imputer import detect_task, impute_column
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
        self._whole_numbers = False  # learned at apply time; only affects generated code

    def apply(self, dataset: Dataset) -> Dataset:
        self._whole_numbers = (
            self.column in dataset.columns and dataset.dtype_of(self.column).is_integer()
        )
        new_frame, _ = impute_column(
            dataset,
            self.column,
            backend=self.backend,
            feature_columns=self.feature_columns,
            task=self.task,
            max_train_rows=self.max_train_rows,
        )
        return dataset.with_frame(new_frame)

    def download_bytes(self, dataset: Dataset) -> int:
        if self.column not in dataset.columns:
            return 0  # the step will say so itself
        task = self.task or detect_task(dataset.dtype_of(self.column))
        return download_bytes(self.backend, task)

    def describe(self) -> str:
        return tr("step.ai_impute", column=self.column, backend=self.backend)

    # -- codegen: a standalone scikit-learn / TabFM equivalent of core.impute --------------

    def _fit_and_fill(self, pdf: str) -> str:
        """Code that fills the gaps of ``self.column`` in the pandas frame named ``pdf``."""
        t = repr(self.column)
        features = (
            repr(self.feature_columns) if self.feature_columns
            else f"[c for c in {pdf}.columns if c != {t}]"
        )
        task = f"{self.task == 'regression'}" if self.task else (
            f"pd.api.types.is_numeric_dtype({pdf}[{t}])"
        )
        lines = [
            f"# Predict the missing values of {t} from the other columns ({self.backend}).",
            "# On different data the model is fitted again, so the filled values will differ.",
            f"_X = {pdf}[{features}].copy()",
            f"_known = {pdf}[{t}].notna()",
            f"_train = _known & (_known.cumsum() <= {self.max_train_rows})",
            f"_numeric = {task}",
        ]
        if self.backend == "tabfm":
            lines += [
                "import tabfm",
                "_weights = tabfm.tabfm_v1_0_0_pytorch.load("
                "model_type='regression' if _numeric else 'classification', dtype=None)",
                "_model = (tabfm.TabFMRegressor if _numeric else tabfm.TabFMClassifier)("
                "_weights, n_estimators=4, max_num_rows=1000, random_state=0)",
            ]
        else:
            lines += [
                "from sklearn.ensemble import HistGradientBoostingClassifier, "
                "HistGradientBoostingRegressor",
                "from sklearn.preprocessing import OrdinalEncoder",
                "_cat = list(_X.select_dtypes("
                "include=['object', 'category', 'string', 'bool']).columns)",
                "if _cat:",
                "    _enc = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, "
                "encoded_missing_value=-2)",
                "    _enc.fit(_X.loc[_train, _cat].astype('object'))",
                "    _codes = pd.DataFrame(_enc.transform(_X[_cat].astype('object')), "
                "columns=_cat, index=_X.index)",
                "    _X = _X.assign(**{_c: _codes[_c] for _c in _cat})",
                "_X = _X.apply(pd.to_numeric, errors='coerce')",
                "_model = (HistGradientBoostingRegressor if _numeric else "
                "HistGradientBoostingClassifier)(random_state=0)",
            ]
        rounded = ".round(0)" if self._whole_numbers else ""
        lines += [
            "if not _known.all():",
            f"    _model.fit(_X[_train], {pdf}.loc[_train, {t}])",
            f"    {pdf}.loc[~_known, {t}] = _model.predict(_X[~_known]){rounded}",
        ]
        return "\n".join(lines)

    def to_polars(self, frame_var: str = "df") -> str:
        t = repr(self.column)
        return (
            f"import pandas as pd\n"
            f"_pdf = {frame_var}.to_pandas()\n"
            f"{self._fit_and_fill('_pdf')}\n"
            f"{frame_var} = {frame_var}.with_columns(pl.from_pandas(_pdf[{t}])"
            f".cast({frame_var}.schema[{t}], strict=False).alias({t}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return self._fit_and_fill(frame_var)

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
