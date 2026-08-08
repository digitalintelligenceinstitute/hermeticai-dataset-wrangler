"""Imputation backends: a common fit/predict interface over different model families.

Each backend takes a pandas feature frame ``X`` and a target ``y`` for the *complete* rows, learns
from them, and predicts the target for rows where it is missing. ``task`` is ``"regression"`` or
``"classification"``.
"""

from __future__ import annotations

import importlib
import importlib.util
from abc import ABC, abstractmethod
from functools import lru_cache
from typing import Any


class ImputeBackendError(RuntimeError):
    """Raised when a backend is unavailable or fails."""


class ImputeBackend(ABC):
    """Fit on complete rows, predict the missing target."""

    name: str = ""
    label: str = ""

    @classmethod
    def is_available(cls) -> bool:
        return True

    @abstractmethod
    def fit(self, X: Any, y: Any, task: str) -> None: ...

    @abstractmethod
    def predict(self, X: Any) -> Any: ...


class GradientBoostingBackend(ImputeBackend):
    """scikit-learn ``HistGradientBoosting`` — robust default that natively handles missing values.

    Numeric features pass straight through (the model handles NaN); categorical/text features are
    ordinal-encoded (unseen/missing categories get sentinel codes).
    """

    name = "hgb"
    label = "Gradient boosting (built-in)"

    def __init__(self, random_state: int = 0) -> None:
        self._random_state = random_state
        self._model = None
        self._encoder = None
        self._cat_cols: list[str] = []
        self._feature_order: list[str] = []

    def _encode(self, X: Any, *, fit: bool):
        import pandas as pd

        X = X.copy()
        if fit:
            self._feature_order = list(X.columns)
            self._cat_cols = list(
                X.select_dtypes(include=["object", "category", "string", "bool"]).columns
            )
            if self._cat_cols:
                from sklearn.preprocessing import OrdinalEncoder

                self._encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1,
                    encoded_missing_value=-2,
                )
                self._encoder.fit(X[self._cat_cols].astype("object"))
        X = X.reindex(columns=self._feature_order)
        if self._cat_cols and self._encoder is not None:
            X[self._cat_cols] = self._encoder.transform(X[self._cat_cols].astype("object"))
        # Remaining non-numeric columns (shouldn't happen) coerced to numeric.
        return X.apply(pd.to_numeric, errors="coerce")

    def fit(self, X: Any, y: Any, task: str) -> None:
        from sklearn.ensemble import (
            HistGradientBoostingClassifier,
            HistGradientBoostingRegressor,
        )

        X_enc = self._encode(X, fit=True)
        if task == "classification":
            self._model = HistGradientBoostingClassifier(random_state=self._random_state)
        else:
            self._model = HistGradientBoostingRegressor(random_state=self._random_state)
        self._model.fit(X_enc, y)

    def predict(self, X: Any) -> Any:
        if self._model is None:  # pragma: no cover - defensive
            raise ImputeBackendError("Backend was not fitted.")
        return self._model.predict(self._encode(X, fit=False))


@lru_cache(maxsize=2)
def _load_tabfm_weights(model_type: str) -> Any:
    """Load (and cache) the TabFM checkpoint for a task.

    Weights come from the Hugging Face Hub on first use and are then cached on disk by
    ``huggingface_hub``; this in-process cache additionally avoids re-loading them into memory for
    every imputed column. Both `pytorch` and `jax` release modules expose the same ``load()``.
    """
    import tabfm

    # The release modules are re-exported onto the package namespace rather than importable as
    # ``tabfm.<name>`` submodules, so reach them by attribute. Prefer the PyTorch build (the one we
    # depend on); fall back to JAX if that is what the user installed.
    module = getattr(tabfm, "tabfm_v1_0_0_pytorch", None) or getattr(tabfm, "tabfm_v1_0_0_jax", None)
    if module is None:  # pragma: no cover - environment dependent
        raise ImputeBackendError(
            "TabFM is installed but neither its PyTorch nor its JAX backend is available. "
            "Install one, e.g. pip install 'tabfm[pytorch] @ "
            "git+https://github.com/google-research/tabfm.git'."
        )
    return module.load(model_type=model_type)


class TabFMBackend(ImputeBackend):
    """Google Research TabFM — a tabular foundation model.

    Zero-shot *in-context learning*: the complete rows are handed to the model as context at
    inference time; there is no dataset-specific training. It takes mixed-type pandas frames
    directly (no manual encoding). Weights download from the Hugging Face Hub on first use and are
    cached; everything then runs locally.
    """

    name = "tabfm"
    label = "TabFM foundation model"

    #: TabFM's own default is 32 in-context estimators. On CPU that costs ~46x the runtime for no
    #: measurable accuracy gain in our benchmarks (300-row context, 52 predictions: 8s @1 estimator
    #: vs 389s @32, MAE flat at ~224 — the data's noise floor). A small ensemble keeps interactive
    #: imputation practical while retaining some averaging on harder datasets.
    DEFAULT_ESTIMATORS = 4
    #: Cap on rows fed as in-context examples; guards against pathological runtimes on big data.
    DEFAULT_MAX_CONTEXT_ROWS = 1000

    def __init__(self, n_estimators: int = DEFAULT_ESTIMATORS,
                 max_context_rows: int = DEFAULT_MAX_CONTEXT_ROWS) -> None:
        self._model = None
        self._n_estimators = n_estimators
        self._max_context_rows = max_context_rows

    @classmethod
    def is_available(cls) -> bool:
        return importlib.util.find_spec("tabfm") is not None

    def _load(self, task: str):
        try:
            from tabfm import TabFMClassifier, TabFMRegressor  # sklearn-style wrappers
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImputeBackendError(
                "TabFM is not installed. Install it with: pip install 'tabfm[pytorch] @ "
                "git+https://github.com/google-research/tabfm.git'."
            ) from exc

        model_type = "classification" if task == "classification" else "regression"
        weights = _load_tabfm_weights(model_type)
        wrapper = TabFMClassifier if task == "classification" else TabFMRegressor
        return wrapper(
            weights,
            n_estimators=self._n_estimators,
            max_num_rows=self._max_context_rows,
            random_state=0,
        )

    def fit(self, X: Any, y: Any, task: str) -> None:
        self._model = self._load(task)
        self._model.fit(X, y)

    def predict(self, X: Any) -> Any:
        if self._model is None:  # pragma: no cover - defensive
            raise ImputeBackendError("Backend was not fitted.")
        return self._model.predict(X)


_BACKENDS: dict[str, type[ImputeBackend]] = {
    GradientBoostingBackend.name: GradientBoostingBackend,
    TabFMBackend.name: TabFMBackend,
}


def get_backend(name: str) -> ImputeBackend:
    cls = _BACKENDS.get(name)
    if cls is None:
        raise ImputeBackendError(f"Unknown imputation backend: {name!r}")
    if not cls.is_available():
        raise ImputeBackendError(f"Backend {name!r} is not available (missing dependency).")
    return cls()


def available_backends() -> list[dict[str, Any]]:
    """Metadata for the UI: each backend's name, label, and whether it can run right now."""
    return [
        {"name": cls.name, "label": cls.label, "available": cls.is_available()}
        for cls in _BACKENDS.values()
    ]
