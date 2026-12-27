"""Imputation backends: a common fit/predict interface over different model families.

Each backend takes a pandas feature frame ``X`` and a target ``y`` for the *complete* rows, learns
from them, and predicts the target for rows where it is missing. ``task`` is ``"regression"`` or
``"classification"``.
"""

from __future__ import annotations

import gc
import importlib
import importlib.util
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextvars import ContextVar
from itertools import count
from typing import Any

from dataset_wrangler.core.downloads import fetch, missing_bytes
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.progress import checkpoint


class ImputeBackendError(RuntimeError):
    """Raised when a backend is unavailable or fails."""


class ImputeBackend(ABC):
    """Fit on complete rows, predict the missing target."""

    name: str = ""
    label: str = ""

    @classmethod
    def is_available(cls) -> bool:
        return True

    @classmethod
    def download_bytes(cls, task: str) -> int:
        """How much has to be fetched from the internet before the first use."""
        return 0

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


_TABFM_REPO = "google/tabfm-1.0.0-pytorch"
_TABFM_BYTES = 6_600_000_000


def _tabfm_file(model_type: str) -> str:
    return f"{model_type}/model.safetensors"


def _load_tabfm_weights(model_type: str) -> Any:
    """Load the TabFM checkpoint for a task.

    Weights come from the Hugging Face Hub on first use and are then kept on disk by
    ``huggingface_hub``.
    """
    import tabfm

    # The release modules are re-exported onto the package namespace rather than importable as
    # ``tabfm.<name>`` submodules, so reach them by attribute. Prefer the PyTorch build (the one we
    # depend on); fall back to JAX if that is what the user installed.
    module = getattr(tabfm, "tabfm_v1_0_0_pytorch", None)
    if module is not None:
        # By default the weights are converted to bfloat16. Most desktop processors have to emulate
        # that: the same predictions took 23 s instead of 5 s. ``use_cache`` would keep a second
        # reference to the weights, so that they could never be freed.
        return module.load(model_type=model_type, dtype=None, use_cache=False)
    module = getattr(tabfm, "tabfm_v1_0_0_jax", None)
    if module is None:  # pragma: no cover - environment dependent
        raise ImputeBackendError(
            "TabFM is installed but neither its PyTorch nor its JAX backend is available. "
            "Install one, e.g. pip install 'tabfm[pytorch] @ "
            "git+https://github.com/google-research/tabfm.git'."
        )
    return module.load(model_type=model_type)


class _Weights:
    """The TabFM checkpoint in memory: only one, because each takes 6.6 GB, and not for ever.

    Loading takes about ten seconds, so filling several columns in a row should not repeat it.
    """

    #: Seconds without use after which the memory is freed.
    idle_seconds = 600.0

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._type = ""
        self._timer: threading.Timer | None = None
        self.layers = 0  # how many the model has

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def get(self, model_type: str) -> Any:
        with self._lock:
            if self._model is None or self._type != model_type:
                self.release()
                if self._pytorch_build() is not None:
                    fetch(_TABFM_REPO, _tabfm_file(model_type))
                checkpoint(0.0, tr("progress.loading_model"))
                self._model, self._type = _load_tabfm_weights(model_type), model_type
                self.layers = _watch(self._model) if hasattr(self._model, "modules") else 0
            self.keep()
            return self._model

    @staticmethod
    def _pytorch_build() -> Any:
        """The build whose checkpoint is known here; None if only the JAX one is installed."""
        return getattr(importlib.import_module("tabfm"), "tabfm_v1_0_0_pytorch", None)

    def keep(self) -> None:
        """Start the idle time anew."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.idle_seconds, self.release)
            self._timer.daemon = True
            self._timer.start()

    def release(self) -> None:
        """Free the memory; a prediction that is still running keeps the model until it ends."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if self._model is not None:
                self._model, self._type = None, ""
                gc.collect()
                threading.Thread(target=_give_memory_back, daemon=True).start()


def _give_memory_back() -> None:
    """Have PyTorch return the memory of a deleted model to the computer.

    On Windows it keeps freed memory for later use, for as long as the program runs. Each time a big
    block is freed, though, it hands back one part of what has been unused for a tenth of a second.
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return
    for _ in range(16):
        time.sleep(0.11)
        torch.empty(64_000_000, dtype=torch.uint8)


tabfm_weights = _Weights()

# The layers whose start is a good moment to look up: evenly spread, about 0.1 s apart.
_TABFM_LAYER = "MultiheadAttentionBlock"
_on_layer: ContextVar[Callable[[], None] | None] = ContextVar("on_layer", default=None)


def _watch(model: Any) -> int:
    """Have ``_on_layer`` called before each of the returned number of layers.

    This lets a prediction report its progress and be cancelled; it does not change the values.
    """
    def step(_module: Any, _inputs: Any) -> None:
        on_layer = _on_layer.get()
        if on_layer is not None:
            on_layer()

    layers = [m for m in model.modules() if type(m).__name__ == _TABFM_LAYER]
    for layer in layers:
        layer.register_forward_pre_hook(step)
    return len(layers)


class TabFMBackend(ImputeBackend):
    """Google Research TabFM — a tabular foundation model.

    Zero-shot *in-context learning*: the complete rows are handed to the model as context at
    inference time; there is no dataset-specific training. It takes mixed-type pandas frames
    directly (no manual encoding). Weights download from the Hugging Face Hub on first use and are
    cached; everything then runs locally.
    """

    name = "tabfm"
    label = "TabFM foundation model"

    #: TabFM's own default is 32 in-context estimators. The runtime grows with their number, and in
    #: our benchmarks the accuracy did not (mean absolute error 45.2 @1 and 45.1 @4 on 381 rows of
    #: scikit-learn's diabetes study). A small ensemble keeps interactive imputation practical while
    #: retaining some averaging on harder datasets.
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

    @classmethod
    def download_bytes(cls, task: str) -> int:
        return missing_bytes(_TABFM_REPO, _tabfm_file(task), _TABFM_BYTES)

    def _load(self, task: str):
        try:
            from tabfm import TabFMClassifier, TabFMRegressor  # sklearn-style wrappers
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImputeBackendError(
                "TabFM is not installed. Install it with: pip install 'tabfm[pytorch] @ "
                "git+https://github.com/google-research/tabfm.git'."
            ) from exc

        model_type = "classification" if task == "classification" else "regression"
        weights = tabfm_weights.get(model_type)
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
        checkpoint(0.0, tr("progress.predicting"))
        total, done = max(1, self._n_estimators * tabfm_weights.layers), count(1)
        watched = _on_layer.set(lambda: checkpoint(next(done) / total))
        try:
            return self._model.predict(X)
        finally:
            _on_layer.reset(watched)
            tabfm_weights.keep()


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


def download_bytes(name: str, task: str) -> int:
    """How much the backend has to fetch from the internet before its first use."""
    cls = _BACKENDS.get(name)
    return cls.download_bytes(task) if cls is not None and cls.is_available() else 0


def available_backends() -> list[dict[str, Any]]:
    """Metadata for the UI: each backend's name, label, and whether it can run right now."""
    return [
        {"name": cls.name, "label": cls.label, "available": cls.is_available()}
        for cls in _BACKENDS.values()
    ]
