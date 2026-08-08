"""AI-assisted (model-based) missing-value imputation.

Missing values are filled by treating the incomplete column as a prediction *target*: rows where
it is present become the model's context/training data, and rows where it is missing are predicted
from the other columns. Two backends:

  * **gradient boosting** (scikit-learn ``HistGradientBoosting*``) — always available, handles
    missing feature values natively, no setup.
  * **TabFM** (Google Research tabular foundation model) — zero-shot in-context predictions when the
    optional ``tabfm`` package is installed; downloads weights once, then runs locally.

Laziness is preserved: only the feature/target columns, a capped training sample, and the missing
rows are collected; the imputed column is merged back with a lazy join so the rest of the frame is
never materialised.
"""

from dataset_wrangler.core.impute.backends import available_backends, get_backend
from dataset_wrangler.core.impute.imputer import ImputeError, ImputeResult, impute_column

__all__ = [
    "ImputeError",
    "ImputeResult",
    "available_backends",
    "get_backend",
    "impute_column",
]
