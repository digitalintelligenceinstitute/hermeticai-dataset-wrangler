"""Data-quality analysis: outlier detection and fuzzy category-variant clustering.

These modules *detect and describe* problems; they return plain result objects. Acting on the
findings is done through :class:`~dataset_wrangler.core.transform.base.Command` objects
(``HandleOutliers``, ``RemapValues``) so every fix stays undoable and reproducible.
"""

from dataset_wrangler.core.quality.clustering import (
    ValueCluster,
    cluster_column,
    cluster_values,
)
from dataset_wrangler.core.quality.outliers import OutlierResult, detect_outliers, outlier_mask
from dataset_wrangler.core.quality.score import QualityScore, compute_quality_score
from dataset_wrangler.core.quality.temporal import guess_temporal_encoding
from dataset_wrangler.core.quality.text_clustering import (
    TextClusterResult,
    cluster_texts,
    label_clusters,
    samples_by_cluster,
)

__all__ = [
    "OutlierResult",
    "QualityScore",
    "TextClusterResult",
    "ValueCluster",
    "cluster_column",
    "cluster_texts",
    "cluster_values",
    "compute_quality_score",
    "detect_outliers",
    "guess_temporal_encoding",
    "label_clusters",
    "outlier_mask",
    "samples_by_cluster",
]
