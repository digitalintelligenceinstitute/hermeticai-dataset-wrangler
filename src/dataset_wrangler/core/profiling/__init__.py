"""Automatic dataset profiling.

Produces a full report immediately after a dataset loads: a dataset-level overview plus a
per-column profile (types, missingness, cardinality, summary stats, examples, and a set of
data-shape flags such as constant / near-constant / mixed-type columns).

Everything is computed with Polars aggregations (single or few passes) rather than row-by-row
Python, so it stays fast on large frames.
"""

from dataset_wrangler.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
    OverviewProfile,
)
from dataset_wrangler.core.profiling.profiler import profile_dataset

__all__ = ["ColumnProfile", "DatasetProfile", "OverviewProfile", "profile_dataset"]
