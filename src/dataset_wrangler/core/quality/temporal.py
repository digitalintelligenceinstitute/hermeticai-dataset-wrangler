"""Heuristic detection of numeric columns that actually encode dates/times.

Surveys and exports often store dates as raw numbers — Unix timestamps or Excel serial days.
:func:`guess_temporal_encoding` inspects a column's typical magnitude and returns the most likely
encoding, which the UI/assistant can offer to convert via
:class:`~dataset_wrangler.core.transform.commands.NumericToDatetime`.

This is a *suggestion only* (magnitude-based); the user confirms before any conversion is applied.
"""

from __future__ import annotations

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset

# (encoding name, inclusive median range). Ordered from largest magnitude to smallest so the first
# match wins. Ranges are chosen to cover roughly 2001–2065 for Unix and 1954–2064 for Excel.
_BANDS: list[tuple[str, float, float]] = [
    ("unix_ns", 1e18, 3e18),
    ("unix_us", 1e15, 3e15),
    ("unix_ms", 1e12, 3e12),
    ("unix_s", 1e9, 3e9),
    ("excel_serial", 20_000, 60_000),
]


def guess_temporal_encoding(dataset: Dataset, column: str) -> str | None:
    """Return a likely temporal encoding for a numeric ``column``, or ``None`` if none fits."""
    if column not in dataset.columns or not dataset.dtype_of(column).is_numeric():
        return None
    median = dataset.frame.select(pl.col(column).median()).collect().item()
    if median is None:
        return None
    value = float(median)
    for name, low, high in _BANDS:
        if low <= value <= high:
            return name
    return None
