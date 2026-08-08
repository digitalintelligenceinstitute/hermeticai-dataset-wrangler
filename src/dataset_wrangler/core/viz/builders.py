"""Chart builders using **plotnine** (a grammar-of-graphics / ggplot2 port).

Each builder returns a ``plotnine.ggplot`` object — a static, publication-ready figure rendered
through matplotlib. This suits research output far better than interactive web charts: figures
export cleanly to PDF/SVG/PGF for papers and carry a consistent APA-style theme.

The module is GUI-free and imports plotnine lazily, so ``import dataset_wrangler.core`` stays cheap
and never drags matplotlib in unless a chart is actually built. plotnine accepts Polars frames
directly (via narwhals), so no pandas round-trip is needed; builders still sample/aggregate for
large data.
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.viz.theme import theme_apa

# Cap on rows pulled for point/distribution charts (keeps them fast on multi-GB data).
DEFAULT_SAMPLE_ROWS = 200_000
_SCATTER_SAMPLE_ROWS = 50_000
_PRIMARY = "#4C78A8"
# Label used for null categories so they still draw a bar instead of vanishing.
MISSING_LABEL = "(missing)"


class ChartError(ValueError):
    """Raised when a chart cannot be built from the given columns (e.g. wrong dtype)."""


def _pn() -> Any:
    try:
        import plotnine as pn
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ChartError(
            "Charting needs 'plotnine'. It ships with the app; reinstall dependencies if this "
            "import failed."
        ) from exc
    return pn


def _require_numeric(dataset: Dataset, *columns: str) -> None:
    for column in columns:
        if column not in dataset.columns:
            raise ChartError(f"Column {column!r} not found.")
        if not dataset.dtype_of(column).is_numeric():
            raise ChartError(f"Column {column!r} must be numeric for this chart.")


def _require_exists(dataset: Dataset, *columns: str) -> None:
    for column in columns:
        if column not in dataset.columns:
            raise ChartError(f"Column {column!r} not found.")


def _sample(dataset: Dataset, columns: list[str], sample_rows: int) -> pl.DataFrame:
    """Return at most ``sample_rows`` rows of ``columns``, spanning the whole frame.

    Taking ``head(n)`` would bias every chart whenever the data arrives sorted — a very common
    case (exports ordered by id, date, or score) — so an oversized frame is sampled
    *systematically*: every k-th row, which spreads the sample across the full range. That keeps
    the scan streaming (no full materialisation) and is deterministic, so the same data always
    redraws the same figure.
    """
    frame = dataset.frame.select(columns)
    total = dataset.row_count()
    if total <= sample_rows:
        return frame.collect()
    step = math.ceil(total / sample_rows)
    return frame.gather_every(step).collect()


# --------------------------------------------------------------------------------------------
# Distribution charts
# --------------------------------------------------------------------------------------------


def histogram(
    dataset: Dataset, column: str, *, bins: int = 30, sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> Any:
    _require_numeric(dataset, column)
    pn = _pn()
    data = _sample(dataset, [column], sample_rows).drop_nulls()
    return (
        pn.ggplot(data, pn.aes(x=column))
        + pn.geom_histogram(bins=bins, fill=_PRIMARY, color="white", size=0.2)
        + pn.labs(x=column, y="Count", title=f"Distribution of {column}")
        + theme_apa()
    )


def box_plot(
    dataset: Dataset, column: str, *, by: str | None = None,
    sample_rows: int = DEFAULT_SAMPLE_ROWS,
) -> Any:
    _require_numeric(dataset, column)
    if by:
        _require_exists(dataset, by)  # must precede the scan, or Polars raises instead of us
    pn = _pn()
    cols = [column] + ([by] if by else [])
    data = _sample(dataset, cols, sample_rows).drop_nulls()
    if by:
        data = data.with_columns(pl.col(by).cast(pl.String))
        plot = (
            pn.ggplot(data, pn.aes(x=by, y=column))
            + pn.geom_boxplot(fill=_PRIMARY, alpha=0.7, outlier_alpha=0.3)
            + pn.labs(x=by, y=column, title=f"{column} by {by}")
        )
    else:
        # geom_boxplot needs a discrete x; use a constant category.
        data = data.with_columns(pl.lit(column).alias("__grp"))
        plot = (
            pn.ggplot(data, pn.aes(x="__grp", y=column))
            + pn.geom_boxplot(fill=_PRIMARY, alpha=0.7, outlier_alpha=0.3, width=0.4)
            + pn.labs(x="", y=column, title=f"Box plot of {column}")
        )
    return plot + theme_apa()


def bar_counts(dataset: Dataset, column: str, *, top: int = 30) -> Any:
    """Bar chart of the most frequent categories (counts aggregated lazily in Polars)."""
    _require_exists(dataset, column)
    pn = _pn()
    counts = (
        # Nulls must become a real label: as nulls they get a tick on the axis but plotnine
        # drops the row, leaving a phantom "None" category with no bar next to it.
        dataset.frame.select(
            pl.col(column).cast(pl.String).fill_null(MISSING_LABEL).alias(column)
        )
        .group_by(column)
        .agg(pl.len().alias("count"))
        # Break count ties by name so the same data always yields the same chart.
        .sort(["count", column], descending=[True, False])
        .head(top)
        .collect()
    )
    order = counts.get_column(column).to_list()
    return (
        pn.ggplot(counts, pn.aes(x=column, y="count"))
        + pn.geom_col(fill=_PRIMARY)
        # coord_flip puts limits[0] at the *bottom*, so reverse to get the largest bar on top.
        + pn.scale_x_discrete(limits=list(reversed(order)))
        + pn.coord_flip()
        + pn.labs(x=column, y="Count", title=f"Top {min(top, len(order))} values of {column}")
        + theme_apa()
    )


def scatter(
    dataset: Dataset, x: str, y: str, *, color: str | None = None,
    sample_rows: int = _SCATTER_SAMPLE_ROWS,
) -> Any:
    _require_numeric(dataset, x, y)
    if color:
        _require_exists(dataset, color)  # must precede the scan, or Polars raises instead of us
    pn = _pn()
    cols = [x, y] + ([color] if color else [])
    data = _sample(dataset, cols, sample_rows).drop_nulls()
    if color:
        mapping = pn.aes(x=x, y=y, color=color)
        layer = pn.geom_point(alpha=0.6, size=1.6)
    else:
        mapping = pn.aes(x=x, y=y)
        layer = pn.geom_point(alpha=0.6, size=1.6, color=_PRIMARY)
    return (
        pn.ggplot(data, mapping) + layer
        + pn.labs(x=x, y=y, title=f"{y} vs {x}")
        + theme_apa()
    )


# --------------------------------------------------------------------------------------------
# Dataset-level charts
# --------------------------------------------------------------------------------------------


def missing_heatmap(dataset: Dataset, *, max_columns: int = 80) -> Any:
    """Missing-value proportion per column, as a horizontal bar chart."""
    pn = _pn()
    columns = dataset.columns[:max_columns]
    n_rows = dataset.row_count()
    null_counts = dataset.frame.select(
        [pl.col(c).null_count().alias(c) for c in columns]
    ).collect().row(0, named=True)
    data = pl.DataFrame(
        {
            "column": columns,
            "missing_pct": [
                (100 * null_counts[c] / n_rows if n_rows else 0.0) for c in columns
            ],
        }
    )
    return (
        pn.ggplot(data, pn.aes(x="column", y="missing_pct"))
        + pn.geom_col(fill="#E45756")
        + pn.scale_x_discrete(limits=list(reversed(columns)))  # first column at top
        + pn.coord_flip()
        + pn.labs(x="", y="Missing (%)", title="Missing values by column")
        + theme_apa()
    )


def correlation_matrix(dataset: Dataset, *, max_columns: int = 40) -> Any:
    """Pearson correlation heatmap across numeric columns."""
    pn = _pn()
    numeric = [c for c in dataset.columns if dataset.dtype_of(c).is_numeric()][:max_columns]
    if len(numeric) < 2:
        raise ChartError("At least two numeric columns are needed for a correlation matrix.")
    corr = dataset.frame.select(numeric).collect().corr()

    long_rows: list[dict[str, Any]] = []
    for a in numeric:
        col = corr.get_column(a).to_list()
        for j, b in enumerate(numeric):
            value = col[j]
            # A constant column correlates with nothing: Polars yields NaN, which would sail
            # past an ``is None`` check and reach matplotlib as a NaN tick/label.
            if value is None or math.isnan(value):
                value = None
            long_rows.append({"x": a, "y": b, "corr": None if value is None else round(value, 2)})
    data = pl.DataFrame(long_rows, schema={"x": pl.String, "y": pl.String, "corr": pl.Float64})

    return (
        pn.ggplot(data, pn.aes(x="x", y="y", fill="corr"))
        + pn.geom_tile(color="white")
        + pn.geom_text(pn.aes(label="corr"), size=7)
        + pn.scale_fill_gradient2(low="#B2182B", mid="white", high="#2166AC",
                                  midpoint=0, limits=[-1, 1])
        + pn.scale_x_discrete(limits=numeric)
        + pn.scale_y_discrete(limits=list(reversed(numeric)))
        + pn.labs(x="", y="", title="Correlation matrix (Pearson)", fill="r")
        + theme_apa()
        + _pn().theme(axis_text_x=_pn().element_text(rotation=45, ha="right"))
    )


# --------------------------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------------------------

# kind -> (builder, human label, required column params).
_CHARTS = {
    "histogram": (histogram, "Histogram", ["column"]),
    "box": (box_plot, "Box plot", ["column"]),
    "bar": (bar_counts, "Bar (category counts)", ["column"]),
    "scatter": (scatter, "Scatter", ["x", "y"]),
    "missing": (missing_heatmap, "Missing-value map", []),
    "correlation": (correlation_matrix, "Correlation matrix", []),
}


def available_charts() -> list[dict[str, Any]]:
    """Metadata for the UI: which charts exist and what columns each needs."""
    return [
        {"kind": kind, "label": label, "needs": needs}
        for kind, (_, label, needs) in _CHARTS.items()
    ]


def build_chart(dataset: Dataset, kind: str, **params: Any) -> Any:
    entry = _CHARTS.get(kind)
    if entry is None:
        raise ChartError(f"Unknown chart kind: {kind!r}")
    return entry[0](dataset, **params)
