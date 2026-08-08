"""Visualization: build publication-ready figures from a :class:`Dataset`, GUI-free.

Charts are built with **plotnine** (a grammar-of-graphics / ggplot2 port) and carry an APA-style
theme. Every builder returns a ``plotnine.ggplot`` that renders to a static matplotlib figure —
ideal for research output, exportable to PNG/PDF/SVG/PGF and accompanied by a ready-to-paste LaTeX
snippet. plotnine/matplotlib are imported lazily so the rest of ``core`` stays importable without
the optional ``[viz]`` extra.
"""

from dataset_wrangler.core.viz.builders import (
    ChartError,
    available_charts,
    bar_counts,
    box_plot,
    build_chart,
    correlation_matrix,
    histogram,
    missing_heatmap,
    scatter,
)
from dataset_wrangler.core.viz.export import (
    SAVE_FORMATS,
    draw_figure,
    latex_figure_snippet,
    pgf_preamble_hint,
    save_figure,
)
from dataset_wrangler.core.viz.theme import theme_apa

__all__ = [
    "ChartError",
    "SAVE_FORMATS",
    "available_charts",
    "bar_counts",
    "box_plot",
    "build_chart",
    "correlation_matrix",
    "draw_figure",
    "histogram",
    "latex_figure_snippet",
    "missing_heatmap",
    "pgf_preamble_hint",
    "save_figure",
    "scatter",
    "theme_apa",
]
