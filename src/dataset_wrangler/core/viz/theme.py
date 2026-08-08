"""An APA-style plotnine theme for publication-ready figures.

Approximates APA 7th-edition figure conventions: a clean sans-serif font, no background grid,
solid black axis lines, no top/right spines, and restrained sizing. Figure titles are kept inside
the plot for on-screen preview; in a manuscript the title normally moves to the figure caption.
"""

from __future__ import annotations

from typing import Any

# APA prefers a sans-serif face (Arial/Calibri/Helvetica). "DejaVu Sans" is always available with
# matplotlib and reads almost identically; substitute a specific face via ``base_family`` if the
# target journal requires it.
_DEFAULT_FAMILY = "DejaVu Sans"


def theme_apa(base_size: float = 11.0, base_family: str = _DEFAULT_FAMILY) -> Any:
    """Return a plotnine theme approximating APA figure style."""
    import plotnine as pn

    return pn.theme_classic(base_size=base_size, base_family=base_family) + pn.theme(
        # Bold, black axis titles and clear tick labels.
        axis_title=pn.element_text(weight="bold", color="black"),
        axis_text=pn.element_text(color="black"),
        axis_line=pn.element_line(color="black", size=0.5),
        axis_ticks=pn.element_line(color="black", size=0.5),
        # Left-aligned title, slightly larger; APA figures avoid decorative styling.
        plot_title=pn.element_text(size=base_size + 2, weight="bold", ha="left", margin={"b": 8}),
        # No background grid or panel border.
        panel_grid=pn.element_blank(),
        panel_background=pn.element_blank(),
        # Legend: no box, placed to the right.
        legend_key=pn.element_blank(),
        legend_title=pn.element_text(weight="bold"),
        legend_background=pn.element_blank(),
        figure_size=(6.0, 4.0),
        dpi=300,
    )
