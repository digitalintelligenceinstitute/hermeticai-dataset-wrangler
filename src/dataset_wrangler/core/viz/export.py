"""Export plotnine figures for publication, and generate ready-to-paste LaTeX.

Supported raster/vector formats: PNG (preview/slides), PDF & SVG (vector, journals), and **PGF**
— matplotlib's native LaTeX vector format, which a paper can ``\\input`` directly so the figure
uses the document's own fonts and math. For any exported file we also emit a complete ``figure``
environment snippet the researcher can drop straight into a manuscript.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# format -> human label. PGF is grouped with the vector formats but flagged as LaTeX-native.
SAVE_FORMATS: dict[str, str] = {
    "png": "PNG image",
    "pdf": "PDF (vector)",
    "svg": "SVG (vector)",
    "pgf": "PGF (LaTeX-native vector)",
}


def draw_figure(plot: Any) -> Any:
    """Render a plotnine plot to a matplotlib ``Figure`` (for embedding in the GUI)."""
    return plot.draw(show=False)


def save_figure(
    plot: Any,
    path: str | Path,
    *,
    width: float = 6.0,
    height: float = 4.0,
    dpi: int = 300,
    fmt: str | None = None,
) -> Path:
    """Save ``plot`` to ``path``. Format is inferred from the extension unless ``fmt`` is given.

    Returns the path actually written, which may differ from ``path`` when the caller supplied a
    filename whose extension does not match ``fmt``.
    """
    path = Path(path)
    fmt = (fmt or path.suffix.lstrip(".")).lower()
    if fmt not in SAVE_FORMATS:
        raise ValueError(f"Unsupported export format: {fmt!r}. Choose from {sorted(SAVE_FORMATS)}.")
    if fmt == "pgf":
        _configure_pgf()
    # matplotlib picks the writer from the filename, so a name without the matching extension
    # (e.g. "chart" with fmt="pdf") would silently produce a PNG. Append the extension and pass
    # the format explicitly, then report back the path the caller can actually open.
    if path.suffix.lower().lstrip(".") != fmt:
        path = path.with_name(f"{path.name}.{fmt}")
    plot.save(path, format=fmt, width=width, height=height, units="in", dpi=dpi, verbose=False)
    return path


def _configure_pgf() -> None:
    """Make the matplotlib PGF backend use LaTeX's own fonts (Computer Modern).

    Setting ``pgf.rcfonts = False`` avoids rebuilding matplotlib font metrics (e.g. DejaVu) through
    the LaTeX toolchain — which is slow and often fails — and is the recommended setup for papers
    anyway, since the figure then matches the document's fonts. Requires a working LaTeX install.
    """
    import matplotlib

    matplotlib.rcParams["pgf.rcfonts"] = False
    matplotlib.rcParams["pgf.texsystem"] = "pdflatex"


def pgf_preamble_hint() -> str:
    """LaTeX preamble packages required to ``\\input`` a PGF figure."""
    return r"\usepackage{pgf}    % required to \input a .pgf figure"


def latex_figure_snippet(
    image_path: str | Path,
    *,
    caption: str = "",
    label: str = "",
    width_frac: float = 0.8,
    placement: str = "htbp",
) -> str:
    """Return a complete LaTeX ``figure`` environment referencing ``image_path``.

    ``.pgf`` files are pulled in with ``\\input`` (they are LaTeX source); everything else uses
    ``\\includegraphics``.
    """
    path = Path(image_path)
    name = path.name
    is_pgf = path.suffix.lower() == ".pgf"

    if is_pgf:
        include = (
            f"  \\resizebox{{{width_frac}\\textwidth}}{{!}}{{\\input{{{name}}}}}"
        )
    else:
        include = f"  \\includegraphics[width={width_frac}\\textwidth]{{{name}}}"

    lines = [f"\\begin{{figure}}[{placement}]", "  \\centering", include]
    if caption:
        lines.append(f"  \\caption{{{_latex_escape(caption)}}}")
    if label:
        lines.append(f"  \\label{{fig:{label}}}")
    lines.append("\\end{figure}")

    snippet = "\n".join(lines)
    if is_pgf:
        snippet = f"% Preamble: {pgf_preamble_hint()}\n{snippet}"
    return snippet


def _latex_escape(text: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text
