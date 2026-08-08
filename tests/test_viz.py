"""Plotnine chart builders, APA theme, and export (incl. LaTeX snippets).

Rendering uses matplotlib's non-interactive Agg backend so these run headlessly.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # noqa: E402 - must precede any pyplot/plotnine import

import random  # noqa: E402
from pathlib import Path  # noqa: E402

import polars as pl  # noqa: E402
import pytest  # noqa: E402

from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.viz import (  # noqa: E402
    ChartError,
    available_charts,
    bar_counts,
    box_plot,
    build_chart,
    correlation_matrix,
    draw_figure,
    histogram,
    latex_figure_snippet,
    missing_heatmap,
    save_figure,
    scatter,
)
from dataset_wrangler.core.viz.builders import MISSING_LABEL, _sample  # noqa: E402


@pytest.fixture(scope="module")
def viz_dataset() -> Dataset:
    random.seed(7)
    n = 200
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "age": [random.gauss(40, 10) for _ in range(n)],
                "income": [random.gauss(5000, 1200) for _ in range(n)],
                "group": [random.choice(["A", "B", "C"]) for _ in range(n)],
                "city": [random.choice(["NY", "Boston", "LA", "NY"]) for _ in range(n)],
                "score": [random.choice([1, 2, 3, None]) for _ in range(n)],
            }
        ),
        name="viz",
    )


def _is_ggplot(obj: object) -> bool:
    return hasattr(obj, "draw") and hasattr(obj, "save")


def test_builders_return_ggplots(viz_dataset: Dataset) -> None:
    assert _is_ggplot(histogram(viz_dataset, "age"))
    assert _is_ggplot(box_plot(viz_dataset, "income", by="group"))
    assert _is_ggplot(box_plot(viz_dataset, "age"))
    assert _is_ggplot(bar_counts(viz_dataset, "city"))
    assert _is_ggplot(scatter(viz_dataset, "age", "income", color="score"))
    assert _is_ggplot(missing_heatmap(viz_dataset))
    assert _is_ggplot(correlation_matrix(viz_dataset))


def test_draw_returns_matplotlib_figure(viz_dataset: Dataset) -> None:
    from matplotlib.figure import Figure

    fig = draw_figure(histogram(viz_dataset, "age"))
    assert isinstance(fig, Figure)
    import matplotlib.pyplot as plt

    plt.close(fig)


def test_dispatch_and_metadata(viz_dataset: Dataset) -> None:
    kinds = {c["kind"] for c in available_charts()}
    assert {"histogram", "box", "bar", "scatter", "missing", "correlation"} <= kinds
    assert _is_ggplot(build_chart(viz_dataset, "histogram", column="age"))


@pytest.mark.parametrize("ext", ["png", "pdf", "svg"])
def test_save_vector_and_raster(viz_dataset: Dataset, tmp_path: Path, ext: str) -> None:
    out = tmp_path / f"chart.{ext}"
    save_figure(histogram(viz_dataset, "age"), out, width=4, height=3)
    assert out.exists() and out.stat().st_size > 0


def test_latex_snippet_includegraphics_for_pdf() -> None:
    snippet = latex_figure_snippet("figs/hist.pdf", caption="Age distribution", label="agehist")
    assert "\\begin{figure}" in snippet
    assert "\\includegraphics[width=0.8\\textwidth]{hist.pdf}" in snippet
    assert "\\caption{Age distribution}" in snippet
    assert "\\label{fig:agehist}" in snippet


def test_latex_snippet_input_for_pgf() -> None:
    snippet = latex_figure_snippet("figs/hist.pgf", caption="X", label="p")
    assert "\\input{hist.pgf}" in snippet
    assert "usepackage{pgf}" in snippet


def test_latex_caption_is_escaped() -> None:
    snippet = latex_figure_snippet("f.pdf", caption="income & age > 50%")
    assert "\\&" in snippet and "\\%" in snippet


def _y_labels_top_to_bottom(plot: object) -> list[str]:
    """Axis tick labels of a drawn plot, read top-to-bottom as a reader sees them."""
    import matplotlib.pyplot as plt

    fig = draw_figure(plot)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    plt.close(fig)
    return list(reversed(labels))  # matplotlib yields bottom-to-top


def test_bar_counts_puts_the_largest_bar_on_top(viz_dataset: Dataset) -> None:
    # coord_flip reverses the discrete scale, so a naive limits= order buries the top category
    # at the bottom of a "Top N" chart.
    assert _y_labels_top_to_bottom(bar_counts(viz_dataset, "city"))[0] == "NY"


def test_bar_counts_labels_missing_instead_of_dropping_it() -> None:
    # Nulls used to reach the discrete scale as None: a tick appeared but plotnine dropped the
    # row, leaving a phantom "None" category with no bar beside it.
    dataset = Dataset.from_frame(pl.DataFrame({"c": ["a", "a", "b", None, None, None]}))
    labels = _y_labels_top_to_bottom(bar_counts(dataset, "c"))
    assert labels[0] == MISSING_LABEL  # 3 nulls beat both real categories
    assert "None" not in labels


def test_bar_counts_breaks_ties_deterministically() -> None:
    dataset = Dataset.from_frame(pl.DataFrame({"c": ["b", "b", "a", "a", "c", "c"]}))
    runs = {tuple(_y_labels_top_to_bottom(bar_counts(dataset, "c"))) for _ in range(4)}
    assert len(runs) == 1


def test_sample_spans_the_frame_rather_than_taking_the_head() -> None:
    # head() biases every chart on sorted data, which is how most exports arrive.
    dataset = Dataset.from_frame(pl.DataFrame({"v": list(range(100_000))}).sort("v"))
    mean = _sample(dataset, ["v"], 1_000).get_column("v").mean()
    assert abs(mean - 49_999.5) < 1_000  # head() would give ~499.5


def test_sample_returns_everything_below_the_cap() -> None:
    dataset = Dataset.from_frame(pl.DataFrame({"v": list(range(50))}))
    assert _sample(dataset, ["v"], 1_000).height == 50


def test_save_honours_fmt_when_the_filename_lacks_an_extension(
    viz_dataset: Dataset, tmp_path: Path
) -> None:
    # matplotlib infers the writer from the filename, so this silently produced a PNG.
    written = save_figure(histogram(viz_dataset, "age"), tmp_path / "chart", fmt="pdf")
    assert written.name == "chart.pdf"
    assert written.read_bytes().startswith(b"%PDF")


def test_correlation_matrix_survives_a_constant_column() -> None:
    # A constant column correlates with nothing; Polars returns NaN, which is not None.
    dataset = Dataset.from_frame(
        pl.DataFrame({"a": [1.0, 2, 3, 4], "b": [2.0, 4, 6, 8], "c": [5.0, 5, 5, 5]})
    )
    import matplotlib.pyplot as plt

    fig = draw_figure(correlation_matrix(dataset))
    assert not any("nan" in t.get_text().lower() for t in fig.axes[0].texts)
    plt.close(fig)


def test_missing_group_column_raises_chart_error(viz_dataset: Dataset) -> None:
    # These checks ran after the scan, so Polars raised ColumnNotFoundError first and the UI
    # showed a raw engine message instead of a friendly one.
    with pytest.raises(ChartError):
        box_plot(viz_dataset, "age", by="does_not_exist")
    with pytest.raises(ChartError):
        scatter(viz_dataset, "age", "income", color="does_not_exist")


def test_chart_errors(viz_dataset: Dataset) -> None:
    with pytest.raises(ChartError):
        histogram(viz_dataset, "city")  # non-numeric
    with pytest.raises(ChartError):
        scatter(viz_dataset, "age", "group")  # y non-numeric

    one_numeric = Dataset.from_frame(pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}))
    with pytest.raises(ChartError):
        correlation_matrix(one_numeric)  # needs >= 2 numeric columns
