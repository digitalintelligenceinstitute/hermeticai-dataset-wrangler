"""Visualization panel: build APA-style plotnine charts and export them (with LaTeX).

The chart is rendered to a native matplotlib canvas (``FigureCanvasQTAgg``) — no web engine
needed. Exports go to PNG/PDF/SVG/PGF, and each export produces a ready-to-paste LaTeX ``figure``
snippet (shown and copied to the clipboard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.viz import (
    ChartError,
    available_charts,
    build_chart,
    draw_figure,
    latex_figure_snippet,
    save_figure,
)
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.widgets import keep_narrow

_NONE = "—"
_SCREEN_DPI = 100


class VizPanel(QWidget):
    """Chart builder + exporter bound to the current dataset."""

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._current_plot: Any | None = None
        self._canvas: QWidget | None = None
        self._charts = available_charts()

        layout = QVBoxLayout(self)
        layout.addLayout(self._build_controls())
        self._canvas_holder = QVBoxLayout()
        self._empty = QLabel(tr("viz.empty"))
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas_holder.addWidget(self._empty)
        layout.addLayout(self._canvas_holder, stretch=1)
        layout.addLayout(self._build_export_row())

        self._latex = QPlainTextEdit()
        self._latex.setReadOnly(True)
        self._latex.setPlaceholderText(tr("viz.latex_hint"))
        self._latex.setMaximumHeight(64)
        layout.addWidget(self._latex)

        self._on_kind_changed()

    # -- construction ---------------------------------------------------------------------

    def _build_controls(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._kind = QComboBox()
        for chart in self._charts:
            self._kind.addItem(chart["label"], chart["kind"])
        self._kind.currentIndexChanged.connect(self._on_kind_changed)

        self._x = QComboBox()
        self._y = QComboBox()
        self._color = QComboBox()
        self._by = QComboBox()
        for combo in (self._x, self._y, self._color, self._by):
            keep_narrow(combo)

        self._x_label = QLabel(tr("viz.column"))
        self._y_label = QLabel("Y")
        self._color_label = QLabel(tr("viz.color"))
        self._by_label = QLabel(tr("viz.group"))

        row.addWidget(QLabel(tr("viz.chart")))
        row.addWidget(self._kind)
        for lbl, combo in (
            (self._x_label, self._x), (self._y_label, self._y),
            (self._color_label, self._color), (self._by_label, self._by),
        ):
            row.addWidget(lbl)
            row.addWidget(combo)
        plot_btn = QPushButton(tr("viz.plot"))
        plot_btn.clicked.connect(self._plot)
        row.addStretch(1)
        row.addWidget(plot_btn)
        return row

    def _build_export_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("viz.export")))
        for fmt in ("png", "pdf", "svg", "pgf"):
            btn = QPushButton(fmt.upper())
            btn.clicked.connect(lambda _=False, f=fmt: self._export(f))
            row.addWidget(btn)
        copy_btn = QPushButton(tr("viz.copy_latex"))
        copy_btn.clicked.connect(self._copy_latex)
        row.addStretch(1)
        row.addWidget(copy_btn)
        return row

    # -- dynamic controls -----------------------------------------------------------------

    def _current_kind(self) -> str:
        return self._kind.currentData()

    def _needs(self) -> list[str]:
        kind = self._current_kind()
        return next((c["needs"] for c in self._charts if c["kind"] == kind), [])

    def _on_kind_changed(self) -> None:
        kind = self._current_kind()
        needs = self._needs()
        # X / primary column.
        primary = ("column" in needs) or ("x" in needs)
        self._x_label.setText("X" if "x" in needs else tr("viz.column"))
        self._show(self._x_label, self._x, primary)
        # Y (scatter only).
        self._show(self._y_label, self._y, "y" in needs)
        # Optional color (scatter) and group-by (box).
        self._show(self._color_label, self._color, kind == "scatter")
        self._show(self._by_label, self._by, kind == "box")

    @staticmethod
    def _show(label: QLabel, combo: QComboBox, visible: bool) -> None:
        label.setVisible(visible)
        combo.setVisible(visible)

    def refresh_columns(self) -> None:
        dataset = self._session.dataset
        columns = dataset.columns if dataset is not None else []
        for combo, allow_none in (
            (self._x, False), (self._y, False), (self._color, True), (self._by, True),
        ):
            current = combo.currentText()
            combo.clear()
            if allow_none:
                combo.addItem(_NONE)
            combo.addItems(columns)
            if current:
                idx = combo.findText(current)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    # -- plotting -------------------------------------------------------------------------

    def _collect_params(self) -> dict[str, Any]:
        kind = self._current_kind()
        params: dict[str, Any] = {}
        if kind in ("histogram", "box", "bar"):
            params["column"] = self._x.currentText()
        if kind == "box":
            by = self._by.currentText()
            params["by"] = None if by in ("", _NONE) else by
        if kind == "scatter":
            params["x"] = self._x.currentText()
            params["y"] = self._y.currentText()
            color = self._color.currentText()
            params["color"] = None if color in ("", _NONE) else color
        return params

    def _plot(self) -> None:
        if self._session.dataset is None:
            return
        kind = self._current_kind()
        try:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            plot = build_chart(self._session.dataset, kind, **self._collect_params())
            figure = draw_figure(plot)
        except ChartError as exc:
            QMessageBox.warning(self, tr("panel.visualization"), str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - surface plotting failures to the user
            QMessageBox.warning(self, tr("panel.visualization"), explain(exc))
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._current_plot = plot
        self._show_figure(figure)

    def _show_figure(self, figure: Any) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        # Replace any existing canvas.
        self._empty.hide()
        if self._canvas is not None:
            self._canvas.setParent(None)
            self._canvas.deleteLater()
        # The figure is made for print (300 dpi); at that density its text fills the screen.
        figure.set_dpi(_SCREEN_DPI)
        self._canvas = FigureCanvasQTAgg(figure)
        self._canvas_holder.addWidget(self._canvas)
        self._canvas.draw_idle()

    # -- export ---------------------------------------------------------------------------

    def _export(self, fmt: str) -> None:
        if self._current_plot is None:
            QMessageBox.information(self, tr("panel.visualization"), tr("viz.plot_first"))
            return
        name = f"{self._session.dataset.name}_{self._current_kind()}.{fmt}"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("viz.export"), name, f"{fmt.upper()} (*.{fmt})"
        )
        if not path:
            return
        try:
            # save_figure may correct the extension, so cite the path it actually wrote.
            written = save_figure(self._current_plot, path, fmt=fmt)
        except Exception as exc:  # noqa: BLE001 - e.g. PGF without a LaTeX install
            QMessageBox.critical(self, tr("panel.visualization"), explain(exc))
            return
        snippet = latex_figure_snippet(written, caption=self._session.dataset.name,
                                       label=self._current_kind())
        self._latex.setPlainText(snippet)

    def _copy_latex(self) -> None:
        text = self._latex.toPlainText()
        if text:
            QGuiApplication.clipboard().setText(text)
