"""The quality panel must apply findings to the column they were found in, and nothing else."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # noqa: E402

import polars as pl  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.ui.panels import QualityPanel  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def panel(app):
    session = Session(AppSettings())
    session.history = History(Dataset.from_frame(pl.DataFrame({
        "first": ["p", "q", "r"] * 4,
        "city": ["Boston", "boston", "Bostn"] * 4,
    })))
    panel = QualityPanel(session, run=lambda *args, **kwargs: True)
    panel.refresh_columns()
    panel.emitted = []
    panel.command_approved.connect(panel.emitted.append)
    return panel


def _detect(app, panel, column: str) -> None:
    panel._cluster_column.setCurrentText(column)
    panel._detect_clusters()
    QThreadPool.globalInstance().waitForDone(10000)
    for _ in range(20):
        app.processEvents()


def test_findings_go_to_the_column_they_came_from(app, panel) -> None:
    _detect(app, panel, "city")
    panel._cluster_column.setCurrentText("first")
    panel._apply_clusters()
    assert [c.column for c in panel.emitted] == ["city"]


def test_uncertain_variants_start_unticked(app, panel) -> None:
    _detect(app, panel, "city")
    assert "Bostn" not in panel._cluster_mapping()
    parent = panel._cluster_list.topLevelItem(0)
    for i in range(parent.childCount()):
        parent.child(i).setCheckState(0, Qt.CheckState.Checked)
    parent.setText(0, "Boston, MA")
    assert panel._cluster_mapping() == dict.fromkeys(("Boston", "boston", "Bostn"), "Boston, MA")


def test_a_data_change_clears_findings_but_keeps_the_selection(app, panel) -> None:
    _detect(app, panel, "city")
    panel.refresh_columns()
    panel._apply_clusters()
    assert panel.emitted == []
    assert panel._cluster_column.currentText() == "city"
