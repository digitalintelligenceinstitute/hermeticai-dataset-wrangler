"""Collapsible tool sections — folding must actually shrink the panel and be reversible."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # noqa: E402

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402

from dataset_wrangler.ui.widgets import CollapsibleSection  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _section(app, expanded: bool = True) -> CollapsibleSection:
    section = CollapsibleSection("Outlier detection", expanded=expanded)
    section.content_layout.addWidget(QLabel("row one"))
    section.content_layout.addWidget(QPushButton("Apply"))
    section.show()
    app.processEvents()
    return section


def test_starts_in_requested_state(app) -> None:
    assert _section(app, expanded=True).is_expanded() is True
    assert _section(app, expanded=False).is_expanded() is False


def test_collapsing_hides_body_and_shrinks(app) -> None:
    section = _section(app, expanded=True)
    expanded_h = section.sizeHint().height()

    section.set_expanded(False)
    app.processEvents()
    assert section.is_expanded() is False
    assert section.sizeHint().height() < expanded_h   # folded away, only the header remains

    section.set_expanded(True)
    app.processEvents()
    assert section.is_expanded() is True
    assert section.sizeHint().height() == expanded_h  # fully restored


def test_header_marker_reflects_state(app) -> None:
    section = _section(app, expanded=True)
    assert section._header.text().startswith("▾")
    section.set_expanded(False)
    assert section._header.text().startswith("▸")
    # The title itself is always visible, collapsed or not.
    assert "Outlier detection" in section._header.text()


def test_clicking_header_toggles(app) -> None:
    section = _section(app, expanded=True)
    section._header.click()
    app.processEvents()
    assert section.is_expanded() is False
