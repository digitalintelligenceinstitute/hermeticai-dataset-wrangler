"""History panel: the ordered list of applied steps, with undo/redo controls.

The list *is* the reproducible pipeline. Steps at or before the cursor are 'applied'; steps after
it (created by an earlier undo) are shown greyed-out as a redoable future.
"""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.history import History
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.ui import theme


class HistoryPanel(QWidget):
    undo_requested = Signal()
    redo_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self._list = QListWidget()
        layout.addWidget(self._list)

        buttons = QHBoxLayout()
        self._undo_btn = QPushButton(tr("history.undo"))
        self._redo_btn = QPushButton(tr("history.redo"))
        self._undo_btn.clicked.connect(self.undo_requested)
        self._redo_btn.clicked.connect(self.redo_requested)
        buttons.addWidget(self._undo_btn)
        buttons.addWidget(self._redo_btn)
        layout.addLayout(buttons)

        self.clear()

    def clear(self) -> None:
        self._list.clear()
        self._undo_btn.setEnabled(False)
        self._redo_btn.setEnabled(False)

    def update_history(self, history: History | None) -> None:
        self._list.clear()
        if history is None:
            self._undo_btn.setEnabled(False)
            self._redo_btn.setEnabled(False)
            return

        entries = history.entries()
        if not entries:
            placeholder = QListWidgetItem(tr("history.empty"))
            placeholder.setForeground(QColor(theme.current().muted))
            self._list.addItem(placeholder)

        for i, entry in enumerate(entries):
            item = QListWidgetItem(f"{i + 1}. {entry.description}")
            if i > history.cursor:
                # Redoable 'future' step — show greyed out.
                item.setForeground(QColor(theme.current().muted))
            self._list.addItem(item)

        self._undo_btn.setEnabled(history.can_undo())
        self._redo_btn.setEnabled(history.can_redo())
