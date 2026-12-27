"""History panel: the ordered list of applied steps, and what can be done with them.

The list *is* the reproducible pipeline. Steps at or before the cursor are 'applied'; steps after
it (created by an earlier undo) are shown greyed-out as a redoable future. For the selected step the
panel says what it did to the data, and offers to go to that point, to change it or to take it out.
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QGridLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.history import History
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.transform.fields import fields_of
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.dialogs.change_dialog import effects


class HistoryPanel(QWidget):
    undo_requested = Signal()
    redo_requested = Signal()
    go_requested = Signal(int)      # the step to go to, from 0; -1 is the file as opened
    change_requested = Signal(int)
    remove_requested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._history: History | None = None
        layout = QVBoxLayout(self)

        self._list = QListWidget()
        self._list.setWordWrap(True)
        self._list.currentRowChanged.connect(lambda _: self._show_step())
        self._list.itemDoubleClicked.connect(lambda _: self._go_btn.click())
        layout.addWidget(self._list, 1)
        self._details = QLabel()
        self._details.setWordWrap(True)
        layout.addWidget(self._details)

        buttons = QGridLayout()

        def button(text: str, row: int, column: int, span: int = 1) -> QPushButton:
            made = QPushButton(tr(text))
            buttons.addWidget(made, row, column, 1, span)
            return made

        self._go_btn = button("history.go", 0, 0, 2)
        self._change_btn = button("history.change", 0, 2, 2)
        self._remove_btn = button("history.remove", 0, 4, 2)
        self._undo_btn = button("history.undo", 1, 0, 3)
        self._redo_btn = button("history.redo", 1, 3, 3)
        self._undo_btn.clicked.connect(self.undo_requested)
        self._redo_btn.clicked.connect(self.redo_requested)
        # Row 0 of the list is the file as opened, so step 0 stands in row 1.
        for made, signal in ((self._go_btn, self.go_requested),
                             (self._change_btn, self.change_requested),
                             (self._remove_btn, self.remove_requested)):
            made.clicked.connect(lambda _=False, s=signal: s.emit(self._list.currentRow() - 1))
        layout.addLayout(buttons)

        self.update_history(None)

    def clear(self) -> None:
        self.update_history(None)

    def update_history(self, history: History | None) -> None:
        self._history = history
        entries = history.entries() if history is not None else []
        cursor = history.cursor if history is not None else -1
        self._list.blockSignals(True)
        self._list.clear()
        muted = QColor(theme.current().muted)
        if entries:
            self._list.addItem(tr("history.start"))
            for i, entry in enumerate(entries):
                item = QListWidgetItem(f"{i + 1}. {entry.description}")
                if i > cursor:  # undone, can be redone
                    item.setForeground(muted)
                self._list.addItem(item)
            self._list.setCurrentRow(cursor + 1)
        else:
            placeholder = QListWidgetItem(tr("history.empty"))
            placeholder.setForeground(muted)
            self._list.addItem(placeholder)
        self._list.blockSignals(False)
        self._undo_btn.setEnabled(history is not None and history.can_undo())
        self._redo_btn.setEnabled(history is not None and history.can_redo())
        self._show_step()

    def _show_step(self) -> None:
        """Say what the selected step did, and offer what makes sense for it."""
        history, step = self._history, self._list.currentRow() - 1
        entries = history.entries() if history is not None else []
        cursor = history.cursor if history is not None else -1
        chosen = entries[step] if 0 <= step < len(entries) else None
        in_force = chosen is not None and step <= cursor
        self._go_btn.setEnabled(bool(entries) and -1 <= step != cursor)
        self._change_btn.setEnabled(in_force and bool(fields_of(chosen.command)))
        self._remove_btn.setEnabled(in_force)
        lines = effects(chosen.change, done=True) if chosen is not None and chosen.change else []
        color = theme.current().warning if lines and chosen.change.loses_data else (
            theme.current().muted)
        self._details.setVisible(bool(entries))
        self._details.setText(
            f"<span style='color:{color}'>{'<br>'.join(escape(line) for line in lines)}</span>"
            if lines else tr("history.hint")
        )
