"""A search box that goes to a column by part of its name."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QLineEdit, QWidget

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.parsing import fold


def matching_columns(text: str, columns: list[str], labels: dict[str, str]) -> list[str]:
    """Columns whose name contains ``text``, best first, then those whose label does.

    Case and accents do not matter. A name that is or starts with ``text`` is meant more often than
    one that merely contains it: "q2" is q2 before q21, and q21 before faq2.
    """
    wanted = fold(text.strip())
    if not wanted:
        return []
    found = []
    for position, column in enumerate(columns):
        name = fold(column)
        if name == wanted:
            rank = 0
        elif name.startswith(wanted):
            rank = 1
        elif wanted in name:
            rank = 2
        elif wanted in fold(labels.get(column, "")):
            rank = 3
        else:
            continue
        found.append((rank, position, column))
    return [column for _, _, column in sorted(found)]


class ColumnFinder(QWidget):
    #: The name of the column to show.
    found = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._columns: list[str] = []
        self._labels: dict[str, str] = {}
        self._matches: list[str] = []
        self._current = 0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._count = QLabel()
        layout.addWidget(self._count)
        self.input = QLineEdit()
        self.input.setPlaceholderText(tr("columns.find"))
        self.input.setToolTip(tr("columns.find_hint"))
        self.input.setClearButtonEnabled(True)
        self.input.setMinimumWidth(230)
        self.input.textChanged.connect(self._search)
        layout.addWidget(self.input)

    def set_columns(self, columns: list[str], labels: dict[str, str]) -> None:
        self._columns, self._labels = columns, labels
        self._matches = matching_columns(self.input.text(), columns, labels)
        self._current = min(self._current, max(0, len(self._matches) - 1))
        self._show_count()

    def start(self) -> None:
        self.input.setFocus()
        self.input.selectAll()

    def _search(self, text: str) -> None:
        self._matches, self._current = matching_columns(text, self._columns, self._labels), 0
        self._go()

    def step(self, by: int) -> None:
        if self._matches:
            self._current = (self._current + by) % len(self._matches)
        self._go()

    def _go(self) -> None:
        self._show_count()
        if self._matches:
            self.found.emit(self._matches[self._current])

    def _show_count(self) -> None:
        if not self.input.text().strip() or not self._columns:
            self._count.clear()
        elif self._matches:
            self._count.setText(f"{self._current + 1} / {len(self._matches)}")
        else:
            self._count.setText(tr("columns.not_found"))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.step(-1 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1)
        elif event.key() == Qt.Key.Key_Escape:
            self.input.clear()
        else:
            super().keyPressEvent(event)
