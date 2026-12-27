"""A checkable list of columns with a search box, for tables with hundreds of questions."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.parsing import fold


class ColumnList(QWidget):
    """Lets the user tick columns; the search box narrows what "tick all" applies to."""

    changed = Signal()

    def __init__(
        self, columns: Iterable[str], checked: Iterable[str] = (), parent: QWidget | None = None,
        placeholder: str = "",
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._search = QLineEdit()
        self._search.setPlaceholderText(placeholder or tr("columns.search"))
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._narrow)
        row.addWidget(self._search, 1)
        for label, state in (("columns.all", True), ("columns.none", False)):
            button = QPushButton(tr(label))
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, s=state: self._tick_visible(s))
            row.addWidget(button)
        layout.addLayout(row)
        self._list = QListWidget()
        self._list.setMinimumHeight(110)
        ticked = set(checked)
        for name in columns:
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in ticked else Qt.CheckState.Unchecked)
            self._list.addItem(item)
        self._list.itemChanged.connect(lambda _: self.changed.emit())
        layout.addWidget(self._list)

    def _items(self) -> list[QListWidgetItem]:
        return [self._list.item(i) for i in range(self._list.count())]

    def checked(self) -> list[str]:
        return [i.text() for i in self._items() if i.checkState() == Qt.CheckState.Checked]

    def set_checked(self, names: Iterable[str]) -> None:
        self._set({item.text(): item.text() in set(names) for item in self._items()})

    def _tick_visible(self, state: bool) -> None:
        self._set({item.text(): state for item in self._items() if not item.isHidden()})

    def _set(self, states: dict[str, bool]) -> None:
        self._list.blockSignals(True)
        for item in self._items():
            if item.text() in states:
                item.setCheckState(
                    Qt.CheckState.Checked if states[item.text()] else Qt.CheckState.Unchecked
                )
        self._list.blockSignals(False)
        self._list.viewport().update()
        self.changed.emit()

    def _narrow(self, text: str) -> None:
        for item in self._items():
            item.setHidden(fold(text) not in fold(item.text()))
