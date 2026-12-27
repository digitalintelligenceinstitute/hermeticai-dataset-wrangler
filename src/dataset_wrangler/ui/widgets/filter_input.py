"""The box for a filter condition; it completes column names while they are typed."""

from __future__ import annotations

import re

from PySide6.QtCore import QStringListModel, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QCompleter, QLineEdit, QWidget

from dataset_wrangler.core.parsing import fold
from dataset_wrangler.core.transform.conditions import column_reference
from dataset_wrangler.ui.widgets.column_finder import matching_columns

# Words of a condition that would otherwise bring up every column containing them ("and": "brand").
_NOT_NAMES = {"and", "or", "not", "in", "is", "null", "like", "ilike", "between", "true", "false",
              "ve", "veya"}
_MOST_WORDS = 4  # of a column name that are looked at before the cursor


class FilterInput(QLineEdit):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._columns: list[str] = []
        self._start = 0  # where the name being typed begins
        self._names = QStringListModel(self)
        self._completer = QCompleter(self._names, self)
        self._completer.setCompletionMode(QCompleter.CompletionMode.UnfilteredPopupCompletion)
        self._completer.setWidget(self)  # not setCompleter(): that replaces the whole text
        self._completer.activated.connect(self._insert)
        self.textEdited.connect(lambda _: self._suggest())

    def set_columns(self, columns: list[str]) -> None:
        self._columns = columns

    def suggestions(self) -> list[str]:
        """The columns that fit what stands before the cursor."""
        before = self.text()[: self.cursorPosition()]
        in_name = _open_quote(before, '"')
        if in_name is not None:
            self._start = in_name
            return self._matching(before[in_name + 1:])
        if _open_quote(before, "'") is not None:
            return []  # inside a value
        starts = [m.start() for m in re.finditer(r"(?<!\w)\w", before)][-_MOST_WORDS:]
        for start in starts:
            typed = before[start:]
            if start == starts[-1]:  # the last word may stand anywhere in a name
                self._start = start
                known = fold(typed) in _NOT_NAMES or len(typed) < 2 or not typed[-1].isalnum()
                return [] if known else self._matching(typed)
            fits = [name for name in self._columns if fold(name).startswith(fold(typed))]
            if fits:
                self._start = start
                return self._matching(typed)
        return []

    def _matching(self, typed: str) -> list[str]:
        found = matching_columns(typed, self._columns, {})
        # A complete name needs no help, unless it still has to be put into quotes.
        return [] if found == [typed] and column_reference(typed) == typed else found

    def _suggest(self) -> None:
        names = self.suggestions()
        self._names.setStringList(names)
        if not names:
            self._completer.popup().hide()
            return
        place = self.cursorRect()
        place.setWidth(min(360, self.width()))
        self._completer.complete(place)

    def _insert(self, name: str) -> None:
        end = self.cursorPosition()
        rest = self.text()[end:].removeprefix('"') if self._start < end and (
            self.text()[self._start] == '"') else self.text()[end:]
        written = column_reference(name) + ("" if rest.startswith(" ") else " ")
        self.setText(self.text()[: self._start] + written + rest)
        self.setCursorPosition(self._start + len(written))

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override
        popup = self._completer.popup()
        chooses = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Tab)
        if popup.isVisible() and chooses and popup.currentIndex().isValid():
            event.ignore()  # for the list, not for the filter
            return
        if chooses:
            popup.hide()
        super().keyPressEvent(event)


def _open_quote(text: str, quote: str) -> int | None:
    """Where the last quotation mark of this kind stands if it has not been closed."""
    other = "'" if quote == '"' else '"'
    opened: str | None = None
    at = 0
    for position, char in enumerate(text):
        if opened is None and char in (quote, other):
            opened, at = char, position
        elif char == opened:
            opened = None
    return at if opened == quote else None
