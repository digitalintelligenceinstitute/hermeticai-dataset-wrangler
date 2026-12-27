"""Choose a filter from lists: column, comparison in words, value."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import polars as pl
from PySide6.QtCore import QDate, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDateEdit,
    QFrame,
    QHBoxLayout,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.i18n import grouped, tr
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import FilterRows
from dataset_wrangler.core.transform.conditions import (
    WITH_LIST,
    WITHOUT_VALUE,
    comparisons,
    join_conditions,
    write_condition,
)
from dataset_wrangler.ui.dialogs.step_dialog import StepDialog
from dataset_wrangler.ui.widgets import ColumnList, keep_narrow

# Up to so many different values are offered for ticking. Numbers are mostly compared, unless they
# are codes or the answers of a scale.
_MOST_VALUES = 200
_MOST_NUMBERS = 12


def listed_values(dataset: Dataset, column: str) -> list[tuple[Any, int]]:
    """The distinct values of ``column`` and how often each occurs; empty if there are too many."""
    dtype = dataset.schema[column]
    if dtype == pl.Boolean or dtype.is_temporal() or dtype.is_nested():
        return []
    most = _MOST_NUMBERS if dtype.is_numeric() else _MOST_VALUES
    found = (
        dataset.frame.select(pl.col(column).drop_nulls().alias("value"))
        .group_by("value").agg(pl.len().alias("count")).head(most + 1).collect()
    )
    if found.height > most:
        return []
    ordered = (found.sort("value") if dtype.is_numeric()
               else found.sort("count", "value", descending=[True, False]))
    return list(ordered.iter_rows())


class _Row(QFrame):
    """One condition."""

    changed = Signal()
    removed = Signal(object)

    def __init__(self, dataset: Dataset, column: str) -> None:
        super().__init__()
        self._dataset = dataset
        self._values: dict[str, Any] = {}  # what the ticked texts stand for
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)
        top = QHBoxLayout()
        self.column = keep_narrow(QComboBox())
        self.column.addItems(dataset.columns)
        top.addWidget(self.column, 3)
        self.comparison = QComboBox()
        top.addWidget(self.comparison, 2)
        self.text = QLineEdit()
        self.text.setPlaceholderText(tr("filter.value"))
        self.day = QDateEdit()
        self.day.setCalendarPopup(True)
        self.day.setDisplayFormat("yyyy-MM-dd")
        self._value = QStackedWidget()
        for widget in (self.text, self.day):
            self._value.addWidget(widget)
        self._value.setMaximumHeight(self.text.sizeHint().height() + 4)
        top.addWidget(self._value, 2)
        self.remove = QPushButton("✕")
        self.remove.setObjectName("smallButton")
        self.remove.setAutoDefault(False)
        self.remove.setToolTip(tr("filter.remove"))
        self.remove.setAccessibleName(tr("filter.remove"))
        self.remove.clicked.connect(lambda: self.removed.emit(self))
        top.addWidget(self.remove)
        layout.addLayout(top)
        self._list_place = QVBoxLayout()
        layout.addLayout(self._list_place)
        self.list = ColumnList([])

        self.column.setCurrentText(column)
        self._column_chosen()
        self.column.currentTextChanged.connect(lambda _: self._column_chosen())
        self.comparison.currentIndexChanged.connect(lambda _: self._comparison_chosen())
        self.text.textChanged.connect(lambda _: self.changed.emit())
        self.day.dateChanged.connect(lambda _: self.changed.emit())

    @property
    def _dtype(self) -> pl.DataType:
        return self._dataset.schema[self.column.currentText()]

    def _column_chosen(self) -> None:
        column = self.column.currentText()
        values = listed_values(self._dataset, column)
        self._values = {f"{value}   ({grouped(count)})": value for value, count in values}
        self._list_place.removeWidget(self.list)
        self.list.deleteLater()
        self.list = ColumnList(self._values, placeholder=tr("filter.search_values"))
        self.list.changed.connect(self.changed)
        self._list_place.addWidget(self.list)
        self.comparison.blockSignals(True)
        self.comparison.clear()
        for code in comparisons(self._dtype, listed=bool(values)):
            self.comparison.addItem(tr(f"compare.{code}"), code)
        self.comparison.blockSignals(False)
        if self._dtype.is_temporal():
            first = self._dataset.frame.select(pl.col(column).min()).collect().item()
            if isinstance(first, date | datetime):
                self.day.setDate(QDate(first.year, first.month, first.day))
        self._comparison_chosen()

    def _comparison_chosen(self) -> None:
        code = self.comparison.currentData()
        self.list.setVisible(code in WITH_LIST)
        self._value.setCurrentWidget(self.day if self._dtype.is_temporal() else self.text)
        # Keep the place, so that the lists do not jump from side to side.
        policy = self._value.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self._value.setSizePolicy(policy)
        self._value.setVisible(code not in (*WITH_LIST, *WITHOUT_VALUE))
        self.changed.emit()

    def condition(self) -> str:
        """Raises ValueError if something is missing."""
        column, code = self.column.currentText(), self.comparison.currentData()
        values: list[Any] = []
        if code in WITH_LIST:
            values = [self._values[text] for text in self.list.checked()]
            if not values:
                raise ValueError(tr("filter.need_values", column=column))
        elif code not in WITHOUT_VALUE:
            values = [self._typed(column)]
        return write_condition(column, self._dtype, code, values)

    def _typed(self, column: str) -> Any:
        if self._dtype.is_temporal():
            return self.day.date().toPython()
        text = self.text.text().strip()
        if not text:
            raise ValueError(tr("filter.need_value", column=column))
        if not self._dtype.is_numeric():
            return text
        try:
            return float(text.replace(",", "."))
        except ValueError:
            raise ValueError(tr("filter.not_a_number", text=text)) from None


class FilterDialog(StepDialog):
    title_key = "filter.title"
    hint_key = "filter.intro"

    def __init__(self, dataset: Dataset, parent: QWidget | None = None, column: str = "") -> None:
        self._first = column or dataset.columns[0]
        super().__init__(dataset, parent)
        self.resize(680, 520)

    def build(self) -> None:
        self.rows: list[_Row] = []
        self.join = QComboBox()
        self.join.addItem(tr("filter.all"), True)
        self.join.addItem(tr("filter.any"), False)
        self.join.currentIndexChanged.connect(lambda _: self.refresh())
        self.body.insertWidget(1, self.join)
        content = QWidget()
        self._rows_layout = QVBoxLayout(content)
        self._rows_layout.setContentsMargins(0, 0, 4, 0)
        add = QPushButton(tr("filter.add"))
        add.setAutoDefault(False)
        add.clicked.connect(lambda: self.add_row(self.rows[-1].column.currentText()))
        self._rows_layout.addWidget(add, 0, Qt.AlignmentFlag.AlignLeft)
        self._rows_layout.addStretch(1)
        self._area = QScrollArea()
        self._area.setWidgetResizable(True)
        self._area.setFrameShape(QFrame.Shape.NoFrame)
        self._area.setWidget(content)
        self.body.insertWidget(2, self._area, stretch=1)
        self.body.removeItem(self.form)
        self._ok.setText(tr("filter.apply"))
        self.add_row(self._first)

    def add_row(self, column: str) -> _Row:
        row = _Row(self.dataset, column)
        row.changed.connect(self.refresh)
        row.removed.connect(self._remove_row)
        self._rows_layout.insertWidget(len(self.rows), row)
        self.rows.append(row)
        self._rows_changed()
        return row

    def _remove_row(self, row: _Row) -> None:
        self.rows.remove(row)
        self._rows_layout.removeWidget(row)
        row.deleteLater()
        self._rows_changed()

    def _rows_changed(self) -> None:
        several = len(self.rows) > 1
        self.join.setVisible(several)
        for row in self.rows:
            row.remove.setVisible(several)
        self.refresh()

    def condition(self) -> str:
        return join_conditions(
            [row.condition() for row in self.rows], all_of_them=self.join.currentData()
        )

    def problem(self) -> str:
        try:
            self.condition()
        except ValueError as exc:
            return str(exc)
        return ""

    def note(self) -> str:
        return tr("filter.written", condition=self.condition())

    def commands(self) -> list[Command]:
        return [FilterRows(self.condition())]
