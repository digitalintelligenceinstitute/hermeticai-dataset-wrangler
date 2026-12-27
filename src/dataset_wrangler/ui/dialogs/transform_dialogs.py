"""Forms for the steps that change the shape of the table."""

from __future__ import annotations

import polars as pl
from PySide6.QtWidgets import QCheckBox, QComboBox, QLineEdit

from dataset_wrangler.core.i18n import grouped, term, tr, type_term
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import SortRows
from dataset_wrangler.core.transform.reshape_commands import (
    GroupByAggregate,
    MergeColumns,
    Pivot,
    SplitColumn,
    Unpivot,
)
from dataset_wrangler.ui.dialogs.step_dialog import StepDialog
from dataset_wrangler.ui.widgets import ColumnList, code_combo

# Summaries that make sense for text as well as for numbers.
_ANY_FUNCS = ("count", "n_unique", "first", "last")
_NUMBER_FUNCS = ("mean", "sum", "median", "min", "max", "std")
_MAX_PIVOT_COLUMNS = 100
_DELIMITERS = (";", ",", "/", "|", "-", " ")


def _column_combo(names: list[str]) -> QComboBox:
    combo = QComboBox()
    combo.addItems(names)
    return combo


class SortDialog(StepDialog):
    title_key, hint_key = "menu.transform.sort", "steps.sort_hint"

    def build(self) -> None:
        self._by = ColumnList(self.schema)
        self._by.changed.connect(self.refresh)
        self.form.addRow(tr("steps.sort_by"), self._by)
        self._order = code_combo(["asc", "desc"])
        self.form.addRow(tr("steps.order"), self._order)

    def problem(self) -> str:
        return "" if self._by.checked() else tr("error.no_columns")

    def commands(self) -> list[Command]:
        return [SortRows(self._by.checked(), self._order.currentData() == "desc")]


class SplitDialog(StepDialog):
    title_key, hint_key = "menu.transform.split", "steps.split_hint"

    def build(self) -> None:
        self.resize(560, 300)
        self._column = _column_combo([c for c, t in self.schema.items() if t == pl.String])
        self._delimiter = QLineEdit()
        self._names = QLineEdit()
        self._parts = 0  # the most parts any value has
        self._drop = QCheckBox(tr("steps.drop_original"))
        self.form.addRow(tr("profile.column"), self._column)
        self.form.addRow(tr("steps.delimiter"), self._delimiter)
        self.form.addRow(tr("steps.new_names"), self._names)
        self.form.addRow("", self._drop)
        self._column.currentIndexChanged.connect(self._guess_delimiter)
        self._delimiter.textChanged.connect(self._suggest_names)
        self._names.textChanged.connect(self.refresh)
        self._drop.toggled.connect(self.refresh)
        self._guess_delimiter()

    def _values(self) -> pl.Series:
        column = self._column.currentText()
        if not column:
            return pl.Series([], dtype=pl.String)
        first = self.dataset.frame.select(pl.col(column).drop_nulls().head(1000))
        return first.collect().to_series()

    def _guess_delimiter(self) -> None:
        values = self._values()

        def count(text: str) -> int:
            return int(values.str.count_matches(text, literal=True).sum() or 0)

        found = next((d for d in _DELIMITERS
                      if values.len() and values.str.contains(d, literal=True).mean() > 0.5), ",")
        # "Ankara, Çankaya" is separated by ", "; splitting at "," would leave " Çankaya".
        if found != " " and count(found):
            spaced = (f" {found} ", f"{found} ")
            found = next((s for s in spaced if count(s) == count(found)), found)
        self._delimiter.setText(found)
        self._suggest_names()

    def _suggest_names(self) -> None:
        delimiter, column = self._delimiter.text(), self._column.currentText()
        self._parts = 0
        if delimiter and column:
            self._parts = 1 + int(self.dataset.frame.select(
                pl.col(column).str.count_matches(delimiter, literal=True).max()
            ).collect().item() or 0)
        self._names.setText(", ".join(f"{column}_{i}" for i in range(1, min(self._parts, 10) + 1)))
        self.refresh()

    def _new_names(self) -> list[str]:
        return [name.strip() for name in self._names.text().split(",") if name.strip()]

    def problem(self) -> str:
        column, names = self._column.currentText(), self._new_names()
        if not column:
            return tr("steps.need_text_column")
        if not self._delimiter.text():
            return tr("steps.need_delimiter")
        if len(set(names)) != len(names):
            return tr("steps.names_differ")
        replaced = [column] if self._drop.isChecked() else []
        return next(filter(None, (self.name_problem(n, replaced) for n in names or [""])), "")

    def note(self) -> str:
        names = self._new_names()
        return tr("steps.parts_left", parts=self._parts, n=len(names)) if (
            self._parts > len(names)) else ""

    def commands(self) -> list[Command]:
        column, names, drop = self._column.currentText(), self._new_names(), self._drop.isChecked()
        # A part that takes over the name of the original already replaces it.
        return [SplitColumn(column, self._delimiter.text(), names, drop and column not in names)]


class MergeDialog(StepDialog):
    title_key, hint_key = "menu.transform.merge", "steps.merge_hint"

    def build(self) -> None:
        self._columns = ColumnList(self.schema)
        self._separator = QLineEdit(" ")
        self._into = QLineEdit()
        self._drop = QCheckBox(tr("steps.drop_originals"))
        self.form.addRow(tr("steps.columns"), self._columns)
        self.form.addRow(tr("steps.between"), self._separator)
        self.form.addRow(tr("steps.new_name"), self._into)
        self.form.addRow("", self._drop)
        self._columns.changed.connect(self.refresh)
        self._into.textChanged.connect(self.refresh)
        self._drop.toggled.connect(self.refresh)

    def problem(self) -> str:
        columns = self._columns.checked()
        if len(columns) < 2:
            return tr("steps.need_two")
        return self.name_problem(self._into.text().strip(),
                                 columns if self._drop.isChecked() else [])

    def commands(self) -> list[Command]:
        return [MergeColumns(self._columns.checked(), self._into.text().strip(),
                             self._separator.text(), self._drop.isChecked())]


class GroupByDialog(StepDialog):
    title_key, hint_key = "menu.transform.group", "steps.group_hint"

    def build(self) -> None:
        self._by = ColumnList(self.schema)
        self._values = ColumnList(self.schema)
        self._names = {term(code): code for code in (*_NUMBER_FUNCS, *_ANY_FUNCS)}
        self._funcs = ColumnList(self._names, [term("mean")])
        self.form.addRow(tr("steps.group_by"), self._by)
        self.form.addRow(tr("steps.summarise"), self._values)
        self.form.addRow(tr("steps.functions"), self._funcs)
        for part in (self._by, self._values, self._funcs):
            part.changed.connect(self.refresh)

    def _aggregations(self) -> list[dict[str, str]]:
        codes = [self._names[text] for text in self._funcs.checked()]
        return [
            {"column": column, "func": code}
            for column in self._values.checked() for code in codes
            if self.schema[column].is_numeric() or code in _ANY_FUNCS
        ]

    def problem(self) -> str:
        by = self._by.checked()
        if not by or not self._values.checked():
            return tr("steps.need_group")
        if set(by) & set(self._values.checked()):
            return tr("steps.group_overlap")
        if not self._funcs.checked():
            return tr("steps.need_function")
        return "" if self._aggregations() else tr("steps.text_functions")

    def commands(self) -> list[Command]:
        return [GroupByAggregate(self._by.checked(), self._aggregations())]


class PivotDialog(StepDialog):
    title_key, hint_key = "menu.transform.pivot", "steps.pivot_hint"

    def build(self) -> None:
        names = list(self.schema)
        self._index = ColumnList(names, names[:1])
        self._on = _column_combo(names)
        self._values = _column_combo(names)
        self._aggregate = code_combo(["first", "mean", "sum", "median", "min", "max", "len"])
        self._on.setCurrentIndex(min(1, len(names) - 1))
        self._values.setCurrentIndex(min(2, len(names) - 1))
        self.form.addRow(tr("steps.pivot_index"), self._index)
        self.form.addRow(tr("steps.pivot_on"), self._on)
        self.form.addRow(tr("steps.pivot_values"), self._values)
        self.form.addRow(tr("steps.pivot_aggregate"), self._aggregate)
        self._index.changed.connect(self.refresh)
        for combo in (self._on, self._values, self._aggregate):
            combo.currentIndexChanged.connect(self.refresh)

    def problem(self) -> str:
        index = self._index.checked()
        on, values = self._on.currentText(), self._values.currentText()
        if not index:
            return tr("steps.need_index")
        if len({*index, on, values}) != len(index) + 2:
            return tr("steps.pivot_overlap")
        aggregate = self._aggregate.currentData()
        if aggregate not in ("first", "len") and not self.schema[values].is_numeric():
            return tr("error.not_numeric", column=values, dtype=type_term(self.schema[values]))
        new = self.dataset.frame.select(pl.col(on).n_unique()).collect().item()
        if new > _MAX_PIVOT_COLUMNS:
            return tr("steps.pivot_wide", column=on, n=grouped(new))
        return ""

    def commands(self) -> list[Command]:
        return [Pivot(self._index.checked(), self._on.currentText(), self._values.currentText(),
                      self._aggregate.currentData())]


class UnpivotDialog(StepDialog):
    title_key, hint_key = "menu.transform.unpivot", "steps.unpivot_hint"

    def build(self) -> None:
        names = list(self.schema)
        self._index = ColumnList(names, names[:1])
        self._on = ColumnList(names)
        self._variable = QLineEdit(tr("steps.variable"))
        self._value = QLineEdit(tr("steps.value"))
        self.form.addRow(tr("steps.unpivot_index"), self._index)
        self.form.addRow(tr("steps.unpivot_on"), self._on)
        self.form.addRow(tr("steps.unpivot_variable"), self._variable)
        self.form.addRow(tr("steps.unpivot_value"), self._value)
        for part in (self._index, self._on):
            part.changed.connect(self.refresh)
        for edit in (self._variable, self._value):
            edit.textChanged.connect(self.refresh)

    def problem(self) -> str:
        index, on = self._index.checked(), self._on.checked()
        if len(on) < 2:
            return tr("steps.need_two")
        if set(index) & set(on):
            return tr("steps.unpivot_overlap")
        variable, value = self._variable.text().strip(), self._value.text().strip()
        if not variable or not value:
            return tr("steps.need_name")
        if variable == value or {variable, value} & set(index):
            return tr("steps.names_differ")
        return ""

    def commands(self) -> list[Command]:
        return [Unpivot(self._index.checked(), self._on.checked(), self._variable.text().strip(),
                        self._value.text().strip())]
