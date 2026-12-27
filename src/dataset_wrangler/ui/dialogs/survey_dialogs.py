"""Forms for questionnaire data: missing codes, worded answers, reverse items, scales."""

from __future__ import annotations

from collections.abc import Collection

import polars as pl
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.i18n import grouped, tr
from dataset_wrangler.core.survey import (
    Reliability,
    reliability,
    suggest_answer_order,
    suggest_missing_codes,
)
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.survey_commands import (
    CodeAnswers,
    MarkMissing,
    ReverseCode,
    ScaleScore,
)
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.dialogs.step_dialog import StepDialog
from dataset_wrangler.ui.widgets import ColumnList, code_combo

# More different answers than this is free text, not a question with choices.
_MAX_ANSWERS = 40


def _parse_code(text: str) -> int | float | str:
    """``99`` → 99, ``1,5`` → 1.5, ``yok`` → "yok"."""
    text = text.strip()
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        return text
    if number != number or number in (float("inf"), float("-inf")):
        return text  # "nan" and "inf" are words here
    return int(number) if number.is_integer() else number


class MissingCodesDialog(StepDialog):
    title_key, hint_key = "menu.survey.missing", "survey.missing_hint"

    def build(self) -> None:
        usable = [c for c, t in self.schema.items() if t.is_numeric() or t == pl.String]
        self._columns = ColumnList(usable)
        self._codes = QLineEdit()
        self._codes.setPlaceholderText("99; -1; " + tr("survey.missing_example"))
        # Columns that share the same suspicious values are offered together.
        groups: dict[tuple, list[str]] = {}
        for column, codes in suggest_missing_codes(self.dataset, usable).items():
            groups.setdefault(tuple(codes), []).append(column)
        for codes, columns in sorted(groups.items(), key=lambda g: -len(g[1]))[:4]:
            shown = ", ".join(columns[:4]) + (" …" if len(columns) > 4 else "")
            text = "; ".join(map(str, codes))
            button = QPushButton(tr("survey.found", codes=text, columns=shown))
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, c=codes, n=columns: self._use(c, n))
            self.form.addRow(button)
        self.form.addRow(tr("survey.codes"), self._codes)
        self.form.addRow(tr("steps.columns"), self._columns)
        self._columns.changed.connect(self.refresh)
        self._codes.textChanged.connect(self.refresh)

    def _use(self, codes: tuple, columns: list[str]) -> None:
        self._codes.setText("; ".join(map(str, codes)))
        self._columns.set_checked(columns)

    def _values(self) -> list[int | float | str]:
        return [_parse_code(part) for part in self._codes.text().split(";") if part.strip()]

    def problem(self) -> str:
        if not self._values():
            return tr("error.no_codes")
        return "" if self._columns.checked() else tr("error.no_columns")

    def commands(self) -> list[Command]:
        return [MarkMissing(self._columns.checked(), self._values())]


class CodeAnswersDialog(StepDialog):
    title_key, hint_key = "menu.survey.code", "survey.code_hint"

    def build(self) -> None:
        self._columns = ColumnList([c for c, t in self.schema.items()
                                    if t == pl.String or t == pl.Categorical])
        self.form.addRow(tr("survey.questions"), self._columns)
        self._table = QTableWidget(0, 2)
        self._table.setHorizontalHeaderLabels([tr("survey.answer"), tr("survey.number")])
        self._table.verticalHeader().hide()
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.form.addRow(tr("survey.answers"), self._table)
        self._reverse = QPushButton(tr("survey.flip"))
        self._reverse.setAutoDefault(False)
        self._reverse.clicked.connect(self._flip)
        self.form.addRow("", self._reverse)
        self._keep = _KeepColumns(tr("survey.keep_words"), tr("survey.code_suffix"), self.refresh)
        self.form.addRow("", self._keep)
        self._too_many = False
        self._columns.changed.connect(self._load_answers)
        self._table.itemChanged.connect(lambda _: self.refresh())

    def _load_answers(self) -> None:
        columns = self._columns.checked()
        answers: list[str] = []
        if columns:
            answers = (
                self.dataset.frame.select(pl.col(columns).cast(pl.String))
                .unpivot(on=columns).select("value").drop_nulls().unique(maintain_order=True)
                .head(_MAX_ANSWERS + 1).collect().to_series().to_list()
            )
        self._too_many = len(answers) > _MAX_ANSWERS
        if self._too_many:
            answers = []
        ordered = suggest_answer_order(answers)
        self._fill(ordered or sorted(answers), numbered=ordered is not None)

    def _fill(self, answers: list[str], *, numbered: bool) -> None:
        self._table.blockSignals(True)
        self._table.setRowCount(len(answers))
        for row, answer in enumerate(answers):
            word = QTableWidgetItem(answer)
            word.setFlags(word.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._table.setItem(row, 0, word)
            # An unknown order is left to the user; alphabetical numbers would look plausible.
            self._table.setItem(row, 1, QTableWidgetItem(str(row + 1) if numbered else ""))
        self._table.blockSignals(False)
        self.refresh()

    def _flip(self) -> None:
        codes = [c for c in self._codes().values()]
        if not codes:
            return
        total = min(codes) + max(codes)
        self._table.blockSignals(True)
        for row in range(self._table.rowCount()):
            value = _parse_code(self._table.item(row, 1).text())
            if not isinstance(value, str):
                self._table.item(row, 1).setText(f"{total - value:g}")
        self._table.blockSignals(False)
        self.refresh()

    def _codes(self) -> dict[str, int | float]:
        codes = {}
        for row in range(self._table.rowCount()):
            value = _parse_code(self._table.item(row, 1).text())
            if not isinstance(value, str):
                codes[self._table.item(row, 0).text()] = value
        return codes

    def problem(self) -> str:
        if not self._columns.checked():
            return tr("error.no_columns")
        if self._too_many:
            return tr("survey.too_many", n=_MAX_ANSWERS)
        for row in range(self._table.rowCount()):
            text = self._table.item(row, 1).text().strip()
            if text and isinstance(_parse_code(text), str):
                return tr("survey.not_a_number", text=text)
        if not self._codes():
            return tr("survey.need_numbers")
        return self._keep.problem(self._columns.checked(), self.schema)

    def note(self) -> str:
        left = self._table.rowCount() - len(self._codes())
        return tr("survey.unnumbered", n=left) if left else ""

    def commands(self) -> list[Command]:
        return [CodeAnswers(self._columns.checked(), self._codes(), self._keep.suffix())]


class _KeepColumns(QWidget):
    """Whether the originals stay, and if so what the names of the new columns end in."""

    def __init__(self, question: str, suffix: str, on_change) -> None:  # noqa: ANN001
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.keep = QCheckBox(question)
        self.keep.setChecked(True)
        layout.addWidget(self.keep)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("survey.ending")))
        self.ending = QLineEdit(suffix)
        row.addWidget(self.ending, 1)
        layout.addLayout(row)
        self.keep.toggled.connect(self.ending.setEnabled)
        self.keep.toggled.connect(on_change)
        self.ending.textChanged.connect(on_change)

    def suffix(self) -> str:
        return self.ending.text().strip() if self.keep.isChecked() else ""

    def problem(self, columns: list[str], taken: Collection[str]) -> str:
        if not self.keep.isChecked():
            return ""
        if not self.suffix():
            return tr("survey.need_ending")
        clash = next((c + self.suffix() for c in columns if c + self.suffix() in taken), None)
        return tr("error.duplicate_column", column=clash) if clash else ""


class _ScaleEnds(QWidget):
    """Two spin boxes for the ends of an answer scale."""

    def __init__(self, on_change) -> None:  # noqa: ANN001
        super().__init__()
        self._chosen = False  # the user's own ends are not overwritten
        self.stray = ""  # columns holding what looks like missing-value codes
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.low, self.high = QDoubleSpinBox(), QDoubleSpinBox()
        for spin, value in ((self.low, 1), (self.high, 5)):
            spin.setDecimals(0)
            spin.setRange(-1000, 1000)
            spin.setValue(value)
            spin.valueChanged.connect(self._choose)
            spin.valueChanged.connect(on_change)
        row.addWidget(self.low)
        row.addWidget(QLabel("–"))
        row.addWidget(self.high)
        row.addStretch(1)

    def _choose(self) -> None:
        self._chosen = True

    def propose(self, dataset, columns: list[str]) -> None:  # noqa: ANN001
        """Start from the answers that occur, leaving out codes such as 99 for "no answer"."""
        codes = suggest_missing_codes(dataset, columns) if columns else {}
        self.stray = ", ".join(
            f"{column} ({'; '.join(map(str, found))})" for column, found in codes.items())
        if not columns or self._chosen:
            return
        answers = []
        for column in columns:
            answer = pl.col(column).cast(pl.Float64)
            for code in codes.get(column, []):
                answer = pl.when(answer != code).then(answer)
            answers.append(answer.alias(column))
        lows = dataset.frame.select(a.min() for a in answers).collect().row(0)
        highs = dataset.frame.select(a.max() for a in answers).collect().row(0)
        lows, highs = ([v for v in ends if v is not None] for ends in (lows, highs))
        if lows and highs:
            for spin, value in ((self.low, min(1, min(lows))), (self.high, max(highs))):
                spin.blockSignals(True)
                spin.setValue(value)
                spin.blockSignals(False)


def _stray_note(ends: _ScaleEnds) -> str:
    return tr("survey.stray", columns=ends.stray) if ends.stray else ""


class ReverseDialog(StepDialog):
    title_key, hint_key = "menu.survey.reverse", "survey.reverse_hint"

    def build(self) -> None:
        self._columns = ColumnList([c for c, t in self.schema.items() if t.is_numeric()])
        self._ends = _ScaleEnds(self.refresh)
        self._keep = _KeepColumns(
            tr("survey.keep_original"), tr("survey.reverse_suffix"), self.refresh)
        self.form.addRow(tr("survey.items"), self._columns)
        self.form.addRow(tr("survey.scale_ends"), self._ends)
        self.form.addRow("", self._keep)
        self._columns.changed.connect(self._columns_changed)

    def _columns_changed(self) -> None:
        self._ends.propose(self.dataset, self._columns.checked())
        self.refresh()

    def problem(self) -> str:
        if not self._columns.checked():
            return tr("error.no_columns")
        if self._ends.low.value() >= self._ends.high.value():
            return tr("error.scale_ends")
        return self._keep.problem(self._columns.checked(), self.schema)

    def note(self) -> str:
        return _stray_note(self._ends)

    def commands(self) -> list[Command]:
        return [ReverseCode(self._columns.checked(), self._ends.low.value(),
                            self._ends.high.value(), self._keep.suffix())]


class ScaleDialog(StepDialog):
    """Reliability of a set of items, reversing the ones that need it, and the score per person."""

    title_key, hint_key = "menu.survey.scale", "survey.scale_hint"

    def build(self) -> None:
        self.resize(680, 640)
        self._reversed: set[str] = set()
        self._result: Reliability | None = None
        self._error = ""
        self._columns = ColumnList([c for c, t in self.schema.items() if t.is_numeric()])
        self.form.addRow(tr("survey.items"), self._columns)
        self._ends = _ScaleEnds(self._recompute)
        self.form.addRow(tr("survey.scale_ends"), self._ends)
        self._alpha = QLabel()
        self._alpha.setWordWrap(True)
        self.form.addRow(tr("survey.alpha"), self._alpha)
        self._table = QTableWidget(0, 5)
        self._table.setHorizontalHeaderLabels([
            tr("survey.reverse_short"), tr("survey.item"), tr("profile.mean"),
            tr("survey.rest"), tr("survey.alpha_without"),
        ])
        self._table.verticalHeader().hide()
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.itemChanged.connect(self._reverse_ticked)
        self.form.addRow(self._table)
        self._into = QLineEdit(tr("survey.score_name"))
        self._method = code_combo(["mean", "sum"])
        self._min_valid = QSpinBox()
        self._min_valid.setRange(1, 1)
        self.form.addRow(tr("steps.new_name"), self._into)
        self.form.addRow(tr("survey.method"), self._method)
        self.form.addRow(tr("survey.min_valid"), self._min_valid)
        self._columns.changed.connect(self._items_changed)
        self._into.textChanged.connect(self.refresh)

    def _items_changed(self) -> None:
        columns = self._columns.checked()
        self._reversed &= set(columns)
        self._ends.propose(self.dataset, columns)
        had_all = self._min_valid.value() == self._min_valid.maximum()
        self._min_valid.setMaximum(max(1, len(columns)))
        if had_all:
            self._min_valid.setValue(len(columns))
        self._recompute()

    def _reverse_command(self) -> ReverseCode | None:
        columns = [c for c in self._columns.checked() if c in self._reversed]
        if not columns:
            return None
        return ReverseCode(columns, self._ends.low.value(), self._ends.high.value(),
                           tr("survey.reverse_suffix"))

    def _score_columns(self) -> list[str]:
        suffix = tr("survey.reverse_suffix")
        return [c + suffix if c in self._reversed else c for c in self._columns.checked()]

    def _recompute(self) -> None:
        self._result, self._error = None, ""
        columns = self._columns.checked()
        if len(columns) >= 2:
            try:
                reverse = self._reverse_command()
                dataset = reverse.apply(self.dataset) if reverse else self.dataset
                self._result = reliability(dataset, self._score_columns())
            except Exception as exc:  # noqa: BLE001 - e.g. 99 on a 1–5 scale; shown in the form
                self._error = explain(exc)
        self._show_result(columns)
        self.refresh()

    def _show_result(self, columns: list[str]) -> None:
        result = self._result
        self._table.blockSignals(True)
        self._table.setRowCount(len(columns))
        for row, column in enumerate(columns):
            tick = QTableWidgetItem()
            tick.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            tick.setCheckState(
                Qt.CheckState.Checked if column in self._reversed else Qt.CheckState.Unchecked)
            tick.setData(Qt.ItemDataRole.UserRole, column)
            self._table.setItem(row, 0, tick)
            stats = result.items[row] if result is not None else None
            values = (stats.mean, stats.rest_correlation, stats.alpha_without) if stats else (
                None, None, None)
            self._table.setItem(row, 1, QTableWidgetItem(column))
            for i, value in enumerate(values, start=2):
                cell = QTableWidgetItem("—" if value is None else f"{value:.2f}")
                if i == 3 and value is not None and value < 0:
                    cell.setForeground(QColor(theme.current().danger))
                self._table.setItem(row, i, cell)
        self._table.blockSignals(False)
        if result is None or result.alpha is None:
            self._alpha.setText("—")
            return
        if self._ends.stray:  # a verdict on a distorted value would mislead
            self._alpha.setText(f"<b>{result.alpha:.3f}</b> — {tr('survey.distorted')}")
            return
        text = f"<b>{result.alpha:.3f}</b> — " + tr(_verdict(result.alpha)) + " " + tr(
            "survey.used", n=grouped(result.n_used), total=grouped(result.n_total))
        negative = [columns[i] for i, item in enumerate(result.items)
                    if (item.rest_correlation or 0) < 0]
        if negative:
            text += "<br>" + tr("survey.maybe_reverse", items=", ".join(negative))
        self._alpha.setText(text)

    def _reverse_ticked(self, item: QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        column = item.data(Qt.ItemDataRole.UserRole)
        if item.checkState() == Qt.CheckState.Checked:
            self._reversed.add(column)
        else:
            self._reversed.discard(column)
        self._recompute()

    def problem(self) -> str:
        if len(self._columns.checked()) < 2:
            return tr("error.scale_items")
        return self._error or self.name_problem(self._into.text().strip())

    def note(self) -> str:
        return _stray_note(self._ends)

    def commands(self) -> list[Command]:
        reverse = self._reverse_command()
        score = ScaleScore(self._score_columns(), self._into.text().strip(),
                           self._method.currentData(), self._min_valid.value())
        return [reverse, score] if reverse else [score]


def _verdict(alpha: float) -> str:
    """The usual rule of thumb (George & Mallery), as a translation key."""
    for limit, key in ((0.9, "excellent"), (0.8, "good"), (0.7, "acceptable"),
                       (0.6, "questionable"), (0.5, "poor")):
        if alpha >= limit:
            return f"survey.alpha.{key}"
    return "survey.alpha.unacceptable"
