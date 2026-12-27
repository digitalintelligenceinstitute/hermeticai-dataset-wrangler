"""Change the settings of a step that has already been applied."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.conditions import readable_condition
from dataset_wrangler.core.transform.fields import Field, fields_of, with_values
from dataset_wrangler.ui.dialogs.filter_dialog import FilterDialog
from dataset_wrangler.ui.dialogs.step_dialog import StepDialog
from dataset_wrangler.ui.dialogs.survey_dialogs import parse_code
from dataset_wrangler.ui.widgets import ColumnList, FilterInput, code_combo, keep_narrow


class EditStepDialog(StepDialog):
    """A form made from the settings of the step; ``dataset`` is the table the step works on."""

    title_key = "revise.title"
    hint_key = "revise.hint"

    def __init__(self, dataset: Dataset, command: Command, parent: QWidget | None = None) -> None:
        self._command = command
        self._readers: dict[str, Callable[[], Any]] = {}
        #: Setting -> the widget it is changed with.
        self.editors: dict[str, QWidget] = {}
        super().__init__(dataset, parent)
        self.resize(620, min(560, self._content.sizeHint().height() + 130))

    def build(self) -> None:
        self._content = content = QWidget()
        form = QFormLayout(content)
        form.setContentsMargins(0, 0, 8, 0)
        values = self._command.params()
        for field in fields_of(self._command):
            editor = getattr(self, f"_{field.kind}_editor")(field, values[field.name])
            self.editors[field.name] = editor
            form.addRow(self._label(field), editor)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(content)
        self.body.insertWidget(1, area, stretch=1)
        self.body.removeItem(self.form)

    def _label(self, field: Field) -> str:
        return "" if field.kind == "flag" else tr(f"param.{field.name}")

    # -- one editor for each kind of setting ----------------------------------------------

    def _column_editor(self, field: Field, value: str) -> QWidget:
        combo = keep_narrow(QComboBox())
        combo.addItems(self.dataset.columns)
        combo.setCurrentIndex(combo.findText(value))
        combo.currentIndexChanged.connect(lambda _: self.refresh())
        self._readers[field.name] = combo.currentText
        return combo

    def _columns_editor(self, field: Field, value: list[str] | None) -> QWidget:
        # The order matters, e.g. for sorting: the ones in use come first, as they are.
        chosen = [name for name in value or [] if name in self.schema]
        others = [name for name in self.dataset.columns if name not in chosen]
        editor = ColumnList([*chosen, *others], chosen)
        editor.changed.connect(self.refresh)
        self._readers[field.name] = lambda: editor.checked() or self._empty(field, None)
        return editor

    def _choice_editor(self, field: Field, value: str | None) -> QWidget:
        combo = code_combo(field.choices)
        if combo.findData(value) < 0:  # e.g. another name for the same thing in an old file
            combo.insertItem(0, term(str(value)) if value is not None else "", value)
        combo.setCurrentIndex(combo.findData(value))
        combo.currentIndexChanged.connect(lambda _: self.refresh())
        self._readers[field.name] = combo.currentData
        return combo

    def _choices_editor(self, field: Field, value: list[str]) -> QWidget:
        words = {term(code): code for code in field.choices}
        editor = ColumnList(words, [term(code) for code in value], placeholder=tr("revise.search"))
        editor.changed.connect(self.refresh)
        self._readers[field.name] = lambda: (
            [words[text] for text in editor.checked()] or self._empty(field, []))
        return editor

    def _condition_editor(self, field: Field, value: str) -> QWidget:
        editor = QWidget()
        row = QHBoxLayout(editor)
        row.setContentsMargins(0, 0, 0, 0)
        box = FilterInput()
        box.set_columns(self.dataset.columns)
        box.setText(value)
        box.setCursorPosition(0)
        box.textChanged.connect(lambda _: self.refresh())
        choose = QPushButton(tr("filter.build"))
        choose.setAutoDefault(False)

        def ask() -> None:
            dialog = FilterDialog(self.dataset, self)
            if dialog.exec() == FilterDialog.DialogCode.Accepted:
                box.setText(dialog.condition())

        choose.clicked.connect(ask)
        row.addWidget(box, 1)
        row.addWidget(choose)
        self._readers[field.name] = lambda: readable_condition(box.text(), self.schema)
        return editor

    def _flag_editor(self, field: Field, value: bool | None) -> QWidget:
        box = QCheckBox(tr(f"param.{field.name}"))
        box.setChecked(bool(value))
        box.toggled.connect(lambda _: self.refresh())
        # None means "decided by the data"; it stays that way unless somebody ticks the box.
        self._readers[field.name] = lambda: box.isChecked() or (None if value is None else False)
        return box

    def _line(self, field: Field, value: Any, read: Callable[[str], Any]) -> QWidget:
        editor = QLineEdit("" if value is None else str(value))
        editor.textChanged.connect(lambda _: self.refresh())
        self._readers[field.name] = lambda: read(editor.text())
        return editor

    def _text_editor(self, field: Field, value: Any) -> QWidget:
        def read(text: str) -> Any:
            if text == "":
                return self._empty(field, "" if isinstance(value, str) else None)
            # A number stays a number, e.g. the one that blanks are filled with.
            return parse_code(text) if isinstance(value, int | float) else text

        return self._line(field, value, read)

    def _number_editor(self, field: Field, value: float) -> QWidget:
        return self._line(field, value, lambda text: self._number(field, text))

    def _integer_editor(self, field: Field, value: int | None) -> QWidget:
        def read(text: str) -> int | None:
            if not text.strip():
                return self._empty(field, None)
            number = self._number(field, text)
            if number != int(number) or number < 1:
                raise ValueError(tr("revise.not_whole", text=text.strip()))
            return int(number)

        return self._line(field, value, read)

    def _lines(self, field: Field, value: list[Any] | None, read: Callable[[str], Any]) -> QWidget:
        editor = QPlainTextEdit("\n".join(str(item) for item in value or []))
        editor.setPlaceholderText(tr("revise.one_per_line"))
        editor.setMaximumHeight(110)
        editor.textChanged.connect(self.refresh)
        self._readers[field.name] = lambda: (
            [read(line) for line in editor.toPlainText().splitlines() if line.strip()]
            or self._empty(field, None))
        return editor

    def _lines_editor(self, field: Field, value: list[Any] | None) -> QWidget:
        codes = any(not isinstance(item, str) for item in value or [])
        return self._lines(field, value, parse_code if codes else str)

    def _numbers_editor(self, field: Field, value: list[float] | None) -> QWidget:
        return self._lines(field, value, lambda text: self._number(field, text))

    def _mapping_editor(self, field: Field, value: dict[str, Any], read: Any = None) -> QWidget:
        table = QTableWidget(len(value), 2)
        table.setHorizontalHeaderLabels([tr("revise.old"), tr("revise.new")])
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().hide()
        table.setMinimumHeight(min(320, 60 + 32 * len(value)))
        for row, (old, new) in enumerate(value.items()):
            fixed = QTableWidgetItem(str(old))
            fixed.setFlags(Qt.ItemFlag.ItemIsEnabled)
            fixed.setData(Qt.ItemDataRole.UserRole, old)
            table.setItem(row, 0, fixed)
            table.setItem(row, 1, QTableWidgetItem("" if new is None else str(new)))
        table.itemChanged.connect(lambda _: self.refresh())

        def collect() -> dict[Any, Any]:
            result = {}
            for row in range(table.rowCount()):
                old, text = table.item(row, 0).data(Qt.ItemDataRole.UserRole), table.item(row, 1).text()
                if text:
                    result[old] = read(text) if read else text
                elif value[old] == "" or self._command.type_name != "remap_values":
                    result[old] = value[old] if value[old] == "" else self._empty(field, None)
                else:
                    result[old] = None  # becomes blank
            return result

        self._readers[field.name] = collect
        return table

    def _number_mapping_editor(self, field: Field, value: dict[str, Any]) -> QWidget:
        return self._mapping_editor(field, value, lambda text: _whole(self._number(field, text)))

    # -- reading the form -----------------------------------------------------------------

    @staticmethod
    def _empty(field: Field, value: Any) -> Any:
        if field.optional:
            return value
        raise ValueError(tr("revise.missing", name=tr(f"param.{field.name}")))

    def _number(self, field: Field, text: str) -> float:
        if not text.strip():
            self._empty(field, None)
        number = parse_code(text)
        if isinstance(number, str):
            raise ValueError(tr("filter.not_a_number", text=text.strip()))
        return number

    def command(self) -> Command:
        """Raises ValueError if something is missing or wrong."""
        return with_values(self._command, {name: read() for name, read in self._readers.items()})

    def problem(self) -> str:
        try:
            changed = self.command()
        except ValueError as exc:
            return str(exc).split("\n")[0]
        return tr("revise.same") if changed.params() == self._command.params() else ""

    def note(self) -> str:
        return tr("revise.becomes", step=self.command().describe())

    def commands(self) -> list[Command]:
        return [self.command()]


def _whole(number: float) -> int | float:
    return int(number) if float(number).is_integer() else number
