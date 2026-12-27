"""Import dialog: check how a text or Excel file is read before it is opened.

The settings start with what the file itself suggests (see :mod:`dataset_wrangler.core.io.sniff`),
so in the usual case the user looks at the preview and presses Enter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.io.excel import sheet_names
from dataset_wrangler.core.io.preview import preview_delimited, preview_excel
from dataset_wrangler.core.io.sniff import ENCODINGS, SEPARATORS, sniff_delimited
from dataset_wrangler.ui.models import PolarsTableModel

_TEXT = (".csv", ".tsv", ".txt")
_EXCEL = (".xlsx", ".xls", ".xlsm")


def needs_import_dialog(path: Path) -> bool:
    """True for formats that do not say themselves how they are to be read."""
    return path.suffix.lower() in _TEXT + _EXCEL


class ImportDialog(QDialog):
    """Choose separator, encoding, sheet, … while watching a preview. Raises if unreadable."""

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = path
        self._is_excel = path.suffix.lower() in _EXCEL
        self.setWindowTitle(tr("import.title", name=path.name))
        self.resize(820, 560)

        layout = QVBoxLayout(self)
        intro = QLabel(tr("import.intro"))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self._form = QFormLayout()
        layout.addLayout(self._form)
        if self._is_excel:
            self._build_excel()
        else:
            self._build_delimited()

        self._model = PolarsTableModel()
        self._table = QTableView()
        self._table.setModel(self._model)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        layout.addWidget(self._table, stretch=1)
        self._message = QLabel()
        self._message.setWordWrap(True)
        layout.addWidget(self._message)

        self._buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Open | QDialogButtonBox.StandardButton.Cancel
        )
        self._buttons.button(QDialogButtonBox.StandardButton.Open).setText(tr("import.open"))
        self._buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("unsaved.cancel"))
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        layout.addWidget(self._buttons)

        # Typing a number of rows fires once per digit; wait for a pause before reading again.
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._refresh)
        self._refresh()

    # -- controls -------------------------------------------------------------------------

    def _build_delimited(self) -> None:
        guess = sniff_delimited(self._path)
        self._separator = self._combo(
            "import.separator", [(s, tr(f"import.separator.{_NAMES[s]}")) for s in SEPARATORS],
            guess.separator,
        )
        self._encoding = self._combo("import.encoding", ENCODINGS, guess.encoding)
        self._decimal = self._combo(
            "import.decimal",
            [(False, tr("import.decimal.point")), (True, tr("import.decimal.comma"))],
            guess.decimal_comma,
        )
        self._build_rows(guess.skip_rows)
        self._ragged = QCheckBox(tr("import.ragged"))
        self._ragged.toggled.connect(self._changed)
        self._form.addRow("", self._ragged)

    def _build_excel(self) -> None:
        names = sheet_names(self._path)
        self._sheet = self._combo("import.sheet", [(n, n) for n in names], names[0])
        self._build_rows(0)

    def _build_rows(self, skip: int) -> None:
        self._skip = QSpinBox()
        self._skip.setRange(0, 10_000)
        self._skip.setValue(skip)
        self._skip.valueChanged.connect(self._changed)
        self._form.addRow(tr("import.skip"), self._skip)
        self._header = QCheckBox(tr("import.header"))
        self._header.setChecked(True)
        self._header.toggled.connect(self._changed)
        self._form.addRow("", self._header)

    def _combo(self, label: str, entries: list[tuple[Any, str]], current: Any) -> QComboBox:
        combo = QComboBox()
        for value, text in entries:
            combo.addItem(text, value)
        combo.setCurrentIndex(max(0, [value for value, _ in entries].index(current)))
        combo.currentIndexChanged.connect(self._changed)
        self._form.addRow(tr(label), combo)
        return combo

    def _changed(self) -> None:
        self._timer.start()

    # -- result ---------------------------------------------------------------------------

    def options(self) -> dict[str, object]:
        """The chosen settings, as options for the reader."""
        options: dict[str, object] = {
            "skip_rows": self._skip.value(), "has_header": self._header.isChecked()
        }
        if self._is_excel:
            return options | {"sheet_name": self._sheet.currentData()}
        return options | {
            "separator": self._separator.currentData(),
            "encoding": self._encoding.currentData(),
            "decimal_comma": self._decimal.currentData(),
            "truncate_ragged_lines": self._ragged.isChecked(),
        }

    def accept(self) -> None:
        self._timer.stop()
        super().accept()

    # -- preview --------------------------------------------------------------------------

    def _refresh(self) -> None:
        read = preview_excel if self._is_excel else preview_delimited
        try:
            frame = read(self._path, **self.options())
        except Exception as exc:  # noqa: BLE001 - shown in the dialog, which stays usable
            self._model.set_frame(pl.DataFrame())
            self._message.setText(explain(exc))
            return
        self._model.set_frame(frame)
        self._table.resizeColumnsToContents()
        self._message.setText(self._remark(frame))

    def _remark(self, frame: pl.DataFrame) -> str:
        """Point out signs that a setting is wrong."""
        text = " ".join(frame.columns) + " ".join(
            str(v) for column in frame.select(pl.col(pl.String)) for v in column.head(50)
        )
        if "\ufffd" in text:
            return tr("import.warn_encoding")
        if not self._is_excel and frame.width == 1 and frame.height:
            return tr("import.warn_separator")
        if any(name.startswith("__UNNAMED__") for name in frame.columns):
            return tr("import.warn_header")
        return ""


_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
