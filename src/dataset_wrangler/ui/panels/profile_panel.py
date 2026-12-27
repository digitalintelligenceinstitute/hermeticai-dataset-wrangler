"""Profile panel: dataset overview + a scrollable per-column profile table."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import grouped, term, tr, type_term
from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile
from dataset_wrangler.ui import theme


def _human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


class ProfilePanel(QWidget):
    """Renders a :class:`DatasetProfile`. Read-only; updated whenever the dataset changes."""

    #: The user clicked the row of this column.
    column_chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)

        self._overview_box = QGroupBox(tr("profile.overview"))
        self._overview_label = QLabel(tr("assistant.no_dataset"))
        self._overview_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._overview_label.setWordWrap(True)
        box_layout = QVBoxLayout(self._overview_box)
        box_layout.addWidget(self._overview_label)
        layout.addWidget(self._overview_box)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels([
            tr("profile.column"), tr("profile.kind"), tr("profile.missing"), tr("profile.unique"),
            tr("profile.mean"), tr("profile.median"), tr("profile.flags"),
        ])
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().hide()
        self._table.setToolTip(tr("profile.go_hint"))
        for signal in (self._table.cellClicked, self._table.cellActivated):
            signal.connect(lambda row, _column: self.column_chosen.emit(
                self._table.item(row, 0).text()))
        layout.addWidget(self._table)

    def clear(self) -> None:
        self._overview_label.setText(tr("assistant.no_dataset"))
        self._table.setRowCount(0)

    def show_profile(self, profile: DatasetProfile) -> None:
        self._render_overview(profile)
        self._render_columns(profile.columns)

    # -- rendering ------------------------------------------------------------------------

    def _render_overview(self, profile: DatasetProfile) -> None:
        ov = profile.overview
        parts = [
            f"<b>{tr('profile.rows')}:</b> {grouped(ov.n_rows)}",
            f"<b>{tr('profile.columns')}:</b> {ov.n_columns}",
            f"<b>{tr('profile.memory')}:</b> {_human_bytes(ov.memory_bytes)}",
            f"<b>{tr('profile.duplicates')}:</b> {grouped(ov.duplicate_rows)}",
        ]
        if ov.candidate_primary_keys:
            parts.append(
                f"<b>{tr('profile.primary_keys')}:</b> {', '.join(ov.candidate_primary_keys)}"
            )
        if ov.constant_columns:
            parts.append(f"<b>{tr('profile.constant')}:</b> {', '.join(ov.constant_columns)}")
        if ov.empty_columns:
            parts.append(f"<b>{tr('profile.empty')}:</b> {', '.join(ov.empty_columns)}")
        self._overview_label.setText("&nbsp;&nbsp;•&nbsp;&nbsp;".join(parts))

    def _render_columns(self, columns: list[ColumnProfile]) -> None:
        self._table.setRowCount(len(columns))
        for row, col in enumerate(columns):
            self._set(row, 0, col.name)
            kind = col.semantic_type.value
            self._set(row, 1, term("is_constant" if kind == "constant" else kind))
            self._table.item(row, 1).setToolTip(
                tr("profile.stored_as", name=type_term(col.dtype), type=col.dtype))
            self._set(row, 2, f"{col.missing_pct:.1f}", numeric=True,
                      warn=col.missing_pct > 20)
            self._set(row, 3, grouped(col.unique), numeric=True)
            self._set(row, 4, "" if col.mean is None else f"{col.mean:.3g}", numeric=True)
            self._set(row, 5, "" if col.median is None else f"{col.median:.3g}", numeric=True)
            self._set(row, 6, ", ".join(self._flags(col)))

    @staticmethod
    def _flags(col: ColumnProfile) -> list[str]:
        flags = []
        if col.is_constant:
            flags.append("is_constant")
        if col.is_nearly_constant:
            flags.append("near-constant")
        if col.is_empty:
            flags.append("empty")
        if col.has_malformed_numbers:
            flags.append("malformed#")
        if col.has_malformed_dates:
            flags.append("malformed-date")
        if col.has_leading_trailing_ws:
            flags.append("whitespace")
        if col.has_invisible_chars:
            flags.append("invisible")
        if col.has_unexpected_unicode:
            flags.append("unicode")
        return [term(flag) for flag in flags]

    def _set(self, row: int, col: int, text: str, *, numeric: bool = False,
             warn: bool = False) -> None:
        item = QTableWidgetItem(text)
        if numeric:
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if warn:
            item.setForeground(QColor(theme.current().danger))
        self._table.setItem(row, col, item)
