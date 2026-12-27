"""Shows what one or more steps would do to the data, before they are applied."""

from __future__ import annotations

from html import escape

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import grouped, tr, type_term
from dataset_wrangler.core.transform.change import ChangeSummary, ColumnChange
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.session import Prepared


def effects(change: ChangeSummary, *, done: bool = False) -> list[str]:
    """The consequences of a step, one short sentence each, losses first.

    They are what will happen or, with ``done``, what has happened.
    """
    area = "done" if done else "change"
    if change.is_empty:
        return [tr(f"{area}.nothing")]
    lines = []
    if change.rebuilt:
        return [tr(f"{area}.rebuilt", before=grouped(change.rows_before),
                   after=grouped(change.rows_after), added=len(change.added),
                   removed=len(change.removed))]
    if change.rows_removed:
        lines.append(tr(f"{area}.rows_removed", n=grouped(change.rows_removed),
                        left=grouped(change.rows_after)))
    if change.removed:
        lines.append(tr(f"{area}.removed", n=len(change.removed), names=_names(change.removed)))
    if change.blanked:
        lines.append(tr(f"{area}.blanked", n=grouped(change.blanked)))
    if change.renamed:
        pairs = [f"{a} → {b}" for a, b in change.renamed.items()]
        lines.append(tr(f"{area}.renamed", names=_names(pairs)))
    if change.added:
        lines.append(tr(f"{area}.added", n=len(change.added), names=_names(change.added)))
    if change.reordered:
        lines.append(tr(f"{area}.reordered"))
    filled = sum(c.filled for c in change.columns)
    if filled:
        lines.append(tr(f"{area}.filled", n=grouped(filled)))
    edited = sum((c.changed or 0) - c.blanked - c.filled for c in change.columns if c.changed)
    if edited:
        lines.append(tr(f"{area}.edited", n=grouped(edited)))
    for column in change.columns:
        if column.type_changed:
            old, new = type_term(column.old_type), type_term(column.new_type)
            if old == new:  # e.g. Int32 and Int64
                old, new = str(column.old_type), str(column.new_type)
            lines.append(tr(f"{area}.type", column=column.name, old=old, new=new))
    return lines


def _names(names: list[str]) -> str:
    return ", ".join(names[:5]) + (" …" if len(names) > 5 else "")


class ChangeDialog(QDialog):
    """Ask whether to apply prepared steps. Works for one step and for a whole pipeline."""

    def __init__(
        self, steps: list[Prepared], *, offer_fewer: bool = False, intro: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("change.title"))
        self.resize(640, 420 if len(steps) > 1 or steps[0].change.columns else 200)
        layout = QVBoxLayout(self)
        if intro:
            layout.addWidget(_wrapped(intro))
        if len(steps) == 1:
            self._show_step(layout, steps[0])
        else:
            self._show_pipeline(layout, steps)

        self._fewer = QCheckBox(tr("change.ask_less"))
        self._fewer.setVisible(offer_fewer)
        layout.addWidget(self._fewer)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        apply_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        apply_button.setText(tr("assistant.apply"))
        apply_button.setProperty("primary", True)
        apply_button.setDefault(True)
        buttons.accepted.connect(self.accept)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("unsaved.cancel"))
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @property
    def ask_less(self) -> bool:
        return self._fewer.isChecked()

    # -- contents -------------------------------------------------------------------------

    def _show_step(self, layout: QVBoxLayout, step: Prepared) -> None:
        layout.addWidget(_wrapped(f"<b>{escape(step.command.describe())}</b>"))
        color = f" style='color:{theme.current().warning}'" if step.change.loses_data else ""
        items = "".join(f"<li>{escape(line)}</li>" for line in effects(step.change))
        layout.addWidget(_wrapped(f"<ul{color}>{items}</ul>"))
        if not step.change.columns:
            layout.addStretch(1)
            return
        table = _table(["change.column", "change.changed", "change.blank", "change.examples"])
        table.setRowCount(len(step.change.columns))
        for row, column in enumerate(step.change.columns):
            changed = tr("change.all") if column.changed is None else grouped(column.changed)
            for i, text in enumerate(
                (column.name, changed, grouped(column.blanked), _examples(column))
            ):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                table.setItem(row, i, item)
        layout.addWidget(table, stretch=1)

    def _show_pipeline(self, layout: QVBoxLayout, steps: list[Prepared]) -> None:
        first, last = steps[0].change, steps[-1].change
        layout.addWidget(_wrapped(tr(
            "change.pipeline", n=len(steps), before=grouped(first.rows_before),
            after=grouped(last.rows_after),
        )))
        table = _table(["change.step", "change.effect"])
        table.setRowCount(len(steps))
        for row, step in enumerate(steps):
            for i, text in enumerate((step.command.describe(), " · ".join(effects(step.change)))):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if i and step.change.loses_data:
                    item.setForeground(QColor(theme.current().warning))
                table.setItem(row, i, item)
        layout.addWidget(table, stretch=1)


def _examples(column: ColumnChange) -> str:
    def show(value: str | None) -> str:
        return tr("change.blank_value") if value is None else value

    return "   |   ".join(f"{show(a)} → {show(b)}" for a, b in column.examples)


def _wrapped(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    return label


def _table(headers: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels([tr(h) for h in headers])
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().hide()
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    return table
