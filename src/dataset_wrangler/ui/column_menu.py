"""The menu that opens on a column header: the everyday operations on one column."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
from PySide6.QtWidgets import QInputDialog, QMenu, QWidget

from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import (
    CastType,
    CleanText,
    DropColumns,
    DropMissing,
    FillMissing,
    RenameColumns,
    SortRows,
)
from dataset_wrangler.ui.session import Session

_TYPES = ["int", "float", "string", "bool", "date", "datetime", "categorical"]
_NUMBER_FILLS = ["mean", "median", "interpolate"]
_FILLS = ["mode", "ffill", "bfill"]


def quoted(column: str) -> str:
    """``column`` as it has to be written in a filter."""
    escaped = column.replace('"', '""')
    return f'"{escaped}"'


def build_column_menu(
    session: Session,
    column: str,
    apply: Callable[[Command], None],
    use_in_filter: Callable[[str], None],
    parent: QWidget,
) -> QMenu:
    """Build the menu for ``column``. ``apply`` receives the chosen command."""
    assert session.dataset is not None
    dtype = session.dataset.schema[column]
    profile = next(
        (c for c in session.profile.columns if c.name == column), None
    ) if session.profile else None
    menu = QMenu(parent)

    def add(target: QMenu, label: str, make: Callable[[], Command | None]) -> None:
        def run() -> None:
            command = make()
            if command is not None:
                apply(command)

        target.addAction(label).triggered.connect(run)

    add(menu, tr("column.rename"), lambda: _ask_rename(column, parent))
    add(menu, tr("column.delete"), lambda: DropColumns([column]))
    menu.addSeparator()

    types = menu.addMenu(tr("column.type"))
    for code in _TYPES:
        add(types, term(code), lambda c=code: CastType(column, c))
    if dtype == pl.String:
        add(menu, tr("column.trim"), lambda: CleanText(column, ["strip", "squeeze_ws"]))

    fill = menu.addMenu(tr("column.fill"))
    for code in (_NUMBER_FILLS if dtype.is_numeric() else []) + _FILLS:
        add(fill, term(code), lambda c=code: FillMissing(column, c))
    add(fill, tr("column.fill_constant"), lambda: _ask_constant(column, parent))
    fill.addSeparator()
    add(fill, tr("column.drop_blank"), lambda: DropMissing("rows", [column]))
    # Nothing to fill: say so instead of offering steps without effect.
    if profile is not None and profile.missing == 0:
        fill.setTitle(tr("column.fill_none"))
        fill.setEnabled(False)

    menu.addSeparator()
    add(menu, tr("column.sort_asc"), lambda: SortRows([column]))
    add(menu, tr("column.sort_desc"), lambda: SortRows([column], descending=True))
    menu.addAction(tr("column.filter")).triggered.connect(lambda: use_in_filter(quoted(column)))
    return menu


def _ask_rename(column: str, parent: QWidget) -> Command | None:
    name, accepted = QInputDialog.getText(
        parent, tr("column.rename"), tr("column.new_name"), text=column
    )
    name = name.strip()
    return RenameColumns({column: name}) if accepted and name and name != column else None


def _ask_constant(column: str, parent: QWidget) -> Command | None:
    value, accepted = QInputDialog.getText(
        parent, tr("column.fill_constant"), tr("column.fill_value", column=column)
    )
    return FillMissing(column, "constant", value) if accepted and value else None
