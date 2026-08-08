"""A read-only Qt table model backed by a *page* of a Polars DataFrame.

The full dataset stays lazy; the table view only ever holds one materialised page (default 500
rows). Scrolling/paging swaps the page. This keeps memory flat regardless of dataset size.
"""

from __future__ import annotations

import polars as pl
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt


class PolarsTableModel(QAbstractTableModel):
    """Exposes a single eager :class:`polars.DataFrame` page to a ``QTableView``."""

    def __init__(self, frame: pl.DataFrame | None = None, parent: object | None = None) -> None:
        super().__init__(parent)
        self._frame = frame if frame is not None else pl.DataFrame()
        self._columns = self._frame.columns
        # Cache column data as Python lists for fast per-cell access during painting.
        self._data = [self._frame.get_column(c).to_list() for c in self._columns]

    def set_frame(self, frame: pl.DataFrame) -> None:
        self.beginResetModel()
        self._frame = frame
        self._columns = frame.columns
        self._data = [frame.get_column(c).to_list() for c in self._columns]
        self.endResetModel()

    # -- Qt model interface ---------------------------------------------------------------

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else self._frame.height

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self._columns)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self._data[index.column()][index.row()]
            return "" if value is None else str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            value = self._data[index.column()][index.row()]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> object:
        if role != Qt.ItemDataRole.DisplayRole:
            return None
        if orientation == Qt.Orientation.Horizontal:
            if 0 <= section < len(self._columns):
                name = self._columns[section]
                dtype = self._frame.schema[name]
                return f"{name}\n{dtype}"
        else:
            return str(section)
        return None
