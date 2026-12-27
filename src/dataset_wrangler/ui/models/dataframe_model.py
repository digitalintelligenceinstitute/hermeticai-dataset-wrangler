"""A read-only Qt table model over a whole :class:`Dataset`, loaded one page at a time.

The view sees every row, so the scroll bar covers the complete table, but only the pages that have
been looked at recently are in memory. A page that is not there yet is read on a worker thread; its
cells show a placeholder until it arrives. Memory stays flat regardless of dataset size.
"""

from __future__ import annotations

from collections import OrderedDict
from html import escape

import polars as pl
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.i18n import grouped, tr, type_term
from dataset_wrangler.ui.workers import CallableWorker, run_worker

# How many pages are kept; the least recently used one is dropped first.
_MAX_PAGES = 40
_PLACEHOLDER = "…"


class PolarsTableModel(QAbstractTableModel):
    """Exposes a :class:`polars.DataFrame` or a (lazy) :class:`Dataset` to a ``QTableView``."""

    def __init__(self, frame: pl.DataFrame | None = None, parent: object | None = None) -> None:
        super().__init__(parent)
        self._source: Dataset | None = None
        self._schema: dict[str, pl.DataType] = {}
        self._columns: list[str] = []
        self._labels: dict[str, str] = {}  # the wording of a question, from SPSS or Stata
        self._rows = 0
        self._page_size = 500
        # page number -> column data as Python lists, for fast per-cell access during painting.
        self._pages: OrderedDict[int, list[list[object]]] = OrderedDict()
        self._wanted: int | None = None   # the page asked for last that is not loaded yet
        self._loading = False
        self.set_frame(frame if frame is not None else pl.DataFrame())

    def set_frame(self, frame: pl.DataFrame) -> None:
        """Show an eager frame that is already complete."""
        self._reset(None, dict(frame.schema), frame.height, max(1, frame.height), frame)

    def set_dataset(self, dataset: Dataset, rows: int, page_size: int = 500) -> None:
        """Show ``dataset``, which has ``rows`` rows."""
        self._reset(dataset, dataset.schema, rows, page_size, dataset.head(page_size))

    def _reset(
        self, source: Dataset | None, schema: dict[str, pl.DataType], rows: int, page_size: int,
        first: pl.DataFrame,
    ) -> None:
        self.beginResetModel()
        self._labels = source.variable_labels if source is not None else {}
        self._source, self._schema, self._columns = source, schema, list(schema)
        self._rows, self._page_size = rows, page_size
        self._pages.clear()
        self._pages[0] = _as_lists(first)
        self._wanted = None
        self.endResetModel()

    # -- paging ---------------------------------------------------------------------------

    def _cell(self, index: QModelIndex) -> object:
        number, offset = divmod(index.row(), self._page_size)
        page = self._pages.get(number)
        if page is None:
            self._request(number)
            return _PLACEHOLDER
        self._pages.move_to_end(number)
        values = page[index.column()]
        return values[offset] if offset < len(values) else None

    def _request(self, number: int) -> None:
        # Only the latest wish counts: while the user drags the scroll bar, the pages flying past
        # are not worth reading.
        self._wanted = number
        if not self._loading:
            self._load_wanted()

    def _load_wanted(self) -> None:
        number, source = self._wanted, self._source
        if number is None or source is None:
            return
        self._wanted, self._loading = None, True
        offset, size = number * self._page_size, self._page_size

        def loaded(frame: pl.DataFrame) -> None:
            self._loading = False
            if source is self._source:
                self._pages[number] = _as_lists(frame)
                while len(self._pages) > _MAX_PAGES:
                    self._pages.popitem(last=False)
                last = min(offset + size, self._rows) - 1
                self.dataChanged.emit(
                    self.index(offset, 0), self.index(last, len(self._columns) - 1)
                )
            self._load_wanted()

        def failed(_error: str) -> None:
            self._loading = False
            self._load_wanted()

        worker = CallableWorker(lambda: source.slice(offset, size))
        worker.signals.finished.connect(loaded)
        worker.signals.failed.connect(failed)
        run_worker(worker)

    # -- Qt model interface ---------------------------------------------------------------

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else self._rows

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802, B008
        return 0 if parent.isValid() else len(self._columns)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> object:
        if not index.isValid():
            return None
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            value = self._cell(index)
            return "" if value is None else str(value)
        if role == Qt.ItemDataRole.TextAlignmentRole:
            if self._schema[self._columns[index.column()]].is_numeric():
                return int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return None

    def headerData(  # noqa: N802
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> object:
        if orientation == Qt.Orientation.Vertical:
            return grouped(section + 1) if role == Qt.ItemDataRole.DisplayRole else None
        if not 0 <= section < len(self._columns):
            return None
        name = self._columns[section]
        dtype = self._schema[name]
        if role == Qt.ItemDataRole.DisplayRole:
            return f"{name}\n{type_term(dtype)}"
        if role == Qt.ItemDataRole.ToolTipRole:
            label = self._labels.get(name, "")
            return "<br>".join([
                f"<b>{escape(name)}</b>", *([escape(label)] if label else []),
                f"{type_term(dtype)} ({escape(str(dtype))})", f"<i>{tr('column.menu_hint')}</i>",
            ])
        return None

    def column_name(self, section: int) -> str:
        return self._columns[section]

    def section_of(self, column: str) -> int:
        """Where ``column`` is, or -1."""
        return self._columns.index(column) if column in self._columns else -1

    def longest_values(self, rows: int = 50) -> list[str]:
        """For each column the longest text among the first ``rows`` rows."""
        first = self._pages.get(0) or [[] for _ in self._columns]
        return [max(("" if v is None else str(v) for v in values[:rows]), key=len, default="")
                for values in first]


def _as_lists(frame: pl.DataFrame) -> list[list[object]]:
    return [column.to_list() for column in frame]
