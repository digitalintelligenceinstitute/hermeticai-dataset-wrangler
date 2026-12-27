"""Excel (.xlsx / .xls) reader and writer.

Reading uses Polars' ``read_excel`` (backed by the fast ``calamine`` engine via ``fastexcel``),
which handles both .xlsx and legacy .xls. Writing uses ``xlsxwriter`` through Polars.

Excel has no streaming story, so these are necessarily eager — acceptable because spreadsheets
are practically bounded in size (Excel itself caps at ~1M rows).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.io.base import DatasetReader, DatasetWriter, IOError_
from dataset_wrangler.core.io.registry import register_reader, register_writer


# The size of an Excel worksheet; anything beyond it would be cut off.
_MAX_ROWS, _MAX_COLUMNS = 1_048_576 - 1, 16_384


@register_reader
class ExcelReader(DatasetReader):
    extensions = (".xlsx", ".xls", ".xlsm")
    label = "Microsoft Excel"

    def read(self, path: Path, **options: object) -> Dataset:
        sheet = options.get("sheet_name")
        frame = pl.read_excel(
            path,
            sheet_name=sheet if isinstance(sheet, str) else None,
            engine="calamine",
        )
        return Dataset.from_frame(frame, name=path.stem, source_path=path)


@register_writer
class ExcelWriter(DatasetWriter):
    extensions = (".xlsx",)
    label = "Microsoft Excel"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        sheet = options.get("sheet_name", "Sheet1")
        frame = dataset.collect()
        if frame.height > _MAX_ROWS or frame.width > _MAX_COLUMNS:
            raise IOError_(tr("error.excel_size", rows=f"{frame.height:,}", cols=f"{frame.width:,}"))
        frame.write_excel(path, worksheet=str(sheet))
