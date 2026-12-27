"""Read just the top of a file, to show how a set of reading options works out."""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

PREVIEW_ROWS = 50
_PREVIEW_BYTES = 512 * 1024


def preview_delimited(path: Path, **options: object) -> pl.DataFrame:
    """The first rows of a text file, read with the options of ``DelimitedReader``.

    Everything is shown as text: the preview is about where cells begin and end.
    """
    encoding = str(options.get("encoding", "utf-8"))
    separator = str(options.get("separator", ","))
    with path.open("rb") as file:
        raw = file.read(_PREVIEW_BYTES)
        complete = not file.read(1)
    text = raw.decode(encoding, errors="replace").removeprefix("\ufeff")
    if not complete:
        # The last line, or the last letter of it, may be cut in half.
        text = text[: text.rfind("\n") + 1] or re.sub("\ufffd+$", "", text)
    return pl.read_csv(
        text.encode("utf-8"),
        separator=separator,
        skip_rows=int(options.get("skip_rows", 0)),  # type: ignore[call-overload]
        has_header=bool(options.get("has_header", True)),
        truncate_ragged_lines=bool(options.get("truncate_ragged_lines", False)),
        infer_schema=False,
        n_rows=PREVIEW_ROWS,
    )


def preview_excel(path: Path, **options: object) -> pl.DataFrame:
    """The first rows of a worksheet, read with the options of ``ExcelReader``."""
    import fastexcel

    skip = int(options.get("skip_rows", 0))  # type: ignore[call-overload]
    layout = {"header_row": skip} if options.get("has_header", True) else {
        "header_row": None, "skip_rows": skip
    }
    sheet = fastexcel.read_excel(str(path)).load_sheet(
        str(options["sheet_name"]), n_rows=PREVIEW_ROWS, **layout
    )
    return sheet.to_polars()
