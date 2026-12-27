"""Work out how a delimited text file is written: encoding, separator, decimal mark, title rows.

Files exported by Turkish (and most European) versions of Excel use ``;`` between cells, ``,`` as
the decimal mark and a Windows code page instead of UTF-8. Reading them with the defaults gives one
wide column of garbled text, so the file itself is asked first.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

#: Encodings offered to the user, most likely first: (Python codec, label).
ENCODINGS = [
    ("utf-8", "UTF-8"),
    ("cp1254", "Windows-1254 (Türkçe)"),
    ("iso8859-9", "ISO-8859-9 (Latin-5)"),
    ("cp1252", "Windows-1252"),
    ("utf-16", "UTF-16"),
    ("cp857", "DOS 857 (Türkçe)"),
]
SEPARATORS = [",", ";", "\t", "|"]

# How much of the file is examined. Enough to see every byte of an ordinary survey export.
_SAMPLE_BYTES = 64 * 1024**2
_SAMPLE_LINES = 200
_MAX_TITLE_ROWS = 20

_COMMA_DECIMAL = re.compile(r"[-+]?\d+(\.\d{3})*,\d+")
_POINT_DECIMAL = re.compile(r"[-+]?\d+(,\d{3})*\.\d+")


@dataclass(frozen=True)
class DelimitedGuess:
    """How a delimited file seems to be written."""

    encoding: str = "utf-8"
    separator: str = ","
    decimal_comma: bool = False
    #: Lines above the header, such as a report title.
    skip_rows: int = 0


def sniff_delimited(path: Path) -> DelimitedGuess:
    """Examine ``path`` and return the most plausible way to read it."""
    with path.open("rb") as file:
        raw = file.read(_SAMPLE_BYTES)
    encoding = guess_encoding(raw)
    lines = raw[:1024**2].decode(encoding, errors="replace").lstrip("\ufeff").splitlines()
    lines = lines[:_SAMPLE_LINES]
    fallback = "\t" if path.suffix.lower() == ".tsv" else ","
    separator, width = _guess_separator(lines, fallback)
    rows = list(_split(lines, separator))
    return DelimitedGuess(
        encoding=encoding,
        separator=separator,
        decimal_comma=separator != "," and _uses_decimal_comma(cell for row in rows for cell in row),
        skip_rows=_title_rows(lines, separator, width),
    )


def guess_encoding(raw: bytes) -> str:
    """Name the codec of ``raw``: Unicode when it is valid, the Turkish Windows code page if not."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return "utf-16"
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        # The sample may end in the middle of a letter; that is not an error in the file.
        if exc.start < len(raw) - 3:
            # Windows-1254 and Windows-1252 differ only in six letters (ğışĞİŞ / Icelandic ones).
            return "cp1254"
    return "utf-8"


def _split(lines: list[str], separator: str) -> Iterable[list[str]]:
    try:
        yield from csv.reader(lines, delimiter=separator)
    except csv.Error:  # e.g. an unclosed quote that swallows more than a cell may hold
        yield from (line.split(separator) for line in lines)


def _guess_separator(lines: list[str], fallback: str) -> tuple[str, int]:
    """The separator that cuts the lines into the most regular table, and its number of columns."""
    best, best_score, best_width = fallback, 0.0, 1
    for separator in [fallback, *(s for s in SEPARATORS if s != fallback)]:
        widths = Counter(len(row) for row in _split(lines, separator) if row)
        wide = {width: count for width, count in widths.items() if width > 1}
        if not wide:
            continue
        width, count = max(wide.items(), key=lambda item: (item[1], item[0]))
        score = count / sum(widths.values())
        if score <= 0.5:
            continue  # punctuation inside running text, not a separator
        # A comma inside "1,5;2,5" also cuts regularly, but never the header line.
        header = next((row for row in _split(lines, separator) if len(row) > 1), [])
        if len(header) != width:
            score /= 2
        if score > best_score or (score == best_score and width > best_width):
            best, best_score, best_width = separator, score, width
    if best_width == 1:
        # A single column. Punctuation in its text must not cut it, so pick a mark it never uses.
        unused = [s for s in (fallback, "\t", ";", "|") if not any(s in line for line in lines)]
        best = unused[0] if unused else fallback
    return best, best_width


def _uses_decimal_comma(cells: Iterable[str]) -> bool:
    comma = point = 0
    for cell in cells:
        cell = cell.strip()
        comma += bool(_COMMA_DECIMAL.fullmatch(cell))
        point += bool(_POINT_DECIMAL.fullmatch(cell))
    return comma > point


def _title_rows(lines: list[str], separator: str, width: int) -> int:
    """How many lines to skip to reach the first one that is as wide as the table."""
    if width < 2:
        return 0
    for i, line in enumerate(lines[: _MAX_TITLE_ROWS + 1]):
        cells = next(iter(_split([line], separator)), [])
        filled = sum(bool(cell.strip()) for cell in cells)
        if len(cells) >= width and filled > width // 2:
            return i
    return 0
