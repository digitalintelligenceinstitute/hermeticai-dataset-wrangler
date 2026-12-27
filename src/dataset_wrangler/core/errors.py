"""Turn library exceptions into messages a researcher can act on.

Polars explains a failure with the query plan it was executing, which is useful to a developer and
noise to everyone else. :func:`explain` recognises the failures people actually run into (a
misspelt column, a filter typo, a file that is open in Excel) and says what to do about them.
Anything unknown is cut down to its first paragraph.
"""

from __future__ import annotations

import re

import polars as pl

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.io.base import UnsupportedFormatError

# Windows error numbers for "somebody else has this file open" (sharing, locking, mapped section).
_IN_USE = {32, 33, 1224}


def explain(exc: BaseException) -> str:
    """Return a short, localised explanation of ``exc``."""
    text = str(exc).strip()

    if isinstance(exc, pl.exceptions.ColumnNotFoundError):
        name = re.search(r'"([^"]+)"', text)
        message = tr("error.column_missing", column=name.group(1) if name else "?")
        hint = re.search(r'Did you mean "([^"]+)"', text)
        return message + (" " + tr("error.did_you_mean", column=hint.group(1)) if hint else "")
    if isinstance(exc, pl.exceptions.SQLInterfaceError | pl.exceptions.SQLSyntaxError):
        return tr("error.filter_syntax", detail=sql_problem(text))
    if isinstance(exc, pl.exceptions.NoDataError):
        return tr("error.no_data")
    if isinstance(exc, pl.exceptions.DuplicateError):
        name = re.search(r"'([^']+)'", text)
        return tr("error.duplicate_column", column=name.group(1) if name else "?")
    if "cannot compare string with numeric" in text:
        return tr("error.compare_number")
    if "cannot compare 'date/datetime/time'" in text:
        return tr("error.compare_date")
    if "found more fields than defined in 'Schema'" in text:
        return tr("error.ragged")
    if "regex parse error" in text:
        reason = re.search(r"error: (?!regex)(.+)", text)
        return tr("error.regex", detail=reason.group(1) if reason else _first_paragraph(text))

    if isinstance(exc, UnsupportedFormatError):
        return tr("error.unsupported_format", ext=text or tr("error.no_extension"))
    if isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in _IN_USE or any(
        f"(os error {code})" in text for code in _IN_USE
    ):
        return tr("error.file_in_use")
    if isinstance(exc, FileNotFoundError):
        return tr("error.file_missing")
    if type(exc).__name__ in {"CalamineError", "ReadstatError"}:
        return tr("error.unreadable", detail=_first_paragraph(text))
    if isinstance(exc, MemoryError):
        return tr("error.memory")
    return _first_paragraph(text) or type(exc).__name__


def sql_problem(said: str) -> str:
    """What Polars says about a condition it cannot read, in words, with the word in question."""
    if "Unterminated" in said:
        return tr("filter.open_quote")
    if "found: EOF" in said:
        return tr("filter.unfinished")
    function = re.search(r"unsupported function '([^']+)'", said)
    if function:
        return tr("filter.unknown_function", name=function[1])
    found = re.search(r"found: (.+?) at Line", said)
    if found:
        return tr("filter.unexpected", word=found[1])
    return tr("filter.unreadable")


def _first_paragraph(text: str) -> str:
    return re.split(r"\n\s*\n|\nResolved plan|\nContext:", text, maxsplit=1)[0].strip()
