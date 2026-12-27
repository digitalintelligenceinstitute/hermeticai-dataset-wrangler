"""Conditions for filtering rows: written from choices, repaired when typed, explained when wrong.

A condition is the SQL that follows ``WHERE``. People who do not know SQL choose a column, a
comparison and a value, and :func:`write_condition` writes it. For those who type,
:func:`readable_condition` mends what is easily got wrong, such as the double quotes around a column
name with a space, and otherwise says which word cannot be understood.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from dataset_wrangler.core.errors import explain, sql_problem
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.parsing import fold

Schema = dict[str, pl.DataType]

# -- writing a condition ----------------------------------------------------------------------

_SYMBOLS = {"equals": "=", "at_least": ">=", "at_most": "<=", "more_than": ">", "less_than": "<"}

#: Comparisons that need no value.
WITHOUT_VALUE = ("blank", "not_blank", "yes", "no")
#: Comparisons with any number of values.
WITH_LIST = ("one_of", "none_of")


def comparisons(dtype: pl.DataType, listed: bool) -> list[str]:
    """The comparisons that make sense for a column; ``listed`` means it has few distinct values."""
    if dtype == pl.Boolean:
        return ["yes", "no", "blank", "not_blank"]
    codes = list(WITH_LIST) if listed else []
    if dtype.is_numeric():
        codes += ["at_least", "at_most", "more_than", "less_than"]
        codes += [] if listed else ["equals", "differs"]
    elif dtype.is_temporal():
        codes = ["on_or_after", "on_or_before", "on_day"]
    else:
        codes += ["contains", "not_contains", "starts_with"]
        codes += [] if listed else ["equals", "differs"]
    return [*codes, "blank", "not_blank"]


def write_condition(column: str, dtype: pl.DataType, code: str, values: list[Any]) -> str:
    """The condition as it would be typed.

    "Is not" keeps the rows in which the column is blank: they are not known to have the value.
    """
    name = column_reference(column)
    if code in ("blank", "not_blank"):
        return f"{name} IS {'NOT ' if code == 'not_blank' else ''}NULL"
    if code in ("yes", "no"):
        return f"{name} = {'true' if code == 'yes' else 'false'}"
    if code in WITH_LIST:
        first = _literal(values[0]) if len(values) == 1 else ""
        listed = f"({', '.join(map(_literal, values))})"
        if code == "one_of":
            return f"{name} = {first}" if first else f"{name} IN {listed}"
        wrong = f"{name} <> {first}" if first else f"{name} NOT IN {listed}"
        return f"({wrong} OR {name} IS NULL)"
    value = values[0]
    if code == "differs":
        return f"({name} <> {_literal(value)} OR {name} IS NULL)"
    if code in ("contains", "not_contains", "starts_with"):
        text = name if dtype == pl.String else f"CAST({name} AS VARCHAR)"
        if code == "starts_with":
            return f"STARTS_WITH({text}, {_literal(value)})"
        # "%" and "_" have a meaning of their own in LIKE; a search for them minds the case.
        found = (f"STRPOS({text}, {_literal(value)}) > 0" if re.search(r"[%_\\]", value)
                 else f"{text} ILIKE {_literal(f'%{value}%')}")
        return found if code == "contains" else f"(NOT {found} OR {name} IS NULL)"
    if code in ("on_or_after", "on_or_before", "on_day"):
        return _date_condition(name, dtype, code, value)
    return f"{name} {_SYMBOLS[code]} {_literal(value)}"


def _date_condition(name: str, dtype: pl.DataType, code: str, day: date) -> str:
    since, next_day = _literal(day), _literal(day + timedelta(days=1))
    if code == "on_or_after":
        return f"{name} >= {since}"
    if dtype == pl.Date:
        return f"{name} {'<=' if code == 'on_or_before' else '='} {since}"
    # With a time of day, "until 5 May" includes the evening of that day.
    until = f"{name} < {next_day}"
    return until if code == "on_or_before" else f"({name} >= {since} AND {until})"


def join_conditions(conditions: list[str], *, all_of_them: bool) -> str:
    return (" AND " if all_of_them else " OR ").join(conditions)


def _literal(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, date | datetime):
        return f"'{value.isoformat()[:10]}'"
    if isinstance(value, str):
        return "'" + value.replace("'", "''") + "'"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return str(value)


def column_reference(column: str) -> str:
    """``column`` as it has to be written in a condition: in double quotes only where needed."""
    if re.fullmatch(r"[^\W\d]\w*", column):
        try:
            if pl.sql_expr(f"{column} IS NULL").meta.root_names() == [column]:
                return column
        except pl.exceptions.PolarsError:
            pass  # a word with a meaning of its own, such as "select"
    return '"' + column.replace('"', '""') + '"'


# -- reading a condition ----------------------------------------------------------------------

# The words of a condition itself; a column may share its name with one of them.
_OWN_WORDS = {"and", "or", "not", "in", "is", "like", "ilike", "between", "null", "true", "false"}
# Everything inside single or double quotes stays as it is.
_QUOTED = re.compile(r"""('(?:[^']|'')*'|"(?:[^"]|"")*")""")
_BEGINNING = "SELECT * FROM tbl WHERE "


def readable_condition(text: str, schema: Schema) -> str:
    """Return ``text``, mended where necessary, so that it works on a table with this ``schema``.

    Raises ValueError with an explanation if it cannot be understood.
    """
    text = re.sub(r"(?i)^\s*where\s+", "", text).strip().rstrip("; ")
    text = _dates(text)
    problem = _problem(text, schema)
    if problem is None:
        return text
    mended = text
    for repair in _REPAIRS:
        mended = repair(mended, schema)
        if mended != text and _problem(mended, schema) is None:
            return mended
    raise ValueError(_explained(problem, text, schema)) from problem


def _problem(text: str, schema: Schema) -> Exception | None:
    """Try the condition on an empty table with the same columns."""
    try:
        pl.SQLContext(tbl=pl.LazyFrame(schema=schema)).execute(_BEGINNING + text).collect()
    except Exception as exc:  # noqa: BLE001 - whatever is wrong is to be explained
        return exc
    return None


def _outside_quotes(change: Callable[[str], str]) -> Callable[[str], str]:
    return lambda text: "".join(
        part if i % 2 else change(part) for i, part in enumerate(_QUOTED.split(text))
    )


def _dates(text: str) -> str:
    """Without quotes, 2024-02-01 is read as 2024 minus 2 minus 1: a wrong answer, not an error."""
    return _outside_quotes(
        lambda part: re.sub(r"(?<![\w-])\d{4}-\d{1,2}-\d{1,2}(?![\w-])", r"'\g<0>'", part)
    )(text)


def _straight_quotes(text: str, schema: Schema) -> str:
    """Word processors turn 'x' into ‘x’ and "x" into “x”; both are meant to hold a value."""
    return re.sub(r"[‘’“”„‚]", "'", text)


def _operators(text: str, schema: Schema) -> str:
    def change(part: str) -> str:
        part = re.sub(r"\s*&&\s*", " AND ", part)
        part = re.sub(r"\s*\|\|\s*", " OR ", part)
        part = part.replace("=>", ">=").replace("=<", "<=")
        part = re.sub(r"(?i)\bve\b", "AND", part)
        part = re.sub(r"(?i)\b(?:veya|ya da)\b", "OR", part)
        return re.sub(r"(\d),(\d)", r"\1.\2", part)  # 1,5 → 1.5

    return _outside_quotes(change)(text)


def _column_names(text: str, schema: Schema) -> str:
    """Put names that need it into double quotes, and correct the case of the others."""
    folded = {fold(name): name for name in schema}

    def replace(match: re.Match[str]) -> str:
        word = match[0]
        if word in schema:
            return column_reference(word)
        if word.lower() in _OWN_WORDS or fold(word) not in folded:
            return word
        return column_reference(folded[fold(word)])

    longest_first = sorted(schema, key=len, reverse=True)
    whole = re.compile("|".join(
        (r"(?<!\w)" if re.match(r"\w", name) else "") + re.escape(name)
        + (r"(?!\w)" if re.search(r"\w$", name) else "") for name in longest_first if name
    ) or r"(?!)", re.IGNORECASE)
    text = _outside_quotes(lambda part: whole.sub(replace, part))(text)
    # Whatever is left may still be a name written without its accents: yas for yaş.
    words = re.compile(r"[^\W\d]\w*(?!\w*\s*\()")
    return _outside_quotes(lambda part: words.sub(replace, part))(text)


def _values(text: str, schema: Schema) -> str:
    """``city = Boston`` and ``city = "Boston"`` mean the value unless there is such a column."""
    def replace(match: re.Match[str]) -> str:
        word = match["word"]
        name = word[1:-1].replace('""', '"') if word.startswith('"') else word
        if name in schema or name.lower() in _OWN_WORDS:
            return match[0]
        return match["before"] + _literal(name)

    return re.sub(
        r"""(?P<before>(?:[=<>]|\blike\b)\s*)(?P<word>"(?:[^"]|"")*"|[^\W\d]\w*(?!\w|\s*\())""",
        replace, text, flags=re.IGNORECASE,
    )


_REPAIRS = (_straight_quotes, _operators, _column_names, _values)


# -- explaining what is wrong -----------------------------------------------------------------


def _explained(problem: Exception, text: str, schema: Schema) -> str:
    said = str(problem)
    if not text:
        message = tr("filter.empty")
    elif "must be of type `Boolean`" in said:
        message = tr("filter.no_comparison", text=text)
    elif isinstance(problem, pl.exceptions.SQLSyntaxError | pl.exceptions.SQLInterfaceError):
        message = sql_problem(said)
    else:
        return explain(problem)  # a missing column, or text compared with a number
    return f"{message}\n\n{tr('filter.example', example=_example(schema))}"


def _example(schema: Schema) -> str:
    """An example made of two columns of the open table."""
    def first(fits: Callable[[pl.DataType], bool]) -> Iterator[str]:
        return (column_reference(name) for name, dtype in schema.items() if fits(dtype))

    parts: Iterable[str | None] = (
        next((f"{name} >= 30" for name in first(lambda t: t.is_numeric())), None),
        next((f"{name} = 'A'" for name in first(lambda t: t == pl.String)), None),
    )
    return " AND ".join(part for part in parts if part) or "x >= 30"
