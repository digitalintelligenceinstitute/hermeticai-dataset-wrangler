"""Locale-aware parsing of numbers, dates and booleans that arrive as text.

Survey exports rarely agree on a convention: ``3.500,75`` and ``3,500.75`` are the same amount,
``05.09.2023`` and ``2023-09-05`` the same day. A plain cast turns whatever it does not recognise
into a null, which silently destroys data. The helpers here recognise the common conventions and
leave a value null only when it genuinely cannot be read, so the loss can be counted and shown.

Every expression has a matching code generator, because an exported script must produce exactly what
the app produced. Keep each pair in step: ``tests/test_codegen_equivalence.py`` compares them.
"""

from __future__ import annotations

import unicodedata

import polars as pl

# How many non-null values are inspected when guessing a column's convention.
_GUESS_ROWS = 20_000

# --------------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------------

# decimal mark -> (thousands mark, "grouped" pattern, "plain" pattern once the groups are gone)
_NUMBER_STYLES = {
    ".": (",", r"^[+-]?\d{1,3}(,\d{3})+(\.\d+)?$", r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$"),
    ",": (".", r"^[+-]?\d{1,3}(\.\d{3})+(,\d+)?$", r"^[+-]?(\d+,?\d*|,\d+)$"),
}
# Shapes that only make sense under one convention. "3,500" / "3.500" fit both, so they don't vote.
_COMMA_EVIDENCE = (
    r"^[+-]?(\d{1,3}(\.\d{3})+,\d+|\d{1,3}(\.\d{3}){2,}|\d*,\d{1,2}|\d*,\d{4,}|\d{4,},\d+|0,\d+)$"
)
_DOT_EVIDENCE = (
    r"^[+-]?(\d{1,3}(,\d{3})+\.\d+|\d{1,3}(,\d{3}){2,}|\d*\.\d{1,2}|\d*\.\d{4,}|\d{4,}\.\d+|0\.\d+)$"
)


def _text(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).str.strip_chars()


def guess_decimal(values: pl.Series) -> str:
    """Return the decimal mark (``"."`` or ``","``) that the text in ``values`` appears to use."""
    s = values.drop_nulls().head(_GUESS_ROWS).cast(pl.String).str.strip_chars()
    comma = s.str.contains(_COMMA_EVIDENCE).sum() or 0
    dot = s.str.contains(_DOT_EVIDENCE).sum() or 0
    return "," if comma > dot else "."


def _number_text(s: pl.Expr, decimal: str) -> pl.Expr:
    """Normalise ``s`` to ``1234.5`` form; anything that is not a number becomes null."""
    thousands, grouped, plain = _NUMBER_STYLES[decimal]
    s = pl.when(s.str.contains(grouped)).then(
        s.str.replace_all(thousands, "", literal=True)
    ).otherwise(s)
    return pl.when(s.str.contains(plain)).then(s.str.replace(decimal, ".", literal=True))


def float_expr(column: str, decimal: str) -> pl.Expr:
    return _number_text(_text(column), decimal).cast(pl.Float64, strict=False).alias(column)


def int_expr(column: str, decimal: str) -> pl.Expr:
    """Whole numbers only: ``12.7`` becomes null rather than being silently truncated to 12."""
    text = _number_text(_text(column), decimal)
    as_float = text.cast(pl.Float64, strict=False)
    return pl.coalesce(
        text.cast(pl.Int64, strict=False),  # exact, so long identifiers keep every digit
        pl.when(as_float == as_float.round(0)).then(as_float).cast(pl.Int64, strict=False),
    ).alias(column)


def number_code_polars(column: str, decimal: str, *, integer: bool, frame_var: str = "df") -> str:
    thousands, grouped, plain = _NUMBER_STYLES[decimal]
    lines = [
        f"_s = pl.col({column!r}).cast(pl.String).str.strip_chars()",
        f"_s = pl.when(_s.str.contains({grouped!r}))"
        f".then(_s.str.replace_all({thousands!r}, '', literal=True)).otherwise(_s)",
        f"_s = pl.when(_s.str.contains({plain!r})).then(_s.str.replace({decimal!r}, '.', literal=True))",
        "_n = _s.cast(pl.Float64, strict=False)",
    ]
    if integer:
        lines.append(
            "_n = pl.coalesce(_s.cast(pl.Int64, strict=False), "
            "pl.when(_n == _n.round(0)).then(_n).cast(pl.Int64, strict=False))"
        )
    lines.append(f"{frame_var} = {frame_var}.with_columns(_n.alias({column!r}))")
    return "\n".join(lines)


def number_code_pandas(column: str, decimal: str, *, integer: bool, frame_var: str = "df") -> str:
    thousands, grouped, plain = _NUMBER_STYLES[decimal]
    lines = [
        f"_s = {frame_var}[{column!r}].astype('string').str.strip()",
        f"_s = _s.where(~_s.str.match({grouped!r}).fillna(False).astype(bool), "
        f"_s.str.replace({thousands!r}, '', regex=False))",
        f"_s = _s.where(_s.str.match({plain!r}).fillna(False).astype(bool))"
        f".str.replace({decimal!r}, '.', regex=False)",
        "_n = pd.to_numeric(_s, errors='coerce').astype('Float64')",
    ]
    if integer:
        lines.append("_n = _n.where((_n == _n.round(0)).fillna(False).astype(bool)).astype('Int64')")
    lines.append(f"{frame_var}[{column!r}] = _n")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Booleans
# --------------------------------------------------------------------------------------------

_TRUE_WORDS = ("true", "t", "1", "yes", "y", "evet", "e", "doğru", "var")
_FALSE_WORDS = ("false", "f", "0", "no", "n", "hayır", "hayir", "h", "yanlış", "yanlis", "yok")
_BOOL_WORDS = {**dict.fromkeys(_TRUE_WORDS, True), **dict.fromkeys(_FALSE_WORDS, False)}


def bool_expr(column: str) -> pl.Expr:
    s = _text(column).str.replace_all("I", "ı", literal=True)
    s = s.str.replace_all("İ", "i", literal=True).str.to_lowercase()
    return s.replace_strict(_BOOL_WORDS, default=None, return_dtype=pl.Boolean).alias(column)


def bool_code_polars(column: str, frame_var: str = "df") -> str:
    return (
        f"{frame_var} = {frame_var}.with_columns(pl.col({column!r}).cast(pl.String)"
        f".str.strip_chars().str.replace_all('I', 'ı', literal=True)"
        f".str.replace_all('İ', 'i', literal=True).str.to_lowercase()"
        f".replace_strict({_BOOL_WORDS!r}, default=None, return_dtype=pl.Boolean).alias({column!r}))"
    )


def bool_code_pandas(column: str, frame_var: str = "df") -> str:
    return (
        f"{frame_var}[{column!r}] = {frame_var}[{column!r}].astype('string').str.strip()"
        f".str.replace('I', 'ı', regex=False).str.replace('İ', 'i', regex=False).str.lower()"
        f".map({_BOOL_WORDS!r}).astype('boolean')"
    )


# --------------------------------------------------------------------------------------------
# Dates
# --------------------------------------------------------------------------------------------

_TIMES = ("", " %H:%M", " %H:%M:%S", " %H:%M:%S.%f")


def date_formats(dayfirst: bool) -> list[str]:
    """The formats tried for free-form dates, in order (strptime syntax).

    Year-first and dotted dates have a single reading; ``dayfirst`` only decides how the genuinely
    ambiguous ``03/04/2023`` and ``03-04-2023`` are read. Two-digit years come before four-digit
    ones because ``%Y`` would happily read ``05.09.23`` as the year 23.
    """
    first, second = ("%d", "%m") if dayfirst else ("%m", "%d")
    dates = ["%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%d.%m.%y", "%d.%m.%Y"]
    for sep in "/-":
        dates += [f"{first}{sep}{second}{sep}%y", f"{first}{sep}{second}{sep}%Y"]
    formats = [d + t for d in dates for t in _TIMES]
    formats += ["%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y%m%d"]
    return formats


def guess_dayfirst(values: pl.Series) -> bool:
    """Decide whether ``a/b/yyyy`` dates are day-first, from values where only one reading works."""
    s = values.drop_nulls().head(_GUESS_ROWS).cast(pl.String).str.strip_chars()
    parts = s.str.extract_groups(r"^(\d{1,2})[/-](\d{1,2})[/-]\d{2,4}").struct.unnest()
    first = parts.to_series(0).cast(pl.Int32, strict=False)
    second = parts.to_series(1).cast(pl.Int32, strict=False)
    return bool(((second > 12).sum() or 0) <= ((first > 12).sum() or 0))


def _chrono(fmt: str) -> str:
    return fmt.replace(".%f", "%.f")  # Polars spells fractional seconds differently


def datetime_expr(column: str, dayfirst: bool) -> pl.Expr:
    s = _text(column).str.replace(r"Z$", "")
    return pl.coalesce([_parse_one(s, _chrono(f)) for f in date_formats(dayfirst)]).alias(column)


def _parse_one(s: pl.Expr, fmt: str) -> pl.Expr:
    # Polars lets %Y match "23", which would put a survey answered in 2023 into the year 23.
    parsed = s.str.to_datetime(fmt, strict=False, time_unit="us")
    return pl.when(parsed.dt.year() >= 1000).then(parsed)


def datetime_format_expr(column: str, fmt: str) -> pl.Expr:
    """Parse with one explicit format."""
    return _parse_one(pl.col(column).cast(pl.String), _chrono(fmt)).alias(column)


def datetime_code_polars(
    column: str, dayfirst: bool, *, as_date: bool, frame_var: str = "df"
) -> str:
    formats = [_chrono(f) for f in date_formats(dayfirst)]
    result = "_d.dt.date()" if as_date else "_d"
    return (
        f"_formats = {formats!r}\n"
        f"_s = pl.col({column!r}).cast(pl.String).str.strip_chars().str.replace('Z$', '')\n"
        f"_d = [_s.str.to_datetime(f, strict=False, time_unit='us') for f in _formats]\n"
        f"_d = pl.coalesce([pl.when(d.dt.year() >= 1000).then(d) for d in _d])\n"
        f"{frame_var} = {frame_var}.with_columns({result}.alias({column!r}))"
    )


def datetime_code_pandas(
    column: str, dayfirst: bool, *, as_date: bool, frame_var: str = "df"
) -> str:
    result = "_d.dt.date" if as_date else "_d"
    return (
        f"_formats = {date_formats(dayfirst)!r}\n"
        f"_s = {frame_var}[{column!r}].astype('string').str.strip()"
        f".str.replace('Z$', '', regex=True)\n"
        f"_d = pd.to_datetime(_s, format=_formats[0], errors='coerce')\n"
        f"for _f in _formats[1:]:\n"
        f"    _d = _d.fillna(pd.to_datetime(_s, format=_f, errors='coerce'))\n"
        f"{frame_var}[{column!r}] = {result}"
    )


# --------------------------------------------------------------------------------------------
# Turkish letter case
# --------------------------------------------------------------------------------------------

_TURKISH_LETTERS = "[İıĞğŞş]"
# A caseless letter standing in for "i that must become İ" while words are being title-cased.
_DOTTED_I_MARK = "\ua7f7"


def fold(text: str) -> str:
    """``text`` reduced to what matters when searching: no case, accents, or dotless i."""
    text = text.replace("İ", "i").replace("I", "i").casefold().replace("ı", "i")
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(letter for letter in decomposed if not unicodedata.combining(letter))


def looks_turkish(values: pl.Series) -> bool:
    """True when the text contains letters that only Turkish (and its close relatives) use."""
    s = values.drop_nulls().head(_GUESS_ROWS).cast(pl.String)
    return bool(s.str.contains(_TURKISH_LETTERS).any())


def lower_expr(s: pl.Expr, turkish: bool) -> pl.Expr:
    # "İ" lower-cases to "i" plus an invisible combining dot, which breaks every later comparison.
    s = s.str.replace_all("İ", "i", literal=True)
    if turkish:
        s = s.str.replace_all("I", "ı", literal=True)
    return s.str.to_lowercase()


def upper_expr(s: pl.Expr, turkish: bool) -> pl.Expr:
    if turkish:
        s = s.str.replace_all("i", "İ", literal=True)
    return s.str.to_uppercase()


def title_expr(s: pl.Expr, turkish: bool) -> pl.Expr:
    s = lower_expr(s, turkish)
    if not turkish:
        return s.str.to_titlecase()
    s = s.str.replace_all(r"\bi", _DOTTED_I_MARK).str.to_titlecase()
    return s.str.replace_all(_DOTTED_I_MARK, "İ", literal=True)


def case_code_polars(op: str, turkish: bool) -> str:
    """Method chain equivalent to :func:`lower_expr` / :func:`upper_expr` / :func:`title_expr`."""
    lower = ".str.replace_all('İ', 'i', literal=True)"
    if turkish:
        lower += ".str.replace_all('I', 'ı', literal=True)"
    lower += ".str.to_lowercase()"
    if op == "lower":
        return lower
    if op == "upper":
        return (".str.replace_all('i', 'İ', literal=True)" if turkish else "") + ".str.to_uppercase()"
    if not turkish:
        return lower + ".str.to_titlecase()"
    return (
        lower + rf".str.replace_all(r'\bi', '{_DOTTED_I_MARK}').str.to_titlecase()"
        f".str.replace_all('{_DOTTED_I_MARK}', 'İ', literal=True)"
    )


def case_code_pandas(op: str, turkish: bool) -> str:
    lower = ".str.replace('İ', 'i', regex=False)"
    if turkish:
        lower += ".str.replace('I', 'ı', regex=False)"
    lower += ".str.lower()"
    if op == "lower":
        return lower
    if op == "upper":
        return (".str.replace('i', 'İ', regex=False)" if turkish else "") + ".str.upper()"
    first = "('İ' if m[0][0] == 'i' else m[0][0].upper())" if turkish else "m[0][0].upper()"
    return lower + rf".str.replace(r'[^\W_]+', lambda m: {first} + m[0][1:], regex=True)"
