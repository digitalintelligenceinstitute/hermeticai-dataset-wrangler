"""Concrete transformation commands.

This is the MVP command set covering the most common cleaning and reshaping steps. Each command
is small, self-contained, and independently testable. New operations are added by writing one
more class here (or in a sibling module) and decorating it with ``@register_command``.

Every command stays lazy where possible (operating on ``dataset.frame``, a ``LazyFrame``) so the
whole pipeline can run over multi-GB data without materialising intermediate results.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

import polars as pl

from dataset_wrangler.core import parsing
from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.quality.text_clustering import (
    DEFAULT_MODEL,
    cluster_texts,
    download_bytes,
    fingerprint,
)
from dataset_wrangler.core.transform.base import Command, register_command

# Temporary row-index column used to merge cluster ids back with a lazy join.
_TC_ROW_ID = "__dw_tc_row_id"

# Physical dtype names accepted by CastType, mapped to Polars dtypes.
_DTYPE_MAP: dict[str, pl.DataType] = {
    "int": pl.Int64,
    "integer": pl.Int64,
    "float": pl.Float64,
    "double": pl.Float64,
    "string": pl.String,
    "str": pl.String,
    "bool": pl.Boolean,
    "boolean": pl.Boolean,
    "date": pl.Date,
    "datetime": pl.Datetime,
    "categorical": pl.Categorical,
}


def _cols_repr(columns: list[str]) -> str:
    return ", ".join(columns)


def _is_text(dtype: pl.DataType) -> bool:
    return dtype == pl.String or dtype == pl.Categorical or dtype == pl.Enum


def _sample_of(dataset: Dataset, column: str) -> pl.Series:
    """A bounded, non-null sample of ``column``, for guessing the convention its text follows."""
    return (
        dataset.frame.select(pl.col(column).drop_nulls().head(20_000)).collect().get_column(column)
    )


# --------------------------------------------------------------------------------------------
# Structural
# --------------------------------------------------------------------------------------------


@register_command
class DropColumns(Command):
    type_name: ClassVar[str] = "drop_columns"

    def __init__(self, columns: list[str]) -> None:
        self.columns = list(columns)

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.drop(self.columns))

    def describe(self) -> str:
        return tr("step.drop_columns", columns=_cols_repr(self.columns))

    def to_polars(self, frame_var: str = "df") -> str:
        return f"{frame_var} = {frame_var}.drop({self.columns!r})"

    def to_pandas(self, frame_var: str = "df") -> str:
        return f"{frame_var} = {frame_var}.drop(columns={self.columns!r})"

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "DropColumns":
        return cls(columns=params["columns"])


@register_command
class RenameColumns(Command):
    type_name: ClassVar[str] = "rename_columns"

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = dict(mapping)

    def apply(self, dataset: Dataset) -> Dataset:
        renamed = dataset.with_frame(dataset.frame.rename(self.mapping))
        return renamed.rename_meta(self.mapping)

    def describe(self) -> str:
        pairs = ", ".join(f"{k} → {v}" for k, v in self.mapping.items())
        return tr("step.rename_columns", pairs=pairs)

    def to_polars(self, frame_var: str = "df") -> str:
        return f"{frame_var} = {frame_var}.rename({self.mapping!r})"

    def to_pandas(self, frame_var: str = "df") -> str:
        return f"{frame_var} = {frame_var}.rename(columns={self.mapping!r})"

    def params(self) -> dict[str, Any]:
        return {"mapping": self.mapping}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "RenameColumns":
        return cls(mapping=params["mapping"])


@register_command
class DropDuplicateRows(Command):
    type_name: ClassVar[str] = "drop_duplicate_rows"

    def __init__(self, subset: list[str] | None = None, keep: str = "first") -> None:
        self.subset = list(subset) if subset else None
        self.keep = keep  # "first" | "last" | "none"

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(
            dataset.frame.unique(subset=self.subset, keep=self.keep, maintain_order=True)
        )

    def describe(self) -> str:
        scope = tr("step.scope_on", columns=_cols_repr(self.subset)) if self.subset else ""
        return tr("step.drop_duplicates", scope=scope, keep=term(self.keep))

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.unique(subset={self.subset!r}, "
            f"keep={self.keep!r}, maintain_order=True)"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        keep = "False" if self.keep == "none" else repr(self.keep)
        subset = f"subset={self.subset!r}, " if self.subset else ""
        return f"{frame_var} = {frame_var}.drop_duplicates({subset}keep={keep})"

    def params(self) -> dict[str, Any]:
        return {"subset": self.subset, "keep": self.keep}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "DropDuplicateRows":
        return cls(subset=params.get("subset"), keep=params.get("keep", "first"))


# --------------------------------------------------------------------------------------------
# Missing values
# --------------------------------------------------------------------------------------------


@register_command
class DropMissing(Command):
    """Remove rows (default) or columns that contain nulls, optionally scoped to columns."""

    type_name: ClassVar[str] = "drop_missing"

    def __init__(self, axis: str = "rows", columns: list[str] | None = None) -> None:
        self.axis = axis  # "rows" | "columns"
        self.columns = list(columns) if columns else None

    def apply(self, dataset: Dataset) -> Dataset:
        if self.axis == "columns":
            targets = self.columns or dataset.columns
            null_counts = dataset.frame.select(
                [pl.col(c).null_count().alias(c) for c in targets]
            ).collect()
            drop = [c for c in targets if null_counts.get_column(c)[0] > 0]
            return dataset.with_frame(dataset.frame.drop(drop))
        return dataset.with_frame(dataset.frame.drop_nulls(subset=self.columns))

    def describe(self) -> str:
        scope = tr("step.scope_columns", columns=_cols_repr(self.columns)) if self.columns else ""
        return tr(f"step.drop_missing_{self.axis}", scope=scope)

    def to_polars(self, frame_var: str = "df") -> str:
        if self.axis == "columns":
            targets = repr(self.columns) if self.columns else f"{frame_var}.columns"
            return (
                f"{frame_var} = {frame_var}.drop("
                f"[c for c in {targets} if {frame_var}[c].null_count() > 0])"
            )
        return f"{frame_var} = {frame_var}.drop_nulls(subset={self.columns!r})"

    def to_pandas(self, frame_var: str = "df") -> str:
        if self.axis == "columns":
            targets = repr(self.columns) if self.columns else f"{frame_var}.columns"
            return (
                f"{frame_var} = {frame_var}.drop("
                f"columns=[c for c in {targets} if {frame_var}[c].isna().any()])"
            )
        subset = f"subset={self.columns!r}" if self.columns else ""
        return f"{frame_var} = {frame_var}.dropna({subset})"

    def params(self) -> dict[str, Any]:
        return {"axis": self.axis, "columns": self.columns}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "DropMissing":
        return cls(axis=params.get("axis", "rows"), columns=params.get("columns"))


@register_command
class FillMissing(Command):
    """Fill nulls in one column using a strategy: constant / median / mean / mode / ffill /
    bfill / interpolate."""

    type_name: ClassVar[str] = "fill_missing"

    def __init__(self, column: str, strategy: str = "constant", value: Any = None) -> None:
        self.column = column
        self.strategy = strategy
        self.value = value

    def _expr(self) -> pl.Expr:
        col = pl.col(self.column)
        match self.strategy:
            case "constant":
                return col.fill_null(self.value)
            case "median":
                return col.fill_null(col.median())
            case "mean":
                return col.fill_null(col.mean())
            case "mode":
                # Polars counts nulls as a value, so they must go first or a mostly-empty column
                # would be "filled" with null. Sorting makes a tie resolve the same way every time.
                return col.fill_null(col.drop_nulls().mode().sort().first())
            case "ffill":
                return col.forward_fill()
            case "bfill":
                return col.backward_fill()
            case "interpolate":
                return col.interpolate()
            case _:
                raise ValueError(f"Unknown fill strategy: {self.strategy!r}")

    def apply(self, dataset: Dataset) -> Dataset:
        if self.strategy == "constant":
            self.value = _constant_for(self.value, dataset.dtype_of(self.column), self.column)
        return dataset.with_frame(dataset.frame.with_columns(self._expr().alias(self.column)))

    def describe(self) -> str:
        extra = f" ({self.value!r})" if self.strategy == "constant" else ""
        return tr("step.fill_missing", column=self.column, how=term(self.strategy) + extra)

    def to_polars(self, frame_var: str = "df") -> str:
        mapping = {
            "constant": f"pl.col({self.column!r}).fill_null({self.value!r})",
            "median": f"pl.col({self.column!r}).fill_null(pl.col({self.column!r}).median())",
            "mean": f"pl.col({self.column!r}).fill_null(pl.col({self.column!r}).mean())",
            "mode": f"pl.col({self.column!r}).fill_null("
                    f"pl.col({self.column!r}).drop_nulls().mode().sort().first())",
            "ffill": f"pl.col({self.column!r}).forward_fill()",
            "bfill": f"pl.col({self.column!r}).backward_fill()",
            "interpolate": f"pl.col({self.column!r}).interpolate()",
        }
        return f"{frame_var} = {frame_var}.with_columns({mapping[self.strategy]}.alias({self.column!r}))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}[{self.column!r}]"
        inside = ", limit_area='inside'"  # like Polars, never extrapolate past the last value
        mapping = {
            "constant": f"{c} = {c}.fillna({self.value!r})",
            "median": f"{c} = {c}.fillna({c}.median())",
            "mean": f"{c} = {c}.fillna({c}.mean())",
            "mode": f"{c} = {c}.fillna({c}.mode().iloc[0])",
            "ffill": f"{c} = {c}.ffill()",
            "bfill": f"{c} = {c}.bfill()",
            "interpolate": f"{c} = {c}.interpolate(method='linear'{inside})",
        }
        return mapping[self.strategy]

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "strategy": self.strategy, "value": self.value}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "FillMissing":
        return cls(
            column=params["column"],
            strategy=params.get("strategy", "constant"),
            value=params.get("value"),
        )


def _constant_for(value: Any, dtype: pl.DataType, column: str) -> Any:
    """Return ``value`` as the column's own type.

    Filling a numeric column with text would otherwise turn every number in it into text.
    """
    if value is None:
        raise ValueError(tr("error.fill_value", column=column))
    if _is_text(dtype):
        return str(value)
    if dtype.is_numeric() and isinstance(value, str):
        text = pl.DataFrame({"v": [value]})
        expr = parsing.int_expr if dtype.is_integer() else parsing.float_expr
        value = text.select(expr("v", parsing.guess_decimal(text["v"]))).item()
        if value is None:
            raise ValueError(tr("error.fill_number", column=column))
    return value


# --------------------------------------------------------------------------------------------
# Types & dates
# --------------------------------------------------------------------------------------------


@register_command
class CastType(Command):
    """Convert a column to another type.

    Text is *parsed* rather than cast, so ``3.500,75`` and ``3,500.75`` both become numbers.
    ``decimal`` is the decimal mark the text uses; ``None`` works it out from the data the first
    time the step runs and then records it, so a replayed pipeline always reads numbers the same
    way.
    """

    type_name: ClassVar[str] = "cast_type"

    def __init__(self, column: str, to: str, strict: bool = False,
                 decimal: str | None = None) -> None:
        if decimal not in (None, ".", ","):
            raise ValueError(f"The decimal mark must be '.' or ',', not {decimal!r}.")
        self.column = column
        self.to = to
        self.strict = strict
        self.decimal = decimal
        self._from_text = decimal is not None
        self._dayfirst = True

    def _dtype(self) -> pl.DataType:
        key = self.to.lower()
        if key not in _DTYPE_MAP:
            raise ValueError(f"Unsupported target type: {self.to!r}")
        return _DTYPE_MAP[key]

    def apply(self, dataset: Dataset) -> Dataset:
        dtype = self._dtype()
        self._from_text = _is_text(dataset.dtype_of(self.column))
        expr = pl.col(self.column).cast(dtype, strict=self.strict).alias(self.column)
        if self._from_text and dtype in (pl.Int64, pl.Float64):
            if self.decimal is None:
                self.decimal = parsing.guess_decimal(_sample_of(dataset, self.column))
            parse = parsing.int_expr if dtype == pl.Int64 else parsing.float_expr
            expr = parse(self.column, self.decimal)
        elif self._from_text and dtype == pl.Boolean:
            expr = parsing.bool_expr(self.column)
        elif self._from_text and dtype in (pl.Date, pl.Datetime):
            self._dayfirst = parsing.guess_dayfirst(_sample_of(dataset, self.column))
            expr = parsing.datetime_expr(self.column, self._dayfirst)
            if dtype == pl.Date:
                expr = expr.dt.date()
        return dataset.with_frame(dataset.frame.with_columns(expr))

    def describe(self) -> str:
        return tr("step.cast_type", column=self.column, to=term(self.to))

    def to_polars(self, frame_var: str = "df") -> str:
        dtype = self._dtype()
        if self._from_text and self.decimal and dtype in (pl.Int64, pl.Float64):
            return parsing.number_code_polars(
                self.column, self.decimal, integer=dtype == pl.Int64, frame_var=frame_var
            )
        if self._from_text and dtype == pl.Boolean:
            return parsing.bool_code_polars(self.column, frame_var)
        if self._from_text and dtype in (pl.Date, pl.Datetime):
            return parsing.datetime_code_polars(
                self.column, self._dayfirst, as_date=dtype == pl.Date, frame_var=frame_var
            )
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.col({self.column!r}).cast(pl.{self._dtype()!r}, strict={self.strict}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        dtype = self._dtype()
        c = f"{frame_var}[{self.column!r}]"
        if self._from_text and self.decimal and dtype in (pl.Int64, pl.Float64):
            return parsing.number_code_pandas(
                self.column, self.decimal, integer=dtype == pl.Int64, frame_var=frame_var
            )
        if self._from_text and dtype == pl.Boolean:
            return parsing.bool_code_pandas(self.column, frame_var)
        if self._from_text and dtype in (pl.Date, pl.Datetime):
            return parsing.datetime_code_pandas(
                self.column, self._dayfirst, as_date=dtype == pl.Date, frame_var=frame_var
            )
        if dtype in (pl.Date, pl.Datetime):
            return f"{c} = pd.to_datetime({c}, errors='coerce')"
        if dtype == pl.Int64:  # Polars truncates; pandas would refuse to convert 2.7
            return f"{c} = {c}.astype('Float64').map(int, na_action='ignore').astype('Int64')"
        pandas_type = {pl.Float64: "Float64", pl.String: "string", pl.Boolean: "boolean",
                       pl.Categorical: "category"}[dtype]
        return f"{c} = {c}.astype({pandas_type!r})"

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "to": self.to, "strict": self.strict,
                "decimal": self.decimal}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "CastType":
        return cls(column=params["column"], to=params["to"], strict=params.get("strict", False),
                   decimal=params.get("decimal"))


def strptime_format(fmt: str | None) -> str | None:
    """Understand ``dd.mm.yyyy`` (or ``GG.AA.YYYY``) as ``%d.%m.%Y``.

    Taken literally, such a format would match no date at all and blank the whole column. Returns
    ``None``, i.e. "find out", for anything that cannot be understood.
    """
    if not fmt or "%" in fmt:
        return fmt or None
    seen_hour = False

    def code(match: re.Match[str]) -> str:
        nonlocal seen_hour
        token = match.group().lower()
        if token in ("h", "hh"):
            seen_hour = True
            return "%H"
        if token in ("m", "mm"):
            return "%M" if seen_hour else "%m"
        return {"yyyy": "%Y", "yy": "%y", "d": "%d", "dd": "%d", "g": "%d", "gg": "%d",
                "a": "%m", "aa": "%m", "ss": "%S"}.get(token, "?")

    result = re.sub(r"[^\W\d_]+", code, fmt)
    return None if "?" in result or "%" not in result else result


@register_command
class ParseDates(Command):
    """Parse a text column into Date/Datetime, tolerating several formats in the same column.

    Without ``fmt`` every common layout is tried for each value. ``dayfirst`` decides how
    ``03/04/2023`` is read; ``None`` works it out from the data the first time and records it.
    """

    type_name: ClassVar[str] = "parse_dates"

    def __init__(self, column: str, fmt: str | None = None, as_date: bool = False,
                 dayfirst: bool | None = None) -> None:
        self.column = column
        self.fmt = strptime_format(fmt)  # explicit format, or None to try the common ones
        self.as_date = as_date  # True -> Date, False -> Datetime
        self.dayfirst = dayfirst

    def apply(self, dataset: Dataset) -> Dataset:
        if dataset.dtype_of(self.column).is_temporal():
            expr = pl.col(self.column).cast(pl.Date if self.as_date else pl.Datetime("us"))
        elif self.fmt:
            expr = parsing.datetime_format_expr(self.column, self.fmt)
            expr = expr.dt.date() if self.as_date else expr
        else:
            if self.dayfirst is None:
                self.dayfirst = parsing.guess_dayfirst(_sample_of(dataset, self.column))
            expr = parsing.datetime_expr(self.column, self.dayfirst)
            expr = expr.dt.date() if self.as_date else expr
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.column)))

    def describe(self) -> str:
        kind = term("date" if self.as_date else "datetime")
        fmt = tr("step.given_format", fmt=self.fmt) if self.fmt else tr("step.inferred_format")
        return tr("step.parse_dates", column=self.column, kind=kind, fmt=fmt)

    def to_polars(self, frame_var: str = "df") -> str:
        if not self.fmt:
            return parsing.datetime_code_polars(
                self.column, self.dayfirst is not False, as_date=self.as_date, frame_var=frame_var
            )
        date = ".dt.date()" if self.as_date else ""
        return (
            f"_d = pl.col({self.column!r}).cast(pl.String)"
            f".str.to_datetime({self.fmt.replace('.%f', '%.f')!r}, strict=False, time_unit='us')\n"
            f"_d = pl.when(_d.dt.year() >= 1000).then(_d)\n"
            f"{frame_var} = {frame_var}.with_columns(_d{date}.alias({self.column!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        if not self.fmt:
            return parsing.datetime_code_pandas(
                self.column, self.dayfirst is not False, as_date=self.as_date, frame_var=frame_var
            )
        date = ".dt.date" if self.as_date else ""
        return (
            f"{frame_var}[{self.column!r}] = pd.to_datetime("
            f"{frame_var}[{self.column!r}], format={self.fmt!r}, errors='coerce'){date}"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "fmt": self.fmt, "as_date": self.as_date,
                "dayfirst": self.dayfirst}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "ParseDates":
        return cls(
            column=params["column"], fmt=params.get("fmt"), as_date=params.get("as_date", False),
            dayfirst=params.get("dayfirst"),
        )


# --------------------------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------------------------


# Unicode code-point ranges that cover the bulk of emoji / pictographic symbols.
_EMOJI_RANGES = [
    (0x1F1E6, 0x1F1FF), (0x1F300, 0x1F5FF), (0x1F600, 0x1F64F), (0x1F680, 0x1F6FF),
    (0x1F700, 0x1F77F), (0x1F780, 0x1F7FF), (0x1F800, 0x1F8FF), (0x1F900, 0x1F9FF),
    (0x1FA00, 0x1FAFF), (0x2600, 0x26FF), (0x2700, 0x27BF), (0x2B00, 0x2BFF),
    (0x1F000, 0x1F0FF), (0xFE00, 0xFE0F),
]
# Polars uses the Rust regex engine (\x{...} escapes); pandas uses Python re (\U........ escapes).
_EMOJI_POLARS = "[" + "".join(f"\\x{{{lo:X}}}-\\x{{{hi:X}}}" for lo, hi in _EMOJI_RANGES) + "\\x{200D}]"
_EMOJI_PY = "[" + "".join(f"\\U{lo:08X}-\\U{hi:08X}" for lo, hi in _EMOJI_RANGES) + "\\U0000200D]"

_HTML_RE = r"<[^>]+>"
_URL_RE = r"https?://\S+|www\.\S+"
_EMAIL_RE = r"[\w.+-]+@[\w-]+\.[\w.-]+"


@register_command
class CleanText(Command):
    """Apply one or more text-cleaning operations to a string column, in the given order.

    Operations:
      ``strip`` · ``lower`` · ``upper`` · ``title`` · ``normalize_unicode`` (NFC) ·
      ``squeeze_ws`` (collapse internal whitespace) · ``remove_accents`` (é→e) ·
      ``remove_punctuation`` · ``remove_emoji`` · ``remove_html`` (strip tags) ·
      ``remove_urls`` · ``remove_emails``.

    ``turkish`` applies Turkish letter case (``I``↔``ı``, ``İ``↔``i``). ``None`` turns it on when
    the column contains Turkish letters, and records the decision the first time the step runs.
    """

    type_name: ClassVar[str] = "clean_text"
    _OPS = (
        "strip", "lower", "upper", "title", "normalize_unicode", "squeeze_ws",
        "remove_accents", "remove_punctuation", "remove_emoji", "remove_html",
        "remove_urls", "remove_emails",
    )

    def __init__(self, column: str, operations: list[str], turkish: bool | None = None) -> None:
        self.column = column
        self.operations = [op for op in operations if op in self._OPS]
        self.turkish = turkish

    def _expr(self) -> pl.Expr:
        expr = pl.col(self.column).cast(pl.String)
        for op in self.operations:
            match op:
                case "strip":
                    expr = expr.str.strip_chars()
                case "lower":
                    expr = parsing.lower_expr(expr, bool(self.turkish))
                case "upper":
                    expr = parsing.upper_expr(expr, bool(self.turkish))
                case "title":
                    expr = parsing.title_expr(expr, bool(self.turkish))
                case "normalize_unicode":
                    expr = expr.str.normalize("NFC")
                case "squeeze_ws":
                    expr = expr.str.replace_all(r"\s+", " ")
                case "remove_accents":
                    # Decompose to base char + combining mark, then drop the marks.
                    expr = expr.str.normalize("NFKD").str.replace_all(r"\p{M}", "")
                    # "ı" is a letter of its own, so it has no accent to decompose.
                    expr = expr.str.replace_all("ı", "i", literal=True)
                case "remove_punctuation":
                    expr = expr.str.replace_all(r"\p{P}", "")
                case "remove_emoji":
                    expr = expr.str.replace_all(_EMOJI_POLARS, "")
                case "remove_html":
                    expr = expr.str.replace_all(_HTML_RE, "")
                case "remove_urls":
                    expr = expr.str.replace_all(_URL_RE, "")
                case "remove_emails":
                    expr = expr.str.replace_all(_EMAIL_RE, "")
        return expr

    def apply(self, dataset: Dataset) -> Dataset:
        if self.turkish is None and {"lower", "upper", "title"} & set(self.operations):
            sample = _sample_of(dataset, self.column)
            self.turkish = parsing.looks_turkish(sample)
        return dataset.with_frame(dataset.frame.with_columns(self._expr().alias(self.column)))

    def describe(self) -> str:
        return tr(
            "step.clean_text", column=self.column, ops=", ".join(map(term, self.operations))
        )

    def to_polars(self, frame_var: str = "df") -> str:
        chain = f"pl.col({self.column!r}).cast(pl.String)"
        turkish = bool(self.turkish)
        method = {
            "strip": ".str.strip_chars()",
            "lower": parsing.case_code_polars("lower", turkish),
            "upper": parsing.case_code_polars("upper", turkish),
            "title": parsing.case_code_polars("title", turkish),
            "normalize_unicode": ".str.normalize('NFC')",
            "squeeze_ws": ".str.replace_all(r'\\s+', ' ')",
            "remove_accents": ".str.normalize('NFKD').str.replace_all(r'\\p{M}', '')"
                              ".str.replace_all('ı', 'i', literal=True)",
            "remove_punctuation": ".str.replace_all(r'\\p{P}', '')",
            "remove_emoji": f".str.replace_all(r'{_EMOJI_POLARS}', '')",
            "remove_html": f".str.replace_all(r'{_HTML_RE}', '')",
            "remove_urls": f".str.replace_all(r'{_URL_RE}', '')",
            "remove_emails": f".str.replace_all(r'{_EMAIL_RE}', '')",
        }
        for op in self.operations:
            chain += method[op]
        return f"{frame_var} = {frame_var}.with_columns({chain}.alias({self.column!r}))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}[{self.column!r}]"
        lines = [f"{c} = {c}.astype('string')"]
        accents = (
            f"{c} = {c}.map(lambda s: ''.join(ch for ch in unicodedata.normalize('NFKD', s) "
            f"if not unicodedata.category(ch).startswith('M')).replace('ı', 'i') "
            f"if isinstance(s, str) else s)"
        )
        turkish = bool(self.turkish)
        method = {
            "strip": f"{c} = {c}.str.strip()",
            "lower": f"{c} = {c}" + parsing.case_code_pandas("lower", turkish),
            "upper": f"{c} = {c}" + parsing.case_code_pandas("upper", turkish),
            "title": f"{c} = {c}" + parsing.case_code_pandas("title", turkish),
            "normalize_unicode": f"{c} = {c}.map(lambda s: unicodedata.normalize('NFC', s) if isinstance(s, str) else s)",
            "squeeze_ws": f"{c} = {c}.str.replace(r'\\s+', ' ', regex=True)",
            "remove_accents": accents,
            # Same definition as the app: every character in a Unicode punctuation category.
            "remove_punctuation": (
                f"{c} = {c}.map(lambda s: ''.join(ch for ch in s if not "
                f"unicodedata.category(ch).startswith('P')) if isinstance(s, str) else s)"
            ),
            "remove_emoji": f"{c} = {c}.str.replace('{_EMOJI_PY}', '', regex=True)",
            "remove_html": f"{c} = {c}.str.replace(r'{_HTML_RE}', '', regex=True)",
            "remove_urls": f"{c} = {c}.str.replace(r'{_URL_RE}', '', regex=True)",
            "remove_emails": f"{c} = {c}.str.replace(r'{_EMAIL_RE}', '', regex=True)",
        }
        lines += [method[op] for op in self.operations]
        return "\n".join(lines)

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "operations": self.operations, "turkish": self.turkish}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "CleanText":
        return cls(column=params["column"], operations=params["operations"],
                   turkish=params.get("turkish"))


def _python_replacement(replacement: str) -> str:
    r"""Translate a Polars (Rust) replacement template to Python's: ``$1`` -> ``\g<1>``."""
    out = re.sub(
        r"\$(?:(\$)|\{(\w+)\}|(\w+))",
        lambda m: "$" if m[1] else f"\\g<{m[2] or m[3]}>",
        replacement.replace("\\", "\\\\"),
    )
    return out


@register_command
class ReplaceRegex(Command):
    type_name: ClassVar[str] = "replace_regex"

    def __init__(self, column: str, pattern: str, replacement: str, all: bool = True) -> None:
        self.column = column
        self.pattern = pattern
        self.replacement = replacement
        self.all = all

    def apply(self, dataset: Dataset) -> Dataset:
        s = pl.col(self.column).cast(pl.String)
        expr = (
            s.str.replace_all(self.pattern, self.replacement)
            if self.all
            else s.str.replace(self.pattern, self.replacement)
        )
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.column)))

    def describe(self) -> str:
        return tr("step.replace_regex", column=self.column, pattern=self.pattern,
                  replacement=self.replacement)

    def to_polars(self, frame_var: str = "df") -> str:
        method = "replace_all" if self.all else "replace"
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.col({self.column!r}).cast(pl.String)."
            f"str.{method}({self.pattern!r}, {self.replacement!r}).alias({self.column!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        limit = "" if self.all else ", n=1"
        return (
            f"{frame_var}[{self.column!r}] = {frame_var}[{self.column!r}].astype('string')."
            f"str.replace({self.pattern!r}, {_python_replacement(self.replacement)!r}, "
            f"regex=True{limit})"
        )

    def params(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "pattern": self.pattern,
            "replacement": self.replacement,
            "all": self.all,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "ReplaceRegex":
        return cls(
            column=params["column"],
            pattern=params["pattern"],
            replacement=params["replacement"],
            all=params.get("all", True),
        )


# --------------------------------------------------------------------------------------------
# Filtering
# --------------------------------------------------------------------------------------------


@register_command
class SortRows(Command):
    """Sort the rows by one or more columns. Blanks go last; ties keep their order."""

    type_name: ClassVar[str] = "sort_rows"
    reorders: ClassVar[bool] = True

    def __init__(self, by: list[str], descending: bool = False) -> None:
        self.by = list(by)
        self.descending = descending

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.sort(
            self.by, descending=self.descending, nulls_last=True, maintain_order=True
        ))

    def describe(self) -> str:
        order = term("desc" if self.descending else "asc")
        return tr("step.sort_rows", columns=_cols_repr(self.by), order=order)

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.sort({self.by!r}, descending={self.descending}, "
            f"nulls_last=True, maintain_order=True)"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.sort_values({self.by!r}, ascending={not self.descending}, "
            f"kind='stable', na_position='last')"
        )

    def params(self) -> dict[str, Any]:
        return {"by": self.by, "descending": self.descending}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "SortRows":
        return cls(params["by"], params.get("descending", False))


@register_command
class FilterRows(Command):
    """Keep rows matching a SQL-style predicate (evaluated lazily via Polars' SQL engine).

    Example predicate: ``age > 35 AND gender = 'F'``. The table is exposed as ``tbl`` inside the
    SQL context, so the generated statement is ``SELECT * FROM tbl WHERE <predicate>``.
    """

    type_name: ClassVar[str] = "filter_rows"

    def __init__(self, predicate: str) -> None:
        # "WHERE age > 35;" is how SQL is usually written, and what language models tend to send.
        self.predicate = re.sub(r"(?i)^\s*where\s+", "", predicate).strip().rstrip("; ")

    def apply(self, dataset: Dataset) -> Dataset:
        ctx = pl.SQLContext(tbl=dataset.frame)
        result = ctx.execute(self._query())  # stays lazy
        return dataset.with_frame(result)

    def describe(self) -> str:
        return tr("step.filter_rows", predicate=self.predicate)

    def _query(self) -> str:
        return f"SELECT * FROM tbl WHERE {self.predicate}"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = pl.SQLContext(tbl={frame_var}.lazy())"
            f".execute({self._query()!r}).collect()"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        # DataFrame.query() speaks Python, not SQL (no AND / = / IS NULL), so run the very same SQL
        # on the very same engine instead of translating it and risking a different answer.
        return (
            f"import polars as pl  # the filter is SQL, which pandas cannot evaluate itself\n"
            f"{frame_var} = pl.SQLContext(tbl=pl.from_pandas({frame_var}).lazy())"
            f".execute({self._query()!r}).collect().to_pandas()"
        )

    def params(self) -> dict[str, Any]:
        return {"predicate": self.predicate}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "FilterRows":
        return cls(predicate=params["predicate"])


# --------------------------------------------------------------------------------------------
# Numeric → datetime (Excel serial dates, Unix timestamps)
# --------------------------------------------------------------------------------------------

# Unix epoch time units accepted by NumericToDatetime.
_EPOCH_UNITS = {"unix_s": "s", "unix_ms": "ms", "unix_us": "us", "unix_ns": "ns"}


@register_command
class NumericToDatetime(Command):
    """Interpret a numeric column as a timestamp and convert it to Datetime/Date.

    Sources:
      * ``unix_s`` / ``unix_ms`` / ``unix_us`` / ``unix_ns`` — seconds/… since 1970-01-01 UTC.
      * ``excel_serial`` — days since Excel's 1899-12-30 epoch (fractional days = time of day).
    """

    type_name: ClassVar[str] = "numeric_to_datetime"

    def __init__(self, column: str, source: str = "unix_s", as_date: bool = False) -> None:
        self.column = column
        self.source = source
        self.as_date = as_date

    def _expr(self) -> pl.Expr:
        col = pl.col(self.column)
        if self.source in _EPOCH_UNITS:
            expr = pl.from_epoch(col.cast(pl.Int64), time_unit=_EPOCH_UNITS[self.source])
        elif self.source == "excel_serial":
            seconds = (col.cast(pl.Float64) * 86400.0).round(0).cast(pl.Int64)
            expr = pl.datetime(1899, 12, 30) + pl.duration(seconds=seconds)
        else:
            raise ValueError(f"Unknown datetime source: {self.source!r}")
        if self.as_date:
            expr = expr.dt.date()
        return expr.alias(self.column)

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.with_columns(self._expr()))

    def describe(self) -> str:
        kind = term("date" if self.as_date else "datetime")
        return tr("step.numeric_to_datetime", column=self.column, source=self.source, kind=kind)

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        if self.source in _EPOCH_UNITS:
            body = f"pl.from_epoch(pl.col({c!r}).cast(pl.Int64), time_unit={_EPOCH_UNITS[self.source]!r})"
        else:
            body = (
                f"(pl.datetime(1899, 12, 30) + pl.duration("
                f"seconds=(pl.col({c!r}).cast(pl.Float64) * 86400).round(0).cast(pl.Int64)))"
            )
        if self.as_date:
            body += ".dt.date()"
        return f"{frame_var} = {frame_var}.with_columns({body}.alias({c!r}))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        if self.source in _EPOCH_UNITS:
            call = f"pd.to_datetime({frame_var}[{c!r}], unit={_EPOCH_UNITS[self.source]!r})"
        else:
            call = f"pd.to_datetime({frame_var}[{c!r}], unit='D', origin='1899-12-30')"
        expr = f"{call}.dt.date" if self.as_date else call
        return f"{frame_var}[{c!r}] = {expr}"

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "source": self.source, "as_date": self.as_date}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "NumericToDatetime":
        return cls(
            column=params["column"],
            source=params.get("source", "unix_s"),
            as_date=params.get("as_date", False),
        )


# --------------------------------------------------------------------------------------------
# Free-text theme discovery (embed → UMAP → HDBSCAN)
# --------------------------------------------------------------------------------------------


@register_command
class TextClusterCommand(Command):
    """Cluster the free-text responses in a column into themes.

    Adds the number of the theme (``-1`` = none) as column ``into``. If a ``labels`` map is supplied
    (typically produced by the optional LLM labeller), ``into`` holds the names of the themes and
    ``<into>_no`` their numbers. Without ``into``, as in steps saved by earlier versions, the columns
    are called ``<column>_cluster_id`` and ``<column>_cluster_label``. Other answers form other themes under the same
    numbers, so the labels are only used for the answers they were made for (``labels_for``); when a
    saved pipeline runs on new data, the themes are called "Theme 1", "Theme 2" … instead.

    Only the target text column is materialised for embedding; the cluster ids are merged back with
    a lazy left-join, so every other column of the frame stays lazy. With a fixed random seed the
    clustering is deterministic, so replaying a saved pipeline reproduces the same theme ids.
    """

    type_name: ClassVar[str] = "text_cluster"
    heavy: ClassVar[bool] = True  # embeds + clusters at apply time

    def __init__(
        self,
        column: str,
        min_cluster_size: int = 10,
        model_name: str = DEFAULT_MODEL,
        labels: dict[int, str] | None = None,
        labels_for: str | None = None,
        into: str | None = None,
    ) -> None:
        self.labels_for = labels_for  # recorded on first apply
        self.into = into or None
        self.column = column
        self.min_cluster_size = min_cluster_size
        self.model_name = model_name
        # JSON keys are strings after serialisation; normalise to int cluster ids.
        self.labels = {int(k): v for k, v in labels.items()} if labels else None
        self._n_themes: int | None = None

    @property
    def _number_column(self) -> str:
        if self.into is None:
            return f"{self.column}_cluster_id"
        return f"{self.into}_no" if self.labels else self.into

    @property
    def _name_column(self) -> str:
        return f"{self.column}_cluster_label" if self.into is None else self.into

    def download_bytes(self, dataset: Dataset) -> int:
        return download_bytes(self.model_name)

    def apply(self, dataset: Dataset) -> Dataset:
        if self.into is not None:
            for name in {self._number_column, *([self.into] if self.labels else [])}:
                if name in dataset.columns:  # before minutes of work are wasted
                    raise ValueError(tr("error.duplicate_column", column=name))
        indexed = dataset.frame.with_row_index(_TC_ROW_ID)
        collected = indexed.select([_TC_ROW_ID, self.column]).collect()

        result = cluster_texts(
            collected.get_column(self.column),
            model_name=self.model_name,
            min_cluster_size=self.min_cluster_size,
        )
        self._n_themes = result.n_clusters

        id_col = self._number_column
        data: dict[str, object] = {
            _TC_ROW_ID: collected.get_column(_TC_ROW_ID),
            id_col: pl.Series(id_col, result.cluster_ids, dtype=pl.Int32),
        }
        if self.labels:
            answers = fingerprint(collected.get_column(self.column))
            self.labels_for = self.labels_for or answers
            names, numbered = self._names()
            if answers != self.labels_for:
                names = {-1: names[-1]}
            data[self._name_column] = [
                names.get(cid) or numbered.format(n=cid + 1) for cid in result.cluster_ids
            ]
        additions = pl.DataFrame(data)

        new_frame = indexed.join(additions.lazy(), on=_TC_ROW_ID, how="left").drop(_TC_ROW_ID)
        return dataset.with_frame(new_frame)

    def describe(self) -> str:
        if self._n_themes is None:  # not carried out yet
            return tr("step.text_cluster_plan", column=self.column)
        return tr("step.text_cluster", column=self.column, n=self._n_themes)

    def _names(self) -> tuple[dict[int, str], str]:
        """The labels, including one for "no theme", and the pattern for themes without a label."""
        return {-1: "Uncategorized", **(self.labels or {})}, tr("quality.tc_theme", n="{n}")

    def _label_code(self) -> str:
        """Code computing ``_names`` from ``_txt`` and ``_ids``."""
        names, numbered = self._names()
        code = f"_labels = {names!r}\n"
        if self.labels_for:
            code += (
                f"# The names fit the answers they were made for; other answers form other themes.\n"
                f"import hashlib\n"
                f"if hashlib.sha256('\\n'.join(_txt).encode('utf-8')).hexdigest()[:16] "
                f"!= {self.labels_for!r}:\n"
                f"    _labels = {{-1: _labels[-1]}}\n"
            )
        return code + f"_names = [_labels.get(_id) or {numbered!r}.format(n=_id + 1) for _id in _ids]\n"

    def _cluster_code(self, texts: str) -> str:
        """Code computing ``_ids`` the way :func:`cluster_texts` does (empty answers stay -1)."""
        size = self.min_cluster_size
        return (
            f"# Group the free-text answers in {self.column!r} into themes.\n"
            f"import hdbscan\n"
            f"import umap\n"
            f"from sentence_transformers import SentenceTransformer\n"
            f"_txt = [str(_t or '').strip() for _t in {texts}]\n"
            f"_rows = [_i for _i, _t in enumerate(_txt) if _t]\n"
            f"_ids = [-1] * len(_txt)\n"
            f"if len(_rows) >= {max(size, 3)}:\n"
            f"    _emb = SentenceTransformer({self.model_name!r}).encode("
            f"[_txt[_i] for _i in _rows], normalize_embeddings=True)\n"
            f"    if len(_rows) > 7:\n"
            f"        _emb = umap.UMAP(n_neighbors=min(15, len(_rows) - 1), n_components=5, "
            f"metric='cosine', random_state=42).fit_transform(_emb)\n"
            f"    _found = hdbscan.HDBSCAN(min_cluster_size={size}).fit_predict(_emb)\n"
            f"    for _i, _id in zip(_rows, _found):\n"
            f"        _ids[_i] = int(_id)\n"
        )

    def to_polars(self, frame_var: str = "df") -> str:
        code = self._cluster_code(f"{frame_var}[{self.column!r}].to_list()")
        code += (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.Series({self._number_column!r}, _ids, dtype=pl.Int32))"
        )
        if self.labels:
            code += (
                f"\n{self._label_code()}"
                f"{frame_var} = {frame_var}.with_columns(pl.Series("
                f"{self._name_column!r}, _names))"
            )
        return code

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}[{self.column!r}]"
        code = self._cluster_code(f"{c}.astype('object').where({c}.notna(), None)")
        code += f"{frame_var}[{self._number_column!r}] = _ids"
        if self.labels:
            code += (
                f"\n{self._label_code()}"
                f"{frame_var}[{self._name_column!r}] = _names"
            )
        return code

    def params(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "min_cluster_size": self.min_cluster_size,
            "model_name": self.model_name,
            "labels": self.labels,
            "labels_for": self.labels_for,
            "into": self.into,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "TextClusterCommand":
        return cls(
            column=params["column"],
            min_cluster_size=params.get("min_cluster_size", 10),
            model_name=params.get("model_name", DEFAULT_MODEL),
            labels=params.get("labels"),
            labels_for=params.get("labels_for"),
            into=params.get("into"),
        )
