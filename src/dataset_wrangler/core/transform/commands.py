"""Concrete transformation commands.

This is the MVP command set covering the most common cleaning and reshaping steps. Each command
is small, self-contained, and independently testable. New operations are added by writing one
more class here (or in a sibling module) and decorating it with ``@register_command``.

Every command stays lazy where possible (operating on ``dataset.frame``, a ``LazyFrame``) so the
whole pipeline can run over multi-GB data without materialising intermediate results.
"""

from __future__ import annotations

from typing import Any, ClassVar

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.quality.text_clustering import DEFAULT_MODEL, cluster_texts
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
        return f"Drop column(s): {_cols_repr(self.columns)}"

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
        return f"Rename column(s): {pairs}"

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
        scope = f" on {_cols_repr(self.subset)}" if self.subset else ""
        return f"Drop duplicate rows{scope} (keep={self.keep})"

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
        scope = f" (columns: {_cols_repr(self.columns)})" if self.columns else ""
        return f"Drop {self.axis} with missing values{scope}"

    def to_polars(self, frame_var: str = "df") -> str:
        if self.axis == "columns":
            return f"# drop columns containing nulls\n{frame_var} = {frame_var}[[c for c in {frame_var}.columns if {frame_var}[c].null_count() == 0]]"
        return f"{frame_var} = {frame_var}.drop_nulls(subset={self.columns!r})"

    def to_pandas(self, frame_var: str = "df") -> str:
        axis = 1 if self.axis == "columns" else 0
        subset = f", subset={self.columns!r}" if self.columns and axis == 0 else ""
        return f"{frame_var} = {frame_var}.dropna(axis={axis}{subset})"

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
                return col.fill_null(col.mode().first())
            case "ffill":
                return col.forward_fill()
            case "bfill":
                return col.backward_fill()
            case "interpolate":
                return col.interpolate()
            case _:
                raise ValueError(f"Unknown fill strategy: {self.strategy!r}")

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.with_columns(self._expr().alias(self.column)))

    def describe(self) -> str:
        extra = f" ({self.value!r})" if self.strategy == "constant" else ""
        return f"Fill missing in '{self.column}' using {self.strategy}{extra}"

    def to_polars(self, frame_var: str = "df") -> str:
        mapping = {
            "constant": f"pl.col('{self.column}').fill_null({self.value!r})",
            "median": f"pl.col('{self.column}').fill_null(pl.col('{self.column}').median())",
            "mean": f"pl.col('{self.column}').fill_null(pl.col('{self.column}').mean())",
            "mode": f"pl.col('{self.column}').fill_null(pl.col('{self.column}').mode().first())",
            "ffill": f"pl.col('{self.column}').forward_fill()",
            "bfill": f"pl.col('{self.column}').backward_fill()",
            "interpolate": f"pl.col('{self.column}').interpolate()",
        }
        return f"{frame_var} = {frame_var}.with_columns({mapping[self.strategy]}.alias('{self.column}'))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}['{self.column}']"
        mapping = {
            "constant": f"{c} = {c}.fillna({self.value!r})",
            "median": f"{c} = {c}.fillna({c}.median())",
            "mean": f"{c} = {c}.fillna({c}.mean())",
            "mode": f"{c} = {c}.fillna({c}.mode().iloc[0])",
            "ffill": f"{c} = {c}.ffill()",
            "bfill": f"{c} = {c}.bfill()",
            "interpolate": f"{c} = {c}.interpolate()",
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


# --------------------------------------------------------------------------------------------
# Types & dates
# --------------------------------------------------------------------------------------------


@register_command
class CastType(Command):
    type_name: ClassVar[str] = "cast_type"

    def __init__(self, column: str, to: str, strict: bool = False) -> None:
        self.column = column
        self.to = to
        self.strict = strict

    def _dtype(self) -> pl.DataType:
        key = self.to.lower()
        if key not in _DTYPE_MAP:
            raise ValueError(f"Unsupported target type: {self.to!r}")
        return _DTYPE_MAP[key]

    def apply(self, dataset: Dataset) -> Dataset:
        expr = pl.col(self.column).cast(self._dtype(), strict=self.strict)
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.column)))

    def describe(self) -> str:
        return f"Convert '{self.column}' to {self.to}"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.col('{self.column}').cast(pl.{self._dtype()!r}, strict={self.strict}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        pandas_type = {"int": "Int64", "float": "float64", "string": "string",
                       "bool": "boolean"}.get(self.to.lower(), self.to.lower())
        return f"{frame_var}['{self.column}'] = {frame_var}['{self.column}'].astype('{pandas_type}')"

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "to": self.to, "strict": self.strict}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "CastType":
        return cls(column=params["column"], to=params["to"], strict=params.get("strict", False))


@register_command
class ParseDates(Command):
    """Parse a string column into Date/Datetime, tolerating mixed input formats."""

    type_name: ClassVar[str] = "parse_dates"

    def __init__(self, column: str, fmt: str | None = None, as_date: bool = False) -> None:
        self.column = column
        self.fmt = fmt          # explicit format, or None to infer
        self.as_date = as_date  # True -> Date, False -> Datetime

    def apply(self, dataset: Dataset) -> Dataset:
        col = pl.col(self.column).cast(pl.String)
        if self.as_date:
            expr = col.str.to_date(format=self.fmt, strict=False)
        else:
            expr = col.str.to_datetime(format=self.fmt, strict=False, exact=self.fmt is not None)
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.column)))

    def describe(self) -> str:
        kind = "date" if self.as_date else "datetime"
        fmt = f" using '{self.fmt}'" if self.fmt else " (inferred format)"
        return f"Parse '{self.column}' as {kind}{fmt}"

    def to_polars(self, frame_var: str = "df") -> str:
        conv = "to_date" if self.as_date else "to_datetime"
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.col('{self.column}').cast(pl.String).str.{conv}(format={self.fmt!r}, strict=False))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        fmt = f"format={self.fmt!r}, " if self.fmt else ""
        return (
            f"{frame_var}['{self.column}'] = pd.to_datetime("
            f"{frame_var}['{self.column}'], {fmt}errors='coerce')"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "fmt": self.fmt, "as_date": self.as_date}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "ParseDates":
        return cls(
            column=params["column"], fmt=params.get("fmt"), as_date=params.get("as_date", False)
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
    """

    type_name: ClassVar[str] = "clean_text"
    _OPS = (
        "strip", "lower", "upper", "title", "normalize_unicode", "squeeze_ws",
        "remove_accents", "remove_punctuation", "remove_emoji", "remove_html",
        "remove_urls", "remove_emails",
    )

    def __init__(self, column: str, operations: list[str]) -> None:
        self.column = column
        self.operations = [op for op in operations if op in self._OPS]

    def _expr(self) -> pl.Expr:
        expr = pl.col(self.column).cast(pl.String)
        for op in self.operations:
            match op:
                case "strip":
                    expr = expr.str.strip_chars()
                case "lower":
                    expr = expr.str.to_lowercase()
                case "upper":
                    expr = expr.str.to_uppercase()
                case "title":
                    expr = expr.str.to_titlecase()
                case "normalize_unicode":
                    expr = expr.str.normalize("NFC")
                case "squeeze_ws":
                    expr = expr.str.replace_all(r"\s+", " ")
                case "remove_accents":
                    # Decompose to base char + combining mark, then drop the marks.
                    expr = expr.str.normalize("NFKD").str.replace_all(r"\p{M}", "")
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
        return dataset.with_frame(dataset.frame.with_columns(self._expr().alias(self.column)))

    def describe(self) -> str:
        return f"Clean text in '{self.column}': {', '.join(self.operations)}"

    def to_polars(self, frame_var: str = "df") -> str:
        chain = f"pl.col('{self.column}').cast(pl.String)"
        method = {
            "strip": ".str.strip_chars()",
            "lower": ".str.to_lowercase()",
            "upper": ".str.to_uppercase()",
            "title": ".str.to_titlecase()",
            "normalize_unicode": ".str.normalize('NFC')",
            "squeeze_ws": ".str.replace_all(r'\\s+', ' ')",
            "remove_accents": ".str.normalize('NFKD').str.replace_all(r'\\p{M}', '')",
            "remove_punctuation": ".str.replace_all(r'\\p{P}', '')",
            "remove_emoji": f".str.replace_all(r'{_EMOJI_POLARS}', '')",
            "remove_html": f".str.replace_all(r'{_HTML_RE}', '')",
            "remove_urls": f".str.replace_all(r'{_URL_RE}', '')",
            "remove_emails": f".str.replace_all(r'{_EMAIL_RE}', '')",
        }
        for op in self.operations:
            chain += method[op]
        return f"{frame_var} = {frame_var}.with_columns({chain}.alias('{self.column}'))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}['{self.column}']"
        lines = [f"{c} = {c}.astype('string')"]
        accents = (
            f"{c} = {c}.map(lambda s: ''.join(ch for ch in unicodedata.normalize('NFKD', s) "
            f"if not unicodedata.combining(ch)) if isinstance(s, str) else s)"
        )
        method = {
            "strip": f"{c} = {c}.str.strip()",
            "lower": f"{c} = {c}.str.lower()",
            "upper": f"{c} = {c}.str.upper()",
            "title": f"{c} = {c}.str.title()",
            "normalize_unicode": f"{c} = {c}.map(lambda s: unicodedata.normalize('NFC', s) if isinstance(s, str) else s)",
            "squeeze_ws": f"{c} = {c}.str.replace(r'\\s+', ' ', regex=True)",
            "remove_accents": accents,
            "remove_punctuation": f"{c} = {c}.str.replace(r'[^\\w\\s]', '', regex=True)",
            "remove_emoji": f"{c} = {c}.str.replace(r'{_EMOJI_PY}', '', regex=True)",
            "remove_html": f"{c} = {c}.str.replace(r'{_HTML_RE}', '', regex=True)",
            "remove_urls": f"{c} = {c}.str.replace(r'{_URL_RE}', '', regex=True)",
            "remove_emails": f"{c} = {c}.str.replace(r'{_EMAIL_RE}', '', regex=True)",
        }
        lines += [method[op] for op in self.operations]
        return "\n".join(lines)

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "operations": self.operations}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "CleanText":
        return cls(column=params["column"], operations=params["operations"])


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
        return f"Regex replace in '{self.column}': /{self.pattern}/ → '{self.replacement}'"

    def to_polars(self, frame_var: str = "df") -> str:
        method = "replace_all" if self.all else "replace"
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.col('{self.column}').cast(pl.String)."
            f"str.{method}({self.pattern!r}, {self.replacement!r}).alias('{self.column}'))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var}['{self.column}'] = {frame_var}['{self.column}'].astype('string')."
            f"str.replace({self.pattern!r}, {self.replacement!r}, regex=True)"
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
class FilterRows(Command):
    """Keep rows matching a SQL-style predicate (evaluated lazily via Polars' SQL engine).

    Example predicate: ``age > 35 AND gender = 'F'``. The table is exposed as ``tbl`` inside the
    SQL context, so the generated statement is ``SELECT * FROM tbl WHERE <predicate>``.
    """

    type_name: ClassVar[str] = "filter_rows"

    def __init__(self, predicate: str) -> None:
        self.predicate = predicate

    def apply(self, dataset: Dataset) -> Dataset:
        ctx = pl.SQLContext(tbl=dataset.frame)
        result = ctx.execute(f"SELECT * FROM tbl WHERE {self.predicate}")  # stays lazy
        return dataset.with_frame(result)

    def describe(self) -> str:
        return f"Keep rows where: {self.predicate}"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = pl.SQLContext(tbl={frame_var}.lazy())."
            f"execute(\"SELECT * FROM tbl WHERE {self.predicate}\").collect()"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return f"{frame_var} = {frame_var}.query({self.predicate!r})"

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
        kind = "date" if self.as_date else "datetime"
        return f"Convert '{self.column}' from {self.source} to {kind}"

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        if self.source in _EPOCH_UNITS:
            body = f"pl.from_epoch(pl.col('{c}').cast(pl.Int64), time_unit={_EPOCH_UNITS[self.source]!r})"
        else:
            body = (
                f"(pl.datetime(1899, 12, 30) + pl.duration("
                f"seconds=(pl.col('{c}').cast(pl.Float64) * 86400).round(0).cast(pl.Int64)))"
            )
        if self.as_date:
            body += ".dt.date()"
        return f"{frame_var} = {frame_var}.with_columns({body}.alias('{c}'))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        if self.source in _EPOCH_UNITS:
            call = f"pd.to_datetime({frame_var}['{c}'], unit={_EPOCH_UNITS[self.source]!r})"
        else:
            call = f"pd.to_datetime({frame_var}['{c}'], unit='D', origin='1899-12-30')"
        expr = f"{call}.dt.date" if self.as_date else call
        return f"{frame_var}['{c}'] = {expr}"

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

    Adds an integer ``<column>_cluster_id`` column (``-1`` = uncategorised). If a ``labels`` map is
    supplied (typically produced by the optional LLM labeller), an additional
    ``<column>_cluster_label`` column is added.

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
    ) -> None:
        self.column = column
        self.min_cluster_size = min_cluster_size
        self.model_name = model_name
        # JSON keys are strings after serialisation; normalise to int cluster ids.
        self.labels = {int(k): v for k, v in labels.items()} if labels else None
        self._n_themes: int | None = None

    def apply(self, dataset: Dataset) -> Dataset:
        indexed = dataset.frame.with_row_index(_TC_ROW_ID)
        collected = indexed.select([_TC_ROW_ID, self.column]).collect()

        result = cluster_texts(
            collected.get_column(self.column),
            model_name=self.model_name,
            min_cluster_size=self.min_cluster_size,
        )
        self._n_themes = result.n_clusters

        id_col = f"{self.column}_cluster_id"
        data: dict[str, object] = {
            _TC_ROW_ID: collected.get_column(_TC_ROW_ID),
            id_col: pl.Series(id_col, result.cluster_ids, dtype=pl.Int32),
        }
        if self.labels:
            data[f"{self.column}_cluster_label"] = [
                self.labels.get(cid, "Uncategorized") for cid in result.cluster_ids
            ]
        additions = pl.DataFrame(data)

        new_frame = indexed.join(additions.lazy(), on=_TC_ROW_ID, how="left").drop(_TC_ROW_ID)
        return dataset.with_frame(new_frame)

    def describe(self) -> str:
        n = self._n_themes if self._n_themes is not None else "?"
        return f"Clustered free-text responses in column {self.column} into {n} themes"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"# Theme discovery for free-text column '{self.column}'.\n"
            f"from sentence_transformers import SentenceTransformer\n"
            f"import umap, hdbscan\n"
            f"_txt = {frame_var}['{self.column}'].fill_null('').to_list()\n"
            f"_emb = SentenceTransformer({self.model_name!r}).encode(_txt, normalize_embeddings=True)\n"
            f"_red = umap.UMAP(metric='cosine', random_state=42).fit_transform(_emb)\n"
            f"_ids = hdbscan.HDBSCAN(min_cluster_size={self.min_cluster_size})"
            f".fit_predict(_red)\n"
            f"{frame_var} = {frame_var}.with_columns("
            f"pl.Series('{self.column}_cluster_id', _ids))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"# Theme discovery for free-text column '{self.column}'.\n"
            f"from sentence_transformers import SentenceTransformer\n"
            f"import umap, hdbscan\n"
            f"_emb = SentenceTransformer({self.model_name!r})"
            f".encode({frame_var}['{self.column}'].fillna('').tolist(), normalize_embeddings=True)\n"
            f"_red = umap.UMAP(metric='cosine', random_state=42).fit_transform(_emb)\n"
            f"{frame_var}['{self.column}_cluster_id'] = "
            f"hdbscan.HDBSCAN(min_cluster_size={self.min_cluster_size}).fit_predict(_red)"
        )

    def params(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "min_cluster_size": self.min_cluster_size,
            "model_name": self.model_name,
            "labels": self.labels,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "TextClusterCommand":
        return cls(
            column=params["column"],
            min_cluster_size=params.get("min_cluster_size", 10),
            model_name=params.get("model_name", DEFAULT_MODEL),
            labels=params.get("labels"),
        )
