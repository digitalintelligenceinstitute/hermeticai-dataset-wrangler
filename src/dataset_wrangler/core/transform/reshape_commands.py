"""Reshaping and encoding commands: split/merge, pivot/unpivot, group-by, bin, one-hot, label.

These change the *shape* of the table more dramatically than the cleaning commands, but they follow
the same :class:`Command` contract (apply / describe / codegen / serialise), so undo/redo, history,
pipeline export and AI proposals all work unchanged. Operations that Polars only offers eagerly
(pivot, one-hot) collect the frame; the rest stay lazy.
"""

from __future__ import annotations

from typing import Any, ClassVar

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.transform.base import Command, register_command

# Group-by aggregation functions -> whether they map to an Expr method of the same name.
_AGG_FUNCS = ("sum", "mean", "median", "min", "max", "std", "count", "n_unique", "first", "last")
# Beyond this many distinct values a column is an identifier, and labelling its codes is pointless.
_MAX_LABELLED_CODES = 1000


def _require_numeric(dataset: Dataset, column: str) -> None:
    dtype = dataset.dtype_of(column)
    if not dtype.is_numeric():
        raise ValueError(tr("error.not_numeric", column=column, dtype=dtype))


# --------------------------------------------------------------------------------------------
# Split / merge columns
# --------------------------------------------------------------------------------------------


@register_command
class SplitColumn(Command):
    """Split a string column into several by a delimiter (``into`` names the new columns)."""

    type_name: ClassVar[str] = "split_column"

    def __init__(self, column: str, delimiter: str, into: list[str],
                 drop_original: bool = False) -> None:
        self.column = column
        self.delimiter = delimiter
        self.into = list(into)
        self.drop_original = drop_original

    def apply(self, dataset: Dataset) -> Dataset:
        parts = pl.col(self.column).cast(pl.String).str.split(self.delimiter)
        exprs = [parts.list.get(i, null_on_oob=True).alias(name) for i, name in enumerate(self.into)]
        frame = dataset.frame.with_columns(exprs)
        if self.drop_original:
            frame = frame.drop(self.column)
        return dataset.with_frame(frame)

    def describe(self) -> str:
        return tr("step.split_column", column=self.column, delimiter=repr(self.delimiter),
                  into=", ".join(self.into))

    def to_polars(self, frame_var: str = "df") -> str:
        gets = ", ".join(
            f"pl.col({self.column!r}).cast(pl.String).str.split({self.delimiter!r})"
            f".list.get({i}, null_on_oob=True).alias({name!r})"
            for i, name in enumerate(self.into)
        )
        code = f"{frame_var} = {frame_var}.with_columns({gets})"
        if self.drop_original:
            code += f"\n{frame_var} = {frame_var}.drop({self.column!r})"
        return code

    def to_pandas(self, frame_var: str = "df") -> str:
        lines = [
            f"_parts = {frame_var}[{self.column!r}].astype('string').str.split({self.delimiter!r}, regex=False)"
        ]
        for i, name in enumerate(self.into):
            lines.append(f"{frame_var}[{name!r}] = _parts.str[{i}]")
        if self.drop_original:
            lines.append(f"{frame_var} = {frame_var}.drop(columns=[{self.column!r}])")
        return "\n".join(lines)

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "delimiter": self.delimiter, "into": self.into,
                "drop_original": self.drop_original}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "SplitColumn":
        return cls(params["column"], params["delimiter"], params["into"],
                   params.get("drop_original", False))


@register_command
class MergeColumns(Command):
    """Concatenate several columns into one, separated by ``separator``."""

    type_name: ClassVar[str] = "merge_columns"

    def __init__(self, columns: list[str], into: str, separator: str = " ",
                 drop_originals: bool = False) -> None:
        self.columns = list(columns)
        self.into = into
        self.separator = separator
        self.drop_originals = drop_originals

    def apply(self, dataset: Dataset) -> Dataset:
        expr = pl.concat_str(
            [pl.col(c).cast(pl.String) for c in self.columns],
            separator=self.separator, ignore_nulls=True,
        ).alias(self.into)
        frame = dataset.frame.with_columns(expr)
        if self.drop_originals:
            frame = frame.drop([c for c in self.columns if c != self.into])
        return dataset.with_frame(frame)

    def describe(self) -> str:
        return tr("step.merge_columns", columns=", ".join(self.columns), into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        cols = ", ".join(f"pl.col({c!r}).cast(pl.String)" for c in self.columns)
        code = (
            f"{frame_var} = {frame_var}.with_columns(pl.concat_str([{cols}], "
            f"separator={self.separator!r}, ignore_nulls=True).alias({self.into!r}))"
        )
        if self.drop_originals:
            drop = [c for c in self.columns if c != self.into]
            code += f"\n{frame_var} = {frame_var}.drop({drop!r})"
        return code

    def to_pandas(self, frame_var: str = "df") -> str:
        code = (
            f"{frame_var}[{self.into!r}] = {frame_var}[{self.columns!r}].astype('string')"
            f".apply(lambda r: {self.separator!r}.join(r.dropna()), axis=1)"
        )
        if self.drop_originals:
            drop = [c for c in self.columns if c != self.into]
            code += f"\n{frame_var} = {frame_var}.drop(columns={drop!r})"
        return code

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns, "into": self.into, "separator": self.separator,
                "drop_originals": self.drop_originals}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "MergeColumns":
        return cls(params["columns"], params["into"], params.get("separator", " "),
                   params.get("drop_originals", False))


# --------------------------------------------------------------------------------------------
# Pivot / unpivot
# --------------------------------------------------------------------------------------------


@register_command
class Pivot(Command):
    """Wide reshape: spread the values of ``on`` into columns (Polars pivot; eager)."""

    type_name: ClassVar[str] = "pivot"
    rebuilds: ClassVar[bool] = True

    def __init__(self, index: list[str], on: str, values: str,
                 aggregate: str = "first") -> None:
        self.index = list(index)
        self.on = on
        self.values = values
        self.aggregate = aggregate

    def apply(self, dataset: Dataset) -> Dataset:
        wide = dataset.collect().pivot(
            self.on, index=self.index, values=self.values, aggregate_function=self.aggregate
        )
        return dataset.with_frame(wide)

    def describe(self) -> str:
        return tr("step.pivot", on=self.on, values=self.values, aggregate=term(self.aggregate))

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.pivot({self.on!r}, index={self.index!r}, "
            f"values={self.values!r}, aggregate_function={self.aggregate!r})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        func = {"len": "size"}.get(self.aggregate, self.aggregate)
        return (
            f"{frame_var} = {frame_var}.pivot_table(index={self.index!r}, columns={self.on!r}, "
            f"values={self.values!r}, aggfunc={func!r}, sort=False)"
            f".reset_index().rename_axis(columns=None)"
        )

    def params(self) -> dict[str, Any]:
        return {"index": self.index, "on": self.on, "values": self.values,
                "aggregate": self.aggregate}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Pivot":
        return cls(params["index"], params["on"], params["values"],
                   params.get("aggregate", "first"))


@register_command
class Unpivot(Command):
    """Long reshape (melt): keep ``index`` columns, stack ``on`` columns into name/value pairs."""

    type_name: ClassVar[str] = "unpivot"
    rebuilds: ClassVar[bool] = True

    def __init__(self, index: list[str], on: list[str] | None = None,
                 variable_name: str = "variable", value_name: str = "value") -> None:
        self.index = list(index)
        self.on = list(on) if on else None
        self.variable_name = variable_name
        self.value_name = value_name

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(
            dataset.frame.unpivot(
                on=self.on, index=self.index,
                variable_name=self.variable_name, value_name=self.value_name,
            )
        )

    def describe(self) -> str:
        return tr("step.unpivot", index=", ".join(self.index))

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.unpivot(on={self.on!r}, index={self.index!r}, "
            f"variable_name={self.variable_name!r}, value_name={self.value_name!r})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        value_vars = f", value_vars={self.on!r}" if self.on else ""
        return (
            f"{frame_var} = {frame_var}.melt(id_vars={self.index!r}{value_vars}, "
            f"var_name={self.variable_name!r}, value_name={self.value_name!r})"
        )

    def params(self) -> dict[str, Any]:
        return {"index": self.index, "on": self.on, "variable_name": self.variable_name,
                "value_name": self.value_name}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Unpivot":
        return cls(params["index"], params.get("on"),
                   params.get("variable_name", "variable"), params.get("value_name", "value"))


# --------------------------------------------------------------------------------------------
# Group-by aggregate
# --------------------------------------------------------------------------------------------


@register_command
class GroupByAggregate(Command):
    """Group by ``by`` and aggregate other columns.

    ``aggregations`` is a list of ``{"column": str, "func": str, "alias": str?}``; ``func`` is one
    of sum/mean/median/min/max/std/count/n_unique/first/last.
    """

    type_name: ClassVar[str] = "group_by_aggregate"
    rebuilds: ClassVar[bool] = True

    def __init__(self, by: list[str], aggregations: list[dict[str, str]]) -> None:
        self.by = list(by)
        self.aggregations = list(aggregations)

    def _agg_exprs(self) -> list[pl.Expr]:
        exprs = []
        for agg in self.aggregations:
            column, func = agg["column"], agg["func"]
            if func not in _AGG_FUNCS:
                raise ValueError(f"Unsupported aggregation: {func!r}")
            alias = agg.get("alias") or f"{column}_{func}"
            exprs.append(getattr(pl.col(column), func)().alias(alias))
        return exprs

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(
            dataset.frame.group_by(self.by, maintain_order=True).agg(self._agg_exprs())
        )

    def describe(self) -> str:
        aggs = ", ".join(f"{term(a['func'])}({a['column']})" for a in self.aggregations)
        return tr("step.group_by", by=", ".join(self.by), aggregations=aggs)

    @staticmethod
    def _alias(agg: dict[str, str]) -> str:
        return agg.get("alias") or f"{agg['column']}_{agg['func']}"

    def to_polars(self, frame_var: str = "df") -> str:
        parts = []
        for a in self.aggregations:
            alias = self._alias(a)
            parts.append(f"pl.col({a['column']!r}).{a['func']}().alias({alias!r})")
        exprs = ", ".join(parts)
        return (
            f"{frame_var} = {frame_var}.group_by({self.by!r}, maintain_order=True).agg({exprs})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        # pandas skips missing values for first/last and drops groups whose key is missing; the app
        # does neither, so both are spelled out here.
        special = {
            "n_unique": "lambda s: s.nunique(dropna=False)",
            "first": "lambda s: s.iloc[0]",
            "last": "lambda s: s.iloc[-1]",
        }
        named = ", ".join(
            f"{self._alias(a)!r}: ({a['column']!r}, {special.get(a['func'], repr(a['func']))})"
            for a in self.aggregations
        )
        return (
            f"{frame_var} = {frame_var}.groupby({self.by!r}, as_index=False, sort=False, "
            f"dropna=False).agg(**{{{named}}})"
        )

    def params(self) -> dict[str, Any]:
        return {"by": self.by, "aggregations": self.aggregations}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "GroupByAggregate":
        return cls(params["by"], params["aggregations"])


# --------------------------------------------------------------------------------------------
# Binning
# --------------------------------------------------------------------------------------------


@register_command
class Bin(Command):
    """Discretise a numeric column into bins.

    Methods: ``width`` (equal-width, ``bins`` count), ``quantile`` (equal-frequency, ``bins``
    count), ``custom`` (explicit interior ``breaks``). Result goes to ``into`` (default replaces).
    """

    type_name: ClassVar[str] = "bin"

    def __init__(self, column: str, method: str = "width", bins: int = 4,
                 breaks: list[float] | None = None, labels: list[str] | None = None,
                 into: str | None = None) -> None:
        self.column = column
        self.method = method
        self.bins = bins
        self.breaks = list(breaks) if breaks else None
        self.labels = list(labels) if labels else None
        self.into = into or column

    def _width_breaks(self, dataset: Dataset) -> list[float]:
        lo, hi = dataset.frame.select(
            pl.col(self.column).min().alias("lo"), pl.col(self.column).max().alias("hi")
        ).collect().row(0)
        if lo is None or lo == hi:
            raise ValueError(tr("error.bin_constant", column=self.column))
        step = (hi - lo) / self.bins
        return [lo + step * i for i in range(1, self.bins)]

    def apply(self, dataset: Dataset) -> Dataset:
        _require_numeric(dataset, self.column)
        col = pl.col(self.column)
        if self.method == "quantile":
            expr = col.qcut(self.bins, labels=self.labels, allow_duplicates=True)
        elif self.method == "custom":
            expr = col.cut(self.breaks or [], labels=self.labels)
        else:  # width
            expr = col.cut(self._width_breaks(dataset), labels=self.labels)
        return dataset.with_frame(
            dataset.frame.with_columns(expr.cast(pl.String).alias(self.into))
        )

    def describe(self) -> str:
        return tr("step.bin", column=self.column, method=term(self.method), bins=self.bins,
                  into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        if self.method == "quantile":
            expr = f"pl.col({c!r}).qcut({self.bins}, labels={self.labels!r}, allow_duplicates=True)"
        elif self.method == "custom":
            expr = f"pl.col({c!r}).cut({self.breaks!r}, labels={self.labels!r})"
        else:
            expr = (
                f"pl.col({c!r}).cut([\n    # equal-width interior breaks computed from min/max\n"
                f"    {frame_var}[{c!r}].min() + (({frame_var}[{c!r}].max()-{frame_var}[{c!r}].min())"
                f"/{self.bins})*i for i in range(1, {self.bins})], labels={self.labels!r})"
            )
        return f"{frame_var} = {frame_var}.with_columns({expr}.cast(pl.String).alias({self.into!r}))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}[{self.column!r}]"
        if self.method == "quantile":
            edges = f"{c}.quantile([i / {self.bins} for i in range(1, {self.bins})]).tolist()"
        elif self.method == "custom":
            edges = repr(self.breaks or [])
        else:
            edges = (
                f"[{c}.min() + ({c}.max() - {c}.min()) / {self.bins} * i "
                f"for i in range(1, {self.bins})]"
            )
        # Open-ended outer bins, like the app: a value beyond the breaks still lands in a bin.
        return (
            f"_edges = [float('-inf'), *sorted(set({edges})), float('inf')]\n"
            f"{frame_var}[{self.into!r}] = pd.cut({c}, bins=_edges, labels={self.labels!r})"
            f".astype('string')"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "method": self.method, "bins": self.bins,
                "breaks": self.breaks, "labels": self.labels, "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Bin":
        return cls(params["column"], params.get("method", "width"), params.get("bins", 4),
                   params.get("breaks"), params.get("labels"), params.get("into"))


# --------------------------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------------------------


@register_command
class OneHotEncode(Command):
    """One-hot (dummy) encode a categorical column (Polars ``to_dummies``; eager)."""

    type_name: ClassVar[str] = "one_hot_encode"

    def __init__(self, column: str, drop_first: bool = False, separator: str = "_") -> None:
        self.column = column
        self.drop_first = drop_first
        self.separator = separator

    def apply(self, dataset: Dataset) -> Dataset:
        frame = dataset.collect().to_dummies(
            columns=[self.column], separator=self.separator, drop_first=self.drop_first
        )
        return dataset.with_frame(frame)

    def describe(self) -> str:
        first = tr("step.drop_first") if self.drop_first else ""
        return tr("step.one_hot", column=self.column) + first

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.to_dummies(columns=[{self.column!r}], "
            f"separator={self.separator!r}, drop_first={self.drop_first})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        c = f"{frame_var}[{self.column!r}]"
        return (
            f"if {c}.isna().any():  # missing answers get a column of their own\n"
            f"    {c} = {c}.astype('object').where({c}.notna(), 'null')\n"
            f"{frame_var} = pd.get_dummies({frame_var}, columns=[{self.column!r}], "
            f"prefix_sep={self.separator!r}, drop_first={self.drop_first}, dtype='uint8')"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "drop_first": self.drop_first, "separator": self.separator}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "OneHotEncode":
        return cls(params["column"], params.get("drop_first", False), params.get("separator", "_"))


@register_command
class LabelEncode(Command):
    """Encode a categorical column as integer codes 0, 1, 2… in alphabetical (or numeric) order.

    The code for a value depends only on the values present in the column, so the same data always
    gets the same codes. What each code means is kept as value labels on the new column, which the
    codebook and the SPSS/Stata export pick up. Missing stays missing.
    """

    type_name: ClassVar[str] = "label_encode"

    def __init__(self, column: str, into: str | None = None) -> None:
        self.column = column
        self.into = into or column

    def apply(self, dataset: Dataset) -> Dataset:
        col = pl.col(self.column)
        if not (dataset.dtype_of(self.column).is_numeric()
                or dataset.dtype_of(self.column).is_temporal()):
            col = col.cast(pl.String)
        values = (
            dataset.frame.select(col.drop_nulls().unique().sort())
            .head(_MAX_LABELLED_CODES + 1).collect().to_series().to_list()
        )
        result = dataset.with_frame(
            dataset.frame.with_columns((col.rank("dense").cast(pl.Int64) - 1).alias(self.into))
        )
        if len(values) > _MAX_LABELLED_CODES:
            return result  # an identifier rather than a category: labels would be noise
        known = dataset.value_labels.get(self.column, {})
        return result.with_labels(
            self.into,
            variable_label=dataset.variable_labels.get(self.column),
            value_labels={code: known.get(v, str(v)) for code, v in enumerate(values)},
        )

    def describe(self) -> str:
        return tr("step.label_encode", column=self.column, into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"(pl.col({self.column!r}).rank('dense').cast(pl.Int64) - 1).alias({self.into!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"_codes = {frame_var}[{self.column!r}].astype('category').cat.codes.astype('Int64')\n"
            f"{frame_var}[{self.into!r}] = _codes.where(_codes >= 0)"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "LabelEncode":
        return cls(params["column"], params.get("into"))


# --------------------------------------------------------------------------------------------
# Scaling & ranking
# --------------------------------------------------------------------------------------------


@register_command
class Normalize(Command):
    """Min–max scale a numeric column to ``feature_range`` (default [0, 1]).

    Bounds are recomputed from the data at apply time, so the scaling is reproducible on a new
    data version. Result goes to ``into`` (default replaces the column).
    """

    type_name: ClassVar[str] = "normalize"

    def __init__(self, column: str, feature_range: tuple[float, float] = (0.0, 1.0),
                 into: str | None = None) -> None:
        self.column = column
        self.feature_range = (float(feature_range[0]), float(feature_range[1]))
        self.into = into or column

    def _expr(self) -> pl.Expr:
        lo, hi = self.feature_range
        col = pl.col(self.column)
        span = col.max() - col.min()
        # A constant column has no spread; map it to the lower bound instead of dividing by zero.
        unit = (col - col.min()) / pl.when(span == 0).then(1).otherwise(span)
        return (unit * (hi - lo) + lo).alias(self.into)

    def apply(self, dataset: Dataset) -> Dataset:
        _require_numeric(dataset, self.column)
        return dataset.with_frame(dataset.frame.with_columns(self._expr()))

    def describe(self) -> str:
        lo, hi = self.feature_range
        return tr("step.normalize", column=self.column, lo=f"{lo:g}", hi=f"{hi:g}", into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        lo, hi = self.feature_range
        c = self.column
        pre = (
            f"_mn = {frame_var}.select(pl.col({c!r}).min()).item()\n"
            f"_mx = {frame_var}.select(pl.col({c!r}).max()).item()"
        )
        body = (
            f"{frame_var} = {frame_var}.with_columns("
            f"(((pl.col({c!r}) - _mn) / ((_mx - _mn) or 1)) * ({hi} - {lo}) + {lo})"
            f".alias({self.into!r}))"
        )
        return pre + "\n" + body

    def to_pandas(self, frame_var: str = "df") -> str:
        lo, hi = self.feature_range
        c = self.column
        return (
            f"_mn, _mx = {frame_var}[{c!r}].min(), {frame_var}[{c!r}].max()\n"
            f"{frame_var}[{self.into!r}] = "
            f"(({frame_var}[{c!r}] - _mn) / ((_mx - _mn) or 1)) * ({hi} - {lo}) + {lo}"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "feature_range": list(self.feature_range), "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Normalize":
        fr = params.get("feature_range", [0.0, 1.0])
        return cls(params["column"], (fr[0], fr[1]), params.get("into"))


@register_command
class Standardize(Command):
    """Standardise a numeric column to z-scores: ``(x − mean) / std``."""

    type_name: ClassVar[str] = "standardize"

    def __init__(self, column: str, into: str | None = None) -> None:
        self.column = column
        self.into = into or column

    def _expr(self) -> pl.Expr:
        col = pl.col(self.column)
        spread = pl.when(col.std() == 0).then(1.0).otherwise(col.std())
        return ((col - col.mean()) / spread).alias(self.into)

    def apply(self, dataset: Dataset) -> Dataset:
        _require_numeric(dataset, self.column)
        return dataset.with_frame(dataset.frame.with_columns(self._expr()))

    def describe(self) -> str:
        return tr("step.standardize", column=self.column, into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        return (
            f"_m = {frame_var}.select(pl.col({c!r}).mean()).item()\n"
            f"_s = {frame_var}.select(pl.col({c!r}).std()).item()\n"
            f"{frame_var} = {frame_var}.with_columns("
            f"((pl.col({c!r}) - _m) / (_s or 1)).alias({self.into!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        return (
            f"{frame_var}[{self.into!r}] = "
            f"({frame_var}[{c!r}] - {frame_var}[{c!r}].mean()) / ({frame_var}[{c!r}].std() or 1)"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Standardize":
        return cls(params["column"], params.get("into"))


@register_command
class Rank(Command):
    """Rank the values of a column.

    ``method`` is one of average / min / max / dense / ordinal. ``descending`` ranks the largest
    value first. Result goes to ``into`` (default ``<column>_rank``).
    """

    type_name: ClassVar[str] = "rank"
    _METHODS = ("average", "min", "max", "dense", "ordinal")

    def __init__(self, column: str, method: str = "average", descending: bool = False,
                 into: str | None = None) -> None:
        self.column = column
        self.method = method if method in self._METHODS else "average"
        self.descending = descending
        self.into = into or f"{column}_rank"

    def apply(self, dataset: Dataset) -> Dataset:
        expr = pl.col(self.column).rank(method=self.method, descending=self.descending)
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.into)))

    def describe(self) -> str:
        order = term("desc" if self.descending else "asc")
        return tr("step.rank", column=self.column, method=term(self.method), order=order,
                  into=self.into)

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns(pl.col({self.column!r})"
            f".rank(method={self.method!r}, descending={self.descending}).alias({self.into!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        # pandas has no 'ordinal'; its 'first' method is the equivalent (ties broken by order).
        method = "first" if self.method == "ordinal" else self.method
        return (
            f"{frame_var}[{self.into!r}] = {frame_var}[{self.column!r}]"
            f".rank(method={method!r}, ascending={not self.descending})"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "method": self.method,
                "descending": self.descending, "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Rank":
        return cls(params["column"], params.get("method", "average"),
                   params.get("descending", False), params.get("into"))
