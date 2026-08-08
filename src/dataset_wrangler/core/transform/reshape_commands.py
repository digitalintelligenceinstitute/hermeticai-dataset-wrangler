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
from dataset_wrangler.core.transform.base import Command, register_command

# Group-by aggregation functions -> whether they map to an Expr method of the same name.
_AGG_FUNCS = ("sum", "mean", "median", "min", "max", "std", "count", "n_unique", "first", "last")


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
        return f"Split '{self.column}' by {self.delimiter!r} → {', '.join(self.into)}"

    def to_polars(self, frame_var: str = "df") -> str:
        gets = ", ".join(
            f"pl.col('{self.column}').cast(pl.String).str.split({self.delimiter!r})"
            f".list.get({i}, null_on_oob=True).alias('{name}')"
            for i, name in enumerate(self.into)
        )
        code = f"{frame_var} = {frame_var}.with_columns({gets})"
        if self.drop_original:
            code += f"\n{frame_var} = {frame_var}.drop('{self.column}')"
        return code

    def to_pandas(self, frame_var: str = "df") -> str:
        lines = [
            f"_parts = {frame_var}['{self.column}'].astype('string').str.split({self.delimiter!r})"
        ]
        for i, name in enumerate(self.into):
            lines.append(f"{frame_var}['{name}'] = _parts.str[{i}]")
        if self.drop_original:
            lines.append(f"{frame_var} = {frame_var}.drop(columns=['{self.column}'])")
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
        return f"Merge {', '.join(self.columns)} → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        cols = ", ".join(f"pl.col('{c}').cast(pl.String)" for c in self.columns)
        code = (
            f"{frame_var} = {frame_var}.with_columns(pl.concat_str([{cols}], "
            f"separator={self.separator!r}, ignore_nulls=True).alias('{self.into}'))"
        )
        if self.drop_originals:
            drop = [c for c in self.columns if c != self.into]
            code += f"\n{frame_var} = {frame_var}.drop({drop!r})"
        return code

    def to_pandas(self, frame_var: str = "df") -> str:
        code = (
            f"{frame_var}['{self.into}'] = {frame_var}[{self.columns!r}].astype('string')"
            f".agg({self.separator!r}.join, axis=1)"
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
        return f"Pivot on '{self.on}' (values '{self.values}', agg {self.aggregate})"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.pivot('{self.on}', index={self.index!r}, "
            f"values='{self.values}', aggregate_function={self.aggregate!r})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.pivot_table(index={self.index!r}, columns='{self.on}', "
            f"values='{self.values}', aggfunc={self.aggregate!r}).reset_index()"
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
        return f"Unpivot to long form (id: {', '.join(self.index)})"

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
        aggs = ", ".join(f"{a['func']}({a['column']})" for a in self.aggregations)
        return f"Group by {', '.join(self.by)} → {aggs}"

    @staticmethod
    def _alias(agg: dict[str, str]) -> str:
        return agg.get("alias") or f"{agg['column']}_{agg['func']}"

    def to_polars(self, frame_var: str = "df") -> str:
        parts = []
        for a in self.aggregations:
            alias = self._alias(a)
            parts.append(f"pl.col('{a['column']}').{a['func']}().alias('{alias}')")
        exprs = ", ".join(parts)
        return (
            f"{frame_var} = {frame_var}.group_by({self.by!r}, maintain_order=True).agg({exprs})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        parts = []
        for a in self.aggregations:
            pandas_func = "size" if a["func"] == "count" else a["func"]
            parts.append(f"{self._alias(a)}=('{a['column']}', {pandas_func!r})")
        named = ", ".join(parts)
        return f"{frame_var} = {frame_var}.groupby({self.by!r}, as_index=False).agg({named})"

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
        step = (hi - lo) / self.bins
        return [lo + step * i for i in range(1, self.bins)]

    def apply(self, dataset: Dataset) -> Dataset:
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
        return f"Bin '{self.column}' ({self.method}, {self.bins} bins) → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        if self.method == "quantile":
            expr = f"pl.col('{c}').qcut({self.bins}, labels={self.labels!r}, allow_duplicates=True)"
        elif self.method == "custom":
            expr = f"pl.col('{c}').cut({self.breaks!r}, labels={self.labels!r})"
        else:
            expr = (
                f"pl.col('{c}').cut([\n    # equal-width interior breaks computed from min/max\n"
                f"    {frame_var}['{c}'].min() + (({frame_var}['{c}'].max()-{frame_var}['{c}'].min())"
                f"/{self.bins})*i for i in range(1, {self.bins})], labels={self.labels!r})"
            )
        return f"{frame_var} = {frame_var}.with_columns({expr}.cast(pl.String).alias('{self.into}'))"

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        if self.method == "quantile":
            call = f"pd.qcut({frame_var}['{c}'], q={self.bins}, labels={self.labels}, duplicates='drop')"
        elif self.method == "custom":
            call = f"pd.cut({frame_var}['{c}'], bins={self.breaks!r}, labels={self.labels})"
        else:
            call = f"pd.cut({frame_var}['{c}'], bins={self.bins}, labels={self.labels})"
        return f"{frame_var}['{self.into}'] = {call}.astype('string')"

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
        return f"One-hot encode '{self.column}'" + (" (drop first)" if self.drop_first else "")

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.to_dummies(columns=['{self.column}'], "
            f"separator={self.separator!r}, drop_first={self.drop_first})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = pd.get_dummies({frame_var}, columns=['{self.column}'], "
            f"prefix_sep={self.separator!r}, drop_first={self.drop_first})"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "drop_first": self.drop_first, "separator": self.separator}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "OneHotEncode":
        return cls(params["column"], params.get("drop_first", False), params.get("separator", "_"))


@register_command
class LabelEncode(Command):
    """Encode a categorical column as integer codes (0-based), into ``into`` (default replaces)."""

    type_name: ClassVar[str] = "label_encode"

    def __init__(self, column: str, into: str | None = None) -> None:
        self.column = column
        self.into = into or column

    def apply(self, dataset: Dataset) -> Dataset:
        expr = pl.col(self.column).cast(pl.String).cast(pl.Categorical).to_physical().alias(self.into)
        return dataset.with_frame(dataset.frame.with_columns(expr))

    def describe(self) -> str:
        return f"Label-encode '{self.column}' → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns(pl.col('{self.column}').cast(pl.String)"
            f".cast(pl.Categorical).to_physical().alias('{self.into}'))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var}['{self.into}'] = {frame_var}['{self.column}'].astype('category').cat.codes"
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
        unit = (col - col.min()) / (col.max() - col.min())
        return (unit * (hi - lo) + lo).alias(self.into)

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.with_columns(self._expr()))

    def describe(self) -> str:
        lo, hi = self.feature_range
        return f"Normalize '{self.column}' to [{lo:g}, {hi:g}] → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        lo, hi = self.feature_range
        c = self.column
        pre = (
            f"_mn = {frame_var}.select(pl.col('{c}').min()).item()\n"
            f"_mx = {frame_var}.select(pl.col('{c}').max()).item()"
        )
        body = (
            f"{frame_var} = {frame_var}.with_columns("
            f"(((pl.col('{c}') - _mn) / (_mx - _mn)) * ({hi} - {lo}) + {lo}).alias('{self.into}'))"
        )
        return pre + "\n" + body

    def to_pandas(self, frame_var: str = "df") -> str:
        lo, hi = self.feature_range
        c = self.column
        return (
            f"_mn, _mx = {frame_var}['{c}'].min(), {frame_var}['{c}'].max()\n"
            f"{frame_var}['{self.into}'] = "
            f"(({frame_var}['{c}'] - _mn) / (_mx - _mn)) * ({hi} - {lo}) + {lo}"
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
        return ((col - col.mean()) / col.std()).alias(self.into)

    def apply(self, dataset: Dataset) -> Dataset:
        return dataset.with_frame(dataset.frame.with_columns(self._expr()))

    def describe(self) -> str:
        return f"Standardize '{self.column}' (z-score) → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        return (
            f"_m = {frame_var}.select(pl.col('{c}').mean()).item()\n"
            f"_s = {frame_var}.select(pl.col('{c}').std()).item()\n"
            f"{frame_var} = {frame_var}.with_columns((( pl.col('{c}') - _m) / _s).alias('{self.into}'))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        return (
            f"{frame_var}['{self.into}'] = "
            f"({frame_var}['{c}'] - {frame_var}['{c}'].mean()) / {frame_var}['{c}'].std()"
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
        order = "desc" if self.descending else "asc"
        return f"Rank '{self.column}' ({self.method}, {order}) → '{self.into}'"

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns(pl.col('{self.column}')"
            f".rank(method={self.method!r}, descending={self.descending}).alias('{self.into}'))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        # pandas has no 'ordinal'; its 'first' method is the equivalent (ties broken by order).
        method = "first" if self.method == "ordinal" else self.method
        return (
            f"{frame_var}['{self.into}'] = {frame_var}['{self.column}']"
            f".rank(method={method!r}, ascending={not self.descending})"
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "method": self.method,
                "descending": self.descending, "into": self.into}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "Rank":
        return cls(params["column"], params.get("method", "average"),
                   params.get("descending", False), params.get("into"))
