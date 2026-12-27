"""Commands that act on quality findings: outlier handling and value remapping.

Kept in a separate module from the core cleaning commands to keep each file focused. Both are
registered via the ``@register_command`` decorator when :mod:`dataset_wrangler.core.transform` is
imported.
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.quality.outliers import (
    BOUNDED_METHODS,
    DEFAULT_MAX_ROWS,
    _bounded_mask_expr,
    _bounds_exprs,
    outlier_mask,
)
from dataset_wrangler.core.transform.base import Command, register_command

# Actions HandleOutliers can take on detected rows.
OUTLIER_ACTIONS = ("remove", "null", "clip", "flag")


@register_command
class HandleOutliers(Command):
    """Detect outliers in a numeric column and act on them.

    Actions:
      * ``remove`` — drop outlier rows (nulls are kept).
      * ``null`` — set outlier values to null (keeps the rows).
      * ``clip`` — winsorise to the bounds (bounded methods only).
      * ``flag`` — add a boolean ``<column>__outlier`` column, changing no data.

    Bounds are recomputed from the data at apply time, so a saved pipeline stays valid on new data.
    """

    type_name: ClassVar[str] = "handle_outliers"

    def __init__(
        self,
        column: str,
        method: str = "iqr",
        action: str = "flag",
        *,
        k: float = 1.5,
        z_threshold: float = 3.0,
        contamination: float | str = "auto",
    ) -> None:
        if action not in OUTLIER_ACTIONS:
            raise ValueError(f"Unknown outlier action: {action!r}")
        self.column = column
        self.method = method
        self.action = action
        self.k = k
        self.z_threshold = z_threshold
        self.contamination = contamination

    # -- apply ----------------------------------------------------------------------------

    def apply(self, dataset: Dataset) -> Dataset:
        if self.method in BOUNDED_METHODS:
            return self._apply_bounded(dataset)
        return self._apply_isolation_forest(dataset)

    def _apply_bounded(self, dataset: Dataset) -> Dataset:
        lower, upper = _bounds_exprs(self.column, self.method, self.k, self.z_threshold)
        mask = _bounded_mask_expr(self.column, lower, upper)
        col = pl.col(self.column)
        frame = dataset.frame
        if self.action == "remove":
            return dataset.with_frame(frame.filter(~mask))
        if self.action == "null":
            return dataset.with_frame(
                frame.with_columns(pl.when(mask).then(None).otherwise(col).alias(self.column))
            )
        if self.action == "clip":
            return dataset.with_frame(frame.with_columns(col.clip(lower, upper).alias(self.column)))
        # flag
        return dataset.with_frame(
            frame.with_columns(mask.fill_null(False).alias(f"{self.column}__outlier"))
        )

    def _apply_isolation_forest(self, dataset: Dataset) -> Dataset:
        if self.action == "clip":
            raise ValueError(tr("error.clip_forest"))
        mask = outlier_mask(
            dataset, self.column, method="isolation_forest", contamination=self.contamination
        )
        # Isolation Forest is non-streaming: materialise, act, rewrap.
        frame = dataset.collect().with_columns(mask.alias("__outlier"))
        if self.action == "remove":
            frame = frame.filter(~pl.col("__outlier")).drop("__outlier")
        elif self.action == "null":
            frame = frame.with_columns(
                pl.when(pl.col("__outlier")).then(None).otherwise(pl.col(self.column)).alias(
                    self.column
                )
            ).drop("__outlier")
        else:  # flag
            # Flagging the same column twice refreshes the flag instead of failing.
            flag = f"{self.column}__outlier"
            frame = frame.drop(flag, strict=False).rename({"__outlier": flag})
        return dataset.with_frame(frame)

    # -- description ----------------------------------------------------------------------

    def describe(self) -> str:
        return tr(f"step.outliers_{self.action}", method=self.method.upper(), column=self.column)

    # -- codegen --------------------------------------------------------------------------

    def to_polars(self, frame_var: str = "df") -> str:
        c = self.column
        if self.method in BOUNDED_METHODS:
            pre = self._polars_bounds_preamble(frame_var)
            body = {
                "remove": f"{frame_var} = {frame_var}.filter("
                          f"pl.col({c!r}).is_null() | ((pl.col({c!r}) >= _lo) & (pl.col({c!r}) <= _hi)))",
                "null": f"{frame_var} = {frame_var}.with_columns(pl.when("
                        f"(pl.col({c!r}) < _lo) | (pl.col({c!r}) > _hi)).then(None)"
                        f".otherwise(pl.col({c!r})).alias({c!r}))",
                "clip": f"{frame_var} = {frame_var}.with_columns(pl.col({c!r}).clip(_lo, _hi).alias({c!r}))",
                "flag": f"{frame_var} = {frame_var}.with_columns("
                        f"((pl.col({c!r}) < _lo) | (pl.col({c!r}) > _hi)).fill_null(False).alias({c + '__outlier'!r}))",
            }[self.action]
            return pre + "\n" + body
        return self._polars_isolation_forest(frame_var)

    def _polars_bounds_preamble(self, frame_var: str) -> str:
        c = self.column
        if self.method == "iqr":
            return (
                f"_q1 = {frame_var}.select(pl.col({c!r}).quantile(0.25)).item()\n"
                f"_q3 = {frame_var}.select(pl.col({c!r}).quantile(0.75)).item()\n"
                f"_lo, _hi = _q1 - {self.k} * (_q3 - _q1), _q3 + {self.k} * (_q3 - _q1)"
            )
        return (
            f"_m = {frame_var}.select(pl.col({c!r}).mean()).item()\n"
            f"_s = {frame_var}.select(pl.col({c!r}).std()).item()\n"
            f"_lo, _hi = _m - {self.z_threshold} * _s, _m + {self.z_threshold} * _s"
        )

    def _polars_isolation_forest(self, frame_var: str) -> str:
        c = self.column
        lines = [
            "from sklearn.ensemble import IsolationForest",
            f"_ok = {frame_var}[{c!r}].is_not_null()  # missing values are never outliers",
            f"_vals = {frame_var}[{c!r}].drop_nulls().to_numpy().reshape(-1, 1)",
            f"_clf = IsolationForest(contamination={self.contamination!r}, random_state=0)"
            f".fit(_vals[:{DEFAULT_MAX_ROWS}])",
            "_flag = pl.Series([False] * _ok.len())",
            "_flag[_ok.arg_true()] = pl.Series(_clf.predict(_vals) == -1)",
            f"{frame_var} = {frame_var}.with_columns(_flag.alias({c + '__outlier'!r}))",
        ]
        if self.action == "remove":
            lines.append(f"{frame_var} = {frame_var}.filter(~pl.col({c + '__outlier'!r})).drop({c + '__outlier'!r})")
        elif self.action == "null":
            lines.append(
                f"{frame_var} = {frame_var}.with_columns(pl.when(pl.col({c + '__outlier'!r}))"
                f".then(None).otherwise(pl.col({c!r})).alias({c!r})).drop({c + '__outlier'!r})"
            )
        return "\n".join(lines)

    def to_pandas(self, frame_var: str = "df") -> str:
        c = self.column
        if self.method in BOUNDED_METHODS:
            if self.method == "iqr":
                pre = (
                    f"_q1, _q3 = {frame_var}[{c!r}].quantile(0.25), {frame_var}[{c!r}].quantile(0.75)\n"
                    f"_lo, _hi = _q1 - {self.k}*(_q3-_q1), _q3 + {self.k}*(_q3-_q1)"
                )
            else:
                pre = (
                    f"_m, _s = {frame_var}[{c!r}].mean(), {frame_var}[{c!r}].std()\n"
                    f"_lo, _hi = _m - {self.z_threshold}*_s, _m + {self.z_threshold}*_s"
                )
            body = {
                "remove": f"{frame_var} = {frame_var}[{frame_var}[{c!r}].isna() | "
                          f"({frame_var}[{c!r}].between(_lo, _hi))]",
                "null": f"{frame_var}[{c!r}] = {frame_var}[{c!r}]"
                        f".where({frame_var}[{c!r}].between(_lo, _hi))",
                "clip": f"{frame_var}[{c!r}] = {frame_var}[{c!r}].clip(_lo, _hi)",
                "flag": f"{frame_var}[{c + '__outlier'!r}] = ({frame_var}[{c!r}] < _lo) | "
                        f"({frame_var}[{c!r}] > _hi)",
            }[self.action]
            return pre + "\n" + body
        flag = f"{frame_var}[{c + '__outlier'!r}]"
        code = (
            "from sklearn.ensemble import IsolationForest\n"
            f"_ok = {frame_var}[{c!r}].notna()  # missing values are never outliers\n"
            f"_vals = {frame_var}.loc[_ok, {c!r}].to_numpy().reshape(-1, 1)\n"
            f"_clf = IsolationForest(contamination={self.contamination!r}, random_state=0)"
            f".fit(_vals[:{DEFAULT_MAX_ROWS}])\n"
            f"{flag} = False\n"
            f"{frame_var}.loc[_ok, {c + '__outlier'!r}] = _clf.predict(_vals) == -1"
        )
        if self.action == "remove":
            code += f"\n{frame_var} = {frame_var}[~{flag}].drop(columns=[{c + '__outlier'!r}])"
        elif self.action == "null":
            code += (
                f"\n{frame_var}[{c!r}] = {frame_var}[{c!r}].where(~{flag})"
                f"\n{frame_var} = {frame_var}.drop(columns=[{c + '__outlier'!r}])"
            )
        return code

    # -- serialisation --------------------------------------------------------------------

    def params(self) -> dict[str, Any]:
        return {
            "column": self.column,
            "method": self.method,
            "action": self.action,
            "k": self.k,
            "z_threshold": self.z_threshold,
            "contamination": self.contamination,
        }

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "HandleOutliers":
        return cls(
            column=params["column"],
            method=params.get("method", "iqr"),
            action=params.get("action", "flag"),
            k=params.get("k", 1.5),
            z_threshold=params.get("z_threshold", 3.0),
            contamination=params.get("contamination", "auto"),
        )


_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_BOOLEANS = {"true": True, "false": False}
#: How Polars writes a point in time as text, in its own spelling of the format.
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S%.f"


def _number(text: str) -> int | float | None:
    """The number ``text`` spells, as a whole number where it is one; None for anything else."""
    text = text.strip()
    if not _NUMBER.fullmatch(text):
        return None
    try:
        return int(text)  # exact, so long identifiers keep every digit
    except ValueError:
        number = float(text)
        return int(number) if number.is_integer() else number


class _Missing:
    """Written as ``pd.NA`` in generated code."""

    def __repr__(self) -> str:
        return "pd.NA"


def _holds(dtype: pl.DataType, values: list[object]) -> bool:
    try:
        pl.Series(values).cast(dtype, strict=True)
    except (pl.exceptions.PolarsError, TypeError, OverflowError):
        return False
    return True


@register_command
class RemapValues(Command):
    """Replace specific values in a column via an explicit mapping.

    This is how a fuzzy-variant cluster is applied: ``{"new york": "New York", "NEW YORK":
    "New York"}``. Values not in the mapping are left unchanged.

    The mapping is written as text, but the column keeps its type as long as every new value fits
    it: replacing ``"1"`` by ``"9"`` in a number column gives numbers. It becomes text otherwise.
    """

    type_name: ClassVar[str] = "remap_values"

    def __init__(self, column: str, mapping: dict[str, str]) -> None:
        self.column = column
        self.mapping = {str(k): None if v is None else str(v) for k, v in mapping.items()}
        self._dtype: pl.DataType = pl.String()  # recorded on apply; the exported code needs it

    def apply(self, dataset: Dataset) -> Dataset:
        if not self.mapping:
            return dataset
        self._dtype = dataset.dtype_of(self.column)
        target, mapping = self._plan()
        column = pl.col(self.column)
        if self._dtype.is_numeric() and target.is_numeric():
            expr = column.cast(target).replace(mapping)
        else:
            expr = column.cast(pl.String).replace(mapping)
            if target == pl.Boolean:
                expr = expr == "true"
            elif target == pl.Datetime:
                expr = expr.str.to_datetime(_TIME_FORMAT, time_unit=target.time_unit)
            else:
                expr = expr.cast(target)
        return dataset.with_frame(dataset.frame.with_columns(expr.alias(self.column)))

    def _plan(self) -> tuple[pl.DataType, dict[Any, Any]]:
        """The type of the new column, and the mapping in the values that are compared."""
        if self._dtype.is_numeric():
            return self._plan_numbers()
        mapping = self.mapping
        if self._dtype == pl.Boolean:
            mapping = {old.lower(): new and new.lower() if (new or "").lower() in _BOOLEANS else new
                       for old, new in mapping.items()}
        new_values = [new for new in mapping.values() if new is not None]
        if self._dtype == pl.Boolean:
            fits = all(new in _BOOLEANS for new in new_values)
        elif self._dtype == pl.Datetime:
            fits = not new_values and self._dtype.time_zone is None
        else:
            fits = self._dtype in (pl.Date, pl.Categorical, pl.Enum) and _holds(
                self._dtype, new_values)
        return (self._dtype if fits else pl.String()), mapping

    def _plan_numbers(self) -> tuple[pl.DataType, dict[Any, Any]]:
        # What is not a number never occurs in the column, so it does not matter what replaces it.
        numbers = {n: new for old, new in self.mapping.items() if (n := _number(old)) is not None}
        new = {n: None if value is None else _number(value) for n, value in numbers.items()}
        if any(new[n] is None and value is not None for n, value in numbers.items()):
            whole = self._dtype.is_integer()
            return pl.String(), {str(n if whole else float(n)): v for n, v in numbers.items()}
        values = [n for n in new.values() if n is not None]
        candidates: list[pl.DataType] = [self._dtype, pl.Float64()]
        if self._dtype.is_integer():
            all_whole = all(isinstance(n, int) for n in values)
            candidates = [self._dtype, pl.Int64(), pl.Float64()] if all_whole else [pl.Float64()]
            new = {n: value for n, value in new.items() if isinstance(n, int)}
        target = next(dtype for dtype in candidates
                      if _holds(dtype, values) and _holds(dtype, list(new)))
        kind = int if target.is_integer() else float
        return target, {kind(n): None if v is None else kind(v) for n, v in new.items()}

    def describe(self) -> str:
        n = len(self.mapping)
        targets = sorted({v for v in self.mapping.values() if v is not None})
        canon = ", ".join(targets[:3]) + (" …" if len(targets) > 3 else "")
        return tr("step.remap_values", n=n, column=self.column, targets=canon)

    def to_polars(self, frame_var: str = "df") -> str:
        target, mapping = self._plan()
        numbers = self._dtype.is_numeric() and target.is_numeric()
        replaced = (
            f"pl.col({self.column!r}).cast(pl.{target if numbers else 'String'})"
            f".replace({mapping!r})"
        )
        if target == pl.Boolean:
            replaced += " == 'true'"
        elif target == pl.Datetime:
            replaced += f".str.to_datetime({_TIME_FORMAT!r}, time_unit={target.time_unit!r})"
        elif not numbers and target != pl.String:
            replaced += f".cast(pl.{target!r})"
        return f"{frame_var} = {frame_var}.with_columns(({replaced}).alias({self.column!r}))"

    def to_pandas(self, frame_var: str = "df") -> str:
        target, mapping = self._plan()
        column = f"{frame_var}[{self.column!r}]"
        mapping = {old: _Missing() if new is None else new for old, new in mapping.items()}
        if self._dtype.is_numeric():
            kind = "Int64" if (target if target.is_numeric() else self._dtype).is_integer() else (
                "Float64")
            text = "" if target.is_numeric() else ".astype('string')"
            return f"{column} = {column}.astype({kind!r}){text}.replace({mapping!r})"
        if self._dtype == pl.Boolean:
            text = f"{column}.astype('string').str.lower().replace({mapping!r})"
            return f"{column} = {text}" + (
                f".map({_BOOLEANS!r}).astype('boolean')" if target == pl.Boolean else ""
            )
        if self._dtype in (pl.Date, pl.Datetime):
            fmt = "%Y-%m-%d" if self._dtype == pl.Date else "%Y-%m-%d %H:%M:%S.%f"
            text = f"pd.to_datetime({column}).dt.strftime({fmt!r}).astype('string').replace({mapping!r})"
            return f"{column} = " + (text if target == pl.String else f"pd.to_datetime({text})")
        result = f"{column}.astype('string').replace({mapping!r})"
        return f"{column} = {result}" + (
            ".astype('category')" if target in (pl.Categorical, pl.Enum) else ""
        )

    def params(self) -> dict[str, Any]:
        return {"column": self.column, "mapping": self.mapping}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "RemapValues":
        return cls(column=params["column"], mapping=params["mapping"])
