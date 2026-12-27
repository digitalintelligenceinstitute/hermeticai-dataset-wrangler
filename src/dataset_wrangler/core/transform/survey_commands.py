"""Commands for questionnaire data: missing-value codes, answer codes, reverse items, scale scores.

They follow the usual :class:`Command` contract, so a complete scale (answers → numbers → reversed
items → score) is an undoable, exportable pipeline.
"""

from __future__ import annotations

from typing import Any, ClassVar

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.transform.base import Command, register_command

Code = int | float | str


def _tidy_number(value: float) -> int | float:
    """``5.0`` → ``5``, so that whole-number answers stay whole numbers."""
    return int(value) if float(value).is_integer() else float(value)


def _require_numeric(dataset: Dataset, columns: list[str]) -> None:
    if not columns:
        raise ValueError(tr("error.no_columns"))
    for column in columns:
        dtype = dataset.dtype_of(column)
        if not dtype.is_numeric():
            raise ValueError(tr("error.not_numeric", column=column, dtype=dtype))


def _shown(columns: list[str]) -> str:
    return ", ".join(columns[:6]) + (" …" if len(columns) > 6 else "")


@register_command
class MarkMissing(Command):
    """Blank out codes that stand for "no answer", such as ``99`` or ``cevap yok``.

    Numbers are looked for in number columns, and both numbers and words in text columns (ignoring
    surrounding spaces). ``columns=None`` means every column.
    """

    type_name: ClassVar[str] = "mark_missing"

    def __init__(self, columns: list[str] | None, codes: list[Code]) -> None:
        self.columns = list(columns) if columns else None
        self.codes = [c if isinstance(c, str) else _tidy_number(c) for c in codes]

    def _numbers(self) -> list[int | float]:
        return [c for c in self.codes if not isinstance(c, str)]

    def _words(self) -> list[str]:
        return [str(c).strip() for c in self.codes]

    def apply(self, dataset: Dataset) -> Dataset:
        schema = dataset.schema
        if not self.codes:
            raise ValueError(tr("error.no_codes"))
        updates = []
        for name in self.columns or list(schema):
            dtype, column = dataset.dtype_of(name), pl.col(name)
            if dtype.is_numeric() and self._numbers():
                hit = pl.any_horizontal(column == code for code in self._numbers())
            elif dtype == pl.String:
                hit = column.str.strip_chars().is_in(self._words())
            else:
                continue
            updates.append(pl.when(hit).then(None).otherwise(column).alias(name))
        return dataset.with_frame(dataset.frame.with_columns(updates))

    def describe(self) -> str:
        where = _shown(self.columns) if self.columns else tr("step.all_columns")
        return tr("step.mark_missing", codes=", ".join(map(str, self.codes)), columns=where)

    def to_polars(self, frame_var: str = "df") -> str:
        columns = repr(self.columns) if self.columns else f"{frame_var}.columns"
        lines = [f"for _c in {columns}:"]
        if self._numbers():
            lines += [
                f"    if {frame_var}[_c].dtype.is_numeric():",
                f"        _hit = pl.any_horizontal(pl.col(_c) == _v for _v in {self._numbers()!r})",
                f"        {frame_var} = {frame_var}.with_columns("
                "pl.when(_hit).then(None).otherwise(pl.col(_c)).alias(_c))",
            ]
        lines += [
            f"    if {frame_var}[_c].dtype == pl.String:",
            f"        _hit = pl.col(_c).str.strip_chars().is_in({self._words()!r})",
            f"        {frame_var} = {frame_var}.with_columns("
            "pl.when(_hit).then(None).otherwise(pl.col(_c)).alias(_c))",
        ]
        return "\n".join(lines)

    def to_pandas(self, frame_var: str = "df") -> str:
        columns = repr(self.columns) if self.columns else f"{frame_var}.columns"
        lines = [f"for _c in {columns}:"]
        test = f"pd.api.types.{{}}({frame_var}[_c])"
        if self._numbers():
            lines += [
                f"    if {test.format('is_numeric_dtype')} and "
                f"not {test.format('is_bool_dtype')}:",
                f"        {frame_var}[_c] = {frame_var}[_c].mask("
                f"{frame_var}[_c].isin({self._numbers()!r}))",
            ]
        lines += [
            f"    if {test.format('is_string_dtype')}:",
            f"        {frame_var}[_c] = {frame_var}[_c].mask("
            f"{frame_var}[_c].str.strip().isin({self._words()!r}))",
        ]
        return "\n".join(lines)

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns, "codes": self.codes}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "MarkMissing":
        return cls(params.get("columns"), params["codes"])


@register_command
class CodeAnswers(Command):
    """Turn worded answers into numbers in a given order (``Hiç`` → 1 … ``Her zaman`` → 5).

    Unlike label encoding, which numbers the values alphabetically, the caller decides which number
    each answer gets. The words are kept as value labels. Answers without a number become blank.
    """

    type_name: ClassVar[str] = "code_answers"

    def __init__(self, columns: list[str], codes: dict[str, int | float], suffix: str = "") -> None:
        self.columns = list(columns)
        self.codes = {str(k): _tidy_number(v) for k, v in codes.items()}
        self.suffix = suffix

    def _dtype(self) -> str:
        return "Int64" if all(isinstance(v, int) for v in self.codes.values()) else "Float64"

    def apply(self, dataset: Dataset) -> Dataset:
        if not self.columns:
            raise ValueError(tr("error.no_columns"))
        if not self.codes:
            raise ValueError(tr("error.no_codes"))
        for column in self.columns:
            dataset.dtype_of(column)  # raises when there is no such column
        result = dataset.with_frame(dataset.frame.with_columns(
            pl.col(c).cast(pl.String).replace_strict(
                self.codes, default=None, return_dtype=getattr(pl, self._dtype())
            ).alias(c + self.suffix)
            for c in self.columns
        ))
        labels: dict[object, str] = {}
        for word, code in self.codes.items():
            labels.setdefault(code, word)
        for column in self.columns:
            result = result.with_labels(
                column + self.suffix,
                variable_label=dataset.variable_labels.get(column),
                value_labels=labels,
            )
        return result

    def describe(self) -> str:
        pairs = ", ".join(f"{k} = {v}" for k, v in list(self.codes.items())[:7])
        return tr("step.code_answers", columns=_shown(self.columns), codes=pairs)

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"_codes = {self.codes!r}\n"
            f"{frame_var} = {frame_var}.with_columns(\n"
            f"    pl.col(_c).cast(pl.String).replace_strict(_codes, default=None, "
            f"return_dtype=pl.{self._dtype()}).alias(_c + {self.suffix!r})\n"
            f"    for _c in {self.columns!r}\n)"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"_codes = {self.codes!r}\n"
            f"for _c in {self.columns!r}:\n"
            f"    {frame_var}[_c + {self.suffix!r}] = "
            f"{frame_var}[_c].map(_codes).astype('{self._dtype()}')"
        )

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns, "codes": self.codes, "suffix": self.suffix}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "CodeAnswers":
        return cls(params["columns"], params["codes"], params.get("suffix", ""))


@register_command
class ReverseCode(Command):
    """Reverse negatively worded items: on a 1–5 scale, 1 ↔ 5 and 2 ↔ 4.

    ``low`` and ``high`` are the ends of the answer scale, not of the answers that happen to occur.
    """

    type_name: ClassVar[str] = "reverse_code"

    def __init__(self, columns: list[str], low: float, high: float, suffix: str = "_r") -> None:
        if low >= high:
            raise ValueError(tr("error.scale_ends"))
        self.columns = list(columns)
        self.low, self.high = _tidy_number(low), _tidy_number(high)
        self.suffix = suffix

    def apply(self, dataset: Dataset) -> Dataset:
        _require_numeric(dataset, self.columns)
        # 6 − 99 would be a perfectly normal looking −93, so make sure every answer is on the scale.
        ends = dataset.frame.select(
            *(pl.col(c).min().alias(f"min{i}") for i, c in enumerate(self.columns)),
            *(pl.col(c).max().alias(f"max{i}") for i, c in enumerate(self.columns)),
        ).collect().row(0, named=True)
        for i, column in enumerate(self.columns):
            for value in (ends[f"min{i}"], ends[f"max{i}"]):
                if value is not None and not self.low <= value <= self.high:
                    raise ValueError(tr(
                        "error.off_scale", column=column, value=_tidy_number(value),
                        low=self.low, high=self.high,
                    ))
        total = self.low + self.high
        result = dataset.with_frame(dataset.frame.with_columns(
            (total - pl.col(c)).alias(c + self.suffix) for c in self.columns
        ))
        for column in self.columns:
            labels = dataset.value_labels.get(column, {})
            result = result.with_labels(
                column + self.suffix,
                variable_label=dataset.variable_labels.get(column),
                value_labels={
                    _tidy_number(total - code): label for code, label in labels.items()
                    if isinstance(code, int | float)
                },
            )
        return result

    def describe(self) -> str:
        return tr("step.reverse_code", columns=_shown(self.columns), low=self.low, high=self.high)

    def to_polars(self, frame_var: str = "df") -> str:
        return (
            f"{frame_var} = {frame_var}.with_columns("
            f"({_tidy_number(self.low + self.high)} - pl.col(_c)).alias(_c + {self.suffix!r}) "
            f"for _c in {self.columns!r})"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        return (
            f"for _c in {self.columns!r}:\n"
            f"    {frame_var}[_c + {self.suffix!r}] = "
            f"{_tidy_number(self.low + self.high)} - {frame_var}[_c]"
        )

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns, "low": self.low, "high": self.high, "suffix": self.suffix}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "ReverseCode":
        return cls(params["columns"], params["low"], params["high"], params.get("suffix", "_r"))


@register_command
class ScaleScore(Command):
    """Combine the items of a scale into one score per person.

    A person who answered fewer than ``min_valid`` items gets no score (default: all items are
    needed). When some answers are missing, ``sum`` is scaled up to the full number of items, i.e.
    it equals the person's mean times the number of items.
    """

    type_name: ClassVar[str] = "scale_score"

    def __init__(self, columns: list[str], into: str, method: str = "mean",
                 min_valid: int | None = None) -> None:
        if method not in ("mean", "sum"):
            raise ValueError(f"Unknown scale score: {method!r}")
        self.columns = list(columns)
        self.into = into
        self.method = method
        self.min_valid = max(1, min(min_valid or len(self.columns), max(1, len(self.columns))))

    def apply(self, dataset: Dataset) -> Dataset:
        _require_numeric(dataset, self.columns)
        items = [pl.col(c).cast(pl.Float64) for c in self.columns]
        answered = pl.sum_horizontal(item.is_not_null() for item in items)
        total = pl.sum_horizontal(items)
        score = total / answered if self.method == "mean" else total * len(items) / answered
        return dataset.with_frame(dataset.frame.with_columns(
            pl.when(answered >= self.min_valid).then(score).alias(self.into)
        ))

    def describe(self) -> str:
        return tr("step.scale_score", into=self.into, method=term(self.method),
                  columns=_shown(self.columns), n=self.min_valid)

    def to_polars(self, frame_var: str = "df") -> str:
        factor = "" if self.method == "mean" else f" * {len(self.columns)}"
        return (
            f"_items = [pl.col(_c).cast(pl.Float64) for _c in {self.columns!r}]\n"
            f"_answered = pl.sum_horizontal(_i.is_not_null() for _i in _items)\n"
            f"{frame_var} = {frame_var}.with_columns(pl.when(_answered >= {self.min_valid})"
            f".then(pl.sum_horizontal(_items){factor} / _answered).alias({self.into!r}))"
        )

    def to_pandas(self, frame_var: str = "df") -> str:
        factor = "" if self.method == "mean" else f" * {len(self.columns)}"
        return (
            f"_items = {frame_var}[{self.columns!r}].astype('float64')\n"
            f"_answered = _items.notna().sum(axis=1)\n"
            f"{frame_var}[{self.into!r}] = "
            f"(_items.sum(axis=1){factor} / _answered).where(_answered >= {self.min_valid})"
        )

    def params(self) -> dict[str, Any]:
        return {"columns": self.columns, "into": self.into, "method": self.method,
                "min_valid": self.min_valid}

    @classmethod
    def from_params(cls, params: dict[str, Any]) -> "ScaleScore":
        return cls(params["columns"], params["into"], params.get("method", "mean"),
                   params.get("min_valid"))
