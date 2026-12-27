"""Evaluate expectations against a :class:`Dataset` using Polars.

Each expectation is turned into a small aggregation that counts violations; only booleans/counts
are collected, so validation streams over large data without materialising it.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import term, tr
from dataset_wrangler.core.validation.models import (
    Expectation,
    ExpectationKind,
    ExpectationResult,
    ValidationReport,
)

# Expected-type name -> predicate on a Polars dtype.
_TYPE_CHECKS = {
    "int": lambda dt: dt.is_integer(),
    "integer": lambda dt: dt.is_integer(),
    "float": lambda dt: dt.is_float(),
    "numeric": lambda dt: dt.is_numeric(),
    "string": lambda dt: dt in (pl.String, pl.Utf8, pl.Categorical),
    "bool": lambda dt: dt == pl.Boolean,
    "boolean": lambda dt: dt == pl.Boolean,
    "datetime": lambda dt: dt.base_type() in (pl.Datetime, pl.Date),
    "date": lambda dt: dt in (pl.Date, pl.Datetime),
}


def validate(dataset: Dataset, expectations: Sequence[Expectation]) -> ValidationReport:
    """Evaluate every expectation and return a :class:`ValidationReport`."""
    n_rows = dataset.row_count()
    results = [_evaluate(dataset, exp, n_rows) for exp in expectations]
    return ValidationReport(results=results)


def _evaluate(dataset: Dataset, exp: Expectation, n_rows: int) -> ExpectationResult:
    if exp.column not in dataset.columns:
        return ExpectationResult(exp, success=False, message=tr("error.column_missing", column=exp.column))

    kind = exp.kind
    if kind is ExpectationKind.OF_TYPE:
        return _check_type(dataset, exp, n_rows)
    if kind is ExpectationKind.UNIQUE:
        failures = _count(dataset, pl.col(exp.column).is_duplicated())
        return _result(exp, failures, n_rows, tr("result.duplicated", n=failures))
    if kind is ExpectationKind.NOT_NULL:
        failures = _count(dataset, pl.col(exp.column).is_null())
        return _result(exp, failures, n_rows, tr("result.null", n=failures))
    if kind is ExpectationKind.MAX_MISSING:
        nulls = _count(dataset, pl.col(exp.column).is_null())
        threshold = float(exp.params.get("threshold", 0))
        pct = (100.0 * nulls / n_rows) if n_rows else 0.0
        success = pct <= threshold
        return ExpectationResult(exp, success, nulls, n_rows,
                                 f"{pct:.1f}% missing (limit {threshold:.1f}%)")

    # Value-level checks: only non-null values are considered.
    col = pl.col(exp.column)
    non_null = _count(dataset, col.is_not_null())
    if kind is ExpectationKind.IN_RANGE:
        violation = _range_violation(col, exp)
    elif kind is ExpectationKind.IN_SET:
        violation = col.is_not_null() & ~col.is_in(exp.params.get("values", []))
    elif kind is ExpectationKind.MATCHES_REGEX:
        pattern = exp.params.get("pattern", "")
        violation = col.is_not_null() & ~col.cast(pl.String).str.contains(pattern)
    else:  # pragma: no cover - defensive
        return ExpectationResult(exp, success=False, message=f"unknown kind {kind.value}")

    failures = _count(dataset, violation)
    return _result(exp, failures, non_null, tr("result.failed", n=failures))


def _range_violation(col: pl.Expr, exp: Expectation) -> pl.Expr:
    """A value is a violation when it is non-null and falls outside [min, max].

    Either bound may be omitted (open-ended range). ``inclusive`` treats the bounds as allowed.
    """
    lo = exp.params.get("min")
    hi = exp.params.get("max")
    inclusive = exp.params.get("inclusive", True)
    outside = pl.lit(False)
    if lo is not None:
        outside = outside | ((col < lo) if inclusive else (col <= lo))
    if hi is not None:
        outside = outside | ((col > hi) if inclusive else (col >= hi))
    return col.is_not_null() & outside


def _check_type(dataset: Dataset, exp: Expectation, n_rows: int) -> ExpectationResult:
    expected = str(exp.params.get("dtype", "")).lower()
    check = _TYPE_CHECKS.get(expected)
    dtype = dataset.dtype_of(exp.column)
    ok = bool(check(dtype)) if check else False
    return ExpectationResult(
        exp, success=ok, n_failures=0 if ok else n_rows, n_considered=n_rows,
        message=tr("result.type", dtype=dtype)
        + ("" if ok else tr("result.expected", dtype=term(expected))),
    )


def _count(dataset: Dataset, predicate: pl.Expr) -> int:
    """Sum a boolean predicate over the frame (nulls in the predicate count as False)."""
    value = dataset.frame.select(predicate.fill_null(False).sum()).collect().item()
    return int(value or 0)


def _result(exp: Expectation, failures: int, considered: int, message: str) -> ExpectationResult:
    return ExpectationResult(exp, success=failures == 0, n_failures=failures,
                             n_considered=considered, message=message)
