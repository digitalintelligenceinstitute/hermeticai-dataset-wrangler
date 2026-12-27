"""Auto-suggest a starter expectation set from a dataset's profile.

The suggestions encode what the data *currently* looks like — complete columns should stay
complete, keys should stay unique, numerics should stay within their observed range, small
categoricals should keep their value set, and every column keeps its type. The user reviews and
edits before saving the schema.
"""

from __future__ import annotations

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile, SemanticType
from dataset_wrangler.core.validation.models import Expectation, ExpectationKind

# Only propose an IN_SET expectation for categoricals with at most this many distinct values.
_MAX_SET_VALUES = 50


def _type_name(dtype: str) -> str | None:
    dtype = dtype.lower()
    if dtype.startswith(("int", "uint")):
        return "int"
    if dtype.startswith("float"):
        return "float"
    if dtype.startswith(("str", "utf8", "categorical")):
        return "string"
    if dtype.startswith("bool"):
        return "bool"
    if dtype.startswith(("datetime", "date")):
        return "datetime"
    return None


def suggest_expectations(dataset: Dataset, profile: DatasetProfile) -> list[Expectation]:
    """Return a reasonable default expectation set for ``dataset``."""
    keys = set(profile.overview.candidate_primary_keys)
    out: list[Expectation] = []

    for col in profile.columns:
        out.extend(_suggest_for_column(dataset, col, is_key=col.name in keys))
    return out


def _suggest_for_column(
    dataset: Dataset, col: ColumnProfile, *, is_key: bool
) -> list[Expectation]:
    name = col.name
    items: list[Expectation] = []

    # Type expectation for every non-empty column.
    type_name = _type_name(col.dtype)
    if type_name and not col.is_empty:
        items.append(Expectation(ExpectationKind.OF_TYPE, name, {"dtype": type_name}))

    # Completeness: keep already-complete columns complete.
    if col.missing == 0 and not col.is_empty:
        items.append(Expectation(ExpectationKind.NOT_NULL, name))

    # Uniqueness for candidate keys.
    if is_key:
        items.append(Expectation(ExpectationKind.UNIQUE, name))

    # Numeric range from observed min/max.
    if col.min is not None and col.max is not None and col.semantic_type in (
        SemanticType.INTEGER, SemanticType.FLOAT,
    ):
        items.append(
            Expectation(ExpectationKind.IN_RANGE, name,
                        {"min": col.min, "max": col.max, "inclusive": True})
        )

    # Value set for small categoricals.
    if col.semantic_type in (SemanticType.CATEGORICAL, SemanticType.BOOLEAN) and (
        0 < col.unique <= _MAX_SET_VALUES
    ):
        # Not ``col.most_common``: that is a top-10 from a sample, so with more categories the
        # suggested rule would reject valid values from the very data it was derived from.
        name_col = pl.col(name)
        values = (
            dataset.frame.select(name_col.drop_nulls().unique().sort()).collect()
            .to_series().to_list()
        )
        items.append(Expectation(ExpectationKind.IN_SET, name, {"values": values}))

    return items
