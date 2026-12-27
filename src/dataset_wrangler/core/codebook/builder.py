"""Build a :class:`DataDictionary` from a profile and a dataset's imported labels.

Fully deterministic and offline. Measurement levels are inferred with a transparent heuristic and
can be refined afterwards by the LLM enrichment step or the user.
"""

from __future__ import annotations

import datetime as _dt

from dataset_wrangler.core.codebook.models import Category, DataDictionary, VariableEntry
from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile, SemanticType

# Semantic type -> default measurement level (APA-style). Refined by the LLM/user where uncertain.
_LEVEL_BY_SEMANTIC = {
    SemanticType.BOOLEAN: "nominal",
    SemanticType.CATEGORICAL: "nominal",
    SemanticType.TEXT: "nominal",
    SemanticType.IDENTIFIER: "nominal",
    SemanticType.CONSTANT: "nominal",
    SemanticType.EMPTY: "nominal",
    SemanticType.DATE: "interval",
    SemanticType.DATETIME: "interval",
    SemanticType.INTEGER: "interval",
    SemanticType.FLOAT: "ratio",
    SemanticType.UNKNOWN: "",
}

# Columns of these types do not get an enumerated category list (too many distinct values).
_NO_CATEGORY_TYPES = {SemanticType.IDENTIFIER, SemanticType.TEXT}


def build_data_dictionary(dataset: Dataset, profile: DatasetProfile) -> DataDictionary:
    """Assemble a data dictionary from ``profile`` plus any labels carried on ``dataset``."""
    variables = [
        _build_entry(col, dataset.variable_labels.get(col.name, ""),
                     dataset.value_labels.get(col.name))
        for col in profile.columns
    ]
    return DataDictionary(
        dataset_name=dataset.name,
        n_rows=profile.overview.n_rows,
        n_columns=profile.overview.n_columns,
        variables=variables,
        generated_at=_dt.date.today().isoformat(),
        # Without its folder: a codebook is published, and paths contain the name of the user.
        source=dataset.source_path.name if dataset.source_path else "",
    )


def _build_entry(
    col: ColumnProfile, label: str, value_labels: dict[object, str] | None
) -> VariableEntry:
    entry = VariableEntry(
        name=col.name,
        label=label,
        dtype=col.dtype,
        semantic_type=col.semantic_type.value,
        measurement_level=_infer_level(col, value_labels),
        n_missing=col.missing,
        missing_pct=col.missing_pct,
        n_unique=col.unique,
        examples=list(col.examples),
    )

    if col.min is not None and col.max is not None:
        entry.valid_range = f"{col.min} – {col.max}"

    entry.categories = _build_categories(col, value_labels)
    return entry


def _infer_level(col: ColumnProfile, value_labels: dict[object, str] | None) -> str:
    # A variable with explicit value labels is a coded categorical -> nominal (ordinal if the user
    # says so during enrichment).
    if value_labels:
        return "nominal"
    return _LEVEL_BY_SEMANTIC.get(col.semantic_type, "")


def _build_categories(
    col: ColumnProfile, value_labels: dict[object, str] | None
) -> list[Category]:
    # Prefer authoritative value labels (from SPSS/Stata) when present.
    if value_labels:
        counts = {value: count for value, count in col.most_common}
        return [
            Category(value=code, label=label, count=counts.get(code))
            for code, label in value_labels.items()
        ]
    # Otherwise derive categories from the data for genuinely categorical variables only.
    if col.semantic_type in _NO_CATEGORY_TYPES or col.is_empty:
        return []
    if col.semantic_type in (SemanticType.CATEGORICAL, SemanticType.BOOLEAN, SemanticType.CONSTANT):
        return [Category(value=value, count=count) for value, count in col.most_common]
    return []
