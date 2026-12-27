"""Dataclasses describing a profiling report.

These are plain, serialisable value objects (no Polars/Qt inside) so they can be rendered in the
UI, embedded in an LLM prompt, or dumped to JSON for the data dictionary / codebook.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class SemanticType(str, Enum):
    """A coarse semantic classification, distinct from the physical Polars dtype."""

    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    DATETIME = "datetime"
    DATE = "date"
    CATEGORICAL = "categorical"
    TEXT = "text"
    IDENTIFIER = "identifier"
    CONSTANT = "constant"
    EMPTY = "empty"
    UNKNOWN = "unknown"


@dataclass
class ColumnProfile:
    """Everything we know about a single column."""

    name: str
    dtype: str                       # physical Polars dtype, e.g. "Int64"
    semantic_type: SemanticType = SemanticType.UNKNOWN
    count: int = 0                   # non-null count
    missing: int = 0                 # null count
    missing_pct: float = 0.0
    unique: int = 0
    cardinality_pct: float = 0.0     # unique / total rows

    # Numeric / orderable summaries (None when not applicable).
    min: object | None = None
    max: object | None = None
    mean: float | None = None
    median: float | None = None
    std: float | None = None
    q25: float | None = None
    q75: float | None = None

    # Text / categorical summaries.
    examples: list[object] = field(default_factory=list)
    most_common: list[tuple[object, int]] = field(default_factory=list)

    # Data-shape flags surfaced to the user and to the LLM.
    is_constant: bool = False
    is_nearly_constant: bool = False
    is_empty: bool = False
    is_mixed_type: bool = False
    has_leading_trailing_ws: bool = False
    has_invisible_chars: bool = False
    has_malformed_numbers: bool = False
    has_malformed_dates: bool = False
    has_unexpected_unicode: bool = False
    #: Text that is really numbers: the decimal mark it uses (``"."`` or ``","``), else ``None``.
    numeric_text_decimal: str | None = None
    #: Text that is really dates.
    is_date_text: bool = False

    #: Human-readable notes ("looks like a Unix timestamp", "candidate identifier", …).
    notes: list[str] = field(default_factory=list)


@dataclass
class OverviewProfile:
    """Dataset-level summary."""

    n_rows: int = 0
    n_columns: int = 0
    memory_bytes: int = 0
    duplicate_rows: int = 0
    candidate_primary_keys: list[str] = field(default_factory=list)
    candidate_identifiers: list[str] = field(default_factory=list)
    constant_columns: list[str] = field(default_factory=list)
    empty_columns: list[str] = field(default_factory=list)


@dataclass
class DatasetProfile:
    """The complete report: overview + one :class:`ColumnProfile` per column."""

    overview: OverviewProfile
    columns: list[ColumnProfile]

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)
