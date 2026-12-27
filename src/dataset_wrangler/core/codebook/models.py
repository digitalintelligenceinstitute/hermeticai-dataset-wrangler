"""Value objects describing a data dictionary / codebook.

Plain, serialisable dataclasses (no Polars/Qt) so they can be rendered, exported to JSON, or fed
to the LLM for enrichment.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Category:
    """One category / valid value of a variable.

    ``label`` comes from SPSS/Stata value labels when available; ``count`` from the profile's
    most-common values when the categories were derived from the data rather than metadata.
    """

    value: object
    label: str | None = None
    count: int | None = None


@dataclass
class VariableEntry:
    """A single variable's documentation."""

    name: str
    label: str = ""                    # variable label (SPSS/Stata) if present
    dtype: str = ""                    # physical storage type, e.g. "Int64"
    semantic_type: str = ""            # profiler's semantic classification
    measurement_level: str = ""        # nominal | ordinal | interval | ratio
    description: str = ""              # plain-language meaning (LLM- or user-provided)

    n_missing: int = 0
    missing_pct: float = 0.0
    n_unique: int = 0

    valid_range: str = ""              # e.g. "0 – 100" for numeric variables
    examples: list[object] = field(default_factory=list)
    categories: list[Category] = field(default_factory=list)

    #: True once an LLM (or user) has filled in ``description`` / ``measurement_level``.
    enriched: bool = False


@dataclass
class DataDictionary:
    """The full data dictionary for a dataset."""

    dataset_name: str
    n_rows: int
    n_columns: int
    variables: list[VariableEntry] = field(default_factory=list)
    generated_at: str = ""             # ISO date string
    source: str = ""                   # name of the original file, if known

    def variable(self, name: str) -> VariableEntry | None:
        return next((v for v in self.variables if v.name == name), None)
