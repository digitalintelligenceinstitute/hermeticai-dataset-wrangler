"""The :class:`Dataset` — the central in-memory representation of a table.

A ``Dataset`` wraps a :class:`polars.LazyFrame` plus lightweight metadata (source path, an
optional variable-label map imported from SPSS/Stata, and a human-readable name). It is
**immutable**: every operation that changes data returns a brand-new ``Dataset``. Transformations
therefore compose cleanly and can be undone simply by keeping a reference to the previous one.

The class stays deliberately dumb — it knows how to *hold* a lazy frame and *preview* it, but the
actual cleaning logic lives in :mod:`dataset_wrangler.core.transform` (as Commands) and the
statistics live in :mod:`dataset_wrangler.core.profiling`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl


@dataclass(frozen=True)
class Dataset:
    """An immutable, lazily-evaluated table.

    Attributes:
        frame: The lazy frame backing this dataset.
        name: A short display name (defaults to the source file stem).
        source_path: Where the data was loaded from, if any.
        variable_labels: Column-name -> human label, imported from SPSS/Stata when available.
        value_labels: Column-name -> {code: label}, imported from SPSS/Stata when available.
        read_options: How the source file was read, so that exported scripts can read it the same
            way.
    """

    frame: pl.LazyFrame
    name: str = "dataset"
    source_path: Path | None = None
    variable_labels: dict[str, str] = field(default_factory=dict)
    value_labels: dict[str, dict[object, str]] = field(default_factory=dict)
    read_options: dict[str, object] = field(default_factory=dict)

    # -- construction ---------------------------------------------------------------------

    @classmethod
    def from_frame(
        cls,
        frame: pl.LazyFrame | pl.DataFrame,
        *,
        name: str = "dataset",
        source_path: Path | None = None,
        variable_labels: dict[str, str] | None = None,
        value_labels: dict[str, dict[object, str]] | None = None,
        read_options: dict[str, object] | None = None,
    ) -> Dataset:
        """Build a Dataset from either an eager or lazy Polars frame."""
        lazy = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
        return cls(
            frame=lazy,
            name=name,
            source_path=source_path,
            variable_labels=dict(variable_labels or {}),
            value_labels=dict(value_labels or {}),
            read_options=dict(read_options or {}),
        )

    # -- schema introspection (cheap; does not scan data) ---------------------------------

    @property
    def columns(self) -> list[str]:
        return self.frame.collect_schema().names()

    @property
    def schema(self) -> dict[str, pl.DataType]:
        return dict(self.frame.collect_schema())

    @property
    def width(self) -> int:
        return len(self.columns)

    def dtype_of(self, column: str) -> pl.DataType:
        try:
            return self.schema[column]
        except KeyError:
            raise pl.exceptions.ColumnNotFoundError(f'"{column}" not found') from None

    # -- previews & materialisation -------------------------------------------------------

    def head(self, n: int = 100) -> pl.DataFrame:
        """Materialise only the first ``n`` rows — safe on very large sources."""
        return self.frame.head(n).collect()

    def slice(self, offset: int, length: int) -> pl.DataFrame:
        """Materialise a window of rows, for paginated table views."""
        return self.frame.slice(offset, length).collect()

    def collect(self) -> pl.DataFrame:
        """Fully materialise the dataset. Use sparingly on large data."""
        return self.frame.collect()

    def row_count(self) -> int:
        """Return the exact number of rows (a streaming count, no full materialisation)."""
        return int(self.frame.select(pl.len()).collect().item())

    def estimated_memory_bytes(self, sample_rows: int = 10_000) -> int:
        """Estimate in-memory size by extrapolating from a sampled head.

        Fully collecting a multi-GB frame just to measure it would defeat the purpose, so we
        measure a head sample and scale by the true row count.
        """
        sample = self.frame.head(sample_rows).collect()
        if sample.height == 0:
            return 0
        per_row = sample.estimated_size() / sample.height
        return int(per_row * self.row_count())

    # -- functional updates ---------------------------------------------------------------

    def with_frame(self, frame: pl.LazyFrame | pl.DataFrame, *, name: str | None = None) -> Dataset:
        """Return a copy of this Dataset backed by a new frame (metadata preserved)."""
        lazy = frame.lazy() if isinstance(frame, pl.DataFrame) else frame
        return replace(self, frame=lazy, name=name or self.name)

    def with_labels(
        self,
        column: str,
        *,
        variable_label: str | None = None,
        value_labels: dict[object, str] | None = None,
    ) -> Dataset:
        """Return a copy where ``column`` carries the given variable and/or value labels."""
        variables, values = dict(self.variable_labels), dict(self.value_labels)
        if variable_label:
            variables[column] = variable_label
        if value_labels:
            values[column] = dict(value_labels)
        return replace(self, variable_labels=variables, value_labels=values)

    def rename_meta(self, mapping: dict[str, str]) -> Dataset:
        """Return a copy with variable/value labels re-keyed after a column rename."""
        new_var = {mapping.get(k, k): v for k, v in self.variable_labels.items()}
        new_val = {mapping.get(k, k): v for k, v in self.value_labels.items()}
        return replace(self, variable_labels=new_var, value_labels=new_val)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        cols = self.columns
        shown = ", ".join(cols[:6]) + (" …" if len(cols) > 6 else "")
        return f"Dataset(name={self.name!r}, width={len(cols)}, columns=[{shown}])"
