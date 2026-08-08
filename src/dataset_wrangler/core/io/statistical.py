"""Readers/writers for statistical-software formats: SPSS (.sav), Stata (.dta), R (.rds).

These formats carry rich metadata that social-science researchers care about — variable labels,
value (category) labels, missing-value definitions. We preserve variable & value labels on the
:class:`Dataset` so the codebook / data-dictionary features can use them later.

``pyreadstat`` (SPSS, Stata) and ``pyreadr`` (R) both hand back pandas frames; we convert to
Polars immediately so the rest of the app only ever sees Polars.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.io.base import DatasetReader, DatasetWriter, IOError_
from dataset_wrangler.core.io.registry import register_reader, register_writer


@register_reader
class SpssStataReader(DatasetReader):
    """SPSS ``.sav`` and Stata ``.dta`` via pyreadstat (preserves labels)."""

    extensions = (".sav", ".zsav", ".dta")
    label = "SPSS / Stata"

    def read(self, path: Path, **options: object) -> Dataset:
        try:
            import pyreadstat
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise IOError_(
                "Reading SPSS/Stata files requires 'pyreadstat' (pip install pyreadstat)."
            ) from exc

        ext = path.suffix.lower()
        if ext in (".sav", ".zsav"):
            df, meta = pyreadstat.read_sav(str(path), apply_value_formats=False)
        else:
            df, meta = pyreadstat.read_dta(str(path), apply_value_formats=False)

        frame = pl.from_pandas(df)
        return Dataset.from_frame(
            frame,
            name=path.stem,
            source_path=path,
            variable_labels=dict(meta.column_names_to_labels or {}),
            value_labels=self._extract_value_labels(meta),
        )

    @staticmethod
    def _extract_value_labels(meta: object) -> dict[str, dict[object, str]]:
        # pyreadstat stores value labels indirectly: column -> label-set-name -> {code: label}.
        variable_to_set = getattr(meta, "variable_to_label", {}) or {}
        label_sets = getattr(meta, "value_labels", {}) or {}
        out: dict[str, dict[object, str]] = {}
        for col, set_name in variable_to_set.items():
            if set_name in label_sets:
                out[col] = dict(label_sets[set_name])
        return out


@register_writer
class SpssStataWriter(DatasetWriter):
    extensions = (".sav", ".dta")
    label = "SPSS / Stata"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        try:
            import pyreadstat
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise IOError_(
                "Writing SPSS/Stata files requires 'pyreadstat' (pip install pyreadstat)."
            ) from exc

        pdf = dataset.collect().to_pandas()
        var_labels = dataset.variable_labels or None
        if path.suffix.lower() == ".sav":
            pyreadstat.write_sav(pdf, str(path), column_labels=var_labels)
        else:
            pyreadstat.write_dta(pdf, str(path), column_labels=var_labels)


@register_reader
class RDataReader(DatasetReader):
    """R ``.rds`` / ``.rdata`` via the optional pyreadr dependency."""

    extensions = (".rds", ".rdata", ".rda")
    label = "R data"

    def read(self, path: Path, **options: object) -> Dataset:
        try:
            import pyreadr
        except ImportError as exc:
            raise IOError_(
                "Reading R files requires the optional 'pyreadr' package "
                "(pip install dataset-wrangler[rdata])."
            ) from exc

        result = pyreadr.read_r(str(path))
        if not result:
            raise IOError_(f"No R objects found in {path.name}.")
        # .rds holds a single object under the key None; .rdata may hold several.
        pdf = next(iter(result.values()))
        return Dataset.from_frame(pl.from_pandas(pdf), name=path.stem, source_path=path)
