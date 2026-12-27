"""Readers/writers for statistical-software formats: SPSS (.sav), Stata (.dta), R (.rds).

These formats carry rich metadata that social-science researchers care about — variable labels,
value (category) labels, missing-value definitions. We preserve variable & value labels on the
:class:`Dataset` so the codebook / data-dictionary features can use them later.

``pyreadstat`` (SPSS, Stata) and ``pyreadr`` (R) both hand back pandas frames; we convert to
Polars immediately so the rest of the app only ever sees Polars.
"""

from __future__ import annotations

import re
from pathlib import Path

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr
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

        # These formats have no missing value for text; they store an empty string instead.
        frame = pl.from_pandas(df).with_columns(pl.col(pl.String).replace("", None))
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

    def write(self, dataset: Dataset, path: Path, **options: object) -> list[str]:
        try:
            import pyreadstat
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise IOError_(
                "Writing SPSS/Stata files requires 'pyreadstat' (pip install pyreadstat)."
            ) from exc

        stata = path.suffix.lower() == ".dta"
        frame = dataset.collect()
        names = _safe_names(frame.columns, stata=stata)
        # The original header survives as the variable label unless there is a better one already.
        labels = {new: dataset.variable_labels.get(old) or (old if new != old else "")
                  for old, new in names.items()}
        write = pyreadstat.write_dta if stata else pyreadstat.write_sav
        write(
            frame.rename(names).to_pandas(),
            str(path),
            column_labels=[_label(labels[new], stata) for new in names.values()],
            variable_value_labels={
                names[column]: usable
                for column, codes in dataset.value_labels.items()
                if column in names
                and (usable := _usable_labels(codes, frame.schema[column], stata=stata))
            },
        )
        notes = []
        renamed = [f"{old} → {new}" for old, new in names.items() if old != new]
        if renamed:
            shown = ", ".join(renamed[:5]) + (" …" if len(renamed) > 5 else "")
            notes.append(tr("io.names_adapted", count=len(renamed), names=shown))
        shortened = [new for new, label in labels.items() if _label(label, stata) != label]
        if shortened:
            shown = ", ".join(shortened[:5]) + (" …" if len(shortened) > 5 else "")
            notes.append(tr("io.labels_shortened", count=len(shortened), names=shown))
        return notes


def _label(text: str, stata: bool) -> str:
    """A variable label cut to what the format can hold (80 characters in Stata, 256 bytes in SPSS)."""
    return _shorten(text, 80 if stata else 256, stata)


# Words that may not be used as a variable name (compared without regard to case for SPSS).
_SPSS_RESERVED = {"all", "and", "by", "eq", "ge", "gt", "le", "lt", "ne", "not", "or", "to", "with"}
_STATA_RESERVED = {
    "_all", "_b", "_coef", "_cons", "_n", "_pi", "_pred", "_rc", "_skip", "_N", "alias", "byte",
    "double", "float", "if", "in", "int", "long", "str", "strL", "using", "with",
}


def _safe_names(columns: list[str], *, stata: bool) -> dict[str, str]:
    """Map each column to a name the format accepts, changing only what has to change."""
    limit = 32 if stata else 64  # characters in Stata, bytes in SPSS
    allowed = r"[^\w]" if stata else r"[^\w.@#$]"
    reserved = _STATA_RESERVED if stata else _SPSS_RESERVED
    taken: set[str] = set()
    names: dict[str, str] = {}
    for column in columns:
        name = re.sub(allowed, "_", column.strip()).rstrip("." if not stata else "") or "var"
        if not (name[0].isalpha() or name[0] == "@" or (stata and name[0] == "_")):
            name = f"v{name}" if name[0] == "_" else f"v_{name}"
        if (name if stata else name.lower()) in reserved or re.fullmatch(r"str\d+", name):
            name += "_"
        base, n = _shorten(name, limit, stata), 1
        name = base
        while name.lower() in taken:
            n += 1
            name = _shorten(base, limit - len(f"_{n}"), stata) + f"_{n}"
        taken.add(name.lower())
        names[column] = name
    return names


def _shorten(name: str, limit: int, stata: bool) -> str:
    if stata:
        return name[:limit]
    return name.encode("utf-8")[:limit].decode("utf-8", errors="ignore")


def _usable_labels(
    codes: dict[object, str], dtype: pl.DataType, *, stata: bool
) -> dict[object, str]:
    """The value labels the format can store for a column of this type."""
    if dtype.is_numeric():
        # Stata only labels whole numbers.
        return {
            # SPSS cuts longer texts by itself, possibly through the middle of a letter.
            code: label if stata else _shorten(label, 120, stata)
            for code, label in codes.items()
            if isinstance(code, int | float) and (not stata or float(code).is_integer())
        }
    if stata:
        return {}  # Stata has no labels for text values
    return {code: _shorten(label, 120, stata) for code, label in codes.items()
            if isinstance(code, str)}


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
