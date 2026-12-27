"""The profiler: turns a :class:`Dataset` into a :class:`DatasetProfile`.

Performance strategy for large (multi-GB) data:
  * **Exact aggregates in one pass.** Null counts, unique counts, min/max/mean/median/std and
    quantiles for *all* columns are gathered in a single Polars ``select`` and one ``collect``.
  * **Sampled inspection for the rest.** Examples, most-common values and the string-quality
    checks (whitespace, invisible characters, malformed numbers/dates, odd Unicode) run on a
    bounded head sample rather than the full frame — enough to flag problems without scanning
    everything.
"""

from __future__ import annotations

import re
import unicodedata

import polars as pl

from dataset_wrangler.core import parsing
from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.profiling.models import (
    ColumnProfile,
    DatasetProfile,
    OverviewProfile,
    SemanticType,
)

# A column is "nearly constant" when its most frequent non-null value covers at least this share.
_NEAR_CONSTANT_THRESHOLD = 0.95
# Above this unique-ratio a (mostly complete) column is treated as a candidate identifier.
_IDENTIFIER_RATIO = 0.9
_MAX_EXAMPLES = 5
_MAX_MOST_COMMON = 10

# Characters that are invisible/zero-width and frequently sneak into pasted survey data.
_INVISIBLE_CHARS = ["​", "‌", "‍", "﻿", " ", " ", " "]


def _is_numeric(dtype: pl.DataType) -> bool:
    return dtype.is_numeric()


def _is_temporal(dtype: pl.DataType) -> bool:
    return dtype in (pl.Date, pl.Datetime, pl.Time, pl.Duration) or dtype.base_type() in (
        pl.Datetime,
        pl.Duration,
    )


def _is_string(dtype: pl.DataType) -> bool:
    return dtype in (pl.String, pl.Utf8, pl.Categorical) or dtype == pl.Object


def profile_dataset(dataset: Dataset, *, sample_rows: int = 100_000) -> DatasetProfile:
    """Compute a full profiling report for ``dataset``."""
    schema = dataset.schema
    columns = list(schema)
    n_rows = dataset.row_count()

    stats = _collect_aggregates(dataset, schema, n_rows)
    sample = dataset.frame.head(sample_rows).collect()

    col_profiles: list[ColumnProfile] = []
    for name in columns:
        col_profiles.append(
            _profile_column(name, schema[name], stats[name], sample.get_column(name), n_rows)
        )

    overview = _build_overview(dataset, col_profiles, n_rows, sample)
    return DatasetProfile(overview=overview, columns=col_profiles)


# --------------------------------------------------------------------------------------------
# Aggregates (single pass over the full frame)
# --------------------------------------------------------------------------------------------


def _collect_aggregates(
    dataset: Dataset, schema: dict[str, pl.DataType], n_rows: int
) -> dict[str, dict[str, object]]:
    """Return ``{column: {stat_name: value}}`` from a single lazy select + collect."""
    exprs: list[pl.Expr] = []
    for name, dtype in schema.items():
        exprs.append(pl.col(name).null_count().alias(f"{name}__nulls"))
        exprs.append(pl.col(name).n_unique().alias(f"{name}__nunique"))
        if _is_numeric(dtype):
            exprs += [
                pl.col(name).min().alias(f"{name}__min"),
                pl.col(name).max().alias(f"{name}__max"),
                pl.col(name).mean().alias(f"{name}__mean"),
                pl.col(name).median().alias(f"{name}__median"),
                pl.col(name).std().alias(f"{name}__std"),
                pl.col(name).quantile(0.25).alias(f"{name}__q25"),
                pl.col(name).quantile(0.75).alias(f"{name}__q75"),
            ]
        elif _is_temporal(dtype):
            exprs += [
                pl.col(name).min().alias(f"{name}__min"),
                pl.col(name).max().alias(f"{name}__max"),
            ]

    row = dataset.frame.select(exprs).collect().row(0, named=True)

    out: dict[str, dict[str, object]] = {name: {} for name in schema}
    for key, value in row.items():
        name, _, stat = key.rpartition("__")
        out[name][stat] = value
    return out


# --------------------------------------------------------------------------------------------
# Per-column profile
# --------------------------------------------------------------------------------------------


def _profile_column(
    name: str,
    dtype: pl.DataType,
    stats: dict[str, object],
    sample: pl.Series,
    n_rows: int,
) -> ColumnProfile:
    nulls = int(stats.get("nulls", 0) or 0)
    nunique = int(stats.get("nunique", 0) or 0)
    non_null = n_rows - nulls

    prof = ColumnProfile(
        name=name,
        dtype=str(dtype),
        count=non_null,
        missing=nulls,
        missing_pct=round(100 * nulls / n_rows, 2) if n_rows else 0.0,
        unique=nunique,
        cardinality_pct=round(100 * nunique / n_rows, 2) if n_rows else 0.0,
        min=stats.get("min"),
        max=stats.get("max"),
        mean=_as_float(stats.get("mean")),
        median=_as_float(stats.get("median")),
        std=_as_float(stats.get("std")),
        q25=_as_float(stats.get("q25")),
        q75=_as_float(stats.get("q75")),
    )

    # Flags derivable from counts alone.
    prof.is_empty = non_null == 0
    prof.is_constant = nunique <= 1 and non_null > 0
    prof.semantic_type = _infer_semantic_type(dtype, prof, n_rows)

    # Examples & most-common from the sample (drop nulls first).
    sample_nn = sample.drop_nulls()
    if sample_nn.len():
        prof.examples = sample_nn.head(_MAX_EXAMPLES).to_list()
        # Fixed names: value_counts() refuses a column that is itself called "count".
        vc = sample_nn.alias("value").value_counts(sort=True, name="n").head(_MAX_MOST_COMMON)
        prof.most_common = list(zip(vc.get_column("value").to_list(), vc.get_column("n").to_list()))
        top_share = (vc.get_column("n")[0] / sample_nn.len()) if vc.height else 0.0
        prof.is_nearly_constant = (not prof.is_constant) and top_share >= _NEAR_CONSTANT_THRESHOLD

    # String-quality checks run only on text-like columns.
    if _is_string(dtype):
        _inspect_string_quality(prof, sample_nn)

    _annotate_notes(prof, dtype, n_rows)
    return prof


def _inspect_string_quality(prof: ColumnProfile, sample_nn: pl.Series) -> None:
    """Flag whitespace, invisible characters, malformed numbers/dates and odd Unicode."""
    if sample_nn.len() == 0:
        return
    try:
        s = sample_nn.cast(pl.String)
    except Exception:
        return

    # Leading / trailing whitespace.
    prof.has_leading_trailing_ws = bool((s != s.str.strip_chars()).any())

    # Invisible / zero-width characters.
    invisible_pattern = "|".join(map(_escape, _INVISIBLE_CHARS))
    prof.has_invisible_chars = bool(s.str.contains(invisible_pattern).any())

    # Unexpected Unicode: control characters or replacement char.
    prof.has_unexpected_unicode = any(_has_odd_unicode(v) for v in s.head(2000).to_list())

    # Does the column *look* numeric but contain non-parseable values?
    text = pl.DataFrame({"v": s})
    decimal = parsing.guess_decimal(s)
    parseable = text.select(parsing.float_expr("v", decimal)).to_series().is_not_null().sum()
    if parseable / s.len() >= 0.8:
        prof.numeric_text_decimal = decimal
        prof.has_malformed_numbers = parseable < s.len()

    # Does it look date-like but with some unparseable values?
    if _looks_date_like(s):
        parsed = text.select(parsing.datetime_expr("v", parsing.guess_dayfirst(s))).to_series()
        ok = parsed.is_not_null().sum()
        prof.is_date_text = ok / s.len() >= 0.5
        prof.has_malformed_dates = 0 < ok < s.len()


def _annotate_notes(prof: ColumnProfile, dtype: pl.DataType, n_rows: int) -> None:
    if prof.is_empty:
        prof.notes.append("Column is entirely empty.")
    if prof.is_constant:
        prof.notes.append("Constant column (single value).")
    if prof.is_nearly_constant:
        prof.notes.append("Nearly constant (>95% one value).")
    if prof.semantic_type == SemanticType.IDENTIFIER:
        prof.notes.append("High cardinality — possible identifier.")
    if prof.numeric_text_decimal == "," and not prof.has_malformed_numbers:
        prof.notes.append("Numbers with a decimal comma, stored as text.")
    if prof.has_malformed_numbers:
        prof.notes.append("Looks numeric but some values fail to parse.")
    if prof.has_malformed_dates:
        prof.notes.append("Looks like dates but some values fail to parse.")
    if prof.has_invisible_chars:
        prof.notes.append("Contains invisible/zero-width characters.")
    if prof.has_leading_trailing_ws:
        prof.notes.append("Contains leading/trailing whitespace.")


def _infer_semantic_type(dtype: pl.DataType, prof: ColumnProfile, n_rows: int) -> SemanticType:
    if prof.is_empty:
        return SemanticType.EMPTY
    if prof.is_constant:
        return SemanticType.CONSTANT
    if dtype == pl.Boolean:
        return SemanticType.BOOLEAN
    if dtype in (pl.Date,):
        return SemanticType.DATE
    if _is_temporal(dtype):
        return SemanticType.DATETIME
    high_cardinality = bool(n_rows and prof.cardinality_pct >= _IDENTIFIER_RATIO * 100)
    if dtype.is_integer():
        # A high-cardinality integer is only an identifier when its NAME signals one (id, code,
        # key…). Otherwise a unique-in-this-sample measure (age, income) must stay numeric — this
        # avoids mislabelling continuous variables as IDs, especially on small samples.
        if high_cardinality and _looks_like_id_name(prof.name):
            return SemanticType.IDENTIFIER
        return SemanticType.INTEGER
    if dtype.is_float():
        return SemanticType.FLOAT
    if dtype == pl.Categorical:
        return SemanticType.CATEGORICAL
    # String: decide identifier vs categorical vs free text.
    if _is_string(dtype):
        if high_cardinality:
            return SemanticType.IDENTIFIER if _looks_like_id_name(prof.name) else SemanticType.TEXT
        if prof.unique <= max(20, n_rows * 0.05):
            return SemanticType.CATEGORICAL
        return SemanticType.TEXT
    return SemanticType.UNKNOWN


# --------------------------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------------------------


def _build_overview(
    dataset: Dataset,
    col_profiles: list[ColumnProfile],
    n_rows: int,
    sample: pl.DataFrame,
) -> OverviewProfile:
    # Duplicate rows: exact, streaming (n_rows minus number of distinct full rows).
    distinct = int(dataset.frame.unique().select(pl.len()).collect().item()) if n_rows else 0
    duplicates = max(0, n_rows - distinct)

    candidate_keys = [
        c.name
        for c in col_profiles
        if c.missing == 0 and c.unique == n_rows and n_rows > 0 and not c.is_constant
    ]
    candidate_ids = [
        c.name
        for c in col_profiles
        if c.name not in candidate_keys
        and n_rows > 0
        and c.cardinality_pct >= _IDENTIFIER_RATIO * 100
    ]

    return OverviewProfile(
        n_rows=n_rows,
        n_columns=len(col_profiles),
        memory_bytes=dataset.estimated_memory_bytes(),
        duplicate_rows=duplicates,
        candidate_primary_keys=candidate_keys,
        candidate_identifiers=candidate_ids,
        constant_columns=[c.name for c in col_profiles if c.is_constant],
        empty_columns=[c.name for c in col_profiles if c.is_empty],
    )


# --------------------------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------------------------


_ID_TOKENS = {"id", "ids", "code", "key", "uuid", "guid", "no", "num", "number", "ssn", "isbn",
              "index", "idx", "pk"}


def _looks_like_id_name(name: str) -> bool:
    """True when a column name suggests an identifier (e.g. 'id', 'resp_id', 'user_code')."""
    lowered = name.strip().lower()
    if lowered.endswith("id") or lowered.endswith("_id"):
        return True
    tokens = re.split(r"[\s_\-.]+", lowered)
    return any(tok in _ID_TOKENS for tok in tokens)


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _escape(ch: str) -> str:
    return "\\u" + format(ord(ch), "04x")


def _has_odd_unicode(value: object) -> bool:
    if not isinstance(value, str):
        return False
    for ch in value:
        if ch in ("\n", "\r", "\t"):
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("C"):  # control / format / surrogate / private-use / unassigned
            return True
        if ch == "�":  # Unicode replacement character — a decode error made visible
            return True
    return False


def _looks_date_like(s: pl.Series) -> bool:
    head = s.head(200).to_list()
    if not head:
        return False
    hits = sum(1 for v in head if isinstance(v, str) and _date_shaped(v))
    return hits / len(head) >= 0.6


def _date_shaped(text: str) -> bool:
    text = text.strip()
    if not text:
        return False
    digits = sum(c.isdigit() for c in text)
    seps = sum(c in "-/.:T " for c in text)
    return digits >= 4 and seps >= 1 and len(text) <= 32
