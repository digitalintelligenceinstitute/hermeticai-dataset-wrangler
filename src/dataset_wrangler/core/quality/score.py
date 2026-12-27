"""A summary data-quality score derived from the profile (and, optionally, a validation report).

Four dimensions, each 0–100, combined into a weighted overall score with a letter grade:

  * **completeness** — how few cells are missing.
  * **uniqueness**   — how few duplicate rows there are.
  * **consistency**  — how few columns show shape problems (whitespace, invisible chars,
    unexpected Unicode, mixed types).
  * **validity**     — how few columns look malformed (bad numbers/dates); if a
    :class:`ValidationReport` is supplied, its pass rate is used instead.

Everything is computed from the already-collected :class:`DatasetProfile`, so scoring is cheap and
adds no extra passes over the data.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dataset_wrangler.core.i18n import grouped, tr
from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile

# Relative weights of the four dimensions in the overall score.
_WEIGHTS = {"completeness": 0.30, "validity": 0.30, "consistency": 0.20, "uniqueness": 0.20}


@dataclass
class QualityScore:
    """Per-dimension quality scores (0–100) plus a weighted overall score and grade."""

    completeness: float = 100.0
    uniqueness: float = 100.0
    consistency: float = 100.0
    validity: float = 100.0
    overall: float = 100.0
    grade: str = "A"
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "overall": self.overall,
            "grade": self.grade,
            "completeness": self.completeness,
            "uniqueness": self.uniqueness,
            "consistency": self.consistency,
            "validity": self.validity,
            "notes": list(self.notes),
        }


def _grade(score: float) -> str:
    for threshold, letter in ((90, "A"), (80, "B"), (70, "C"), (60, "D")):
        if score >= threshold:
            return letter
    return "F"


def _has_consistency_issue(col: ColumnProfile) -> bool:
    return (
        col.has_leading_trailing_ws
        or col.has_invisible_chars
        or col.has_unexpected_unicode
        or col.is_mixed_type
    )


def _has_validity_issue(col: ColumnProfile) -> bool:
    return col.has_malformed_numbers or col.has_malformed_dates


def compute_quality_score(
    profile: DatasetProfile, validation_pass_rate: float | None = None
) -> QualityScore:
    """Compute the four-dimension quality score for ``profile``.

    ``validation_pass_rate`` (0–1), when given, drives the validity dimension instead of the
    heuristic malformed-column count.
    """
    ov = profile.overview
    n_rows, n_cols = ov.n_rows, ov.n_columns

    # Completeness: fraction of non-missing cells.
    total_cells = n_rows * n_cols
    missing_cells = sum(c.missing for c in profile.columns)
    completeness = 100.0 if total_cells == 0 else 100.0 * (1 - missing_cells / total_cells)

    # Uniqueness: fraction of non-duplicate rows.
    uniqueness = 100.0 if n_rows == 0 else 100.0 * (1 - ov.duplicate_rows / n_rows)

    # Consistency: fraction of columns without shape issues.
    if n_cols == 0:
        consistency = 100.0
    else:
        bad = sum(1 for c in profile.columns if _has_consistency_issue(c))
        consistency = 100.0 * (1 - bad / n_cols)

    # Validity: validation pass-rate if available, else fraction of non-malformed columns.
    if validation_pass_rate is not None:
        validity = 100.0 * validation_pass_rate
    elif n_cols == 0:
        validity = 100.0
    else:
        bad = sum(1 for c in profile.columns if _has_validity_issue(c))
        validity = 100.0 * (1 - bad / n_cols)

    dims = {
        "completeness": completeness,
        "uniqueness": uniqueness,
        "consistency": consistency,
        "validity": validity,
    }
    overall = sum(dims[k] * w for k, w in _WEIGHTS.items())

    return QualityScore(
        completeness=round(completeness, 1),
        uniqueness=round(uniqueness, 1),
        consistency=round(consistency, 1),
        validity=round(validity, 1),
        overall=round(overall, 1),
        grade=_grade(overall),
        notes=_build_notes(profile),
    )


def _build_notes(profile: DatasetProfile, limit: int = 6) -> list[str]:
    """Human-readable pointers to the biggest quality problems, worst first."""
    notes: list[str] = []
    ov = profile.overview

    if ov.duplicate_rows:
        notes.append(tr("score.duplicates", n=grouped(ov.duplicate_rows)))

    # Columns with the most missing data.
    missing = sorted(
        (c for c in profile.columns if c.missing_pct > 0),
        key=lambda c: c.missing_pct, reverse=True,
    )
    for col in missing[:3]:
        notes.append(tr("score.missing", column=col.name, pct=f"{col.missing_pct:.1f}"))

    for col in profile.columns:
        if _has_validity_issue(col):
            notes.append(tr("score.malformed", column=col.name))
        elif _has_consistency_issue(col):
            notes.append(tr("score.whitespace", column=col.name))
        if len(notes) >= limit:
            break

    return notes[:limit]
