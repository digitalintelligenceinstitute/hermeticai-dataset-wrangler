"""Questions that fit the open dataset, for people who do not know yet what the assistant can do."""

from __future__ import annotations

import re
from collections import defaultdict

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile, SemanticType

_NUMBERS = (SemanticType.INTEGER, SemanticType.FLOAT)


def example_questions(profile: DatasetProfile, count: int = 4) -> list[str]:
    """Up to ``count`` questions, the ones about something found in the data first."""
    found = [
        _about_scale(profile.columns),
        _about_dates(profile.columns),
        _about_spellings(profile.columns),
        _about_gaps(profile.columns),
    ]
    always = [tr("example.first_steps"), tr("example.missing"), tr("example.duplicates")]
    return list(dict.fromkeys([question for question in found if question] + always))[:count]


def _about_scale(columns: list[ColumnProfile]) -> str:
    """Items of a scale: m1, m2, m3 … with a handful of whole numbers as answers."""
    items: dict[str, list[str]] = defaultdict(list)
    for column in columns:
        name = re.fullmatch(r"(\D+?)_?\d+", column.name)
        # One or two codes such as 99 for "no answer" may come on top of the answers.
        if name and column.semantic_type == SemanticType.INTEGER and 3 <= column.unique <= 13:
            items[name[1]].append(column.name)
    names = max(items.values(), key=len, default=[])
    if len(names) < 3:
        return ""
    return tr("example.scale", first=names[0], last=names[-1])


def _about_dates(columns: list[ColumnProfile]) -> str:
    column = next((c for c in columns if c.has_malformed_dates), None)
    return tr("example.dates", column=column.name) if column else ""


def _about_spellings(columns: list[ColumnProfile]) -> str:
    """A category in which some answers differ only in case or spaces."""
    for column in columns:
        values = [str(value) for value, _ in column.most_common if isinstance(value, str)]
        same = {" ".join(value.split()).casefold() for value in values}
        if column.semantic_type == SemanticType.CATEGORICAL and len(same) < len(values):
            return tr("example.spellings", column=column.name)
    return ""


def _about_gaps(columns: list[ColumnProfile]) -> str:
    gaps = [c for c in columns if 0 < c.missing_pct < 60 and c.semantic_type in _NUMBERS]
    column = max(gaps, key=lambda c: c.missing_pct, default=None)
    return tr("example.gaps", column=column.name) if column else ""
