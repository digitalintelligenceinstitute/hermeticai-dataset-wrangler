"""Fuzzy clustering of category variants.

Groups string values that are *probably the same category* written differently — e.g.
``New York`` / ``new york`` / ``NEW YORK`` / `` New York `` — so they can be collapsed to one
canonical form via a :class:`RemapValues` command.

Method: values are normalised (casefold, strip, collapse whitespace, strip accents) to form a
comparison key, then greedily clustered with RapidFuzz similarity. The canonical label for a
cluster is its **most frequent** original value, which keeps the user's dominant spelling.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field

import polars as pl
from rapidfuzz import fuzz

# Comparison functions RapidFuzz offers; keys are what callers/UI pass as ``method``.
_SCORERS = {
    "ratio": fuzz.ratio,
    "token_sort_ratio": fuzz.token_sort_ratio,
    "token_set_ratio": fuzz.token_set_ratio,
}

# Guard against O(n^2) blow-up on free-text columns: only cluster up to this many distinct values.
DEFAULT_MAX_VALUES = 2000


@dataclass
class ValueCluster:
    """A group of variant spellings believed to denote the same category."""

    canonical: str
    #: (value, occurrence-count) pairs, most frequent first; includes the canonical value.
    members: list[tuple[str, int]] = field(default_factory=list)

    @property
    def size(self) -> int:
        """Number of distinct variants in the cluster."""
        return len(self.members)

    @property
    def total_count(self) -> int:
        return sum(count for _, count in self.members)

    def mapping(self) -> dict[str, str]:
        """``{variant: canonical}`` for every non-canonical member (ready for RemapValues)."""
        return {value: self.canonical for value, _ in self.members if value != self.canonical}

    def summary(self) -> str:
        variants = ", ".join(f"{v!r}({c})" for v, c in self.members)
        return f"{self.canonical!r} ← {variants}"


def _normalise(text: str) -> str:
    """Casefold, strip, collapse internal whitespace, and remove accents for comparison."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.casefold().split())


def cluster_values(
    values: pl.Series | list[str],
    *,
    threshold: float = 90.0,
    method: str = "token_sort_ratio",
    max_values: int = DEFAULT_MAX_VALUES,
    min_cluster_size: int = 2,
) -> list[ValueCluster]:
    """Cluster the distinct strings in ``values`` and return only multi-variant clusters.

    Args:
        values: the raw column values (with repetition) or a list of strings.
        threshold: RapidFuzz similarity (0–100) required to join two variants.
        method: one of ``ratio`` / ``token_sort_ratio`` / ``token_set_ratio``.
        max_values: cap on distinct values considered (protects against huge free-text columns).
        min_cluster_size: only return clusters with at least this many distinct variants.
    """
    scorer = _SCORERS.get(method, fuzz.token_sort_ratio)
    counts = _count_values(values)
    if not counts:
        return []

    # Consider the most frequent distinct values first (both for the cap and for canonical choice).
    distinct = [v for v, _ in counts.most_common(max_values)]
    norm = {v: _normalise(v) for v in distinct}

    assigned: set[str] = set()
    clusters: list[ValueCluster] = []

    for value in distinct:
        if value in assigned:
            continue
        assigned.add(value)
        group = [value]
        key = norm[value]
        for other in distinct:
            if other in assigned:
                continue
            if scorer(key, norm[other]) >= threshold:
                assigned.add(other)
                group.append(other)

        members = sorted(((m, counts[m]) for m in group), key=lambda mc: (-mc[1], mc[0]))
        cluster = ValueCluster(canonical=members[0][0], members=members)
        if cluster.size >= min_cluster_size:
            clusters.append(cluster)

    # Surface the biggest problems first (most total occurrences).
    clusters.sort(key=lambda c: c.total_count, reverse=True)
    return clusters


def cluster_column(
    dataset: object, column: str, **kwargs: object
) -> list[ValueCluster]:
    """Convenience: cluster a column of a :class:`Dataset` (imported lazily to avoid a cycle)."""
    from dataset_wrangler.core.engine.dataset import Dataset

    assert isinstance(dataset, Dataset)
    series = dataset.frame.select(pl.col(column).cast(pl.String)).collect().get_column(column)
    return cluster_values(series, **kwargs)  # type: ignore[arg-type]


def _count_values(values: pl.Series | list[str]) -> Counter[str]:
    if isinstance(values, pl.Series):
        values = values.drop_nulls().cast(pl.String).to_list()
    return Counter(v for v in values if v is not None)
