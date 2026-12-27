"""Fuzzy clustering of category variants.

Groups string values that are *probably the same category* written differently — e.g.
``New York`` / ``new york`` / ``NEW YORK`` / `` New York `` — so they can be collapsed to one
canonical form via a :class:`RemapValues` command.

Method: values are normalised (casefold, strip, collapse whitespace, strip accents) to form a
comparison key, then greedily clustered with RapidFuzz similarity. The canonical label for a
cluster is its **most frequent** original value, which keeps the user's dominant spelling. Spellings
that differ only in letter case count together, so a typo cannot win just because the correct word
was written in two ways.

Similarity alone is dangerous on survey answers: *Katılıyorum* and *Katılmıyorum* are 96 % alike and
mean the opposite. Two safeguards follow from that. Pairs that differ by a negation or by a number
are never joined, and every member that differs by more than letter case or spacing is reported in
:attr:`ValueCluster.uncertain` so the UI can ask before merging it.
"""

from __future__ import annotations

import re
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
    #: Members that differ from the canonical value by more than letter case and spacing. They may
    #: be typos or genuinely different categories; only a person can tell.
    uncertain: set[str] = field(default_factory=set)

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
    text = text.casefold().replace("ı", "i")
    return " ".join(text.split())


def _same_apart_from_case(a: str, b: str) -> bool:
    """True when two spellings differ only in letter case, spacing or invisible characters.

    Letter case is compared under Turkish and under English rules, because ``IZMIR`` and ``İZMİR``
    are both upper-case forms of ``izmir`` depending on the keyboard they were typed on.
    """

    def tidy(text: str) -> str:
        text = unicodedata.normalize("NFKC", text)
        text = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
        return " ".join(text.split())

    a, b = tidy(a), tidy(b)
    turkish = (a.replace("I", "ı").replace("İ", "i").lower(),
               b.replace("I", "ı").replace("İ", "i").lower())
    english = a.replace("İ", "i").lower(), b.replace("İ", "i").lower()
    return turkish[0] == turkish[1] or english[0] == english[1]


# Words that reverse the meaning of an answer (normalised form).
_NEGATIONS = {"not", "no", "non", "never", "none", "without", "degil", "yok", "hayir", "hic", "asla"}
_NEGATIVE_PREFIXES = ("dis", "un", "in", "im", "ir", "il", "non")
# Turkish negates verbs with an infix (katil-iyorum / katil-MIyorum, begen-dim / begen-ME-dim) and
# adjectives with a suffix (basari-LI / basari-SIZ).
_TR_NEGATIVE_INFIX = re.compile(r"m(?=[iu]yor)|m[ae](?=[dymzs])|[ae]m(?=[iu]yor)")


def _means_the_opposite(a: str, b: str) -> bool:
    """True when two normalised values look alike but differ by a negation or by a number."""
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return True  # "Grade 10" / "Grade 11", "18-24" / "25-34"
    words_a, words_b = a.split(), b.split()

    def negations(words: list[str]) -> int:
        return sum(w.endswith("n't") or w in _NEGATIONS or w.startswith("degil") for w in words)

    if negations(words_a) != negations(words_b):
        return True
    only_a = [w for w in words_a if w not in words_b]
    only_b = [w for w in words_b if w not in words_a]
    return any(_negates(x, y) or _negates(y, x) for x in only_a for y in only_b)


def _negates(negative: str, positive: str) -> bool:
    """True when ``negative`` is ``positive`` with a negating prefix, infix or suffix."""
    if any(negative == prefix + positive for prefix in _NEGATIVE_PREFIXES):
        return True
    for match in _TR_NEGATIVE_INFIX.finditer(negative):
        stem, ending = negative[: match.start()], negative[match.end():]
        softened = re.sub(r"t$", "d", stem)  # git-mi-yor / gid-iyor
        if positive in (stem + ending, stem[:-1] + ending, softened + ending) or (
            positive.startswith(stem) and positive.endswith(ending) and len(ending) >= 4
        ):
            return True
    stem = re.sub(r"s[iu]z", "", negative, count=1)
    return stem != negative and stem == re.sub(r"l[iu]", "", positive, count=1)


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
    by_key: dict[str, list[str]] = {}
    for value in distinct:
        by_key.setdefault(_normalise(value), []).append(value)

    assigned: set[str] = set()
    clusters: list[ValueCluster] = []

    for key in by_key:
        if key in assigned:
            continue
        assigned.add(key)
        group = list(by_key[key])
        for other in by_key:
            if other in assigned or scorer(key, other) < threshold:
                continue
            if _means_the_opposite(key, other):
                continue
            assigned.add(other)
            group += by_key[other]

        # Equally frequent spellings: prefer one with a capital ("İzmir" over "izmir").
        members = sorted(
            ((m, counts[m]) for m in group), key=lambda mc: (-mc[1], mc[0].islower(), mc[0])
        )
        canonical = _dominant_spelling(members)
        cluster = ValueCluster(
            canonical=canonical,
            members=members,
            uncertain={m for m, _ in members if not _same_apart_from_case(m, canonical)},
        )
        if cluster.size >= min_cluster_size:
            clusters.append(cluster)

    # Surface the biggest problems first (most total occurrences).
    clusters.sort(key=lambda c: c.total_count, reverse=True)
    return clusters


def _dominant_spelling(members: list[tuple[str, int]]) -> str:
    """The most frequent spelling of the most frequent word (``members`` is sorted by count)."""
    families: list[list[tuple[str, int]]] = []
    for member in members:
        for family in families:
            if _same_apart_from_case(member[0], family[0][0]):
                family.append(member)
                break
        else:
            families.append([member])
    # max() keeps the first of equals, i.e. the family of the most frequent spelling.
    return max(families, key=lambda family: sum(count for _, count in family))[0][0]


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
