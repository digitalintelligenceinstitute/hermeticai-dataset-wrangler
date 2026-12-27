"""Questions one asks of questionnaire data before changing it.

* :func:`reliability` — Cronbach's alpha of a scale, and which items do not fit it;
* :func:`suggest_missing_codes` — values that look like "no answer";
* :func:`suggest_answer_order` — the natural order of worded answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr

# --------------------------------------------------------------------------------------------
# Reliability
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ItemStats:
    """How one item relates to the rest of its scale."""

    name: str
    mean: float
    std: float
    #: Correlation with the sum of the *other* items. Negative: probably worded the other way round.
    rest_correlation: float | None
    #: Alpha of the scale without this item (None when only one item would be left).
    alpha_without: float | None


@dataclass(frozen=True)
class Reliability:
    alpha: float | None
    #: People who answered every item; the others are left out.
    n_used: int
    n_total: int
    items: list[ItemStats] = field(default_factory=list)

    def reversed_candidates(self) -> list[str]:
        """Items that run against the rest of the scale."""
        return [i.name for i in self.items
                if i.rest_correlation is not None and i.rest_correlation < 0]


def reliability(dataset: Dataset, columns: list[str]) -> Reliability:
    """Cronbach's alpha of ``columns`` (raw, sample variances, complete answers only)."""
    if len(columns) < 2:
        raise ValueError(tr("error.scale_items"))
    for column in columns:
        dtype = dataset.dtype_of(column)
        if not dtype.is_numeric():
            raise ValueError(tr("error.not_numeric", column=column, dtype=dtype))
    everyone = dataset.frame.select(pl.col(columns).cast(pl.Float64)).collect()
    frame = everyone.drop_nulls()
    items = []
    for name in columns:
        others = [c for c in columns if c != name]
        rest = frame.select(pl.sum_horizontal(others)).to_series()
        items.append(ItemStats(
            name=name,
            mean=frame[name].mean() if frame.height else float("nan"),  # type: ignore[arg-type]
            std=frame[name].std() or 0.0,  # type: ignore[arg-type]
            rest_correlation=_correlation(frame[name], rest),
            alpha_without=_alpha(frame.select(others)) if len(others) > 1 else None,
        ))
    return Reliability(_alpha(frame), frame.height, everyone.height, items)


def _alpha(items: pl.DataFrame) -> float | None:
    k = items.width
    if items.height < 2:
        return None
    total = items.sum_horizontal().var()
    if not total:
        return None  # everybody has the same total: there is nothing to be consistent about
    parts = sum(column.var() for column in items)
    return k / (k - 1) * (1 - parts / total)


def _correlation(a: pl.Series, b: pl.Series) -> float | None:
    if a.len() < 2 or not a.std() or not b.std():
        return None
    return pl.select(pl.corr(a, b)).item()


# --------------------------------------------------------------------------------------------
# Missing-value codes
# --------------------------------------------------------------------------------------------

_NUMBER_CODES = [-1, -8, -9, -77, -88, -99, -999, 77, 88, 97, 98, 99, 777, 888, 997, 998, 999, 9999]
_WORD_CODES = {
    "yok", "cevap yok", "yanıt yok", "cevapsız", "yanıtsız", "cevap vermedi", "yanıt vermedi",
    "bilinmiyor", "belirtilmemiş", "belirsiz", "boş", "na", "n/a", "n.a.", "nan", "null", "none",
    "missing", "no answer", "no response", "not answered", "refused", "unknown", "-", "--", ".",
    "?", "#n/a", "#yok", "#null!",
}


def suggest_missing_codes(
    dataset: Dataset, columns: list[str] | None = None
) -> dict[str, list[int | float | str]]:
    """``{column: codes}`` for values that probably mean "no answer".

    A number is only suggested when it lies far outside the other values: 99 is a code among
    answers from 1 to 5, but an age among ages.
    """
    found: dict[str, list[int | float | str]] = {}
    for name in columns or dataset.columns:
        dtype = dataset.dtype_of(name)
        if dtype.is_numeric():
            codes: list[int | float | str] = list(_number_codes(dataset, name))
        elif dtype == pl.String:
            values = dataset.frame.select(pl.col(name).str.strip_chars().unique()).collect()
            codes = sorted(v for v in values[name].drop_nulls()
                           if v.replace("İ", "i").replace("I", "ı").lower() in _WORD_CODES
                           or v.lower() in _WORD_CODES)
        else:
            continue
        if codes:
            found[name] = codes
    return found


def _number_codes(dataset: Dataset, name: str) -> list[int]:
    column = pl.col(name)
    is_code = pl.any_horizontal(column == code for code in _NUMBER_CODES)
    ends = dataset.frame.select(
        column.filter(~is_code).min().alias("low"), column.filter(~is_code).max().alias("high"),
        column.filter(is_code).unique().sort().implode().alias("codes"),
    ).collect().row(0, named=True)
    low, high = ends["low"], ends["high"]
    if low is None or high is None:
        return []
    span = max(high - low, 1)
    return [int(code) for code in ends["codes"]
            if (code > high + span and code > 2 * high) or (code < 0 <= low)]


# --------------------------------------------------------------------------------------------
# Order of worded answers
# --------------------------------------------------------------------------------------------

# Each list runs from the lowest to the highest answer. Lower-case, spaces collapsed.
_SCALES = [
    ["kesinlikle katılmıyorum", "katılmıyorum", "kısmen katılmıyorum",
     "kararsızım|ne katılıyorum ne katılmıyorum|fikrim yok", "kısmen katılıyorum", "katılıyorum",
     "kesinlikle katılıyorum|tamamen katılıyorum"],
    ["hiç katılmıyorum", "katılmıyorum", "kararsızım", "katılıyorum", "tamamen katılıyorum"],
    ["hiçbir zaman|asla|hiç", "nadiren|ender", "bazen|ara sıra",
     "sık sık|sıklıkla|çoğu zaman|genellikle",
     "her zaman|daima"],
    ["hiç memnun değilim|çok memnuniyetsizim", "memnun değilim|memnuniyetsizim",
     "kararsızım|ne memnunum ne değilim|orta", "memnunum", "çok memnunum"],
    ["çok kötü", "kötü", "orta|ne iyi ne kötü|idare eder", "iyi", "çok iyi|mükemmel"],
    ["çok düşük", "düşük", "orta", "yüksek", "çok yüksek"],
    ["çok az", "az", "orta", "çok|fazla", "çok fazla|pek çok"],
    ["hayır", "evet"],
    ["strongly disagree", "disagree", "somewhat disagree",
     "neither agree nor disagree|neutral|undecided", "somewhat agree", "agree", "strongly agree"],
    ["never", "rarely|seldom", "sometimes|occasionally", "often|frequently|usually", "always"],
    ["very dissatisfied", "dissatisfied", "neutral|neither satisfied nor dissatisfied", "satisfied",
     "very satisfied"],
    ["very poor|very bad", "poor|bad", "fair|average|ok", "good", "very good|excellent"],
    ["very low", "low", "medium|moderate", "high", "very high"],
    ["no", "yes"],
]


def _key(answer: str) -> str:
    text = answer.replace("I", "ı").replace("İ", "i").lower()
    return re.sub(r"\s+", " ", text).strip()


def suggest_answer_order(answers: list[str]) -> list[str] | None:
    """Sort worded answers from low to high, or None when they are not a scale known here."""
    for scale in _SCALES:
        rank = {word: i for i, step in enumerate(scale) for word in step.split("|")}
        # English answers written in capitals would otherwise get a dotless i.
        keys = {a: next((k for k in (_key(a), " ".join(a.lower().split())) if k in rank), None)
                for a in answers}
        if answers and all(keys.values()):
            return sorted(answers, key=lambda a: rank[keys[a]])  # type: ignore[index]
    return None
