"""Questionnaire tools, checked against numbers worked out independently."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.survey import (
    reliability,
    suggest_answer_order,
    suggest_missing_codes,
)
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.survey_commands import (
    CodeAnswers,
    MarkMissing,
    ReverseCode,
    ScaleScore,
)


def _dataset(**columns: list) -> Dataset:
    return Dataset.from_frame(pl.DataFrame(columns))


def _column(dataset: Dataset, name: str) -> list:
    return dataset.collect().get_column(name).to_list()


def test_alpha_matches_a_published_formula() -> None:
    rng = np.random.default_rng(0)
    trait = rng.normal(size=400)
    scores = np.clip(np.round(3 + trait[:, None] + rng.normal(size=(400, 5))), 1, 5)
    dataset = Dataset.from_frame(pl.DataFrame({f"m{i}": scores[:, i] for i in range(5)}))
    # Independent route: alpha from the covariance matrix.
    cov = np.cov(scores, rowvar=False)
    expected = 5 / 4 * (1 - np.trace(cov) / cov.sum())
    result = reliability(dataset, [f"m{i}" for i in range(5)])
    assert result.alpha == pytest.approx(expected)
    rest = scores[:, 1:].sum(axis=1)
    assert result.items[0].rest_correlation == pytest.approx(np.corrcoef(scores[:, 0], rest)[0, 1])
    cov4 = np.cov(scores[:, 1:], rowvar=False)
    assert result.items[0].alpha_without == pytest.approx(4 / 3 * (1 - np.trace(cov4) / cov4.sum()))
    assert result.reversed_candidates() == []


def test_a_reversed_item_is_found_and_fixing_it_raises_alpha() -> None:
    dataset = _dataset(a=[1, 2, 3, 4, 5, None], b=[1, 2, 3, 5, 5, 1], c=[5, 4, 3, 2, 1, 3])
    before = reliability(dataset, ["a", "b", "c"])
    assert before.reversed_candidates() == ["c"]
    assert (before.n_used, before.n_total) == (5, 6)
    fixed = ReverseCode(["c"], 1, 5).apply(dataset)
    after = reliability(fixed, ["a", "b", "c_r"])
    assert after.alpha > 0.9 > before.alpha


def test_alpha_without_any_variation_is_undefined() -> None:
    assert reliability(_dataset(a=[3, 3, 3], b=[2, 2, 2]), ["a", "b"]).alpha is None
    with pytest.raises(ValueError, match="at least two"):
        reliability(_dataset(a=[1, 2]), ["a"])


def test_reversing_refuses_values_that_are_not_on_the_scale() -> None:
    dataset = _dataset(q=[1, 5, 99])
    with pytest.raises(ValueError, match="99"):
        ReverseCode(["q"], 1, 5).apply(dataset)
    cleaned = MarkMissing(["q"], [99]).apply(dataset)
    assert _column(ReverseCode(["q"], 1, 5).apply(cleaned), "q_r") == [5, 1, None]


def test_reversing_moves_the_value_labels_along() -> None:
    dataset = _dataset(q=[1, 2, 3]).with_labels("q", value_labels={1: "Az", 2: "Orta", 3: "Çok"})
    result = ReverseCode(["q"], 1, 3).apply(dataset)
    assert result.value_labels["q_r"] == {3: "Az", 2: "Orta", 1: "Çok"}
    assert result.value_labels["q"] == {1: "Az", 2: "Orta", 3: "Çok"}


def test_scores_need_enough_answers() -> None:
    dataset = _dataset(a=[1, 2, None, None], b=[3, None, 4, None], c=[5, 4, None, None])
    assert _column(ScaleScore(["a", "b", "c"], "s").apply(dataset), "s") == [3, None, None, None]
    assert _column(ScaleScore(["a", "b", "c"], "s", min_valid=2).apply(dataset), "s") == [
        3, 3, None, None]
    # A sum over 2 of 3 answers is scaled up, so it stays comparable with complete ones.
    assert _column(ScaleScore(["a", "b", "c"], "s", "sum", 2).apply(dataset), "s") == [
        9, 9, None, None]


def test_missing_codes_are_told_apart_from_real_values() -> None:
    dataset = _dataset(
        likert=[1, 5, 3, 99], age=[18, 77, 64, 99], score=[-1, 4, 2, 3], temperature=[-9, -4, 3, 8],
        city=["Ankara", " YOK ", "Cevap yok", "İzmir"], note=["-", "iyi", "yoktu", None],
    )
    assert suggest_missing_codes(dataset) == {
        "likert": [99], "score": [-1], "city": ["Cevap yok", "YOK"], "note": ["-"]}


def test_codes_are_only_blanked_where_they_are_codes() -> None:
    dataset = _dataset(n=[99, 1, 199], t=["99", " 99 ", "1999"], b=[True, False, None])
    result = MarkMissing(None, [99]).apply(dataset)
    assert _column(result, "n") == [None, 1, 199]
    assert _column(result, "t") == [None, None, "1999"]
    assert _column(result, "b") == [True, False, None]


def test_worded_answers_get_the_given_numbers() -> None:
    words = ["Katılıyorum", "Kararsızım", "Kesinlikle katılmıyorum", None, "?"]
    order = suggest_answer_order([w for w in words if w and w != "?"])
    assert order == ["Kesinlikle katılmıyorum", "Kararsızım", "Katılıyorum"]
    result = CodeAnswers(["q"], {w: i for i, w in enumerate(order, 1)}).apply(_dataset(q=words))
    assert _column(result, "q") == [3, 2, 1, None, None]
    assert result.value_labels["q"] == {1: order[0], 2: order[1], 3: order[2]}


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        (["HER ZAMAN", "Bazen", "hiçbir zaman"], ["hiçbir zaman", "Bazen", "HER ZAMAN"]),
        (["AGREE", "Strongly Disagree"], ["Strongly Disagree", "AGREE"]),
        (["Evet", "Hayır"], ["Hayır", "Evet"]),
        (["Ankara", "Bazen"], None),
        ([], None),
    ],
)
def test_answer_order(answers, expected) -> None:
    assert suggest_answer_order(answers) == expected


def test_steps_survive_being_saved() -> None:
    for command in (
        MarkMissing(None, [99, "yok"]), CodeAnswers(["a"], {"x": 1}, "_k"),
        ReverseCode(["a"], 1, 5), ScaleScore(["a", "b"], "s", "sum", 1),
    ):
        assert command_from_dict(command.to_dict()).params() == command.params()
