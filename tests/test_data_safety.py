"""Regressions for steps that used to change or lose data without saying so."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.profiling import profile_dataset
from dataset_wrangler.core.quality import cluster_values
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.commands import CastType, CleanText, FillMissing, ParseDates
from dataset_wrangler.core.transform.quality_commands import HandleOutliers
from dataset_wrangler.core.transform.reshape_commands import Bin, LabelEncode, Standardize
from dataset_wrangler.core.validation import suggest_expectations, validate


def _ds(**columns: list) -> Dataset:
    return Dataset.from_frame(pl.DataFrame(columns))


def _apply(command, dataset: Dataset, column: str) -> list:
    return command.apply(dataset).collect().get_column(column).to_list()


# -- merging category variants ------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Katılıyorum", "Katılmıyorum"),
        ("Kesinlikle katılıyorum", "Kesinlikle katılmıyorum"),
        ("Memnunum", "Memnun değilim"),
        ("istiyorum", "istemiyorum"),
        ("gidiyorum", "gitmiyorum"),
        ("beğendim", "beğenmedim"),
        ("başarılı", "başarısız"),
        ("Strongly agree", "Strongly disagree"),
        ("satisfied", "dissatisfied"),
        ("important", "unimportant"),
        ("I do agree", "I do not agree"),
        ("Grade 10", "Grade 11"),
        ("18-24", "18-25"),
    ],
)
def test_opposite_or_numbered_answers_are_never_merged(a: str, b: str) -> None:
    # A threshold far looser than the default: similarity must not be able to override meaning.
    assert cluster_values([a, b] * 5, threshold=60) == []


def test_only_case_and_spacing_variants_are_certain() -> None:
    (cluster,) = cluster_values(["İzmir"] * 5 + ["IZMIR", "izmir", "İZMİR", " İzmir ", "İzmr"],
                                threshold=80)
    assert cluster.canonical == "İzmir"
    assert cluster.uncertain == {"İzmr"}


# -- codes, types and dates ---------------------------------------------------------------


def test_label_codes_do_not_depend_on_other_data_in_memory() -> None:
    unrelated = pl.Series(["x", "y", "z"]).cast(pl.Categorical)
    first = LabelEncode("cins", "kod").apply(_ds(cins=["M", "F", None, "M"]))
    assert first.collect().get_column("kod").to_list() == [1, 0, None, 1]
    assert first.value_labels["kod"] == {0: "F", 1: "M"}
    second = LabelEncode("grup", "kod2").apply(Dataset.from_frame(
        first.collect().with_columns(grup=pl.Series(["b", "a", "b", "a"]))))
    assert second.collect().get_column("kod2").to_list() == [1, 0, 1, 0]
    assert unrelated.len() == 3


def test_numbers_written_the_turkish_way_are_read() -> None:
    values = ["3.500,75", "1,5", "abc", "1.250.000", "-7,25"]
    command = CastType("v", "float")
    assert _apply(command, _ds(v=values), "v") == [3500.75, 1.5, None, 1250000.0, -7.25]
    assert command.params()["decimal"] == ","  # recorded, so a replay reads numbers the same way


def test_numbers_written_the_english_way_are_read() -> None:
    assert _apply(CastType("v", "float"), _ds(v=["3,500.75", "1.5", "2,000"]), "v") == [
        3500.75, 1.5, 2000.0]


def test_text_to_integer_never_truncates_and_keeps_long_ids() -> None:
    values = ["12", "12.0", "12.7", "12345678901234567"]
    assert _apply(CastType("v", "int"), _ds(v=values), "v") == [12, 12, None, 12345678901234567]


def test_mixed_date_formats_all_survive() -> None:
    values = ["2023-11-30", "05.09.2023", "2023/07/19", "31/12/2022", "05.09.23", "not-a-date"]
    d = dt.date
    assert _apply(ParseDates("t", as_date=True), _ds(t=values), "t") == [
        d(2023, 11, 30), d(2023, 9, 5), d(2023, 7, 19), d(2022, 12, 31), d(2023, 9, 5), None]


def test_day_or_month_first_follows_the_data_and_is_recorded() -> None:
    american = ParseDates("t", as_date=True)
    assert _apply(american, _ds(t=["12/31/2022", "03/04/2023"]), "t")[1] == dt.date(2023, 3, 4)
    turkish = ParseDates("t", as_date=True)
    assert _apply(turkish, _ds(t=["31/12/2022", "03/04/2023"]), "t")[1] == dt.date(2023, 4, 3)
    assert command_from_dict(american.to_dict()).dayfirst is False


# -- filling ------------------------------------------------------------------------------


def test_mode_fills_even_when_most_values_are_missing() -> None:
    assert _apply(FillMissing("a", "mode"), _ds(a=[None, None, None, "x", "x", "y"]), "a") == [
        "x", "x", "x", "x", "x", "y"]


def test_filling_numbers_with_text_is_refused_instead_of_changing_the_type() -> None:
    dataset = _ds(a=[1, None])
    assert _apply(FillMissing("a", "constant", "0"), dataset, "a") == [1, 0]
    with pytest.raises(ValueError, match="number"):
        FillMissing("a", "constant", "Bilinmiyor").apply(dataset)


# -- Turkish text -------------------------------------------------------------------------


def test_turkish_letter_case() -> None:
    dataset = _ds(s=["İSTANBUL", "ISPARTA", "iğdır", "Şırnak"])
    assert _apply(CleanText("s", ["lower"]), dataset, "s") == [
        "istanbul", "ısparta", "iğdır", "şırnak"]
    assert _apply(CleanText("s", ["title"]), dataset, "s") == [
        "İstanbul", "Isparta", "İğdır", "Şırnak"]
    assert _apply(CleanText("s", ["upper"]), dataset, "s")[2:] == ["İĞDIR", "ŞIRNAK"]
    assert _apply(CleanText("s", ["remove_accents"]), dataset, "s")[3] == "Sirnak"


def test_english_text_keeps_english_letter_case() -> None:
    assert _apply(CleanText("s", ["lower"]), _ds(s=["ILLINOIS"]), "s") == ["illinois"]


# -- edge cases that crashed or misled ----------------------------------------------------


def test_profile_accepts_a_column_called_count() -> None:
    assert profile_dataset(_ds(count=["a", "b", "a"])).columns[0].most_common[0] == ("a", 2)


def test_profile_recognises_numbers_and_dates_stored_as_text() -> None:
    profile = profile_dataset(_ds(p=["1250,50", "2000,75", "3,5"], t=["05.09.2023", "1.2.2023", "x"]))
    assert profile.column("p").numeric_text_decimal == ","
    assert not profile.column("p").has_malformed_numbers
    assert profile.column("t").is_date_text and profile.column("t").has_malformed_dates


def test_suggested_rules_accept_the_data_they_came_from() -> None:
    dataset = _ds(city=[f"c{i % 15}" for i in range(300)])
    report = validate(dataset, suggest_expectations(dataset, profile_dataset(dataset)))
    assert report.failures() == []


def test_steps_on_the_wrong_kind_of_column_fail_with_an_explanation() -> None:
    with pytest.raises(ValueError, match="number"):
        Standardize("s").apply(_ds(s=["a", "b"]))
    with pytest.raises(ValueError, match="two different values"):
        Bin("v", "width", 4).apply(_ds(v=[5, 5]))


def test_flagging_the_same_outliers_twice_refreshes_the_flag() -> None:
    command = HandleOutliers("v", "isolation_forest", "flag")
    dataset = _ds(v=[1.0, 2, 3, 2, 1, 2, 2, 500])
    assert command.apply(command.apply(dataset)).collect().columns == ["v", "v__outlier"]


def test_a_typo_does_not_win_because_the_right_word_was_written_two_ways() -> None:
    values = ["Londn"] * 5 + ["London"] * 4 + ["LONDON"] * 3
    (cluster,) = cluster_values(values, threshold=85)
    assert cluster.canonical == "London"
    assert cluster.uncertain == {"Londn"}
