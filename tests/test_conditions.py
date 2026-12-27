"""Filter conditions: written from choices, mended when typed, explained when wrong."""

from __future__ import annotations

from datetime import date, datetime

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.transform.commands import FilterRows
from dataset_wrangler.core.transform.conditions import (
    column_reference,
    comparisons,
    join_conditions,
    readable_condition,
    write_condition,
)

FRAME = pl.DataFrame({
    "row": [1, 2, 3],
    "Yaş": [20, 40, None],
    "Cinsiyet (K/E)": ["K", "E", None],
    "şehir adı": ["İzmir", "O'Brien 100%", None],
    "puan": [1.5, 3.0, None],
    "a-b": [1, 2, 3],
    "order": [1, 2, 3],
    "gün": [date(2024, 1, 1), date(2024, 5, 1), None],
    "an": [datetime(2024, 1, 1, 18), datetime(2024, 5, 1), None],
    "evli": [True, False, None],
    "il": pl.Series(["u", "v", None], dtype=pl.Categorical),
})
SCHEMA = dict(FRAME.schema)


def rows(condition: str) -> list[int]:
    result = FilterRows(condition).apply(Dataset.from_frame(FRAME))
    return result.collect()["row"].to_list()


# -- written from choices ---------------------------------------------------------------------


@pytest.mark.parametrize(("column", "code", "values", "expected"), [
    ("Yaş", "at_least", [40.0], [2]),
    ("Yaş", "at_most", [20.0], [1]),
    ("Yaş", "more_than", [20.0], [2]),
    ("Yaş", "less_than", [40.0], [1]),
    ("puan", "equals", [1.5], [1]),
    ("puan", "differs", [1.5], [2, 3]),
    ("Cinsiyet (K/E)", "one_of", ["K"], [1]),
    ("Cinsiyet (K/E)", "one_of", ["K", "E"], [1, 2]),
    ("Cinsiyet (K/E)", "none_of", ["K"], [2, 3]),  # not known to be K
    ("Cinsiyet (K/E)", "none_of", ["K", "E"], [3]),
    ("Yaş", "one_of", [20, 40], [1, 2]),
    ("şehir adı", "equals", ["O'Brien 100%"], [2]),
    ("şehir adı", "contains", ["ZM"], [1]),
    ("şehir adı", "contains", ["0%"], [2]),
    ("şehir adı", "not_contains", ["zm"], [2, 3]),
    ("şehir adı", "starts_with", ["İz"], [1]),
    ("il", "contains", ["U"], [1]),
    ("il", "none_of", ["u"], [2, 3]),
    ("gün", "on_or_after", [date(2024, 5, 1)], [2]),
    ("gün", "on_or_before", [date(2024, 1, 1)], [1]),
    ("gün", "on_day", [date(2024, 1, 1)], [1]),
    ("an", "on_or_before", [date(2024, 1, 1)], [1]),  # also in the evening
    ("an", "on_day", [date(2024, 1, 1)], [1]),
    ("evli", "yes", [], [1]),
    ("evli", "no", [], [2]),
    ("evli", "blank", [], [3]),
    ("a-b", "not_blank", [], [1, 2, 3]),
])
def test_a_chosen_condition_keeps_the_right_rows(column, code, values, expected) -> None:
    written = write_condition(column, SCHEMA[column], code, values)
    assert rows(written) == expected
    assert readable_condition(written, SCHEMA) == written  # nothing to mend


def test_every_comparison_that_is_offered_can_be_written() -> None:
    for column, dtype in SCHEMA.items():
        for listed in (True, False):
            for code in comparisons(dtype, listed):
                value = 1.0 if dtype.is_numeric() else date(2024, 1, 1) if dtype.is_temporal() else "a"
                rows(write_condition(column, dtype, code, [value]))


def test_joined_conditions() -> None:
    parts = [write_condition("Yaş", SCHEMA["Yaş"], "at_least", [30.0]),
             write_condition("Cinsiyet (K/E)", pl.String(), "none_of", ["E"])]
    assert rows(join_conditions(parts, all_of_them=True)) == []
    assert rows(join_conditions(parts, all_of_them=False)) == [1, 2, 3]


def test_quotes_are_used_only_where_needed() -> None:
    names = ["Yaş", "x1", "1x", "a b", 'a"b', "select", "user", "null", "true", "from"]
    assert [column_reference(n) for n in names] == [
        "Yaş", "x1", '"1x"', '"a b"', '"a""b"', '"select"', '"user"', '"null"', '"true"', '"from"']


# -- typed ------------------------------------------------------------------------------------


@pytest.mark.parametrize(("typed", "meant"), [
    ("WHERE Yaş > 30;", "Yaş > 30"),
    ("yaş > 30", "Yaş > 30"),
    ("yas > 30", "Yaş > 30"),
    ("Cinsiyet (K/E) = 'K'", "\"Cinsiyet (K/E)\" = 'K'"),
    ("cinsiyet (k/e) = K ve yaş < 30", "\"Cinsiyet (K/E)\" = 'K' AND Yaş < 30"),
    ("şehir adı = İzmir", "\"şehir adı\" = 'İzmir'"),
    ('şehir adı = "İzmir"', "\"şehir adı\" = 'İzmir'"),
    ("şehir adı = ‘İzmir’", "\"şehir adı\" = 'İzmir'"),
    ("puan >= 1,5", "puan >= 1.5"),
    ("puan => 1.5 && evli", "puan >= 1.5 AND evli"),
    ("a-b > 1", '"a-b" > 1'),
    # Without quotes this would be 2024 minus 2 minus 1, and an answer without an error.
    ("gün > 2024-02-01", "gün > '2024-02-01'"),
    # What is right stays as it is, also inside a value.
    ("order > 1 or Yaş in (20,40)", "order > 1 or Yaş in (20,40)"),
    ("\"şehir adı\" = 'a-b ve yaş 1,5'", "\"şehir adı\" = 'a-b ve yaş 1,5'"),
])
def test_small_mistakes_are_mended(typed: str, meant: str) -> None:
    assert readable_condition(typed, SCHEMA) == meant
    rows(meant)


def test_a_subtraction_stays_one_if_there_are_such_columns() -> None:
    schema = {"a": pl.Int64(), "b": pl.Int64(), "a-b": pl.Int64()}
    assert readable_condition("a-b > 1", schema) == "a-b > 1"


@pytest.mark.parametrize(("typed", "said"), [
    ("", "Write a condition"),
    ("Yaş", "what to compare it with"),
    ("Yaş = 20 AND", "too early"),
    ("şehir adı = 'İzmir", "not closed"),
    ("Yaş is 20", '"20"'),
    ("Yaş bigger 30", '"bigger"'),
    ("CONTAINS(\"şehir adı\", 'x')", 'function named "contains"'),
    ("height > 30", 'no column named "height"'),
    ("\"şehir adı\" > 3", "text column"),
])
def test_what_is_wrong_is_said(typed: str, said: str) -> None:
    with pytest.raises(ValueError) as caught:
        readable_condition(typed, SCHEMA)
    message = str(caught.value)
    assert said in message and "sql" not in message.lower() and "tbl" not in message


def test_the_example_is_about_the_open_table() -> None:
    with pytest.raises(ValueError, match="Example: ") as caught:
        readable_condition("Cinsiyet (K/E)", SCHEMA)
    example = str(caught.value).split("Example: ")[1]
    assert "\"Cinsiyet (K/E)\"" in example
    rows(example)
