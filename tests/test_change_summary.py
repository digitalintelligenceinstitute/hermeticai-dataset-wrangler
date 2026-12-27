"""The preview must tell exactly what a step does, above all what it loses."""

from __future__ import annotations

import polars as pl
import pytest

from dataset_wrangler.core.config import AppSettings
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.history import History
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.change import ChangeSummary
from dataset_wrangler.core.transform.commands import (
    CastType,
    CleanText,
    DropColumns,
    FillMissing,
    FilterRows,
    RenameColumns,
    SortRows,
)
from dataset_wrangler.core.transform.reshape_commands import GroupByAggregate, LabelEncode
from dataset_wrangler.ui.session import Session


def _change(command: Command) -> ChangeSummary:
    session = Session(AppSettings())
    session.history = History(Dataset.from_frame(pl.DataFrame({
        "o0": ["3,5", "yok", "yok", None],  # clashes with nothing the comparison uses inside
        "city": [" a", "b", "b", "c "],
        "n": [1, None, 3, 4],
        "tags": [["x"], [], ["y"], None],
    })))
    return session.prepare(command).change


def test_text_that_is_not_a_number_is_reported_as_lost() -> None:
    change = _change(CastType("o0", "float"))
    (column,) = change.columns
    assert (column.blanked, column.filled, column.type_changed) == (2, 0, True)
    assert column.examples == [("yok", None), ("3,5", "3.5")]
    assert change.loses_data


def test_only_changed_cells_are_counted() -> None:
    (column,) = _change(CleanText("city", ["strip"])).columns
    assert (column.name, column.changed, column.blanked) == ("city", 2, 0)
    assert column.examples == [(" a", "a"), ("c ", "c")]


def test_filling_does_not_lose_anything() -> None:
    change = _change(FillMissing("n", "constant", 9))
    assert (change.columns[0].filled, change.loses_data) == (1, False)


@pytest.mark.parametrize(
    ("command", "field", "value", "loses"),
    [
        (FilterRows("n > 1"), "rows_removed", 2, True),
        (DropColumns(["n"]), "removed", ["n"], True),
        (LabelEncode("city", "kod"), "added", ["kod"], False),
        (RenameColumns({"n": "sayı"}), "renamed", {"n": "sayı"}, False),
        (SortRows(["n"]), "reordered", True, False),
        (GroupByAggregate(["city"], [{"column": "n", "func": "sum"}]), "rebuilt", True, True),
    ],
)
def test_kinds_of_change(command, field, value, loses) -> None:
    change = _change(command)
    assert getattr(change, field) == value
    assert change.columns == []
    assert change.loses_data is loses and not change.is_empty


def test_a_step_without_effect_is_recognised() -> None:
    assert _change(FilterRows("n > 0 OR n IS NULL")).is_empty
    assert _change(CleanText("city", ["remove_emoji"])).is_empty
