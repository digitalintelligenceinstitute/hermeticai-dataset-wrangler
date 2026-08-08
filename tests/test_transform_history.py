"""Commands, the undo/redo history, and pipeline round-tripping."""

from __future__ import annotations

import polars as pl

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.history import History
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.commands import (
    CleanText,
    DropColumns,
    FillMissing,
    FilterRows,
    RenameColumns,
)


def _cities(ds: Dataset) -> list[str]:
    return ds.collect().get_column("city").to_list()


def test_clean_text_collapses_variants(messy_dataset: Dataset) -> None:
    cmd = CleanText("city", ["strip", "lower", "title"])
    result = cmd.apply(messy_dataset)
    assert set(_cities(result)) == {"New York", "Boston"}


def test_drop_and_fill(messy_dataset: Dataset) -> None:
    dropped = DropColumns(["empty"]).apply(messy_dataset)
    assert "empty" not in dropped.columns
    filled = FillMissing("age", "median").apply(dropped)
    assert filled.collect().get_column("age").null_count() == 0


def test_filter_rows(messy_dataset: Dataset) -> None:
    cast = messy_dataset  # age already numeric
    result = FilterRows("age > 30").apply(cast)
    ages = [a for a in result.collect().get_column("age").to_list()]
    assert all(a > 30 for a in ages)


def test_history_undo_redo(messy_dataset: Dataset) -> None:
    h = History(messy_dataset)
    assert not h.can_undo()

    h.apply(DropColumns(["empty"]))
    h.apply(CleanText("city", ["strip", "lower", "title"]))
    assert "empty" not in h.current.columns
    assert h.can_undo()

    h.undo()
    assert set(_cities(h.current)) != {"New York", "Boston"}  # clean_text undone
    assert "empty" not in h.current.columns                    # drop still applied

    h.undo()
    assert "empty" in h.current.columns                        # back to start
    assert not h.can_undo()

    h.redo()
    assert "empty" not in h.current.columns

    # Applying after an undo truncates the redo future.
    h.apply(RenameColumns({"city": "town"}))
    assert not h.can_redo()
    assert "town" in h.current.columns


def test_pipeline_serialisation_round_trip(messy_dataset: Dataset) -> None:
    h = History(messy_dataset)
    h.apply(DropColumns(["empty"]))
    h.apply(FillMissing("age", "median"))

    pipeline = h.to_pipeline()
    rebuilt = [command_from_dict(step) for step in pipeline]
    assert [type(c).__name__ for c in rebuilt] == ["DropColumns", "FillMissing"]

    # Replay on a fresh history reproduces the same result.
    fresh = History(messy_dataset)
    fresh.replay(pipeline)
    assert fresh.current.columns == h.current.columns
