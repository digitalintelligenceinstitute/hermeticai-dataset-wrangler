"""Shared pytest fixtures. These tests exercise the GUI-free core only (no Qt required)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset


@pytest.fixture
def messy_frame() -> pl.DataFrame:
    """A small frame that intentionally contains the data problems the profiler should catch."""
    return pl.DataFrame(
        {
            "id": list(range(10)),
            "age": [18, 25, None, 45, 55, 25, None, 35, 45, 25],
            "income": ["1000", "2000", "3,500", "abc", "4200", "1000", "2000", "x", "4200", "1000"],
            "city": ["New York", "new york", "NEW YORK", " New York ", "Boston",
                     "boston", "BOSTON", "New York", "Boston", "new york"],
            "signup": ["2021-01-05", "2021/02/09", "not-a-date", "2021-03-01", "2021-04-01",
                       "2021-05-01", "bad", "2021-06-01", "2021-07-01", "2021-08-01"],
            "constant": ["X"] * 10,
            "empty": [None] * 10,
        }
    )


@pytest.fixture
def messy_dataset(messy_frame: pl.DataFrame) -> Dataset:
    return Dataset.from_frame(messy_frame, name="messy")


@pytest.fixture
def messy_csv(tmp_path: Path, messy_frame: pl.DataFrame) -> Path:
    path = tmp_path / "messy.csv"
    messy_frame.write_csv(path)
    return path
