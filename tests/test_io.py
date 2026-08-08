"""IO round-trip tests across the native formats."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.io import (
    UnsupportedFormatError,
    read_dataset,
    supported_read_extensions,
    write_dataset,
)


def test_supported_extensions_cover_expected_formats() -> None:
    exts = set(supported_read_extensions())
    for expected in (".csv", ".tsv", ".parquet", ".feather", ".json", ".jsonl",
                     ".xlsx", ".sav", ".dta", ".rds"):
        assert expected in exts


def test_csv_read(messy_csv: Path) -> None:
    ds = read_dataset(messy_csv)
    assert ds.width == 7
    assert "city" in ds.columns
    assert ds.row_count() == 10


@pytest.mark.parametrize("ext", [".csv", ".tsv", ".parquet", ".feather", ".jsonl"])
def test_round_trip(tmp_path: Path, messy_dataset: Dataset, ext: str) -> None:
    out = tmp_path / f"data{ext}"
    write_dataset(messy_dataset, out)
    reloaded = read_dataset(out)
    assert reloaded.width == messy_dataset.width
    assert reloaded.row_count() == messy_dataset.row_count()
    # Values survive the round-trip (order preserved for these formats).
    assert reloaded.collect().get_column("city").to_list() == \
        messy_dataset.collect().get_column("city").to_list()


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "data.xyz"
    bogus.write_text("nope")
    with pytest.raises(UnsupportedFormatError):
        read_dataset(bogus)
