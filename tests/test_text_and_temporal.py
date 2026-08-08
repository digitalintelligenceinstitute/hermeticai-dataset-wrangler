"""Advanced text cleaning ops and numeric→datetime conversion (Excel serial / Unix epoch)."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.quality import guess_temporal_encoding
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.commands import CleanText, NumericToDatetime


@pytest.fixture
def text_dataset() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "t": [
                    "Café <b>Bold</b>!!!",
                    "visit https://example.com now",
                    "mail a@b.com 😀🎉",
                    "Ünïcödé,  PUNCT.",
                ]
            }
        ),
        name="t",
    )


def _clean(ds: Dataset, ops: list[str]) -> list[str]:
    return CleanText("t", ops).apply(ds).collect().get_column("t").to_list()


def test_remove_html(text_dataset: Dataset) -> None:
    assert _clean(text_dataset, ["remove_html"])[0] == "Café Bold!!!"


def test_remove_urls_and_emails(text_dataset: Dataset) -> None:
    assert "https://" not in _clean(text_dataset, ["remove_urls"])[1]
    assert "@" not in _clean(text_dataset, ["remove_emails"])[2]


def test_remove_emoji(text_dataset: Dataset) -> None:
    cleaned = _clean(text_dataset, ["remove_emoji", "strip"])[2]
    assert "😀" not in cleaned and "🎉" not in cleaned


def test_remove_accents(text_dataset: Dataset) -> None:
    assert _clean(text_dataset, ["remove_accents"])[0].startswith("Cafe")
    assert _clean(text_dataset, ["remove_accents"])[3].startswith("Unicode")


def test_remove_punctuation_and_squeeze(text_dataset: Dataset) -> None:
    out = _clean(text_dataset, ["remove_punctuation", "squeeze_ws", "strip"])[3]
    assert "," not in out and "." not in out
    assert "  " not in out


def test_clean_text_codegen_compiles() -> None:
    ops = ["remove_html", "remove_urls", "remove_emails", "remove_emoji",
           "remove_accents", "remove_punctuation"]
    cmd = CleanText("t", ops)
    compile("import polars as pl\ndf=None\n" + cmd.to_polars(), "<p>", "exec")
    compile("import unicodedata, pandas as pd\ndf=None\n" + cmd.to_pandas(), "<pd>", "exec")


# -- numeric → datetime -------------------------------------------------------------------


@pytest.fixture
def epoch_dataset() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "unix": [1704067200, 1704153600],   # 2024-01-01, 2024-01-02 (seconds)
                "excel": [45292.5, 45293.0],         # 2024-01-01 12:00, 2024-01-02 00:00
                "count": [3, 7],                     # ordinary small integers
            }
        ),
        name="e",
    )


def test_unix_conversion(epoch_dataset: Dataset) -> None:
    out = NumericToDatetime("unix", "unix_s").apply(epoch_dataset).collect().get_column("unix")
    assert out[0] == dt.datetime(2024, 1, 1)


def test_excel_serial_conversion(epoch_dataset: Dataset) -> None:
    out = NumericToDatetime("excel", "excel_serial").apply(epoch_dataset).collect().get_column("excel")
    assert out[0] == dt.datetime(2024, 1, 1, 12, 0)


def test_as_date_option(epoch_dataset: Dataset) -> None:
    out = NumericToDatetime("unix", "unix_s", as_date=True).apply(epoch_dataset).collect()
    assert out.get_column("unix")[0] == dt.date(2024, 1, 1)


def test_numeric_to_datetime_round_trip() -> None:
    cmd = NumericToDatetime("ts", "unix_ms", as_date=True)
    rebuilt = command_from_dict(cmd.to_dict())
    assert isinstance(rebuilt, NumericToDatetime)
    assert rebuilt.source == "unix_ms" and rebuilt.as_date is True


def test_temporal_detection(epoch_dataset: Dataset) -> None:
    assert guess_temporal_encoding(epoch_dataset, "unix") == "unix_s"
    assert guess_temporal_encoding(epoch_dataset, "excel") == "excel_serial"
    assert guess_temporal_encoding(epoch_dataset, "count") is None
