"""Files as they come out of Turkish Excel, survey tools and official statistics sites.

Every case is read twice: by the app, and by the scripts the app exports. Both must agree.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from dataset_wrangler.core.codegen import to_pandas_script, to_polars_script
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.io import read_dataset, supported_write_extensions, write_dataset
from dataset_wrangler.core.io.sniff import DelimitedGuess, sniff_delimited
from dataset_wrangler.core.transform.commands import RenameColumns

TURKISH = "ad;şehir;boy\nAyşe;İzmir;1,65\nIşıl;Ağrı;1,7\n"


def _write(folder: Path, name: str, text: str, encoding: str = "utf-8") -> Path:
    path = folder / name
    path.write_bytes(text.encode(encoding))
    return path


def _scripts_agree(dataset: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run both exported scripts next to the source file and compare with the app's data."""
    path = dataset.source_path
    monkeypatch.chdir(path.parent)
    expected = dataset.collect()
    for build in (to_polars_script, to_pandas_script):
        exec(compile(build([], dataset), build.__name__, "exec"), {})  # noqa: S102
        got = pl.read_parquet(f"{path.stem}_clean.parquet")
        assert got.columns == expected.columns, build.__name__
        assert [[_plain(v) for v in row] for row in got.rows()] == [
            [_plain(v) for v in row] for row in expected.rows()
        ], build.__name__


def _plain(value: object) -> object:
    return float(value) if isinstance(value, int) and not isinstance(value, bool) else value


@pytest.mark.parametrize(
    ("encoding", "codec"),
    [("utf-8", "utf-8"), ("utf-8-sig", "utf-8"), ("cp1254", "cp1254"), ("utf-16", "utf-16")],
)
def test_turkish_excel_export_opens_as_it_is(tmp_path, monkeypatch, encoding, codec) -> None:
    path = _write(tmp_path, "anket.csv", TURKISH, encoding)
    assert sniff_delimited(path) == DelimitedGuess(codec, ";", True, 0)
    dataset = read_dataset(path)
    assert dataset.collect().rows() == [("Ayşe", "İzmir", 1.65), ("Işıl", "Ağrı", 1.7)]
    _scripts_agree(dataset, monkeypatch)


@pytest.mark.parametrize(
    ("text", "separator", "comma", "skip"),
    [
        ("a,b\n1.5,2\n", ",", False, 0),
        ("a\tb\n1,5\t2\n", "\t", True, 0),
        ("a|b\n1|2\n", "|", False, 0),
        ("a;b\n1,5;2,5\n3,5;4,5\n", ";", True, 0),
        ('a,b\n"Ankara; Çankaya",1\n"İzmir; Konak",2\n', ",", False, 0),
        ("Anket sonuçları 2023\n\nad;puan\nAli;3\nCan;4\n", ";", False, 2),
        ("tek\n1\n2\n", ",", False, 0),
        ("", ",", False, 0),
        ("note\nfirst, second\nthird\n", "\t", False, 0),
    ],
)
def test_layout_is_recognised(tmp_path, text, separator, comma, skip) -> None:
    guess = sniff_delimited(_write(tmp_path, "x.csv", text))
    assert (guess.separator, guess.decimal_comma, guess.skip_rows) == (separator, comma, skip)


def test_codes_keep_their_leading_zeros(tmp_path, monkeypatch) -> None:
    path = _write(
        tmp_path, "adres.csv",
        "posta,tel,no,kimlik,puan,oran\n"
        "34000,2121234567,1,12345678901234567890,0,0.5\n"
        "06100,05321234567,2,12345678901234567891,10,-0.25\n",
    )
    dataset = read_dataset(path)
    assert dataset.collect().row(1) == (
        "06100", "05321234567", 2, "12345678901234567891", 10, -0.25
    )
    _scripts_agree(dataset, monkeypatch)


def test_leading_zero_far_down_the_file_is_noticed(tmp_path) -> None:
    path = _write(tmp_path, "uzun.csv", "posta\n" + "34000\n" * 20_000 + "06100\n")
    assert read_dataset(path).collect().get_column("posta")[-1] == "06100"


def test_title_rows_missing_header_and_wide_rows(tmp_path, monkeypatch) -> None:
    titled = read_dataset(_write(tmp_path, "rapor.csv", "Rapor\n\nad;puan\nAli;3\nCan;4\n"))
    assert titled.collect().rows() == [("Ali", 3), ("Can", 4)]
    _scripts_agree(titled, monkeypatch)

    bare = read_dataset(_write(tmp_path, "bare.csv", "Ali;007\nCan;4\n"), has_header=False)
    assert bare.collect().rows() == [("Ali", "007"), ("Can", "4")]
    _scripts_agree(bare, monkeypatch)

    wide = _write(tmp_path, "wide.csv", "a,b\n1,2,3\n4,5\n")
    with pytest.raises(pl.exceptions.ComputeError):
        read_dataset(wide).collect()
    trimmed = read_dataset(wide, truncate_ragged_lines=True)
    assert trimmed.collect().rows() == [(1, 2), (4, 5)]
    _scripts_agree(trimmed, monkeypatch)


def test_repeated_and_empty_headers(tmp_path, monkeypatch) -> None:
    dataset = read_dataset(_write(tmp_path, "x.csv", "a,a,\n1,2,3\n"))
    assert dataset.collect().row(0) == (1, 2, 3)
    _scripts_agree(dataset, monkeypatch)


def test_blank_lines_and_words_that_pandas_takes_for_missing(tmp_path, monkeypatch) -> None:
    dataset = read_dataset(_write(tmp_path, "x.csv", "a,b\nNA,1\n\nnull,\n"))
    assert dataset.collect().rows() == [("NA", 1), (None, None), ("null", None)]
    _scripts_agree(dataset, monkeypatch)


def test_excel_sheet_and_title_rows(tmp_path, monkeypatch) -> None:
    import xlsxwriter

    path = tmp_path / "kitap.xlsx"
    with xlsxwriter.Workbook(path) as book:
        book.add_worksheet("Bilgi").write_row(0, 0, ["Bu dosya hakkında"])
        sheet = book.add_worksheet("Yanıtlar")
        for row, cells in {0: ["Anket"], 2: ["ad", "puan"], 3: ["Ali", 3], 5: ["Can", 4]}.items():
            sheet.write_row(row, 0, cells)
    assert read_dataset(path).columns == ["Bu dosya hakkında"]
    dataset = read_dataset(path, sheet_name="Yanıtlar", skip_rows=2)
    assert dataset.collect().rows() == [("Ali", 3), ("Can", 4)]
    _scripts_agree(dataset, monkeypatch)
    bare = read_dataset(path, sheet_name="Yanıtlar", skip_rows=3, has_header=False)
    assert bare.collect().rows() == [("Ali", 3), ("Can", 4)]
    _scripts_agree(bare, monkeypatch)


@pytest.mark.parametrize("ext", supported_write_extensions())
def test_scripts_read_every_format(ext: str, tmp_path, monkeypatch) -> None:
    path = tmp_path / f"veri{ext}"
    frame = pl.DataFrame({"no": [1, 2], "şehir": ["İzmir", None], "puan": [1.5, None]})
    write_dataset(Dataset.from_frame(frame), path)
    _scripts_agree(read_dataset(path), monkeypatch)


def test_read_options_survive_later_steps(tmp_path) -> None:
    dataset = read_dataset(_write(tmp_path, "anket.csv", TURKISH, "cp1254"))
    renamed = RenameColumns({"ad": "isim"}).apply(dataset)
    assert "cp1254" in to_polars_script([], renamed)
