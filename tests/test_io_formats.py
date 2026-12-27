"""Every format the app offers for saving must be readable again, labels included."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.io import (
    read_dataset,
    supported_write_extensions,
    with_known_extension,
    write_dataset,
    write_filter_for,
)
from dataset_wrangler.core.transform.commands import FilterRows
from dataset_wrangler.core.transform.reshape_commands import LabelEncode


@pytest.fixture
def survey() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame({
            "no": [1, 2, 3], "şehir": ["İzmir", "Ankara", None], "puan": [1, 2, None],
        }),
        variable_labels={"puan": "Memnuniyet"},
        value_labels={"puan": {1: "Düşük", 2: "Yüksek"}, "silinmiş": {1: "x"}},
    )


@pytest.mark.parametrize("ext", supported_write_extensions())
def test_round_trip(ext: str, survey: Dataset, tmp_path: Path) -> None:
    path = tmp_path / f"veri{ext}"
    assert write_dataset(survey, path) == []
    back = read_dataset(path)
    assert back.columns == ["no", "şehir", "puan"]
    assert back.collect().get_column("puan").to_list() == [1, 2, None]
    assert back.collect().get_column("şehir").to_list() == ["İzmir", "Ankara", None]


@pytest.mark.parametrize("ext", [".sav", ".dta"])
def test_statistical_formats_keep_labels(ext: str, survey: Dataset, tmp_path: Path) -> None:
    path = tmp_path / f"veri{ext}"
    write_dataset(LabelEncode("şehir", into="şehir_kod").apply(survey), path)
    back = read_dataset(path)
    assert back.variable_labels["puan"] == "Memnuniyet"
    assert back.value_labels["puan"] == {1: "Düşük", 2: "Yüksek"}
    assert back.value_labels["şehir_kod"] == {0: "Ankara", 1: "İzmir"}


@pytest.mark.parametrize("ext", [".sav", ".dta"])
def test_column_names_are_adapted_and_kept_as_labels(ext: str, tmp_path: Path) -> None:
    question = "Son bir ayda kaç kez doktora gittiniz? (acil servis ve aile hekimi dahil, tahmini)"
    names = ["Yaş grubu", "yaş_grubu", "1. soru", "with", "_x", question, question + "!", "a.b"]
    frame = pl.DataFrame({name: [i] for i, name in enumerate(names)})
    path = tmp_path / f"anket{ext}"
    notes = write_dataset(Dataset.from_frame(frame), path)
    assert "Yaş grubu → Yaş_grubu" in notes[0]
    assert len(notes) == (2 if ext == ".dta" else 1)  # Stata cuts labels at 80 characters

    back = read_dataset(path)
    assert back.collect().row(0) == tuple(range(len(names)))
    assert len({c.lower() for c in back.columns}) == len(names)
    assert back.variable_labels[back.columns[5]] == (question[:80] if ext == ".dta" else question)


def test_long_turkish_labels_are_not_cut_through_a_letter(tmp_path: Path) -> None:
    label = "a" + "ş" * 300
    dataset = Dataset.from_frame(
        pl.DataFrame({"x": [1]}), variable_labels={"x": label}, value_labels={"x": {1: label}}
    )
    notes = write_dataset(dataset, tmp_path / "uzun.sav")
    back = read_dataset(tmp_path / "uzun.sav")
    assert len(notes) == 1
    assert label.startswith(back.variable_labels["x"]) and len(back.variable_labels["x"]) > 120
    assert label.startswith(back.value_labels["x"][1]) and len(back.value_labels["x"][1]) > 50


def test_a_failed_save_leaves_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    path.write_text("old")
    with pytest.raises(pl.exceptions.ComputeError):
        write_dataset(Dataset.from_frame(pl.DataFrame({"x": [[1, 2]]})), path)
    assert path.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_extension_follows_the_chosen_format() -> None:
    assert with_known_extension("a/veri", write_filter_for(".sav")).name == "veri.sav"
    assert with_known_extension("a/veri.v2", write_filter_for(".csv")).name == "veri.v2.csv"
    assert with_known_extension("a/veri.dta", write_filter_for(".csv")).name == "veri.dta"


@pytest.mark.parametrize(
    ("predicate", "expected"),
    [
        ("agee > 3", '"agee"'),
        ("age >", "could not be understood"),
        ("city > 3", "quotes"),
    ],
)
def test_filter_errors_are_short_and_name_the_problem(predicate: str, expected: str) -> None:
    dataset = Dataset.from_frame(pl.DataFrame({"age": [1], "city": ["a"]}))
    with pytest.raises(Exception) as caught:  # noqa: B017, PT011 - several Polars types
        FilterRows(predicate).apply(dataset).collect()
    message = explain(caught.value)
    assert expected in message
    assert "\n" not in message and len(message) < 250


def test_unknown_format_names_the_extension(tmp_path: Path) -> None:
    with pytest.raises(Exception) as caught:  # noqa: B017, PT011
        read_dataset(tmp_path / "x.abc")
    assert ".abc" in explain(caught.value)
