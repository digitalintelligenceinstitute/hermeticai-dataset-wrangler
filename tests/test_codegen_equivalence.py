"""Exported scripts must produce exactly what the app produced.

The other codegen tests only check that the scripts are valid Python. These run them: every command
is applied in the app, then its Polars and pandas code is executed on the same data, and the three
results are compared cell by cell. Column names deliberately contain quotes, spaces and Turkish
letters, because real survey headers do.
"""

from __future__ import annotations

import datetime as dt
import math
import unicodedata

import pandas as pd
import polars as pl
import pytest

from dataset_wrangler.core.codegen import to_pandas_script, to_polars_script
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.transform.commands import (
    CastType,
    CleanText,
    DropColumns,
    DropDuplicateRows,
    DropMissing,
    FillMissing,
    FilterRows,
    NumericToDatetime,
    ParseDates,
    RenameColumns,
    ReplaceRegex,
    SortRows,
)
from dataset_wrangler.core.transform.impute_commands import AIImpute
from dataset_wrangler.core.transform.quality_commands import HandleOutliers, RemapValues
from dataset_wrangler.core.transform.reshape_commands import (
    Bin,
    GroupByAggregate,
    LabelEncode,
    MergeColumns,
    Normalize,
    OneHotEncode,
    Pivot,
    Rank,
    SplitColumn,
    Standardize,
    Unpivot,
)
from dataset_wrangler.core.transform.survey_commands import (
    CodeAnswers,
    MarkMissing,
    ReverseCode,
    ScaleScore,
)

AGE = "Türkiye'de yaş"
CITY = 'Şehir "adı"'


@pytest.fixture
def frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": list(range(12)),
            AGE: [18, 25, None, 45, 55, 25, None, 35, 45, 25, 990, 31],
            "gelir": [1000.5, 2000.0, 3500.0, None, 4200.0, 1000.5, 2000.0, 9.0, 4200.0, 1.0, 2.0, 3.0],
            CITY: ["İstanbul", " ISPARTA ", "izmir ili", None, "Muğla", "İSTANBUL", "Ağrı", "IĞDIR",
                   "a-b", "c-d-e", "çok, güzel!", "x <b>y</b> 😀"],
            "para": ["3.500,75", "1,5", "abc", "1.250.000", "12", "-7,25", "", None, " 8 ", "0,5",
                     "2.5", "1.000"],
            "tarih": ["2023-11-30", "05.09.2023", "2023/07/19", "yok", "31/12/2022", "1/2/2023",
                      "05.09.23", "2023-11-30 14:05", "2023-11-30T10:00:00Z", None, "", "5.9.2023"],
            "grup": ["a", "b", "a", "b", None, "a", "b", "a", "b", None, "a", "b"],
            "unix": [1704067200 + 86400 * i for i in range(12)],
            "excel": [45292.5 + i for i in range(12)],
            "evet": ["Evet", "hayır", "HAYIR", "evet", None, "1", "0", "?", "yes", "no", "EVET", "Hayır"],
            "sabit": [5] * 12,
        }
    )


COMMANDS = [
    DropColumns([AGE]),
    RenameColumns({AGE: "yaş", CITY: "it's"}),
    DropDuplicateRows([AGE], "first"),
    DropDuplicateRows(["grup"], "none"),
    DropMissing(),
    DropMissing("rows", [AGE]),
    DropMissing("columns"),
    DropMissing("columns", [AGE, "id"]),
    *[FillMissing(AGE, s) for s in ("median", "mean", "mode", "ffill", "bfill", "interpolate")],
    FillMissing(AGE, "constant", "7"),
    FillMissing(CITY, "constant", "Bilinmiyor"),
    FillMissing("grup", "mode"),
    CastType("para", "float"),
    CastType("para", "int"),
    CastType("para", "float", decimal="."),
    CastType("gelir", "int"),
    CastType(AGE, "float"),
    CastType("evet", "bool"),
    CastType("tarih", "date"),
    ParseDates("tarih"),
    ParseDates("tarih", as_date=True),
    ParseDates("tarih", dayfirst=False),
    ParseDates("tarih", fmt="%d.%m.%Y", as_date=True),
    *[CleanText(CITY, [op]) for op in CleanText._OPS],
    *[CleanText(CITY, ["strip", op], turkish=False) for op in ("lower", "upper")],
    CleanText(CITY, ["remove_html", "remove_punctuation", "squeeze_ws", "strip", "title"]),
    ReplaceRegex(CITY, r"(\w)-(\w)", "$2/$1"),
    ReplaceRegex(CITY, "-", "'", all=False),
    FilterRows(f'"{AGE}" > 20 AND grup = \'a\''),
    FilterRows("gelir IS NULL OR gelir < 100"),
    NumericToDatetime("unix", "unix_s"),
    NumericToDatetime("excel", "excel_serial", as_date=True),
    *[HandleOutliers(AGE, m, a) for m in ("iqr", "zscore") for a in ("remove", "null", "clip", "flag")],
    *[HandleOutliers(AGE, "isolation_forest", a) for a in ("remove", "null", "flag")],
    RemapValues(CITY, {"İSTANBUL": "İstanbul", " ISPARTA ": "Isparta'lı"}),
    RemapValues(CITY, {"İSTANBUL": None}),
    RemapValues(AGE, {"990": "99", "18": None}),
    RemapValues(AGE, {"25": "25.5"}),
    RemapValues(AGE, {"25": "yirmi beş"}),
    RemapValues("gelir", {"9": "90", "2000.0": None}),
    RemapValues("gelir", {"9": "dokuz"}),
    SplitColumn(CITY, "-", ["ilk", "son'uncu"], drop_original=True),
    MergeColumns([CITY, "grup"], "birleşik", " / "),
    Unpivot(["id"], ["gelir", "excel"]),
    GroupByAggregate(
        ["grup"],
        [{"column": AGE, "func": f} for f in
         ("sum", "mean", "median", "min", "max", "std", "count", "n_unique", "first", "last")],
    ),
    Bin("gelir", "width", 3, labels=["az", "orta", "çok"], into="d'ilim"),
    Bin("gelir", "quantile", 4, labels=["1", "2", "3", "4"], into="q"),
    Bin("gelir", "custom", breaks=[100, 3000], labels=["az", "orta", "çok"], into="k"),
    OneHotEncode("grup"),
    OneHotEncode("sabit"),
    LabelEncode(CITY, "kod"),
    LabelEncode(AGE, "kod"),
    Normalize(AGE, (0, 10), into="n"),
    Normalize("sabit", into="n"),
    Standardize(AGE, into="z"),
    Standardize("sabit", into="z"),
    *[Rank(AGE, m, d) for m in ("average", "min", "max", "dense", "ordinal") for d in (True, False)],
    SortRows([AGE]),
    SortRows(["grup", "id"], descending=True),
    MarkMissing([AGE, "sabit"], [990, 5]),
    MarkMissing(None, [25, "yok", "abc", "8", 2000.0]),
    MarkMissing(["grup"], ["a"]),
    CodeAnswers(["evet"], {"Evet": 1, "evet": 1, "EVET": 1, "hayır": 0, "Hayır": 0, "HAYIR": 0}),
    CodeAnswers(["grup"], {"a": 1.5, "b": 2}, suffix="'kod"),
    ReverseCode([AGE, "gelir"], 1, 5000),
    ReverseCode(["sabit"], 1, 5, suffix=""),
    ScaleScore([AGE, "gelir", "sabit"], "puan'ı"),
    ScaleScore([AGE, "gelir", "sabit"], "puan", "sum", 2),
    AIImpute(AGE, feature_columns=["gelir", "grup", "excel"]),
    AIImpute("grup", feature_columns=["gelir", "id"]),
]


def _cell(value: object) -> object:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=None).isoformat() if value.time() != dt.time() else (
            value.date().isoformat())
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, (bool, int, float)) or hasattr(value, "item"):
        return round(float(value), 6)
    return value


def _table(frame: object) -> dict[str, list[object]]:
    columns = list(frame.columns)
    return {str(c): [_cell(v) for v in (frame[c].to_list() if isinstance(frame, pl.DataFrame)
                                        else frame[c].astype("object").tolist())] for c in columns}


def _run(code: str, df: object) -> object:
    scope = {"pl": pl, "pd": pd, "unicodedata": unicodedata, "df": df}
    exec(code, scope)  # noqa: S102 - running our own generated code is the point of the test
    return scope["df"]


@pytest.mark.parametrize("command", COMMANDS, ids=lambda c: c.describe()[:60])
def test_exported_code_matches_the_app(command, frame: pl.DataFrame) -> None:
    expected = _table(command.apply(Dataset.from_frame(frame)).collect())
    assert _table(_run(command.to_polars("df"), frame.clone())) == expected
    assert _table(_run(command.to_pandas("df"), frame.to_pandas())) == expected


def test_pivot_matches_apart_from_column_order() -> None:
    df = pl.DataFrame({"i'd": [1, 1, 2, 2], "k": ["a", "b", "a", "b"], "v": [1.0, 2.0, 3.0, 4.0]})
    for agg in ("first", "sum", "mean", "median", "min", "max", "len"):
        command = Pivot(["i'd"], "k", "v", agg)
        expected = _table(command.apply(Dataset.from_frame(df)).collect())
        assert _table(_run(command.to_polars("df"), df.clone())) == expected
        assert _table(_run(command.to_pandas("df"), df.to_pandas())) == expected


def test_whole_script_runs_from_a_file(tmp_path, monkeypatch, frame: pl.DataFrame) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.csv"
    # A quoted empty string is the one thing the two CSV readers disagree on, so leave it out.
    frame = frame.rename({CITY: "şehir"}).with_columns(pl.col(pl.String).replace("", "NA"))
    frame.write_csv(source)
    commands = [
        CleanText("şehir", ["strip", "title"]),
        CastType("para", "float"),
        FillMissing(AGE, "median"),
        FilterRows(f'"{AGE}" > 20'),
        DropDuplicateRows(),
    ]
    dataset = Dataset.from_frame(pl.scan_csv(source))
    for command in commands:
        dataset = command.apply(dataset)
    for flavour, build in (("polars", to_polars_script), ("pandas", to_pandas_script)):
        exec(compile(build(commands), flavour, "exec"), {})  # noqa: S102
        assert _table(pl.read_parquet("cleaned.parquet")) == _table(dataset.collect())


def test_newline_in_a_column_name_stays_inside_the_comment() -> None:
    code = to_polars_script([DropColumns(["a\nraise SystemExit('escaped')"])])
    assert not any(line.startswith("raise") for line in code.splitlines())
