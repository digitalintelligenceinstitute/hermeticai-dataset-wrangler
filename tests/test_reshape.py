"""Reshape & encoding commands: split/merge, pivot/unpivot, group-by, bin, one-hot, label."""

from __future__ import annotations

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.transform.base import command_from_dict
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


@pytest.fixture
def people() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "name": ["Ada Lovelace", "Alan Turing", "Grace Hopper"],
                "country": ["UK", "UK", "US"],
                "score": [88, 72, 95],
            }
        ),
        name="people",
    )


def test_split_column(people: Dataset) -> None:
    out = SplitColumn("name", " ", ["first", "last"], drop_original=True).apply(people).collect()
    assert out.get_column("first").to_list() == ["Ada", "Alan", "Grace"]
    assert "name" not in out.columns


def test_merge_columns(people: Dataset) -> None:
    out = MergeColumns(["country", "name"], "tag", "/").apply(people).collect()
    assert out.get_column("tag")[0] == "UK/Ada Lovelace"


def test_group_by_aggregate(people: Dataset) -> None:
    out = (
        GroupByAggregate(
            ["country"],
            [{"column": "score", "func": "mean"}, {"column": "score", "func": "max", "alias": "top"}],
        )
        .apply(people)
        .collect()
        .sort("country")
    )
    row = out.filter(pl.col("country") == "UK").to_dicts()[0]
    assert row["score_mean"] == 80.0
    assert row["top"] == 88


def test_bin_width_and_quantile(people: Dataset) -> None:
    width = Bin("score", "width", 2, into="band").apply(people).collect()
    assert width.get_column("band").n_unique() >= 1
    quant = Bin("score", "quantile", 2, into="q").apply(people).collect()
    assert "q" in quant.columns


def test_one_hot_encode(people: Dataset) -> None:
    out = OneHotEncode("country").apply(people).collect()
    assert {"country_UK", "country_US"} <= set(out.columns)
    assert "country" not in out.columns


def test_label_encode(people: Dataset) -> None:
    out = LabelEncode("country", into="country_code").apply(people).collect()
    codes = out.get_column("country_code").to_list()
    assert codes[0] == codes[1]           # both UK share a code
    assert codes[0] != codes[2]           # US differs


def test_pivot_and_unpivot() -> None:
    long = Dataset.from_frame(
        pl.DataFrame({"id": [1, 1, 2, 2], "k": ["a", "b", "a", "b"], "v": [10, 20, 30, 40]})
    )
    wide = Pivot(["id"], "k", "v", "first").apply(long).collect()
    assert {"id", "a", "b"} <= set(wide.columns)
    assert wide.filter(pl.col("id") == 1).to_dicts()[0] == {"id": 1, "a": 10, "b": 20}

    back = Unpivot(["id"], ["a", "b"], "k", "v").apply(Dataset.from_frame(wide)).collect()
    assert back.height == 4


def test_normalize_to_unit_range(people: Dataset) -> None:
    out = Normalize("score", into="s").apply(people).collect().get_column("s")
    assert out.min() == pytest.approx(0.0)
    assert out.max() == pytest.approx(1.0)


def test_normalize_custom_range(people: Dataset) -> None:
    out = Normalize("score", (0.0, 100.0), into="s").apply(people).collect().get_column("s")
    assert out.max() == pytest.approx(100.0)


def test_standardize_zero_mean(people: Dataset) -> None:
    out = Standardize("score", into="z").apply(people).collect().get_column("z")
    assert out.mean() == pytest.approx(0.0, abs=1e-9)


def test_rank(people: Dataset) -> None:
    out = Rank("score", method="ordinal", descending=True).apply(people).collect()
    # Highest score (95, Grace) ranks 1 when descending.
    top = out.sort("score", descending=True).to_dicts()[0]
    assert top["score_rank"] == 1


@pytest.mark.parametrize(
    "cmd",
    [
        SplitColumn("n", " ", ["a", "b"], True),
        MergeColumns(["a", "b"], "c", "-", True),
        Pivot(["i"], "k", "v", "sum"),
        Unpivot(["i"], ["a", "b"]),
        GroupByAggregate(["g"], [{"column": "x", "func": "sum", "alias": "total"}]),
        Bin("x", "quantile", 3, into="xb"),
        OneHotEncode("c", drop_first=True),
        LabelEncode("c", into="cc"),
        Normalize("x", (0.0, 1.0), into="xn"),
        Standardize("x", into="xz"),
        Rank("x", "dense", True, into="xr"),
    ],
)
def test_serialisation_round_trip(cmd) -> None:
    rebuilt = command_from_dict(cmd.to_dict())
    assert type(rebuilt) is type(cmd)
    assert rebuilt.to_dict() == cmd.to_dict()


def test_codegen_compiles(people: Dataset) -> None:
    cmds = [
        SplitColumn("name", " ", ["first", "last"]),
        GroupByAggregate(["country"], [{"column": "score", "func": "mean"}]),
        Bin("score", "quantile", 3),
        OneHotEncode("country"),
        LabelEncode("country"),
        Pivot(["country"], "name", "score"),
        Unpivot(["country"]),
        Normalize("score", (0.0, 1.0)),
        Standardize("score"),
        Rank("score", "ordinal", True),
    ]
    for cmd in cmds:
        compile("import polars as pl\ndf=None\n" + cmd.to_polars(), "<p>", "exec")
        compile("import pandas as pd\ndf=None\n" + cmd.to_pandas(), "<pd>", "exec")
