"""Outlier detection, fuzzy variant clustering, and their commands."""

from __future__ import annotations

import datetime as dt

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.quality import cluster_values, detect_outliers
from dataset_wrangler.core.quality.clustering import cluster_column
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.quality_commands import HandleOutliers, RemapValues


@pytest.fixture
def outlier_dataset() -> Dataset:
    # 999 and -500 are gross outliers; the rest cluster tightly around 10–13.
    return Dataset.from_frame(
        pl.DataFrame({"value": [10, 11, 12, 10, 9, 11, 10, 12, 13, 999, -500, 11, 10, 12]}),
        name="outliers",
    )


@pytest.fixture
def variants_dataset() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "city": [
                    "New York", "new york", "NEW YORK", " New York ", "New york",
                    "Boston", "boston", "BOSTON", "Bostn", "Boston", "New York",
                ]
            }
        ),
        name="variants",
    )


# -- outlier detection --------------------------------------------------------------------


def test_iqr_detects_gross_outliers(outlier_dataset: Dataset) -> None:
    result = detect_outliers(outlier_dataset, "value", method="iqr")
    assert result.n_outliers == 2
    assert set(result.sample_values) == {999, -500}
    assert result.lower is not None and result.upper is not None


def test_zscore_bounds_are_symmetric(outlier_dataset: Dataset) -> None:
    result = detect_outliers(outlier_dataset, "value", method="zscore", z_threshold=3.0)
    assert result.n_outliers >= 1
    mid = (result.lower + result.upper) / 2
    mean = outlier_dataset.collect().get_column("value").mean()
    assert mid == pytest.approx(mean, abs=1e-6)


def test_isolation_forest_is_deterministic(outlier_dataset: Dataset) -> None:
    r1 = detect_outliers(outlier_dataset, "value", method="isolation_forest")
    r2 = detect_outliers(outlier_dataset, "value", method="isolation_forest")
    assert r1.n_outliers == r2.n_outliers > 0


def test_detect_rejects_non_numeric(variants_dataset: Dataset) -> None:
    with pytest.raises(ValueError):
        detect_outliers(variants_dataset, "city", method="iqr")


# -- HandleOutliers actions ---------------------------------------------------------------


def test_handle_outliers_remove(outlier_dataset: Dataset) -> None:
    out = HandleOutliers("value", "iqr", "remove").apply(outlier_dataset).collect()
    assert out.height == 12  # 14 - 2 removed
    assert 999 not in out.get_column("value").to_list()


def test_handle_outliers_clip(outlier_dataset: Dataset) -> None:
    out = HandleOutliers("value", "iqr", "clip").apply(outlier_dataset).collect()
    assert out.height == 14  # rows preserved
    assert out.get_column("value").max() <= 15
    assert out.get_column("value").min() >= 7


def test_handle_outliers_flag_adds_column(outlier_dataset: Dataset) -> None:
    out = HandleOutliers("value", "iqr", "flag").apply(outlier_dataset).collect()
    assert "value__outlier" in out.columns
    assert out.get_column("value__outlier").sum() == 2


def test_handle_outliers_null(outlier_dataset: Dataset) -> None:
    out = HandleOutliers("value", "iqr", "null").apply(outlier_dataset).collect()
    assert out.height == 14
    assert out.get_column("value").null_count() == 2


def test_handle_outliers_serialisation_round_trip() -> None:
    cmd = HandleOutliers("value", "zscore", "clip", z_threshold=2.5)
    rebuilt = command_from_dict(cmd.to_dict())
    assert isinstance(rebuilt, HandleOutliers)
    assert rebuilt.z_threshold == 2.5
    assert rebuilt.action == "clip"


def test_handle_outliers_codegen_compiles() -> None:
    for method in ("iqr", "zscore"):
        for action in ("remove", "null", "clip", "flag"):
            cmd = HandleOutliers("value", method, action)
            compile("import polars as pl\ndf=None\n" + cmd.to_polars(), "<p>", "exec")
            compile("import pandas as pd\ndf=None\n" + cmd.to_pandas(), "<pd>", "exec")


# -- clustering ---------------------------------------------------------------------------


def test_clustering_groups_variants(variants_dataset: Dataset) -> None:
    clusters = cluster_column(variants_dataset, "city", threshold=85)
    canon = {c.canonical for c in clusters}
    assert "New York" in canon
    assert "Boston" in canon


def test_clustering_canonical_is_most_frequent() -> None:
    values = ["apple", "apple", "Apple", "APPLE", "aple"]
    clusters = cluster_values(values, threshold=80)
    assert len(clusters) == 1
    assert clusters[0].canonical == "apple"  # most frequent original


def test_remap_values_applies_mapping(variants_dataset: Dataset) -> None:
    clusters = cluster_column(variants_dataset, "city", threshold=85)
    mapping: dict[str, str] = {}
    for c in clusters:
        mapping.update(c.mapping())
    out = RemapValues("city", mapping).apply(variants_dataset).collect()
    assert set(out.get_column("city").unique().to_list()) == {"New York", "Boston"}


@pytest.mark.parametrize(("dtype", "mapping", "expected", "values"), [
    (pl.Int64, {"1": "9"}, pl.Int64, [9, 99, None]),
    (pl.Int64, {"99": None}, pl.Int64, [1, None, None]),
    (pl.Float64, {"99": "9"}, pl.Float64, [1.0, 9.0, None]),  # written without the ".0"
    (pl.Int64, {"1": "1.5"}, pl.Float64, [1.5, 99.0, None]),
    (pl.Int8, {"1": "300"}, pl.Int64, [300, 99, None]),
    (pl.Int64, {"1": "bir"}, pl.String, ["bir", "99", None]),
    (pl.Int64, {"abc": "def"}, pl.Int64, [1, 99, None]),
])
def test_replacing_keeps_numbers_numeric_where_the_new_values_fit(
    dtype, mapping, expected, values
) -> None:
    frame = pl.DataFrame({"yaş": pl.Series([1, 99, None], dtype=dtype)})
    result = RemapValues("yaş", mapping).apply(Dataset.from_frame(frame)).collect()["yaş"]
    assert (result.dtype, result.to_list()) == (expected, values)


def test_replacing_keeps_dates_and_true_false() -> None:
    frame = pl.DataFrame({"d": [dt.date(1900, 1, 1), dt.date(2020, 5, 1)], "b": [True, False]})
    dataset = Dataset.from_frame(frame)
    dataset = RemapValues("d", {"1900-01-01": None}).apply(dataset)
    dataset = RemapValues("b", {"True": "false"}).apply(dataset)
    assert dataset.collect().rows() == [(None, False), (dt.date(2020, 5, 1), False)]
    assert RemapValues("b", {"false": "hayır"}).apply(dataset).dtype_of("b") == pl.String


def test_remap_values_round_trip() -> None:
    cmd = RemapValues("city", {"nyc": "New York"})
    rebuilt = command_from_dict(cmd.to_dict())
    assert isinstance(rebuilt, RemapValues)
    assert rebuilt.mapping == {"nyc": "New York"}


def test_cluster_min_size_filters_singletons() -> None:
    # Distinct, dissimilar values should not form any multi-member cluster.
    clusters = cluster_values(["cat", "dog", "fish"], threshold=90)
    assert clusters == []
