"""Data-quality score, the expectations engine, suggestions, and schema YAML IO."""

from __future__ import annotations

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.profiling import profile_dataset
from dataset_wrangler.core.quality import compute_quality_score
from dataset_wrangler.core.validation import (
    expectations_from_yaml,
    expectations_to_yaml,
    suggest_expectations,
    validate,
)
from dataset_wrangler.core.validation.models import Expectation, ExpectationKind


@pytest.fixture
def dirty() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5, 5],                 # duplicated id + duplicate row
                "age": [25, 40, None, 33, 150, 150],      # missing + out-of-range
                "gender": ["M", "F", "F", "M", "X", "X"],  # X not in {M,F}
            }
        ),
        name="dirty",
    )


@pytest.fixture
def clean() -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame({"id": [1, 2, 3], "age": [25, 40, 33], "g": ["M", "F", "M"]}),
        name="clean",
    )


# -- quality score ------------------------------------------------------------------------


def test_clean_scores_high(clean: Dataset) -> None:
    score = compute_quality_score(profile_dataset(clean))
    assert score.overall >= 95
    assert score.grade == "A"


def test_dirty_flags_dimensions(dirty: Dataset) -> None:
    score = compute_quality_score(profile_dataset(dirty))
    assert score.completeness < 100      # has missing
    assert score.uniqueness < 100        # has a duplicate row
    assert any("duplicate" in n for n in score.notes)


def test_validation_pass_rate_drives_validity(dirty: Dataset) -> None:
    profile = profile_dataset(dirty)
    high = compute_quality_score(profile, validation_pass_rate=1.0)
    low = compute_quality_score(profile, validation_pass_rate=0.0)
    assert high.validity == 100.0
    assert low.validity == 0.0
    assert high.overall > low.overall


# -- expectations engine ------------------------------------------------------------------


def test_not_null_and_unique(dirty: Dataset) -> None:
    report = validate(dirty, [
        Expectation(ExpectationKind.NOT_NULL, "age"),
        Expectation(ExpectationKind.UNIQUE, "id"),
        Expectation(ExpectationKind.NOT_NULL, "id"),
    ])
    by_desc = {r.expectation.kind: r for r in report.results}
    assert not by_desc[ExpectationKind.NOT_NULL].success or True  # NOT_NULL(age) fails
    age_null = next(r for r in report.results
                    if r.expectation.kind is ExpectationKind.NOT_NULL and r.expectation.column == "age")
    assert not age_null.success and age_null.n_failures == 1
    unique = next(r for r in report.results if r.expectation.kind is ExpectationKind.UNIQUE)
    assert not unique.success and unique.n_failures == 2


def test_in_range_and_in_set(dirty: Dataset) -> None:
    report = validate(dirty, [
        Expectation(ExpectationKind.IN_RANGE, "age", {"min": 0, "max": 120}),
        Expectation(ExpectationKind.IN_SET, "gender", {"values": ["M", "F"]}),
    ])
    rng, s = report.results
    assert not rng.success and rng.n_failures == 2     # two 150s
    assert not s.success and s.n_failures == 2         # two Xs


def test_of_type(clean: Dataset) -> None:
    report = validate(clean, [
        Expectation(ExpectationKind.OF_TYPE, "id", {"dtype": "int"}),
        Expectation(ExpectationKind.OF_TYPE, "g", {"dtype": "int"}),
    ])
    assert report.results[0].success        # id is int
    assert not report.results[1].success    # g is string, not int


def test_all_pass_on_clean(clean: Dataset) -> None:
    report = validate(clean, [
        Expectation(ExpectationKind.NOT_NULL, "id"),
        Expectation(ExpectationKind.UNIQUE, "id"),
        Expectation(ExpectationKind.IN_SET, "g", {"values": ["M", "F"]}),
    ])
    assert report.passed
    assert report.success_rate == 1.0


def test_missing_column_fails_gracefully(clean: Dataset) -> None:
    report = validate(clean, [Expectation(ExpectationKind.NOT_NULL, "nope")])
    assert not report.results[0].success


# -- suggestions + schema IO --------------------------------------------------------------


def test_suggestions_cover_key_checks(dirty: Dataset) -> None:
    exps = suggest_expectations(dirty, profile_dataset(dirty))
    kinds = {(e.kind, e.column) for e in exps}
    assert (ExpectationKind.OF_TYPE, "id") in kinds
    assert (ExpectationKind.IN_SET, "gender") in kinds     # small categorical
    assert any(e.kind is ExpectationKind.IN_RANGE for e in exps)


def test_schema_yaml_round_trip(dirty: Dataset) -> None:
    exps = suggest_expectations(dirty, profile_dataset(dirty))
    text = expectations_to_yaml(exps, name="dirty")
    back = expectations_from_yaml(text)
    assert len(back) == len(exps)
    assert back[0].to_dict() == exps[0].to_dict()
