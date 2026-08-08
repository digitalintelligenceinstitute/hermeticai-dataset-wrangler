"""Codebook / data-dictionary building, rendering, and LLM-enrichment parsing."""

from __future__ import annotations

import json

import polars as pl
import pytest

from dataset_wrangler.core.codebook import (
    build_data_dictionary,
    to_apa_markdown,
    to_html,
    to_json,
    to_markdown,
)
from dataset_wrangler.core.codebook.enrich import apply_enrichment, parse_enrichment
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.profiling import profile_dataset


@pytest.fixture
def labelled_dataset() -> Dataset:
    df = pl.DataFrame(
        {
            "resp_id": list(range(1, 21)),
            "gender": [1, 2] * 10,
            "age": [20 + i for i in range(20)],
        }
    )
    return Dataset.from_frame(
        df,
        name="survey",
        variable_labels={"gender": "Respondent gender", "age": "Age in years"},
        value_labels={"gender": {1: "Male", 2: "Female"}},
    )


def _dictionary(dataset: Dataset):
    return build_data_dictionary(dataset, profile_dataset(dataset))


def test_dictionary_carries_labels_and_categories(labelled_dataset: Dataset) -> None:
    dic = _dictionary(labelled_dataset)
    gender = dic.variable("gender")
    assert gender is not None
    assert gender.label == "Respondent gender"
    # Value labels become categories with counts.
    coded = {c.value: c.label for c in gender.categories}
    assert coded == {1: "Male", 2: "Female"}
    assert all(c.count is not None for c in gender.categories)


def test_measurement_levels(labelled_dataset: Dataset) -> None:
    dic = _dictionary(labelled_dataset)
    assert dic.variable("resp_id").measurement_level == "nominal"     # identifier
    assert dic.variable("gender").measurement_level == "nominal"      # value-labelled
    assert dic.variable("age").measurement_level == "interval"        # plain integer measure


def test_renderers_produce_expected_shapes(labelled_dataset: Dataset) -> None:
    dic = _dictionary(labelled_dataset)

    md = to_markdown(dic)
    assert "# Data Dictionary — survey" in md
    assert "| `gender` |" in md

    html = to_html(dic)
    assert "<table>" in html and "resp_id" in html

    apa = to_apa_markdown(dic)
    assert "Codebook: survey" in apa
    assert "Male" in apa  # coding block

    parsed = json.loads(to_json(dic))
    assert parsed["dataset_name"] == "survey"
    assert len(parsed["variables"]) == 3


def test_enrichment_parse_and_apply(labelled_dataset: Dataset) -> None:
    dic = _dictionary(labelled_dataset)
    raw = (
        "```json\n"
        '{"variables": {'
        '"age": {"description": "Age of the respondent.", "measurement_level": "ratio"},'
        '"gender": {"description": "Respondent gender.", "measurement_level": "nominal"}'
        "}}\n```"
    )
    enrichment = parse_enrichment(raw)
    updated = apply_enrichment(dic, enrichment)
    assert updated == 2
    age = dic.variable("age")
    assert age.description == "Age of the respondent."
    assert age.measurement_level == "ratio"
    assert age.enriched


def test_enrichment_ignores_invalid_level(labelled_dataset: Dataset) -> None:
    dic = _dictionary(labelled_dataset)
    before = dic.variable("age").measurement_level
    apply_enrichment(dic, {"age": {"description": "x", "measurement_level": "bogus"}})
    # Description updates but the bogus level is rejected, keeping the inferred one.
    assert dic.variable("age").measurement_level == before


def test_enrichment_parse_handles_garbage() -> None:
    assert parse_enrichment("not json at all") == {}
