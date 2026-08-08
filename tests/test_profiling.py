"""Profiler behaviour: overview, per-column stats, and data-quality flags."""

from __future__ import annotations

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.profiling import profile_dataset
from dataset_wrangler.core.profiling.models import SemanticType


def test_overview_basics(messy_dataset: Dataset) -> None:
    profile = profile_dataset(messy_dataset)
    ov = profile.overview
    assert ov.n_rows == 10
    assert ov.n_columns == 7
    assert "id" in ov.candidate_primary_keys
    assert "constant" in ov.constant_columns
    assert "empty" in ov.empty_columns


def test_missing_and_cardinality(messy_dataset: Dataset) -> None:
    profile = profile_dataset(messy_dataset)
    age = profile.column("age")
    assert age is not None
    assert age.missing == 2
    assert age.missing_pct == 20.0


def test_flags_detected(messy_dataset: Dataset) -> None:
    profile = profile_dataset(messy_dataset)

    income = profile.column("income")
    assert income is not None and income.has_malformed_numbers

    signup = profile.column("signup")
    assert signup is not None and signup.has_malformed_dates

    city = profile.column("city")
    assert city is not None and city.has_leading_trailing_ws

    constant = profile.column("constant")
    assert constant is not None and constant.is_constant
    assert constant.semantic_type is SemanticType.CONSTANT

    empty = profile.column("empty")
    assert empty is not None and empty.is_empty
    assert empty.semantic_type is SemanticType.EMPTY


def test_identifier_semantic_type(messy_dataset: Dataset) -> None:
    profile = profile_dataset(messy_dataset)
    ident = profile.column("id")
    assert ident is not None
    assert ident.semantic_type is SemanticType.IDENTIFIER
    assert ident.cardinality_pct == 100.0
