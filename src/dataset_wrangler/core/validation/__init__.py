"""Data validation: a lightweight, local, Polars-native expectations engine.

Inspired by Great Expectations / Pandera but dependency-free and offline: an *expectation* is a
simple rule (not-null, unique, in-range, in-set, matches-regex, of-type, max-missing) evaluated
against the data with Polars. Running a set of expectations yields a :class:`ValidationReport`;
the expectation set can be auto-suggested from the profile and saved to / loaded from YAML so a
schema travels with the dataset and re-runs on new versions.
"""

from dataset_wrangler.core.validation.engine import validate
from dataset_wrangler.core.validation.models import (
    Expectation,
    ExpectationKind,
    ExpectationResult,
    ValidationReport,
)
from dataset_wrangler.core.validation.schema_io import expectations_from_yaml, expectations_to_yaml
from dataset_wrangler.core.validation.suggest import suggest_expectations

__all__ = [
    "Expectation",
    "ExpectationKind",
    "ExpectationResult",
    "ValidationReport",
    "expectations_from_yaml",
    "expectations_to_yaml",
    "suggest_expectations",
    "validate",
]
