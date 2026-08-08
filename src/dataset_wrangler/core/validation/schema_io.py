"""Save / load an expectation set as YAML, so a validation schema travels with the dataset."""

from __future__ import annotations

from collections.abc import Sequence

import yaml

from dataset_wrangler.core.validation.models import Expectation


def expectations_to_yaml(expectations: Sequence[Expectation], *, name: str = "schema") -> str:
    doc = {
        "schema": {
            "name": name,
            "generator": "dataset-wrangler",
            "version": 1,
            "expectations": [e.to_dict() for e in expectations],
        }
    }
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)


def expectations_from_yaml(text: str) -> list[Expectation]:
    data = yaml.safe_load(text) or {}
    schema = data.get("schema", data)
    return [Expectation.from_dict(item) for item in schema.get("expectations", [])]
