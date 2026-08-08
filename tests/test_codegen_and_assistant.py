"""Code generation and the assistant's propose-only reply parsing."""

from __future__ import annotations

import pytest
import yaml

from dataset_wrangler.core.codegen import to_pandas_script, to_polars_script, to_yaml_pipeline
from dataset_wrangler.core.llm.assistant import Assistant
from dataset_wrangler.core.llm.prompts import build_system_prompt
from dataset_wrangler.core.transform.commands import CleanText, DropColumns, FillMissing


def _pipeline():
    return [
        CleanText("city", ["strip", "lower", "title"]),
        DropColumns(["empty"]),
        FillMissing("age", "median"),
    ]


def test_polars_script_runs_and_mentions_steps() -> None:
    code = to_polars_script(_pipeline())
    assert "import polars as pl" in code
    assert "to_titlecase" in code
    assert "fill_null" in code
    compile(code, "<polars>", "exec")  # must be syntactically valid Python


def test_pandas_script_is_valid_python() -> None:
    code = to_pandas_script(_pipeline())
    assert "import pandas as pd" in code
    compile(code, "<pandas>", "exec")


def test_yaml_pipeline_round_trips() -> None:
    text = to_yaml_pipeline(_pipeline(), name="demo")
    doc = yaml.safe_load(text)
    steps = doc["pipeline"]["steps"]
    assert [s["op"] for s in steps] == ["clean_text", "drop_columns", "fill_missing"]


def test_assistant_parses_proposed_command() -> None:
    raw = (
        "Here is my suggestion.\n"
        "```json\n"
        '{"message": "Normalise city names.",'
        ' "commands": [{"op": "clean_text",'
        ' "params": {"column": "city", "operations": ["strip", "lower", "title"]},'
        ' "rationale": "collapse variants", "risks": "none", "expected": "canonical"}]}\n'
        "```"
    )
    reply = Assistant.parse_reply(raw)
    assert reply.has_proposals
    assert len(reply.proposed) == 1
    prop = reply.proposed[0]
    assert isinstance(prop.command, CleanText)
    assert prop.rationale == "collapse variants"


def test_assistant_prose_only_has_no_proposals() -> None:
    reply = Assistant.parse_reply("The income column mixes numbers and text.")
    assert not reply.has_proposals
    assert "income" in reply.message


def test_assistant_ignores_unknown_ops() -> None:
    raw = '```json\n{"message": "x", "commands": [{"op": "does_not_exist", "params": {}}]}\n```'
    reply = Assistant.parse_reply(raw)
    assert reply.proposed == []


@pytest.mark.parametrize("language", ["en", "tr"])
def test_system_prompt_survives_literal_json_braces(language: str) -> None:
    """Regression: the protocol text contains literal ``{"message": ...}`` JSON.

    Substituting the catalogue with str.format() made Python read those braces as replacement
    fields and raise KeyError('\\n  "message"'), which the UI then mis-reported as "LLM server not
    reachable". The prompt must build cleanly and keep the JSON example intact.
    """
    prompt = build_system_prompt(None, language)
    assert "{catalog}" not in prompt          # placeholder actually substituted
    assert '"message"' in prompt              # JSON protocol example preserved
    assert '"commands"' in prompt
    assert "clean_text" in prompt             # catalogue inlined
    assert "ai_impute" in prompt


def test_system_prompt_includes_profile_context() -> None:
    import polars as pl

    from dataset_wrangler.core.engine import Dataset
    from dataset_wrangler.core.profiling import profile_dataset

    dataset = Dataset.from_frame(pl.DataFrame({"age": [1, 2, None], "city": ["a", "b", "c"]}))
    prompt = build_system_prompt(profile_dataset(dataset), "en")
    assert "age" in prompt and "city" in prompt
