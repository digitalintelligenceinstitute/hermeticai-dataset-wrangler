"""Data dictionary & codebook generation.

Turns a :class:`~dataset_wrangler.core.profiling.models.DatasetProfile` (plus any variable/value
labels imported from SPSS/Stata) into a structured :class:`DataDictionary`, which can be rendered
to Markdown, HTML, JSON, or an APA-style codebook — and optionally enriched with plain-language
descriptions and measurement levels by the local LLM.

The offline build is fully deterministic; the LLM only *adds* descriptive prose to fields the user
can review and edit before export.
"""

from dataset_wrangler.core.codebook.builder import build_data_dictionary
from dataset_wrangler.core.codebook.models import Category, DataDictionary, VariableEntry
from dataset_wrangler.core.codebook.render import (
    to_apa_markdown,
    to_html,
    to_json,
    to_markdown,
)

__all__ = [
    "Category",
    "DataDictionary",
    "VariableEntry",
    "build_data_dictionary",
    "to_apa_markdown",
    "to_html",
    "to_json",
    "to_markdown",
]
