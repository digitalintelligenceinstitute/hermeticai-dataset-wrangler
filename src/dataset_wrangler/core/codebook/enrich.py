"""Optional LLM enrichment of a data dictionary.

Given the deterministic dictionary, the local model fills in two descriptive fields per variable:
a plain-language ``description`` (the likely meaning) and a refined ``measurement_level``. It only
*adds prose* — it never changes counts, types, or category codes — so the result is safe to review
and edit before export. If the LLM is unavailable, the dictionary stays as it is.
"""

from __future__ import annotations

from dataclasses import replace

from dataset_wrangler.core.codebook.models import DataDictionary
from dataset_wrangler.core.llm.client import LLMClient, LLMError
from dataset_wrangler.core.llm.replies import extract_json

# Descriptions of more variables than this may not fit into one answer.
_PER_REQUEST = 12
_VALID_LEVELS = {"nominal", "ordinal", "interval", "ratio"}

_SYSTEM_EN = """\
You are a research data documentarian. Given a list of dataset variables (name, existing label,
type, example values, and any category codes), write a concise, plain-language description of what
each variable most likely represents, and choose its measurement level.

Reply with ONE fenced ```json block, no prose outside it:
{"variables": {"<name>": {"description": "<one or two sentences>",
                          "measurement_level": "nominal|ordinal|interval|ratio"}, ...}}

Rules: base descriptions only on the given evidence; do not invent categories or values; keep each
description under 40 words; use the researcher's likely intent. Write descriptions in ENGLISH.
"""

_SYSTEM_TR = """\
Sen bir araştırma verisi dokümantasyon uzmanısın. Verilen değişkenler (ad, mevcut etiket, tip,
örnek değerler ve varsa kategori kodları) için her değişkenin büyük olasılıkla neyi temsil
ettiğini kısa ve sade bir dille açıkla ve ölçüm düzeyini seç.

Yanıtı TEK bir ```json bloğuyla ver, blok dışında metin yazma:
{"variables": {"<ad>": {"description": "<bir iki cümle>",
                        "measurement_level": "nominal|ordinal|interval|ratio"}, ...}}

Kurallar: açıklamaları yalnızca verilen kanıta dayandır; kategori/değer uydurma; her açıklamayı
40 kelimenin altında tut. Açıklamaları TÜRKÇE yaz.
"""


def build_enrichment_messages(
    dictionary: DataDictionary, language: str = "en"
) -> list[dict[str, str]]:
    system = _SYSTEM_TR if language == "tr" else _SYSTEM_EN
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": _describe_variables(dictionary)},
    ]


def _describe_variables(dictionary: DataDictionary) -> str:
    lines = [f"Dataset: {dictionary.dataset_name} ({dictionary.n_rows} rows)"]
    lines.append("Variables:")
    for v in dictionary.variables:
        cats = ""
        if v.categories:
            shown = "; ".join(
                f"{c.value}={c.label}" if c.label else f"{c.value}"
                for c in v.categories[:8]
            )
            cats = f" categories=[{shown}]"
        label = f" label='{v.label}'" if v.label else ""
        examples = f" examples={v.examples[:4]}" if v.examples else ""
        if v.valid_range:  # otherwise four examples of a 1–5 scale read like a 1–4 scale
            examples += f" range={v.valid_range}"
        lines.append(
            f"- {v.name}{label} type={v.semantic_type}"
            f" level={v.measurement_level or '?'}{examples}{cats}"
        )
    return "\n".join(lines)


def parse_enrichment(raw: str) -> dict[str, dict[str, str]]:
    """Extract ``{name: {description, measurement_level}}`` from a model reply."""
    payload, _ = extract_json(raw)
    if payload is None:
        return {}
    variables = payload.get("variables", payload)  # tolerate a top-level map
    if not isinstance(variables, dict):
        return {}
    out: dict[str, dict[str, str]] = {}
    for name, info in variables.items():
        if isinstance(info, dict):
            out[str(name)] = {
                "description": str(info.get("description", "")).strip(),
                "measurement_level": str(info.get("measurement_level", "")).strip().lower(),
            }
    return out


def apply_enrichment(dictionary: DataDictionary, enrichment: dict[str, dict[str, str]]) -> int:
    """Merge parsed enrichment into the dictionary. Returns the number of variables updated."""
    updated = 0
    for var in dictionary.variables:
        info = enrichment.get(var.name)
        if not info:
            continue
        if info.get("description"):
            var.description = info["description"]
        level = info.get("measurement_level", "")
        if level in _VALID_LEVELS:
            var.measurement_level = level
        var.enriched = True
        updated += 1
    return updated


def enrich_dictionary(
    dictionary: DataDictionary, client: LLMClient, *, language: str = "en"
) -> int:
    """Enrich ``dictionary`` in place using ``client``. Returns the number of variables updated.

    Raises :class:`LLMError` if the model fails before anything has been described.
    """
    updated = 0
    for start in range(0, len(dictionary.variables), _PER_REQUEST):
        part = replace(dictionary, variables=dictionary.variables[start:start + _PER_REQUEST])
        try:
            raw = client.chat(build_enrichment_messages(part, language), think=False)
        except LLMError:
            if not updated:
                raise
            break
        updated += apply_enrichment(part, parse_enrichment(raw))
    return updated
