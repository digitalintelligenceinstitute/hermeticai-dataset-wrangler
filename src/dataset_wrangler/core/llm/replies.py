"""Getting a JSON object out of what a local model writes.

Small models wrap it in prose, forget the fence, or leave quotation marks unescaped inside a text
(``"rationale": "suffix="" replaces the column"``). The content is usable in all of these cases.
"""

from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json(raw: str) -> tuple[dict | None, str]:
    """Return the JSON object in ``raw`` (``None`` if there is none) and the text around it."""
    match = _FENCE.search(raw)
    if match:
        candidate, around = match.group(1), raw[: match.start()] + raw[match.end():]
    else:
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end < start:
            return None, raw.strip()
        candidate, around = raw[start:end + 1], raw[:start] + raw[end + 1:]
    for text in (candidate, _escape_inner_quotes(candidate)):
        try:
            payload = json.loads(text, strict=False)  # tolerate line breaks inside texts
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload, around.replace("```json", "").replace("```", "").strip()
    return None, raw.strip()


def looks_like_json(raw: str) -> bool:
    """True if the model tried to propose something rather than to answer in words."""
    return "```json" in raw or raw.lstrip().startswith("{") or '"commands"' in raw


def _escape_inner_quotes(text: str) -> str:
    """Escape the quotation marks that cannot be the end of the text they stand in."""
    out: list[str] = []
    inside = False
    i = 0
    while i < len(text):
        char = text[i]
        if char == "\\" and inside:
            out.append(text[i:i + 2])
            i += 2
            continue
        if char == '"':
            if not inside:
                inside = True
            elif re.match(r"\s*(?:[}\]:]|,\s*[\"{\[}\]]|,\s*(?:-?\d|true|false|null)|$)", text[i + 1:]):
                inside = False
            else:
                char = '\\"'
        out.append(char)
        i += 1
    return "".join(out)
