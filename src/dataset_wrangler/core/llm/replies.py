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


_MESSAGE_SO_FAR = re.compile(r'"message"\s*:\s*"((?:[^"\\]|\\.)*)')


def readable_part(raw: str) -> tuple[str, bool]:
    """What can be shown of an answer that is still being written, and whether it is a proposal.

    A proposal is JSON; of that, only the explanation in ``"message"`` is meant for the reader.
    """
    if not looks_like_json(raw):
        return raw.rstrip("`").rstrip(), False  # the backticks may turn out to open a proposal
    before = re.split(r"```|\{", raw, maxsplit=1)[0].strip()
    message = _MESSAGE_SO_FAR.search(raw)
    text = ""
    if message:
        try:
            text = json.loads(f'"{message.group(1)}"', strict=False)
        except json.JSONDecodeError:  # cut off inside an escape sequence
            text = message.group(1)
    return "\n\n".join(part for part in (before, text) if part), True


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
