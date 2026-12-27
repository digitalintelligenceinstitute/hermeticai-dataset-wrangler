"""Render a :class:`DataDictionary` to Markdown, HTML, JSON, or an APA-style codebook.

The document has its own language, independent of the program's: a Turkish team may publish in
English. Only the JSON keeps its English keys, because other programs read it.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from html import escape

from dataset_wrangler.core.codebook.models import Category, DataDictionary, VariableEntry
from dataset_wrangler.core.i18n import Translator

_NOTHING = "–"


class _Words(Translator):
    """The words and number formats of a document."""

    def __call__(self, key: str, **params: object) -> str:
        return self.gettext(f"doc.{key}", **params)

    def share(self, percent: float) -> str:
        return self("percent", value=f"{percent:.1f}")

    def kind(self, v: VariableEntry) -> str:
        return self.term("is_constant" if v.semantic_type == "constant" else v.semantic_type)

    def level(self, v: VariableEntry) -> str:
        key = f"level.{v.measurement_level}"
        text = self.gettext(key)
        return v.measurement_level if text == key else text

    def size(self, dictionary: DataDictionary) -> str:
        text = self("size", rows=self.grouped(dictionary.n_rows),
                    columns=self.grouped(dictionary.n_columns))
        if dictionary.generated_at:
            text = self("generated", date=dictionary.generated_at) + " · " + text
        return text

    def summary_headings(self) -> list[str]:
        return ["#", *(self(key) for key in (
            "variable", "label", "type", "level", "missing_share", "unique"))]

    def facts(self, v: VariableEntry) -> list[tuple[str, str]]:
        """What is known about a variable apart from its examples, as (heading, text)."""
        facts = [(self("storage"), self.type_term(v.dtype)), (self("semantic"), self.kind(v))]
        if v.measurement_level:
            facts.append((self("measurement"), self.level(v)))
        facts.append((self("missing"), f"{self.grouped(v.n_missing)} ({self.share(v.missing_pct)})"))
        facts.append((self("unique_values"), self.grouped(v.n_unique)))
        if v.valid_range:
            facts.append((self("range"), v.valid_range))
        return facts

    def category_table(self, categories: list[Category]) -> tuple[list[str], list[list[str]]]:
        """Headings and rows; labels and counts only if there are any."""
        has_labels = any(c.label is not None for c in categories)
        has_counts = any(c.count is not None for c in categories)
        headings = [self("value")]
        headings += [self("label")] if has_labels else []
        headings += [self("count")] if has_counts else []
        rows = []
        for c in categories:
            row = [str(c.value)]
            row += [c.label or _NOTHING] if has_labels else []
            row += ["" if c.count is None else self.grouped(c.count)] if has_counts else []
            rows.append(row)
        return headings, rows


def _examples(v: VariableEntry) -> list[str]:
    return list(dict.fromkeys(str(e) for e in v.examples))[:5]


# --------------------------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------------------------


def to_json(dictionary: DataDictionary) -> str:
    return json.dumps(asdict(dictionary), indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------------------------
# Markdown (data dictionary)
# --------------------------------------------------------------------------------------------


def to_markdown(dictionary: DataDictionary, language: str = "en") -> str:
    words = _Words(language)
    lines = [f"# {words('title', name=dictionary.dataset_name)}", words.size(dictionary)]
    if dictionary.source:
        lines.append(f"{words('source')}: `{dictionary.source}`")
    lines += ["", f"## {words('summary')}"]
    lines += _markdown_table(words.summary_headings(), [
        [str(i), f"`{v.name}`", v.label or _NOTHING, words.kind(v), words.level(v) or _NOTHING,
         words.share(v.missing_pct), words.grouped(v.n_unique)]
        for i, v in enumerate(dictionary.variables, start=1)
    ])
    lines += ["", f"## {words('variables')}"]
    for v in dictionary.variables:
        lines.append(f"### `{v.name}`" + (f": {v.label}" if v.label else ""))
        if v.description:
            lines.append(v.description)
        lines.append("")
        lines += [f"- **{heading}:** {text}" for heading, text in words.facts(v)]
        if v.examples:
            examples = ", ".join(f"`{e}`" for e in _examples(v))
            lines.append(f"- **{words('examples')}:** {examples}")
        if v.categories:
            lines += ["", *_markdown_table(*words.category_table(v.categories))]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _markdown_table(headings: list[str], rows: list[list[str]]) -> list[str]:
    lines = [headings, ["---"] * len(headings), *rows]
    return ["| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |" for cells in lines]


# --------------------------------------------------------------------------------------------
# APA-style codebook
# --------------------------------------------------------------------------------------------


def to_apa_markdown(dictionary: DataDictionary, language: str = "en") -> str:
    """A narrative, APA-flavoured codebook (one entry per variable)."""
    words = _Words(language)
    rows = words.grouped(dictionary.n_rows)
    lines = [f"# {words('apa_title', name=dictionary.dataset_name)}", ""]
    lines.append(words("apa_intro", columns=words.grouped(dictionary.n_columns), rows=rows))
    if dictionary.generated_at:
        lines.append(words("apa_prepared", date=dictionary.generated_at))
    lines.append("")

    for i, v in enumerate(dictionary.variables, start=1):
        lines.append(f"## {i}. {v.name}")
        if v.label:
            lines.append(f"*{v.label}*")
        lines.append("")
        if v.description:
            lines += [v.description, ""]
        measure = words("apa_measure_text", type=words.kind(v),
                        level=words.level(v) or words("unspecified"))
        lines.append(f"**{words('apa_measure')}.** {measure}")
        if v.valid_range:
            lines.append(f"**{words('apa_range')}.** {v.valid_range}.")
        missing = words("apa_missing_text", missing=words.grouped(v.n_missing), rows=rows,
                        share=words.share(v.missing_pct), valid=words.share(100 - v.missing_pct))
        lines.append(f"**{words('apa_missing')}.** {missing}")
        if v.categories:
            lines.append(f"**{words('apa_coding')}.**")
            for c in v.categories:
                label = f" = {c.label}" if c.label else ""
                count = f" (n = {words.grouped(c.count)})" if c.count is not None else ""
                lines.append(f"- {c.value}{label}{count}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------
# HTML (self-contained, printable)
# --------------------------------------------------------------------------------------------


def to_html(dictionary: DataDictionary, language: str = "en") -> str:
    words = _Words(language)
    title = escape(words("title", name=dictionary.dataset_name))
    parts = [
        f"<!doctype html><html lang='{escape(language)}'><head><meta charset='utf-8'>",
        f"<title>{title}</title><style>{_CSS}</style></head><body>",
        f"<h1>{title}</h1>",
        f"<p class='meta'>{escape(words.size(dictionary))}</p>",
    ]
    if dictionary.source:
        parts.append(f"<p class='meta'>{escape(words('source'))}: "
                     f"<code>{escape(dictionary.source)}</code></p>")
    parts.append(f"<h2>{escape(words('summary'))}</h2>")
    parts.append(_html_table(words.summary_headings(), [
        [str(i), f"<code>{escape(v.name)}</code>", escape(v.label) or _NOTHING,
         escape(words.kind(v)), escape(words.level(v)) or _NOTHING,
         words.share(v.missing_pct), words.grouped(v.n_unique)]
        for i, v in enumerate(dictionary.variables, start=1)
    ]))
    parts.append(f"<h2>{escape(words('variables'))}</h2>")
    parts += [_html_variable(v, words) for v in dictionary.variables]
    parts.append("</body></html>")
    return "".join(parts)


def _html_variable(v: VariableEntry, words: _Words) -> str:
    head = f"<code>{escape(v.name)}</code>" + (f": {escape(v.label)}" if v.label else "")
    out = [f"<div class='var'><h3>{head}</h3>"]
    if v.description:
        out.append(f"<p>{escape(v.description)}</p>")
    out.append("<ul>")
    out += [f"<li><b>{escape(heading)}:</b> {escape(text)}</li>" for heading, text in words.facts(v)]
    if v.examples:
        examples = ", ".join(f"<code>{escape(e)}</code>" for e in _examples(v))
        out.append(f"<li><b>{escape(words('examples'))}:</b> {examples}</li>")
    out.append("</ul>")
    if v.categories:
        headings, rows = words.category_table(v.categories)
        cells = [[escape(cell) for cell in row] for row in rows]
        out.append(_html_table(headings, cells, kind=" class='cats'"))
    out.append("</div>")
    return "".join(out)


def _html_table(headings: list[str], rows: list[list[str]], *, kind: str = "") -> str:
    """``rows`` hold HTML, ``headings`` plain text."""
    head = "".join(f"<th>{escape(heading)}</th>" for heading in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f"<table{kind} cellpadding='5' cellspacing='0'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


_CSS = """
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 2rem;
       background: #ffffff; color: #1a202c; line-height: 1.5; }
h1 { margin-bottom: .25rem; }
.meta { color: #4a5568; margin: .1rem 0; }
table { border-collapse: collapse; width: 100%; margin: .5rem 0 1.5rem; }
th, td { border: 1px solid #e2e8f0; padding: .35rem .6rem; text-align: left; font-size: .92rem; }
th { background: #f7fafc; }
.var { border-top: 2px solid #edf2f7; padding-top: .5rem; margin-top: 1rem; }
.var h3 { margin-bottom: .3rem; }
.cats { width: auto; min-width: 40%; }
code { background: #edf2f7; padding: 0 .25rem; border-radius: 3px; }
"""
