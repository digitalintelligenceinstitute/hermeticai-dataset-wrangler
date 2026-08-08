"""Render a :class:`DataDictionary` to Markdown, HTML, JSON, or an APA-style codebook."""

from __future__ import annotations

import json
from dataclasses import asdict
from html import escape

from dataset_wrangler.core.codebook.models import Category, DataDictionary, VariableEntry


# --------------------------------------------------------------------------------------------
# JSON
# --------------------------------------------------------------------------------------------


def to_json(dictionary: DataDictionary) -> str:
    return json.dumps(asdict(dictionary), indent=2, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------------------------
# Markdown (data dictionary)
# --------------------------------------------------------------------------------------------


def to_markdown(dictionary: DataDictionary) -> str:
    lines: list[str] = []
    lines.append(f"# Data Dictionary — {dictionary.dataset_name}")
    meta = f"Rows: {dictionary.n_rows:,} · Columns: {dictionary.n_columns}"
    if dictionary.generated_at:
        meta = f"Generated: {dictionary.generated_at} · " + meta
    lines.append(meta)
    if dictionary.source:
        lines.append(f"Source: `{dictionary.source}`")
    lines.append("")

    # Summary table.
    lines.append("## Summary")
    lines.append("| # | Variable | Label | Type | Level | Missing % | Unique |")
    lines.append("|---|----------|-------|------|-------|-----------|--------|")
    for i, v in enumerate(dictionary.variables, start=1):
        lines.append(
            f"| {i} | `{v.name}` | {v.label or '—'} | {v.semantic_type} | "
            f"{v.measurement_level or '—'} | {v.missing_pct:.1f}% | {v.n_unique:,} |"
        )
    lines.append("")

    # Per-variable detail.
    lines.append("## Variables")
    for v in dictionary.variables:
        heading = f"### `{v.name}`"
        if v.label:
            heading += f" — {v.label}"
        lines.append(heading)
        if v.description:
            lines.append(f"{v.description}")
        lines.append("")
        lines.append(f"- **Storage type:** {v.dtype}")
        lines.append(f"- **Semantic type:** {v.semantic_type}")
        if v.measurement_level:
            lines.append(f"- **Measurement level:** {v.measurement_level}")
        lines.append(f"- **Missing:** {v.n_missing:,} ({v.missing_pct:.1f}%)")
        lines.append(f"- **Unique values:** {v.n_unique:,}")
        if v.valid_range:
            lines.append(f"- **Range:** {v.valid_range}")
        if v.examples:
            lines.append(f"- **Examples:** {_join_examples(v.examples)}")
        if v.categories:
            lines.append("")
            lines.append(_markdown_categories(v.categories))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _markdown_categories(categories: list[Category]) -> str:
    has_labels = any(c.label is not None for c in categories)
    has_counts = any(c.count is not None for c in categories)
    header = "| Value |"
    sep = "|-------|"
    if has_labels:
        header += " Label |"
        sep += "-------|"
    if has_counts:
        header += " Count |"
        sep += "-------|"
    rows = [header, sep]
    for c in categories:
        row = f"| {c.value} |"
        if has_labels:
            row += f" {c.label or '—'} |"
        if has_counts:
            row += f" {'' if c.count is None else format(c.count, ',')} |"
        rows.append(row)
    return "\n".join(rows)


def _join_examples(examples: list[object], limit: int = 5) -> str:
    return ", ".join(f"`{e}`" for e in examples[:limit])


# --------------------------------------------------------------------------------------------
# APA-style codebook
# --------------------------------------------------------------------------------------------


def to_apa_markdown(dictionary: DataDictionary) -> str:
    """A narrative, APA-flavoured codebook (one entry per variable)."""
    lines: list[str] = []
    lines.append(f"# Codebook: {dictionary.dataset_name}")
    lines.append("")
    lines.append(
        f"This codebook documents {dictionary.n_columns} variables measured across "
        f"{dictionary.n_rows:,} cases."
    )
    if dictionary.generated_at:
        lines.append(f"Prepared {dictionary.generated_at}.")
    lines.append("")

    for i, v in enumerate(dictionary.variables, start=1):
        lines.append(f"## {i}. {v.name}")
        if v.label:
            lines.append(f"*{v.label}*")
        lines.append("")
        if v.description:
            lines.append(v.description)
            lines.append("")
        level = v.measurement_level or "unspecified"
        lines.append(f"**Type of measure.** {v.semantic_type} ({level} level).")
        if v.valid_range:
            lines.append(f"**Valid range.** {v.valid_range}.")
        completeness = 100 - v.missing_pct
        lines.append(
            f"**Missing data.** {v.n_missing:,} of {dictionary.n_rows:,} cases "
            f"({v.missing_pct:.1f}%) are missing ({completeness:.1f}% valid)."
        )
        if v.categories:
            lines.append("**Coding.**")
            for c in v.categories:
                label = f" = {c.label}" if c.label else ""
                count = f" (n = {c.count:,})" if c.count is not None else ""
                lines.append(f"- {c.value}{label}{count}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------------------------
# HTML (self-contained, printable)
# --------------------------------------------------------------------------------------------


def to_html(dictionary: DataDictionary) -> str:
    parts: list[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'>")
    parts.append(f"<title>Data Dictionary — {escape(dictionary.dataset_name)}</title>")
    parts.append("<style>" + _CSS + "</style></head><body>")
    parts.append(f"<h1>Data Dictionary — {escape(dictionary.dataset_name)}</h1>")
    meta = f"Rows: {dictionary.n_rows:,} · Columns: {dictionary.n_columns}"
    if dictionary.generated_at:
        meta = f"Generated: {escape(dictionary.generated_at)} · " + meta
    parts.append(f"<p class='meta'>{meta}</p>")
    if dictionary.source:
        parts.append(f"<p class='meta'>Source: <code>{escape(dictionary.source)}</code></p>")

    # Summary table.
    parts.append("<h2>Summary</h2><table><thead><tr>"
                 "<th>#</th><th>Variable</th><th>Label</th><th>Type</th>"
                 "<th>Level</th><th>Missing %</th><th>Unique</th></tr></thead><tbody>")
    for i, v in enumerate(dictionary.variables, start=1):
        parts.append(
            f"<tr><td>{i}</td><td><code>{escape(v.name)}</code></td>"
            f"<td>{escape(v.label) or '—'}</td><td>{escape(v.semantic_type)}</td>"
            f"<td>{escape(v.measurement_level) or '—'}</td>"
            f"<td>{v.missing_pct:.1f}%</td><td>{v.n_unique:,}</td></tr>"
        )
    parts.append("</tbody></table>")

    # Detail.
    parts.append("<h2>Variables</h2>")
    for v in dictionary.variables:
        parts.append(_html_variable(v))
    parts.append("</body></html>")
    return "".join(parts)


def _html_variable(v: VariableEntry) -> str:
    head = f"<code>{escape(v.name)}</code>"
    if v.label:
        head += f" — {escape(v.label)}"
    out = [f"<div class='var'><h3>{head}</h3>"]
    if v.description:
        out.append(f"<p>{escape(v.description)}</p>")
    out.append("<ul>")
    out.append(f"<li><b>Storage type:</b> {escape(v.dtype)}</li>")
    out.append(f"<li><b>Semantic type:</b> {escape(v.semantic_type)}</li>")
    if v.measurement_level:
        out.append(f"<li><b>Measurement level:</b> {escape(v.measurement_level)}</li>")
    out.append(f"<li><b>Missing:</b> {v.n_missing:,} ({v.missing_pct:.1f}%)</li>")
    out.append(f"<li><b>Unique values:</b> {v.n_unique:,}</li>")
    if v.valid_range:
        out.append(f"<li><b>Range:</b> {escape(v.valid_range)}</li>")
    if v.examples:
        ex = ", ".join(f"<code>{escape(str(e))}</code>" for e in v.examples[:5])
        out.append(f"<li><b>Examples:</b> {ex}</li>")
    out.append("</ul>")
    if v.categories:
        out.append(_html_categories(v.categories))
    out.append("</div>")
    return "".join(out)


def _html_categories(categories: list[Category]) -> str:
    has_labels = any(c.label is not None for c in categories)
    has_counts = any(c.count is not None for c in categories)
    header = "<tr><th>Value</th>"
    if has_labels:
        header += "<th>Label</th>"
    if has_counts:
        header += "<th>Count</th>"
    header += "</tr>"
    rows = [header]
    for c in categories:
        row = f"<tr><td>{escape(str(c.value))}</td>"
        if has_labels:
            row += f"<td>{escape(c.label or '—')}</td>"
        if has_counts:
            row += f"<td>{'' if c.count is None else format(c.count, ',')}</td>"
        row += "</tr>"
        rows.append(row)
    return "<table class='cats'>" + "".join(rows) + "</table>"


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
