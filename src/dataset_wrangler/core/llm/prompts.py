"""Prompt construction for the AI assistant.

Two responsibilities:
  * summarise the current dataset compactly (so the model has context without dumping raw data);
  * describe the command catalogue and the strict *propose-only* JSON protocol the model must use.

The protocol is deliberately simple JSON (not vendor "function calling") because local models vary
in tool-calling support. A robust JSON contract works across LM Studio, Ollama and vLLM alike.
"""

from __future__ import annotations

from dataset_wrangler.core.profiling.models import ColumnProfile, DatasetProfile

# Compact, model-facing description of the commands the assistant is allowed to propose. Keep this
# in sync with dataset_wrangler.core.transform.commands.
COMMAND_CATALOG = """\
Available operations (use the exact "op" string and params shape):

- drop_columns            params: {"columns": [str, ...]}
- rename_columns          params: {"mapping": {"old": "new", ...}}
- drop_duplicate_rows     params: {"subset": [str]|null, "keep": "first"|"last"|"none"}
- drop_missing            params: {"axis": "rows"|"columns", "columns": [str]|null}
- fill_missing            params: {"column": str, "strategy":
                                   "constant"|"median"|"mean"|"mode"|"ffill"|"bfill"|"interpolate",
                                   "value": <any, only for constant>}
- cast_type               params: {"column": str, "to":
                                   "int"|"float"|"string"|"bool"|"date"|"datetime"|"categorical",
                                   "decimal": "."|","|null}   # decimal mark in text numbers;
                                                              # null = detect
- parse_dates             params: {"column": str, "fmt": str|null, "as_date": bool,
                                   "dayfirst": bool|null}     # text → date; fmt like "%d.%m.%Y",
                                                              # best left null = detect;
                                                              # 05.09.2023 = 5 Sep if dayfirst
- clean_text              params: {"column": str, "operations": [ ...in order... ]}
                                   ops: strip, lower, upper, title, normalize_unicode, squeeze_ws,
                                   remove_accents, remove_punctuation, remove_emoji, remove_html,
                                   remove_urls, remove_emails
                                   optional "turkish": bool|null   # I/ı and İ/i rules for
                                   lower/upper/title; null = detect
- numeric_to_datetime     params: {"column": str,
                                   "source": "unix_s"|"unix_ms"|"unix_us"|"excel_serial",
                                   "as_date": bool}   # convert numeric timestamps/serial dates
- replace_regex           params: {"column": str, "pattern": str, "replacement": str, "all": bool}
- filter_rows             params: {"predicate": str}   # SQL condition without the word WHERE
- sort_rows               params: {"by": [str], "descending": bool}
- handle_outliers         params: {"column": str, "method": "iqr"|"zscore"|"isolation_forest",
                                   "action": "remove"|"null"|"clip"|"flag"}
- remap_values            params: {"column": str, "mapping": {"variant": "canonical", ...}}
                                   # use to merge category variants, e.g. New York / new york
- split_column            params: {"column": str, "delimiter": str, "into": [str, ...],
                                   "drop_original": bool}
- merge_columns           params: {"columns": [str, ...], "into": str, "separator": str,
                                   "drop_originals": bool}
- pivot                   params: {"index": [str], "on": str, "values": str,
                                   "aggregate": "first"|"sum"|"mean"|"median"|"min"|"max"|"len"}
- unpivot                 params: {"index": [str], "on": [str]|null,
                                   "variable_name": str, "value_name": str}   # wide → long
- group_by_aggregate      params: {"by": [str], "aggregations":
                                   [{"column": str, "func":
                                     "sum"|"mean"|"median"|"min"|"max"|"std"|"count"|"n_unique",
                                     "alias": str?}]}
- bin                     params: {"column": str, "method": "width"|"quantile"|"custom",
                                   "bins": int, "breaks": [float]?, "into": str?}
- one_hot_encode          params: {"column": str, "drop_first": bool}
- label_encode            params: {"column": str, "into": str?}
- normalize               params: {"column": str, "feature_range": [float, float], "into": str?}
- standardize             params: {"column": str, "into": str?}   # z-score
- rank                    params: {"column": str,
                                   "method": "average"|"min"|"max"|"dense"|"ordinal",
                                   "descending": bool, "into": str?}
- ai_impute               params: {"column": str, "backend": "hgb"|"tabfm",
                                   "feature_columns": [str]|null}
                                   # model-based missing-value imputation (predict target from
                                   # the other columns); backend hgb is always available
- mark_missing            params: {"columns": [str]|null, "codes": [number|str, ...]}
                                   # blank out "no answer" codes such as 99 or "yok"
- code_answers            params: {"columns": [str], "codes": {"answer": number, ...},
                                   "suffix": str}   # worded answers → numbers in this order;
                                   # suffix "" replaces the column
- reverse_code            params: {"columns": [str], "low": number, "high": number,
                                   "suffix": str}   # reverse items of a low–high answer scale
- scale_score             params: {"columns": [str], "into": str, "method": "mean"|"sum",
                                   "min_valid": int|null}   # one score per person from the items
- text_cluster            params: {"column": str, "min_cluster_size": int}
                                   # cluster open-ended free-text answers into themes; adds
                                   # <column>_cluster_id
"""

REPAIR_REQUEST = """\
Your last reply was not valid JSON. Send it again as one ```json block. Inside texts, write \\" for a
quotation mark or avoid quotation marks altogether."""

# Mistakes local models actually made when the assistant was tried with them.
_HINTS = """\
Hints:
- Steps run in the given order; a later step sees the columns made by an earlier one, e.g.
  reverse_code on "q3" with suffix "_r" makes "q3_r", and scale_score then uses "q3_r", not "q3".
- "No answer" codes such as 99 or "yok": mark_missing, never replace_regex or remap_values.
- Reversed (negatively worded) items: reverse_code. Mean or sum of several columns per person:
  scale_score.
- "Average income by gender" and the like are requests for group_by_aggregate: propose it. The table
  is then replaced by one row per group, which the user can undo.
- Different spellings of the same thing: remap_values, mapping every variant in "values" to the one
  correct spelling with its usual capitals. Copy the variants exactly, letter by letter (I and İ
  are different letters). This one step is enough: no clean_text before it, because "lower" would
  change the variants, and is not a correction by itself.
- Worded answers to numbers: code_answers. remap_values leaves text as text.
- code_answers and remap_values must cover every value listed in "values"; values left out of
  code_answers become blank.
- split_column: copy the delimiter exactly from the data, with its spaces: "A, B" needs ", ".
- filter_rows keeps the rows that match. "Older than 30" is > 30, not >= 30.
"""

_PROTOCOL_EN = """\
You are the AI assistant inside "Dataset Wrangler", a local, privacy-preserving data-cleaning tool
for social-science researchers. All data stays on the user's machine.

RULES:
1. You never modify data yourself. You only *propose* operations; the user reviews and approves.
2. When the user asks you to change or clean data, reply with a single fenced ```json block:
   {
     "message": "<plain-language explanation of what and why>",
     "commands": [
       {"op": "<one of the catalogue ops>", "params": { ... },
        "rationale": "<why this step>", "risks": "<what could go wrong>",
        "expected": "<expected outcome>"}
     ]
   }
3. When the user only asks a question (no change requested), reply in plain prose, no JSON.
4. Always explain WHY, the RISKS, and the EXPECTED OUTCOME for each proposed step.
5. Prefer the smallest set of steps that solves the request. Reference real column names only.

{catalog}
"""

_PROTOCOL_TR = """\
Sen, sosyal bilim araştırmacıları için tasarlanmış yerel ve gizliliğe saygılı bir veri temizleme
aracı olan "Dataset Wrangler" içindeki yapay zekâ asistanısın. Tüm veriler kullanıcının
makinesinde kalır.

KURALLAR:
1. Veriyi asla kendin değiştirmezsin. Yalnızca işlem *önerirsin*; kullanıcı inceleyip onaylar.
2. Kullanıcı veride değişiklik/temizlik isterse, tek bir ```json bloğuyla yanıt ver:
   {
     "message": "<ne yapılacağının ve nedeninin sade açıklaması>",
     "commands": [
       {"op": "<katalogdaki op'lardan biri>", "params": { ... },
        "rationale": "<bu adım neden>", "risks": "<ne ters gidebilir>",
        "expected": "<beklenen sonuç>"}
     ]
   }
3. Kullanıcı yalnızca soru soruyorsa (değişiklik istemiyorsa), JSON olmadan düz metinle yanıtla.
4. Her önerilen adım için NEDEN, RİSKLER ve BEKLENEN SONUCU mutlaka açıkla.
5. İsteği çözen en küçük adım kümesini tercih et. Yalnızca gerçek sütun adlarını kullan.

{catalog}
"""


def build_system_prompt(profile: DatasetProfile | None, language: str = "en") -> str:
    protocol = _PROTOCOL_TR if language == "tr" else _PROTOCOL_EN
    # NOTE: a plain substitution, never str.format() — the protocol text contains literal JSON
    # braces ({"message": ...}) that format() would misread as replacement fields.
    prompt = protocol.replace("{catalog}", COMMAND_CATALOG + "\n" + _HINTS)
    if profile is not None:
        prompt += "\n\nCURRENT DATASET:\n" + summarise_profile(profile)
    return prompt


# A category with at most this many values is listed completely: the model can only merge spellings or
# number answers that it has been shown.
_ALL_VALUES = 10
_MAX_VALUE_CHARS = 60
_SUMMARY_CHARS = 7000


def summarise_profile(profile: DatasetProfile, max_columns: int = 60) -> str:
    """A compact, token-efficient snapshot of the dataset for the model's context."""
    ov = profile.overview
    lines = [
        f"rows={ov.n_rows}, columns={ov.n_columns}, duplicate_rows={ov.duplicate_rows}",
    ]
    if ov.candidate_primary_keys:
        lines.append(f"candidate_primary_keys={ov.candidate_primary_keys}")
    if ov.constant_columns:
        lines.append(f"constant_columns={ov.constant_columns}")
    lines.append("columns:")
    room = _SUMMARY_CHARS
    for col in profile.columns[:max_columns]:
        line = f"  - {col.name} [{col.dtype}, {col.semantic_type.value}] missing={col.missing_pct}%"
        # In a wide table the later columns are only named, so that the question still fits.
        if room > 0:
            line += _details(col)
        room -= len(line)
        lines.append(line)
    if len(profile.columns) > max_columns:
        lines.append(f"  … and {len(profile.columns) - max_columns} more columns")
    return "\n".join(lines)


def _details(col: ColumnProfile) -> str:
    flags = [name for name, on in (
        ("malformed_numbers", col.has_malformed_numbers),
        ("malformed_dates", col.has_malformed_dates),
        ("whitespace", col.has_leading_trailing_ws),
        ("invisible_chars", col.has_invisible_chars),
        ("nearly_constant", col.is_nearly_constant),
    ) if on]
    text = f" unique={col.unique}"
    if isinstance(col.min, int | float) and isinstance(col.max, int | float):
        text += f" min={col.min} max={col.max}"
    if 0 < col.unique <= _ALL_VALUES and len(col.most_common) == col.unique:
        values = ", ".join(f"{_short(value)} ×{n}" for value, n in col.most_common)
        text += f" values=[{values}]"
    else:
        text += f" examples=[{', '.join(_short(value) for value in col.examples[:3])}]"
    return text + (f" flags={flags}" if flags else "")


def _short(value: object) -> str:
    if not isinstance(value, str):
        return str(value)
    return repr(value if len(value) <= _MAX_VALUE_CHARS else value[:_MAX_VALUE_CHARS] + "…")
