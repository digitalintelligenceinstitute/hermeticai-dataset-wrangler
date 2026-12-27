"""Prompt construction for the AI assistant.

Two responsibilities:
  * summarise the current dataset compactly (so the model has context without dumping raw data);
  * describe the command catalogue and the strict *propose-only* JSON protocol the model must use.

The protocol is deliberately simple JSON (not vendor "function calling") because local models vary
in tool-calling support. A robust JSON contract works across LM Studio, Ollama and vLLM alike.
"""

from __future__ import annotations

from dataset_wrangler.core.profiling.models import DatasetProfile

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
                                   "dayfirst": bool|null}     # 05.09.2023 = 5 Sep if true;
                                                              # null = detect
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
- filter_rows             params: {"predicate": str}   # SQL WHERE clause, table is FROM tbl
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
    prompt = protocol.replace("{catalog}", COMMAND_CATALOG)
    if profile is not None:
        prompt += "\n\nCURRENT DATASET:\n" + summarise_profile(profile)
    return prompt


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
    for col in profile.columns[:max_columns]:
        flags = []
        if col.has_malformed_numbers:
            flags.append("malformed_numbers")
        if col.has_malformed_dates:
            flags.append("malformed_dates")
        if col.has_leading_trailing_ws:
            flags.append("whitespace")
        if col.has_invisible_chars:
            flags.append("invisible_chars")
        if col.is_nearly_constant:
            flags.append("nearly_constant")
        flag_str = f" flags={flags}" if flags else ""
        ex = col.examples[:3]
        lines.append(
            f"  - {col.name} [{col.dtype}, {col.semantic_type.value}] "
            f"missing={col.missing_pct}% unique={col.unique} examples={ex}{flag_str}"
        )
    if len(profile.columns) > max_columns:
        lines.append(f"  … and {len(profile.columns) - max_columns} more columns")
    return "\n".join(lines)
