"""What the settings of a step are, so that a form for changing them can be put together.

:meth:`Command.params` gives the values; this module knows what each of them may be. A setting that
is not described here, such as the names a model has given to themes, keeps its value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dataset_wrangler.core.quality.outliers import ALL_METHODS
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import CleanText
from dataset_wrangler.core.transform.quality_commands import OUTLIER_ACTIONS


@dataclass(frozen=True)
class Field:
    """One setting. ``kind`` is one of

    ``column``, ``columns``: names from the table the step works on;
    ``choice``, ``choices``: one or several of ``choices``;
    ``condition``, ``text``, ``number``, ``integer``, ``flag``;
    ``lines``, ``numbers``: a list, written one per line;
    ``mapping``, ``number_mapping``: old value -> new value.
    """

    name: str
    kind: str
    choices: tuple[str, ...] = ()
    #: May be left empty.
    optional: bool = False


_AGGREGATES = ("first", "mean", "sum", "median", "min", "max", "len")

_ANYWHERE: dict[str, Field] = {f.name: f for f in (
    Field("column", "column"),
    Field("columns", "columns"),
    Field("by", "columns"),
    Field("index", "columns"),
    Field("subset", "columns", optional=True),
    Field("feature_columns", "columns", optional=True),
    Field("predicate", "condition"),
    Field("into", "text", optional=True),
    Field("suffix", "text", optional=True),
    Field("separator", "text", optional=True),
    Field("delimiter", "text"),
    Field("pattern", "text"),
    Field("replacement", "text", optional=True),
    Field("variable_name", "text"),
    Field("value_name", "text"),
    Field("fmt", "text", optional=True),
    Field("value", "text", optional=True),
    Field("k", "number"),
    Field("z_threshold", "number"),
    Field("low", "number"),
    Field("high", "number"),
    Field("bins", "integer"),
    Field("min_cluster_size", "integer"),
    Field("max_train_rows", "integer"),
    Field("min_valid", "integer", optional=True),
    Field("breaks", "numbers", optional=True),
    Field("labels", "lines", optional=True),
    Field("operations", "choices", CleanText._OPS),
    Field("keep", "choice", ("first", "last", "none")),
    Field("decimal", "choice", (".", ",")),
    Field("aggregate", "choice", _AGGREGATES),
    *(Field(name, "flag") for name in (
        "strict", "as_date", "dayfirst", "drop_first", "drop_original", "drop_originals", "all",
        "descending", "turkish",
    )),
)}

_IN_ONE_STEP: dict[tuple[str, str], Field | None] = {
    ("ai_impute", "backend"): Field("backend", "choice", ("hgb", "tabfm")),
    ("ai_impute", "task"): Field("task", "choice", ("regression", "classification")),
    ("bin", "method"): Field("method", "choice", ("width", "quantile", "custom")),
    ("cast_type", "to"): Field("to", "choice", (
        "int", "float", "string", "bool", "date", "datetime", "categorical")),
    ("code_answers", "codes"): Field("codes", "number_mapping"),
    ("drop_missing", "axis"): Field("axis", "choice", ("rows", "columns")),
    ("drop_missing", "columns"): Field("columns", "columns", optional=True),
    ("fill_missing", "strategy"): Field("strategy", "choice", (
        "constant", "mean", "median", "mode", "ffill", "bfill", "interpolate")),
    ("handle_outliers", "method"): Field("method", "choice", ALL_METHODS),
    ("handle_outliers", "action"): Field("action", "choice", OUTLIER_ACTIONS),
    ("mark_missing", "columns"): Field("columns", "columns", optional=True),
    ("mark_missing", "codes"): Field("codes", "lines"),
    ("merge_columns", "into"): Field("into", "text"),
    ("numeric_to_datetime", "source"): Field("source", "choice", (
        "unix_s", "unix_ms", "unix_us", "excel_serial")),
    ("pivot", "on"): Field("on", "column"),
    ("pivot", "values"): Field("values", "column"),
    ("rank", "method"): Field("method", "choice", ("average", "min", "max", "dense", "ordinal")),
    ("remap_values", "mapping"): Field("mapping", "mapping"),
    ("rename_columns", "mapping"): Field("mapping", "mapping"),
    ("scale_score", "into"): Field("into", "text"),
    ("scale_score", "method"): Field("method", "choice", ("mean", "sum")),
    ("split_column", "into"): Field("into", "lines"),
    ("text_cluster", "labels"): None,  # belong to the answers they were made for
    ("unpivot", "on"): Field("on", "columns", optional=True),
}

# Worked out from the data the first time and then kept, so that a step always does the same. They
# belong to the column they were worked out for.
_WORKED_OUT = ("decimal", "turkish", "dayfirst", "task", "labels", "labels_for")


def fields_of(command: Command) -> list[Field]:
    """The settings of ``command`` a person can change, in the order of its parameters."""
    found = []
    for name in command.params():
        key = (command.type_name, name)
        field = _IN_ONE_STEP[key] if key in _IN_ONE_STEP else _ANYWHERE.get(name)
        if field is not None:
            found.append(field)
    return found


def with_values(command: Command, values: dict[str, Any]) -> Command:
    """A copy of ``command`` with other settings. Raises ValueError if they do not fit together."""
    params = command.params()
    if values.get("column", params.get("column")) != params.get("column"):
        for name in _WORKED_OUT:
            if name in params and values.get(name) == params[name]:
                values = {**values, name: None}
            elif name in params and name not in values:
                params[name] = None
    return type(command).from_params({**params, **values})
