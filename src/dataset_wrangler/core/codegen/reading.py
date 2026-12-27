"""Code that reads the source file in an exported script exactly as the app read it."""

from __future__ import annotations

from dataset_wrangler.core.engine.dataset import Dataset

# Column names the readers make up themselves, differently in Polars and pandas.
_INVENTED = ("_duplicated_", "__UNNAMED__", "column_")


def reading_code(source: Dataset | None, flavour: str) -> str:
    """Statements that create ``df`` from ``INPUT_PATH`` (``flavour``: ``polars`` / ``pandas``)."""
    pandas = flavour == "pandas"
    ext = source.source_path.suffix.lower() if source is not None and source.source_path else ".csv"
    options = dict(source.read_options) if source is not None else {}

    if ext in (".parquet", ".pq"):
        return f"df = {'pd' if pandas else 'pl'}.read_parquet(INPUT_PATH)"
    if ext in (".feather", ".arrow", ".ipc"):
        return "df = pd.read_feather(INPUT_PATH)" if pandas else "df = pl.read_ipc(INPUT_PATH)"
    if ext in (".jsonl", ".ndjson"):
        return ("df = pd.read_json(INPUT_PATH, lines=True, convert_dates=False)" if pandas
                else "df = pl.read_ndjson(INPUT_PATH)")
    if ext == ".json":
        return ('df = pd.read_json(INPUT_PATH, orient="records", convert_dates=False)' if pandas
                else "df = pl.read_json(INPUT_PATH)")
    if ext in (".sav", ".zsav", ".dta"):
        return _statistical(ext, pandas)
    if ext in (".rds", ".rdata", ".rda"):
        lines = ["import pyreadr", "", "df = next(iter(pyreadr.read_r(INPUT_PATH).values()))"]
        return "\n".join(lines if pandas else [*lines, "df = pl.from_pandas(df)"])

    code = (_excel if ext in (".xlsx", ".xls", ".xlsm") else _delimited)(options, pandas)
    names = source.columns if source is not None else []
    if pandas and any(not name or any(mark in name for mark in _INVENTED) for name in names):
        code += f"\ndf.columns = {names!r}"
    return code


def _delimited(options: dict[str, object], pandas: bool) -> str:
    separator = options.get("separator", ",")
    encoding = options.get("encoding", "utf-8")
    skip, has_header = options.get("skip_rows", 0), options.get("has_header", True)
    codes = options.get("text_columns") or []
    ragged = options.get("truncate_ragged_lines", False)

    arguments = ["INPUT_PATH"]
    if separator != ",":
        arguments.append(f"{'sep' if pandas else 'separator'}={separator!r}")
    if encoding != "utf-8":
        arguments.append(f"encoding={encoding!r}")
    if options.get("decimal_comma"):
        arguments.append("decimal=','" if pandas else "decimal_comma=True")
    if skip:
        arguments.append(f"{'skiprows' if pandas else 'skip_rows'}={skip}")
    if not has_header:
        arguments.append("header=None" if pandas else "has_header=False")
    if codes and pandas and has_header:
        arguments.append(f"dtype={dict.fromkeys(codes, 'str')!r}")
    elif codes and pandas:
        # Without a header pandas numbers the columns from 0; the app calls them column_1, …
        numbers = {int(str(code).removeprefix("column_")) - 1: "str" for code in codes}
        arguments.append(f"dtype={numbers!r}")
    elif codes:
        overrides = ", ".join(f"{code!r}: pl.String" for code in codes)
        arguments.append(f"schema_overrides={{{overrides}}}")

    if not pandas:
        if ragged:
            arguments.append("truncate_ragged_lines=True")
        arguments.append("infer_schema_length=None")
        return f"df = pl.read_csv({', '.join(arguments)})"
    if ragged:
        # Keep the first cells of a line that has too many, as the app does.
        arguments.append('engine="python", on_bad_lines=lambda cells: cells, index_col=False')
    return "\n".join([
        '# Only blank cells are missing; words such as "NA" stay text, exactly as in the app.',
        f"df = pd.read_csv({', '.join(arguments)},",
        '                 keep_default_na=False, na_values=[""], skip_blank_lines=False)',
    ])


def _excel(options: dict[str, object], pandas: bool) -> str:
    sheet, skip = options.get("sheet_name", 0), options.get("skip_rows", 0)
    has_header = options.get("has_header", True)
    if pandas:
        layout = f"header={skip}" if has_header else f"header=None, skiprows={skip}"
        return "\n".join([
            f"df = pd.read_excel(INPUT_PATH, sheet_name={sheet!r}, {layout},",
            '                   keep_default_na=False, na_values=[""])',
            'df = df.dropna(how="all").reset_index(drop=True)  # the app leaves out blank rows',
        ])
    layout = (f'read_options={{"header_row": {skip}}}' if has_header
              else f'has_header=False, read_options={{"skip_rows": {skip}}}')
    return (f"df = pl.read_excel(INPUT_PATH, sheet_name={sheet!r}, {layout},\n"
            "                   infer_schema_length=None)")


def _statistical(ext: str, pandas: bool) -> str:
    read = "read_dta" if ext == ".dta" else "read_sav"
    lines = ["import pyreadstat", "", f"df, _ = pyreadstat.{read}(INPUT_PATH)"]
    if pandas:
        lines.append('df = df.replace("", None)  # these formats store missing text as ""')
    else:
        lines.append('# These formats store missing text as "".')
        lines.append('df = pl.from_pandas(df).with_columns(pl.col(pl.String).replace("", None))')
    return "\n".join(lines)
