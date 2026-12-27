"""Readers/writers for the "native" columnar & text formats handled directly by Polars.

Covers: CSV, TSV, Parquet, Feather/Arrow IPC, JSON, JSONL. Where the format supports it
(CSV, Parquet, Feather, JSONL) we scan lazily so multi-GB files never fully materialise on load.
"""

from __future__ import annotations

import codecs
from pathlib import Path

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.io.base import DatasetReader, DatasetWriter
from dataset_wrangler.core.io.registry import register_reader, register_writer
from dataset_wrangler.core.io.sniff import sniff_delimited


def _name_of(path: Path) -> str:
    return path.stem


@register_reader
class DelimitedReader(DatasetReader):
    """CSV / TSV via Polars' streaming ``scan_csv`` (stays lazy for UTF-8 files).

    Options: ``separator``, ``encoding`` (a Python codec), ``decimal_comma``, ``skip_rows``,
    ``has_header``, ``truncate_ragged_lines``. Whatever is not given is worked out from the file.
    """

    extensions = (".csv", ".tsv", ".txt")
    label = "Delimited text"

    def read(self, path: Path, **options: object) -> Dataset:
        guess = sniff_delimited(path)
        separator = str(options.get("separator") or guess.separator)
        encoding = _codec(str(options.get("encoding") or guess.encoding))
        layout: dict[str, object] = {
            "separator": separator,
            "decimal_comma": bool(options.get("decimal_comma", guess.decimal_comma))
            and separator != ",",
            "skip_rows": int(options.get("skip_rows", guess.skip_rows)),  # type: ignore[call-overload]
            "has_header": bool(options.get("has_header", True)),
            "truncate_ragged_lines": bool(options.get("truncate_ragged_lines", False)),
        }

        def scan(**more: object) -> pl.LazyFrame:
            return pl.scan_csv(source, encoding="utf8-lossy", **layout, **more)  # type: ignore[arg-type]

        # Polars only scans UTF-8; anything else is converted in memory first.
        source: Path | bytes = path
        if encoding != "utf-8":
            source = path.read_bytes().decode(encoding, errors="replace").encode("utf-8")
        types: dict[str, object] = {
            # None means "look at every row before deciding on column types".
            "infer_schema_length": options.get("infer_schema_length", 10_000),
            "try_parse_dates": bool(options.get("try_parse_dates", False)),
            "ignore_errors": bool(options.get("ignore_errors", False)),
        }
        codes = _code_columns(scan(**types).collect_schema(), scan(infer_schema=False))
        lazy = scan(**types, schema_overrides=dict.fromkeys(codes, pl.String))
        # Polars leaves a doubled quote inside a quoted header as it is (the values are fine).
        escaped = {c: c.replace('""', '"') for c in lazy.collect_schema().names() if '""' in c}
        if escaped:
            lazy = lazy.rename(escaped)
        return Dataset.from_frame(
            lazy,
            name=_name_of(path),
            source_path=path,
            read_options={
                "encoding": encoding, **layout,
                "text_columns": [escaped.get(c, c) for c in codes],
            },
        )


def _codec(name: str) -> str:
    """Normalise an encoding name (``utf8-lossy``, ``Windows-1254``, …) to its Python codec."""
    codec = codecs.lookup(name.lower().removesuffix("-lossy")).name
    return "utf-8" if codec == "utf-8-sig" else codec


def _code_columns(schema: pl.Schema, text: pl.LazyFrame) -> list[str]:
    """Columns that hold codes written in digits, which a number type would damage.

    ``06100`` (a postcode) and ``0532…`` (a phone number) lose their leading zero as integers, and
    very long identifiers lose their last digits as floats.
    """
    patterns = {
        name: r"^\s*[-+]?0\d" if dtype.is_integer() else r"^\s*[-+]?(0\d|\d{16,}\s*$)"
        for name, dtype in schema.items()
        if dtype.is_numeric()
    }
    codes = [name for name, dtype in schema.items() if dtype == pl.Int128]
    if not patterns:
        return codes
    found = text.select(
        pl.col(name).str.contains(pattern).any() for name, pattern in patterns.items()
    ).collect(engine="streaming").row(0, named=True)
    return [name for name in schema if name in codes or found.get(name)]


@register_reader
class ParquetReader(DatasetReader):
    extensions = (".parquet", ".pq")
    label = "Apache Parquet"

    def read(self, path: Path, **options: object) -> Dataset:
        return Dataset.from_frame(pl.scan_parquet(path), name=_name_of(path), source_path=path)


@register_reader
class FeatherReader(DatasetReader):
    extensions = (".feather", ".arrow", ".ipc")
    label = "Feather / Arrow IPC"

    def read(self, path: Path, **options: object) -> Dataset:
        # scan_ipc keeps it lazy; falls back gracefully for older files via memory-map.
        return Dataset.from_frame(pl.scan_ipc(path), name=_name_of(path), source_path=path)


@register_reader
class JsonReader(DatasetReader):
    """Both record-oriented ``.json`` (eager) and line-delimited ``.jsonl`` (lazy)."""

    extensions = (".json", ".jsonl", ".ndjson")
    label = "JSON / JSON Lines"

    def read(self, path: Path, **options: object) -> Dataset:
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            lazy = pl.scan_ndjson(path)
            return Dataset.from_frame(lazy, name=_name_of(path), source_path=path)
        frame = pl.read_json(path)
        return Dataset.from_frame(frame, name=_name_of(path), source_path=path)


# --------------------------------------------------------------------------------------------
# Writers
# --------------------------------------------------------------------------------------------


@register_writer
class DelimitedWriter(DatasetWriter):
    extensions = (".csv", ".tsv", ".txt")
    label = "Delimited text"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        sep = options.get("separator")
        if sep is None:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
        # sink_csv streams the write for large frames without full materialisation.
        dataset.frame.sink_csv(path, separator=str(sep))


@register_writer
class ParquetWriter(DatasetWriter):
    extensions = (".parquet", ".pq")
    label = "Apache Parquet"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        dataset.frame.sink_parquet(path)


@register_writer
class FeatherWriter(DatasetWriter):
    extensions = (".feather", ".arrow", ".ipc")
    label = "Feather / Arrow IPC"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        dataset.frame.sink_ipc(path)


@register_writer
class JsonWriter(DatasetWriter):
    extensions = (".json", ".jsonl", ".ndjson")
    label = "JSON / JSON Lines"

    def write(self, dataset: Dataset, path: Path, **options: object) -> None:
        frame = dataset.collect()
        if path.suffix.lower() in (".jsonl", ".ndjson"):
            frame.write_ndjson(path)
        else:
            frame.write_json(path)
