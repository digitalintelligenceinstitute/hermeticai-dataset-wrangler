"""Readers/writers for the "native" columnar & text formats handled directly by Polars.

Covers: CSV, TSV, Parquet, Feather/Arrow IPC, JSON, JSONL. Where the format supports it
(CSV, Parquet, Feather, JSONL) we scan lazily so multi-GB files never fully materialise on load.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.io.base import DatasetReader, DatasetWriter
from dataset_wrangler.core.io.registry import register_reader, register_writer


def _name_of(path: Path) -> str:
    return path.stem


@register_reader
class DelimitedReader(DatasetReader):
    """CSV / TSV via Polars' streaming ``scan_csv`` (stays lazy)."""

    extensions = (".csv", ".tsv", ".txt")
    label = "Delimited text"

    def read(self, path: Path, **options: object) -> Dataset:
        sep = options.get("separator")
        if sep is None:
            sep = "\t" if path.suffix.lower() == ".tsv" else ","
        lazy = pl.scan_csv(
            path,
            separator=str(sep),
            try_parse_dates=bool(options.get("try_parse_dates", False)),
            # None means "look at every row before deciding on column types".
            infer_schema_length=options.get("infer_schema_length", 10_000),  # type: ignore[arg-type]
            ignore_errors=bool(options.get("ignore_errors", False)),
            encoding=str(options.get("encoding", "utf8-lossy")),
        )
        # Polars leaves a doubled quote inside a quoted header as it is (the values are fine).
        escaped = {c: c.replace('""', '"') for c in lazy.collect_schema().names() if '""' in c}
        if escaped:
            lazy = lazy.rename(escaped)
        return Dataset.from_frame(lazy, name=_name_of(path), source_path=path)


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
