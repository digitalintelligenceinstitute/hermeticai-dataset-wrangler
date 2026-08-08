"""The format registry: maps file extensions to readers and writers.

Readers/writers register themselves here at import time. High-level code calls
:func:`read_dataset` / :func:`write_dataset` and never needs to know which concrete class handles
a given extension.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.io.base import (
    DatasetReader,
    DatasetWriter,
    UnsupportedFormatError,
    normalise_ext,
)

_READERS: dict[str, DatasetReader] = {}
_WRITERS: dict[str, DatasetWriter] = {}

_R = TypeVar("_R", bound=type[DatasetReader])
_W = TypeVar("_W", bound=type[DatasetWriter])


def register_reader(reader_cls: _R) -> _R:
    """Class decorator: instantiate ``reader_cls`` and register it for its extensions."""
    instance = reader_cls()
    for ext in instance.extensions:
        _READERS[ext.lower()] = instance
    return reader_cls


def register_writer(writer_cls: _W) -> _W:
    """Class decorator: instantiate ``writer_cls`` and register it for its extensions."""
    instance = writer_cls()
    for ext in instance.extensions:
        _WRITERS[ext.lower()] = instance
    return writer_cls


def reader_for(path: Path | str) -> DatasetReader:
    ext = normalise_ext(path)
    reader = _READERS.get(ext)
    if reader is None:
        raise UnsupportedFormatError(ext)
    return reader


def writer_for(path: Path | str) -> DatasetWriter:
    ext = normalise_ext(path)
    writer = _WRITERS.get(ext)
    if writer is None:
        raise UnsupportedFormatError(ext)
    return writer


def read_dataset(path: Path | str, **options: object) -> Dataset:
    """Read ``path`` using the registered reader for its extension."""
    path = Path(path)
    return reader_for(path).read(path, **options)


def write_dataset(dataset: Dataset, path: Path | str, **options: object) -> None:
    """Write ``dataset`` to ``path`` using the registered writer for its extension."""
    path = Path(path)
    writer_for(path).write(dataset, path, **options)


def supported_read_extensions() -> list[str]:
    return sorted(_READERS)


def supported_write_extensions() -> list[str]:
    return sorted(_WRITERS)


def read_filter_string() -> str:
    """Build a Qt file-dialog filter string covering every registered read format."""
    groups: dict[str, list[str]] = {}
    for ext, reader in _READERS.items():
        groups.setdefault(reader.label or ext, []).append(f"*{ext}")
    all_globs = " ".join(sorted(f"*{e}" for e in _READERS))
    parts = [f"All supported ({all_globs})"]
    parts += [f"{label} ({' '.join(sorted(globs))})" for label, globs in sorted(groups.items())]
    parts.append("All files (*.*)")
    return ";;".join(parts)
