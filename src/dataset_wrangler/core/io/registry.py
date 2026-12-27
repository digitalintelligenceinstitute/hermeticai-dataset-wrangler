"""The format registry: maps file extensions to readers and writers.

Readers/writers register themselves here at import time. High-level code calls
:func:`read_dataset` / :func:`write_dataset` and never needs to know which concrete class handles
a given extension.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.i18n import tr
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


def write_dataset(dataset: Dataset, path: Path | str, **options: object) -> list[str]:
    """Write ``dataset`` to ``path`` using the registered writer for its extension.

    The data is written next to the target first and moved into place when complete, so a failed
    save never damages the file that was there. Returns notes about anything the format changed.
    """
    path = Path(path)
    writer = writer_for(path)
    draft = path.with_name(f".saving-{uuid4().hex}{path.suffix}")
    try:
        notes = writer.write(dataset, draft, **options)
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)
    return notes or []


def supported_read_extensions() -> list[str]:
    return sorted(_READERS)


def supported_write_extensions() -> list[str]:
    return sorted(_WRITERS)


def read_filter_string(*more: str) -> str:
    """Build a Qt file-dialog filter string covering every registered read format.

    ``more`` are extensions of other files that can be opened.
    """
    all_globs = " ".join(f"*{e}" for e in [*more, *sorted(_READERS)])
    parts = [f"{tr('io.all_supported')} ({all_globs})"]
    parts += _filters(_READERS)
    parts.append(f"{tr('io.all_files')} (*.*)")
    return ";;".join(parts)


def write_filters() -> list[str]:
    """Qt file-dialog filters for saving, one per format. Each lists its usual extension first."""
    return _filters(_WRITERS)


def write_filter_for(ext: str) -> str:
    """The entry of :func:`write_filters` that covers ``ext`` (the first one if none does)."""
    filters = write_filters()
    return next((f for f in filters if ext.lower() in _extensions_in(f)), filters[0])


def with_known_extension(path: Path | str, chosen_filter: str) -> Path:
    """Add the extension of the chosen format to a file name typed without one."""
    path = Path(path)
    if normalise_ext(path) in _WRITERS:
        return path
    extensions = _extensions_in(chosen_filter) or [".csv"]
    return path.with_name(path.name + extensions[0])


def _filters(handlers: dict[str, DatasetReader] | dict[str, DatasetWriter]) -> list[str]:
    groups: dict[str, list[str]] = {}
    for ext, handler in handlers.items():
        groups.setdefault(handler.label or ext, []).append(f"*{ext}")
    return [f"{label} ({' '.join(globs)})" for label, globs in sorted(groups.items())]


def _extensions_in(file_filter: str) -> list[str]:
    return re.findall(r"\*(\.\w+)", file_filter)
