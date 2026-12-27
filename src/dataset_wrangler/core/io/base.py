"""Abstract reader/writer interfaces and shared types for the IO layer.

Adding a new file format means writing one small class that subclasses :class:`DatasetReader`
and/or :class:`DatasetWriter` and registering it (see :mod:`dataset_wrangler.core.io.registry`).
Nothing else in the codebase needs to change — this is the app's primary extension point for
formats.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from dataset_wrangler.core.engine.dataset import Dataset


class IOError_(RuntimeError):
    """Base class for reader/writer failures (named to avoid shadowing builtin ``IOError``)."""


class UnsupportedFormatError(IOError_):
    """Raised when no reader/writer is registered for a file extension."""


class DatasetReader(ABC):
    """Reads a file into a :class:`Dataset`."""

    #: File extensions handled by this reader, lower-case, incl. leading dot (e.g. ``".csv"``).
    extensions: tuple[str, ...] = ()
    #: Short human label, e.g. ``"CSV (comma-separated)"``.
    label: str = ""

    @abstractmethod
    def read(self, path: Path, **options: object) -> Dataset:
        """Read ``path`` and return a Dataset. May keep the frame lazy where the format allows."""
        raise NotImplementedError


class DatasetWriter(ABC):
    """Writes a :class:`Dataset` to a file."""

    extensions: tuple[str, ...] = ()
    label: str = ""

    @abstractmethod
    def write(self, dataset: Dataset, path: Path, **options: object) -> list[str] | None:
        """Materialise ``dataset`` and write it to ``path``.

        May return notes for the user about anything the format could not store as it was.
        """
        raise NotImplementedError


def normalise_ext(path: Path | str) -> str:
    """Return the lower-cased suffix of a path, including the leading dot."""
    return Path(path).suffix.lower()
