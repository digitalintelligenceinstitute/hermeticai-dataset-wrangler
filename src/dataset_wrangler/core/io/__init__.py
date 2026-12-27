"""File IO layer.

Importing this package registers every built-in reader/writer as a side effect, so downstream
code only needs :func:`read_dataset` / :func:`write_dataset`.
"""

from dataset_wrangler.core.io import excel, statistical, tabular  # noqa: F401  (register formats)
from dataset_wrangler.core.io.base import (
    DatasetReader,
    DatasetWriter,
    UnsupportedFormatError,
)
from dataset_wrangler.core.io.registry import (
    read_dataset,
    read_filter_string,
    register_reader,
    register_writer,
    supported_read_extensions,
    supported_write_extensions,
    with_known_extension,
    write_dataset,
    write_filter_for,
    write_filters,
)

__all__ = [
    "DatasetReader",
    "DatasetWriter",
    "UnsupportedFormatError",
    "read_dataset",
    "read_filter_string",
    "register_reader",
    "register_writer",
    "supported_read_extensions",
    "supported_write_extensions",
    "with_known_extension",
    "write_dataset",
    "write_filter_for",
    "write_filters",
]
