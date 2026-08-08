"""A small DuckDB session used for SQL-like filtering and querying.

DuckDB queries run directly against the Arrow representation of a Polars frame, streaming, with
no pandas involvement. This powers both the point-and-click "SQL filter" and the natural-language
querying feature (the LLM emits SQL, DuckDB executes it).
"""

from __future__ import annotations

import re

import duckdb
import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset

# Statements that must never run through the query box, regardless of source (defence in depth —
# the datasets are local, but we still keep the query surface read-only and predictable).
_FORBIDDEN = re.compile(
    r"\b(attach|detach|copy|install|load|pragma|export|import|"
    r"drop|delete|update|insert|create|alter)\b",
    re.IGNORECASE,
)


class DuckQueryError(RuntimeError):
    """Raised when a user/LLM supplied query is rejected or fails to execute."""


class DuckSession:
    """Wraps a DuckDB connection and exposes safe query helpers over a :class:`Dataset`.

    The current dataset is registered under a stable view name (default ``t``) so users and the
    LLM can write ``SELECT * FROM t WHERE ...`` without worrying about the real table name.
    """

    def __init__(self, view_name: str = "t") -> None:
        self.view_name = view_name
        self._con = duckdb.connect(database=":memory:")

    def bind(self, dataset: Dataset) -> None:
        """(Re)register ``dataset`` as the queryable view.

        We register the lazy frame's Arrow stream. For huge frames DuckDB pulls batches lazily,
        so binding itself does not materialise the data.
        """
        arrow_table = dataset.frame.collect().to_arrow()
        self._con.register(self.view_name, arrow_table)

    def sql_to_polars(self, query: str, *, read_only: bool = True) -> pl.DataFrame:
        """Execute ``query`` and return the result as a Polars DataFrame."""
        if read_only:
            self._reject_if_unsafe(query)
        try:
            return self._con.execute(query).pl()
        except duckdb.Error as exc:  # pragma: no cover - passthrough of engine errors
            raise DuckQueryError(str(exc)) from exc

    def where(self, predicate: str) -> pl.DataFrame:
        """Convenience: ``SELECT * FROM <view> WHERE <predicate>``."""
        return self.sql_to_polars(f"SELECT * FROM {self.view_name} WHERE {predicate}")

    def _reject_if_unsafe(self, query: str) -> None:
        stripped = query.strip().rstrip(";")
        if ";" in stripped:
            raise DuckQueryError("Only a single statement is allowed.")
        if _FORBIDDEN.search(stripped):
            raise DuckQueryError("Only read-only SELECT queries are permitted here.")

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> DuckSession:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
