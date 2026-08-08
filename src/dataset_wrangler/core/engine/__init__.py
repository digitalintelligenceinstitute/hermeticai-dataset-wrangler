"""The data engine: a thin, lazy abstraction over Polars and DuckDB.

Design goals:
  * **Lazy by default** — datasets are held as :class:`polars.LazyFrame` so multi-GB files are
    never fully materialised unless the user explicitly asks for a preview or a collect.
  * **DuckDB for SQL** — natural-language / SQL-like filtering is executed by DuckDB directly
    against Arrow, streaming, without a pandas round-trip.
  * **Immutable transformations** — a :class:`Dataset` is never mutated in place; every
    transformation returns a *new* Dataset. This is what makes undo/redo trivial.
"""

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.engine.duck import DuckSession

__all__ = ["Dataset", "DuckSession"]
