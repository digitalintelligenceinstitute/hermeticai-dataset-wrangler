"""Application session state — the single bridge between the GUI and the core.

Holds the loaded dataset (via its :class:`History`), the latest :class:`DatasetProfile`, a bound
:class:`DuckSession` for queries, and the :class:`Assistant`. The UI never imports core internals
directly for state; it goes through here. Kept Qt-free so it can be driven from tests too.
"""

from __future__ import annotations

from pathlib import Path

from dataset_wrangler.core.config import AppSettings, get_settings
from dataset_wrangler.core.engine import Dataset, DuckSession
from dataset_wrangler.core.history import History
from dataset_wrangler.core.io import read_dataset, write_dataset
from dataset_wrangler.core.llm import Assistant, LLMClient
from dataset_wrangler.core.profiling import DatasetProfile, profile_dataset
from dataset_wrangler.core.transform.base import Command


class Session:
    """Owns everything about the currently open dataset."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.history: History | None = None
        self.profile: DatasetProfile | None = None
        self._duck = DuckSession()
        self._llm_client = LLMClient(self.settings.llm)
        self.assistant = Assistant(self._llm_client, language=self.settings.ui.language)

    # -- dataset lifecycle ----------------------------------------------------------------

    @property
    def dataset(self) -> Dataset | None:
        return self.history.current if self.history else None

    def open_path(self, path: str | Path, **options: object) -> Dataset:
        """Load a file and reset the session around it."""
        dataset = read_dataset(path, **options)
        self.history = History(dataset)
        self.profile = None  # recomputed lazily / by the caller's worker
        return dataset

    def save_path(self, path: str | Path, **options: object) -> None:
        if self.dataset is None:
            raise RuntimeError("No dataset is open.")
        write_dataset(self.dataset, path, **options)

    # -- profiling ------------------------------------------------------------------------

    def recompute_profile(self) -> DatasetProfile:
        if self.dataset is None:
            raise RuntimeError("No dataset is open.")
        self.profile = profile_dataset(
            self.dataset, sample_rows=self.settings.profile_sample_rows
        )
        return self.profile

    # -- transformations (the only path that mutates data) --------------------------------

    def apply_command(self, command: Command) -> Dataset:
        """Apply a command through the history (undoable) and refresh the query binding."""
        if self.history is None:
            raise RuntimeError("No dataset is open.")
        result = self.history.apply(command)
        self.profile = None  # invalidate; UI re-profiles on demand
        return result

    def undo(self) -> Dataset | None:
        if self.history and self.history.can_undo():
            self.history.undo()
            self.profile = None
        return self.dataset

    def redo(self) -> Dataset | None:
        if self.history and self.history.can_redo():
            self.history.redo()
            self.profile = None
        return self.dataset

    def can_undo(self) -> bool:
        return bool(self.history and self.history.can_undo())

    def can_redo(self) -> bool:
        return bool(self.history and self.history.can_redo())

    # -- querying -------------------------------------------------------------------------

    def bind_query_engine(self) -> DuckSession:
        """Rebind DuckDB to the current dataset (call before running SQL filters)."""
        if self.dataset is None:
            raise RuntimeError("No dataset is open.")
        self._duck.bind(self.dataset)
        return self._duck

    # -- llm ------------------------------------------------------------------------------

    @property
    def llm(self) -> LLMClient:
        return self._llm_client

    def llm_available(self) -> bool:
        return self.settings.llm.enabled and self._llm_client.is_available()
