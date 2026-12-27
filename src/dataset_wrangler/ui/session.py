"""Application session state — the single bridge between the GUI and the core.

Holds the loaded dataset (via its :class:`History`), a bound :class:`DuckSession` for queries, and
the :class:`Assistant`. The UI never imports core internals directly for state; it goes through
here. Kept Qt-free so it can be driven from tests too.

Opening a file and applying a step both happen in two halves. The first half (:meth:`Session.load`,
:meth:`Session.prepare`) does all the work, may run on a worker thread and changes nothing. The
second half (:meth:`Session.adopt`, :meth:`Session.commit`) makes the result current. A file that
cannot be read or a step that does not fit the data therefore leaves the open work untouched.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from dataset_wrangler.core import progress
from dataset_wrangler.core.config import AppSettings, get_settings
from dataset_wrangler.core.engine import Dataset, DuckSession
from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.history import History
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.impute.backends import tabfm_weights
from dataset_wrangler.core.io import read_dataset, write_dataset
from dataset_wrangler.core.llm import Assistant, LLMClient
from dataset_wrangler.core.profiling import DatasetProfile, profile_dataset
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.change import ChangeSummary, summarise_change

# A step's result is kept in memory when it is at most this big, so that later steps, scrolling and
# undo do not recompute it from the file. Bigger results stay lazy.
_IN_MEMORY_STEP_BYTES = 256 * 1024**2
_IN_MEMORY_TOTAL_BYTES = 1024 * 1024**2


@dataclass(frozen=True)
class Loaded:
    """A file that has been read and profiled but is not open yet."""

    dataset: Dataset
    profile: DatasetProfile


@dataclass(frozen=True)
class Prepared:
    """A step that has been carried out but is not part of the history yet."""

    command: Command
    base: Dataset
    result: Dataset
    profile: DatasetProfile
    change: ChangeSummary


class Session:
    """Owns everything about the currently open dataset."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.history: History | None = None
        self._saved_steps: list[Command] = []  # the steps contained in the last save
        self._duck = DuckSession()
        self._connect_model()
        self.assistant = Assistant(self._llm_client, language=self.settings.ui.language)

    # -- dataset lifecycle ----------------------------------------------------------------

    @property
    def dataset(self) -> Dataset | None:
        return self.history.current if self.history else None

    @property
    def profile(self) -> DatasetProfile | None:
        """The profile of the current dataset, or None while it has not been computed."""
        return self.history.profile if self.history else None

    def load(self, path: str | Path, **options: object) -> Loaded:
        """Read and profile a file without touching what is currently open."""
        dataset = read_dataset(path, **options)
        try:
            return Loaded(*self._evaluate(dataset, in_use=0))
        except pl.exceptions.ComputeError:
            if "infer_schema_length" in options:
                raise
            # A column that looks numeric for thousands of rows and then holds text: look at the
            # whole file before deciding on types.
            dataset = read_dataset(path, infer_schema_length=None, **options)
            return Loaded(*self._evaluate(dataset, in_use=0))

    def adopt(self, loaded: Loaded) -> Dataset:
        """Make a loaded file the open dataset, starting a new history."""
        self.history = History(loaded.dataset, loaded.profile)
        self._saved_steps = []
        return loaded.dataset

    def open_path(self, path: str | Path, **options: object) -> Dataset:
        """Load a file and reset the session around it."""
        return self.adopt(self.load(path, **options))

    def save_path(self, path: str | Path, **options: object) -> list[str]:
        """Write the current dataset; returns notes about anything the format had to change."""
        if self.dataset is None:
            raise RuntimeError("No dataset is open.")
        return write_dataset(self.dataset, path, **options)

    # -- unsaved work ---------------------------------------------------------------------

    def mark_saved(self) -> None:
        self._saved_steps = self.history.applied_commands() if self.history else []

    def has_unsaved_steps(self) -> bool:
        """True when steps were applied (or undone) since the last save."""
        steps = self.history.applied_commands() if self.history else []
        return len(steps) != len(self._saved_steps) or any(
            a is not b for a, b in zip(steps, self._saved_steps)
        )

    # -- profiling ------------------------------------------------------------------------

    def recompute_profile(self) -> DatasetProfile:
        if self.history is None:
            raise RuntimeError("No dataset is open.")
        self.history.profile = self._profile(self.history.current)
        return self.history.profile

    def _profile(self, dataset: Dataset) -> DatasetProfile:
        return profile_dataset(dataset, sample_rows=self.settings.profile_sample_rows)

    def _evaluate(self, dataset: Dataset, in_use: int) -> tuple[Dataset, DatasetProfile]:
        """Carry out the pending work of ``dataset`` and profile the outcome.

        ``in_use`` is the memory already taken by earlier steps.
        """
        size = dataset.estimated_memory_bytes()
        if size <= _IN_MEMORY_STEP_BYTES and in_use + size <= _IN_MEMORY_TOTAL_BYTES:
            dataset = dataset.with_frame(dataset.collect())
        return dataset, self._profile(dataset)

    def _memory_in_use(self) -> int:
        """Upper bound of the memory held by the history (steps share unchanged columns)."""
        assert self.history is not None
        profiles = [self.history.initial_profile, *(e.profile for e in self.history.entries())]
        sizes = [p.overview.memory_bytes for p in profiles if p is not None]
        return sum(size for size in sizes if size <= _IN_MEMORY_STEP_BYTES)

    # -- transformations (the only path that mutates data) --------------------------------

    def prepare(self, command: Command) -> Prepared:
        """Carry out a command on the current dataset without recording it.

        Raises when the command does not fit the data. Safe to call from a worker thread.
        """
        return self.prepare_all([command])[0]

    def prepare_all(self, commands: Sequence[Command]) -> list[Prepared]:
        """Carry out several commands, each on the result of the one before. All or nothing."""
        if self.history is None:
            raise RuntimeError("No dataset is open.")
        base, in_use = self.history.current, self._memory_in_use()
        rows = self.history.profile.overview.n_rows if self.history.profile else base.row_count()
        steps: list[Prepared] = []
        for number, command in enumerate(commands, start=1):
            try:
                with progress.part(number - 1, len(commands)):
                    progress.checkpoint(note="")
                    result, profile = self._evaluate(command.apply(base), in_use)
                    progress.checkpoint()
                change = summarise_change(command, base, result, rows, profile.overview.n_rows)
            except progress.Cancelled:
                raise
            except Exception as exc:
                if len(commands) == 1:
                    raise
                raise RuntimeError(tr(
                    "error.step_failed", n=number, step=command.describe(), error=explain(exc)
                )) from exc
            steps.append(Prepared(command, base, result, profile, change))
            base, rows = result, profile.overview.n_rows
            if profile.overview.memory_bytes <= _IN_MEMORY_STEP_BYTES:
                in_use += profile.overview.memory_bytes
        return steps

    def commit(self, prepared: Prepared) -> Dataset:
        """Record a prepared step in the history (undoable)."""
        if self.history is None or self.history.current is not prepared.base:
            raise RuntimeError("The dataset has changed since this step was prepared.")
        return self.history.record(prepared.command, prepared.result, prepared.profile)

    def apply_command(self, command: Command) -> Dataset:
        """Prepare and commit in one go."""
        return self.commit(self.prepare(command))

    def undo(self) -> Dataset | None:
        if self.history:
            self.history.undo()
        return self.dataset

    def redo(self) -> Dataset | None:
        if self.history:
            self.history.redo()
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

    def _connect_model(self) -> None:
        self._llm_settings = self.settings.llm.model_copy()
        self._llm_client = LLMClient(self._llm_settings)

    def reload_assistant(self) -> None:
        """Pick up changed AI or language settings."""
        if self._llm_settings != self.settings.llm:  # otherwise a loaded model stays loaded
            self._llm_client.close()
            self._connect_model()
        self.assistant = Assistant(self._llm_client, language=self.settings.ui.language)

    @property
    def llm(self) -> LLMClient:
        return self._llm_client

    def llm_available(self) -> bool:
        return self.settings.llm.enabled and self._llm_client.is_available()

    def loaded_models(self) -> list[str]:
        """The names of the models that take up gigabytes of memory right now."""
        names = [self._llm_client.loaded_model]
        if tabfm_weights.loaded:
            names.append("TabFM")
        return [name for name in names if name]

    def free_memory(self) -> None:
        """Let go of the loaded models. Each is loaded again when it is needed."""
        self._llm_client.unload()
        tabfm_weights.release()

    def close(self) -> None:
        """Free what a closed window no longer needs: the memory of a model run by the program."""
        self._llm_client.close()
