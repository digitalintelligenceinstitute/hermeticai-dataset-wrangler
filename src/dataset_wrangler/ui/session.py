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

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl

from dataset_wrangler.core import progress
from dataset_wrangler.core.config import AppSettings, get_settings
from dataset_wrangler.core.engine import Dataset, DuckSession
from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.history import History, HistoryEntry
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.impute.backends import tabfm_weights
from dataset_wrangler.core.io import read_dataset, write_dataset
from dataset_wrangler.core.llm import Assistant, LLMClient
from dataset_wrangler.core.profiling import DatasetProfile, profile_dataset
from dataset_wrangler.core.project import (
    Project,
    fingerprint,
    read_project,
    reference,
    write_project,
)
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.change import ChangeSummary, summarise_change
from dataset_wrangler.core.validation import Expectation

# A step's result is kept in memory when it is at most this big, so that later steps, scrolling and
# undo do not recompute it from the file. Bigger results stay lazy.
_IN_MEMORY_STEP_BYTES = 256 * 1024**2
_IN_MEMORY_TOTAL_BYTES = 1024 * 1024**2


@dataclass(frozen=True)
class Prepared:
    """A step that has been carried out but is not part of the history yet."""

    command: Command
    base: Dataset
    result: Dataset
    profile: DatasetProfile
    change: ChangeSummary

    def entry(self) -> HistoryEntry:
        return HistoryEntry(self.command, self.result, self.profile, self.change)


@dataclass(frozen=True)
class Loaded:
    """A file that has been read and profiled but is not open yet."""

    dataset: Dataset
    profile: DatasetProfile
    # The rest is only there for a project.
    project: Project | None = None
    project_path: Path | None = None
    steps: list[Prepared] = field(default_factory=list)
    #: True if the data is no longer what it was when the project was saved …
    source_changed: bool = False
    #: … or is in another place.
    source_moved: bool = False
    #: Why the steps after the last one in ``steps`` could not be carried out.
    problem: str = ""


class StepFailed(RuntimeError):
    """One of several steps does not fit the data; ``cause`` is the original error."""

    def __init__(self, message: str, cause: Exception) -> None:
        super().__init__(message)
        self.cause = cause


class Session:
    """Owns everything about the currently open dataset."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.history: History | None = None
        self._saved_steps: list[Command] = []  # the steps contained in the last save
        self.project_path: Path | None = None  # where the work is saved, once it has been
        #: Validation rules and descriptions of variables that belong to this work.
        self.rules: list[Expectation] | None = None
        self.descriptions: dict[str, dict[str, str]] = {}
        self._saved_notes = self._notes()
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
        project = loaded.project or Project(source="")
        self.project_path = loaded.project_path
        self.rules, self.descriptions = project.rules, dict(project.descriptions)
        # The place of the data is written into the file as well.
        self._saved_notes = None if loaded.source_moved else self._notes()
        if loaded.steps:
            self.history.rewrite(0, [step.entry() for step in loaded.steps])
            self.history.go_to(min(project.applied, len(loaded.steps)) - 1)
        if not loaded.problem:  # otherwise saving would drop the steps that did not work
            self.mark_saved()
        return self.history.current

    def open_path(self, path: str | Path, **options: object) -> Dataset:
        """Load a file and reset the session around it."""
        return self.adopt(self.load(path, **options))

    def save_path(self, path: str | Path, **options: object) -> list[str]:
        """Write the current dataset; returns notes about anything the format had to change."""
        if self.dataset is None:
            raise RuntimeError("No dataset is open.")
        return write_dataset(self.dataset, path, **options)

    # -- projects -------------------------------------------------------------------------

    def load_project(self, path: str | Path, source: str | Path | None = None) -> Loaded:
        """Read a project, the data it points to (or ``source``), and carry out its steps.

        If a step no longer fits the data, the steps before it are carried out and ``problem`` says
        why the others were not.
        """
        path = Path(path)
        project = read_project(path)
        data = Path(source) if source is not None else project.locate(path)
        loaded = self.load(data, **project.read_options)
        steps: list[Prepared] = []
        problem = ""
        in_use = loaded.profile.overview.memory_bytes
        try:
            for step in self._carry_out(project.steps, loaded.dataset, loaded.profile, in_use):
                steps.append(step)
        except StepFailed as exc:
            problem = str(exc)
        return replace(
            loaded, project=project, project_path=path, steps=steps, problem=problem,
            source_changed=bool(project.fingerprint) and fingerprint(data) != project.fingerprint,
            source_moved=data != project.locate(path),
        )

    def save_project(self, path: str | Path) -> None:
        """Save the steps, rules and descriptions together with where the data is."""
        if self.history is None or self.history.initial.source_path is None:
            raise RuntimeError(tr("assistant.no_dataset"))
        path, source = Path(path), self.history.initial.source_path
        write_project(path, Project(
            source=reference(source, path),
            read_options=dict(self.history.initial.read_options),
            fingerprint=fingerprint(source) if source.exists() else {},
            steps=[entry.command for entry in self.history.entries()],
            applied=self.history.cursor + 1,
            rules=self.rules,
            descriptions=self.descriptions,
        ))
        self.project_path = path
        self.mark_saved()
        self._saved_notes = self._notes()

    def _notes(self) -> tuple[object, object]:
        rules = None if self.rules is None else [rule.to_dict() for rule in self.rules]
        return rules, {name: dict(info) for name, info in self.descriptions.items()}

    # -- unsaved work ---------------------------------------------------------------------

    def mark_saved(self) -> None:
        self._saved_steps = self.history.applied_commands() if self.history else []

    def has_unsaved_steps(self) -> bool:
        """True when steps were applied (or undone) since the last save.

        In a project the rules and descriptions count as well; without one there is no place they
        could be saved in.
        """
        if self.project_path is not None and self._notes() != self._saved_notes:
            return True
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
        try:
            return list(self._carry_out(
                commands, self.history.current, self.history.profile, self._memory_in_use()))
        except StepFailed as exc:
            if len(commands) == 1:
                raise exc.cause from exc
            raise RuntimeError(f"{exc} {tr('error.nothing_applied')}") from exc

    def prepare_revision(self, index: int, command: Command | None) -> list[Prepared]:
        """Carry out the steps in force again from step ``index`` (from 0) on.

        ``command`` takes the place of that step; None leaves it out. All or nothing.
        """
        if self.history is None:
            raise RuntimeError("No dataset is open.")
        entries = self.history.entries()[: self.history.cursor + 1]
        before = entries[index - 1] if index else HistoryEntry(
            entries[0].command, self.history.initial, self.history.initial_profile)
        later = [entry.command for entry in entries[index + 1:]]
        commands = later if command is None else [command, *later]
        # Later steps are called by the numbers that are still on the screen.
        first = index + 1 if command is not None else index + 2
        try:
            return list(self._carry_out(
                commands, before.result, before.profile, self._memory_in_use(), first))
        except StepFailed as exc:
            raise RuntimeError(f"{exc} {tr('error.nothing_changed')}") from exc

    def commit_revision(self, index: int, steps: list[Prepared]) -> Dataset:
        """Put revised steps into the history in place of step ``index`` and the later ones."""
        assert self.history is not None
        return self.history.rewrite(index, [step.entry() for step in steps])

    def _carry_out(
        self, commands: Sequence[Command], base: Dataset, profile: DatasetProfile | None,
        in_use: int, first: int = 1,
    ) -> Iterator[Prepared]:
        """Carry out each command on the result of the one before; ``first`` is its number."""
        rows = profile.overview.n_rows if profile else base.row_count()
        for number, command in enumerate(commands):
            try:
                with progress.part(number, len(commands)):
                    progress.checkpoint(note="")
                    result, profile = self._evaluate(command.apply(base), in_use)
                    progress.checkpoint()
                change = summarise_change(command, base, result, rows, profile.overview.n_rows)
            except progress.Cancelled:
                raise
            except Exception as exc:
                raise StepFailed(tr("error.step_failed", n=first + number,
                                    step=command.describe(), error=explain(exc)), exc) from exc
            yield Prepared(command, base, result, profile, change)
            base, rows = result, profile.overview.n_rows
            if profile.overview.memory_bytes <= _IN_MEMORY_STEP_BYTES:
                in_use += profile.overview.memory_bytes

    def commit(self, prepared: Prepared) -> Dataset:
        """Record a prepared step in the history (undoable)."""
        if self.history is None or self.history.current is not prepared.base:
            raise RuntimeError("The dataset has changed since this step was prepared.")
        return self.history.record(
            prepared.command, prepared.result, prepared.profile, prepared.change)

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
