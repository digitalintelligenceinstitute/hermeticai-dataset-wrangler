"""The :class:`History` — an undo/redo stack of applied :class:`Command` objects.

Because :class:`Dataset` is immutable and lazy, the history simply keeps the Dataset produced
after each command. Undo moves a pointer back to the previous Dataset; redo moves it forward.
Applying a new command after an undo truncates the "future" (standard editor semantics).

The list of applied commands *is* the reproducible pipeline: it can be exported to a runnable
script (via :mod:`dataset_wrangler.core.codegen`) or a YAML file, and re-applied to a fresh data
version with :meth:`replay`.
"""

from __future__ import annotations

from dataclasses import dataclass

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.profiling.models import DatasetProfile
from dataset_wrangler.core.transform.base import Command, command_from_dict
from dataset_wrangler.core.transform.change import ChangeSummary


@dataclass
class HistoryEntry:
    """A single applied step: the command, the Dataset it produced, and that Dataset's profile."""

    command: Command
    result: Dataset
    #: Kept with the step so that moving through the history never has to compute it again.
    profile: DatasetProfile | None = None
    #: What the step did to the data, as shown before it was applied.
    change: ChangeSummary | None = None

    @property
    def description(self) -> str:
        return self.command.describe()


class History:
    """Linear undo/redo history over an initial dataset."""

    def __init__(self, initial: Dataset, profile: DatasetProfile | None = None) -> None:
        self._initial = initial
        self._initial_profile = profile
        self._entries: list[HistoryEntry] = []
        # Points at the last *applied* entry; -1 means "at the initial dataset".
        self._cursor = -1
        # After earlier steps were changed or removed: the steps as they were before that (or, once
        # that has been undone, as they were after it).
        self._other: tuple[list[HistoryEntry], int] | None = None
        self._rewritten = False

    # -- state ----------------------------------------------------------------------------

    @property
    def current(self) -> Dataset:
        """The dataset as of the current cursor position."""
        if self._cursor < 0:
            return self._initial
        return self._entries[self._cursor].result

    @property
    def initial(self) -> Dataset:
        return self._initial

    @property
    def initial_profile(self) -> DatasetProfile | None:
        return self._initial_profile

    @property
    def profile(self) -> DatasetProfile | None:
        """The profile of :attr:`current`, if it has been computed."""
        return self._initial_profile if self._cursor < 0 else self._entries[self._cursor].profile

    @profile.setter
    def profile(self, profile: DatasetProfile | None) -> None:
        if self._cursor < 0:
            self._initial_profile = profile
        else:
            self._entries[self._cursor].profile = profile

    def can_undo(self) -> bool:
        return self._cursor >= 0 or (self._other is not None and self._rewritten)

    def can_redo(self) -> bool:
        return self._cursor < len(self._entries) - 1 or (
            self._other is not None and not self._rewritten)

    def applied_commands(self) -> list[Command]:
        """Commands from the start up to (and including) the cursor — i.e. the live pipeline."""
        return [e.command for e in self._entries[: self._cursor + 1]]

    def entries(self) -> list[HistoryEntry]:
        """All entries (including any 'redoable future') for display purposes."""
        return list(self._entries)

    @property
    def cursor(self) -> int:
        return self._cursor

    # -- mutation -------------------------------------------------------------------------

    def apply(self, command: Command) -> Dataset:
        """Apply ``command`` to the current dataset, truncating any redoable future.

        Raises, and leaves the history as it was, when the command does not fit the data.
        """
        new_dataset = command.apply(self.current)
        # Frames are lazy, so a misspelt column would otherwise only surface later, after the
        # broken step had become part of the history and of everything built on top of it.
        new_dataset.frame.collect_schema()
        return self.record(command, new_dataset)

    def record(
        self, command: Command, result: Dataset, profile: DatasetProfile | None = None,
        change: ChangeSummary | None = None,
    ) -> Dataset:
        """Append a step that has already been carried out on :attr:`current`."""
        # Discard the future if we had undone steps.
        self._other = None
        del self._entries[self._cursor + 1 :]
        self._entries.append(HistoryEntry(command, result, profile, change))
        self._cursor = len(self._entries) - 1
        return result

    def undo(self) -> Dataset:
        if self._other is not None and self._rewritten:
            self._exchange()
        elif self.can_undo():
            self._other = None
            self._cursor -= 1
        return self.current

    def redo(self) -> Dataset:
        if self._other is not None and not self._rewritten:
            self._exchange()
        elif self.can_redo():
            self._other = None
            self._cursor += 1
        return self.current

    def go_to(self, cursor: int) -> Dataset:
        """Undo or redo until step ``cursor`` is the last one in force (-1: the file as opened)."""
        self._other = None
        self._cursor = min(len(self._entries) - 1, max(-1, cursor))
        return self.current

    def rewrite(self, start: int, entries: list[HistoryEntry]) -> Dataset:
        """Put ``entries`` in the place of step ``start`` and all that followed. Can be undone."""
        self._other, self._rewritten = (self._entries, self._cursor), True
        self._entries = [*self._entries[:start], *entries]
        self._cursor = len(self._entries) - 1
        return self.current

    def _exchange(self) -> None:
        assert self._other is not None
        now = (self._entries, self._cursor)
        (self._entries, self._cursor), self._other = self._other, now
        self._rewritten = not self._rewritten

    def reset(self, initial: Dataset | None = None) -> None:
        """Clear all history; optionally rebase on a new initial dataset."""
        if initial is not None:
            self._initial = initial
            self._initial_profile = None
        self._entries = []
        self._cursor = -1
        self._other = None

    # -- pipeline (de)serialisation -------------------------------------------------------

    def to_pipeline(self) -> list[dict]:
        """Serialise the live pipeline (up to the cursor) to a list of plain dicts."""
        return [cmd.to_dict() for cmd in self.applied_commands()]

    @staticmethod
    def load_commands(pipeline: list[dict]) -> list[Command]:
        """Rebuild Command objects from a serialised pipeline."""
        return [command_from_dict(step) for step in pipeline]

    def replay(self, pipeline: list[dict]) -> Dataset:
        """Apply a serialised pipeline on top of the current dataset, recording each step."""
        result = self.current
        for command in self.load_commands(pipeline):
            result = self.apply(command)
        return result
