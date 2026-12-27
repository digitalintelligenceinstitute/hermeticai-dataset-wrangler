"""The Command abstraction — the heart of reproducibility in Dataset Wrangler.

Every user- or AI-initiated data change is a :class:`Command`. A Command knows how to:

  * ``apply`` itself to a :class:`Dataset`, returning a new one (never mutating in place);
  * ``describe`` itself in one human sentence for the History panel;
  * emit an equivalent **pandas** and **polars** code snippet (``to_pandas`` / ``to_polars``);
  * serialise itself to a plain dict (``to_dict``) so a whole pipeline can be saved as YAML and
    replayed on a new data version.

Because Datasets are immutable, undo/redo needs no "inverse" logic: the History simply keeps the
Dataset produced after each step and moves a pointer. This makes *every* transformation undoable
and redoable for free — a hard requirement for auditable research workflows.

The AI assistant produces Command objects too; it never touches data directly. The UI previews a
proposed Command and only applies it on explicit user approval.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

from dataset_wrangler.core.engine.dataset import Dataset

# type-name -> Command subclass, used to rebuild Commands from a saved pipeline.
_COMMAND_TYPES: dict[str, type["Command"]] = {}


def register_command(cls: type["Command"]) -> type["Command"]:
    """Class decorator: register a Command subclass under its :attr:`Command.type_name`."""
    _COMMAND_TYPES[cls.type_name] = cls
    return cls


def command_from_dict(data: dict[str, Any]) -> "Command":
    """Reconstruct a Command from its serialised form (used when replaying a pipeline)."""
    type_name = data.get("op")
    cls = _COMMAND_TYPES.get(type_name)
    if cls is None:
        raise ValueError(f"Unknown command type: {type_name!r}")
    return cls.from_params(data.get("params", {}))


def known_command_types() -> list[str]:
    return sorted(_COMMAND_TYPES)


class Command(ABC):
    """Base class for all data transformations.

    Subclasses set :attr:`type_name` and implement :meth:`apply`, :meth:`describe`,
    :meth:`to_pandas`, :meth:`to_polars` and :meth:`params`.
    """

    #: Stable identifier used in serialisation and the registry (e.g. ``"drop_columns"``).
    type_name: ClassVar[str] = ""

    #: True for commands whose :meth:`apply` does substantial eager work (model fitting, embedding).
    #: The UI runs these off the main thread so the window stays responsive on large data.
    heavy: ClassVar[bool] = False

    #: True for commands that build a new table (pivot, group by): its rows are not the old rows.
    rebuilds: ClassVar[bool] = False

    #: True for commands that keep every row but put them in another order.
    reorders: ClassVar[bool] = False

    # -- core behaviour -------------------------------------------------------------------

    @abstractmethod
    def apply(self, dataset: Dataset) -> Dataset:
        """Return a new Dataset with this transformation applied."""

    @abstractmethod
    def describe(self) -> str:
        """One-line, human-readable summary for the History panel."""

    def download_bytes(self, dataset: Dataset) -> int:
        """How much this command would first have to fetch from the internet (nearly always 0)."""
        return 0

    # -- code generation ------------------------------------------------------------------

    @abstractmethod
    def to_polars(self, frame_var: str = "df") -> str:
        """Return equivalent Polars code operating on ``frame_var``."""

    @abstractmethod
    def to_pandas(self, frame_var: str = "df") -> str:
        """Return equivalent pandas code operating on ``frame_var``."""

    # -- serialisation --------------------------------------------------------------------

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Return the JSON/YAML-serialisable parameters of this command."""

    @classmethod
    @abstractmethod
    def from_params(cls, params: dict[str, Any]) -> "Command":
        """Rebuild an instance from :meth:`params` output."""

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.type_name, "params": self.params()}

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}({self.params()!r})"
