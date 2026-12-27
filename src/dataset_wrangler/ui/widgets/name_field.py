"""Where the user names a new column, starting from a proposal."""

from __future__ import annotations

from collections.abc import Collection

from PySide6.QtWidgets import QLineEdit, QWidget

from dataset_wrangler.core.i18n import tr


def free_name(name: str, taken: Collection[str]) -> str:
    """``name``, or ``name_2``, ``name_3`` … if there already is a column with that name."""
    if name not in taken:
        return name
    number = 2
    while f"{name}_{number}" in taken:
        number += 1
    return f"{name}_{number}"


class NameField(QLineEdit):
    """Shows the name that was proposed last until the user types another one."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._own = False
        self._proposal = ""
        self.textEdited.connect(self._edited)
        self.editingFinished.connect(self._restore)

    def propose(self, name: str) -> None:
        self._proposal = name
        if not self._own:
            self.setText(name)

    def name(self) -> str:
        return self.text().strip() or self._proposal

    def problem(self, taken: Collection[str]) -> str:
        name = self.name()
        return tr("error.duplicate_column", column=name) if name in taken else ""

    def forget(self) -> None:
        """Go back to proposals, e.g. because the name has been used."""
        self._own = False
        self.setText(self._proposal)

    def _edited(self, text: str) -> None:
        self._own = bool(text.strip())

    def _restore(self) -> None:
        if not self.text().strip():
            self.setText(self._proposal)
