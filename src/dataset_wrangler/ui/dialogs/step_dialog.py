"""Common frame of the dialogs that turn a form into one or more steps."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.transform.base import Command


class StepDialog(QDialog):
    """A form with an explanation, a hint about what is still missing, and a "continue" button.

    Subclasses fill ``self.form`` and implement :meth:`problem` and :meth:`commands`.
    """

    title_key = ""
    hint_key = ""

    def __init__(self, dataset: Dataset, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.dataset = dataset
        self.schema = dataset.schema
        self.setWindowTitle(tr(self.title_key).rstrip("…"))
        self.resize(560, 520)
        self.body = QVBoxLayout(self)
        hint = QLabel(tr(self.hint_key))
        hint.setWordWrap(True)
        self.body.addWidget(hint)
        self.form = QFormLayout()
        self.body.addLayout(self.form, stretch=1)  # not the texts above and below it
        self._message = QLabel()
        self._message.setWordWrap(True)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self._ok.setText(tr("steps.continue"))
        self._ok.setProperty("primary", True)
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("unsaved.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        self.build()  # may call refresh() already

        self.body.addWidget(self._message)
        self.body.addWidget(buttons)
        self.refresh()

    # -- for subclasses -------------------------------------------------------------------

    def build(self) -> None:
        raise NotImplementedError

    def problem(self) -> str:
        """What is still missing or wrong; empty when the form is complete."""
        raise NotImplementedError

    def note(self) -> str:
        """Something worth knowing about a complete form; it does not stop the user."""
        return ""

    def commands(self) -> list[Command]:
        raise NotImplementedError

    def refresh(self) -> None:
        """Call after every change of the form."""
        problem = self.problem()
        self._message.setText(problem or self.note())
        self._ok.setEnabled(not problem)

    # -- shared checks --------------------------------------------------------------------

    def name_problem(self, name: str, replaced: list[str] | None = None) -> str:
        """Check the name of a new column (``replaced`` columns will be gone by then)."""
        if not name:
            return tr("steps.need_name")
        if name in self.schema and name not in (replaced or []):
            return tr("error.duplicate_column", column=name)
        return ""
