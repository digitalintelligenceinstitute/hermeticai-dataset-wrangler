"""Asks before a model is fetched from the internet."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QWidget

from dataset_wrangler.core.i18n import tr


def allow_download(size: int, parent: QWidget | None = None) -> bool:
    """True when nothing has to be fetched, or when the user agrees to it."""
    if size <= 0:
        return True
    amount = f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"
    box = QMessageBox(QMessageBox.Icon.Question, tr("download.title"),
                      tr("download.question", size=amount), parent=parent)
    yes = box.addButton(tr("download.yes"), QMessageBox.ButtonRole.AcceptRole)
    box.addButton(tr("unsaved.cancel"), QMessageBox.ButtonRole.RejectRole)
    box.exec()
    return box.clickedButton() is yes
