"""Shows in the status bar what is running, for how long, how far it is, and a way to stop it."""

from __future__ import annotations

import time

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.progress import Task

# Most steps are done before anybody could read this; showing it would only flicker.
_APPEARS_AFTER_MS = 500
_LOOKS_EVERY_MS = 200


def duration_text(seconds: float) -> str:
    """12 → "12 s", 75 → "1:15"."""
    seconds = int(seconds)
    if seconds < 60:
        return tr("progress.seconds", n=seconds)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes}:{seconds:02}"


class WorkStrip(QWidget):
    cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._task: Task | None = None
        self._since = 0.0
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._text = QLabel()
        layout.addWidget(self._text)
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setFixedWidth(160)
        layout.addWidget(self._bar)
        self._cancel = QPushButton(tr("unsaved.cancel"))
        self._cancel.setObjectName("smallButton")
        self._cancel.clicked.connect(self.cancelled)
        layout.addWidget(self._cancel)
        self._timer = QTimer(self)
        self._timer.setInterval(_LOOKS_EVERY_MS)
        self._timer.timeout.connect(self._look)
        self.hide()

    def begin(self, task: Task, *, can_cancel: bool = True) -> None:
        self._task, self._since = task, time.monotonic()
        self._cancel.setVisible(can_cancel)
        self._look()
        QTimer.singleShot(_APPEARS_AFTER_MS, self, lambda: self.setVisible(self._task is not None))
        self._timer.start()

    def end(self) -> None:
        self._task = None
        self._timer.stop()
        self.hide()

    def _look(self) -> None:
        if self._task is None:
            return
        elapsed = duration_text(time.monotonic() - self._since)
        self._text.setText(f"{self._task.note} · {elapsed}" if self._task.note else elapsed)
        self._bar.setVisible(self._task.fraction is not None)
        self._bar.setValue(round(100 * (self._task.fraction or 0)))
