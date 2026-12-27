"""Names the models that take up gigabytes of memory, and lets the user free it."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from dataset_wrangler.core.i18n import tr

_LOOKS_EVERY_MS = 2000


class MemoryNote(QWidget):
    free_requested = Signal()

    def __init__(self, loaded_models: Callable[[], list[str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._loaded_models = loaded_models
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._text = QLabel()
        layout.addWidget(self._text)
        self._free = QPushButton(tr("memory.free"))
        self._free.setObjectName("smallButton")
        self._free.setToolTip(tr("memory.free_hint"))
        self._free.clicked.connect(self.free_requested)
        layout.addWidget(self._free)
        # Models are loaded and let go in other threads and after a while without use.
        self._timer = QTimer(self)
        self._timer.setInterval(_LOOKS_EVERY_MS)
        self._timer.timeout.connect(self.look)
        self._timer.start()
        self.look()

    def look(self) -> None:
        names = self._loaded_models()
        self._text.setText(tr("memory.loaded", names=", ".join(names)))
        self.setVisible(bool(names))
