"""What the window shows while no data is open: the ways to get to some."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.ui import theme

_WIDTH = 440
#: A small survey with the usual faults, to try things out on.
SAMPLE = Path(__file__).resolve().parents[2] / "samples" / "customer_survey.csv"


class StartPage(QWidget):
    open_requested = Signal()
    sample_requested = Signal()
    path_chosen = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        content = QWidget()
        content.setFixedWidth(_WIDTH)
        outer.addWidget(content)
        layout = QVBoxLayout(content)
        layout.setSpacing(10)

        logo = QLabel()
        logo.setPixmap(theme.render_tower(72))
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logo)
        self._title = QLabel(tr("start.title"))
        self._title.setObjectName("startTitle")
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._title)
        drop = QLabel(tr("start.drop"))
        drop.setObjectName("startHint")
        drop.setAlignment(Qt.AlignmentFlag.AlignCenter)
        drop.setWordWrap(True)
        layout.addWidget(drop)
        layout.addSpacing(6)

        self.open_button = QPushButton(tr("start.open"))
        self.open_button.setProperty("primary", True)
        self.open_button.clicked.connect(self.open_requested)
        layout.addWidget(self.open_button)
        self.sample_button = QPushButton(tr("start.sample"))
        self.sample_button.setToolTip(tr("start.sample_hint"))
        self.sample_button.clicked.connect(self.sample_requested)
        layout.addWidget(self.sample_button)

        self._recent_title = QLabel(tr("start.recent"))
        self._recent_title.setObjectName("startHint")
        layout.addSpacing(6)
        layout.addWidget(self._recent_title)
        self._recent = QVBoxLayout()
        self._recent.setSpacing(6)
        layout.addLayout(self._recent)
        self.set_recent([])

    def set_recent(self, paths: list[str]) -> None:
        while self._recent.count():
            widget = self._recent.takeAt(0).widget()
            widget.setParent(None)
            widget.deleteLater()
        self._recent_title.setVisible(bool(paths))
        for path in paths:
            button = QPushButton()
            button.setObjectName("example")
            button.ensurePolished()  # measure in the font it will have
            place = f"{Path(path).name}   ·   {Path(path).parent.name}"
            room = _WIDTH - 60
            button.setText(button.fontMetrics().elidedText(
                place, Qt.TextElideMode.ElideMiddle, room).replace("&", "&&"))
            button.setToolTip(path)
            button.setAccessibleName(path)
            button.clicked.connect(lambda _=False, p=path: self.path_chosen.emit(p))
            self._recent.addWidget(button)
