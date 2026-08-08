"""A collapsible section: a clickable title bar that folds its content away.

Used to keep tool panels compact — with a dozen modules stacked in one dock, only the sections the
researcher is actually using need to stay open. The triangle marker is drawn as text so it always
follows the theme's accent colour.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QSizePolicy, QToolButton, QVBoxLayout, QWidget

_EXPANDED = "▾"
_COLLAPSED = "▸"


class CollapsibleSection(QWidget):
    """A titled section whose body can be folded away by clicking the header."""

    def __init__(self, title: str, *, expanded: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._title = title

        self._header = QToolButton()
        self._header.setObjectName("collapsibleHeader")  # styled in ui.theme
        self._header.setCheckable(True)
        self._header.setChecked(expanded)
        self._header.setCursor(Qt.CursorShape.PointingHandCursor)
        self._header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._header.toggled.connect(self._on_toggled)

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(10, 8, 4, 10)
        self._body.setVisible(expanded)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 6)
        layout.setSpacing(0)
        layout.addWidget(self._header)
        layout.addWidget(self._body)

        self._refresh_header()

    # -- API ------------------------------------------------------------------------------

    @property
    def content_layout(self) -> QVBoxLayout:
        """The layout to add this section's widgets/sub-layouts to."""
        return self._body_layout

    def set_expanded(self, expanded: bool) -> None:
        self._header.setChecked(expanded)

    def is_expanded(self) -> bool:
        return self._header.isChecked()

    # -- internals ------------------------------------------------------------------------

    def _on_toggled(self, checked: bool) -> None:
        self._body.setVisible(checked)
        self._refresh_header()

    def _refresh_header(self) -> None:
        marker = _EXPANDED if self._header.isChecked() else _COLLAPSED
        self._header.setText(f"{marker}  {self._title}")
