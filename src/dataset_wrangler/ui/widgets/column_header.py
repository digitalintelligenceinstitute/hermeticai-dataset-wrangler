"""The headings of the data table: name, type, and a ▾ that opens the menu of the column."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QMouseEvent, QPainter
from PySide6.QtWidgets import QHeaderView, QStyle, QStyleOptionHeader, QWidget

from dataset_wrangler.ui import theme

_MARGIN = 10
_ARROW = 22          # width of the part that opens the menu
_GRIP = 5            # next to the edge the mouse changes the width instead
_NARROWEST, _WIDEST = 90, 220


class ColumnHeader(QHeaderView):
    """Draws the two lines a model returns as ``"name\\ntype"``; a long name is cut at its end."""

    #: The column whose menu is wanted, and where on the screen it should open.
    menu_requested = Signal(int, QPoint)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setMouseTracking(True)
        self._hovered = self._pressed = -1  # the column whose arrow is under the mouse / pressed
        self._widths: dict[str, int] = {}   # chosen by the user, by column name
        self._fitting = False
        self.sectionResized.connect(self._remember_width)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_menu_at)

    # -- widths ---------------------------------------------------------------------------

    def fit(self, samples: list[str]) -> None:
        """Give each column a width that suits its heading and ``samples``, its longest value.

        A width the user has chosen is kept for as long as a column has that name.
        """
        body = QFontMetrics(self.parent().font() if self.parent() is not None else self.font())
        self._fitting = True
        for section, sample in enumerate(samples):
            name, kind = self._texts(section)
            width = max(self._bold().horizontalAdvance(name), self._small().horizontalAdvance(kind))
            width = max(width + _ARROW, body.horizontalAdvance(sample[:60]) + 4) + 2 * _MARGIN
            width = self._widths.get(name, max(_NARROWEST, min(_WIDEST, width)))
            if self.sectionSize(section) != width:
                self.resizeSection(section, width)
        self._fitting = False

    def forget_widths(self) -> None:
        self._widths.clear()

    def _remember_width(self, section: int, _old: int, new: int) -> None:
        if not self._fitting and new > 0:
            self._widths[self._texts(section)[0]] = new

    # -- painting -------------------------------------------------------------------------

    def _texts(self, section: int) -> tuple[str, str]:
        text = self.model().headerData(section, Qt.Orientation.Horizontal) if self.model() else None
        name, _, kind = str(text or "").rpartition("\n")
        return name, kind

    def _bold(self) -> QFontMetrics:
        return QFontMetrics(self._bold_font())

    def _bold_font(self) -> QFont:
        font = QFont(self.font())
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def _small(self) -> QFontMetrics:
        return QFontMetrics(self._small_font())

    def _small_font(self) -> QFont:
        font = QFont(self.font())
        if font.pixelSize() > 0:
            font.setPixelSize(max(9, font.pixelSize() - 1))
        else:
            font.setPointSizeF(max(7.0, font.pointSizeF() - 0.75))
        return font

    def sectionSizeFromContents(self, section: int) -> QSize:  # noqa: N802 - Qt override
        name, kind = self._texts(section)
        width = max(self._bold().horizontalAdvance(name), self._small().horizontalAdvance(kind))
        return QSize(width + 2 * _MARGIN + _ARROW, self._bold().height() + self._small().height() + 14)

    def paintSection(self, painter: QPainter, rect: QRect, section: int) -> None:  # noqa: N802
        pal = theme.current()
        option = QStyleOptionHeader()
        self.initStyleOption(option)
        option.rect, option.section = rect, section
        painter.save()
        self.style().drawControl(QStyle.ControlElement.CE_HeaderSection, option, painter, self)
        name, kind = self._texts(section)
        bold, small = self._bold(), self._small()
        left = rect.left() + _MARGIN
        width = rect.width() - 2 * _MARGIN - _ARROW + 6
        top = rect.top() + (rect.height() - bold.height() - small.height()) // 2
        for font, metrics, color, text, y in (
            (self._bold_font(), bold, pal.heading, name, top),
            (self._small_font(), small, pal.muted, kind, top + bold.height()),
        ):
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(
                QRect(left, y, width, metrics.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                metrics.elidedText(text, Qt.TextElideMode.ElideRight, width),
            )
        painter.setPen(pal.accent_bright if section == self._hovered else pal.accent)
        painter.setFont(self._bold_font())
        painter.drawText(self._arrow(rect), Qt.AlignmentFlag.AlignCenter, "▾")
        painter.restore()

    @staticmethod
    def _arrow(section: QRect) -> QRect:
        return QRect(section.right() - _ARROW - _GRIP + 1, section.top(), _ARROW, section.height())

    def _section_rect(self, section: int) -> QRect:
        return QRect(self.sectionViewportPosition(section), 0,
                     self.sectionSize(section), self.height())

    # -- the menu -------------------------------------------------------------------------

    def _arrow_at(self, position: QPoint) -> int:
        """The column whose arrow is at ``position``, or -1."""
        section = self.logicalIndexAt(position)
        if section < 0 or not self._arrow(self._section_rect(section)).contains(position):
            return -1
        return section

    def _open_menu_at(self, position: QPoint) -> None:
        section = self.logicalIndexAt(position)
        if section >= 0:
            self.menu_requested.emit(section, self.viewport().mapToGlobal(position))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = self._arrow_at(event.position().toPoint())
            if self._pressed >= 0:
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        pressed, self._pressed = self._pressed, -1
        if pressed >= 0:
            if self._arrow_at(event.position().toPoint()) == pressed:
                below = self._section_rect(pressed)
                self.menu_requested.emit(pressed, self.viewport().mapToGlobal(below.bottomLeft()))
            return
        super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        self._hover(self._arrow_at(event.position().toPoint()))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt override
        self._hover(-1)
        super().leaveEvent(event)

    def _hover(self, section: int) -> None:
        if section != self._hovered:
            self._hovered = section
            self.viewport().update()
