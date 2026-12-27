"""HermeticAI visual identity — Digital Intelligence Institute palettes and Qt theming.

Ships a warm gold-and-amber look in two variants — **Dark** (brand default) and **Light** — plus
adjustable font sizes. The whole UI is styled from a single :class:`Palette` + font size through
:func:`build_stylesheet`, so adding a theme is just adding a palette. Switch at runtime with
:func:`apply_theme`; read the active palette anywhere with :func:`current`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QHBoxLayout, QLabel, QWidget

# --- Brand identity ------------------------------------------------------------------------

APP_NAME = "HermeticAI"
ORG_NAME = "Digital Intelligence Institute"
TAGLINE = "Research-grade data wrangling workbench"
CITIES = "İstanbul · Viyana · Londra"

_ASSETS = Path(__file__).resolve().parent / "assets"
_TOWER_SVG = _ASSETS / "dii_tower.svg"


# --- Palettes ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Palette:
    """A complete colour scheme. ``accent_rgb`` is the base accent as ``"r, g, b"`` for rgba().

    Every colour used for text is readable on every background of its theme: at least 4.5 : 1, as
    WCAG asks for small text (checked by ``tests/test_theme.py``).
    """

    name: str
    bg: str
    bg_soft: str
    card: str
    input: str
    table_bg: str
    table_alt: str
    header_bg: str
    text: str
    heading: str
    muted: str
    muted_disabled: str
    accent: str
    accent_bright: str
    amber: str
    on_accent: str
    accent_rgb: str
    is_dark: bool
    # Meanings, for text. Never the only sign: a colour goes with a word or a symbol.
    danger: str
    warning: str
    success: str
    info: str


DARK = Palette(
    name="dark",
    bg="#0a0a0a", bg_soft="#100e0b", card="#12100d", input="#0d0c0a",
    table_bg="#0c0b09", table_alt="#100e0b", header_bg="#14110d",
    text="#d9d0c2", heading="#ece1cd", muted="#9d9484", muted_disabled="#5a5349",
    accent="#daa65a", accent_bright="#f0c880", amber="#c8956c",
    on_accent="#17110a", accent_rgb="200, 149, 108", is_dark=True,
    danger="#ff8a80", warning="#f0a35e", success="#7cc79a", info="#7fb3e6",
)

LIGHT = Palette(
    name="light",
    bg="#faf7f1", bg_soft="#f2ebe0", card="#ffffff", input="#ffffff",
    table_bg="#ffffff", table_alt="#f7f2ea", header_bg="#efe6d6",
    text="#2c2620", heading="#3a2a15", muted="#6a6051", muted_disabled="#bcb2a1",
    accent="#8c5a21", accent_bright="#7a4f1c", amber="#8d5a2c",
    on_accent="#ffffff", accent_rgb="150, 100, 55", is_dark=False,
    danger="#b3261e", warning="#994700", success="#22643f", info="#1f5a99",
)

THEMES: dict[str, Palette] = {"dark": DARK, "light": LIGHT}
THEME_LABELS: dict[str, str] = {"dark": "Dark", "light": "Light"}

# Font-size presets (base pixel size for the body text; everything else inherits/scales from it).
FONT_SIZES: dict[str, int] = {"small": 12, "medium": 13, "large": 15, "x-large": 17}

_current: Palette = DARK


def current() -> Palette:
    """Return the palette currently applied to the application."""
    return _current


def _rgba(pal: Palette, alpha: float) -> str:
    return f"rgba({pal.accent_rgb}, {alpha})"


# --- Logo rendering ------------------------------------------------------------------------


def render_tower(height: int = 64) -> QPixmap:
    """Render the DII tower mark to a transparent pixmap of the given height."""
    try:
        from PySide6.QtSvg import QSvgRenderer
    except ImportError:  # pragma: no cover - QtSvg ships with PySide6
        return QPixmap()
    if not _TOWER_SVG.exists():
        return QPixmap()
    renderer = QSvgRenderer(str(_TOWER_SVG))
    size = renderer.defaultSize()
    if size.height() <= 0:
        return QPixmap()
    width = max(1, round(height * size.width() / size.height()))
    pixmap = QPixmap(width, height)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    renderer.render(painter)
    painter.end()
    return pixmap


def brand_icon() -> QIcon:
    """A multi-resolution app/window icon of the tower mark."""
    icon = QIcon()
    for h in (16, 24, 32, 48, 64, 128, 256):
        pm = render_tower(h)
        if not pm.isNull():
            icon.addPixmap(pm)
    return icon


def make_brand_widget() -> QWidget:
    """A small 'HermeticAI' wordmark + tower logo for the menu-bar corner (uses the active theme)."""
    pal = current()
    widget = QWidget()
    layout = QHBoxLayout(widget)
    layout.setContentsMargins(0, 0, 12, 0)
    layout.setSpacing(8)

    logo = QLabel()
    pm = render_tower(22)
    if not pm.isNull():
        logo.setPixmap(pm)
    layout.addWidget(logo)

    name = QLabel(
        f"<span style='font-family:Georgia,serif;font-size:14px;font-weight:600;color:{pal.heading};'>"
        f"Hermetic<span style='color:{pal.amber};'>AI</span></span>"
    )
    layout.addWidget(name)
    return widget


# --- Theme application ---------------------------------------------------------------------


def apply_theme(app: QApplication, theme_name: str = "dark", font_size: str = "medium") -> None:
    """Apply a palette + font size to the whole application (style sheet, palette, icon)."""
    global _current
    _current = THEMES.get(theme_name, DARK)
    font_px = FONT_SIZES.get(font_size, 13)

    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setWindowIcon(brand_icon())
    app.setPalette(_qpalette(_current))
    _load_optional_fonts()
    app.setFont(QFont("Inter", max(9, round(font_px * 0.72))))
    app.setStyleSheet(build_stylesheet(_current, font_px))


def _qpalette(pal: Palette) -> QPalette:
    q = QPalette()
    q.setColor(QPalette.ColorRole.Window, QColor(pal.bg))
    q.setColor(QPalette.ColorRole.WindowText, QColor(pal.text))
    q.setColor(QPalette.ColorRole.Base, QColor(pal.input))
    q.setColor(QPalette.ColorRole.AlternateBase, QColor(pal.bg_soft))
    q.setColor(QPalette.ColorRole.Text, QColor(pal.heading))
    q.setColor(QPalette.ColorRole.Button, QColor(pal.card))
    q.setColor(QPalette.ColorRole.ButtonText, QColor(pal.heading))
    q.setColor(QPalette.ColorRole.Highlight, QColor(pal.accent))
    q.setColor(QPalette.ColorRole.HighlightedText, QColor(pal.on_accent))
    q.setColor(QPalette.ColorRole.ToolTipBase, QColor(pal.card))
    q.setColor(QPalette.ColorRole.ToolTipText, QColor(pal.heading))
    q.setColor(QPalette.ColorRole.PlaceholderText, QColor(pal.muted))
    return q


def _load_optional_fonts() -> None:
    fonts_dir = _ASSETS / "fonts"
    if not fonts_dir.exists():
        return
    from PySide6.QtGui import QFontDatabase

    for path in fonts_dir.glob("*.ttf"):
        QFontDatabase.addApplicationFont(str(path))


def build_stylesheet(pal: Palette, font_px: int = 13) -> str:
    line = _rgba(pal, 0.16)
    line_strong = _rgba(pal, 0.40)
    line_soft = _rgba(pal, 0.10)
    sel_bg = _rgba(pal, 0.30)
    sel_cells = _rgba(pal, 0.15)  # Qt paints it several times over in a table
    arrow = (_ASSETS / "chevron_down.svg").as_posix()
    arrow_up = (_ASSETS / "chevron_up.svg").as_posix()
    tick = (_ASSETS / f"check_{pal.name}.svg").as_posix()
    return f"""
QWidget {{
    background-color: {pal.bg};
    color: {pal.text};
    font-family: "Inter", "Segoe UI", sans-serif;
    font-size: {font_px}px;
}}
QMainWindow, QDialog {{ background-color: {pal.bg}; }}
QLabel {{ background: transparent; }}
QLabel#startTitle {{ font-size: {round(font_px * 1.6)}px; font-weight: 600; color: {pal.heading}; }}
QLabel#startHint {{ color: {pal.muted}; }}
QMainWindow::separator {{ background: {line}; width: 1px; height: 1px; }}
QMainWindow::separator:hover {{ background: {pal.accent}; }}

/* Menu bar & menus */
QMenuBar {{ background-color: {pal.bg}; border-bottom: 1px solid {line}; padding: 3px 6px; }}
QMenuBar::item {{ background: transparent; padding: 6px 12px; color: {pal.muted}; border-radius: 6px; }}
QMenuBar::item:selected {{ color: {pal.accent_bright}; background: {_rgba(pal, 0.08)}; }}
QMenu {{ background-color: {pal.card}; border: 1px solid {line_strong}; padding: 6px; }}
QMenu::item {{ padding: 7px 28px 7px 18px; border-radius: 6px; color: {pal.text}; }}
QMenu::item:selected {{ background: {_rgba(pal, 0.14)}; color: {pal.accent_bright}; }}
QMenu::item:checked {{ color: {pal.accent}; }}
QMenu::separator {{ height: 1px; background: {line}; margin: 6px 4px; }}

/* Docks */
QDockWidget {{ color: {pal.heading}; font-weight: 600; }}
QDockWidget::title {{
    background: {pal.bg_soft}; padding: 9px 14px;
    border: 1px solid {line}; border-left: 2px solid {pal.accent};
}}
QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{
    background: {pal.bg_soft}; color: {pal.muted}; padding: 8px 16px;
    border: 1px solid {line}; border-bottom: none; margin-right: 2px;
    border-top-left-radius: 7px; border-top-right-radius: 7px;
}}
QTabBar::tab:selected {{ color: {pal.on_accent}; background: {pal.accent}; }}
QTabBar::tab:hover:!selected {{ color: {pal.accent_bright}; }}

/* Collapsible section headers (see ui.widgets.collapsible) */
QToolButton#collapsibleHeader {{
    background: {pal.bg_soft}; border: 1px solid {line}; border-left: 2px solid {pal.accent};
    border-radius: 8px; color: {pal.accent}; font-weight: 600;
    padding: 9px 12px; text-align: left;
}}
QToolButton#collapsibleHeader:hover {{ color: {pal.accent_bright}; border-color: {line_strong}; }}
QToolButton#collapsibleHeader:checked {{ border-bottom-left-radius: 0; border-bottom-right-radius: 0; }}

/* Group boxes */
QGroupBox {{
    border: 1px solid {_rgba(pal, 0.20)}; border-radius: 12px;
    margin-top: 14px; padding: 16px 12px 12px; background: {pal.bg_soft};
}}
QGroupBox::title {{
    subcontrol-origin: margin; left: 14px; padding: 0 6px;
    color: {pal.accent}; font-weight: 600;
}}

/* Buttons */
QPushButton {{
    background: transparent; border: 1px solid {line_strong}; border-radius: 8px;
    padding: 8px 18px; color: {pal.heading}; font-weight: 600;
}}
QPushButton:hover {{ border-color: {pal.accent}; color: {pal.accent_bright}; }}
QPushButton:pressed {{ background: {_rgba(pal, 0.12)}; }}
QPushButton:disabled {{ color: {pal.muted_disabled}; border-color: {line}; }}
QPushButton#smallButton {{ padding: 3px 12px; border-radius: 6px; }}
QPushButton#example {{
    text-align: left; font-weight: 400; padding: 7px 12px; border-color: {line}; color: {pal.text};
}}
QPushButton#example:hover {{ border-color: {pal.accent}; color: {pal.accent_bright}; }}
QPushButton[primary="true"] {{ background: {pal.accent}; color: {pal.on_accent}; border: none; }}
QPushButton[primary="true"]:hover {{ background: {pal.accent_bright}; }}
QPushButton[primary="true"]:disabled {{ background: {_rgba(pal, 0.25)}; color: {pal.muted}; }}

/* Inputs */
QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {pal.input}; border: 1px solid {_rgba(pal, 0.20)}; border-radius: 8px;
    padding: 7px 10px; color: {pal.heading};
    selection-background-color: {sel_bg}; selection-color: {pal.heading};
}}
QLineEdit:focus, QPlainTextEdit:focus, QTextBrowser:focus,
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{ border-color: {pal.accent}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {pal.muted_disabled}; border-color: {line_soft};
}}
QLabel:disabled, QCheckBox:disabled, QToolButton:disabled {{ color: {pal.muted_disabled}; }}
QToolButton#collapsibleHeader:disabled {{ color: {pal.muted}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url("{arrow}"); width: 12px; height: 12px; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 24px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    border: none; width: 22px; height: 15px; margin-top: 2px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    border: none; width: 22px; height: 15px; margin-bottom: 2px;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{arrow_up}"); width: 10px; height: 10px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{arrow}"); width: 10px; height: 10px;
}}
QComboBox QAbstractItemView {{
    background: {pal.card}; border: 1px solid {line_strong};
    selection-background-color: {_rgba(pal, 0.18)}; selection-color: {pal.accent_bright};
    color: {pal.text}; outline: none;
}}

/* Tables */
QTableView {{
    background: {pal.table_bg}; alternate-background-color: {pal.table_alt};
    gridline-color: {line_soft}; color: {pal.text};
    border: 1px solid {line};
    selection-background-color: {sel_cells}; selection-color: {pal.heading};
}}
QHeaderView::section {{
    background: {pal.header_bg}; color: {pal.heading}; padding: 6px 10px; border: none;
    border-right: 1px solid {line_soft};
    border-bottom: 2px solid {line_strong}; font-weight: 600;
}}
QTableView QTableCornerButton::section {{ background: {pal.header_bg}; border: none; }}
QTableWidget {{ background: {pal.table_bg}; }}

/* Lists */
QListWidget, QTreeWidget {{ background: {pal.input}; border: 1px solid {line}; border-radius: 8px; }}
QListWidget::item, QTreeWidget::item {{ padding: 5px 6px; }}
QListWidget::item:selected, QTreeWidget::item:selected {{
    background: {_rgba(pal, 0.20)}; color: {pal.accent_bright};
}}
QAbstractItemView::indicator {{
    width: 14px; height: 14px; border: 1px solid {line_strong};
    border-radius: 3px; background: {pal.input};
}}
QAbstractItemView::indicator:checked {{
    background: {pal.accent}; border-color: {pal.accent}; image: url("{tick}");
}}
QTabWidget::pane {{ border: none; border-top: 1px solid {line}; }}

/* Checkboxes */
QCheckBox {{ color: {pal.text}; spacing: 8px; }}
QCheckBox::indicator {{
    width: 16px; height: 16px; border: 1px solid {line_strong};
    border-radius: 4px; background: {pal.input};
}}
QCheckBox::indicator:checked {{
    background: {pal.accent}; border-color: {pal.accent}; image: url("{tick}");
}}

/* Scrollbars */
QScrollBar:vertical {{ background: transparent; width: 11px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {_rgba(pal, 0.30)}; border-radius: 5px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {_rgba(pal, 0.50)}; }}
QScrollBar:horizontal {{ background: transparent; height: 11px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {_rgba(pal, 0.30)}; border-radius: 5px; min-width: 28px; }}
QScrollBar::handle:horizontal:hover {{ background: {_rgba(pal, 0.50)}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

/* Progress */
QProgressBar {{
    background: {pal.input}; border: 1px solid {line_strong}; border-radius: 6px;
    height: 16px; text-align: center; color: {pal.heading}; font-size: {max(10, font_px - 2)}px;
}}
QProgressBar::chunk {{ background: {_rgba(pal, 0.45)}; border-radius: 5px; }}

/* Status bar & tooltips */
QStatusBar {{ background: {pal.bg}; color: {pal.muted}; border-top: 1px solid {line}; }}
QStatusBar::item {{ border: none; }}
QToolTip {{ background: {pal.card}; color: {pal.heading}; border: 1px solid {line_strong}; padding: 6px 8px; }}
"""
