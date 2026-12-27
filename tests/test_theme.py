"""Texts must be readable in both themes, and a ticked box must show a tick."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from dataset_wrangler.ui import theme  # noqa: E402

BACKGROUNDS = ("bg", "bg_soft", "card", "input", "table_bg", "table_alt", "header_bg")
TEXTS = ("text", "heading", "muted", "accent", "accent_bright", "amber",
         "danger", "warning", "success", "info")


def _luminance(color: str) -> float:
    parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    red, green, blue = (p / 12.92 if p <= 0.03928 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(a: str, b: str) -> float:
    """The contrast ratio defined by WCAG 2, from 1 to 21."""
    dark, light = sorted((_luminance(a), _luminance(b)))
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("name", list(theme.THEMES))
def test_every_text_colour_is_readable_on_every_background(name: str) -> None:
    palette = theme.THEMES[name]
    weak = {
        (text, background): round(ratio, 2) for text in TEXTS for background in BACKGROUNDS
        if (ratio := contrast(getattr(palette, text), getattr(palette, background))) < 4.5
    }
    assert weak == {}
    assert contrast(palette.on_accent, palette.accent) >= 4.5  # buttons and the tick itself


@pytest.mark.parametrize("name", list(theme.THEMES))
def test_ticked_boxes_carry_a_tick(name: str) -> None:
    sheet = theme.build_stylesheet(theme.THEMES[name])
    rules = re.findall(r"::indicator:checked \{([^}]*)\}", sheet)
    assert len(rules) == 2
    for rule in rules:
        path = Path(re.search(r'url\("([^"]+)"\)', rule).group(1))
        assert path.exists() and theme.THEMES[name].on_accent in path.read_text("utf-8")


def test_no_colour_is_written_outside_the_theme() -> None:
    folder = Path(theme.__file__).parent
    for path in folder.rglob("*.py"):
        if path.name in ("theme.py", "codebook_dialog.py"):  # the latter shows white paper
            continue
        assert not re.search(r"#[0-9a-fA-F]{6}\b|GlobalColor\.(red|green|blue|gray)",
                             path.read_text("utf-8")), path.name
