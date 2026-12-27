"""Helpers for the many combo boxes that list column names."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtWidgets import QComboBox

from dataset_wrangler.core.i18n import term


def keep_narrow(combo: QComboBox) -> QComboBox:
    """Stop a long column name from widening the whole panel (the open list still shows it)."""
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    return combo


def code_combo(codes: Iterable[str]) -> QComboBox:
    """A combo that shows a word for each code; ``currentData()`` is the code."""
    combo = QComboBox()
    for code in codes:
        combo.addItem(term(code), code)
    return combo


def repopulate(combo: QComboBox, names: list[str]) -> None:
    """Replace the entries of ``combo`` without losing the selection or emitting signals."""
    current = combo.currentText()
    combo.blockSignals(True)
    combo.clear()
    combo.addItems(names)
    if current in names:
        combo.setCurrentIndex(names.index(current))
    combo.blockSignals(False)
