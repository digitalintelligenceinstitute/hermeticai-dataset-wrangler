"""Translation manager.

Locale files live in ``dataset_wrangler/locales/<lang>.json`` as a flat ``{key: text}`` map.
Missing keys fall back to English, then to the key itself, so a partially translated locale is
never fatal — it just shows English (or the raw key) for the gaps.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_LOCALES_DIR = Path(__file__).resolve().parents[2] / "locales"
_DEFAULT_LANG = "en"


@lru_cache(maxsize=None)
def _load_locale(lang: str) -> dict[str, str]:
    path = _LOCALES_DIR / f"{lang}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def available_languages() -> list[str]:
    """Return language codes for which a locale file exists (e.g. ``["en", "tr"]``)."""
    if not _LOCALES_DIR.exists():
        return [_DEFAULT_LANG]
    langs = sorted(p.stem for p in _LOCALES_DIR.glob("*.json"))
    return langs or [_DEFAULT_LANG]


class Translator:
    """Resolves keys to localized strings for the active language."""

    def __init__(self, lang: str = _DEFAULT_LANG) -> None:
        self._lang = lang
        self._fallback = _load_locale(_DEFAULT_LANG)
        self._active = _load_locale(lang)

    @property
    def language(self) -> str:
        return self._lang

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self._active = _load_locale(lang)

    def gettext(self, key: str, /, **params: object) -> str:
        """Translate ``key``; ``**params`` are applied via ``str.format`` if present."""
        text = self._active.get(key) or self._fallback.get(key) or key
        if params:
            try:
                return text.format(**params)
            except (KeyError, IndexError):
                return text
        return text


_translator = Translator(_DEFAULT_LANG)


def get_translator() -> Translator:
    """Return the process-wide translator singleton."""
    return _translator


def set_language(lang: str) -> None:
    """Switch the active UI language process-wide."""
    _translator.set_language(lang)


def tr(key: str, /, **params: object) -> str:
    """Shorthand: translate ``key`` using the active language."""
    return _translator.gettext(key, **params)


def grouped(number: int) -> str:
    """A count for reading: 12,345 in English, 12 345 in Turkish.

    In Turkish a comma would be read as a decimal separator, and a point would clash with the
    statistics, which are written with a decimal point.
    """
    text = f"{number:,}"
    return text.replace(",", "\u00a0") if _translator.language == "tr" else text


def type_term(dtype: object) -> str:
    """The everyday name of a Polars type, e.g. "whole number" for ``Int64``."""
    name = str(dtype)
    for starts, code in ((("Int", "UInt"), "int"), (("Float", "Decimal"), "float"),
                         (("String",), "string"), (("Boolean",), "bool"),
                         (("Datetime",), "datetime"), (("Date",), "date"),
                         (("Categorical", "Enum"), "categorical")):
        if name.startswith(starts):
            return term(code)
    return name


def term(code: str) -> str:
    """The word for a technical code such as ``median`` or ``iqr`` (the code itself if unknown)."""
    text = _translator.gettext(f"term.{code}")
    return code if text == f"term.{code}" else text
