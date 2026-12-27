"""Lightweight JSON-based internationalisation.

Kept deliberately simple (no gettext / Qt Linguist toolchain) so contributors can add a
language by dropping a ``locales/<lang>.json`` file. Use :func:`tr` everywhere a user-facing
string appears.
"""

from dataset_wrangler.core.i18n.translator import (
    LANGUAGE_NAMES,
    Translator,
    available_languages,
    get_translator,
    grouped,
    set_language,
    term,
    tr,
    type_term,
)

__all__ = [
    "LANGUAGE_NAMES",
    "Translator",
    "available_languages",
    "get_translator",
    "grouped",
    "set_language",
    "term",
    "tr",
    "type_term",
]
