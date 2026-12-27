"""Both languages must cover every text the code asks for, with the same placeholders."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import dataset_wrangler
from dataset_wrangler.core.i18n import set_language, term, tr
from dataset_wrangler.core.transform.commands import DropDuplicateRows, FillMissing

ROOT = Path(dataset_wrangler.__file__).parent
LOCALES = {
    lang: json.loads((ROOT / "locales" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in ("en", "tr")
}


def test_every_key_used_in_the_code_exists() -> None:
    used = {
        key
        for path in ROOT.rglob("*.py")
        for key in re.findall(r"""\btr\(\s*["']([\w.\-#]+)["']""", path.read_text("utf-8"))
    }
    assert len(used) > 150
    used = {key for key in used if not key.endswith(".")}  # built from parts, e.g. "a." + kind
    assert sorted(used - set(LOCALES["en"])) == []


def test_languages_have_the_same_keys_and_placeholders() -> None:
    assert set(LOCALES["en"]) == set(LOCALES["tr"])
    for key, english in LOCALES["en"].items():
        turkish = LOCALES["tr"][key]
        assert set(re.findall(r"{(\w+)", english)) == set(re.findall(r"{(\w+)", turkish)), key


@pytest.mark.parametrize(
    ("command", "english", "turkish"),
    [
        (
            FillMissing("yaş", "median"),
            "Fill missing in 'yaş' using median",
            "'yaş' sütunundaki boşlukları doldur: medyan",
        ),
        (
            DropDuplicateRows(),
            "Drop duplicate rows (keep=first)",
            "Yinelenen satırları sil (kalan: ilki)",
        ),
    ],
)
def test_steps_are_described_in_the_chosen_language(command, english, turkish) -> None:
    assert command.describe() == english
    set_language("tr")
    assert command.describe() == turkish


def test_unknown_codes_are_shown_as_they_are() -> None:
    assert term("no_such_code") == "no_such_code"
    assert tr("no.such.key") == "no.such.key"
