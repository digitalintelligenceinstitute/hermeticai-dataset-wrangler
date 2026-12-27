"""Both languages must cover every text the code asks for, with the same placeholders."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

import dataset_wrangler
from dataset_wrangler.core.i18n import grouped, set_language, term, tr, type_term
from dataset_wrangler.core.transform.commands import DropDuplicateRows, FillMissing

ROOT = Path(dataset_wrangler.__file__).parent
LOCALES = {
    lang: json.loads((ROOT / "locales" / f"{lang}.json").read_text(encoding="utf-8"))
    for lang in ("en", "tr")
}


def test_every_key_used_in_the_code_exists() -> None:
    """Also finds keys that reach ``tr`` through a variable, e.g. from a table of menu entries."""
    areas = {key.split(".")[0] for key in LOCALES["en"]}
    used = {
        key
        for path in ROOT.rglob("*.py")
        for key in re.findall(r"""["']([a-z_]+(?:\.[\w\-#]+)+)["']""", path.read_text("utf-8"))
        if key.split(".")[0] in areas and not key.endswith((".yaml", ".json"))
    }
    assert len(used) > 300
    assert sorted(used - set(LOCALES["en"])) == []


@pytest.mark.parametrize("lang", ["en", "tr"])
def test_the_guide_names_menus_as_they_are(lang) -> None:
    pytest.importorskip("PySide6")
    from dataset_wrangler.ui.dialogs import guide_dialog

    text = guide_dialog._GUIDE_TR if lang == "tr" else guide_dialog._GUIDE_EN
    menus = [v.rstrip("…") for k, v in LOCALES[lang].items() if k.startswith("menu.")]
    # List entries such as "Numeric → date" name a tool, not a menu.
    paths = [re.sub(r"\s+", " ", path) for path in re.findall(r"(?<!<li>)<b>([^<]+→[^<]+)</b>", text)]
    assert len(paths) >= 6
    for path in paths:
        menu, entry = path.rstrip("…").split(" → ")
        assert menu in menus, path
        assert any(m.startswith(entry) for m in menus), path


def test_turkish_is_punctuated_as_people_write_it() -> None:
    """No semicolons or long dashes, which make a text read like a translation."""
    pytest.importorskip("PySide6")
    from dataset_wrangler.ui.dialogs import guide_dialog

    guide = re.sub(r"<[^>]*>|&\w+;", "", guide_dialog._GUIDE_TR)
    texts = {**LOCALES["tr"], "guide": guide}
    del texts["import.separator.semicolon"]  # names the character
    assert [key for key, text in texts.items() if ";" in text or "—" in text] == []


def test_what_a_step_does_can_be_told_before_and_after() -> None:
    pytest.importorskip("PySide6")
    import inspect

    from dataset_wrangler.ui.dialogs import effects

    parts = re.findall(r"{area}\.(\w+)", inspect.getsource(effects))
    assert len(parts) == 11
    for lang, texts in LOCALES.items():
        assert all(f"{area}.{part}" in texts for area in ("change", "done") for part in parts), lang


def test_every_verdict_on_alpha_has_a_text() -> None:
    pytest.importorskip("PySide6")
    from dataset_wrangler.ui.dialogs.survey_dialogs import _verdict

    keys = {_verdict(alpha / 100) for alpha in range(-50, 101)}
    assert len(keys) == 6 and keys <= set(LOCALES["en"])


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


def test_counts_and_types_are_written_for_the_reader() -> None:
    assert grouped(1234567) == "1,234,567"
    assert type_term("Int64") == "int" and type_term("Unheard(Of)") == "Unheard(Of)"
    set_language("tr")
    assert grouped(1500) == "1\u00a0500" and grouped(999) == "999"  # "1,500" would read as 1.5
    assert type_term("Datetime(time_unit='us', time_zone=None)") == "tarih/saat"


def test_unknown_codes_are_shown_as_they_are() -> None:
    assert term("no_such_code") == "no_such_code"
    assert tr("no.such.key") == "no.such.key"
