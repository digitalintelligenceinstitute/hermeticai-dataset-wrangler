"""Shared pytest fixtures."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# Without real fonts every letter is a wide box, which makes sizes meaningless.
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["WINDIR"], "Fonts"))

import polars as pl
import pytest

from dataset_wrangler.core.config import settings as settings_module
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.i18n import set_language
from dataset_wrangler.core.llm import local_engine


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    """Keep tests away from the real settings and models, and start each one in English."""
    folder = tmp_path_factory.mktemp("config")
    monkeypatch.setattr(local_engine, "_lm_studio_home", lambda: folder / "lms")
    monkeypatch.setattr(local_engine, "_hugging_face_cache", lambda: folder / "hub")
    monkeypatch.setattr(settings_module, "CONFIG_PATH", folder / "settings.yaml")
    set_language("en")
    yield
    set_language("en")


@dataclass
class Dialogs:
    """What the message boxes would have shown, and what the "user" answers."""

    shown: list[str] = field(default_factory=list)
    answer: object = None
    #: Returned by the file dialogs as (path, chosen filter).
    file: tuple[str, str] = ("", "")
    #: Typed into input boxes; None cancels them.
    text: str | None = None


@pytest.fixture(autouse=True)
def dialogs(monkeypatch: pytest.MonkeyPatch) -> Dialogs:
    """Record modal dialogs instead of opening them; an open one would block the test run."""
    record = Dialogs()
    try:
        from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox
    except ImportError:  # the core tests do not need Qt
        return record
    record.answer = QMessageBox.StandardButton.Discard

    def static(_parent: object, _title: str, text: str, *_: object) -> object:
        record.shown.append(text)
        return record.answer

    def execute(box: QMessageBox) -> int:
        record.shown.append(box.text())
        return record.answer.value

    for name in ("critical", "warning", "information", "question"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(static))
    # Other dialogs (import, settings, …) are accepted as they come up.
    monkeypatch.setattr(QDialog, "exec", lambda _dialog: QDialog.DialogCode.Accepted)
    monkeypatch.setattr(QMessageBox, "exec", execute)
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(
        lambda *a, **k: (record.text or "", record.text is not None)
    ))
    for name in ("getOpenFileName", "getSaveFileName"):
        monkeypatch.setattr(QFileDialog, name, staticmethod(lambda *a, **k: record.file))
    return record


@pytest.fixture
def messy_frame() -> pl.DataFrame:
    """A small frame that intentionally contains the data problems the profiler should catch."""
    return pl.DataFrame(
        {
            "id": list(range(10)),
            "age": [18, 25, None, 45, 55, 25, None, 35, 45, 25],
            "income": ["1000", "2000", "3,500", "abc", "4200", "1000", "2000", "x", "4200", "1000"],
            "city": ["New York", "new york", "NEW YORK", " New York ", "Boston",
                     "boston", "BOSTON", "New York", "Boston", "new york"],
            "signup": ["2021-01-05", "2021/02/09", "not-a-date", "2021-03-01", "2021-04-01",
                       "2021-05-01", "bad", "2021-06-01", "2021-07-01", "2021-08-01"],
            "constant": ["X"] * 10,
            "empty": [None] * 10,
        }
    )


@pytest.fixture
def messy_dataset(messy_frame: pl.DataFrame) -> Dataset:
    return Dataset.from_frame(messy_frame, name="messy")


@pytest.fixture
def messy_csv(tmp_path: Path, messy_frame: pl.DataFrame) -> Path:
    path = tmp_path / "messy.csv"
    messy_frame.write_csv(path)
    return path
