"""Choosing who runs the model, and agreeing to a download, in the window."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from dataset_wrangler.core.config import AppSettings, load_settings, save_settings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.impute import backends  # noqa: E402
from dataset_wrangler.core.llm import LLMClient, LLMError, local_engine  # noqa: E402
from dataset_wrangler.core.quality import text_clustering  # noqa: E402
from dataset_wrangler.core.transform.commands import TextClusterCommand  # noqa: E402
from dataset_wrangler.core.transform.impute_commands import AIImpute  # noqa: E402
from dataset_wrangler.ui.dialogs import SettingsDialog  # noqa: E402
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app) -> None:
    for _ in range(3):
        QThreadPool.globalInstance().waitForDone(20000)
        for _ in range(10):
            app.processEvents()


# -- settings -------------------------------------------------------------------------------


@pytest.fixture
def computer(tmp_path, monkeypatch):
    """An engine and two downloaded models."""
    engine = tmp_path / "llama-server"
    models = [local_engine.LocalModel(tmp_path / f"{n}.gguf", int(gb * 1e9))
              for n, gb in (("small", 1), ("medium", 5))]
    import dataset_wrangler.ui.dialogs.settings_dialog as dialog

    monkeypatch.setattr(dialog, "find_engine", lambda: engine)
    monkeypatch.setattr(dialog, "find_models", lambda: list(models))
    return dialog


def _own(dialog: SettingsDialog) -> None:
    dialog._where.setCurrentIndex(dialog._where.findData(True))


def test_a_downloaded_model_is_offered_and_remembered(app, computer, tmp_path) -> None:
    settings = AppSettings()
    dialog = SettingsDialog(settings)
    assert dialog._ok.isEnabled()
    _own(dialog)
    assert "Looking for" in dialog._status.text() and not dialog._ok.isEnabled()
    pump(app)
    assert [dialog._file.itemText(i) for i in range(2)] == ["small  (1.0 GB)", "medium  (5.0 GB)"]
    assert dialog._file.currentText().startswith("medium")
    assert dialog._ok.isEnabled() and dialog._status.text() == ""
    dialog._file.setCurrentIndex(0)
    dialog.apply_to(settings)
    save_settings(settings, tmp_path / "s.yaml")

    saved = load_settings(tmp_path / "s.yaml")
    assert saved.llm.run_in_app and saved.llm.model_file == str(tmp_path / "small.gguf")
    again = SettingsDialog(saved)
    assert again._ok.isEnabled()  # at once, before the search is over
    pump(app)
    assert again._file.currentText() == "small  (1.0 GB)" and again._file.count() == 2


def test_only_choosing_a_server_leaves_the_model_out(app, computer) -> None:
    settings = AppSettings()
    dialog = SettingsDialog(settings)
    pump(app)
    dialog.apply_to(settings)
    assert settings.llm.run_in_app is False
    assert settings.llm.base_url == "http://127.0.0.1:1234/v1"


def test_missing_parts_are_explained(app, computer, monkeypatch, dialogs, tmp_path) -> None:
    monkeypatch.setattr(computer, "find_engine", lambda: None)
    monkeypatch.setattr(computer, "find_models", list)
    dialog = SettingsDialog(AppSettings())
    _own(dialog)
    pump(app)
    assert "LM Studio, which only has to be installed" in dialog._status.text()
    assert not dialog._find_engine.isHidden() and not dialog._ok.isEnabled()

    dialogs.file = (str(tmp_path / "llama-server"), "")
    dialog._find_engine.click()
    assert "No downloaded model" in dialog._status.text() and dialog._find_engine.isHidden()
    dialogs.file = (str(tmp_path / "mine.gguf"), "")
    dialog._choose_model()
    assert dialog._ok.isEnabled()
    dialog._file.clear()
    dialog._enabled.setChecked(False)
    assert dialog._ok.isEnabled()  # without the assistant nothing is missing


def test_a_model_can_be_tried_before_saving(app, computer, monkeypatch) -> None:
    closed = []
    monkeypatch.setattr(LLMClient, "chat", lambda self, *a, **k: "OK")
    monkeypatch.setattr(LLMClient, "close", lambda self: closed.append(self))
    dialog = SettingsDialog(AppSettings())
    _own(dialog)
    pump(app)
    dialog._test.click()
    assert not dialog._test.isEnabled()
    pump(app)
    assert "The model works" in dialog._status.text() and dialog._test.isEnabled()
    assert closed  # its memory is free again

    def fail(self, *a, **k):
        raise LLMError("not enough memory")

    monkeypatch.setattr(LLMClient, "chat", fail)
    dialog._test.click()
    pump(app)
    assert dialog._status.text() == "not enough memory" and dialog._test.isEnabled()


def test_closing_the_window_frees_the_model(app, monkeypatch) -> None:
    win = MainWindow(Session(AppSettings()))
    closed = []
    monkeypatch.setattr(win.session.llm, "close", lambda: closed.append(True))
    win.close()
    assert closed


# -- downloads ------------------------------------------------------------------------------


@pytest.fixture
def window(app):
    win = MainWindow(Session(AppSettings()))
    frame = pl.DataFrame({"a": [1.0, 2.0, None, 4.0] * 5, "b": list(range(20)), "c": ["x", "y"] * 10})
    win.session.history = History(Dataset.from_frame(frame, name="t"))
    win.session.recompute_profile()
    win._refresh_all()
    yield win
    win.session.mark_saved()
    win.close()


def test_nothing_is_downloaded_without_asking(app, window, monkeypatch, dialogs) -> None:
    sizes = {"regression/model.safetensors": 6_600_000_000}
    monkeypatch.setattr(backends, "missing_bytes", lambda repo, file, size: sizes.get(file, 0))
    fitted = []
    monkeypatch.setattr(backends.TabFMBackend, "fit", lambda self, X, y, task: fitted.append(task))
    monkeypatch.setattr(backends.TabFMBackend, "predict", lambda self, X: [0.0] * len(X))

    window._apply_command(AIImpute("a", "tabfm"))  # the recorded answer is not "Download"
    pump(app)
    assert "about 6.6 GB" in dialogs.shown[-1] and not fitted
    assert not window.session.history.can_undo()

    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: box.buttons()[0])
    window._apply_command(AIImpute("a", "tabfm"))
    pump(app)
    assert fitted == ["regression"] and window.session.history.can_undo()

    dialogs.shown.clear()
    sizes.clear()  # it is there now
    window._on_undo()
    window._apply_command(AIImpute("a", "tabfm"))
    pump(app)
    assert not dialogs.shown and len(fitted) == 2


def test_what_a_step_has_to_download(window, monkeypatch, tmp_path) -> None:
    asked = []
    for module in (backends, text_clustering):
        monkeypatch.setattr(module, "missing_bytes",
                            lambda repo, file, size: asked.append((repo, file)) or size)
    dataset = window.session.dataset
    assert AIImpute("a", "hgb").download_bytes(dataset) == 0
    assert AIImpute("gone", "tabfm").download_bytes(dataset) == 0
    assert AIImpute("c", "tabfm").download_bytes(dataset) > 6e9
    assert asked == [("google/tabfm-1.0.0-pytorch", "classification/model.safetensors")]
    assert TextClusterCommand("c").download_bytes(dataset) == 470_000_000
    assert asked[-1][0] == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    assert TextClusterCommand("c", model_name=str(tmp_path)).download_bytes(dataset) == 0
