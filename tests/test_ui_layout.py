"""The window must fit a laptop screen, show every row, and come back as it was left."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QScrollArea  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.i18n import set_language  # noqa: E402
from dataset_wrangler.core.llm import is_local_address  # noqa: E402
from dataset_wrangler.core.transform.commands import FilterRows  # noqa: E402
from dataset_wrangler.ui import theme  # noqa: E402
from dataset_wrangler.ui.dialogs import ImportDialog, SettingsDialog  # noqa: E402
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.models import PolarsTableModel  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app) -> None:
    for _ in range(5):
        QThreadPool.globalInstance().waitForDone(20000)
        for _ in range(10):
            app.processEvents()


@pytest.fixture
def turkish(tmp_path: Path) -> Path:
    path = tmp_path / "anket.csv"
    path.write_bytes("ad;şehir;boy\nAyşe;İzmir;1,65\nIşıl;Ağrı;1,7\n".encode("cp1254"))
    return path


@pytest.mark.parametrize("language", ["en", "tr"])
def test_window_fits_a_laptop_screen(app, language: str) -> None:
    settings = AppSettings()
    settings.ui.language = language
    theme.apply_theme(app, "dark", "medium")
    win = MainWindow(Session(settings))
    win.show()
    app.processEvents()
    # 1366 × 768 minus the taskbar and the title bar.
    assert win.minimumSizeHint().height() <= 690
    assert win.minimumSizeHint().width() <= 1300
    win.resize(1366, 690)
    app.processEvents()
    win._tabs.setCurrentWidget(win._viz_panel)
    app.processEvents()
    assert win._viz_panel._empty.height() > 250  # room for a chart
    scroll = win._quality_panel.findChild(QScrollArea)
    assert scroll.horizontalScrollBar().maximum() == 0  # every tool is fully visible
    win.close()
    app.setStyleSheet("")


def test_table_reaches_the_last_row(app) -> None:
    frame = pl.DataFrame({"n": range(2_500), "t": [f"r{i}" for i in range(2_500)]})
    model = PolarsTableModel()
    model.set_dataset(Dataset.from_frame(frame), frame.height, 500)
    assert model.rowCount() == 2_500
    assert model.data(model.index(499, 0)) == "499"

    changed = []
    model.dataChanged.connect(lambda top, bottom: changed.append((top.row(), bottom.row())))
    assert model.data(model.index(2_499, 1)) == "…"  # on its way
    pump(app)
    assert changed == [(2_000, 2_499)]
    assert model.data(model.index(2_499, 1)) == "r2499"


def test_pages_of_a_previous_dataset_are_not_shown(app) -> None:
    model = PolarsTableModel()
    old = pl.DataFrame({"n": range(1_000)})
    model.set_dataset(Dataset.from_frame(old), 1_000, 100)
    model.data(model.index(950, 0))
    model.set_dataset(Dataset.from_frame(old.select(-pl.col("n"))), 1_000, 100)
    model.data(model.index(950, 0))
    pump(app)
    assert model.data(model.index(950, 0)) == "-950"


def test_import_dialog_starts_with_the_right_settings(app, turkish: Path) -> None:
    dialog = ImportDialog(turkish)
    assert dialog.options() == {
        "skip_rows": 0, "has_header": True, "separator": ";", "encoding": "cp1254",
        "decimal_comma": True, "truncate_ragged_lines": False,
    }
    assert dialog._model.data(dialog._model.index(0, 1)) == "İzmir"
    assert dialog._message.text() == ""

    dialog._separator.setCurrentIndex(dialog._separator.findData("|"))
    dialog._refresh()
    assert "Only one column" in dialog._message.text()
    dialog._separator.setCurrentIndex(dialog._separator.findData(","))  # cuts "1,65" in two
    dialog._refresh()
    assert "more cells than the header" in dialog._message.text()
    dialog._separator.setCurrentIndex(dialog._separator.findData(";"))
    dialog._encoding.setCurrentIndex(0)
    dialog._refresh()
    assert "character set" in dialog._message.text()


def test_opening_goes_through_the_import_dialog(app, turkish: Path, dialogs, monkeypatch) -> None:
    monkeypatch.setattr(ImportDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
    win = MainWindow(Session(AppSettings()))
    dialogs.file = (str(turkish), "")
    win._open_file()
    pump(app)
    assert win.session.dataset.collect().rows()[0] == ("Ayşe", "İzmir", 1.65)
    assert win._size_label.text() == "2 rows × 3 columns"
    win.close()


def test_a_damaged_workbook_is_reported_before_the_dialog(app, tmp_path, dialogs) -> None:
    broken = tmp_path / "x.xlsx"
    broken.write_text("no")
    dialogs.file = (str(broken), "")
    win = MainWindow(Session(AppSettings()))
    win._open_file()
    assert len(dialogs.shown) == 1 and win.session.dataset is None
    win.close()


def test_changing_the_language_keeps_the_open_work(app, turkish: Path, monkeypatch) -> None:
    def choose_turkish(dialog: SettingsDialog) -> int:
        dialog._language.setCurrentIndex(dialog._language.findData("tr"))
        return QDialog.DialogCode.Accepted

    win = MainWindow(Session(AppSettings()))
    win._load_file(str(turkish))
    pump(app)
    win._apply_command(FilterRows("boy > 1.66"))
    pump(app)
    monkeypatch.setattr(SettingsDialog, "exec", choose_turkish)
    win._open_settings()
    app.processEvents()
    assert win.menuBar().actions()[0].text() == "Dosya"
    assert [d.windowTitle() for d in win._docks][1] == "Profil"
    assert win._table_model.rowCount() == 1
    assert win._history_panel._list.count() == 1
    win._on_undo()
    assert win._table_model.rowCount() == 2
    win.close()
    set_language("en")


def test_layout_is_remembered_in_either_language(app) -> None:
    settings = AppSettings()
    win = MainWindow(Session(settings))
    win.show()
    win._docks[0].hide()
    win.close()
    settings.ui.language = "tr"
    again = MainWindow(Session(settings))
    again.show()
    assert not again._docks[0].isVisible()
    again._reset_layout()
    assert again._docks[0].isVisible()
    again.close()


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://127.0.0.1:1234/v1", True), ("http://localhost:11434/v1", True),
        ("http://[::1]:1234/v1", True), ("http://192.168.1.5:1234/v1", False),
        ("https://api.example.com/v1", False), ("http://localhost.example.com", False),
    ],
)
def test_addresses_outside_this_computer_are_recognised(url: str, local: bool) -> None:
    assert is_local_address(url) is local
