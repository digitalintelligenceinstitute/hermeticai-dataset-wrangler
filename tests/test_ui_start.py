"""Getting to some data, and filtering it without knowing SQL."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QThreadPool, QUrl  # noqa: E402
from PySide6.QtGui import QDragEnterEvent, QDropEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox, QPushButton  # noqa: E402

from dataset_wrangler.core.config import AppSettings, load_settings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.samples import SAMPLE_SURVEY  # noqa: E402
from dataset_wrangler.core.transform.commands import DropColumns  # noqa: E402
from dataset_wrangler.ui.dialogs import FilterDialog  # noqa: E402
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app) -> None:
    for _ in range(3):
        app.processEvents()
        QThreadPool.globalInstance().waitForDone(20000)
        for _ in range(10):
            app.processEvents()


@pytest.fixture
def window(app):
    win = MainWindow(Session(AppSettings()))
    yield win
    win._closing = True
    win.close()


@pytest.fixture
def csv(tmp_path: Path) -> Path:
    path = tmp_path / "people.csv"
    path.write_text("age,city\n20,a\n40,b\n", encoding="utf-8")
    return path


def _transform_menu(window):
    return next(a for a in window.menuBar().actions() if a.text() == "Transform")


# -- the start page ---------------------------------------------------------------------------


def test_one_click_leads_to_data(app, window, dialogs) -> None:
    assert window._pages.currentWidget() is window._start_page
    assert not window._quality_panel.isEnabled() and not _transform_menu(window).isEnabled()
    window._start_page.sample_button.click()
    pump(app)
    assert dialogs.shown == []
    assert window._pages.currentWidget() is window._tabs
    assert window._quality_panel.isEnabled() and _transform_menu(window).isEnabled()
    assert window.session.dataset.row_count() > 100
    # The program's own file is no place to go back to.
    assert window.session.settings.recent_files == [] and not window.session.settings.last_directory


def test_the_sample_is_part_of_the_package() -> None:
    import tomllib

    root = Path(__file__).resolve().parents[1]
    assert SAMPLE_SURVEY.is_relative_to(root / "src" / "dataset_wrangler")
    settings = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    package = root / "src" / "dataset_wrangler"
    shipped = [f for pattern in settings["tool"]["setuptools"]["package-data"]["dataset_wrangler"]
               for f in package.glob(pattern)]
    assert SAMPLE_SURVEY in shipped
    assert '"dataset_wrangler" / "samples"' in (
        root / "packaging" / "dataset_wrangler.spec").read_text("utf-8")


def test_recent_files(app, window, dialogs, tmp_path) -> None:
    paths = []
    for number in range(7):
        path = tmp_path / f"wave & {number}.parquet"
        pl.DataFrame({"x": [number]}).write_parquet(path)
        paths.append(str(path))
        window._open_path(str(path))
        pump(app)
    window._open_recent(paths[3])
    pump(app)
    expected = [paths[3], paths[6], paths[5], paths[4], paths[2]]
    assert load_settings().recent_files == expected
    assert window.session.dataset.collect()["x"].to_list() == [3]
    assert [a.toolTip() for a in window._recent_menu.actions()] == expected

    # The next start offers them, and says so when one is gone.
    again = MainWindow(Session(load_settings()))
    buttons = [b for b in again._start_page.findChildren(QPushButton) if b.objectName() == "example"]
    assert [b.toolTip() for b in buttons] == expected
    Path(expected[0]).unlink()
    buttons[0].click()
    assert expected[0] in dialogs.shown[-1]
    assert load_settings().recent_files == expected[1:]
    assert len(again._recent_menu.actions()) == 4
    again.close()


def _mime(*paths: Path) -> QMimeData:
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in paths])
    return mime


def _drag(target, mime: QMimeData) -> bool:
    event = QDragEnterEvent(QPoint(5, 5), Qt.DropAction.CopyAction, mime,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    event.ignore()
    QApplication.sendEvent(target, event)
    return event.isAccepted()


def test_a_file_can_be_dropped_anywhere(app, window, csv, dialogs) -> None:
    window.show()
    app.processEvents()
    targets = (window, window._start_page, window._filter_input, window._assistant_panel._log,
               window._table_view.viewport())
    assert all(_drag(target, _mime(csv)) for target in targets)
    assert not _drag(window, _mime(csv.with_suffix(".docx")))
    words = QMimeData()
    words.setText("not a file")
    assert not _drag(window._start_page, words)

    mime = _mime(csv.with_suffix(".docx"), csv)
    window.dropEvent(QDropEvent(
        QPointF(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier))
    pump(app)
    assert window.session.dataset.name == "people"

    # Unsaved work is asked about, as with every other way of opening.
    window._apply_command(DropColumns(["age"]))
    pump(app)
    dialogs.answer = QMessageBox.StandardButton.Cancel
    window.dropEvent(QDropEvent(
        QPointF(5, 5), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier))
    pump(app)
    assert window.session.dataset.columns == ["city"]


def test_the_page_survives_a_change_of_language(app, window) -> None:
    window._rebuild()
    assert window._pages.currentWidget() is window._start_page
    assert not _transform_menu(window).isEnabled()


# -- filtering --------------------------------------------------------------------------------


@pytest.fixture
def survey(app, window):
    window.session.settings.ui.confirm_steps = "never"
    n = 24
    window.session.history = History(Dataset.from_frame(pl.DataFrame({
        "Yaş": [18 + 2 * i for i in range(n)],
        "Cinsiyet (K/E)": ["K", "E", "K"] * (n // 3),
        "m1": [1 + i % 5 for i in range(n)],
        "yorum": [f"cevap {i}" for i in range(n)],
    }).with_columns(pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, 24)).alias("gün"))))
    window.session.recompute_profile()
    window._refresh_all()
    return window


def _codes(row) -> list[str]:
    return [row.comparison.itemData(i) for i in range(row.comparison.count())]


def _compare(row, code: str) -> None:
    row.comparison.setCurrentIndex(row.comparison.findData(code))


def test_women_over_30_without_typing_sql(app, survey, monkeypatch) -> None:
    def fill_in(dialog: FilterDialog) -> QDialog.DialogCode:
        first = dialog.rows[0]
        assert first.column.currentText() == "Cinsiyet (K/E)"
        assert not dialog._ok.isEnabled() and "Tick at least one" in dialog._message.text()
        assert [i.text() for i in first.list._items()] == ["K   (16)", "E   (8)"]  # most first
        first.list.set_checked(["K   (16)"])
        second = dialog.add_row("Yaş")
        _compare(second, "more_than")
        assert not dialog._ok.isEnabled()
        second.text.setText("otuz")
        assert '"otuz"' in dialog._message.text()
        second.text.setText("30")
        assert dialog._ok.isEnabled() and not dialog.join.isHidden()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(FilterDialog, "exec", fill_in)
    survey._choose_filter("Cinsiyet (K/E)")
    pump(app)
    written = "\"Cinsiyet (K/E)\" = 'K' AND Yaş > 30"
    assert survey._filter_input.text() == written
    assert [e.command.params() for e in survey.session.history.entries()] == [{"predicate": written}]
    data = survey.session.dataset.collect()
    assert data["Yaş"].min() > 30 and set(data["Cinsiyet (K/E)"]) == {"K"}


def test_the_comparisons_fit_the_column(app, survey) -> None:
    dialog = FilterDialog(survey.session.dataset)
    row = dialog.rows[0]
    assert "one_of" not in _codes(row) and "at_least" in _codes(row)  # 24 different ages
    row.column.setCurrentText("m1")
    assert _codes(row)[0] == "one_of" and row.list.checked() == []  # the answers of a scale
    row.column.setCurrentText("yorum")
    assert "contains" in _codes(row)
    row.column.setCurrentText("gün")
    assert _codes(row)[0] == "on_or_after"
    assert dialog.condition() == "gün >= '2024-01-01'"  # starts with the first day there is
    _compare(row, "blank")
    assert dialog.condition() == "gün IS NULL"


def test_conditions_can_be_taken_out_again(app, survey) -> None:
    dialog = FilterDialog(survey.session.dataset, column="Yaş")
    _compare(dialog.rows[0], "not_blank")
    other = dialog.add_row("m1")
    _compare(other, "blank")
    dialog.join.setCurrentIndex(1)
    assert dialog.condition() == "Yaş IS NOT NULL OR m1 IS NULL"
    assert not other.remove.isHidden()
    other.remove.click()
    assert dialog.condition() == "Yaş IS NOT NULL"
    assert dialog.join.isHidden() and dialog.rows[0].remove.isHidden()


def test_a_typed_filter_is_mended_in_the_box(app, survey, dialogs) -> None:
    survey._filter_input.setText("cinsiyet (k/e) = K")
    survey._apply_filter()
    pump(app)
    assert survey._filter_input.text() == "\"Cinsiyet (K/E)\" = 'K'"
    assert survey.session.dataset.row_count() == 16
    survey._filter_input.setText("Yaş büyük 30")
    survey._apply_filter()
    assert '"büyük"' in dialogs.shown[-1] and "Example" in dialogs.shown[-1]
    assert len(survey.session.history.entries()) == 1


def _type(box, text: str) -> list[str]:
    box.setText(text)
    return box.suggestions()


def test_column_names_are_completed(app, survey) -> None:
    box = survey._filter_input
    assert _type(box, "cin") == ["Cinsiyet (K/E)"]
    assert _type(box, "yo") == ["yorum"]
    assert _type(box, "Yaş > 30 AND cinsiyet (k") == ["Cinsiyet (K/E)"]
    assert _type(box, "Yaş") == []  # complete already
    assert _type(box, 'm1 = 2 and "c') == ["Cinsiyet (K/E)"]
    for text in ("y", "m1 = 'cin", "Yaş > 30 and", "Yaş > 30 "):
        assert _type(box, text) == [], text

    _type(box, "Yaş > 30 AND cinsiyet (k")
    box._insert("Cinsiyet (K/E)")
    assert box.text() == 'Yaş > 30 AND "Cinsiyet (K/E)" '
    _type(box, '"c" = 1')
    box.setCursorPosition(2)
    box.suggestions()
    box._insert("Cinsiyet (K/E)")
    assert box.text() == '"Cinsiyet (K/E)" = 1'


def test_enter_takes_the_suggestion_before_it_filters(app, survey) -> None:
    survey.show()
    box = survey._filter_input
    box.setFocus()
    QTest.keyClicks(box, "yo")
    popup = box._completer.popup()
    assert popup.isVisible()
    QTest.keyClick(popup, Qt.Key.Key_Down)
    QTest.keyClick(popup, Qt.Key.Key_Return)
    app.processEvents()
    assert box.text() == "yorum " and not survey._busy
    assert survey.session.history.entries() == [] and not popup.isVisible()
