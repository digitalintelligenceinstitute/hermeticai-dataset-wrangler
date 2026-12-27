"""Finding a column, its heading with the menu, and the names of new columns."""

from __future__ import annotations

import polars as pl
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, Qt, QThreadPool  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.i18n import set_language  # noqa: E402
from dataset_wrangler.core.transform.commands import RenameColumns  # noqa: E402
from dataset_wrangler.ui.dialogs import CodeAnswersDialog, ReverseDialog  # noqa: E402
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402
from dataset_wrangler.ui.widgets import free_name  # noqa: E402
from dataset_wrangler.ui.widgets.column_finder import matching_columns  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    settings = AppSettings()
    settings.ui.confirm_steps = "never"
    win = MainWindow(Session(settings))
    win.resize(1200, 690)
    win.show()
    yield win
    win.session.mark_saved()
    win.close()


def show(app, win, dataset: Dataset) -> None:
    win.session.history = History(dataset)
    win.session.recompute_profile()
    win._refresh_all()
    app.processEvents()


def wide(columns: int = 300) -> Dataset:
    return Dataset.from_frame(
        pl.DataFrame({f"q{i}": [1, 2] for i in range(1, columns + 1)}),
        variable_labels={"q7": "Yaşadığınız şehir"},
    )


def on_screen(win, column: str) -> bool:
    header = win._header
    section = win._table_model.section_of(column)
    left = header.sectionViewportPosition(section)
    return left >= 0 and left + header.sectionSize(section) <= header.viewport().width()


def test_best_match_comes_first() -> None:
    columns = ["faq2", "q21", "Q2", "İl", "ılıca"]
    assert matching_columns("q2", columns, {}) == ["Q2", "q21", "faq2"]
    assert matching_columns("IL", columns, {}) == ["İl", "ılıca"]  # dots do not matter
    assert matching_columns("sehir", columns, {"q21": "Yaşadığınız şehir"}) == ["q21"]
    assert matching_columns(" ", columns, {}) == []


def test_ctrl_f_brings_a_column_of_a_wide_table_into_view(app, window) -> None:
    show(app, window, wide())
    assert not on_screen(window, "q214")
    window._find_column()
    QTest.keyClicks(window._finder.input, "q214")
    assert on_screen(window, "q214")
    window._finder.input.setText("q21")  # q21, q210 … q219
    assert on_screen(window, "q21") and window._finder._count.text() == "1 / 11"
    QTest.keyClick(window._finder.input, Qt.Key.Key_Return)
    assert on_screen(window, "q210")
    QTest.keyClick(window._finder.input, Qt.Key.Key_Return, Qt.KeyboardModifier.ShiftModifier)
    assert on_screen(window, "q21")
    window._finder.input.setText("nothing")
    assert window._finder._count.text() == "no such column"


def test_a_click_in_the_profile_shows_the_column(app, window) -> None:
    show(app, window, wide())
    window._tabs.setCurrentIndex(1)
    window._profile_panel._table.cellClicked.emit(249, 3)
    assert on_screen(window, "q250") and window._tabs.currentIndex() == 0


def test_heading_shows_everyday_words_and_the_details_on_hover(app, window) -> None:
    set_language("tr")
    show(app, window, wide(8))
    model, across = window._table_model, Qt.Orientation.Horizontal
    assert model.headerData(6, across) == "q7\ntam sayı"
    tip = model.headerData(6, across, Qt.ItemDataRole.ToolTipRole)
    assert all(part in tip for part in ("<b>q7</b>", "Yaşadığınız şehir", "tam sayı (Int64)"))
    kind = window._profile_panel._table.item(6, 1)
    assert kind.text() == "tam sayı" and "Int64" in kind.toolTip()


def test_the_arrow_in_a_heading_opens_the_menu(app, window) -> None:
    show(app, window, wide(5))
    header, asked = window._header, []
    header.menu_requested.disconnect()
    header.menu_requested.connect(lambda section, _pos: asked.append(section))
    left, width = header.sectionViewportPosition(2), header.sectionSize(2)
    middle = header.height() // 2
    left_button = Qt.MouseButton.LeftButton
    QTest.mouseClick(header.viewport(), left_button, pos=QPoint(left + width - 16, middle))
    assert asked == [2]
    QTest.mouseClick(header.viewport(), left_button, pos=QPoint(left + 12, middle))
    assert asked == [2]  # the name selects the column as before
    assert window._table_view.selectionModel().isColumnSelected(2)


def test_widths_suit_the_names_and_the_users_choice_stays(app, window) -> None:
    show(app, window, Dataset.from_frame(pl.DataFrame({
        "a": [1], "respondent_id": [1], "a very long question " * 6: ["x"], "note": ["word " * 40],
    })))
    header = window._header
    widths = [header.sectionSize(i) for i in range(4)]
    assert widths[0] == 90 and 90 < widths[1] < 220 and widths[2] == widths[3] == 220
    header.resizeSection(0, 150)
    window._apply_command(RenameColumns({"note": "notes"}))
    QThreadPool.globalInstance().waitForDone(5000)
    for _ in range(20):
        app.processEvents()
    assert window._table_model.column_name(3) == "notes"
    assert header.sectionSize(0) == 150


# -- names of new columns -------------------------------------------------------------------


def test_free_name() -> None:
    assert free_name("a", ["b"]) == "a"
    assert free_name("a", ["a", "a_2"]) == "a_3"


def test_names_of_new_columns_can_be_changed_before_they_are_made(app, window) -> None:
    show(app, window, Dataset.from_frame(pl.DataFrame({
        "text": ["x", "y"], "text_theme": ["", ""], "n": [1, 2],
    })))
    panel, emitted = window._quality_panel, []
    panel.command_approved.disconnect()
    panel.command_approved.connect(emitted.append)
    panel._tc_column.setCurrentText("text")
    assert panel._tc_into.text() == "text_theme_2"  # the first one is taken
    panel._tc_into.clear()
    QTest.keyClicks(panel._tc_into, "topic")
    panel._run_textcluster()
    assert emitted[-1].into == "topic"

    panel._enc_column.setCurrentText("n")
    panel._enc_op.setCurrentIndex(4)
    assert panel._enc_into.text() == "n_norm"
    panel._enc_into.clear()
    QTest.keyClicks(panel._enc_into, "text")
    panel._apply_encode()
    assert len(emitted) == 1 and '"text"' in panel._enc_hint.text()  # would overwrite a column


@pytest.mark.parametrize(("dialog", "column", "ending"), [
    (ReverseDialog, "m1", "_r"), (CodeAnswersDialog, "word", "_num"),
])
def test_survey_columns_get_an_ending_of_choice(app, dialog, column, ending) -> None:
    form = dialog(Dataset.from_frame(pl.DataFrame({
        "m1": [1, 5], "m1_x": [0, 0], "word": ["Yes", "No"], "word_x": ["", ""],
    })))
    form._columns.set_checked([column])
    if dialog is CodeAnswersDialog:
        form._table.item(0, 1).setText("1")
    assert form.problem() == "" and form.commands()[0].suffix == ending
    form._keep.ending.setText("_x")
    assert f"{column}_x" in form.problem()
    form._keep.ending.setText("")
    assert form.problem()
    form._keep.keep.setChecked(False)  # replaces the original
    assert form.problem() == "" and form.commands()[0].suffix == ""
