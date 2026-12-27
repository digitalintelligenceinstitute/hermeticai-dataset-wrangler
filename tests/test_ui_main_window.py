"""Opening, changing, saving and closing must never lose work or leave the window stuck."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from dataset_wrangler.core.config import AppSettings, load_settings  # noqa: E402
from dataset_wrangler.core.io import read_dataset  # noqa: E402
from dataset_wrangler.core.llm.assistant import AssistantReply, ProposedCommand  # noqa: E402
from dataset_wrangler.core.transform.commands import (  # noqa: E402
    DropColumns,
    FilterRows,
    RenameColumns,
)
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.panels.assistant_panel import ProposalCard  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402

Button = QMessageBox.StandardButton


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app) -> None:
    QThreadPool.globalInstance().waitForDone(20000)
    for _ in range(20):
        app.processEvents()


@pytest.fixture
def window(app, tmp_path: Path, dialogs):
    path = tmp_path / "people.csv"
    pl.DataFrame({"age": [20, 40, 60], "city": ["a", "b", "c"]}).write_csv(path)
    win = MainWindow(Session(AppSettings()))
    win._load_file(str(path))
    pump(app)
    assert dialogs.shown == []
    yield win
    dialogs.answer = Button.Discard
    win.close()


def rows_shown(win: MainWindow) -> int:
    return win._table_model.rowCount()


# -- a step that does not fit ---------------------------------------------------------------


def test_a_filter_typo_is_reported_and_leaves_no_trace(app, window, dialogs) -> None:
    window._filter_input.setText("agee > 30")
    window._apply_filter()
    pump(app)
    (message,) = dialogs.shown
    assert "agee" in message and 'Did you mean "age"' in message and "plan" not in message
    assert window.session.history.entries() == []

    # The next, correct step works.
    window._filter_input.setText("age > 30")
    window._apply_filter()
    pump(app)
    assert rows_shown(window) == 2
    assert window._history_panel._undo_btn.isEnabled()


def test_assistant_says_applied_only_when_it_was(app, window) -> None:
    panel = window._assistant_panel
    panel._on_reply("q", AssistantReply("", [
        ProposedCommand(DropColumns(["nope"])), ProposedCommand(DropColumns(["city"])),
    ], skipped=["fly_to_moon"]))
    assert "fly_to_moon" in panel._log.toPlainText()
    bad, good = (panel._cards_layout.itemAt(i).widget() for i in range(2))

    bad._on_apply()
    pump(app)
    assert "Applied:" not in panel._log.toPlainText()
    assert "nope" in panel._log.toPlainText()
    assert bad.isEnabled()  # can be tried again or rejected

    good._on_apply()
    pump(app)
    assert "Applied:" in panel._log.toPlainText()
    assert window.session.dataset.columns == ["age"]


def test_a_second_step_is_refused_while_one_is_running(app, window, dialogs) -> None:
    window._apply_command(DropColumns(["city"]))
    window._apply_command(DropColumns(["age"]))
    assert len(dialogs.shown) == 1
    pump(app)
    assert window.session.dataset.columns == ["age"]


def test_undo_and_redo_do_not_wait_for_a_worker(app, window) -> None:
    window._apply_command(FilterRows("age > 30"))
    pump(app)
    window._on_undo()
    assert not window._busy and rows_shown(window) == 3
    assert window.session.profile.overview.n_rows == 3
    window._on_redo()
    assert not window._busy and rows_shown(window) == 2


# -- opening --------------------------------------------------------------------------------


def test_a_file_that_cannot_be_opened_leaves_the_open_one_alone(
    app, window, dialogs, tmp_path: Path
) -> None:
    window._apply_command(FilterRows("age > 30"))
    pump(app)
    broken = tmp_path / "broken.xlsx"
    broken.write_text("not a workbook")
    window._load_file(str(broken))
    pump(app)
    assert len(dialogs.shown) == 1
    assert window.session.dataset.name == "people"
    assert len(window.session.history.entries()) == 1
    assert rows_shown(window) == 2


def test_opening_another_file_asks_about_unsaved_steps(
    app, window, dialogs, tmp_path: Path
) -> None:
    other = tmp_path / "other.csv"
    other.write_text("x\n1\n")
    dialogs.file = (str(other), "")
    window._apply_command(FilterRows("age > 30"))
    pump(app)

    dialogs.answer = Button.Cancel
    window._open_file()
    pump(app)
    assert window.session.dataset.name == "people" and len(dialogs.shown) == 1

    dialogs.answer = Button.Discard
    window._assistant_panel._on_reply("q", AssistantReply("hi", [ProposedCommand(DropColumns(["age"]))]))
    window._open_file()
    pump(app)
    assert window.session.dataset.name == "other"
    # Suggestions about the previous file are gone.
    assert window._assistant_panel.findChildren(ProposalCard) == [] or (
        window._assistant_panel._cards_layout.count() == 1
    )
    assert load_settings().last_directory == str(tmp_path)  # remembered for the next session


def test_text_after_thousands_of_numbers_does_not_stop_a_file_from_opening(
    app, window, tmp_path: Path
) -> None:
    late = tmp_path / "late.csv"
    late.write_text("code\n" + "1\n" * 12_000 + "unknown\n")
    window._load_file(str(late))
    pump(app)
    assert window.session.dataset.name == "late"
    assert window.session.dataset.schema["code"] == pl.String


# -- saving and closing -----------------------------------------------------------------------


def test_saving_without_an_extension_uses_the_chosen_format(
    app, window, dialogs, tmp_path: Path
) -> None:
    dialogs.file = (str(tmp_path / "result"), "Microsoft Excel (*.xlsx)")
    window._apply_command(FilterRows("age > 30"))
    pump(app)
    assert window.isWindowModified()
    window._save_file()
    pump(app)
    assert dialogs.shown == []
    assert read_dataset(tmp_path / "result.xlsx").collect().height == 2
    assert not window.isWindowModified()


def test_overwriting_a_file_the_dialog_did_not_ask_about(
    app, window, dialogs, tmp_path: Path
) -> None:
    taken = tmp_path / "result.csv"
    taken.write_text("precious")
    dialogs.file = (str(tmp_path / "result"), "Delimited text (*.csv *.tsv *.txt)")
    dialogs.answer = Button.No
    window._save_file()
    pump(app)
    assert taken.read_text() == "precious"


def test_saving_over_the_source_file_works(app, window, dialogs, tmp_path: Path) -> None:
    source = tmp_path / "people.csv"
    dialogs.file = (str(source), "")
    window._apply_command(FilterRows("age > 30"))
    pump(app)
    window._save_file()
    pump(app)
    assert dialogs.shown == []
    assert pl.read_csv(source).height == 2
    assert [p.name for p in tmp_path.iterdir()] == ["people.csv"]  # no leftovers


def test_closing_asks_about_unsaved_steps(app, window, dialogs, tmp_path: Path) -> None:
    window.show()
    window._apply_command(RenameColumns({"age": "yaş"}))
    pump(app)

    dialogs.answer = Button.Cancel
    assert window.close() is False and window.isVisible()

    dialogs.answer = Button.Save
    dialogs.file = (str(tmp_path / "kept.csv"), "")
    window.close()
    pump(app)
    assert not window.isVisible()
    assert pl.read_csv(tmp_path / "kept.csv").columns == ["yaş", "city"]


def test_closing_without_changes_does_not_ask(app, window, dialogs) -> None:
    window.show()
    window.close()
    assert dialogs.shown == [] and not window.isVisible()
