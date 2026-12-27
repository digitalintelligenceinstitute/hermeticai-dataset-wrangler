"""Saving work and going on with it, and changing earlier steps, in the window."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QComboBox, QDialog, QMessageBox  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.i18n import set_language, tr  # noqa: E402
from dataset_wrangler.core.project import read_project  # noqa: E402
from dataset_wrangler.core.transform import fields as fields_module  # noqa: E402
from dataset_wrangler.core.transform.base import (  # noqa: E402
    command_from_dict,
    known_command_types,
)
from dataset_wrangler.core.transform.commands import (  # noqa: E402
    CastType,
    DropColumns,
    FilterRows,
    RenameColumns,
)
from dataset_wrangler.core.transform.fields import fields_of, with_values  # noqa: E402
from dataset_wrangler.core.validation import Expectation, ExpectationKind  # noqa: E402
from dataset_wrangler.ui.dialogs import (  # noqa: E402
    ChangeDialog,
    CodebookDialog,
    EditStepDialog,
    ValidationDialog,
)
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402
from dataset_wrangler.ui.widgets import ColumnList  # noqa: E402

Button = QMessageBox.StandardButton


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
def window(app, tmp_path: Path):
    path = tmp_path / "people.parquet"
    pl.DataFrame({"age": [20, 40, 60], "city": ["a", "b", "c"], "x": [1, 2, 3]}).write_parquet(path)
    win = MainWindow(Session(AppSettings()))
    win._open_path(str(path))
    pump(app)
    for command in (FilterRows("age > 30"), DropColumns(["x"]), RenameColumns({"city": "şehir"})):
        win._apply_command(command)
        pump(app)
    yield win
    win._closing = True
    win.close()


# -- going on with yesterday's work -----------------------------------------------------------


def test_closing_and_reopening_brings_everything_back(app, window, dialogs, tmp_path) -> None:
    work = tmp_path / "work.hermetic"
    dialogs.answer, dialogs.file = Button.Save, (str(work.with_suffix("")), "")
    window.show()
    window.close()
    pump(app)
    assert not window.isVisible() and work.exists()

    again = MainWindow(Session(window.session.settings))
    again._start_page.path_chosen.emit(str(work))
    pump(app)
    assert again.session.dataset.columns == ["age", "şehir"]
    assert again._history_panel._list.count() == 4
    assert again.windowTitle().startswith("work") and not again.isWindowModified()
    again._on_undo()
    assert again.session.dataset.columns == ["age", "city"] and again.isWindowModified()
    # From now on, saving asks for nothing.
    dialogs.file = ("", "")
    again._save_work()
    assert read_project(work).applied == 2 and not again.isWindowModified()
    assert again.session.settings.recent_files[0] == str(work)
    assert len(dialogs.shown) == 1  # only the question on closing
    again.close()


def test_saving_the_data_does_not_save_the_work(app, window, dialogs, tmp_path) -> None:
    window.session.save_project(tmp_path / "work.hermetic")
    window._on_undo()
    dialogs.file = (str(tmp_path / "clean.csv"), "")
    window._save_file()
    pump(app)
    assert (tmp_path / "clean.csv").exists() and window.isWindowModified()


def test_data_that_has_moved_can_be_found(app, window, dialogs, tmp_path) -> None:
    work = tmp_path / "work.hermetic"
    window.session.save_project(work)
    (tmp_path / "people.parquet").rename(tmp_path / "renamed.parquet")
    window._open_path(str(work))
    assert "people.parquet" in dialogs.shown[-1] and not window._busy  # not now
    dialogs.answer, dialogs.file = Button.Open, (str(tmp_path / "renamed.parquet"), "")
    window._open_path(str(work))
    pump(app)
    assert window.session.dataset.source_path.name == "renamed.parquet"
    assert len(window.session.history.entries()) == 3 and window.isWindowModified()


def test_what_changed_meanwhile_is_said(app, window, dialogs, tmp_path) -> None:
    work = tmp_path / "work.hermetic"
    window.session.save_project(work)
    pl.DataFrame({"age": [50, 60], "town": ["a", "b"], "x": [1, 2]}).write_parquet(
        tmp_path / "people.parquet")
    window._open_path(str(work))
    pump(app)
    (message,) = dialogs.shown
    assert "has changed" in message and "Step 3" in message and '"city"' in message
    assert window._history_panel._list.count() == 3
    broken = tmp_path / "broken.hermetic"
    broken.write_text("nothing", "utf-8")
    window._open_path(str(broken))
    assert "work file" in dialogs.shown[-1] and len(window.session.history.entries()) == 2


def test_rules_and_descriptions_belong_to_the_work(app, window, monkeypatch) -> None:
    session = window.session
    dialog = ValidationDialog(session)
    count = dialog._table.rowCount()
    dialog.reject()
    assert session.rules is None  # only the suggestion
    dialog = ValidationDialog(session)
    dialog._table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)
    dialog.reject()
    assert len(session.rules) == count - 1
    session.rules.append(Expectation(ExpectationKind.NOT_NULL, "extra"))
    dialog = ValidationDialog(session)
    assert dialog._checked_expectations() == session.rules
    assert dialog._table.rowCount() == count + 1  # the suggestion that was not wanted, unticked

    def describe(dictionary, client, language):
        dictionary.variables[0].description = "Age in years"
        dictionary.variables[0].enriched = True
        return 1

    monkeypatch.setattr("dataset_wrangler.ui.dialogs.codebook_dialog.enrich_dictionary", describe)
    book = CodebookDialog(session)
    book._enrich()
    pump(app)
    assert session.descriptions["age"]["description"] == "Age in years"
    assert "Age in years" in CodebookDialog(session)._preview.toPlainText()


# -- the history panel ------------------------------------------------------------------------


def test_each_step_says_what_it_did(app, window) -> None:
    panel = window._history_panel
    assert panel._list.item(0).text() == "The file as opened" and panel._list.currentRow() == 3
    assert "city → şehir" in panel._details.text()
    panel._list.setCurrentRow(1)
    assert "1 row" in panel._details.text() and panel._go_btn.isEnabled()
    panel._list.setCurrentRow(0)
    assert not panel._change_btn.isEnabled() and not panel._remove_btn.isEnabled()
    panel._go_btn.click()
    assert window.session.dataset.row_count() == 3 and panel._list.currentRow() == 0
    assert not panel._go_btn.isEnabled()
    panel._list.setCurrentRow(2)
    assert not panel._change_btn.isEnabled()  # undone: it can only be redone
    panel._go_btn.click()
    assert window.session.dataset.columns == ["age", "city"]


def test_the_threshold_of_an_old_filter(app, window, monkeypatch) -> None:
    def edit(dialog: EditStepDialog) -> QDialog.DialogCode:
        box = dialog.editors["predicate"].findChildren(type(window._filter_input))[0]
        assert box.text() == "age > 30" and not dialog._ok.isEnabled()
        box.setText("age >")
        assert not dialog._ok.isEnabled() and "too early" in dialog._message.text()
        box.setText("AGE > 50")
        assert dialog._ok.isEnabled() and "age > 50" in dialog._message.text()
        return QDialog.DialogCode.Accepted

    shown = []

    def look(dialog: ChangeDialog) -> QDialog.DialogCode:
        shown.append(dialog)
        return answers.pop()

    monkeypatch.setattr(EditStepDialog, "exec", edit)
    monkeypatch.setattr(ChangeDialog, "exec", look)
    answers = [QDialog.DialogCode.Accepted, QDialog.DialogCode.Rejected]
    panel = window._history_panel
    for rows in (2, 1):  # first declined, then accepted
        panel._list.setCurrentRow(1)
        panel._change_btn.click()
        pump(app)
        assert window.session.dataset.row_count() == rows
    assert window.session.dataset.columns == ["age", "şehir"] and len(shown) == 2
    assert "age > 50" in panel._list.item(1).text()
    window._on_undo()
    assert window.session.dataset.row_count() == 2 and "age > 30" in panel._list.item(1).text()


def test_taking_a_step_out(app, window, dialogs) -> None:
    panel = window._history_panel
    panel._list.setCurrentRow(2)
    panel._remove_btn.click()
    pump(app)
    assert window.session.dataset.columns == ["age", "şehir", "x"] and dialogs.shown == []
    window._history_panel._list.setCurrentRow(1)

    # A later step needs the result of this one.
    window._apply_command(FilterRows("\"şehir\" <> 'b'"))
    pump(app)
    panel._list.setCurrentRow(2)
    panel._remove_btn.click()
    pump(app)
    assert "Step 3" in dialogs.shown[-1] and "Nothing was changed" in dialogs.shown[-1]
    assert len(window.session.history.entries()) == 3


# -- the form for each kind of step -----------------------------------------------------------

FRAME = pl.DataFrame({
    "n": [1, 2, 3, 4], "m": [1.5, 2.5, None, 4.5], "t": ["a b", "c d", None, "e f"],
    "d": ["01.02.2024", "02.02.2024", None, "03.02.2024"], "k": ["evet", "hayır", "evet", None],
})
STEPS = [
    ("ai_impute", {"column": "m", "backend": "hgb", "feature_columns": ["n"], "task": None,
                   "max_train_rows": 4000}),
    ("bin", {"column": "n", "method": "custom", "bins": 4, "breaks": [2, 3.5],
             "labels": ["az, çok az", "orta", "çok"], "into": "g"}),
    ("cast_type", {"column": "d", "to": "string", "strict": False, "decimal": None}),
    ("clean_text", {"column": "t", "operations": ["strip", "lower"], "turkish": True}),
    ("code_answers", {"columns": ["k"], "codes": {"evet": 1, "hayır": 0}, "suffix": ""}),
    ("drop_columns", {"columns": ["t", "k"]}),
    ("drop_duplicate_rows", {"subset": None, "keep": "last"}),
    ("drop_missing", {"axis": "rows", "columns": ["m"]}),
    ("fill_missing", {"column": "m", "strategy": "constant", "value": 0}),
    ("fill_missing", {"column": "t", "strategy": "constant", "value": "yok"}),
    ("filter_rows", {"predicate": "n > 1"}),
    ("group_by_aggregate", {"by": ["k"], "aggregations": [{"column": "n", "func": "mean"}]}),
    ("handle_outliers", {"column": "n", "method": "iqr", "action": "flag", "k": 1.5,
                         "z_threshold": 3.0, "contamination": "auto"}),
    ("label_encode", {"column": "k", "into": None}),
    ("mark_missing", {"columns": ["n"], "codes": [4, "yok"]}),
    ("merge_columns", {"columns": ["t", "k"], "into": "tk", "separator": " ",
                       "drop_originals": False}),
    ("normalize", {"column": "n", "feature_range": [0.0, 1.0], "into": "n01"}),
    ("numeric_to_datetime", {"column": "n", "source": "excel_serial", "as_date": True}),
    ("one_hot_encode", {"column": "k", "drop_first": False, "separator": "_"}),
    ("parse_dates", {"column": "d", "fmt": None, "as_date": True, "dayfirst": True}),
    ("pivot", {"index": ["t"], "on": "k", "values": "n", "aggregate": "first"}),
    ("rank", {"column": "n", "method": "dense", "descending": True, "into": None}),
    ("remap_values", {"column": "k", "mapping": {"evet": "E", "hayır": None}}),
    ("rename_columns", {"mapping": {"k": "yanıt"}}),
    ("replace_regex", {"column": "t", "pattern": r"\s+", "replacement": "", "all": True}),
    ("reverse_code", {"columns": ["n"], "low": 1, "high": 4, "suffix": "_r"}),
    ("scale_score", {"columns": ["n", "m"], "into": "s", "method": "mean", "min_valid": 1}),
    ("sort_rows", {"by": ["m", "n"], "descending": True}),
    ("split_column", {"column": "t", "delimiter": " ", "into": ["t1", "t2"],
                      "drop_original": True}),
    ("standardize", {"column": "n", "into": None}),
    ("text_cluster", {"column": "t", "min_cluster_size": 5, "model_name": "m",
                      "labels": {0: "x"}, "labels_for": "abc", "into": "tema"}),
    ("unpivot", {"index": ["n"], "on": ["t", "k"], "variable_name": "v", "value_name": "w"}),
]


def _form(op: str, params: dict) -> EditStepDialog:
    command = command_from_dict({"op": op, "params": params})
    return EditStepDialog(Dataset.from_frame(FRAME), command)


def test_every_kind_of_step_has_a_form() -> None:
    assert {op for op, _ in STEPS} == set(known_command_types())


@pytest.mark.parametrize(("op", "params"), STEPS, ids=[op for op, _ in STEPS])
def test_a_form_nobody_touched_changes_nothing(app, op: str, params: dict) -> None:
    dialog = _form(op, params)
    assert dialog.editors
    assert dialog.command().params() == dialog._command.params()
    assert not dialog._ok.isEnabled() and dialog._message.text() == tr("revise.same")


def test_forms_speak_the_language_of_the_user(app) -> None:
    for language in ("en", "tr"):
        set_language(language)
        for op, params in STEPS:
            for field in fields_of(command_from_dict({"op": op, "params": params})):
                assert tr(f"param.{field.name}") != f"param.{field.name}", field.name
                for code in field.choices:
                    assert code in ",." or tr(f"term.{code}") != f"term.{code}", code


def test_values_can_be_changed_and_checked(app) -> None:
    dialog = _form("handle_outliers", STEPS[12][1])
    dialog.editors["k"].setText("2,5")
    assert dialog.command().params()["k"] == 2.5 and dialog._ok.isEnabled()
    dialog.editors["k"].setText("çok")
    assert '"çok"' in dialog._message.text() and not dialog._ok.isEnabled()

    dialog = _form("remap_values", {"column": "k", "mapping": {"evet": "E", "hayır": None}})
    table = dialog.editors["mapping"]
    table.item(0, 1).setText("")
    table.item(1, 1).setText("H")
    assert dialog.command().params()["mapping"] == {"evet": None, "hayır": "H"}

    dialog = _form("code_answers", STEPS[4][1])
    dialog.editors["codes"].item(1, 1).setText("2")
    assert dialog.command().params()["codes"] == {"evet": 1, "hayır": 2}
    dialog.editors["codes"].item(1, 1).setText("")
    assert not dialog._ok.isEnabled()

    dialog = _form("sort_rows", {"by": ["m", "n"], "descending": True})
    columns = dialog.editors["by"]
    assert isinstance(columns, ColumnList)
    assert dialog.command().params()["by"] == ["m", "n"]  # in this order
    columns.set_checked([])
    assert "missing" in dialog._message.text()


def test_what_was_worked_out_for_a_column_does_not_move_to_another(app) -> None:
    command = CastType("m", "float", decimal=",")
    assert with_values(command, {"column": "t"}).decimal is None
    assert with_values(command, {"strict": True}).decimal == ","
    assert with_values(command, {"column": "t", "decimal": "."}).decimal == "."
    themes = command_from_dict({"op": "text_cluster", "params": dict(STEPS[30][1])})
    moved = with_values(themes, {"column": "k", "min_cluster_size": 5})
    assert moved.labels is None and moved.labels_for is None
    dialog = _form("cast_type", {"column": "m", "to": "float", "strict": False, "decimal": ","})
    assert isinstance(dialog.editors["column"], QComboBox)
    dialog.editors["column"].setCurrentText("t")
    assert dialog.command().decimal is None


def test_every_setting_is_described_or_left_alone_on_purpose() -> None:
    left_alone = {"aggregations", "contamination", "feature_range", "labels_for", "model_name"}
    for op, params in STEPS:
        for name in params:
            described = (op, name) in fields_module._IN_ONE_STEP or name in fields_module._ANYWHERE
            assert described or name in left_alone, (op, name)
