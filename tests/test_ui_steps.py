"""Column menu, forms, survey tools, previews and saved pipelines, driven through the window."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt, QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMenu  # noqa: E402

from dataset_wrangler.core.config import AppSettings, load_settings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.transform.commands import CastType, FilterRows, SortRows  # noqa: E402
from dataset_wrangler.core.validation import expectations_to_yaml  # noqa: E402
from dataset_wrangler.core.validation.models import Expectation, ExpectationKind  # noqa: E402
from dataset_wrangler.ui.column_menu import build_column_menu  # noqa: E402
from dataset_wrangler.ui.dialogs import (  # noqa: E402
    ChangeDialog,
    CodeAnswersDialog,
    GroupByDialog,
    MergeDialog,
    MissingCodesDialog,
    PivotDialog,
    ReverseDialog,
    ScaleDialog,
    SplitDialog,
    UnpivotDialog,
    ValidationDialog,
)
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def pump(app) -> None:
    QThreadPool.globalInstance().waitForDone(20000)
    for _ in range(20):
        app.processEvents()


@pytest.fixture
def data() -> Dataset:
    return Dataset.from_frame(pl.DataFrame({
        "no": [1, 2, 3, 4, 5, 6],
        "yer": ["Ankara, Çankaya", "İzmir, Konak", "İzmir, Urla", "Bursa, Nilüfer", None,
                "Ankara, Etimesgut"],
        "m1": [1, 2, 4, 5, 3, 99],
        "m2": [1, 2, 5, 5, 3, 2],
        "m3": [5, 4, 2, 1, 3, 4],
        "s1": ["Bazen", "Her zaman", "Nadiren", "Bazen", None, "Hiçbir zaman"],
        "gelir": [100.0, 200.0, None, 400.0, 500.0, 600.0],
    }), name="anket")


@pytest.fixture
def window(app, data):
    win = MainWindow(Session(AppSettings()))
    win.session.history = History(data)
    win.session.recompute_profile()
    win._refresh_all()
    yield win
    win.close()


def _column(win: MainWindow, name: str) -> list:
    return win.session.dataset.collect().get_column(name).to_list()


# -- preview --------------------------------------------------------------------------------


def test_declining_the_preview_changes_nothing(app, window, monkeypatch) -> None:
    seen = []

    def decline(dialog: ChangeDialog) -> int:
        seen.append(dialog)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ChangeDialog, "exec", decline)
    window._apply_command(FilterRows("no > 4"))
    pump(app)
    assert len(seen) == 1 and window.session.history.entries() == []
    text = " ".join(label.text() for label in seen[0].findChildren(type(window._size_label)))
    assert "4 rows are deleted, 2 remain" in text


def test_asking_less_only_shows_steps_that_lose_data(app, window, monkeypatch) -> None:
    seen = []

    def accept(dialog: ChangeDialog) -> int:
        seen.append(dialog)
        dialog._fewer.setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(ChangeDialog, "exec", accept)
    window._apply_command(SortRows(["gelir"], descending=True))
    pump(app)
    assert load_settings().ui.confirm_steps == "loss"
    window._apply_command(SortRows(["no"]))
    pump(app)
    assert len(seen) == 1
    window._apply_command(CastType("yer", "int"))  # every place name would be lost
    pump(app)
    assert len(seen) == 2


def test_steps_from_a_file_are_shown_even_if_nothing_else_is(
    app, window, dialogs, monkeypatch, tmp_path
) -> None:
    seen = []

    def decline(dialog: ChangeDialog) -> int:
        seen.append(dialog)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(ChangeDialog, "exec", decline)
    window.session.settings.ui.confirm_steps = "never"
    window._apply_command(FilterRows("no > 4"))
    window_steps = window.session.history.entries
    pump(app)
    assert seen == [] and len(window_steps()) == 1
    path = tmp_path / "x.yaml"
    path.write_text("pipeline: {steps: [{op: sort_rows, params: {by: ['no']}}]}", "utf-8")
    dialogs.file = (str(path), "")
    window._load_pipeline()
    pump(app)
    assert len(seen) == 1 and len(window_steps()) == 1


# -- column menu ----------------------------------------------------------------------------


def _choose(menu: QMenu, *path: str) -> None:
    # Not through QAction.menu(): PySide drops the submenu together with that wrapper.
    for text in path[:-1]:
        menu = next(m for m in menu.findChildren(QMenu) if m.title() == text)
    next(a for a in menu.actions() if a.text() == path[-1]).trigger()


def test_column_menu(app, window, dialogs) -> None:
    applied = []

    def menu(column: str) -> QMenu:
        return build_column_menu(
            window.session, column, applied.append, window._use_in_filter, window)

    dialogs.text = "yaş 'grubu'"
    _choose(menu("no"), "Rename…")
    _choose(menu("no"), "Delete column")
    _choose(menu("no"), "Change type", "float")
    _choose(menu("gelir"), "Fill blanks", "median")
    dialogs.text = "0"
    _choose(menu("gelir"), "Fill blanks", "Fixed value…")
    _choose(menu("gelir"), "Sort descending")
    dialogs.text = None
    _choose(menu("no"), "Rename…")  # cancelled
    assert [c.type_name for c in applied] == [
        "rename_columns", "drop_columns", "cast_type", "fill_missing", "fill_missing", "sort_rows"]
    assert applied[0].mapping == {"no": "yaş 'grubu'"}

    fill = next(a for a in menu("no").actions() if a.text().startswith("Fill blanks"))
    assert not fill.isEnabled()  # nothing is missing there
    _choose(menu('no'), "Use in the filter")
    assert window._filter_input.text() == '"no" '


# -- forms ----------------------------------------------------------------------------------


def test_split_form_suggests_everything(app, data) -> None:
    form = SplitDialog(data)
    assert form._column.currentText() == "yer" and form._delimiter.text() == ", "
    form._names.setText("il, ilçe")
    (command,) = form.commands()
    assert command.apply(data).collect().select("il", "ilçe").row(0) == ("Ankara", "Çankaya")
    assert form._message.text() == ""
    form._names.setText("il")
    assert "2 parts" in form._message.text() and form._ok.isEnabled()
    form._names.setText("no, x")
    assert "already a column" in form._message.text() and not form._ok.isEnabled()


def test_merge_form(app, data) -> None:
    form = MergeDialog(data)
    assert not form._ok.isEnabled()
    form._columns.set_checked(["no", "s1"])
    form._into.setText("birlikte")
    (command,) = form.commands()
    assert form._ok.isEnabled()
    assert command.apply(data).collect()["birlikte"][0] == "1 Bazen"


def test_group_form_skips_sums_of_text(app, data) -> None:
    form = GroupByDialog(data)
    form._by.set_checked(["s1"])
    form._values.set_checked(["gelir", "yer"])
    form._funcs.set_checked(["sum", "count"])
    (command,) = form.commands()
    assert [(a["column"], a["func"]) for a in command.aggregations] == [
        ("yer", "count"), ("gelir", "sum"), ("gelir", "count")]
    assert command.apply(data).collect().filter(pl.col("s1") == "Bazen")["gelir_sum"][0] == 500


def test_pivot_and_unpivot_forms(app, data) -> None:
    long = UnpivotDialog(data)
    long._index.set_checked(["no"])
    long._on.set_checked(["m1", "m2", "m3"])
    (melt,) = long.commands()
    stacked = melt.apply(data)
    assert stacked.collect().height == 18

    wide = PivotDialog(stacked)
    assert wide._ok.isEnabled()
    (pivot,) = wide.commands()
    assert pivot.apply(stacked).collect().equals(data.collect().select("no", "m1", "m2", "m3"))


# -- survey ---------------------------------------------------------------------------------


def test_missing_codes_form_offers_what_it_found(app, data) -> None:
    form = MissingCodesDialog(data)
    form._use((99,), ["m1"])
    (command,) = form.commands()
    assert command.params() == {"columns": ["m1"], "codes": [99]}
    form._codes.setText("99; -1,5; yok; nan")
    assert form.commands()[0].codes == [99, -1.5, "yok", "nan"]


def test_answers_form_knows_common_scales(app, data) -> None:
    form = CodeAnswersDialog(data)
    form._columns.set_checked(["s1"])
    assert form._codes() == {"Hiçbir zaman": 1, "Nadiren": 2, "Bazen": 3, "Her zaman": 4}
    form._flip()
    assert form._codes()["Her zaman"] == 1
    form._table.item(0, 1).setText("")
    assert "1 answer(s) without a number" in form._message.text()
    form._columns.set_checked(["yer"])  # unknown answers get no made-up order
    assert form._codes() == {} and not form._ok.isEnabled()


def test_reverse_form_reads_the_scale_from_the_data(app, data) -> None:
    form = ReverseDialog(data)
    form._columns.set_checked(["m3"])
    assert (form._ends.low.value(), form._ends.high.value()) == (1, 5)
    assert form.commands()[0].params()["suffix"] == "_r"
    form._columns.set_checked(["m1"])  # 1–5 and one 99
    assert (form._ends.low.value(), form._ends.high.value()) == (1, 5)
    assert "m1 (99)" in form._message.text()
    form._ends.high.setValue(7)
    form._columns.set_checked(["m2", "m3"])
    assert form._ends.high.value() == 7  # what the user typed stays


def test_scale_from_missing_code_to_score(app, window) -> None:
    form = ScaleDialog(window.session.dataset)
    form._columns.set_checked(["m1", "m2", "m3"])
    assert "m1 (99)" in form._message.text()
    form._table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    assert "99" in form._message.text() and not form._ok.isEnabled()  # 6 − 99 is no answer

    missing = MissingCodesDialog(window.session.dataset)
    missing._use((99,), ["m1"])
    window._apply_steps(missing.commands())
    pump(app)

    form = ScaleDialog(window.session.dataset)
    form._columns.set_checked(["m1", "m2", "m3"])
    assert "m3" in form._alpha.text()  # runs against the others
    before = form._result.alpha
    form._table.item(2, 0).setCheckState(Qt.CheckState.Checked)
    assert form._result.alpha > 0.9 > before
    form._min_valid.setValue(2)
    form._into.setText("puan")
    window._apply_steps(form.commands())
    pump(app)
    assert [e.command.type_name for e in window.session.history.entries()] == [
        "mark_missing", "reverse_code", "scale_score"]
    assert _column(window, "puan")[0] == 1
    assert _column(window, "puan")[5] == 2  # answered two of three


# -- pipelines ------------------------------------------------------------------------------


def test_saved_steps_can_be_applied_to_new_data(app, window, dialogs, tmp_path: Path) -> None:
    window._apply_command(CastType("m1", "float"))
    pump(app)
    window._apply_command(FilterRows("m1 < 99"))
    pump(app)
    path = tmp_path / "adimlar.yaml"
    dialogs.file = (str(path), "")
    window._export_yaml()

    fresh = MainWindow(Session(AppSettings()))
    fresh.session.history = History(window.session.history.initial)
    fresh.session.recompute_profile()
    fresh._load_pipeline()
    pump(app)
    assert len(fresh.session.history.entries()) == 2
    assert fresh.session.dataset.collect().equals(window.session.dataset.collect())
    fresh._on_undo()
    assert len(_column(fresh, "no")) == 6
    fresh.close()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("pipeline: {steps: [{op: sort_rows, params: {by: ['no']}}, "
         "{op: drop_columns, params: {columns: [yok]}}]}", "Step 2 does not fit"),
        # Without quotes YAML reads `no` as false.
        ("pipeline: {steps: [{op: sort_rows, params: {by: [no]}}]}", "Step 1 (sort_rows)"),
        ("pipeline: {steps: [{op: fly, params: {}}]}", "Step 1 (fly) is unknown"),
        ("pipeline: {steps: [{op: sort_rows, params: {}}]}", "Step 1 (sort_rows)"),
        ("just text", "does not contain steps"),
        ("a: [", "does not contain steps"),
    ],
)
def test_unusable_pipelines_apply_nothing(app, window, dialogs, tmp_path, text, message) -> None:
    path = tmp_path / "x.yaml"
    path.write_text(text, encoding="utf-8")
    dialogs.file = (str(path), "")
    window._load_pipeline()
    pump(app)
    assert message in dialogs.shown[0]
    assert window.session.history.entries() == []


def test_pipeline_that_is_no_text_file(app, window, dialogs, tmp_path) -> None:
    path = tmp_path / "x.yaml"
    path.write_bytes("pipeline: ş".encode("cp1254"))
    dialogs.file = (str(path), "")
    window._load_pipeline()
    pump(app)
    assert "does not contain steps" in dialogs.shown[0]


def test_validation_rules_can_be_loaded(app, window, dialogs, tmp_path: Path) -> None:
    rules = [Expectation(ExpectationKind.IN_RANGE, "m1", {"min": 1, "max": 5})]
    path = tmp_path / "rules.yaml"
    path.write_text(expectations_to_yaml(rules), encoding="utf-8")
    dialogs.file = (str(path), "")
    dialog = ValidationDialog(window.session)
    dialog._load_schema()
    assert dialog._table.rowCount() == 1
    before = dialog._score_label.text()
    dialog._run()
    pump(app)
    assert dialog._table.item(0, 2).text().startswith("✗")
    assert dialog._score_label.text() != before  # a broken rule lowers the score

    path.write_text("nothing: here", encoding="utf-8")
    dialog._load_schema()
    assert "does not contain validation rules" in dialogs.shown[-1]
    assert dialog._table.rowCount() == 1
