"""A work file brings back the table, the history, the rules and the descriptions."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import pytest

from dataset_wrangler.core import project as project_module
from dataset_wrangler.core.config import AppSettings
from dataset_wrangler.core.history import History
from dataset_wrangler.core.project import EXTENSION, read_project, write_project
from dataset_wrangler.core.samples import SAMPLE_SURVEY
from dataset_wrangler.core.transform.commands import DropColumns, FilterRows, RenameColumns
from dataset_wrangler.core.transform.quality_commands import RemapValues
from dataset_wrangler.core.transform.survey_commands import CodeAnswers
from dataset_wrangler.core.validation import Expectation, ExpectationKind
from dataset_wrangler.ui.session import Session


@pytest.fixture
def data(tmp_path: Path) -> Path:
    path = tmp_path / "veri" / "anket.csv"
    path.parent.mkdir()
    # Semicolons, decimal commas and a line above the header: how it was read has to be kept.
    path.write_text("Anket 2024\nyaş;puan;il\n20;1,5;Ankara\n40;2,5;izmir\n60;3,5;\n", "utf-8")
    return path


@pytest.fixture
def session(data: Path) -> Session:
    session = Session(AppSettings())
    session.open_path(data, separator=";", decimal_comma=True, skip_rows=1, has_header=True)
    for command in (FilterRows("yaş > 30"), RemapValues("il", {"izmir": "İzmir"}),
                    DropColumns(["puan"])):
        session.apply_command(command)
    session.undo()
    return session


def _reopen(path: Path, **options: object) -> tuple[Session, object]:
    session = Session(AppSettings())
    loaded = session.load_project(path, **options)
    session.adopt(loaded)
    return session, loaded


def test_everything_is_as_it_was(session: Session, tmp_path: Path) -> None:
    session.rules = [Expectation(ExpectationKind.IN_RANGE, "yaş", {"min": 18, "max": 99})]
    session.descriptions = {"yaş": {"description": "Yaş (yıl)", "measurement_level": "ratio"}}
    path = tmp_path / f"iş{EXTENSION}"
    session.save_project(path)
    assert not session.has_unsaved_steps() and session.project_path == path

    again, loaded = _reopen(path)
    assert again.dataset.collect().equals(session.dataset.collect())
    assert [e.description for e in again.history.entries()] == [
        e.description for e in session.history.entries()]
    assert again.history.cursor == 1 and again.can_redo()
    assert all(entry.profile and entry.change for entry in again.history.entries())
    assert again.rules == session.rules and again.descriptions == session.descriptions
    assert not again.has_unsaved_steps()
    assert not loaded.source_changed and not loaded.problem
    again.redo()
    assert again.dataset.columns == ["yaş", "il"]
    again.undo()
    again.undo()
    again.undo()
    assert again.dataset.row_count() == 3 and not again.can_undo()


def test_the_file_holds_no_data_and_no_full_path(session: Session, tmp_path: Path) -> None:
    path = tmp_path / f"work{EXTENSION}"
    session.save_project(path)
    text = path.read_text("utf-8")
    assert "source: veri/anket.csv" in text
    assert str(tmp_path) not in text and tmp_path.as_posix() not in text
    assert "Ankara" not in text and "2.5" not in text  # values nobody has touched


def test_both_files_can_be_moved_together(session: Session, tmp_path: Path) -> None:
    session.save_project(tmp_path / "veri" / f"work{EXTENSION}")
    (tmp_path / "veri").rename(tmp_path / "elsewhere")
    again, loaded = _reopen(tmp_path / "elsewhere" / f"work{EXTENSION}")
    assert again.dataset.row_count() == 2 and not loaded.source_moved


@pytest.mark.skipif(os.name != "nt", reason="drives")
def test_data_on_another_drive_needs_the_full_path() -> None:
    written = project_module.reference(Path("D:/data/x.csv"), Path("C:/work/a.hermetic"))
    assert written == "D:/data/x.csv"
    assert project_module.Project(written).locate(Path("C:/work/a.hermetic")) == Path("D:/data/x.csv")


def test_the_sample_is_found_wherever_the_program_is(tmp_path: Path, monkeypatch) -> None:
    session = Session(AppSettings())
    session.open_path(SAMPLE_SURVEY)
    path = tmp_path / f"try{EXTENSION}"
    session.save_project(path)
    assert "source: sample:" in path.read_text("utf-8")
    moved = tmp_path / "other" / SAMPLE_SURVEY.name
    monkeypatch.setattr(project_module, "SAMPLE_SURVEY", moved)
    assert read_project(path).locate(path) == moved


def test_changed_data_is_noticed_and_used(session: Session, data: Path, tmp_path: Path) -> None:
    path = tmp_path / f"work{EXTENSION}"
    session.save_project(path)
    with data.open("a", encoding="utf-8") as file:
        file.write("70;4,5;izmir\n")
    again, loaded = _reopen(path)
    assert loaded.source_changed
    assert again.dataset.collect()["il"].to_list() == ["İzmir", None, "İzmir"]


def test_a_step_that_no_longer_fits_does_not_lock_people_out(
    session: Session, data: Path, tmp_path: Path
) -> None:
    path = tmp_path / f"work{EXTENSION}"
    session.redo()
    session.save_project(path)
    data.write_text("Anket 2024\nyaş;puan;şehir\n20;1,5;a\n40;2,5;b\n", "utf-8")
    again, loaded = _reopen(path)
    assert "2" in loaded.problem and '"il"' in loaded.problem
    assert len(again.history.entries()) == 1 and again.dataset.row_count() == 1
    assert again.has_unsaved_steps()  # saving would replace the steps that did not work
    assert len(read_project(path).steps) == 3


def test_data_that_was_moved_is_worth_saving(session: Session, data: Path, tmp_path: Path) -> None:
    path = tmp_path / f"work{EXTENSION}"
    session.save_project(path)
    new = data.rename(tmp_path / "moved.csv")
    again, loaded = _reopen(path, source=new)
    assert loaded.source_moved and not loaded.source_changed
    assert again.has_unsaved_steps()
    again.save_project(path)
    assert read_project(path).source == "moved.csv" and not again.has_unsaved_steps()


def test_rules_count_as_unsaved_only_in_a_project(session: Session, tmp_path: Path) -> None:
    session.mark_saved()
    session.rules = []
    assert not session.has_unsaved_steps()
    session.save_project(tmp_path / f"work{EXTENSION}")
    session.descriptions["yaş"] = {"description": "x", "measurement_level": "ratio"}
    assert session.has_unsaved_steps()


def test_keys_and_values_keep_their_types(tmp_path: Path) -> None:
    source = tmp_path / "x.parquet"
    pl.DataFrame({"a": ["evet", "hayır"], "no": ["1", "2"]}).write_parquet(source)
    session = Session(AppSettings())
    session.open_path(source)
    session.apply_command(CodeAnswers(["a"], {"evet": 1, "hayır": 0}))
    session.apply_command(RemapValues("no", {"1": None, "2": "no"}))
    path = tmp_path / f"w{EXTENSION}"
    session.save_project(path)
    again, _ = _reopen(path)
    assert again.dataset.collect().equals(session.dataset.collect())


@pytest.mark.parametrize("text", [
    "", "a: [", "pipeline: {steps: []}", "project: 3", "project: {source: 3}",
    "project: {source: x.csv, rules: [{kind: nonsense}]}",
    "project: {source: x.csv, steps: [{op: nonsense}]}", "project: {source: x.csv, steps: 3}",
    "project: {source: x.csv, applied: many}", "project: {source: x.csv, read_options: 5}",
    "project: {source: x.csv, descriptions: [1]}", "project: {source: x.csv, descriptions: {a: 3}}",
])
def test_other_files_are_refused(tmp_path: Path, text: str) -> None:
    path = tmp_path / f"x{EXTENSION}"
    path.write_text(text, "utf-8")
    with pytest.raises(ValueError):
        read_project(path)


def test_a_newer_file_is_not_misread(tmp_path: Path) -> None:
    path = tmp_path / f"x{EXTENSION}"
    path.write_text("project: {source: x.csv, version: 2}", "utf-8")
    with pytest.raises(ValueError, match="newer version"):
        read_project(path)


def test_a_failed_save_leaves_the_old_file(session: Session, tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / f"work{EXTENSION}"
    session.save_project(path)
    before = path.read_bytes()
    monkeypatch.setattr(project_module.os, "replace", lambda *a: (_ for _ in ()).throw(OSError()))
    with pytest.raises(OSError):
        write_project(path, read_project(path))
    assert path.read_bytes() == before and len(list(tmp_path.iterdir())) == 2


# -- the history, rewritten -------------------------------------------------------------------


@pytest.fixture
def long(session: Session) -> Session:
    session.redo()
    session.apply_command(RenameColumns({"il": "şehir"}))
    return session


def _rows(session: Session) -> int:
    return session.dataset.row_count()


def test_an_early_step_can_be_changed(long: Session) -> None:
    steps = long.prepare_revision(0, FilterRows("yaş > 50"))
    assert len(steps) == 4 and _rows(long) == 2  # nothing has happened yet
    long.commit_revision(0, steps)
    assert _rows(long) == 1 and long.dataset.columns == ["yaş", "şehir"]
    assert long.has_unsaved_steps()
    long.undo()
    assert _rows(long) == 2 and len(long.history.entries()) == 4
    long.redo()
    assert _rows(long) == 1 and not long.can_redo()
    long.undo()
    long.undo()  # now the last step itself
    assert long.dataset.columns == ["yaş", "il"]
    long.redo()
    assert long.dataset.columns == ["yaş", "şehir"] and not long.can_redo()


def test_a_step_can_be_taken_out(long: Session) -> None:
    long.commit_revision(2, long.prepare_revision(2, None))
    assert long.dataset.columns == ["yaş", "puan", "şehir"]
    assert len(long.history.entries()) == 3
    long.commit_revision(2, long.prepare_revision(2, None))  # the last one: nothing to run again
    assert long.dataset.columns == ["yaş", "puan", "il"] and long.can_undo()
    long.undo()
    assert long.dataset.columns == ["yaş", "puan", "şehir"]


def test_a_revision_that_breaks_a_later_step_changes_nothing(long: Session) -> None:
    before = long.history.entries()
    with pytest.raises(RuntimeError, match=r'(?s)Step 2 .*"il".*Nothing was changed'):
        long.prepare_revision(0, DropColumns(["il"]))
    with pytest.raises(RuntimeError, match="Step 4 "):  # by the number on the screen
        long.prepare_revision(3, RenameColumns({"nope": "x"}))
    assert long.history.entries() == before and _rows(long) == 2


def test_undone_steps_are_given_up_by_a_revision(long: Session) -> None:
    long.history.go_to(1)
    long.commit_revision(0, long.prepare_revision(0, FilterRows("yaş < 30")))
    assert len(long.history.entries()) == 2 and _rows(long) == 1
    long.undo()
    assert long.history.cursor == 1 and len(long.history.entries()) == 4


def test_going_to_any_point(long: Session) -> None:
    history: History = long.history
    history.go_to(-1)
    assert _rows(long) == 3 and not history.can_undo() and history.can_redo()
    history.go_to(2)
    assert long.dataset.columns == ["yaş", "il"] and history.can_redo()
    history.go_to(99)
    assert history.cursor == 3


def test_a_new_step_after_a_revision(long: Session) -> None:
    long.commit_revision(0, long.prepare_revision(0, FilterRows("yaş > 50")))
    long.apply_command(DropColumns(["yaş"]))
    long.undo()
    assert _rows(long) == 1 and len(long.history.applied_commands()) == 4  # not the old steps
