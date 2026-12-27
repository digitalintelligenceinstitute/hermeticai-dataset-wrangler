"""While the program works: progress, cancelling, freeing memory, and answers as they arrive."""

from __future__ import annotations

import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import polars as pl
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.impute.backends import tabfm_weights  # noqa: E402
from dataset_wrangler.core.llm.assistant import AssistantReply, ProposedCommand  # noqa: E402
from dataset_wrangler.core.progress import checkpoint  # noqa: E402
from dataset_wrangler.core.transform.commands import DropColumns, FilterRows  # noqa: E402
from dataset_wrangler.ui.main_window import MainWindow  # noqa: E402
from dataset_wrangler.ui.session import Session  # noqa: E402
from dataset_wrangler.ui.widgets import duration_text  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    settings = AppSettings()
    settings.ui.confirm_steps = "never"
    win = MainWindow(Session(settings))
    win.session.history = History(Dataset.from_frame(
        pl.DataFrame({"age": [20, 40, 60], "city": ["a", "b", "c"]}), name="d"))
    win.session.recompute_profile()
    win._refresh_all()
    yield win
    win._closing = True
    win.close()


def pump(app) -> None:
    QThreadPool.globalInstance().waitForDone(20000)
    for _ in range(20):
        app.processEvents()


def until(app, condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "waited in vain"
        app.processEvents()
        time.sleep(0.005)


class Slow:
    """Work that lasts until it is told to go on."""

    def __init__(self) -> None:
        self.started, self.go_on = threading.Event(), threading.Event()
        self.ended = ""

    def __call__(self) -> str:
        checkpoint(0.25, "Halfway there")
        self.started.set()
        self.go_on.wait(10)
        try:
            checkpoint(0.5)
        except BaseException:
            self.ended = "stopped"
            raise
        self.ended = "done"
        return "result"


# -- progress and cancelling ------------------------------------------------------------------


def test_the_strip_shows_what_is_going_on(app, window) -> None:
    window.show()
    work, results = Slow(), []
    window._run(work, results.append, message="Working")
    assert not window._strip.isVisible()  # most work is over before anybody could read this
    until(app, window._strip.isVisible)
    until(app, lambda: window._strip._bar.value() == 25)
    assert window._strip._text.text().startswith("Halfway there · ")
    assert not window._strip._cancel.isHidden()
    work.go_on.set()
    pump(app)
    assert results == ["result"] and not window._strip.isVisible() and not window._busy


def test_cancelling_gives_the_window_back_at_once(app, window) -> None:
    work, seen = Slow(), []
    window._run(work, lambda _: seen.append("done"), message="Working",
                failed=lambda _: seen.append("failed"), cancelled=lambda: seen.append("cancelled"))
    assert work.started.wait(5)
    window._strip.cancelled.emit()
    assert seen == ["cancelled"] and not window._busy  # although the thread is still at it
    assert "Cancelled" in window.statusBar().currentMessage()
    # The next step does not have to wait, and the late end of the first one changes nothing.
    window._apply_command(DropColumns(["city"]))
    work.go_on.set()
    pump(app)
    assert work.ended == "stopped" and seen == ["cancelled"]
    assert window.session.dataset.columns == ["age"]
    window._cancel_work()  # nothing to cancel
    assert seen == ["cancelled"]


def test_a_cancelled_step_leaves_no_trace(app, window, monkeypatch, dialogs) -> None:
    going, go_on = threading.Event(), threading.Event()
    prepare = window.session.prepare_all

    def slow(commands):
        going.set()
        go_on.wait(10)
        return prepare(commands)

    monkeypatch.setattr(window.session, "prepare_all", slow)
    window._apply_command(DropColumns(["city"]))
    assert going.wait(5)
    window._cancel_work()
    go_on.set()
    pump(app)
    assert window.session.history.entries() == [] and dialogs.shown == []
    assert window.session.dataset.columns == ["age", "city"]


def test_saving_cannot_be_cancelled(app, window, dialogs, tmp_path) -> None:
    dialogs.file = (str(tmp_path / "out.csv"), "CSV (*.csv)")
    window._save_file()
    assert window._busy and window._strip._cancel.isHidden()
    pump(app)
    assert (tmp_path / "out.csv").exists()


@pytest.mark.parametrize(("seconds", "text"), [(0.4, "0 s"), (59, "59 s"), (75, "1:15"),
                                               (3725, "1:02:05")])
def test_durations_are_easy_to_read(app, seconds: float, text: str) -> None:
    assert duration_text(seconds) == text


# -- memory -----------------------------------------------------------------------------------


def test_the_memory_of_a_model_can_be_freed(app, window, monkeypatch) -> None:
    assert window._memory.isHidden()
    monkeypatch.setattr(tabfm_weights, "_model", object())
    window._memory.look()
    assert not window._memory.isHidden() and "TabFM" in window._memory._text.text()

    work = Slow()
    window._run(work, lambda _: None, message="Working")
    window._memory.free_requested.emit()
    assert tabfm_weights.loaded  # not under the feet of whoever uses it
    work.go_on.set()
    pump(app)
    window._memory.free_requested.emit()
    assert not tabfm_weights.loaded and window._memory.isHidden()


# -- the assistant ----------------------------------------------------------------------------


@pytest.fixture
def writer(window, monkeypatch):
    """A model that writes piece by piece, each one when the test says so."""

    class Writer:
        pieces: list[str] = []
        next = threading.Semaphore(0)
        reply = AssistantReply("Final answer")

        def ask(self, text, *, profile, history, cancelled, on_text):
            so_far = ""
            for piece in self.pieces:
                self.next.acquire(timeout=10)
                if cancelled():
                    raise RuntimeError("stopped")
                so_far += piece
                on_text(so_far)
            self.next.acquire(timeout=10)
            return self.reply

    made = Writer()
    monkeypatch.setattr(window.session, "assistant", made)
    return made


def ask(panel, text: str) -> None:
    panel._input.setText(text)
    panel._on_send()


def test_an_answer_is_shown_while_it_is_written(app, window, writer) -> None:
    panel = window._assistant_panel
    log = panel._log.toPlainText
    writer.pieces = ["There are ", 'gaps.\n```json\n{"message": "I fill them']
    ask(panel, "Any <gaps>?")
    assert panel.waiting and "Any <gaps>?" in log() and "Thinking" in log() and "0 s" in log()
    writer.next.release()
    until(app, lambda: "There are" in log())
    assert "Writing" in log()
    writer.next.release()
    until(app, lambda: "I fill them" in log())
    assert "Preparing" in log() and "json" not in log() and log().count("There are") == 1
    panel.restyle()  # the theme is changed meanwhile
    assert log().count("There are") == 1
    writer.next.release()
    until(app, lambda: not panel.waiting)
    assert log().splitlines()[-1].endswith("Final answer")
    assert "There are" not in log() and "Preparing" not in log() and len(log().splitlines()) == 2


def test_the_markdown_of_a_model_is_readable(app, window) -> None:
    panel = window._assistant_panel
    panel._on_reply("q", AssistantReply("### Gaps\n* **age:** see `age` & 2 * 3 < 7\n- none"))
    assert panel._log.toPlainText() == "assistant: Gaps\n• age: see age & 2 * 3 < 7\n• none"
    panel._append("user", "is a**b**c fine?")
    assert "a**b**c" in panel._log.toPlainText()


def test_a_stopped_answer_disappears(app, window, writer) -> None:
    panel = window._assistant_panel
    writer.pieces = ["Something"]
    ask(panel, "q")
    panel._on_button()
    assert not panel.waiting and "Thinking" not in panel._log.toPlainText()
    writer.next.release(2)
    pump(app)
    text = panel._log.toPlainText()
    assert "Something" not in text and "Final" not in text and len(text.splitlines()) == 2


def _propose(window, *commands) -> object:
    window._assistant_panel._on_reply("q", AssistantReply("", [ProposedCommand(c) for c in commands]))
    return window._assistant_panel._groups()[-1]


def test_the_steps_of_one_answer_are_applied_together(app, window) -> None:
    group = _propose(window, FilterRows("age > 30"), DropColumns(["city"]))
    assert "(2)" in group._all.text() and not group._header.isHidden()
    group._all.click()
    assert not group.cards[0].isEnabled()
    pump(app)
    assert window.session.dataset.columns == ["age"]
    assert len(window.session.history.entries()) == 2
    log = window._assistant_panel._log.toPlainText()
    assert "1. " in log and "2. " in log
    assert window._assistant_panel._groups() == []


def test_together_means_all_or_none(app, window) -> None:
    group = _propose(window, FilterRows("age > 30"), DropColumns(["town"]))
    group._all.click()
    pump(app)
    assert window.session.history.entries() == []
    assert "town" in window._assistant_panel._log.toPlainText()
    assert len(group.cards) == 2 and all(card.isEnabled() for card in group.cards)
    # Without the wrong one there is nothing left to do together.
    group.cards[1].rejected.emit(group.cards[1])
    assert group._header.isHidden()
    group.cards[0].applied.emit(group.cards[0])
    pump(app)
    assert window.session.dataset.row_count() == 2


def test_a_second_approval_waits_for_the_first(app, window) -> None:
    first = _propose(window, FilterRows("age > 30"))
    second = _propose(window, DropColumns(["city"]))
    first.cards[0].applied.emit(first.cards[0])
    second.cards[0].applied.emit(second.cards[0])
    pump(app)
    assert len(window.session.history.entries()) == 1
    assert first.cards == [] and second.cards[0].isEnabled()


def test_examples_help_to_begin(app, window) -> None:
    panel = window._assistant_panel
    buttons = panel._examples.findChildren(QPushButton)
    assert buttons and not panel._examples.isHidden()
    buttons[0].click()
    assert panel._input.text() == buttons[0].text() and not panel.waiting
    panel._append("user", "hello")
    window._refresh_all()
    assert panel._examples.isHidden()  # the conversation has begun
    panel.reset()
    assert not panel._examples.isHidden()
