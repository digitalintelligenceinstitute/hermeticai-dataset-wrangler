"""AI Assistant panel — chat + propose/approve cards.

Flow:
  1. The user types a request, or picks one of the examples that fit the open data.
  2. The assistant (local LLM) answers in words and/or with one or more *proposed* commands. What it
     writes is shown as it arrives.
  3. Each proposal is a card with the rationale, risks and expected outcome. The proposals of one
     answer usually build on each other, so they are numbered and can be applied together.
  4. Nothing changes until the user clicks **Apply** — that emits ``steps_approved``, which the main
     window routes through the preview and the undoable history.

This is the UI half of the propose-only guarantee; the core half lives in
:mod:`dataset_wrangler.core.llm`.
"""

from __future__ import annotations

import re
import time
from html import escape

from PySide6.QtCore import QThreadPool, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.llm import (
    AssistantReply,
    ProposedCommand,
    example_questions,
    readable_part,
)
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.widgets import duration_text
from dataset_wrangler.ui.workers import CallableWorker, run_worker

_REFRESH_MS = 250


class ProposalCard(QFrame):
    """A single proposed command with Apply / Reject actions."""

    applied = Signal(object)   # emits self
    rejected = Signal(object)  # emits self

    def __init__(
        self, proposal: ProposedCommand, number: int = 1, count: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._proposal = proposal
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("proposalCard")

        layout = QVBoxLayout(self)
        heading = f"{number}/{count}" if count > 1 else tr("assistant.proposal")
        title = QLabel(f"<b>{heading}:</b> {escape(proposal.summary)}")
        title.setWordWrap(True)
        layout.addWidget(title)

        for label, text in (
            (tr("assistant.why"), proposal.rationale),
            (tr("assistant.risks"), proposal.risks),
            (tr("assistant.expected"), proposal.expected),
        ):
            if text:
                row = QLabel(f"<i>{label}:</i> {escape(text)}")
                row.setWordWrap(True)
                layout.addWidget(row)

        buttons = QHBoxLayout()
        apply_btn = QPushButton(tr("assistant.apply"))
        reject_btn = QPushButton(tr("assistant.reject"))
        apply_btn.clicked.connect(lambda: self.applied.emit(self))
        reject_btn.clicked.connect(lambda: self.rejected.emit(self))
        buttons.addStretch(1)
        buttons.addWidget(reject_btn)
        buttons.addWidget(apply_btn)
        layout.addLayout(buttons)

    @property
    def command(self) -> Command:
        return self._proposal.command


class ProposalGroup(QWidget):
    """The proposals of one answer, in the order in which they have to be carried out."""

    approved = Signal(list)  # emits the cards to apply

    def __init__(self, proposals: list[ProposedCommand], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._header = QWidget()
        row = QHBoxLayout(self._header)
        row.setContentsMargins(0, 0, 0, 0)
        self._title = QLabel()
        self._title.setWordWrap(True)
        row.addWidget(self._title, 1)
        self._all = QPushButton()
        self._all.setProperty("primary", True)
        self._all.clicked.connect(lambda: self.approved.emit(list(self.cards)))
        row.addWidget(self._all)
        layout.addWidget(self._header)
        self.cards = [
            ProposalCard(proposal, number, len(proposals))
            for number, proposal in enumerate(proposals, start=1)
        ]
        for card in self.cards:
            card.applied.connect(lambda c: self.approved.emit([c]))
            card.rejected.connect(self.remove)
            layout.addWidget(card)
        self._refresh()

    def remove(self, card: ProposalCard) -> None:
        self.cards.remove(card)
        card.setParent(None)
        card.deleteLater()
        self._refresh()

    def _refresh(self) -> None:
        count = len(self.cards)
        self._header.setVisible(count > 1)
        self._title.setText(tr("assistant.together", n=count))
        self._all.setText(tr("assistant.apply_all", n=count))
        self.setVisible(count > 0)


class AssistantPanel(QWidget):
    """Chat log + input + dynamic proposal cards."""

    steps_approved = Signal(list)  # emits the Commands to be applied together by the main window

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self._chat_history: list[dict[str, str]] = []
        self._messages: list[tuple[str, str]] = []  # (role, text) of everything in the log
        self._pending: list[ProposalCard] = []  # the cards whose steps are being carried out
        self._conversation = 0  # changes when a reply is no longer wanted
        self.waiting = False
        self._since = 0.0
        self._so_far = ""  # what the model has written of its answer; set by the worker thread

        layout = QVBoxLayout(self)

        self._log = QTextBrowser()
        self._log.setOpenExternalLinks(False)
        layout.addWidget(self._log, stretch=3)

        self._examples = QWidget()
        self._examples_layout = QVBoxLayout(self._examples)
        self._examples_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._examples)

        # Scrollable area holding proposal cards.
        cards_host = QWidget()
        self._cards_layout = QVBoxLayout(cards_host)
        self._cards_layout.addStretch(1)
        self._cards_area = QScrollArea()
        self._cards_area.setWidgetResizable(True)
        self._cards_area.setWidget(cards_host)
        layout.addWidget(self._cards_area, stretch=4)

        input_row = QHBoxLayout()
        self._input = QLineEdit()
        self._input.setPlaceholderText(tr("assistant.placeholder"))
        self._input.returnPressed.connect(self._on_send)
        self._send_btn = QPushButton(tr("assistant.send"))
        self._send_btn.clicked.connect(self._on_button)
        input_row.addWidget(self._input)
        input_row.addWidget(self._send_btn)
        layout.addLayout(input_row)

        self._timer = QTimer(self)
        self._timer.setInterval(_REFRESH_MS)
        self._timer.timeout.connect(self._show_draft)
        self.refresh_examples()
        self._show_or_hide_cards()

    # -- interaction ----------------------------------------------------------------------

    def _on_send(self) -> None:
        text = self._input.text().strip()
        if not text:
            return
        if self._session.dataset is None:
            self._append("system", tr("assistant.no_dataset"))
            return
        if not self._session.settings.llm.enabled:
            self._append("system", tr("assistant.disabled"))
            return
        self._input.clear()
        self._append("user", text)
        self._set_waiting(True)

        profile, history = self._session.profile, list(self._chat_history)
        assistant, conversation = self._session.assistant, self._conversation

        def written(so_far: str) -> None:
            if conversation == self._conversation:
                self._so_far = so_far

        def task() -> AssistantReply:
            return assistant.ask(
                text, profile=profile, history=history,
                cancelled=lambda: conversation != self._conversation, on_text=written,
            )

        def finished(reply: AssistantReply) -> None:
            if conversation == self._conversation:
                self._on_reply(text, reply)

        def failed(error: str) -> None:
            if conversation == self._conversation:
                self._on_failed(error)

        worker = CallableWorker(task)
        worker.signals.finished.connect(finished)
        worker.signals.failed.connect(failed)
        run_worker(worker, self._pool)

    def _on_button(self) -> None:
        if self.waiting:
            self.stop()
        else:
            self._on_send()

    def stop(self) -> None:
        """Stop waiting for the model; its answer is dropped and the server told to give up."""
        if self.waiting:
            self._conversation += 1
            self._set_waiting(False)
            self._append("system", tr("assistant.stopped"))

    def _on_reply(self, user_text: str, reply: AssistantReply) -> None:
        self._set_waiting(False)
        self._chat_history.append({"role": "user", "content": user_text})
        self._chat_history.append({"role": "assistant", "content": reply.raw})
        if reply.message:
            self._append("assistant", reply.message)
        if reply.proposed:
            self._add_group(reply.proposed)
        if reply.skipped:
            self._append("system", tr("assistant.skipped", ops=", ".join(reply.skipped)))

    def _on_failed(self, error: str) -> None:
        self._set_waiting(False)
        self._append("system", error)

    # -- examples -------------------------------------------------------------------------

    def refresh_examples(self) -> None:
        """In an empty conversation, offer questions that fit the open data."""
        while self._examples_layout.count():
            widget = self._examples_layout.takeAt(0).widget()
            widget.setParent(None)
            widget.deleteLater()
        profile = self._session.profile
        wanted = not self._messages and self._session.settings.llm.enabled and profile is not None
        self._examples.setVisible(wanted)
        if not wanted:
            return
        self._examples_layout.addWidget(QLabel(tr("assistant.examples")))
        for question in example_questions(profile):
            button = QPushButton(question)
            button.setObjectName("example")
            button.clicked.connect(lambda _=False, q=question: self._use_example(q))
            self._examples_layout.addWidget(button)

    def _use_example(self, question: str) -> None:
        """Put it into the input box, where it can still be changed; Enter sends it."""
        self._input.setText(question)
        self._input.setFocus()

    # -- cards ----------------------------------------------------------------------------

    def _groups(self) -> list[ProposalGroup]:
        items = (self._cards_layout.itemAt(i).widget() for i in range(self._cards_layout.count()))
        return [widget for widget in items if isinstance(widget, ProposalGroup)]

    def _add_group(self, proposals: list[ProposedCommand]) -> None:
        group = ProposalGroup(proposals)
        group.approved.connect(self._on_approved)
        for card in group.cards:
            card.rejected.connect(lambda _: self._show_or_hide_cards())
        # Insert above the trailing stretch.
        self._cards_layout.insertWidget(self._cards_layout.count() - 1, group)
        self._show_or_hide_cards()
        # Once everything has its place, show the end of the answer and the first of its proposals.
        QTimer.singleShot(0, group, lambda: (
            self._scroll_to_end(), self._cards_area.verticalScrollBar().setValue(group.y())
        ))

    def _show_or_hide_cards(self) -> None:
        for group in self._groups():
            if not group.cards:
                self._cards_layout.removeWidget(group)
                group.deleteLater()
        self._cards_area.setVisible(bool(self._groups()))

    def _on_approved(self, cards: list[ProposalCard]) -> None:
        if self._pending:
            self._append("system", tr("status.busy"))
            return
        self._pending = cards
        for card in cards:
            card.setEnabled(False)  # until the main window reports how it went
        self.steps_approved.emit([card.command for card in cards])

    def report(self, commands: list[Command], applied: bool, message: str = "") -> None:
        """Called by the main window once it knows whether the proposed steps worked."""
        cards, self._pending = self._pending, []
        if applied:
            steps = [command.describe() for command in commands]
            if len(steps) == 1:
                self._append("system", tr("assistant.applied", step=steps[0]))
            else:
                listed = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
                self._append("system", tr("assistant.applied_all", n=len(steps), steps=listed))
            for card in cards:
                next(group for group in self._groups() if card in group.cards).remove(card)
            self._show_or_hide_cards()
            return
        for card in cards:
            card.setEnabled(True)
        if message:
            self._append("system", tr("assistant.not_applied", error=message))

    def reset(self) -> None:
        """Forget the conversation; it was about a dataset that is no longer open."""
        self._conversation += 1
        self._pending = []
        self._chat_history.clear()
        self._messages.clear()
        self._set_waiting(False)
        self._log.clear()
        for group in self._groups():
            group.cards = []
        self._show_or_hide_cards()
        self.refresh_examples()

    # -- the log --------------------------------------------------------------------------

    def _append(self, role: str, text: str) -> None:
        self._messages.append((role, text))
        self._examples.hide()
        self._log.append(self._as_html(role, text))

    def restyle(self) -> None:
        """Show the conversation in the colours of the current theme."""
        self._log.clear()
        for role, text in self._messages:
            self._log.append(self._as_html(role, text))
        if self.waiting:
            self._begin_draft()

    @staticmethod
    def _as_html(role: str, text: str, state: str = "") -> str:
        pal = theme.current()
        color = {"user": pal.info, "assistant": pal.success, "system": pal.warning}[role]
        safe = escape(text)
        if role == "assistant":  # models like to write Markdown
            safe = re.sub(r"(?m)^#+ +(.+)$", r"<b>\1</b>", safe)
            safe = re.sub(r"\*\*(\S.*?)\*\*", r"<b>\1</b>", safe)
            safe = re.sub(r"`([^`\n]+)`", r"<i>\1</i>", safe)
            safe = re.sub(r"(?m)^( *)[*-] +", r"\1• ", safe)
        safe = safe.replace("\n", "<br>")
        if state:
            safe += ("<br>" if safe else "") + f'<i style="color:{pal.muted}">{escape(state)}</i>'
        return f'<p style="color:{color}"><b>{tr("assistant.role." + role)}:</b> {safe}</p>'

    # -- while waiting: the last paragraph of the log is a draft that keeps changing ------

    def _set_waiting(self, waiting: bool) -> None:
        if self.waiting and not waiting:
            self._timer.stop()
            self._end_draft()
        started, self.waiting = waiting and not self.waiting, waiting
        self._send_btn.setText(tr("assistant.stop" if waiting else "assistant.send"))
        self._input.setEnabled(not waiting)
        if started:
            self._since, self._so_far = time.monotonic(), ""
            self._begin_draft()
            self._timer.start()
        elif self.isVisible():
            self._input.setFocus()

    def _draft_html(self) -> str:
        text, proposing = readable_part(self._so_far)
        if self._so_far:
            state = tr("assistant.preparing" if proposing else "assistant.writing")
        else:
            loading = self._session.llm.loads_model_first
            state = tr("assistant.loading" if loading else "assistant.thinking")
        elapsed = duration_text(time.monotonic() - self._since)
        return self._as_html("assistant", text, f"{state} {elapsed}")

    def _begin_draft(self) -> None:
        self._log.append(self._draft_html())

    def _show_draft(self) -> None:
        cursor = QTextCursor(self._log.document().lastBlock())
        cursor.movePosition(QTextCursor.MoveOperation.EndOfBlock, QTextCursor.MoveMode.KeepAnchor)
        cursor.insertHtml(self._draft_html())
        self._scroll_to_end()

    def _scroll_to_end(self) -> None:
        bar = self._log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _end_draft(self) -> None:
        cursor = QTextCursor(self._log.document().lastBlock())
        cursor.select(QTextCursor.SelectionType.BlockUnderCursor)
        cursor.removeSelectedText()
