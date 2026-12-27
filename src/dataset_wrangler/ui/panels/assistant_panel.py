"""AI Assistant panel — chat + propose/approve cards.

Flow:
  1. The user types a request.
  2. The assistant (local LLM) replies with prose and/or one or more *proposed* commands.
  3. Each proposal is rendered as a card showing the rationale, risks and expected outcome.
  4. Nothing changes until the user clicks **Apply** on a card — that emits ``command_approved``,
     which the main window routes through the undoable history.

This is the UI half of the propose-only guarantee; the core half lives in
:mod:`dataset_wrangler.core.llm`.
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QThreadPool, Signal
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
from dataset_wrangler.core.llm import AssistantReply, ProposedCommand
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.workers import CallableWorker, run_worker


class ProposalCard(QFrame):
    """A single proposed command with Apply / Reject actions."""

    applied = Signal(object)   # emits self
    rejected = Signal(object)  # emits self

    def __init__(self, proposal: ProposedCommand, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._proposal = proposal
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setObjectName("proposalCard")

        layout = QVBoxLayout(self)
        title = QLabel(f"<b>{tr('assistant.proposal')}:</b> {escape(proposal.summary)}")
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
        apply_btn.clicked.connect(self._on_apply)
        reject_btn.clicked.connect(lambda: self.rejected.emit(self))
        buttons.addStretch(1)
        buttons.addWidget(reject_btn)
        buttons.addWidget(apply_btn)
        layout.addLayout(buttons)

    @property
    def command(self) -> Command:
        return self._proposal.command

    def _on_apply(self) -> None:
        self.setDisabled(True)  # until the main window reports how it went
        self.applied.emit(self)


class AssistantPanel(QWidget):
    """Chat log + input + dynamic proposal cards."""

    command_approved = Signal(object)  # emits a Command to be applied by the main window

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self._chat_history: list[dict[str, str]] = []
        self._pending: ProposalCard | None = None  # the card whose step is being carried out
        self._conversation = 0  # changes when a reply is no longer wanted
        self._waiting = False
        self._messages: list[tuple[str, str]] = []  # (role, text) of everything in the log

        layout = QVBoxLayout(self)

        self._log = QTextBrowser()
        self._log.setOpenExternalLinks(False)
        layout.addWidget(self._log, stretch=3)

        # Scrollable area holding proposal cards.
        self._cards_host = QWidget()
        self._cards_layout = QVBoxLayout(self._cards_host)
        self._cards_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._cards_host)
        layout.addWidget(scroll, stretch=2)

        input_row = QHBoxLayout()
        self._input = QLineEdit()
        self._input.setPlaceholderText(tr("assistant.placeholder"))
        self._input.returnPressed.connect(self._on_send)
        self._send_btn = QPushButton(tr("assistant.send"))
        self._send_btn.clicked.connect(self._on_button)
        input_row.addWidget(self._input)
        input_row.addWidget(self._send_btn)
        layout.addLayout(input_row)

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
        self._set_busy(True)

        profile, history = self._session.profile, list(self._chat_history)
        assistant, conversation = self._session.assistant, self._conversation

        def task() -> AssistantReply:
            return assistant.ask(
                text, profile=profile, history=history,
                cancelled=lambda: conversation != self._conversation,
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
        if self._waiting:
            self.stop()
        else:
            self._on_send()

    def stop(self) -> None:
        """Stop waiting for the model; its answer is dropped and the server told to give up."""
        if self._waiting:
            self._conversation += 1
            self._set_busy(False)
            self._append("system", tr("assistant.stopped"))

    def _on_reply(self, user_text: str, reply: AssistantReply) -> None:
        self._set_busy(False)
        self._chat_history.append({"role": "user", "content": user_text})
        self._chat_history.append({"role": "assistant", "content": reply.raw})
        if reply.message:
            self._append("assistant", reply.message)
        for proposal in reply.proposed:
            self._add_card(proposal)
        if reply.skipped:
            self._append("system", tr("assistant.skipped", ops=", ".join(reply.skipped)))

    def _on_failed(self, error: str) -> None:
        self._set_busy(False)
        self._append("system", error)

    # -- cards ----------------------------------------------------------------------------

    def _add_card(self, proposal: ProposedCommand) -> None:
        card = ProposalCard(proposal)
        card.applied.connect(self._on_card_applied)
        card.rejected.connect(self._on_card_rejected)
        # Insert above the trailing stretch.
        self._cards_layout.insertWidget(self._cards_layout.count() - 1, card)

    def _on_card_applied(self, card: ProposalCard) -> None:
        if self._pending is not None:
            card.setEnabled(True)
            self._append("system", tr("status.busy"))
            return
        self._pending = card
        self.command_approved.emit(card.command)

    def report(self, command: Command, applied: bool, message: str = "") -> None:
        """Called by the main window once it knows whether a proposed step worked."""
        card, self._pending = self._pending, None
        if applied:
            self._append("system", tr("assistant.applied", step=command.describe()))
            if card is not None:
                self._on_card_rejected(card)
            return
        if card is not None:
            card.setEnabled(True)
        if message:
            self._append("system", tr("assistant.not_applied", error=message))

    def _on_card_rejected(self, card: ProposalCard) -> None:
        card.setParent(None)
        card.deleteLater()

    def reset(self) -> None:
        """Forget the conversation; it was about a dataset that is no longer open."""
        self._conversation += 1
        self._pending = None
        self._chat_history.clear()
        self._messages.clear()
        self._log.clear()
        self._set_busy(False)
        while self._cards_layout.count() > 1:
            widget = self._cards_layout.takeAt(0).widget()
            if widget is not None:
                widget.deleteLater()

    # -- helpers --------------------------------------------------------------------------

    def _append(self, role: str, text: str) -> None:
        self._messages.append((role, text))
        self._log.append(self._as_html(role, text))

    def restyle(self) -> None:
        """Show the conversation in the colours of the current theme."""
        self._log.clear()
        for role, text in self._messages:
            self._log.append(self._as_html(role, text))

    @staticmethod
    def _as_html(role: str, text: str) -> str:
        pal = theme.current()
        color = {"user": pal.info, "assistant": pal.success, "system": pal.warning}[role]
        safe = escape(text).replace("\n", "<br>")
        return f'<p style="color:{color}"><b>{tr("assistant.role." + role)}:</b> {safe}</p>'

    def _set_busy(self, busy: bool) -> None:
        self._waiting = busy
        self._send_btn.setText(tr("assistant.stop" if busy else "assistant.send"))
        self._input.setEnabled(not busy)
        if busy:
            loading = self._session.llm.loads_model_first
            self._append("system", tr("assistant.loading" if loading else "assistant.thinking"))
