"""The Assistant: orchestrates the LLM, builds context, and parses propose-only replies.

The assistant turns a natural-language request into either a prose answer or a set of
:class:`ProposedCommand` objects (each a real, ready-to-apply :class:`Command` plus the model's
rationale/risks/expected outcome). It *never* applies anything — that is the UI's job, after the
user approves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.llm.client import LLMClient
from dataset_wrangler.core.llm.prompts import REPAIR_REQUEST, build_system_prompt
from dataset_wrangler.core.llm.replies import extract_json, looks_like_json
from dataset_wrangler.core.profiling.models import DatasetProfile
from dataset_wrangler.core.transform.base import Command, command_from_dict
from dataset_wrangler.core.transform.quality_commands import RemapValues
from dataset_wrangler.core.transform.survey_commands import CodeAnswers

# How much of the conversation is repeated to the model. Local models are often loaded with room for
# 4,000-8,000 tokens, and the dataset summary needs a good part of that.
_HISTORY_MESSAGES = 6
_HISTORY_CHARS = 5000


@dataclass
class ProposedCommand:
    """A command the model wants to run, with its justification (for the approval UI)."""

    command: Command
    rationale: str = ""
    risks: str = ""
    expected: str = ""

    @property
    def summary(self) -> str:
        return self.command.describe()


@dataclass
class AssistantReply:
    """The assistant's response: a prose message plus any proposed commands to preview."""

    message: str
    proposed: list[ProposedCommand] = field(default_factory=list)
    #: Names of proposed operations that do not exist or had unusable parameters.
    skipped: list[str] = field(default_factory=list)
    #: The model proposed something, but not in a form that can be read.
    unusable: bool = False
    #: Raw model output, kept for debugging / transparency.
    raw: str = ""

    @property
    def has_proposals(self) -> bool:
        return bool(self.proposed)


class Assistant:
    """Stateless orchestrator around an :class:`LLMClient`.

    Conversation history is passed in by the caller (the UI owns it) so the assistant itself holds
    no mutable state and is trivial to test.
    """

    def __init__(self, client: LLMClient, *, language: str = "en") -> None:
        self._client = client
        self._language = language

    def set_language(self, language: str) -> None:
        self._language = language

    def build_messages(
        self,
        user_message: str,
        *,
        profile: DatasetProfile | None,
        history: list[dict[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        system = build_system_prompt(profile, self._language)
        messages = [{"role": "system", "content": system}]
        if history:
            messages.extend(_recent(history))
        messages.append({"role": "user", "content": user_message})
        return messages

    def ask(
        self,
        user_message: str,
        *,
        profile: DatasetProfile | None = None,
        history: list[dict[str, str]] | None = None,
        cancelled: Callable[[], bool] = lambda: False,
        on_text: Callable[[str], None] = lambda text: None,
    ) -> AssistantReply:
        """Send a message and parse the reply into prose + proposed commands.

        ``on_text`` gets what the model has written so far; :func:`readable_part` makes it fit to show.
        """
        messages = self.build_messages(user_message, profile=profile, history=history)
        reply = self.parse_reply(
            self._client.chat(messages, cancelled=cancelled, on_text=on_text))
        if reply.unusable:  # once more; models usually get it right the second time
            messages += [{"role": "assistant", "content": reply.raw},
                         {"role": "user", "content": REPAIR_REQUEST}]
            reply = self.parse_reply(
                self._client.chat(messages, cancelled=cancelled, on_text=on_text))
        if profile is not None:
            changed: set[str] = set()  # the profile no longer describes these columns
            for proposal in reply.proposed:
                column = getattr(proposal.command, "column", None)
                if column not in changed:
                    _use_real_values(proposal.command, profile)
                    proposal.command = _numbers_as_numbers(proposal.command, profile)
                changed.add(column)
        return reply

    @staticmethod
    def parse_reply(raw: str) -> AssistantReply:
        """Extract the propose-only JSON payload if present; otherwise treat as prose."""
        payload, prose_outside = extract_json(raw)
        if payload is None:
            unusable = looks_like_json(raw)
            message = tr("assistant.unusable") if unusable else raw.strip()
            return AssistantReply(message=message, raw=raw, unusable=unusable)

        message = str(payload.get("message", "")).strip()
        proposed: list[ProposedCommand] = []
        skipped: list[str] = []
        entries = payload.get("commands") or []
        for entry in entries if isinstance(entries, list) else [entries]:
            cmd = _safe_build_command(entry)
            if cmd is None:
                skipped.append(str(entry.get("op", "?") if isinstance(entry, dict) else entry))
                continue
            proposed.append(
                ProposedCommand(
                    command=cmd,
                    rationale=str(entry.get("rationale", "")),
                    risks=str(entry.get("risks", "")),
                    expected=str(entry.get("expected", "")),
                )
            )
        # Any prose outside the fence is prepended so the user still sees framing text.
        if prose_outside and prose_outside != message:
            message = (prose_outside + "\n\n" + message).strip() if message else prose_outside
        return AssistantReply(message=message, proposed=proposed, skipped=skipped, raw=raw)


def _use_real_values(command: Command, profile: DatasetProfile) -> None:
    """Correct values the model misquoted: ``İZMIR`` for ``IZMIR`` would silently match nothing."""
    if isinstance(command, RemapValues):
        columns, mapping = [command.column], command.mapping
    elif isinstance(command, CodeAnswers):
        columns, mapping = command.columns, command.codes
    else:
        return
    real = {
        value for col in profile.columns if col.name in columns
        for value, _ in col.most_common if isinstance(value, str)
    }
    for quoted, target in list(mapping.items()):
        # Spellings that differ from this one only in case were meant as well, listed or not.
        unmapped = real - mapping.keys() - set(mapping.values())
        meant = sorted(value for value in unmapped if _folded(value) == _folded(quoted))
        mapping.update(dict.fromkeys(meant, target))
        if meant and quoted not in real:
            del mapping[quoted]


def _numbers_as_numbers(command: Command, profile: DatasetProfile) -> Command:
    """Merging "Agree" into "4" gives the text "4", which no mean can be computed from.

    When every answer of a text column is given a number, the model meant to code the answers.
    """
    if not isinstance(command, RemapValues):
        return command
    column = next((c for c in profile.columns if c.name == command.column), None)
    if column is None or column.dtype != "String" or len(column.most_common) != column.unique:
        return command
    codes = {}
    for answer, number in command.mapping.items():
        try:
            codes[answer] = float(number)
        except (TypeError, ValueError):
            return command
    complete = {value for value, _ in column.most_common} <= codes.keys()
    return CodeAnswers([command.column], codes) if complete else command


def _folded(text: str) -> str:
    """``text`` without the differences a model may lose: case, dotted/dotless i, extra spaces."""
    text = " ".join(text.split())
    return text.replace("İ", "i").replace("I", "i").replace("ı", "i").casefold()


def _recent(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """The last exchanges, as many as fit; an exchange is a question and its answer."""
    kept: list[dict[str, str]] = []
    room = _HISTORY_CHARS
    for i in range(len(history) - 2, max(-1, len(history) - _HISTORY_MESSAGES - 1), -2):
        pair = history[i:i + 2]
        room -= sum(len(message["content"]) for message in pair)
        if room < 0:
            break
        kept = pair + kept
    return kept


def _safe_build_command(entry: dict) -> Command | None:
    """Build a Command from a model-proposed entry, ignoring anything malformed/unknown."""
    if not isinstance(entry, dict) or "op" not in entry:
        return None
    try:
        return command_from_dict({"op": entry["op"], "params": entry.get("params", {})})
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
