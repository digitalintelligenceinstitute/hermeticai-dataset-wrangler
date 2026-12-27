"""The Assistant: orchestrates the LLM, builds context, and parses propose-only replies.

The assistant turns a natural-language request into either a prose answer or a set of
:class:`ProposedCommand` objects (each a real, ready-to-apply :class:`Command` plus the model's
rationale/risks/expected outcome). It *never* applies anything — that is the UI's job, after the
user approves.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from dataset_wrangler.core.llm.client import LLMClient
from dataset_wrangler.core.llm.prompts import build_system_prompt
from dataset_wrangler.core.profiling.models import DatasetProfile
from dataset_wrangler.core.transform.base import Command, command_from_dict

# Matches a ```json … ``` fenced block (the protocol container), non-greedy.
_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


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
            messages.extend(history)
        messages.append({"role": "user", "content": user_message})
        return messages

    def ask(
        self,
        user_message: str,
        *,
        profile: DatasetProfile | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AssistantReply:
        """Send a message and parse the reply into prose + proposed commands."""
        messages = self.build_messages(user_message, profile=profile, history=history)
        raw = self._client.chat(messages)
        return self.parse_reply(raw)

    @staticmethod
    def parse_reply(raw: str) -> AssistantReply:
        """Extract the propose-only JSON payload if present; otherwise treat as prose."""
        match = _JSON_FENCE.search(raw)
        if not match:
            return AssistantReply(message=raw.strip(), raw=raw)

        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError:
            # Malformed JSON: fall back to showing the whole text, no proposals applied.
            return AssistantReply(message=raw.strip(), raw=raw)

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
        prose_outside = _JSON_FENCE.sub("", raw).strip()
        if prose_outside and prose_outside != message:
            message = (prose_outside + "\n\n" + message).strip() if message else prose_outside
        return AssistantReply(message=message, proposed=proposed, skipped=skipped, raw=raw)


def _safe_build_command(entry: dict) -> Command | None:
    """Build a Command from a model-proposed entry, ignoring anything malformed/unknown."""
    if not isinstance(entry, dict) or "op" not in entry:
        return None
    try:
        return command_from_dict({"op": entry["op"], "params": entry.get("params", {})})
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
