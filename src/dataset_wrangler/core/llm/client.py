"""A thin wrapper over the OpenAI-compatible chat API, pointed at a *local* server.

The default endpoint is LM Studio's ``http://127.0.0.1:1234/v1``. Nothing here reaches the public
internet: the base URL is user-configured and expected to be a loopback / LAN address.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from dataset_wrangler.core.config import LLMSettings

if TYPE_CHECKING:  # pragma: no cover
    from openai import OpenAI

# A chat message is a plain ``{"role": ..., "content": ...}`` dict.
Message = dict[str, str]


def is_local_address(url: str) -> bool:
    """True when ``url`` points at this computer, so that nothing sent there leaves it."""
    host = urlsplit(url).hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LLMConnectionError(RuntimeError):
    """Raised when the local LLM server cannot be reached or returns an error."""


class LLMClient:
    """Blocking + streaming chat completions against a local, OpenAI-compatible server."""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings
        self._client: OpenAI | None = None

    # -- lazy client construction ---------------------------------------------------------

    def _ensure_client(self) -> "OpenAI":
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise LLMConnectionError(
                    "The 'openai' package is required for the AI assistant."
                ) from exc
            self._client = OpenAI(
                base_url=self._settings.base_url,
                api_key=self._settings.api_key or "not-needed",
                timeout=self._settings.request_timeout_s,
                max_retries=0,
            )
        return self._client

    def _model(self) -> str:
        # Empty -> let the server use its currently loaded model. LM Studio accepts any string and
        # serves whatever is loaded; we send a harmless placeholder in that case.
        return self._settings.model or "local-model"

    # -- health ---------------------------------------------------------------------------

    def is_available(self) -> bool:
        """Return True if the server responds to a models listing quickly."""
        try:
            self._ensure_client().models.list()
            return True
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = self._ensure_client().models.list()
            return [m.id for m in resp.data]
        except Exception as exc:
            raise LLMConnectionError(str(exc)) from exc

    # -- completions ----------------------------------------------------------------------

    def chat(self, messages: Sequence[Message]) -> str:
        """Return a single, complete assistant message."""
        try:
            resp = self._ensure_client().chat.completions.create(
                model=self._model(),
                messages=list(messages),
                temperature=self._settings.temperature,
                max_tokens=self._settings.max_tokens,
                stream=False,
            )
        except Exception as exc:
            raise LLMConnectionError(str(exc)) from exc
        return resp.choices[0].message.content or ""

    def chat_stream(self, messages: Sequence[Message]) -> Iterator[str]:
        """Yield incremental content chunks as the model generates them."""
        try:
            stream = self._ensure_client().chat.completions.create(
                model=self._model(),
                messages=list(messages),
                temperature=self._settings.temperature,
                max_tokens=self._settings.max_tokens,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except Exception as exc:
            raise LLMConnectionError(str(exc)) from exc
