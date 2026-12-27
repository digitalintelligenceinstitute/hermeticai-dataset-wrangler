"""A thin wrapper over the OpenAI-compatible chat API, pointed at a *local* server.

The server is either one that is already running, by default LM Studio's
``http://127.0.0.1:1234/v1``, or a :class:`LocalEngine` that this program runs itself. Nothing here
reaches the public internet: the base URL is user-configured and expected to be a loopback / LAN
address.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from dataset_wrangler.core.config import LLMSettings
from dataset_wrangler.core.i18n import grouped, tr
from dataset_wrangler.core.llm.errors import LLMCancelled, LLMConnectionError, LLMError
from dataset_wrangler.core.llm.local_engine import LocalEngine, find_engine
from dataset_wrangler.core.llm.replies import looks_like_json

if TYPE_CHECKING:  # pragma: no cover
    from openai import OpenAI, Stream
    from openai.types.chat import ChatCompletionChunk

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


# Some servers leave the reasoning of a "thinking" model in the answer.
_THINKING = re.compile(r"^\s*<think>.*?(?:</think>|\Z)", re.DOTALL)

# A computer without a graphics card can take minutes to read a long request. When the program runs
# the model itself it would notice if the model had stopped, so it can afford to wait.
_OWN_ENGINE_TIMEOUT_S = 900


class LLMClient:
    """Chat completions against a local, OpenAI-compatible server."""

    def __init__(self, settings: LLMSettings) -> None:
        self._settings = settings.model_copy()
        self._engine: LocalEngine | None = None
        if settings.run_in_app:
            self._engine = LocalEngine(settings.model_file, settings.engine_file)
            self._settings.request_timeout_s = _OWN_ENGINE_TIMEOUT_S
        self._client: OpenAI | None = None
        self._can_skip_thinking = True  # until the server objects

    @property
    def loads_model_first(self) -> bool:
        """True when the next answer has to wait until the model has been loaded."""
        return self._engine is not None and not self._engine.loaded_model

    @property
    def loaded_model(self) -> str:
        """The name of the model this program keeps in memory at the moment, if any."""
        return self._engine.loaded_model if self._engine is not None else ""

    def unload(self) -> None:
        """Free the memory of a model this program runs; the next question loads it again."""
        if self._engine is not None:
            self._engine.unload()

    def close(self) -> None:
        """Free the memory of a model this program runs. The client cannot be used afterwards."""
        if self._engine is not None:
            self._engine.stop()

    # -- lazy client construction ---------------------------------------------------------

    def _ensure_client(self) -> "OpenAI":
        url, key = self._settings.base_url, self._settings.api_key or "not-needed"
        if self._engine is not None:
            url, key = self._engine.url, self._engine.api_key
        if self._client is None or str(self._client.base_url).rstrip("/") != url.rstrip("/"):
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise LLMError(
                    "The 'openai' package is required for the AI assistant."
                ) from exc
            self._client = OpenAI(
                base_url=url,
                api_key=key,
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
        """True if the server responds to a models listing, or if everything to run one is here."""
        if self._engine is not None:
            return self._engine.can_start()
        try:
            self._ensure_client().models.list()
            return True
        except Exception:
            return False

    def list_models(self) -> list[str]:
        try:
            resp = self._ensure_client().models.list()
            return [m.id for m in resp.data]
        except LLMError:
            raise
        except Exception as exc:
            raise self._explained(exc) from exc

    # -- completions ----------------------------------------------------------------------

    def chat(
        self,
        messages: Sequence[Message],
        *,
        think: bool = True,
        cancelled: Callable[[], bool] = lambda: False,
        on_text: Callable[[str], None] = lambda text: None,
    ) -> str:
        """Return a single, complete assistant message.

        ``think=False`` asks a "thinking" model to answer straight away. For a task like naming a
        theme, Qwen 3.5 9B otherwise spent a minute and 1,300 tokens on an answer of three words.

        The answer is read piece by piece, for two reasons: the time limit then applies to a server
        that has stopped responding, not to a slow one that is still writing, and closing the
        stream when ``cancelled`` turns true makes the server stop working on the answer.
        ``on_text`` gets everything written so far each time there is more.
        """
        parts: list[str] = []
        cut_off = False
        if self._engine is not None:
            # Two characters per token is on the safe side, in Turkish and in JSON too.
            length = sum(len(m["content"]) for m in messages) // 2
            self._engine.start(length + self._settings.max_tokens, cancelled)
        try:
            with self._start(messages, think) as stream:
                for chunk in stream:
                    if cancelled():
                        raise LLMCancelled(tr("assistant.stopped"))
                    for choice in chunk.choices[:1]:
                        parts.append((choice.delta.content if choice.delta else None) or "")
                        cut_off = cut_off or choice.finish_reason == "length"
                    on_text(_THINKING.sub("", "".join(parts)).lstrip())
        except LLMError:
            raise
        except Exception as exc:
            raise self._explained(exc) from exc
        finally:
            if self._engine is not None:
                self._engine.used()
        text = _THINKING.sub("", "".join(parts)).strip()
        # Half a sentence can still be read; half a proposal cannot be used.
        if cut_off and (not text or looks_like_json(text)):
            raise LLMError(tr("assistant.cut_off", n=grouped(self._settings.max_tokens)))
        if not text:
            raise LLMError(tr("assistant.empty"))
        return text + (" …" if cut_off else "")

    def _start(self, messages: Sequence[Message], think: bool) -> Stream[ChatCompletionChunk]:
        import openai

        def create(**extra: str) -> Stream[ChatCompletionChunk]:
            return self._ensure_client().chat.completions.create(
                model=self._model(),
                messages=list(messages),
                temperature=self._settings.temperature,
                max_tokens=self._settings.max_tokens,
                stream=True,
                **extra,
            )

        if not think and self._can_skip_thinking:
            try:
                return create(reasoning_effort="none")
            except (openai.BadRequestError, openai.UnprocessableEntityError):
                # Perhaps the server does not know the option; if it was something else, the plain
                # request fails as well and explains itself.
                stream = create()
                self._can_skip_thinking = False
                return stream
        return create()

    def _explained(self, exc: Exception) -> LLMError:
        """Tell apart a server that is not there from one that cannot answer this request."""
        import openai

        if isinstance(exc, openai.APITimeoutError):
            return LLMError(tr("assistant.timeout", s=round(self._settings.request_timeout_s)))
        if isinstance(exc, openai.APIConnectionError):
            if self._engine is not None:
                return LLMConnectionError(tr("engine.stopped"))
            message = tr("assistant.disconnected", url=self._settings.base_url)
            if find_engine() is not None:
                message += " " + tr("assistant.try_in_app")
            return LLMConnectionError(message)
        detail = str(exc)
        if isinstance(exc, openai.APIError):
            body = exc.body.get("error", exc.body) if isinstance(exc.body, dict) else exc.body
            detail = str((body.get("message") if isinstance(body, dict) else body) or detail)
        if "no models loaded" in detail.lower():
            return LLMError(tr("assistant.no_model"))
        if "context" in detail.lower() and ("length" in detail.lower() or "size" in detail.lower()):
            return LLMError(tr("engine.too_long" if self._engine else "assistant.too_long"))
        return LLMError(tr("assistant.refused", error=detail))
