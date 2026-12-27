"""What can go wrong when a model is asked something."""

from __future__ import annotations


class LLMError(RuntimeError):
    """The model did not give a usable answer; the message says why, in the user's language."""


class LLMConnectionError(LLMError):
    """The server cannot be reached at all."""


class LLMCancelled(LLMError):
    """The user stopped waiting for the answer."""
