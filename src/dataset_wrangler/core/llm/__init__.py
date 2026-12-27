"""Local LLM integration: a model this program runs itself, or an OpenAI-compatible server.

The assistant is *advisory*: it can answer questions about the data and it can **propose**
transformation commands, but it never applies anything itself. Proposed commands are handed back
to the UI, which previews them and applies them only on explicit user approval. This keeps every
data change auditable and reproducible — a hard requirement for research use.
"""

from dataset_wrangler.core.llm.assistant import Assistant, AssistantReply, ProposedCommand
from dataset_wrangler.core.llm.client import LLMClient, is_local_address
from dataset_wrangler.core.llm.errors import LLMCancelled, LLMConnectionError, LLMError
from dataset_wrangler.core.llm.examples import example_questions
from dataset_wrangler.core.llm.replies import readable_part

__all__ = [
    "Assistant",
    "AssistantReply",
    "ProposedCommand",
    "LLMCancelled",
    "LLMClient",
    "LLMConnectionError",
    "LLMError",
    "example_questions",
    "is_local_address",
    "readable_part",
]
