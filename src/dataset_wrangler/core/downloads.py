"""What a step would have to fetch from the internet before it can run.

Two steps use models that are not part of the program and are downloaded the first time. Everything
else works offline, so the user is asked before this happens.
"""

from __future__ import annotations


def missing_bytes(repo: str, file: str, size: int) -> int:
    """``size`` if ``file`` of a Hugging Face repository is not on this computer yet, else 0."""
    from huggingface_hub import try_to_load_from_cache

    return 0 if isinstance(try_to_load_from_cache(repo, file), str) else size
