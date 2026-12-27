"""Models a step has to fetch from the internet before it can run.

Two steps use models that are not part of the program and are downloaded the first time. Everything
else works offline, so the user is asked before this happens and can stop it.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.progress import checkpoint


def missing_bytes(repo: str, file: str, size: int) -> int:
    """``size`` if ``file`` of a Hugging Face repository is not on this computer yet, else 0."""
    from huggingface_hub import try_to_load_from_cache

    return 0 if isinstance(try_to_load_from_cache(repo, file), str) else size


def size_text(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e9 else f"{size / 1e6:.0f} MB"


def fetch(repo: str, file: str) -> None:
    """Download the big ``file`` of a repository, reporting progress; quick if it is here already.

    The library that uses the model fetches the small files itself. A cancelled download is removed.
    """
    if not missing_bytes(repo, file, 1):
        return
    import httpx
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
    from huggingface_hub.utils import tqdm

    class Bar(tqdm):
        """Passes on what huggingface_hub tells its progress bar."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **{**kwargs, "file": io.StringIO()})
            self._done = float(kwargs.get("initial") or 0)

        def update(self, n: float | None = 1) -> bool | None:
            self._done += n or 0
            if self.total:
                checkpoint(self._done / self.total, tr(
                    "progress.downloading", done=size_text(self._done), size=size_text(self.total)))
            return super().update(n)

    checkpoint(note=tr("progress.connecting"))
    try:
        with _one_stream():
            hf_hub_download(repo, file, tqdm_class=Bar)
    except (HfHubHTTPError, LocalEntryNotFoundError, httpx.HTTPError) as exc:
        raise RuntimeError(tr("download.failed")) from exc


_switching = threading.Lock()


@contextmanager
def _one_stream() -> Iterator[None]:
    """Use plain HTTP, which can be interrupted between two pieces.

    The faster ``hf_xet`` runs outside Python: it neither says how far it is nor stops half-way.
    """
    from huggingface_hub import constants

    with _switching:
        before = constants.HF_HUB_DISABLE_XET
        constants.HF_HUB_DISABLE_XET = True
        try:
            yield
        finally:
            constants.HF_HUB_DISABLE_XET = before
