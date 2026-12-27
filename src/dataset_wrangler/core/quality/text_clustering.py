"""Unsupervised theme discovery for free-text columns (open-ended survey answers).

Pipeline: **embed** each response with a sentence-transformer, **reduce** the embeddings with UMAP,
then **cluster** them with HDBSCAN. HDBSCAN labels genuine outliers as ``-1`` (noise), which suits
messy survey data where not every answer belongs to a theme.

The three heavy libraries (``sentence-transformers``, ``umap-learn``, ``hdbscan``) ship with the
app but are **imported lazily** inside the functions, so importing this module — and starting the
app — stays fast and never pays for torch unless clustering is actually used. An optional LLM step
turns each discovered cluster into a short human-readable theme label.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path

import polars as pl

from dataset_wrangler.core.downloads import fetch, missing_bytes
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.progress import checkpoint, is_cancelled

# Covers Turkish and some 50 other languages (~470 MB, downloads once). On 100 Turkish answers about
# five topics it put 9 in 10 clustered answers in the right theme; the English-only
# "all-MiniLM-L6-v2", the default until then, did no better than chance.
DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
_NOISE = -1


class TextClusteringError(RuntimeError):
    """Raised when clustering cannot run (missing libraries or degenerate input)."""


@dataclass
class TextClusterResult:
    """Outcome of clustering a text column."""

    #: Cluster id per input row (aligned to the original order); ``-1`` means noise/uncategorised.
    cluster_ids: list[int] = field(default_factory=list)
    n_clusters: int = 0          # distinct themes, excluding noise
    n_noise: int = 0             # rows left uncategorised

    def summary(self) -> str:
        return f"{self.n_clusters} theme(s), {self.n_noise} uncategorised"


def is_available() -> bool:
    """True when the text-clustering libraries are importable (they ship by default)."""
    return all(
        importlib.util.find_spec(m) is not None
        for m in ("sentence_transformers", "umap", "hdbscan")
    )


def download_bytes(model_name: str = DEFAULT_MODEL) -> int:
    """How much has to be fetched from the internet before the first clustering."""
    if Path(model_name).is_dir():
        return 0
    return missing_bytes(_repository(model_name), _WEIGHTS, 470_000_000)


_WEIGHTS = "model.safetensors"


def _repository(model_name: str) -> str:
    return model_name if "/" in model_name else f"sentence-transformers/{model_name}"


def cluster_texts(
    texts: pl.Series | list[str | None],
    *,
    model_name: str = DEFAULT_MODEL,
    min_cluster_size: int = 10,
    n_neighbors: int = 15,
    n_components: int = 5,
    metric: str = "cosine",
    random_state: int = 42,
) -> TextClusterResult:
    """Cluster free-text responses into themes and return a :class:`TextClusterResult`.

    Empty/null responses are never embedded; they receive cluster id ``-1``. With a fixed
    ``random_state`` the whole pipeline is deterministic, so a re-run (e.g. when a saved pipeline is
    replayed) reproduces the same cluster ids.
    """
    key = (fingerprint(texts), model_name, min_cluster_size, n_neighbors, n_components, metric,
           random_state)
    if key not in _last_result:
        result = _cluster(texts, *key[1:])
        _last_result.clear()
        _last_result[key] = result
    return _last_result[key]


# The latest result: with AI names, the same answers are clustered for the names and for the step.
_last_result: dict[tuple, TextClusterResult] = {}


def _cluster(
    texts: pl.Series | list[str | None], model_name: str, min_cluster_size: int, n_neighbors: int,
    n_components: int, metric: str, random_state: int,
) -> TextClusterResult:
    values = _to_str_list(texts)
    cluster_ids = [_NOISE] * len(values)

    # Only non-empty responses are embedded/clustered.
    present = [(i, t) for i, t in enumerate(values) if t]
    if len(present) < max(min_cluster_size, 3):
        return TextClusterResult(cluster_ids=cluster_ids, n_clusters=0, n_noise=len(values))

    checkpoint(note=tr("progress.loading_model"))
    sentence_transformers, umap, hdbscan = _lazy_imports()

    corpus = [t for _, t in present]
    checkpoint()
    model = _load_model(sentence_transformers, model_name)
    checkpoint(0.0, tr("progress.reading_answers"))
    _watch(model, len(corpus))
    embeddings = model.encode(corpus, show_progress_bar=False, normalize_embeddings=True)
    checkpoint(_READING_SHARE, tr("progress.finding_themes"))

    # UMAP needs n_neighbors < n_samples and n_components < n_samples; clamp for small columns.
    n_samples = len(corpus)
    reduced = embeddings
    if n_samples > n_components + 2:
        reducer = umap.UMAP(
            n_neighbors=min(n_neighbors, n_samples - 1),
            n_components=min(n_components, n_samples - 2),
            metric=metric,
            random_state=random_state,
        )
        reduced = reducer.fit_transform(embeddings)
        checkpoint(0.95)

    labels = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(
        reduced
    )

    for (orig_i, _), lab in zip(present, labels):
        cluster_ids[orig_i] = int(lab)

    distinct = {c for c in cluster_ids if c != _NOISE}
    n_noise = sum(1 for c in cluster_ids if c == _NOISE)
    return TextClusterResult(cluster_ids=cluster_ids, n_clusters=len(distinct), n_noise=n_noise)


# Reading the answers takes this share of the time, roughly; the rest cannot be measured.
_READING_SHARE = 0.6
_ANSWERS_AT_ONCE = 32  # what sentence-transformers does by default


def _watch(model: object, answers: int) -> None:
    """Report progress before each group of answers the model reads."""
    if not hasattr(model, "register_forward_pre_hook"):
        return
    groups = -(-answers // _ANSWERS_AT_ONCE)
    done = count()
    model.register_forward_pre_hook(
        lambda _module, _inputs: checkpoint(_READING_SHARE * next(done) / groups))


def samples_by_cluster(
    texts: pl.Series | list[str | None], cluster_ids: list[int], *, per_cluster: int = 8
) -> dict[int, list[str]]:
    """Collect up to ``per_cluster`` example responses for each (non-noise) cluster."""
    values = _to_str_list(texts)
    out: dict[int, list[str]] = {}
    for text, cid in zip(values, cluster_ids):
        if cid == _NOISE or not text:
            continue
        bucket = out.setdefault(cid, [])
        if len(bucket) < per_cluster:
            bucket.append(text)
    return out


def label_clusters(
    samples: dict[int, list[str]],
    client: object,
    *,
    language: str = "en",
    max_samples: int = 8,
    on_error: Callable[[str], None] = lambda message: None,
) -> dict[int, str]:
    """Ask the local LLM for a short thematic label per cluster (optional).

    ``client`` is a :class:`~dataset_wrangler.core.llm.client.LLMClient`. If it fails, the labels
    found so far are returned and ``on_error`` is told why the others are missing.
    """
    from dataset_wrangler.core.llm.client import LLMError

    system = _LABEL_SYSTEM_TR if language == "tr" else _LABEL_SYSTEM_EN
    labels: dict[int, str] = {}
    themes = list(samples.items())
    # Several themes at once: faster, and the model can tell them apart in the names it gives.
    for start in range(0, len(themes), _THEMES_PER_REQUEST):
        checkpoint(start / len(themes), tr("progress.naming_themes"))
        part = themes[start:start + _THEMES_PER_REQUEST]
        text = "\n\n".join(
            f"[{cid}]\n" + "\n".join(f"- {_shorten(e)}" for e in examples[:max_samples])
            for cid, examples in part
        )
        try:
            reply = client.chat(
                [{"role": "system", "content": system}, {"role": "user", "content": text}],
                think=False,
                cancelled=is_cancelled,
            )
        except LLMError as exc:
            on_error(str(exc))
            break
        labels |= _read_labels(reply, [cid for cid, _ in part])
    return labels


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

_THEMES_PER_REQUEST = 10
_MAX_EXAMPLE_CHARS = 200

_LABEL_SYSTEM_EN = (
    "You name themes in open-ended survey responses. You get example responses for several "
    "numbered themes. For each theme write a short name of 2–5 words that tells it apart from the "
    "others. Reply with one line per theme, the number, a colon and the name, e.g. "
    "\"[0]: Long waiting times\". Write nothing else."
)
_LABEL_SYSTEM_TR = (
    "Açık uçlu anket yanıtlarındaki temalara ad verirsin. Sana numaralı birkaç temanın örnek "
    "yanıtları verilir. Her tema için onu diğerlerinden ayırt eden 2–5 kelimelik kısa bir ad yaz. "
    "Her temaya bir satır ayır: numara, iki nokta, ad; örneğin \"[0]: Uzun bekleme süreleri\". "
    "Başka bir şey yazma."
)


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_EXAMPLE_CHARS else text[:_MAX_EXAMPLE_CHARS] + "…"


def _read_labels(reply: str, themes: list[int]) -> dict[int, str]:
    """Read lines such as ``[0]: Name``, ``**0:** Name`` or ``Theme 0 - Name``."""
    labels: dict[int, str] = {}
    for line in reply.splitlines():
        match = re.match(r"\D{0,12}(\d+)[\]*)\s]*[:.\-–]\s*(.+)", line.strip())
        if match and int(match.group(1)) in themes:
            label = _clean_label(match.group(2))
            if label:
                labels.setdefault(int(match.group(1)), label)
    if not labels and len(themes) == 1:  # a single name without its number is clear enough
        label = _clean_label(reply)
        return {themes[0]: label} if label else {}
    return labels


def _load_model(sentence_transformers, model_name: str):  # noqa: ANN001, ANN202
    """Load the embedding model without asking the network about a copy that is already here."""
    try:
        return sentence_transformers.SentenceTransformer(model_name, local_files_only=True)
    except OSError:
        fetch(_repository(model_name), _WEIGHTS)
        checkpoint(note=tr("progress.loading_model"))
        return sentence_transformers.SentenceTransformer(model_name)


def _lazy_imports():
    try:
        import sentence_transformers
        import umap
        import hdbscan
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise TextClusteringError(
            "Text clustering needs 'sentence-transformers', 'umap-learn' and 'hdbscan'. They ship "
            "with the app; reinstall dependencies if this import failed."
        ) from exc
    return sentence_transformers, umap, hdbscan


def fingerprint(texts: pl.Series | list[str | None]) -> str:
    """Identifies a set of answers, in this order."""
    return hashlib.sha256("\n".join(_to_str_list(texts)).encode("utf-8")).hexdigest()[:16]


def _to_str_list(texts: pl.Series | list[str | None]) -> list[str]:
    raw = texts.to_list() if isinstance(texts, pl.Series) else list(texts)
    return ["" if v is None else str(v).strip() for v in raw]


def _clean_label(reply: str) -> str:
    if not reply or not reply.strip():
        return ""
    # Take the first line, then strip surrounding quotes and trailing punctuation.
    label = reply.strip().splitlines()[0].strip()
    label = label.strip("*#`\"'").strip()      # markdown emphasis + quotes
    label = label.rstrip(".!,;:").strip()
    label = label.strip("*#`\"'").strip()
    return label[:60]
