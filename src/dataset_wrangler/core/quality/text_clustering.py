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

import importlib.util
from dataclasses import dataclass, field

import polars as pl

# Small, fast, widely-used default embedding model (~80 MB, downloads once).
DEFAULT_MODEL = "all-MiniLM-L6-v2"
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
    values = _to_str_list(texts)
    cluster_ids = [_NOISE] * len(values)

    # Only non-empty responses are embedded/clustered.
    present = [(i, t) for i, t in enumerate(values) if t]
    if len(present) < max(min_cluster_size, 3):
        return TextClusterResult(cluster_ids=cluster_ids, n_clusters=0, n_noise=len(values))

    sentence_transformers, umap, hdbscan = _lazy_imports()

    corpus = [t for _, t in present]
    embeddings = sentence_transformers.SentenceTransformer(model_name).encode(
        corpus, show_progress_bar=False, normalize_embeddings=True
    )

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

    labels = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean").fit_predict(
        reduced
    )

    for (orig_i, _), lab in zip(present, labels):
        cluster_ids[orig_i] = int(lab)

    distinct = {c for c in cluster_ids if c != _NOISE}
    n_noise = sum(1 for c in cluster_ids if c == _NOISE)
    return TextClusterResult(cluster_ids=cluster_ids, n_clusters=len(distinct), n_noise=n_noise)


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
) -> dict[int, str]:
    """Ask the local LLM for a short thematic label per cluster (optional).

    ``client`` is a :class:`~dataset_wrangler.core.llm.client.LLMClient`. Clusters that fail to
    label are simply skipped, so a partial/offline LLM never breaks the flow.
    """
    from dataset_wrangler.core.llm.client import LLMConnectionError

    system = _LABEL_SYSTEM_TR if language == "tr" else _LABEL_SYSTEM_EN
    labels: dict[int, str] = {}
    for cid, examples in samples.items():
        joined = "\n".join(f"- {e}" for e in examples[:max_samples])
        try:
            reply = client.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": joined},
                ]
            )
        except LLMConnectionError:
            break
        cleaned = _clean_label(reply)
        if cleaned:
            labels[cid] = cleaned
    return labels


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------

_LABEL_SYSTEM_EN = (
    "You label clusters of open-ended survey responses. Given several example responses from ONE "
    "cluster, reply with a short thematic label of 2–5 words. Reply with ONLY the label, no "
    "punctuation or quotes."
)
_LABEL_SYSTEM_TR = (
    "Açık uçlu anket yanıtlarından oluşan kümeleri etiketlersin. TEK bir kümeden birkaç örnek "
    "yanıt verildiğinde, 2–5 kelimelik kısa bir tema etiketiyle yanıt ver. YALNIZCA etiketi yaz; "
    "noktalama veya tırnak kullanma."
)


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
