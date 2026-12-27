"""Free-text theme clustering: command plumbing, labelling, and helpers.

The heavy embedding/UMAP/HDBSCAN libraries are optional and usually absent in CI, so the real
``cluster_texts`` is monkeypatched with a deterministic stub. This exercises everything the app
controls — the lazy join-back, the added columns, the ``describe`` wording, serialisation, and the
LLM labelling — without needing the models.
"""

from __future__ import annotations

import polars as pl
import pytest

import dataset_wrangler.core.transform.commands as commands
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.quality import samples_by_cluster
from dataset_wrangler.core.quality.text_clustering import (
    TextClusterResult,
    _clean_label,
    is_available,
    label_clusters,
)


def test_clustering_libraries_ship_by_default() -> None:
    """sentence-transformers / umap-learn / hdbscan are core dependencies, not an extra.

    Guards the product decision that open-ended text clustering works out of the box.
    """
    assert is_available() is True
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.commands import TextClusterCommand


def _fake_cluster(series, **_kwargs) -> TextClusterResult:
    """Deterministic stand-in: price→0, speed→1, everything else noise (-1)."""
    values = [("" if v is None else str(v)).lower() for v in series.to_list()]
    ids = []
    for v in values:
        if not v:
            ids.append(-1)
        elif any(w in v for w in ("price", "expensive", "cost")):
            ids.append(0)
        elif any(w in v for w in ("slow", "wait", "delay")):
            ids.append(1)
        else:
            ids.append(-1)
    n = len({i for i in ids if i != -1})
    return TextClusterResult(cluster_ids=ids, n_clusters=n, n_noise=ids.count(-1))


@pytest.fixture
def survey() -> Dataset:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "answer": [
                "Too expensive", "the price is high", "service was slow",
                "long wait times", "loved it", None,
            ],
        }
    )
    return Dataset.from_frame(df.lazy(), name="survey")


@pytest.fixture(autouse=True)
def patch_cluster(monkeypatch):
    monkeypatch.setattr(commands, "cluster_texts", _fake_cluster)


def test_adds_cluster_id_column_and_preserves_rows(survey: Dataset) -> None:
    out = TextClusterCommand("answer", min_cluster_size=2).apply(survey).collect()
    assert "answer_cluster_id" in out.columns
    assert out.get_column("answer_cluster_id").to_list() == [0, 0, 1, 1, -1, -1]
    assert out.get_column("id").to_list() == [1, 2, 3, 4, 5, 6]        # order preserved


def test_original_dataset_unchanged(survey: Dataset) -> None:
    TextClusterCommand("answer").apply(survey)
    assert "answer_cluster_id" not in survey.columns                   # immutable


def test_describe_wording(survey: Dataset) -> None:
    cmd = TextClusterCommand("answer", min_cluster_size=2)
    cmd.apply(survey)
    assert cmd.describe() == "Clustered free-text responses in column answer into 2 themes"


def test_labels_add_label_column(survey: Dataset) -> None:
    cmd = TextClusterCommand("answer", 2, labels={0: "Pricing", 1: "Speed"})
    out = cmd.apply(survey).collect()
    assert out.get_column("answer_cluster_label").to_list() == [
        "Pricing", "Pricing", "Speed", "Speed", "Uncategorized", "Uncategorized"
    ]


def test_new_columns_have_the_chosen_name(survey: Dataset) -> None:
    numbered = TextClusterCommand("answer", 2, into="theme").apply(survey).collect()
    assert numbered.columns[-1] == "theme" and numbered["theme"].to_list() == [0, 0, 1, 1, -1, -1]
    command = TextClusterCommand("answer", 2, labels={0: "Price"}, into="theme")
    named = command_from_dict(command.to_dict()).apply(survey).collect()
    assert named.columns[-2:] == ["theme_no", "theme"]
    assert named["theme"].to_list()[:3] == ["Price", "Price", "Theme 2"]
    for code in (command.to_polars(), command.to_pandas()):
        assert "'theme_no'" in code and "'theme'" in code and "cluster_id" not in code
    with pytest.raises(ValueError, match='"id"'):
        TextClusterCommand("answer", 2, into="id").apply(survey)


def test_steps_saved_by_earlier_versions_keep_their_names(survey: Dataset) -> None:
    saved = {"op": "text_cluster", "params": {"column": "answer", "labels": {"0": "Price"}}}
    result = command_from_dict(saved).apply(survey).collect()
    assert result.columns[-2:] == ["answer_cluster_id", "answer_cluster_label"]


def test_serialisation_round_trip() -> None:
    cmd = TextClusterCommand("answer", 4, labels={0: "A", 1: "B"})
    rebuilt = command_from_dict(cmd.to_dict())
    assert isinstance(rebuilt, TextClusterCommand)
    assert rebuilt.min_cluster_size == 4
    assert rebuilt.labels == {0: "A", 1: "B"}         # keys normalised back to ints


def test_codegen_compiles() -> None:
    cmd = TextClusterCommand("answer")
    compile("import polars as pl\ndf=None\n" + cmd.to_polars(), "<p>", "exec")
    compile("import pandas as pd\ndf=None\n" + cmd.to_pandas(), "<pd>", "exec")


def test_names_are_not_carried_over_to_other_answers(survey: Dataset) -> None:
    """Next year's theme 0 is another theme; last year's name for it would be plain wrong."""
    first = TextClusterCommand("answer", 2, labels={0: "Pricing", 1: "Speed", -1: "None"})
    first.apply(survey)
    saved = command_from_dict(first.to_dict())
    again = saved.apply(survey).collect()["answer_cluster_label"].to_list()
    assert again == ["Pricing", "Pricing", "Speed", "Speed", "None", "None"]
    new = Dataset.from_frame(pl.DataFrame({"answer": ["high price", "slow", "nice"]}), name="n")
    assert saved.apply(new).collect()["answer_cluster_label"].to_list() == [
        "Theme 1", "Theme 2", "None"]


@pytest.mark.parametrize("same_answers", [True, False])
def test_exported_code_treats_names_the_same_way(survey: Dataset, same_answers, monkeypatch) -> None:
    command = TextClusterCommand("answer", 2, labels={0: "Pricing", 1: "Speed"})
    command.apply(survey)
    data = survey if same_answers else Dataset.from_frame(pl.DataFrame({"answer": ["price", "slow"]}))
    monkeypatch.setattr(command, "_cluster_code", lambda texts: (
        f"_txt = [str(_t or '').strip() for _t in {texts}]\n"
        f"_ids = {_fake_cluster(data.collect()['answer']).cluster_ids}\n"
    ))
    expected = command.apply(data).collect()["answer_cluster_label"].to_list()
    for library, frame, code in (("pl", data.collect(), command.to_polars()),
                                 ("pd", data.collect().to_pandas(), command.to_pandas())):
        names = {library: __import__({"pl": "polars", "pd": "pandas"}[library]), "df": frame}
        exec(code, names)  # noqa: S102
        assert list(names["df"]["answer_cluster_label"]) == expected


# -- helpers / labelling ------------------------------------------------------------------


def test_samples_by_cluster_skips_noise(survey: Dataset) -> None:
    series = survey.collect().get_column("answer")
    samples = samples_by_cluster(series, _fake_cluster(series).cluster_ids, per_cluster=5)
    assert set(samples) == {0, 1}
    assert "Too expensive" in samples[0]


def test_label_clusters_with_fake_client(survey: Dataset) -> None:
    series = survey.collect().get_column("answer")
    samples = samples_by_cluster(series, _fake_cluster(series).cluster_ids)

    class FakeClient:
        def chat(self, messages, think=True, cancelled=None):
            assert not think
            first, second = messages[-1]["content"].lower().split("[1]")
            assert "expensive" in first and "expensive" not in second
            return "[0]: Pricing concerns\n**1:** \"Speed issues\"\n[7]: Made up"

    labels = label_clusters(samples, FakeClient())
    assert labels == {0: "Pricing concerns", 1: "Speed issues"}


@pytest.mark.parametrize(
    "raw,expected",
    [
        ('  "Pricing Concerns."\nextra', "Pricing Concerns"),
        ("Speed issues", "Speed issues"),
        ("**Delivery**", "Delivery"),
        ('"Cost"', "Cost"),
        ("", ""),
    ],
)
def test_clean_label(raw: str, expected: str) -> None:
    assert _clean_label(raw) == expected
