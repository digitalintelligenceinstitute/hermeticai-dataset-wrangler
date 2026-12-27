"""Long computations report how far they are, and stop when they are cancelled."""

from __future__ import annotations

import time
from types import SimpleNamespace

import polars as pl
import pytest

from dataset_wrangler.core import downloads
from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.impute import backends
from dataset_wrangler.core.llm import example_questions, readable_part
from dataset_wrangler.core.profiling import profile_dataset
from dataset_wrangler.core.progress import Cancelled, Task, checkpoint, is_cancelled, part, running

# -- the task itself --------------------------------------------------------------------------


def test_without_a_task_a_checkpoint_does_nothing() -> None:
    checkpoint(0.5, "note")
    assert not is_cancelled()


def test_parts_add_up_to_the_whole() -> None:
    seen = []
    with running(Task()) as task:
        for number in range(2):
            with part(number, 2):
                for fraction in (0.0, 0.5, 1.0):
                    checkpoint(fraction, f"part {number}")
                    seen.append(task.fraction)
    assert seen == [0.0, 0.25, 0.5, 0.5, 0.75, 1.0]
    assert task.note == "part 1"
    checkpoint(0.1)  # after the block nobody listens any more
    assert task.fraction == 1.0


def test_a_cancelled_task_ends_at_the_next_checkpoint() -> None:
    task = Task()
    with running(task), pytest.raises(Cancelled):
        checkpoint(0.2)
        task.cancel()
        assert is_cancelled()
        checkpoint(0.4)
    assert task.fraction == 0.2


# -- downloads --------------------------------------------------------------------------------


@pytest.fixture
def hub(monkeypatch):
    """A download of 100 bytes in four pieces, through the progress bar the program hands over."""
    import huggingface_hub
    from huggingface_hub import constants

    calls = SimpleNamespace(pieces=0, plain_http=None, error=None)

    def download(repo: str, file: str, tqdm_class: type) -> str:
        calls.plain_http = constants.HF_HUB_DISABLE_XET
        if calls.error is not None:
            raise calls.error
        with tqdm_class(total=100, initial=0, disable=True) as bar:
            for _ in range(4):
                calls.pieces += 1
                bar.update(25)
        return file

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(downloads, "missing_bytes", lambda repo, file, size: size)
    before = constants.HF_HUB_DISABLE_XET
    yield calls
    assert constants.HF_HUB_DISABLE_XET == before


def test_a_download_says_how_far_it_is(hub) -> None:
    with running(Task()) as task:
        downloads.fetch("some/model", "weights.bin")
    assert (task.fraction, hub.pieces, hub.plain_http) == (1.0, 4, True)
    assert "0 MB" in task.note


def test_a_download_can_be_stopped(hub, monkeypatch) -> None:
    task = Task()
    monkeypatch.setattr(downloads, "size_text", lambda size: task.cancel() or "")
    with running(task), pytest.raises(Cancelled):
        downloads.fetch("some/model", "weights.bin")
    assert hub.pieces == 1  # the second one was not taken


def test_a_failed_download_is_explained(hub) -> None:
    import httpx

    hub.error = httpx.ConnectError("[Errno 11001] getaddrinfo failed")
    with pytest.raises(RuntimeError, match="internet"):
        downloads.fetch("some/model", "weights.bin")


def test_a_model_that_is_here_is_not_downloaded(hub, monkeypatch) -> None:
    monkeypatch.setattr(downloads, "missing_bytes", lambda repo, file, size: 0)
    downloads.fetch("some/model", "weights.bin")
    assert hub.plain_http is None


# -- the big model in memory ------------------------------------------------------------------


@pytest.fixture
def weights(monkeypatch):
    holder = backends._Weights()
    holder.loads = []
    monkeypatch.setattr(holder, "_pytorch_build", lambda: None)
    monkeypatch.setattr(
        backends, "_load_tabfm_weights", lambda kind: holder.loads.append(kind) or object())
    yield holder
    holder.release()


def test_one_model_is_kept_until_it_is_let_go(weights) -> None:
    first = weights.get("regression")
    assert weights.get("regression") is first and weights.loads == ["regression"]
    weights.get("classification")
    assert weights.loads == ["regression", "classification"]
    weights.release()
    assert not weights.loaded


def test_an_unused_model_leaves_the_memory_by_itself(weights) -> None:
    weights.idle_seconds = 0.05
    weights.get("regression")
    assert weights.loaded
    deadline = time.monotonic() + 5
    while weights.loaded and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not weights.loaded


def test_a_prediction_reports_each_layer_and_can_be_stopped(monkeypatch) -> None:
    torch = pytest.importorskip("torch")

    class MultiheadAttentionBlock(torch.nn.Module):
        def forward(self, x):
            return x + 1

    model = torch.nn.Sequential(*(MultiheadAttentionBlock() for _ in range(4)))
    monkeypatch.setattr(backends.tabfm_weights, "layers", backends._watch(model))
    assert backends.tabfm_weights.layers == 4
    backend = backends.TabFMBackend(n_estimators=1)
    seen = []

    def predict(x):
        for layer in model:
            x = layer(x)
            seen.append(task.fraction)
            if len(seen) == cancel_after:
                task.cancel()
        return x

    backend._model = SimpleNamespace(predict=predict)
    try:
        cancel_after, task = 0, Task()
        with running(task):
            assert backend.predict(torch.zeros(1)).item() == 4
        assert seen == [0.25, 0.5, 0.75, 1.0]
        seen.clear()
        cancel_after, task = 2, Task()
        with running(task), pytest.raises(Cancelled):
            backend.predict(torch.zeros(1))
        assert seen == [0.25, 0.5]
        assert model(torch.zeros(1)).item() == 4  # outside a prediction nothing listens
    finally:
        backends.tabfm_weights.release()


# -- an answer while it is being written --------------------------------------------------------


@pytest.mark.parametrize(("raw", "shown"), [
    ("", ("", False)),
    ("There are 3 gaps", ("There are 3 gaps", False)),
    ("There are 3 gaps ``", ("There are 3 gaps", False)),
    ("Let me see.\n```json\n{\"mess", ("Let me see.", True)),
    ('```json\n{"message": "I will drop \\"a\\" and', ('I will drop "a" and', True)),
    ('{"message": "Line\\nnext\\', ("Line\nnext", True)),
    ('{"message": "Done.", "commands": [{"op": "drop', ("Done.", True)),
])
def test_only_the_readable_part_of_a_draft_is_shown(raw: str, shown: tuple[str, bool]) -> None:
    assert readable_part(raw) == shown


# -- example questions ------------------------------------------------------------------------


def _questions(**columns: list) -> str:
    dataset = Dataset.from_frame(pl.DataFrame(columns))
    return "\n".join(example_questions(profile_dataset(dataset)))


def test_examples_are_about_the_open_data() -> None:
    text = _questions(
        m1=[1, 2, 3, 4, 5] * 4, m2=[5, 4, 3, 2, 1] * 4, m3=[1, 3, 5, 2, 4] * 4,
        income=[None, 1000, 2000, 3000, 4000] * 4,
        city=["Boston", "boston", "Paris", "Paris", "Rome"] * 4,
    )
    assert "m1" in text and "m3" in text and "income" in text and "city" in text


def test_there_are_examples_for_tidy_data_too() -> None:
    text = _questions(id=list(range(30)), note=[f"text {i}" for i in range(30)])
    assert len(text.splitlines()) == 3 and "note" not in text
