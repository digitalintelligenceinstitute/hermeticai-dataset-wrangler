"""Heavy commands (model fit / embedding) run off the main thread and don't block the UI."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # noqa: E402

import polars as pl  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QThreadPool  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from dataset_wrangler.core.config import AppSettings  # noqa: E402
from dataset_wrangler.core.engine import Dataset  # noqa: E402
from dataset_wrangler.core.history import History  # noqa: E402
from dataset_wrangler.core.transform.commands import DropColumns  # noqa: E402
from dataset_wrangler.core.transform.impute_commands import AIImpute  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _pump(qapp) -> None:
    QThreadPool.globalInstance().waitForDone(20000)
    for _ in range(50):
        qapp.processEvents()


def _window(app):
    from dataset_wrangler.ui.main_window import MainWindow
    from dataset_wrangler.ui.session import Session

    ages = [20 + (i % 45) for i in range(120)]
    edu = [8 + (i % 12) for i in range(120)]
    income = [1000 + a * 40 + e * 120 for a, e in zip(ages, edu)]
    df = pl.DataFrame({"age": ages, "edu": edu, "income": income}).with_columns(
        pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(pl.col("income")).alias("income")
    )
    win = MainWindow(Session(AppSettings()))
    win.session.history = History(Dataset.from_frame(df.lazy(), name="d"))
    win._refresh_all(win.session.recompute_profile())
    return win


def test_ai_impute_is_heavy() -> None:
    assert AIImpute("income").heavy is True
    assert DropColumns(["x"]).heavy is False


def test_heavy_command_runs_async_and_completes(app) -> None:
    win = _window(app)
    win._apply_command(AIImpute("income", "hgb", feature_columns=["age", "edu"]))
    # Dispatched asynchronously: the window is marked busy immediately, not after the model runs.
    assert win._busy is True

    _pump(app)   # apply worker
    _pump(app)   # reprofile worker

    assert win._busy is False
    assert win.session.dataset.collect().get_column("income").null_count() == 0
    assert len(win.session.history.entries()) == 1
    win.close()


def test_light_command_stays_synchronous(app) -> None:
    win = _window(app)
    win._apply_command(DropColumns(["edu"]))
    # Light commands apply inline; no busy state is entered.
    assert win._busy is False
    assert "edu" not in win.session.dataset.columns
    win.close()
