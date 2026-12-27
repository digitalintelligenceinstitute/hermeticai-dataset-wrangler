"""Model-based (AI) imputation: sklearn backend, task detection, laziness, the command."""

from __future__ import annotations

import polars as pl
import pytest

from dataset_wrangler.core.engine import Dataset
from dataset_wrangler.core.impute import ImputeError, available_backends, impute_column
from dataset_wrangler.core.impute import backends
from dataset_wrangler.core.impute.backends import ImputeBackendError, get_backend
from dataset_wrangler.core.impute.imputer import detect_task
from dataset_wrangler.core.transform.base import command_from_dict
from dataset_wrangler.core.transform.impute_commands import AIImpute


@pytest.fixture
def holey() -> Dataset:
    # income is a clean function of age & edu; gender depends on height. Both have missing values.
    ages = [20 + (i % 45) for i in range(200)]
    edus = [8 + (i % 12) for i in range(200)]
    income = [1000 + a * 40 + e * 120 for a, e in zip(ages, edus)]
    heights = [160 + (i % 25) for i in range(200)]
    gender = ["F" if h < 172 else "M" for h in heights]
    df = pl.DataFrame(
        {"age": ages, "edu": edus, "income": income, "height": heights, "gender": gender}
    ).with_columns(
        pl.when(pl.int_range(pl.len()) % 5 == 0).then(None).otherwise(pl.col("income")).alias("income"),
        pl.when(pl.int_range(pl.len()) % 7 == 0).then(None).otherwise(pl.col("gender")).alias("gender"),
    )
    return Dataset.from_frame(df.lazy(), name="holey")


def test_tabfm_runs_in_a_format_the_processor_knows(monkeypatch) -> None:
    """bfloat16, its default, is emulated on most desktop processors and took five times as long."""
    import tabfm

    calls = []
    monkeypatch.setattr(tabfm.tabfm_v1_0_0_pytorch, "load", lambda **k: calls.append(k) or "weights")
    backends._load_tabfm_weights.cache_clear()
    try:
        assert backends._load_tabfm_weights("regression") == "weights"
    finally:
        backends._load_tabfm_weights.cache_clear()
    assert calls == [{"model_type": "regression", "dtype": None, "use_cache": False}]
    assert "dtype=None" in AIImpute("a", "tabfm").to_polars()  # the script gives the same values


def test_both_backends_ship_by_default() -> None:
    """Both imputation backends are core dependencies — TabFM is no longer an opt-in extra."""
    backends = {b["name"]: b for b in available_backends()}
    assert backends["hgb"]["available"] is True
    assert backends["tabfm"]["available"] is True


def test_tabfm_backend_uses_a_cpu_practical_ensemble() -> None:
    """TabFM defaults to 32 in-context estimators; on CPU that costs ~46x runtime for no measurable
    accuracy gain, so we ship a small ensemble and a context cap."""
    from dataset_wrangler.core.impute.backends import TabFMBackend

    backend = TabFMBackend()
    assert backend._n_estimators < 32
    assert backend._max_context_rows is not None


def test_task_detection(holey: Dataset) -> None:
    assert detect_task(holey.dtype_of("income")) == "regression"
    assert detect_task(holey.dtype_of("gender")) == "classification"


def test_regression_impute_fills_all_and_stays_lazy(holey: Dataset) -> None:
    before = holey.collect().get_column("income").null_count()
    assert before > 0
    new_lf, result = impute_column(holey, "income", backend="hgb", feature_columns=["age", "edu"])
    assert isinstance(new_lf, pl.LazyFrame)          # laziness preserved
    filled = new_lf.collect()
    assert filled.get_column("income").null_count() == 0
    assert result.n_imputed == before
    assert filled.columns == holey.columns           # other columns untouched


def test_classification_impute_keeps_valid_labels(holey: Dataset) -> None:
    out = AIImpute("gender", "hgb", feature_columns=["height", "age"]).apply(holey).collect()
    assert out.get_column("gender").null_count() == 0
    assert set(out.get_column("gender").unique().to_list()) <= {"F", "M"}


def test_integer_target_imputes_as_integer(holey: Dataset) -> None:
    # age has no missing, so imputing a partly-missing int column: make one.
    ds = Dataset.from_frame(
        holey.frame.with_columns(
            pl.when(pl.int_range(pl.len()) % 4 == 0).then(None).otherwise(pl.col("edu")).alias("edu")
        )
    )
    out = impute_column(ds, "edu", backend="hgb", feature_columns=["age", "income"])[0].collect()
    assert out.get_column("edu").null_count() == 0
    assert out.get_column("edu").dtype.is_integer()


def test_no_missing_returns_unchanged() -> None:
    ds = Dataset.from_frame(pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}))
    lf, result = impute_column(ds, "a", backend="hgb")
    assert result.n_imputed == 0
    assert lf.collect().get_column("a").to_list() == [1, 2, 3]


def test_requires_feature_columns() -> None:
    ds = Dataset.from_frame(pl.DataFrame({"a": [1, None, 3]}))
    with pytest.raises(ImputeError):
        impute_column(ds, "a", backend="hgb")


def test_unknown_backend_raises() -> None:
    with pytest.raises(ImputeBackendError):
        get_backend("does_not_exist")


def test_command_round_trip() -> None:
    cmd = AIImpute("income", "tabfm", ["age", "edu"], task="regression", max_train_rows=1000)
    rebuilt = command_from_dict(cmd.to_dict())
    assert isinstance(rebuilt, AIImpute)
    assert rebuilt.backend == "tabfm"
    assert rebuilt.feature_columns == ["age", "edu"]


def test_command_codegen_compiles() -> None:
    cmd = AIImpute("income", "hgb", ["age", "edu"])
    compile("import polars as pl\ndf=None\n" + cmd.to_polars(), "<p>", "exec")
    compile("import pandas as pd\ndf=None\n" + cmd.to_pandas(), "<pd>", "exec")
