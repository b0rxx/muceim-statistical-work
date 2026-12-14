"""Offline unit tests for Companion A exercises (Block A1+)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from shared.algorithms.ensembles.bias_variance import decompose_bias_variance
from shared.algorithms.ensembles.builders import build_ensemble_suite


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_topic_01_ensemble_intro(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "01" / "ensemble-intro" / "src" / "experiments.py", "exp_01")

    # Fast smoke check of bias-variance decomposition
    bv = decompose_bias_variance(
        mod._poly_factory,
        [1, 5],
        mod.true_nonlinear_signal,
        n_train=40,
        n_test=60,
        n_trials=12,
        seed=42,
    )
    assert len(bv) == 2
    assert bv[0].bias_sq > bv[1].bias_sq

    # Full activities smoke test into tmp_path
    reg_rows, div_rows = mod.run_activity_2_bagging_boosting_diversity(tmp_path, seed=42)
    assert len(reg_rows) == 4
    assert reg_rows[1].test_rmse < reg_rows[0].test_rmse  # Bagging improves over single deep tree
    assert len(div_rows) == 6
    assert (tmp_path / "act2_bagging_vs_boosting.png").exists()
    assert (tmp_path / "act2_model_diversity_moons.png").exists()

    suite = build_ensemble_suite(seed=42)
    assert {"Hard Voting", "Soft Voting", "Weighted Soft Voting", "Stacking (LR meta)"} <= set(suite.keys())


def test_topic_02_bagging_rf_et(tmp_path: Path) -> None:
    import numpy as np
    from sklearn.datasets import make_classification

    from shared.algorithms.ensembles.bagging import (
        bootstrap_percentile_ci,
        fit_rf_with_oob_early_stopping,
    )

    rng = np.random.default_rng(42)
    sample = rng.normal(loc=50.0, scale=10.0, size=60)
    ci, dist = bootstrap_percentile_ci(
        sample, lambda a: float(np.mean(a)), name="Mean", true_value=50.0, n_resamples=300, seed=42
    )
    assert len(dist) == 300
    assert ci.ci_low < ci.ci_high

    X, y = make_classification(n_samples=200, n_features=12, n_informative=6, random_state=42)
    rf, hist, stopped = fit_rf_with_oob_early_stopping(
        X[:140], y[:140], X[140:], y[140:], min_trees=15, max_trees=45, step=5, patience=3, seed=42
    )
    assert rf.n_estimators >= 15
    assert len(hist) >= 1 and stopped <= 45


def test_topic_02c_customer_classification_pipeline(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "02c" / "customer-classification" / "src" / "pipeline.py", "pipe_02c")

    rng = np.random.default_rng(42)
    n = 300
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    # Construct correlated AAP KPI (approx 20% negative)
    kpi = 180.0 + 140.0 * f0 - 90.0 * f1 + rng.normal(0.0, 120.0, size=n)
    data = {f"feat_{i}": rng.normal(size=n) for i in range(10)}
    data["feat_0"] = f0
    data["feat_1"] = f1
    data["SINCO"] = 1
    data["PrimaTotalPoliza"] = 500.0
    data["BMA_pol"] = kpi
    data["BMA_corregido"] = kpi
    df = pd.DataFrame(data)

    split = mod.prepare_insurance_split(df, seed=42)
    assert "PrimaTotalPoliza" not in split.X_train.columns
    assert "BMA_corregido" not in split.X_train.columns
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == n

    feats = mod.select_union_features(split, min_importance=0.05, seed=42)
    assert len(feats) >= 2
    rows = mod.run_customer_classification_benchmark(split, feats, tmp_path, seed=42, fast_mode=True)
    assert len(rows) == 13
    assert (tmp_path / "fig1_profit_and_roc.png").exists()
    assert (tmp_path / "fig2_omission_profit_curve.png").exists()
