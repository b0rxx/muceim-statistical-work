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
