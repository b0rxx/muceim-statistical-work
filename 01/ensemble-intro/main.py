"""Reproducible runner for 01 Intro to Ensemble Learning (Activities 1, 2, and 3)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import (
    run_activity_1_bias_variance,
    run_activity_2_bagging_boosting_diversity,
    run_activity_3_voting_stacking,
)

from shared.core.io import save_rows_csv

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    # Activity 1: Bias-Variance decomposition
    bv_points = run_activity_1_bias_variance(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act1_bias_variance.csv", [p.to_row() for p in bv_points])
    best_bv = min(bv_points, key=lambda p: p.total_mse)
    print(
        f"[Act 1] Best polynomial degree={best_bv.complexity} "
        f"(Bias^2={best_bv.bias_sq:.4f}, Var={best_bv.variance:.4f}, Test MSE={best_bv.total_mse:.4f})"
    )

    # Activity 2: Bagging vs. Boosting & Model Diversity
    reg_rows, div_rows = run_activity_2_bagging_boosting_diversity(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act2_bagging_vs_boosting.csv", [r.to_row() for r in reg_rows])
    save_rows_csv(results_dir / "act2_model_diversity.csv", div_rows)
    for r in reg_rows:
        print(f"[Act 2a] {r.method:32s} | Train RMSE={r.train_rmse:.4f} | Test RMSE={r.test_rmse:.4f}")
    for d in div_rows:
        print(
            f"[Act 2b] {str(d['model']):42s} | Acc={float(d['test_accuracy']):.4f} "
            f"| Disagreement={float(d['avg_pairwise_disagreement']):.4f}"
        )

    # Activity 3: Voting, Stacking, Bagging & Boosting benchmark
    clf_results = run_activity_3_voting_stacking(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act3_ensemble_benchmark.csv", [r.to_row() for r in clf_results])
    for res in clf_results:
        cv_acc = float(res.metadata["cv5_acc_mean"])
        print(
            f"[Act 3] {res.model_name:22s} | CV5={cv_acc:.4f} | Test Acc={res.accuracy:.4f} "
            f"| F1={res.f1:.4f} | AUC={res.roc_auc or 0.0:.4f} | Fit={res.fit_time_s * 1000:.1f}ms"
        )


if __name__ == "__main__":
    main()
