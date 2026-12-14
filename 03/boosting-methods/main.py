"""Reproducible runner for Topic 03: Boosting Methods (Acts 8, 9, and 10)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import (
    run_activity_8_boosting_suite,
    run_activity_9_boosting_optimization,
    run_activity_10_xgboost_advanced,
)

from shared.core.io import save_rows_csv

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    clf_res, reg_res = run_activity_8_boosting_suite(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act8_boosting_classification.csv", [r.to_row() for r in clf_res])
    save_rows_csv(results_dir / "act8_boosting_regression.csv", [r.to_row() for r in reg_res])
    for r in clf_res:
        print(f"[Act 8 Clf] {r.model_name:24s} | Acc={r.accuracy:.4f} | AUC={r.roc_auc or 0:.4f} | Fit={r.fit_time_s*1000:.1f}ms")
    for r in reg_res:
        print(f"[Act 8 Reg] {r.model_name:24s} | RMSE={r.rmse:.3f} | R2={r.r2:.4f} | Fit={r.fit_time_s*1000:.1f}ms")

    opt_rows = run_activity_9_boosting_optimization(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act9_boosting_optimization.csv", opt_rows)
    for r in opt_rows:
        print(
            f"[Act 9 Opt] {str(r['strategy']):36s} | Acc={float(r['test_acc']):.4f} "
            f"| AUC={float(r['test_auc']):.4f} | Trees={r['best_trees']} | Time={float(r['runtime_s']):.2f}s"
        )

    adv = run_activity_10_xgboost_advanced(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act10_imbalanced.csv", adv["imbalanced"])
    save_rows_csv(results_dir / "act10_cv_early_stop.csv", adv["cv_es"])
    save_rows_csv(results_dir / "act10_categorical.csv", adv["categorical"])
    for r in adv["imbalanced"]:
        print(
            f"[Act 10 Imb] {str(r['config']):28s} | Acc={float(r['accuracy']):.4f} "
            f"| Prec1={float(r['minority_precision']):.4f} | Rec1={float(r['minority_recall']):.4f} | F1={float(r['minority_f1']):.4f}"
        )
    for r in adv["categorical"]:
        print(
            f"[Act 10 Cat] {str(r['encoding']):44s} | Acc={float(r['test_acc']):.4f} "
            f"| AUC={float(r['test_auc']):.4f} | .ubj_ok={r['ubj_reload_exact']}"
        )


if __name__ == "__main__":
    main()
