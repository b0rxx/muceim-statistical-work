"""Reproducible runner for 02 Bagging Techniques: Random Forest & Extra Trees (Acts 4-6)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiments import (
    run_activity_4_bootstrap_clt,
    run_activity_5_rf_vs_et,
    run_activity_6_optimization,
)

from shared.core.io import save_rows_csv

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    clt_rows, cis = run_activity_4_bootstrap_clt(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act4_clt_convergence.csv", clt_rows)
    save_rows_csv(results_dir / "act4_bootstrap_cis.csv", [c.to_row() for c in cis])
    for r in clt_rows:
        print(
            f"[Act 4 CLT] n={r['sample_size']:2d} | emp_var={r['empirical_var']:.2f} "
            f"vs theo={r['theoretical_clt_var']:.2f} | skew={r['skewness']:.3f} | unique={r['bootstrap_unique_pct']:.1f}%"
        )
    for c in cis:
        print(
            f"[Act 4 CI ] {c.statistic:8s} | true={c.true_value:.2f} | est={c.sample_estimate:.2f} "
            f"| 95%CI=[{c.ci_low:.2f}, {c.ci_high:.2f}] | hit={c.contains_true}"
        )

    clf_res, reg_res = run_activity_5_rf_vs_et(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act5_rf_et_classification.csv", [r.to_row() for r in clf_res])
    save_rows_csv(results_dir / "act5_rf_et_regression.csv", [r.to_row() for r in reg_res])
    for r in clf_res:
        print(
            f"[Act 5 Clf] {r.model_name:22s} | Acc={r.accuracy:.4f} | F1={r.f1:.4f} "
            f"| AUC={r.roc_auc or 0.0:.4f} | Fit={r.fit_time_s * 1000:.1f}ms"
        )
    for r in reg_res:
        print(
            f"[Act 5 Reg] {r.model_name:22s} | RMSE={r.rmse:.2f} | MAE={r.mae:.2f} "
            f"| R2={r.r2:.4f} | Fit={r.fit_time_s * 1000:.1f}ms"
        )

    opt_rows, oob_hist = run_activity_6_optimization(figures_dir, seed=SEED)
    save_rows_csv(results_dir / "act6_optimization_summary.csv", opt_rows)
    save_rows_csv(results_dir / "act6_oob_history.csv", oob_hist)
    for r in opt_rows:
        print(
            f"[Act 6 Opt] {str(r['strategy']):34s} | CV/OOB={float(r['cv_acc']):.4f} "
            f"| TestAcc={float(r['test_acc']):.4f} | AUC={float(r['roc_auc']):.4f} "
            f"| Time={float(r['fit_time_s']):.2f}s ({r['n_fits']} fits)"
        )


if __name__ == "__main__":
    main()
