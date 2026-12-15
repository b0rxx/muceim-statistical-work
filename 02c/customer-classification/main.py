"""Reproducible runner for 02c Project: Customer Classification (Soriano 2024 + Solly 2026)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.optimization import run_ine_pca_extension, run_top_models_optimization
from src.pipeline import (
    prepare_insurance_split,
    run_customer_classification_benchmark,
    select_union_features,
)

from shared.core.io import save_json, save_rows_csv
from shared.data.fetchers import InsuranceCustomerFetcher

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    csv_path = InsuranceCustomerFetcher().resolve("BBDD_V7_SINCO_SoftImputer.csv")
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    split = prepare_insurance_split(df, seed=SEED)
    print(
        f"Split ready: train={len(split.X_train):,}, val={len(split.X_val):,}, test={len(split.X_test):,} "
        f"| loss_rate={split.y_test.mean()*100:.2f}% | base_test_profit=EUR {split.kpi_test.sum():,.0f} "
        f"| max_test_profit=EUR {split.kpi_test[split.kpi_test > 0].sum():,.0f}"
    )

    union_feats = select_union_features(split, min_importance=0.01, seed=SEED)
    print(f"Union Feature Selection selected {len(union_feats)} features: {union_feats}")
    save_json(
        results_dir / "dataset_summary.json",
        {
            "n_train": len(split.X_train),
            "n_val": len(split.X_val),
            "n_test": len(split.X_test),
            "n_raw_features": split.X_train.shape[1],
            "n_selected_features": len(union_feats),
            "selected_features": union_feats,
            "test_loss_rate": float(split.y_test.mean()),
            "base_test_profit_eur": float(split.kpi_test.sum()),
            "max_test_profit_eur": float(split.kpi_test[split.kpi_test > 0].sum()),
        },
    )

    rows = run_customer_classification_benchmark(split, union_feats, figures_dir, seed=SEED)
    save_rows_csv(results_dir / "model_benchmark.csv", [r.to_row() for r in rows])
    for r in rows:
        print(
            f"[{r.group:21s}] {r.model_name:27s} | ValAUC={r.val_auc:.4f} | TestAUC={r.test_auc:.4f} "
            f"| Excl={r.excluded_pct:4.1f}% | Profit=EUR {r.est_profit_eur:10,.0f} ({r.profit_pct_max:4.1f}%) "
            f"| Fit={r.fit_time_s:5.2f}s"
        )

    print("\n--- Model Optimization on Top-4 Table 1 Models (RandomizedSearch + 5-Fold CV + ES + OOF Stacking) ---")
    opt_rows, fi_rows = run_top_models_optimization(
        split, union_feats, figures_dir, baseline_rows=rows, seed=SEED
    )
    save_rows_csv(results_dir / "model_optimization_top4.csv", [r.to_row() for r in opt_rows])
    save_rows_csv(results_dir / "feature_importance_consensus.csv", fi_rows)
    for r in opt_rows:
        print(
            f"[{r.strategy:23s}] {r.model_name:32s} | OOF={r.oof_auc:.4f}±{r.cv_auc_std:.4f} "
            f"| TestAUC={r.test_auc:.4f} | PR={r.test_pr_auc:.3f} | Excl={r.excluded_pct:4.1f}% "
            f"| Profit=EUR {r.est_profit_eur:10,.0f} ({r.profit_pct_max:4.1f}%) | BestIter={r.avg_best_iter:5.1f} | {r.total_fit_time_s:5.1f}s"
        )

    print("\n--- Selective INE-Block PCA Extension (>=80% variance threshold) ---")
    ine_var_rows, ine_abl_rows = run_ine_pca_extension(split, union_feats, figures_dir, variance_threshold=0.80, seed=SEED)
    save_rows_csv(results_dir / "ine_pca_variance.csv", ine_var_rows)
    save_rows_csv(results_dir / "ine_pca_ablation.csv", ine_abl_rows)
    for r in ine_abl_rows:
        print(
            f"[INE-PCA] {str(r['configuration']):30s} | TestAUC={float(r['test_auc']):.4f} "
            f"| OOFExcl={float(r['oof_excluded_pct']):4.1f}% | Profit(OOF)=EUR {float(r['profit_oof_thr_eur']):10,.0f} "
            f"| Profit(@8%)=EUR {float(r['profit_exact_8pct_eur']):10,.0f}"
        )


if __name__ == "__main__":
    main()
