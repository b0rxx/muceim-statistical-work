"""Reproducible runner for 03c Project: Parametric Hurricane Losses Prediction (Kingston Hotel)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.pipeline import build_event_feature_table, run_hurricane_hybrid_benchmark

from shared.core.io import save_json, save_rows_csv
from shared.data.fetchers import HurricaneLossFetcher

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    fetcher = HurricaneLossFetcher()
    cat_path = fetcher.resolve("stochastic_catalogue.csv")
    elt_path = fetcher.resolve("elt_singleasset_KingstonHotel.csv")
    print(f"Loading catalogue ({cat_path.name}) and ELT ({elt_path.name})...")

    df_events = pd.read_csv(cat_path)
    df_losses = pd.read_csv(elt_path)
    df_merged = build_event_feature_table(df_events, df_losses, n_closest=15)
    counts = df_merged["class"].value_counts().sort_index().to_dict()
    print(f"Built event feature table: {df_merged.shape} | class counts={counts}")

    stage_a, stage_b, summary = run_hurricane_hybrid_benchmark(df_merged, figures_dir, seed=SEED)
    save_rows_csv(results_dir / "stage_a_classification.csv", [r.to_row() for r in stage_a])
    save_rows_csv(results_dir / "stage_b_regression.csv", [r.to_row() for r in stage_b])
    save_json(results_dir / "hybrid_summary.json", summary)

    for r in stage_a:
        print(
            f"[Stage A] {r.model_name:32s} | MacroF1={r.macro_f1:.4f} | "
            f"Rec(1)={r.recall_c1:.3f} F1(1)={r.f1_c1:.3f} | Rec(2)={r.recall_c2:.3f} F1(2)={r.f1_c2:.3f} | Fit={r.fit_time_s:.2f}s"
        )
    for r in stage_b:
        print(
            f"[Stage B] {r.model_name:20s} | 5-fold MAE=${r.cv_mae_usd:,.0f} | "
            f"RMSE=${r.cv_rmse_usd:,.0f} | R2={r.cv_r2:.4f} | Fit={r.fit_time_s:.2f}s"
        )
    print(
        f"[End2End] Actual Payout=${summary['test_total_actual_payout_usd']:,.0f} | "
        f"Circle Basis Risk=${summary['test_circle_basis_risk_usd']:,.0f} | "
        f"Hybrid ML Basis Risk=${summary['test_hybrid_basis_risk_usd']:,.0f} "
        f"({summary['basis_risk_reduction_vs_circle_pct']:+.1f}% vs Circle)"
    )


if __name__ == "__main__":
    main()
