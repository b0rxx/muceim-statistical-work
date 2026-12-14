"""Reproducible runner for 03d Project: Dynamic Pricing (Juan et al. 2025 + Optional PWL-MILP)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pricing import run_dynamic_pricing_benchmark

from shared.core.io import save_json, save_rows_csv

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    model_metrics, rows = run_dynamic_pricing_benchmark(figures_dir, seed=SEED)
    save_json(results_dir / "demand_model_metrics.json", model_metrics)
    save_rows_csv(results_dir / "pricing_benchmark.csv", [r.to_row() for r in rows])

    print(
        f"[Demand Fit] Linear OLS: RMSE={model_metrics['linear_rmse']:.2f}, R2={model_metrics['linear_r2']:.4f} | "
        f"XGBoost: RMSE={model_metrics['xgb_rmse']:.2f}, R2={model_metrics['xgb_r2']:.4f}"
    )
    for r in rows:
        print(
            f"[T={r.horizon_T:2d}] {r.method:26s} | TrueRev=${r.true_revenue:10,.1f} "
            f"| Gap={r.gap_to_oracle_pct:5.2f}% | Viol={r.inventory_violation:5.1f} | Time={r.solve_time_ms:6.1f}ms"
        )


if __name__ == "__main__":
    main()
