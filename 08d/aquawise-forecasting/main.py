"""Reproducible runner for 08d Project: AQUAWISE Smart Water Forecasting."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.benchmark import run_aquawise_benchmark

from shared.core.io import save_rows_csv
from shared.data.fetchers import TimeSeriesFetcher

SEED = 42


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    meter_path = TimeSeriesFetcher().resolve("meter_data_test.csv")
    df = pd.read_csv(meter_path)
    rows = run_aquawise_benchmark(df, figures_dir, seed=SEED)
    save_rows_csv(results_dir / "aquawise_rolling_benchmark.csv", [r.to_row() for r in rows])

    for r in rows:
        print(
            f"[h={r.horizon_days:2d}d] {r.model_name:30s} | RollMAE={r.mean_mae:5.2f} "
            f"| RollRMSE={r.mean_rmse:5.2f} | RollMAPE={r.mean_mape:5.2f}% "
            f"| Last7MAPE={r.last_fold_mape:5.2f}% | Fit={r.avg_fit_ms:6.1f}ms"
        )


if __name__ == "__main__":
    main()
