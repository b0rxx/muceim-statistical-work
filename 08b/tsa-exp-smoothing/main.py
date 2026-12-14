"""Reproducible runner for 08b TSA 101 and Exponential Smoothing (Optional Acts 14-15)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.smoothing import run_tsa_101_and_smoothing

from shared.core.io import save_rows_csv
from shared.data.fetchers import TimeSeriesFetcher


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    fetcher = TimeSeriesFetcher()
    air_df = pd.read_csv(fetcher.resolve("AirPassengers.csv"))
    river_df = pd.read_csv(fetcher.resolve("Riverc.csv"))

    act14_rows, act15_rows = run_tsa_101_and_smoothing(air_df, river_df, figures_dir, horizon=24)
    save_rows_csv(results_dir / "act14_ma_trend_accuracy.csv", act14_rows)
    save_rows_csv(results_dir / "act15_exp_smoothing_benchmark.csv", act15_rows)

    for r in act14_rows:
        print(
            f"[Act 14] {str(r['series_method']):30s} | MAD={float(r['MAD']):6.2f} "
            f"| MSD={float(r['MSD']):9.2f} | MAPE={float(r['MAPE']):5.2f}%"
        )
    for r in act15_rows:
        print(
            f"[Act 15] {str(r['method']):28s} | a={float(r['alpha']):.2f} g={float(r['gamma_trend']):.2f} "
            f"d={float(r['delta_seasonal']):.2f} | MAD={float(r['MAD']):6.2f} | RMSE={float(r['RMSE']):6.2f} | MAPE={float(r['MAPE']):5.2f}%"
        )


if __name__ == "__main__":
    main()
