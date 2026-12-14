"""Reproducible runner for 08c TSA with ARIMA and SARIMAX Models (Optional Acts 16-17)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.arima_pipeline import run_arima_sarimax_study

from shared.core.io import save_rows_csv
from shared.data.fetchers import TimeSeriesFetcher


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    fetcher = TimeSeriesFetcher()
    air_df = pd.read_csv(fetcher.resolve("AirPassengers.csv"))
    meter_df = pd.read_csv(fetcher.resolve("meter_data_test.csv"))

    adf_res, cands, bench = run_arima_sarimax_study(air_df, meter_df, figures_dir)
    save_rows_csv(results_dir / "adf_stationarity.csv", [a.to_row() for a in adf_res])
    save_rows_csv(results_dir / "auto_sarima_grid.csv", [c.to_row() for c in cands])
    save_rows_csv(results_dir / "arima_sarimax_benchmark.csv", bench)

    for a in adf_res:
        print(
            f"[ADF] {a.series_name:28s} | stat={a.adf_statistic:7.3f} | p={a.p_value:.4f} | stationary={a.is_stationary_5pct}"
        )
    for b in bench:
        print(
            f"[Bench] {str(b['dataset']):22s} | {str(b['model']):30s} | AIC={float(b['aic']):7.1f} "
            f"| MAD={float(b['MAD']):6.2f} | RMSE={float(b['RMSE']):6.2f} | MAPE={float(b['MAPE']):5.2f}%"
        )


if __name__ == "__main__":
    main()
