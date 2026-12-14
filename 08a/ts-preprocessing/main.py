"""Reproducible runner for 08a Preprocessing Time Series Data with Python (Optional Act 13)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from src.preprocessing import run_ts_preprocessing_pipeline

from shared.core.io import save_json, save_rows_csv
from shared.data.fetchers import TimeSeriesFetcher


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    results_dir = base_dir / "results"
    figures_dir = base_dir / "figures"

    fetcher = TimeSeriesFetcher()
    google_df = pd.read_csv(fetcher.resolve("google.csv"))
    msft_aapl_df = pd.read_csv(fetcher.resolve("msft_aapl.csv"))
    sp500_df = pd.read_csv(fetcher.resolve("sp500.csv"))

    rows, meta = run_ts_preprocessing_pipeline(google_df, msft_aapl_df, sp500_df, figures_dir)
    save_rows_csv(results_dir / "asset_growth_summary.csv", rows)
    save_json(results_dir / "preprocessing_meta.json", meta)

    print(
        f"[08a] Overlap {meta['overlap_start']}..{meta['overlap_end']} ({meta['n_aligned_bdays']} B-days, "
        f"{meta['market_holidays_filled']} holidays ffilled) | Upsample MAE: ffill={meta['upsample_ffill_mae']:.2f} "
        f"vs interp={meta['upsample_interp_mae']:.2f}"
    )
    for r in rows:
        print(
            f"[08a] {str(r['asset']):6s} | Start={float(r['start_price']):7.2f} -> End={float(r['end_price']):7.2f} "
            f"| Growth={float(r['cum_growth_pct']):+6.2f}% | AnnVol={float(r['ann_volatility_pct']):5.2f}%"
        )


if __name__ == "__main__":
    main()
