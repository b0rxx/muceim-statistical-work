"""Original pandas Time Series preprocessing workflow on real equity datasets (08a)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shared.core.plotting import PALETTE, configure_plot_style, save_figure


def run_ts_preprocessing_pipeline(
    google_df: pd.DataFrame,
    msft_aapl_df: pd.DataFrame,
    sp500_df: pd.DataFrame,
    figures_dir: Path,
) -> tuple[list[dict[str, float | str | int]], dict[str, object]]:
    """Illustrate Timestamp/Period, date_range, shift/div/sub/mul, concat, asfreq, and resample."""
    # 1. Timestamp, Period, date_range, string-to-datetime conversion
    t_demo = pd.Timestamp("2015-06-15")
    p_demo = pd.Period("2015-06", freq="M")
    calendar_grid = pd.date_range("2014-01-02", "2017-12-29", freq="B")

    g = google_df.copy()
    g["Date"] = pd.to_datetime(g["Date"])
    g = g.set_index("Date").sort_index().rename(columns={"Close": "GOOG"})

    ma = msft_aapl_df.copy()
    ma["date"] = pd.to_datetime(ma["date"])
    ma = ma.set_index("date").sort_index()

    sp = sp500_df.copy()
    sp["date"] = pd.to_datetime(sp["date"])
    sp = sp.set_index("date").sort_index()

    # 2. Inner-aligned multi-asset concat on overlapping period (2014-2016)
    panel = pd.concat([g["GOOG"], ma["AAPL"], ma["MSFT"], sp["SP500"]], axis=1, join="inner").dropna()
    panel_b = panel.asfreq("B")  # exposes market holidays as NaN (upsampling to business-day grid)
    missing_holidays = int(panel_b["GOOG"].isna().sum())
    panel_ffill = panel_b.ffill()

    # 3. Shift, div, sub, mul: daily returns, 1-month lagged ratio, and base-100 normalization
    normalized = panel_ffill.div(panel_ffill.iloc[0]).mul(100.0)
    daily_ret = panel_ffill.div(panel_ffill.shift(1)).sub(1.0).mul(100.0).dropna()
    rolling_vol_30d = daily_ret.rolling(30).std() * np.sqrt(252.0)

    # 4. Downsampling via resample (Monthly mean & Quarterly OHLC/mean) + Upsampling (Quarterly -> Daily interp)
    monthly_mean = panel_ffill.resample("ME").mean()
    quarterly_close = panel_ffill["GOOG"].resample("QE").last()
    upsampled_ffill = quarterly_close.asfreq("B").ffill()
    upsampled_interp = quarterly_close.asfreq("B").interpolate(method="time")

    # Summary statistics table per series
    summary_rows: list[dict[str, float | str | int]] = []
    for col in panel_ffill.columns:
        s = panel_ffill[col]
        r = daily_ret[col]
        cum_growth = float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0)
        ann_vol = float(r.std() * np.sqrt(252.0))
        sharpe_proxy = float((r.mean() * 252.0) / max(1e-9, ann_vol))
        summary_rows.append(
            {
                "asset": col,
                "n_bdays": int(len(s)),
                "start_price": float(s.iloc[0]),
                "end_price": float(s.iloc[-1]),
                "cum_growth_pct": cum_growth,
                "mean_daily_ret_pct": float(r.mean()),
                "ann_volatility_pct": ann_vol,
                "return_vol_ratio": sharpe_proxy,
            }
        )

    # Figure 1: Base-100 Normalized Growth + 30-day Annualized Rolling Volatility
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8))
    for i, col in enumerate(normalized.columns):
        axes[0].plot(normalized.index, normalized[col], lw=1.8, color=PALETTE[i], label=col)
    axes[0].axhline(100.0, ls="--", color="#111827", lw=1.0, alpha=0.6)
    axes[0].set_title("(a) Base-100 Normalized Growth (div + mul + concat)")
    axes[0].set_ylabel("Indexed Price (Start = 100)")
    axes[0].legend(fontsize=8, loc="upper left")

    for i, col in enumerate(rolling_vol_30d.columns):
        axes[1].plot(rolling_vol_30d.index, rolling_vol_30d[col], lw=1.4, color=PALETTE[i], alpha=0.88, label=col)
    axes[1].set_title("(b) 30-Day Rolling Annualized Volatility (shift/div/sub)")
    axes[1].set_ylabel("Annualized Volatility (%)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_normalized_growth_volatility.png")

    # Figure 2: Downsampling (resample ME/QE) vs Upsampling (asfreq + ffill vs time interpolation)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.6))
    axes[0].plot(panel_ffill.index, panel_ffill["GOOG"], color=PALETTE[7], alpha=0.55, lw=1.0, label="Daily B-day (asfreq+ffill)")
    axes[0].plot(monthly_mean.index, monthly_mean["GOOG"], color=PALETTE[0], lw=2.0, marker="o", ms=3, label="Monthly Mean (resample ME)")
    axes[0].plot(quarterly_close.index, quarterly_close, color=PALETTE[1], lw=2.0, marker="s", ms=4, label="Quarterly Close (resample QE)")
    axes[0].set_title("(a) Downsampling GOOG: Daily -> Monthly -> Quarterly")
    axes[0].set_ylabel("Price ($)")
    axes[0].legend(fontsize=7.8)

    axes[1].plot(panel_ffill.index, panel_ffill["GOOG"], color=PALETTE[7], alpha=0.45, lw=1.0, label="Actual Daily GOOG")
    axes[1].plot(upsampled_ffill.index, upsampled_ffill, color=PALETTE[3], lw=1.7, ls="--", label="Upsampled Step (asfreq+ffill)")
    axes[1].plot(upsampled_interp.index, upsampled_interp, color=PALETTE[2], lw=1.9, label="Upsampled Linear (interpolate)")
    axes[1].set_title("(b) Upsampling Quarterly -> Daily: Step vs. Time Interp.")
    axes[1].set_ylabel("Price ($)")
    axes[1].legend(fontsize=7.8)
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig2_resampling_frequency.png")

    meta = {
        "timestamp_demo": str(t_demo.date()),
        "period_demo": str(p_demo),
        "calendar_grid_days": int(len(calendar_grid)),
        "overlap_start": str(panel_ffill.index.min().date()),
        "overlap_end": str(panel_ffill.index.max().date()),
        "n_aligned_bdays": int(len(panel_ffill)),
        "market_holidays_filled": missing_holidays,
        "upsample_ffill_mae": float(np.mean(np.abs(panel_ffill["GOOG"].loc[upsampled_ffill.index] - upsampled_ffill))),
        "upsample_interp_mae": float(np.mean(np.abs(panel_ffill["GOOG"].loc[upsampled_interp.index] - upsampled_interp))),
    }
    return summary_rows, meta
