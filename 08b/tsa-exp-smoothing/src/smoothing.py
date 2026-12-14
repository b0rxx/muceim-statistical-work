"""Acts. 14 & 15 (Optional): Classical Decomposition, MA, Trend, SES, Holt, and Holt-Winters."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose

from shared.algorithms.timeseries.diagnostics import compute_ts_accuracy
from shared.core.plotting import PALETTE, configure_plot_style, save_figure


def run_tsa_101_and_smoothing(
    air_df: pd.DataFrame,
    river_df: pd.DataFrame,
    figures_dir: Path,
    *,
    horizon: int = 24,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    """Run Act. 14 (Decomposition, MA, Trend on Riverc/AirPassengers) and Act. 15 (SES/Holt/HW)."""
    # Prepare AirPassengers monthly series (1949-01 to 1960-12, 144 obs)
    ap = air_df.copy()
    ap["date"] = pd.to_datetime(ap["date"])
    ap = ap.set_index("date").sort_index().asfreq("MS")
    y_all = ap["value"].astype(float)
    y_tr = y_all.iloc[:-horizon]
    y_te = y_all.iloc[-horizon:]

    # --- ACT 14: Classical Decomposition (Additive vs Multiplicative) & Trend / MA on Riverc ---
    decomp_add = seasonal_decompose(y_tr, model="additive", period=12)
    decomp_mul = seasonal_decompose(y_tr, model="multiplicative", period=12)

    # Trend fits on AirPassengers training set (Linear vs Quadratic)
    t_tr = np.arange(len(y_tr), dtype=float)
    t_te = np.arange(len(y_tr), len(y_all), dtype=float)
    lin_coef = np.polyfit(t_tr, y_tr.to_numpy(), deg=1)
    quad_coef = np.polyfit(t_tr, y_tr.to_numpy(), deg=2)
    lin_fc = np.polyval(lin_coef, t_te)
    quad_fc = np.polyval(quad_coef, t_te)

    # Moving Averages (SMA-3, SMA-6, WMA-4) on stationary-like Riverc Temperature (n=95)
    river_temp = river_df["Temp"].astype(float).to_numpy()
    sma3 = pd.Series(river_temp).rolling(3).mean().shift(1).to_numpy()
    sma6 = pd.Series(river_temp).rolling(6).mean().shift(1).to_numpy()
    w = np.array([0.1, 0.2, 0.3, 0.4])
    wma4 = pd.Series(river_temp).rolling(4).apply(lambda x: float(np.dot(x, w)), raw=True).shift(1).to_numpy()

    act14_rows: list[dict[str, float | str]] = []
    for name, pred, mask_start in [
        ("Riverc: SMA(k=3) 1-step", sma3, 6),
        ("Riverc: SMA(k=6) 1-step", sma6, 6),
        ("Riverc: WMA(k=4, 0.4..0.1)", wma4, 6),
    ]:
        m = compute_ts_accuracy(river_temp[mask_start:], pred[mask_start:])
        act14_rows.append({"series_method": name, **m})
    for name, fc in [
        ("AirPass: Linear Trend (h=24)", lin_fc),
        ("AirPass: Quadratic Trend (h=24)", quad_fc),
    ]:
        m = compute_ts_accuracy(y_te.to_numpy(), fc)
        act14_rows.append({"series_method": name, **m})

    # --- ACT 15: Exponential Smoothing Progression on AirPassengers (Train 120m -> Test 24m) ---
    act15_rows: list[dict[str, float | str]] = []
    forecasts: dict[str, np.ndarray] = {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. SES alpha sweep (fixed 0.2, 0.8, and MLE optimal)
        for lbl, alpha in [("SES (alpha=0.20)", 0.20), ("SES (alpha=0.80)", 0.80), ("SES (MLE optimal)", None)]:
            if alpha is None:
                fit = SimpleExpSmoothing(y_tr, initialization_method="estimated").fit(optimized=True)
            else:
                fit = SimpleExpSmoothing(y_tr, initialization_method="estimated").fit(
                    smoothing_level=alpha, optimized=False
                )
            fc = np.asarray(fit.forecast(horizon), dtype=float)
            m = compute_ts_accuracy(y_te.to_numpy(), fc)
            act15_rows.append(
                {
                    "method": lbl,
                    "alpha": float(fit.params["smoothing_level"]),
                    "gamma_trend": 0.0,
                    "delta_seasonal": 0.0,
                    **m,
                }
            )
            if alpha is None:
                forecasts["SES (MLE)"] = fc

        # 2. Holt Double Exponential Smoothing (linear and damped trend)
        for lbl, damped in [("Holt Linear Trend", False), ("Holt Damped Trend", True)]:
            fit = Holt(y_tr, damped_trend=damped, initialization_method="estimated").fit(optimized=True)
            fc = np.asarray(fit.forecast(horizon), dtype=float)
            m = compute_ts_accuracy(y_te.to_numpy(), fc)
            act15_rows.append(
                {
                    "method": lbl,
                    "alpha": float(fit.params["smoothing_level"]),
                    "gamma_trend": float(fit.params["smoothing_trend"]),
                    "delta_seasonal": 0.0,
                    **m,
                }
            )
            forecasts[lbl] = fc

        # 3. Holt-Winters Triple Exponential Smoothing (Additive vs Multiplicative, with/without damping)
        for lbl, trend, seas, damped in [
            ("Holt-Winters Additive", "add", "add", False),
            ("Holt-Winters Multiplicative", "add", "mul", False),
            ("Holt-Winters Mul + Damped", "add", "mul", True),
        ]:
            fit = ExponentialSmoothing(
                y_tr,
                trend=trend,
                seasonal=seas,
                seasonal_periods=12,
                damped_trend=damped,
                initialization_method="estimated",
            ).fit(optimized=True)
            fc = np.asarray(fit.forecast(horizon), dtype=float)
            m = compute_ts_accuracy(y_te.to_numpy(), fc)
            act15_rows.append(
                {
                    "method": lbl,
                    "alpha": float(fit.params["smoothing_level"]),
                    "gamma_trend": float(fit.params["smoothing_trend"]),
                    "delta_seasonal": float(fit.params["smoothing_seasonal"]),
                    **m,
                }
            )
            forecasts[lbl] = fc

    # Figure 1: Multiplicative Decomposition residuals vs Additive residuals (why AirPassengers is multiplicative!)
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 5.2))
    axes[0, 0].plot(y_tr.index, decomp_mul.trend, color=PALETTE[0], lw=1.9, label="Trend")
    axes[0, 0].plot(y_tr.index, y_tr, color=PALETTE[7], alpha=0.45, lw=1.1, label="Observed")
    axes[0, 0].set_title("(a) AirPassengers Trend & Growing Amplitude")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(y_tr.index, decomp_mul.seasonal, color=PALETTE[2], lw=1.6)
    axes[0, 1].axhline(1.0, ls="--", color="#111827", lw=0.9)
    axes[0, 1].set_title("(b) Multiplicative Seasonal Factors (period=12)")

    axes[1, 0].plot(y_tr.index, decomp_add.resid, color=PALETTE[1], lw=1.2, label="Additive Resid.")
    axes[1, 0].axhline(0.0, ls="--", color="#111827", lw=0.9)
    axes[1, 0].set_title("(c) Additive Residuals (Heteroscedastic Fan)")
    axes[1, 0].legend(fontsize=8)

    axes[1, 1].plot(y_tr.index, decomp_mul.resid, color=PALETTE[0], lw=1.2, label="Multiplicative Resid.")
    axes[1, 1].axhline(1.0, ls="--", color="#111827", lw=0.9)
    axes[1, 1].set_title("(d) Multiplicative Residuals (Stable Variance)")
    axes[1, 1].legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_classical_decomposition.png")

    # Figure 2: 24-Month Hold-out Forecasts (SES vs Holt vs HW Additive vs HW Multiplicative)
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.plot(y_tr.index[-48:], y_tr.iloc[-48:], color="#111827", lw=1.8, label="Train (last 48m)")
    ax.plot(y_te.index, y_te, color="#111827", ls="--", lw=2.0, marker="o", ms=3, label="Actual Test (24m)")
    for idx, name in enumerate(
        ["SES (MLE)", "Holt Linear Trend", "Holt-Winters Additive", "Holt-Winters Multiplicative"]
    ):
        ax.plot(y_te.index, forecasts[name], lw=1.9, color=PALETTE[idx], label=name)
    ax.axvline(y_te.index[0], color=PALETTE[7], ls=":", lw=1.3)
    ax.set_ylabel("Monthly Passengers (thousands)")
    ax.set_title("Activity 15: 24-Month Chronological Hold-Out Forecasts (SES -> Holt -> Holt-Winters)")
    ax.legend(fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig2_exp_smoothing_forecasts.png")

    return act14_rows, act15_rows
