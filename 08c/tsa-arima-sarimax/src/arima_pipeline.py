"""Acts. 16 & 17 (Optional): ADF, ACF/PACF, auto-ARIMA AIC/BIC grid, ARIMA vs SARIMA vs SARIMAX."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX

from shared.algorithms.timeseries.diagnostics import ADFTestResult, compute_ts_accuracy, run_adf_test
from shared.algorithms.timeseries.models import SarimaxCandidate, grid_search_sarimax
from shared.core.plotting import PALETTE, configure_plot_style, save_figure


def run_arima_sarimax_study(
    air_df: pd.DataFrame,
    meter_df: pd.DataFrame,
    figures_dir: Path,
    *,
    air_horizon: int = 24,
    meter_horizon: int = 14,
) -> tuple[list[ADFTestResult], list[SarimaxCandidate], list[dict[str, float | str]]]:
    """Run Box-Jenkins diagnostics, auto-ARIMA selection, and ARIMA/SARIMA/SARIMAX benchmarks."""
    # --- Part 1: AirPassengers (Box-Jenkins + ARIMA vs SARIMA) ---
    ap = air_df.copy()
    ap["date"] = pd.to_datetime(ap["date"])
    ap = ap.set_index("date").sort_index().asfreq("MS")
    y_air = ap["value"].astype(float)
    y_air_log = np.log(y_air)

    y_tr = y_air_log.iloc[:-air_horizon]
    y_te = y_air.iloc[-air_horizon:]

    # Stationarity progression via ADF
    adf_results = [
        run_adf_test(y_air, name="AirPassengers (raw)"),
        run_adf_test(y_air_log, name="log(AirPassengers)"),
        run_adf_test(y_air_log.diff(1), name="d1 log(AirPassengers)"),
        run_adf_test(y_air_log.diff(1).diff(12), name="d1+D12 log(AirPassengers)"),
    ]

    # Auto-ARIMA grid search on log(AirPassengers): non-seasonal vs seasonal
    best_arima_fit, arima_cands = grid_search_sarimax(
        y_tr,
        p_values=(0, 1, 2),
        d_values=(1,),
        q_values=(0, 1, 2),
        seasonal_orders=((0, 0, 0, 0),),
        criterion="aic",
    )
    best_sarima_fit, sarima_cands = grid_search_sarimax(
        y_tr,
        p_values=(0, 1, 2),
        d_values=(1,),
        q_values=(0, 1),
        seasonal_orders=((0, 1, 1, 12), (1, 1, 0, 12), (1, 1, 1, 12)),
        criterion="aic",
    )

    fc_arima = np.exp(np.asarray(best_arima_fit.forecast(air_horizon), dtype=float))
    fc_sarima = np.exp(np.asarray(best_sarima_fit.forecast(air_horizon), dtype=float))
    lb_p_sarima = float(acorr_ljungbox(best_sarima_fit.resid.iloc[13:], lags=[12], return_df=True)["lb_pvalue"].iloc[0])

    # --- Part 2: SARIMAX with Real Exogenous Drivers on Daily Water Consumption (meter_data_test.csv) ---
    md = meter_df.copy()
    md["date"] = pd.to_datetime(md["date"])
    md = md.sort_values("date").set_index("date").asfreq("D")
    md["consumption"] = md["consumption"].ffill().bfill()
    exog_cols = ["temp_max", "rain", "holiday"]
    for c in exog_cols:
        md[c] = md[c].ffill().bfill()

    ym = md["consumption"].astype(float)
    Xm = md[exog_cols].astype(float)
    ym_tr, ym_te = ym.iloc[:-meter_horizon], ym.iloc[-meter_horizon:]
    Xm_tr, Xm_te = Xm.iloc[:-meter_horizon], Xm.iloc[-meter_horizon:]
    adf_results.append(run_adf_test(ym_tr, name="WaterConsumption (raw daily)"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m_arima = SARIMAX(ym_tr, order=(1, 0, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        m_arimax = SARIMAX(ym_tr, exog=Xm_tr, order=(1, 0, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        m_sarima = SARIMAX(
            ym_tr, order=(1, 0, 1), seasonal_order=(1, 0, 1, 7), enforce_stationarity=False, enforce_invertibility=False
        ).fit(disp=False)
        m_sarimax = SARIMAX(
            ym_tr,
            exog=Xm_tr,
            order=(1, 0, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)

    fc_m_arima = np.asarray(m_arima.forecast(meter_horizon), dtype=float)
    fc_m_arimax = np.asarray(m_arimax.forecast(meter_horizon, exog=Xm_te), dtype=float)
    fc_m_sarima = np.asarray(m_sarima.forecast(meter_horizon), dtype=float)
    fc_m_sarimax = np.asarray(m_sarimax.forecast(meter_horizon, exog=Xm_te), dtype=float)

    benchmark_rows: list[dict[str, float | str]] = [
        {
            "dataset": "AirPassengers (h=24m)",
            "model": f"Auto-ARIMA{arima_cands[0].order}",
            "aic": float(best_arima_fit.aic),
            "bic": float(best_arima_fit.bic),
            **compute_ts_accuracy(y_te.to_numpy(), fc_arima),
        },
        {
            "dataset": "AirPassengers (h=24m)",
            "model": f"Auto-SARIMA{sarima_cands[0].order}x{sarima_cands[0].seasonal_order}",
            "aic": float(best_sarima_fit.aic),
            "bic": float(best_sarima_fit.bic),
            **compute_ts_accuracy(y_te.to_numpy(), fc_sarima),
        },
        {
            "dataset": "WaterDemand (h=14d)",
            "model": "ARIMA(1,0,1)",
            "aic": float(m_arima.aic),
            "bic": float(m_arima.bic),
            **compute_ts_accuracy(ym_te.to_numpy(), fc_m_arima),
        },
        {
            "dataset": "WaterDemand (h=14d)",
            "model": "ARIMAX(1,0,1)+Exog",
            "aic": float(m_arimax.aic),
            "bic": float(m_arimax.bic),
            **compute_ts_accuracy(ym_te.to_numpy(), fc_m_arimax),
        },
        {
            "dataset": "WaterDemand (h=14d)",
            "model": "SARIMA(1,0,1)(1,0,1,7)",
            "aic": float(m_sarima.aic),
            "bic": float(m_sarima.bic),
            **compute_ts_accuracy(ym_te.to_numpy(), fc_m_sarima),
        },
        {
            "dataset": "WaterDemand (h=14d)",
            "model": "SARIMAX(1,0,1)(1,0,1,7)+Exog",
            "aic": float(m_sarimax.aic),
            "bic": float(m_sarimax.bic),
            **compute_ts_accuracy(ym_te.to_numpy(), fc_m_sarimax),
        },
    ]

    # Figure 1: Rolling stats + ACF & PACF of stationary differenced log(AirPassengers)
    configure_plot_style()
    diff_stat = y_air_log.diff(1).diff(12).dropna()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5))
    axes[0].plot(y_air.index, y_air, color=PALETTE[7], lw=1.2, alpha=0.65, label="Observed")
    axes[0].plot(y_air.index, y_air.rolling(12).mean(), color=PALETTE[0], lw=1.9, label="12m Rolling Mean")
    axes[0].plot(y_air.index, y_air.rolling(12).std(), color=PALETTE[1], lw=1.6, ls="--", label="12m Rolling Std")
    axes[0].set_title("(a) Rolling Statistics (Non-Stationary)")
    axes[0].legend(fontsize=7.5)

    plot_acf(diff_stat, lags=24, ax=axes[1], color=PALETTE[0])
    axes[1].set_title(r"(b) ACF of $\Delta\Delta_{12}\ln y_t$")
    plot_pacf(diff_stat, lags=24, ax=axes[2], color=PALETTE[2], method="ywm")
    axes[2].set_title(r"(c) PACF of $\Delta\Delta_{12}\ln y_t$")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_stationarity_acf_pacf.png")

    # Figure 2: AirPassengers Auto-ARIMA vs Auto-SARIMA & Daily Water ARIMAX vs SARIMAX
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.8))
    axes[0].plot(y_air.index[-48:-air_horizon], y_air.iloc[-48:-air_horizon], color="#111827", lw=1.6, label="Train")
    axes[0].plot(y_te.index, y_te, color="#111827", ls="--", marker="o", ms=3, lw=1.9, label="Actual (24m)")
    axes[0].plot(y_te.index, fc_arima, color=PALETTE[1], lw=1.8, label="Auto-ARIMA (non-seasonal)")
    axes[0].plot(y_te.index, fc_sarima, color=PALETTE[2], lw=2.1, label=f"Auto-SARIMA (LB p={lb_p_sarima:.2f})")
    axes[0].set_title("(a) AirPassengers: Auto-ARIMA vs. Auto-SARIMA")
    axes[0].set_ylabel("Passengers (thousands)")
    axes[0].legend(fontsize=7.8, loc="upper left")

    axes[1].plot(ym_tr.index[-21:], ym_tr.iloc[-21:], color="#111827", lw=1.5, label="Train (last 21d)")
    axes[1].plot(ym_te.index, ym_te, color="#111827", ls="--", marker="o", ms=3.5, lw=1.8, label="Actual (14d)")
    axes[1].plot(ym_te.index, fc_m_arima, color=PALETTE[7], lw=1.5, label="ARIMA(1,0,1)")
    axes[1].plot(ym_te.index, fc_m_arimax, color=PALETTE[3], lw=1.7, label="ARIMAX + Weather/Hol")
    axes[1].plot(ym_te.index, fc_m_sarimax, color=PALETTE[0], lw=2.1, label="SARIMAX(s=7) + Exog")
    axes[1].set_title("(b) Daily Water Demand: ARIMA -> ARIMAX -> SARIMAX")
    axes[1].set_ylabel("Daily Consumption (L)")
    axes[1].legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig2_arima_sarimax_forecasts.png")

    top_cands = sarima_cands[:6]
    return adf_results, top_cands, benchmark_rows
