"""Rolling-origin walk-forward benchmark comparing AQUAWISE baselines vs. improved architectures."""

from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from shared.algorithms.timeseries.diagnostics import compute_ts_accuracy
from shared.core.plotting import PALETTE, configure_plot_style, save_figure


@dataclass(frozen=True)
class AquawiseModelRow:
    """Immutable rolling-origin evaluation row for AQUAWISE forecasting models."""

    horizon_days: int
    model_name: str
    window_m: int
    mean_mae: float
    mean_rmse: float
    mean_mape: float
    last_fold_mae: float
    last_fold_mape: float
    avg_fit_ms: float

    def to_row(self) -> dict[str, float | int | str]:
        return asdict(self)


def build_causal_features(df: pd.DataFrame, max_lag: int = 14) -> tuple[pd.DataFrame, list[str]]:
    """Build strictly causal lag, rolling, weather-interaction, and cyclical calendar features."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    out["consumption"] = out["consumption"].ffill().bfill().astype(float)
    for c in ("temp_min", "temp_max", "rain", "day_week", "holiday"):
        out[c] = out[c].ffill().bfill().astype(float)

    out["temp_range"] = out["temp_max"] - out["temp_min"]
    out["temp_mean"] = 0.5 * (out["temp_max"] + out["temp_min"])
    out["is_rainy"] = (out["rain"] > 0.0).astype(float)
    out["is_weekend"] = (out["day_week"].isin([6.0, 7.0])).astype(float)
    doy = out["date"].dt.dayofyear.to_numpy(dtype=float)
    out["dow_sin"] = np.sin(2.0 * np.pi * out["day_week"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["day_week"] / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    for lag in range(1, max_lag + 1):
        out[f"lag_{lag}"] = out["consumption"].shift(lag)
    out["roll_mean_7"] = out["consumption"].shift(1).rolling(7).mean()
    out["roll_std_7"] = out["consumption"].shift(1).rolling(7).std()
    out["roll_mean_14"] = out["consumption"].shift(1).rolling(14).mean()

    feat_cols = [
        "temp_min",
        "temp_max",
        "temp_range",
        "temp_mean",
        "rain",
        "is_rainy",
        "day_week",
        "is_weekend",
        "holiday",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        "roll_mean_7",
        "roll_std_7",
        "roll_mean_14",
    ] + [f"lag_{k}" for k in range(1, max_lag + 1)]
    return out, feat_cols


def _recursive_predict(
    model,
    train_df: pd.DataFrame,
    future_exog_df: pd.DataFrame,
    *,
    max_lag: int,
    feature_cols: list[str],
    use_rich: bool = True,
) -> np.ndarray:
    """True multi-step recursive forecasting using known future weather/calendar & predicted lags."""
    work = train_df.copy().reset_index(drop=True)
    preds: list[float] = []
    for i in range(len(future_exog_df)):
        row = future_exog_df.iloc[i]
        next_entry = {
            "date": row["date"],
            "consumption": np.nan,
            "temp_min": float(row["temp_min"]),
            "temp_max": float(row["temp_max"]),
            "rain": float(row["rain"]),
            "day_week": float(row["day_week"]),
            "holiday": float(row["holiday"]),
        }
        tmp = pd.concat([work, pd.DataFrame([next_entry])], ignore_index=True)
        if use_rich:
            fdf, _ = build_causal_features(tmp, max_lag=max_lag)
        else:
            fdf = tmp.copy()
            for lag in range(1, max_lag + 1):
                fdf[f"lag_{lag}"] = fdf["consumption"].shift(lag)
        y_hat = float(max(0.0, model.predict(fdf[feature_cols].iloc[[-1]])[0]))
        preds.append(y_hat)
        next_entry["consumption"] = y_hat
        work = pd.concat([work, pd.DataFrame([next_entry])], ignore_index=True)
    return np.asarray(preds, dtype=float)


def run_aquawise_benchmark(
    meter_df: pd.DataFrame,
    figures_dir: Path,
    *,
    seed: int = 42,
    fast_mode: bool = False,
) -> list[AquawiseModelRow]:
    """Evaluate AQUAWISE baselines and improved models over 4 rolling chronological origins."""
    df = meter_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    horizons = [7] if fast_mode else [7, 14]
    n_folds = 2 if fast_mode else 4
    rows: list[AquawiseModelRow] = []

    last_fold_plot: dict[str, np.ndarray] = {}
    last_dates = None
    last_actual = None
    last_train_tail = None

    for h in horizons:
        # Define chronological cutoffs ending at T, T-h, T-2h, ...
        cutoffs = [len(df) - h * (k + 1) for k in range(n_folds - 1, -1, -1)]
        model_names = [
            "Holt-Winters (Base m=90)",
            "XGBoost (Base m=90, 7 lags)",
            "SARIMAX(1,0,1)(1,0,1,7)+Exog",
            "Ridge (m=365, Rich Feats)",
            "LightGBM (m=365, Rich Feats)",
            "CatBoost (m=365, Rich Feats)",
            "AQUAWISE v2 Hybrid Ensemble",
        ]
        metrics_acc: dict[str, list[dict[str, float]]] = {m: [] for m in model_names}
        times_acc: dict[str, list[float]] = {m: [] for m in model_names}

        for fold_idx, cut in enumerate(cutoffs):
            tr_full = df.iloc[:cut].copy()
            te_df = df.iloc[cut : cut + h].copy()
            y_te = te_df["consumption"].to_numpy(dtype=float)

            # 1. Baseline Holt-Winters (Slide 17, m=90)
            t0 = time.perf_counter()
            s90 = tr_full["consumption"].iloc[-90:].astype(float).reset_index(drop=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hw_fc = np.asarray(
                    ExponentialSmoothing(s90, seasonal_periods=7, trend="add", seasonal="add").fit().forecast(h),
                    dtype=float,
                )
            times_acc["Holt-Winters (Base m=90)"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["Holt-Winters (Base m=90)"].append(compute_ts_accuracy(y_te, hw_fc))

            # 2. Baseline XGBoost (Slide 29, m=90, 7 lags, true recursive!)
            t0 = time.perf_counter()
            tr90 = tr_full.iloc[-90:].copy().reset_index(drop=True)
            for lag in range(1, 8):
                tr90[f"lag_{lag}"] = tr90["consumption"].shift(lag)
            base_cols = ["temp_min", "temp_max", "rain", "day_week", "holiday"] + [f"lag_{k}" for k in range(1, 8)]
            tr90_clean = tr90.dropna()
            xgb_base = xgb.XGBRegressor(
                n_estimators=200 if not fast_mode else 80,
                learning_rate=0.05,
                max_depth=5,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                n_jobs=2,
            ).fit(tr90_clean[base_cols], tr90_clean["consumption"].to_numpy(dtype=float))
            xgb_fc = _recursive_predict(
                xgb_base, tr_full.iloc[-90:], te_df, max_lag=7, feature_cols=base_cols, use_rich=False
            )
            times_acc["XGBoost (Base m=90, 7 lags)"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["XGBoost (Base m=90, 7 lags)"].append(compute_ts_accuracy(y_te, xgb_fc))

            # 3. Improved SARIMAX(1,0,1)(1,0,1,7) + Weather/Holiday Exog on full history
            t0 = time.perf_counter()
            ex_cols = ["temp_max", "rain", "holiday"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sx = SARIMAX(
                    tr_full["consumption"].astype(float).to_numpy(),
                    exog=tr_full[ex_cols].astype(float).to_numpy(),
                    order=(1, 0, 1),
                    seasonal_order=(1, 0, 1, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=60)
                sx_fc = np.asarray(sx.forecast(h, exog=te_df[ex_cols].astype(float).to_numpy()), dtype=float)
            times_acc["SARIMAX(1,0,1)(1,0,1,7)+Exog"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["SARIMAX(1,0,1)(1,0,1,7)+Exog"].append(compute_ts_accuracy(y_te, sx_fc))

            # Rich causal features on full available history (m up to 365)
            fdf, rich_cols = build_causal_features(tr_full, max_lag=14)
            fclean = fdf.dropna().reset_index(drop=True)
            Xr, yr = fclean[rich_cols], fclean["consumption"].to_numpy(dtype=float)

            # 4. Ridge (Regularized Linear on Rich Cyclical + Weather + Rolling Feats)
            t0 = time.perf_counter()
            ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=35.0))]).fit(Xr, yr)
            ridge_fc = _recursive_predict(ridge, tr_full, te_df, max_lag=14, feature_cols=rich_cols, use_rich=True)
            times_acc["Ridge (m=365, Rich Feats)"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["Ridge (m=365, Rich Feats)"].append(compute_ts_accuracy(y_te, ridge_fc))

            # 5. LightGBM (m=365, Rich Feats)
            t0 = time.perf_counter()
            lgbm = lgb.LGBMRegressor(
                n_estimators=160 if not fast_mode else 60,
                learning_rate=0.04,
                num_leaves=15,
                min_child_samples=10,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            ).fit(Xr, yr)
            lgbm_fc = _recursive_predict(lgbm, tr_full, te_df, max_lag=14, feature_cols=rich_cols, use_rich=True)
            times_acc["LightGBM (m=365, Rich Feats)"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["LightGBM (m=365, Rich Feats)"].append(compute_ts_accuracy(y_te, lgbm_fc))

            # 6. CatBoost (m=365, Rich Feats)
            t0 = time.perf_counter()
            cat = CatBoostRegressor(
                iterations=200 if not fast_mode else 80,
                learning_rate=0.04,
                depth=4,
                l2_leaf_reg=5.0,
                random_seed=seed,
                thread_count=2,
                allow_writing_files=False,
                verbose=False,
            ).fit(Xr, yr)
            cat_fc = _recursive_predict(cat, tr_full, te_df, max_lag=14, feature_cols=rich_cols, use_rich=True)
            times_acc["CatBoost (m=365, Rich Feats)"].append((time.perf_counter() - t0) * 1000.0)
            metrics_acc["CatBoost (m=365, Rich Feats)"].append(compute_ts_accuracy(y_te, cat_fc))

            # 7. Proposed AQUAWISE v2 Hybrid Ensemble (Ridge + CatBoost + LightGBM + SARIMAX)
            t0 = time.perf_counter()
            ens_fc = 0.35 * ridge_fc + 0.30 * cat_fc + 0.20 * lgbm_fc + 0.15 * sx_fc
            times_acc["AQUAWISE v2 Hybrid Ensemble"].append(
                times_acc["Ridge (m=365, Rich Feats)"][-1]
                + times_acc["CatBoost (m=365, Rich Feats)"][-1]
                + times_acc["LightGBM (m=365, Rich Feats)"][-1]
                + times_acc["SARIMAX(1,0,1)(1,0,1,7)+Exog"][-1]
                + (time.perf_counter() - t0) * 1000.0
            )
            metrics_acc["AQUAWISE v2 Hybrid Ensemble"].append(compute_ts_accuracy(y_te, ens_fc))

            if h == 7 and fold_idx == n_folds - 1:
                last_dates = te_df["date"]
                last_actual = y_te
                last_train_tail = tr_full.iloc[-21:]
                last_fold_plot = {
                    "Holt-Winters (Base)": hw_fc,
                    "XGBoost (Base m=90)": xgb_fc,
                    "CatBoost (m=365)": cat_fc,
                    "AQUAWISE v2 Ensemble": ens_fc,
                }

        for mname in model_names:
            ms = metrics_acc[mname]
            win = 90 if "m=90" in mname else 365
            rows.append(
                AquawiseModelRow(
                    horizon_days=h,
                    model_name=mname,
                    window_m=win,
                    mean_mae=float(np.mean([x["MAD"] for x in ms])),
                    mean_rmse=float(np.mean([x["RMSE"] for x in ms])),
                    mean_mape=float(np.mean([x["MAPE"] for x in ms])),
                    last_fold_mae=float(ms[-1]["MAD"]),
                    last_fold_mape=float(ms[-1]["MAPE"]),
                    avg_fit_ms=float(np.mean(times_acc[mname])),
                )
            )

    # Figure 1: Rolling-Origin RMSE & MAPE Comparison + Final 7-Day Forecast Plot
    configure_plot_style()
    h7_rows = [r for r in rows if r.horizon_days == 7]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 3.9))
    ypos = np.arange(len(h7_rows))
    colors = [PALETTE[1], PALETTE[3]] + [PALETTE[0]] * 4 + [PALETTE[2]]
    axes[0].barh(ypos, [r.mean_rmse for r in h7_rows], color=colors, alpha=0.88)
    for i, r in enumerate(h7_rows):
        axes[0].text(r.mean_rmse + 0.15, i, f"RMSE={r.mean_rmse:.2f} (MAPE {r.mean_mape:.1f}%)", va="center", fontsize=7.6)
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r.model_name for r in h7_rows], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, max(r.mean_rmse for r in h7_rows) * 1.48)
    axes[0].set_xlabel("4-Fold Rolling-Origin Mean RMSE (Liters)")
    axes[0].set_title("(a) 7-Day Walk-Forward Benchmark (meter_data_test.csv)")

    if last_dates is not None and last_actual is not None and last_train_tail is not None:
        axes[1].plot(last_train_tail["date"], last_train_tail["consumption"], color="#111827", lw=1.4, label="History (21d)")
        axes[1].plot(last_dates, last_actual, color="#111827", ls="--", marker="o", ms=4, lw=1.9, label="Actual (Last 7d)")
        for idx, (lbl, fc) in enumerate(last_fold_plot.items()):
            axes[1].plot(last_dates, fc, marker="s", ms=3.2, lw=1.8, color=[PALETTE[1], PALETTE[3], PALETTE[0], PALETTE[2]][idx], label=lbl)
        axes[1].tick_params(axis="x", rotation=25, labelsize=8)
        axes[1].set_ylabel("Daily Water Consumption (L)")
        axes[1].set_title("(b) Final 7-Day Multi-Step Recursive Forecasts")
        axes[1].legend(fontsize=7.3, loc="lower left")

    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_aquawise_benchmark.png")
    return rows


def render_terminal_evidence(log_lines: list[str], out_path: Path, title: str) -> Path:
    """Render clean high-DPI terminal evidence figure for container build/execution output."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(10.6, max(2.6, 0.22 * len(log_lines) + 0.8)))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.axis("off")
    ax.text(0.015, 0.94, f"● ● ●   {title}", color="#94a3b8", fontsize=9.5, fontfamily="monospace", fontweight="bold", va="top")
    body = "\n".join(log_lines)
    ax.text(0.015, 0.84, body, color="#e2e8f0", fontsize=8.0, fontfamily="monospace", va="top", linespacing=1.28)
    fig.tight_layout(pad=0.3)
    return save_figure(fig, out_path)
