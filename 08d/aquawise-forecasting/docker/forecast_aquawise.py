"""Standalone AQUAWISE batch forecasting entry point packaged inside Docker.

Supports MODE=dev (local mounted CSV) and MODE=prod (SQLAlchemy DB query & writeback),
and MODEL_TYPE in {'hw', 'xgb', 'lgbm', 'ensemble'}.
"""

from __future__ import annotations

import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def engineer_features(df: pd.DataFrame, max_lag: int = 14) -> tuple[pd.DataFrame, list[str]]:
    """Create strictly causal lag, rolling, thermal, and cyclical calendar features."""
    out = df.copy().sort_values("date").reset_index(drop=True)
    out["consumption"] = out["consumption"].ffill().bfill()
    for col in ("temp_min", "temp_max", "rain", "day_week", "holiday"):
        out[col] = out[col].ffill().bfill()

    out["temp_range"] = out["temp_max"] - out["temp_min"]
    out["temp_mean"] = 0.5 * (out["temp_max"] + out["temp_min"])
    out["is_rainy"] = (out["rain"] > 0.0).astype(float)
    out["is_weekend"] = (out["day_week"].isin([6, 7])).astype(float)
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


def forecast_recursive(model, history_df: pd.DataFrame, n_days: int, max_lag: int = 14) -> np.ndarray:
    """Generate true multi-step recursive forecasts without future target leakage."""
    work = history_df.copy().sort_values("date").reset_index(drop=True)
    preds: list[float] = []
    for _ in range(n_days):
        next_date = work["date"].iloc[-1] + pd.Timedelta(days=1)
        last = work.iloc[-1]
        next_row = {
            "date": next_date,
            "consumption": np.nan,
            "temp_min": float(last["temp_min"]),
            "temp_max": float(last["temp_max"]),
            "rain": 0.0,
            "day_week": int(next_date.dayofweek + 1),
            "holiday": 0,
        }
        tmp = pd.concat([work, pd.DataFrame([next_row])], ignore_index=True)
        feat_df, feat_cols = engineer_features(tmp, max_lag=max_lag)
        x_next = feat_df[feat_cols].iloc[[-1]]
        y_hat = float(max(0.0, model.predict(x_next)[0]))
        preds.append(y_hat)
        next_row["consumption"] = y_hat
        work = pd.concat([work, pd.DataFrame([next_row])], ignore_index=True)
    return np.asarray(preds, dtype=float)


def run_batch_job() -> pd.DataFrame:
    t0 = time.perf_counter()
    mode = os.environ.get("MODE", "dev")
    model_type = os.environ.get("MODEL_TYPE", "ensemble")
    meter_id = int(os.environ.get("METER_ID", "123"))
    m_days = int(os.environ.get("M", "365"))
    n_days = int(os.environ.get("N", "7"))
    csv_file = os.environ.get("CSV_FILE", "/data/meter_data_test.csv")

    if mode == "prod":
        from sqlalchemy import create_engine

        conn = os.environ.get("DB_CONNECTION_STRING", "")
        if not conn:
            raise ValueError("DB_CONNECTION_STRING is required in prod mode.")
        engine = create_engine(conn)
        df = pd.read_sql(
            f"SELECT date, consumption, temp_min, temp_max, rain, day_week, holiday "
            f"FROM water_consumption WHERE meter_id = {meter_id} ORDER BY date",
            engine,
            parse_dates=["date"],
        )
    else:
        df = pd.read_csv(csv_file, parse_dates=["date"])

    recent = df.sort_values("date").iloc[-m_days:].reset_index(drop=True)
    series = recent["consumption"].ffill().bfill().astype(float)

    if len(series) < 21 or model_type == "hw":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(series, seasonal_periods=7, trend="add", seasonal="add").fit()
            preds = np.asarray(fit.forecast(n_days), dtype=float)
    else:
        feat_df, feat_cols = engineer_features(recent, max_lag=14)
        train_df = feat_df.dropna().reset_index(drop=True)
        X_tr, y_tr = train_df[feat_cols], train_df["consumption"].to_numpy(dtype=float)

        if model_type == "xgb":
            mdl = xgb.XGBRegressor(n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42)
            mdl.fit(X_tr, y_tr)
            preds = forecast_recursive(mdl, recent, n_days)
        elif model_type == "lgbm":
            mdl = lgb.LGBMRegressor(n_estimators=180, num_leaves=15, learning_rate=0.05, random_state=42, verbose=-1)
            mdl.fit(X_tr, y_tr)
            preds = forecast_recursive(mdl, recent, n_days)
        else:
            # AQUAWISE v2 Hybrid Ensemble: Ridge + LightGBM + Holt-Winters
            ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=25.0))]).fit(X_tr, y_tr)
            lgbm = lgb.LGBMRegressor(
                n_estimators=180, num_leaves=15, min_child_samples=10, learning_rate=0.04, random_state=42, verbose=-1
            ).fit(X_tr, y_tr)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hw_fc = np.asarray(
                    ExponentialSmoothing(series.iloc[-90:], seasonal_periods=7, trend="add", seasonal="add")
                    .fit()
                    .forecast(n_days),
                    dtype=float,
                )
            r_fc = forecast_recursive(ridge, recent, n_days)
            l_fc = forecast_recursive(lgbm, recent, n_days)
            preds = 0.45 * r_fc + 0.35 * l_fc + 0.20 * hw_fc

    future_dates = pd.date_range(start=recent["date"].iloc[-1] + pd.Timedelta(days=1), periods=n_days, freq="D")
    out_df = pd.DataFrame(
        {
            "meter_id": meter_id,
            "date": future_dates.strftime("%Y-%m-%d"),
            "forecast_consumption": np.round(preds).astype(int),
        }
    )
    elapsed = time.perf_counter() - t0
    print(f"[AQUAWISE Container] mode={mode} model={model_type} meter={meter_id} M={len(recent)} N={n_days} ({elapsed:.2f}s)")
    print(out_df.to_string(index=False))

    if mode == "prod":
        table = os.environ.get("FORECAST_TABLE", "water_forecast")
        out_df.to_sql(table, engine, if_exists="append", index=False)
        print(f"[AQUAWISE Container] Saved {len(out_df)} forecast rows to table '{table}'.")
    return out_df


if __name__ == "__main__":
    run_batch_job()
