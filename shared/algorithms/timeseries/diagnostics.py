"""Time series stationarity diagnostics (ADF), Box-Jenkins selection, and error metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass(frozen=True)
class ADFTestResult:
    """Immutable Augmented Dickey-Fuller stationarity test result."""

    series_name: str
    adf_statistic: float
    p_value: float
    n_lags: int
    n_obs: int
    crit_5pct: float
    is_stationary_5pct: bool

    def to_row(self) -> dict[str, float | int | str | bool]:
        return asdict(self)


def run_adf_test(series: pd.Series | np.ndarray, *, name: str = "series") -> ADFTestResult:
    """Execute Augmented Dickey-Fuller unit-root test with AIC lag selection."""
    clean = pd.Series(series).dropna().to_numpy(dtype=float)
    stat, pval, usedlag, nobs, crit, _ = adfuller(clean, autolag="AIC", result_object=False)
    return ADFTestResult(
        series_name=name,
        adf_statistic=float(stat),
        p_value=float(pval),
        n_lags=int(usedlag),
        n_obs=int(nobs),
        crit_5pct=float(crit["5%"]),
        is_stationary_5pct=bool(pval < 0.05),
    )


def compute_ts_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute classical TSA metrics from Topic 08b slides: MAD (MAE), MSD (MSE), RMSE, MAPE."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    mad = float(np.mean(np.abs(err)))
    msd = float(np.mean(err**2))
    rmse = float(np.sqrt(msd))
    nz = np.abs(yt) > 1e-9
    mape = float(np.mean(np.abs(err[nz] / yt[nz])) * 100.0) if np.any(nz) else 0.0
    return {"MAD": mad, "MSD": msd, "RMSE": rmse, "MAPE": mape}
