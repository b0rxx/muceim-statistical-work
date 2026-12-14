"""Reusable SARIMAX grid search (auto_arima equivalent) and classical smoothing helpers."""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX


@dataclass(frozen=True)
class SarimaxCandidate:
    """Immutable AIC/BIC model selection record for Box-Jenkins / auto_arima search."""

    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    aic: float
    bic: float
    converged: bool

    def to_row(self) -> dict[str, str | float | bool]:
        return {
            "order": str(self.order),
            "seasonal_order": str(self.seasonal_order),
            "aic": self.aic,
            "bic": self.bic,
            "converged": self.converged,
        }


def grid_search_sarimax(
    y_train: pd.Series | np.ndarray,
    *,
    p_values: tuple[int, ...] = (0, 1, 2),
    d_values: tuple[int, ...] = (1,),
    q_values: tuple[int, ...] = (0, 1, 2),
    seasonal_orders: tuple[tuple[int, int, int, int], ...] = ((0, 0, 0, 0),),
    exog_train: pd.DataFrame | np.ndarray | None = None,
    criterion: str = "aic",
) -> tuple[object, list[SarimaxCandidate]]:
    """Select best (S)ARIMA(X) specification by AIC or BIC with convergence safeguards."""
    candidates: list[SarimaxCandidate] = []
    best_score = float("inf")
    best_fit = None

    for p, d, q in itertools.product(p_values, d_values, q_values):
        for s_ord in seasonal_orders:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = SARIMAX(
                        y_train,
                        exog=exog_train,
                        order=(p, d, q),
                        seasonal_order=s_ord,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    )
                    res = model.fit(disp=False, maxiter=80)
                score = float(res.aic if criterion == "aic" else res.bic)
                conv = bool(res.mle_retvals.get("converged", True))
                candidates.append(
                    SarimaxCandidate(
                        order=(p, d, q),
                        seasonal_order=s_ord,
                        aic=float(res.aic),
                        bic=float(res.bic),
                        converged=conv,
                    )
                )
                if np.isfinite(score) and score < best_score:
                    best_score = score
                    best_fit = res
            except Exception:
                continue

    candidates.sort(key=lambda c: c.aic if criterion == "aic" else c.bic)
    if best_fit is None:
        raise RuntimeError("No SARIMAX specification converged.")
    return best_fit, candidates
