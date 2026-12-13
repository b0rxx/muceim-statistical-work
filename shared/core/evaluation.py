"""Reusable, reproducible evaluation utilities for ML and Time Series."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn import metrics

from shared.core.interfaces import EstimatorProtocol
from shared.core.results import (
    ClassificationResult,
    ClusteringResult,
    ForecastResult,
    RegressionResult,
)


def evaluate_classifier(
    model: EstimatorProtocol,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    model_name: str,
    dataset_name: str,
    average: str = "binary",
    metadata: dict[str, Any] | None = None,
) -> tuple[ClassificationResult, np.ndarray, np.ndarray | None]:
    """Fit classifier, time inference, and compute standard metrics."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = np.asarray(model.predict(X_test))
    pred_time = time.perf_counter() - t1

    y_score: np.ndarray | None = None
    roc_auc: float | None = None
    pr_auc: float | None = None

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X_test))
        if proba.ndim == 2 and proba.shape[1] == 2:
            y_score = proba[:, 1]
            roc_auc = float(metrics.roc_auc_score(y_test, y_score))
            pr_auc = float(metrics.average_precision_score(y_test, y_score))
        elif proba.ndim == 2 and proba.shape[1] > 2:
            y_score = proba
            roc_auc = float(metrics.roc_auc_score(y_test, proba, multi_class="ovr", average="macro"))
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test))
        if scores.ndim == 1:
            y_score = scores
            roc_auc = float(metrics.roc_auc_score(y_test, scores))
            pr_auc = float(metrics.average_precision_score(y_test, scores))

    result = ClassificationResult(
        model_name=model_name,
        dataset_name=dataset_name,
        accuracy=float(metrics.accuracy_score(y_test, y_pred)),
        balanced_accuracy=float(metrics.balanced_accuracy_score(y_test, y_pred)),
        precision=float(metrics.precision_score(y_test, y_pred, average=average, zero_division=0)),
        recall=float(metrics.recall_score(y_test, y_pred, average=average, zero_division=0)),
        f1=float(metrics.f1_score(y_test, y_pred, average=average, zero_division=0)),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        fit_time_s=fit_time,
        predict_time_s=pred_time,
        metadata=dict(metadata or {}),
    )
    return result, y_pred, y_score


def evaluate_regressor(
    model: EstimatorProtocol,
    X_train: Any,
    y_train: Any,
    X_test: Any,
    y_test: Any,
    *,
    model_name: str,
    dataset_name: str,
    metadata: dict[str, Any] | None = None,
) -> tuple[RegressionResult, np.ndarray]:
    """Fit regressor, time inference, and compute standard error metrics."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = np.asarray(model.predict(X_test), dtype=float)
    pred_time = time.perf_counter() - t1

    y_true = np.asarray(y_test, dtype=float)
    mae = float(metrics.mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(metrics.mean_squared_error(y_true, y_pred)))
    r2 = float(metrics.r2_score(y_true, y_pred))
    non_zero = np.abs(y_true) > 1e-9
    mape = float(np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100.0) if np.any(non_zero) else None

    result = RegressionResult(
        model_name=model_name,
        dataset_name=dataset_name,
        mae=mae,
        rmse=rmse,
        r2=r2,
        mape=mape,
        fit_time_s=fit_time,
        predict_time_s=pred_time,
        metadata=dict(metadata or {}),
    )
    return result, y_pred


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    model_name: str,
    series_name: str,
    fit_time_s: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> ForecastResult:
    """Compute MAD/MAE, MSD/MSE, RMSE, MAPE, and sMAPE for forecasts."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    denom = np.where(np.abs(yt) > 1e-9, np.abs(yt), np.nan)
    mape = float(np.nanmean(np.abs(err) / denom) * 100.0)
    smape_denom = np.where((np.abs(yt) + np.abs(yp)) > 1e-9, np.abs(yt) + np.abs(yp), np.nan)
    smape = float(np.nanmean(2.0 * np.abs(err) / smape_denom) * 100.0)
    return ForecastResult(
        model_name=model_name,
        series_name=series_name,
        horizon=int(len(yt)),
        mae=mae,
        mse=mse,
        rmse=rmse,
        mape=mape,
        smape=smape,
        fit_time_s=fit_time_s,
        metadata=dict(metadata or {}),
    )


def compute_clustering_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    *,
    model_name: str,
    dataset_name: str,
    fit_time_s: float = 0.0,
    metadata: dict[str, Any] | None = None,
) -> ClusteringResult:
    """Compute internal clustering validity metrics, handling DBSCAN noise (-1)."""
    lbl = np.asarray(labels)
    valid_mask = lbl != -1
    noise_ratio = float(1.0 - np.mean(valid_mask))
    unique_clusters = set(lbl[valid_mask].tolist())
    n_clusters = len(unique_clusters)

    sil: float | None = None
    db: float | None = None
    ch: float | None = None
    if n_clusters >= 2 and int(np.sum(valid_mask)) > n_clusters:
        Xv = X[valid_mask]
        lv = lbl[valid_mask]
        sil = float(metrics.silhouette_score(Xv, lv))
        db = float(metrics.davies_bouldin_score(Xv, lv))
        ch = float(metrics.calinski_harabasz_score(Xv, lv))

    return ClusteringResult(
        model_name=model_name,
        dataset_name=dataset_name,
        n_clusters=n_clusters,
        noise_ratio=noise_ratio,
        silhouette=sil,
        davies_bouldin=db,
        calinski_harabasz=ch,
        fit_time_s=fit_time_s,
        metadata=dict(metadata or {}),
    )
