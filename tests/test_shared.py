"""Offline unit tests for shared SOLID core utilities and dataset fetchers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_blobs, make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from shared.core.evaluation import (
    compute_clustering_metrics,
    compute_forecast_metrics,
    evaluate_classifier,
    evaluate_regressor,
)
from shared.core.io import save_json, save_rows_csv
from shared.data.fetchers import FETCHERS


def test_evaluate_classifier_contract() -> None:
    X, y = make_classification(n_samples=120, n_features=6, random_state=42)
    clf = RandomForestClassifier(n_estimators=20, random_state=42)
    res, y_pred, y_score = evaluate_classifier(
        clf,
        X[:80],
        y[:80],
        X[80:],
        y[80:],
        model_name="RF",
        dataset_name="synth_clf",
    )
    assert res.model_name == "RF"
    assert 0.0 <= res.accuracy <= 1.0
    assert res.roc_auc is not None and 0.0 <= res.roc_auc <= 1.0
    assert res.pr_auc is not None and 0.0 <= res.pr_auc <= 1.0
    assert len(y_pred) == 40
    assert y_score is not None and len(y_score) == 40
    assert "accuracy" in res.to_row()


def test_evaluate_regressor_and_forecast_metrics() -> None:
    X, y = make_regression(n_samples=100, n_features=5, noise=5.0, random_state=42)
    reg = RandomForestRegressor(n_estimators=20, random_state=42)
    res, y_pred = evaluate_regressor(
        reg, X[:70], y[:70], X[70:], y[70:], model_name="RFReg", dataset_name="synth_reg"
    )
    assert res.mae >= 0.0
    assert res.rmse >= res.mae
    assert len(y_pred) == 30

    fc = compute_forecast_metrics(
        np.array([10.0, 20.0, 30.0]),
        np.array([11.0, 19.0, 33.0]),
        model_name="Naive",
        series_name="demo",
    )
    assert fc.horizon == 3
    assert np.isclose(fc.mae, 5.0 / 3.0)
    assert fc.mape > 0.0


def test_clustering_metrics_handles_noise() -> None:
    X, y = make_blobs(n_samples=90, centers=3, random_state=42)
    labels = y.copy()
    labels[:5] = -1
    res = compute_clustering_metrics(X, labels, model_name="DBSCAN", dataset_name="blobs")
    assert res.n_clusters == 3
    assert np.isclose(res.noise_ratio, 5 / 90)
    assert res.silhouette is not None and res.silhouette > 0.3


def test_io_helpers_and_fetcher_registry(tmp_path: Path) -> None:
    csv_path = save_rows_csv(tmp_path / "metrics.csv", [{"model": "RF", "f1": 0.91}])
    assert csv_path.exists()
    json_path = save_json(tmp_path / "meta.json", {"seed": 42})
    assert json_path.exists()
    assert {"insurance", "hurricanes", "timeseries", "clustering", "dimred"} <= set(FETCHERS.keys())
