"""Immutable experiment result containers for Statistical Learning tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ClassificationResult:
    """Immutable benchmark record for binary or multiclass classification."""

    model_name: str
    dataset_name: str
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None = None
    pr_auc: float | None = None
    fit_time_s: float = 0.0
    predict_time_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Flatten metrics into a CSV-friendly dictionary."""
        row = asdict(self)
        meta = row.pop("metadata")
        for k, v in meta.items():
            row[f"meta_{k}"] = v
        return row


@dataclass(frozen=True)
class RegressionResult:
    """Immutable benchmark record for regression experiments."""

    model_name: str
    dataset_name: str
    mae: float
    rmse: float
    r2: float
    mape: float | None = None
    fit_time_s: float = 0.0
    predict_time_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Flatten metrics into a CSV-friendly dictionary."""
        row = asdict(self)
        meta = row.pop("metadata")
        for k, v in meta.items():
            row[f"meta_{k}"] = v
        return row


@dataclass(frozen=True)
class ForecastResult:
    """Immutable benchmark record for time-series forecasting models."""

    model_name: str
    series_name: str
    horizon: int
    mae: float
    mse: float
    rmse: float
    mape: float
    smape: float
    fit_time_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Flatten metrics into a CSV-friendly dictionary."""
        row = asdict(self)
        meta = row.pop("metadata")
        for k, v in meta.items():
            row[f"meta_{k}"] = v
        return row


@dataclass(frozen=True)
class ClusteringResult:
    """Immutable benchmark record for unsupervised clustering models."""

    model_name: str
    dataset_name: str
    n_clusters: int
    noise_ratio: float
    silhouette: float | None
    davies_bouldin: float | None
    calinski_harabasz: float | None
    fit_time_s: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Flatten metrics into a CSV-friendly dictionary."""
        row = asdict(self)
        meta = row.pop("metadata")
        for k, v in meta.items():
            row[f"meta_{k}"] = v
        return row
