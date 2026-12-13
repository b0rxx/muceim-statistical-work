"""SOLID Protocol definitions for datasets, estimators, and forecasters."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class EstimatorProtocol(Protocol):
    """Minimal scikit-learn compatible supervised estimator contract."""

    def fit(self, X: Any, y: Any) -> Any:
        ...

    def predict(self, X: Any) -> np.ndarray:
        ...


@runtime_checkable
class ForecasterProtocol(Protocol):
    """Minimal time-series forecaster contract."""

    @property
    def name(self) -> str:
        ...

    def fit(self, y_train: np.ndarray, X_train: np.ndarray | None = None) -> ForecasterProtocol:
        ...

    def predict(self, horizon: int, X_future: np.ndarray | None = None) -> np.ndarray:
        ...
