"""Empirical Monte Carlo Bias-Variance-Noise decomposition for regression models."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.base import RegressorMixin, clone


@dataclass(frozen=True)
class BiasVariancePoint:
    """Immutable bias-variance decomposition record at one model complexity level."""

    label: str
    complexity: int
    bias_sq: float
    variance: float
    noise_sq: float
    total_mse: float
    train_mse: float

    def to_row(self) -> dict[str, float | int | str]:
        return asdict(self)


def decompose_bias_variance(
    estimator_factory: Callable[[int], RegressorMixin],
    complexities: list[int],
    true_fn: Callable[[np.ndarray], np.ndarray],
    *,
    x_min: float = -3.0,
    x_max: float = 3.0,
    n_train: int = 70,
    n_test: int = 200,
    noise_std: float = 0.65,
    n_trials: int = 80,
    seed: int = 42,
    label_prefix: str = "deg",
) -> list[BiasVariancePoint]:
    """Estimate Bias^2, Variance, irreducible noise, and MSE via Monte Carlo trials."""
    rng = np.random.default_rng(seed)
    x_test = np.linspace(x_min, x_max, n_test).reshape(-1, 1)
    y_true_test = true_fn(x_test).ravel()

    # Pre-sample identical training sets across complexities for fair comparison.
    train_sets = []
    for _ in range(n_trials):
        x_tr = rng.uniform(x_min, x_max, size=(n_train, 1))
        y_tr = true_fn(x_tr).ravel() + rng.normal(0.0, noise_std, size=n_train)
        train_sets.append((x_tr, y_tr))

    results: list[BiasVariancePoint] = []
    for comp in complexities:
        template = estimator_factory(comp)
        preds = np.empty((n_trials, n_test), dtype=float)
        train_mses = np.empty(n_trials, dtype=float)
        test_mses = np.empty(n_trials, dtype=float)

        for t, (x_tr, y_tr) in enumerate(train_sets):
            model = clone(template)
            model.fit(x_tr, y_tr)
            y_tr_pred = model.predict(x_tr)
            y_te_pred = model.predict(x_test)
            y_te_noisy = y_true_test + rng.normal(0.0, noise_std, size=n_test)
            preds[t] = y_te_pred
            train_mses[t] = float(np.mean((y_tr - y_tr_pred) ** 2))
            test_mses[t] = float(np.mean((y_te_noisy - y_te_pred) ** 2))

        mean_pred = np.mean(preds, axis=0)
        bias_sq = float(np.mean((mean_pred - y_true_test) ** 2))
        variance = float(np.mean(np.var(preds, axis=0)))
        results.append(
            BiasVariancePoint(
                label=f"{label_prefix}={comp}",
                complexity=comp,
                bias_sq=bias_sq,
                variance=variance,
                noise_sq=noise_std**2,
                total_mse=float(np.mean(test_mses)),
                train_mse=float(np.mean(train_mses)),
            )
        )
    return results
