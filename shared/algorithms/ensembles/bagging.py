"""Reusable Bootstrap confidence intervals and OOB early-stopping helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier


@dataclass(frozen=True)
class BootstrapCI:
    """Immutable bootstrap parameter estimate and percentile confidence interval."""

    statistic: str
    true_value: float
    sample_estimate: float
    boot_mean: float
    boot_se: float
    ci_low: float
    ci_high: float
    contains_true: bool

    def to_row(self) -> dict[str, float | str | bool]:
        return asdict(self)


def bootstrap_percentile_ci(
    sample: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    name: str,
    true_value: float,
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[BootstrapCI, np.ndarray]:
    """Compute non-parametric bootstrap distribution and (1 - alpha) percentile CI."""
    rng = np.random.default_rng(seed)
    n = len(sample)
    idx = rng.integers(0, n, size=(n_resamples, n))
    resamples = sample[idx]
    boot_stats = np.array([stat_fn(row) for row in resamples], dtype=float)
    low, high = np.percentile(boot_stats, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    ci = BootstrapCI(
        statistic=name,
        true_value=float(true_value),
        sample_estimate=float(stat_fn(sample)),
        boot_mean=float(np.mean(boot_stats)),
        boot_se=float(np.std(boot_stats, ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        contains_true=bool(low <= true_value <= high),
    )
    return ci, boot_stats


def fit_rf_with_oob_early_stopping(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    min_trees: int = 10,
    max_trees: int = 200,
    step: int = 5,
    patience: int = 6,
    min_delta: float = 0.001,
    seed: int = 42,
) -> tuple[RandomForestClassifier, list[dict[str, float | int]], int]:
    """Grow a warm-start Random Forest monitoring OOB error for early stopping."""
    rf = RandomForestClassifier(
        n_estimators=min_trees,
        oob_score=True,
        warm_start=True,
        random_state=seed,
        n_jobs=1,
    )
    history: list[dict[str, float | int]] = []
    best_oob = -1.0
    best_n = min_trees
    no_improve = 0
    stopped_at = max_trees

    for n_trees in range(min_trees, max_trees + 1, step):
        rf.set_params(n_estimators=n_trees)
        rf.fit(X_train, y_train)
        oob_acc = float(rf.oob_score_)
        test_acc = float(rf.score(X_test, y_test))
        history.append(
            {
                "n_trees": n_trees,
                "oob_error": 1.0 - oob_acc,
                "test_error": 1.0 - test_acc,
                "oob_acc": oob_acc,
                "test_acc": test_acc,
            }
        )
        if oob_acc > best_oob + min_delta:
            best_oob = oob_acc
            best_n = n_trees
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience and stopped_at == max_trees:
                stopped_at = n_trees
                break

    final_rf = RandomForestClassifier(
        n_estimators=best_n,
        oob_score=True,
        random_state=seed,
        n_jobs=1,
    ).fit(X_train, y_train)
    return final_rf, history, stopped_at
