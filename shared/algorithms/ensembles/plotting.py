"""Publication-grade plotting helpers for ensemble experiments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from shared.algorithms.ensembles.bias_variance import BiasVariancePoint
from shared.core.plotting import PALETTE, configure_plot_style, save_figure


def plot_decision_boundaries_grid(
    models: Sequence[tuple[str, object]],
    X: np.ndarray,
    y: np.ndarray,
    out_path: Path,
    *,
    ncols: int = 3,
    suptitle: str = "Decision Boundaries Comparison",
    step: float = 0.04,
) -> Path:
    """Plot a grid of 2D decision boundaries for fitted classifiers."""
    configure_plot_style()
    n = len(models)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows), squeeze=False)

    x_min, x_max = X[:, 0].min() - 0.6, X[:, 0].max() + 0.6
    y_min, y_max = X[:, 1].min() - 0.6, X[:, 1].max() + 0.6
    xx, yy = np.meshgrid(np.arange(x_min, x_max, step), np.arange(y_min, y_max, step))
    grid = np.c_[xx.ravel(), yy.ravel()]

    for idx, (name, model) in enumerate(models):
        ax = axes[idx // ncols][idx % ncols]
        if hasattr(model, "predict_proba"):
            zz = model.predict_proba(grid)[:, 1].reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=15, cmap="RdBu", alpha=0.55)
            ax.contour(xx, yy, zz, levels=[0.5], colors=["#111827"], linewidths=1.2)
        else:
            zz = model.predict(grid).reshape(xx.shape)
            ax.contourf(xx, yy, zz, levels=1, cmap="RdBu", alpha=0.45)
        ax.scatter(
            X[:, 0],
            X[:, 1],
            c=y,
            cmap="bwr",
            edgecolors="#111827",
            linewidths=0.4,
            s=18,
            alpha=0.85,
        )
        ax.set_title(name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return save_figure(fig, out_path)


def plot_bias_variance_decomposition(
    points: Sequence[BiasVariancePoint],
    out_path: Path,
    *,
    xlabel: str = "Polynomial Degree",
    title: str = "Empirical Bias-Variance Trade-off (Monte Carlo)",
) -> Path:
    """Plot Bias^2, Variance, Train MSE, and Test MSE versus complexity."""
    configure_plot_style()
    comps = [p.complexity for p in points]
    bias_sq = [p.bias_sq for p in points]
    var = [p.variance for p in points]
    total = [p.total_mse for p in points]
    train = [p.train_mse for p in points]
    noise = [p.noise_sq for p in points]

    best_idx = int(np.argmin(total))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(comps, bias_sq, marker="o", color=PALETTE[0], lw=2.0, label=r"$\mathrm{Bias}^2$")
    ax.plot(comps, var, marker="s", color=PALETTE[1], lw=2.0, label="Variance")
    ax.plot(comps, total, marker="^", color=PALETTE[2], lw=2.4, label="Test MSE")
    ax.plot(comps, train, marker="d", ls="--", color=PALETTE[7], lw=1.6, label="Train MSE")
    ax.plot(comps, noise, ls=":", color=PALETTE[3], lw=1.6, label=r"Irreducible Noise $\sigma^2$")
    ax.axvline(comps[best_idx], color=PALETTE[2], ls="-.", alpha=0.6, lw=1.2)
    ax.annotate(
        f"Optimum ({xlabel.split()[0]}={comps[best_idx]}, MSE={total[best_idx]:.2f})",
        xy=(comps[best_idx], total[best_idx]),
        xytext=(comps[best_idx] + 1.2, total[best_idx] + 0.35),
        arrowprops={"arrowstyle": "->", "color": PALETTE[2]},
        fontsize=9,
        fontweight="bold",
        color=PALETTE[2],
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_title(title)
    ax.set_ylim(0, min(max(total) * 1.15, 4.0))
    ax.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.tight_layout()
    return save_figure(fig, out_path)
