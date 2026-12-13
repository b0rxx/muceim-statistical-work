"""Core experiments for Topic 01 (Activities 1, 2, and 3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, VotingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from shared.algorithms.ensembles.bias_variance import (
    BiasVariancePoint,
    decompose_bias_variance,
)
from shared.algorithms.ensembles.builders import (
    build_diverse_base_classifiers,
    build_ensemble_suite,
)
from shared.algorithms.ensembles.plotting import (
    plot_bias_variance_decomposition,
    plot_decision_boundaries_grid,
)
from shared.core.evaluation import evaluate_classifier
from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from shared.core.results import ClassificationResult


def true_nonlinear_signal(x: np.ndarray) -> np.ndarray:
    """Nonlinear target function f(x) = sin(1.5 x) + 0.25 x^2."""
    return np.sin(1.5 * x) + 0.25 * (x**2)


def _poly_factory(degree: int) -> Pipeline:
    return Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("reg", Ridge(alpha=1e-6)),
        ]
    )


def run_activity_1_bias_variance(figures_dir: Path, seed: int = 42) -> list[BiasVariancePoint]:
    """Act. 1 (Slide 13): Underfitting/Balanced/Overfitting + Monte Carlo Bias^2-Variance."""
    complexities = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15]
    points = decompose_bias_variance(
        _poly_factory,
        complexities,
        true_nonlinear_signal,
        n_train=65,
        n_test=200,
        noise_std=0.55,
        n_trials=80,
        seed=seed,
        label_prefix="deg",
    )

    # Figure 1a: Side-by-side illustrative polynomial fits + Monte Carlo decomposition
    configure_plot_style()
    rng = np.random.default_rng(seed)
    x_tr = np.sort(rng.uniform(-3.0, 3.0, size=65)).reshape(-1, 1)
    y_tr = true_nonlinear_signal(x_tr).ravel() + rng.normal(0.0, 0.55, size=65)
    x_grid = np.linspace(-3.0, 3.0, 300).reshape(-1, 1)
    y_true = true_nonlinear_signal(x_grid).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1))
    ax0 = axes[0]
    ax0.scatter(x_tr, y_tr, s=18, alpha=0.55, color=PALETTE[7], label="Noisy training data")
    ax0.plot(x_grid, y_true, lw=2.0, ls="--", color="#111827", label=r"True $f(x)=\sin(1.5x)+0.25x^2$")
    for deg, col, lbl in [
        (1, PALETTE[1], "Underfit (deg=1, High Bias)"),
        (5, PALETTE[2], "Balanced (deg=5, Optimal)"),
        (15, PALETTE[4], "Overfit (deg=15, High Variance)"),
    ]:
        mdl = _poly_factory(deg)
        mdl.fit(x_tr, y_tr)
        ax0.plot(x_grid, np.clip(mdl.predict(x_grid), -2.5, 4.5), lw=2.0, color=col, label=lbl)
    ax0.set_ylim(-2.5, 4.5)
    ax0.set_xlabel("x")
    ax0.set_ylabel("y")
    ax0.set_title("(a) Polynomial Fits: Underfitting vs. Overfitting")
    ax0.legend(fontsize=8, loc="upper left")

    ax1 = axes[1]
    comps = [p.complexity for p in points]
    ax1.plot(comps, [p.bias_sq for p in points], marker="o", color=PALETTE[0], lw=2.0, label=r"$\mathrm{Bias}^2$")
    ax1.plot(comps, [p.variance for p in points], marker="s", color=PALETTE[1], lw=2.0, label="Variance")
    ax1.plot(comps, [p.total_mse for p in points], marker="^", color=PALETTE[2], lw=2.4, label="Test MSE")
    ax1.plot(comps, [p.train_mse for p in points], marker="d", ls="--", color=PALETTE[7], lw=1.5, label="Train MSE")
    ax1.axhline(0.55**2, ls=":", color=PALETTE[3], lw=1.6, label=r"Irreducible $\sigma^2$")
    best_pt = min(points, key=lambda p: p.total_mse)
    ax1.axvline(best_pt.complexity, ls="-.", color=PALETTE[2], alpha=0.65, lw=1.2)
    ax1.set_ylim(0, min(max(p.total_mse for p in points) * 1.1, 2.5))
    ax1.set_xlabel("Polynomial Degree")
    ax1.set_ylabel("Mean Squared Error (MSE)")
    ax1.set_title(f"(b) Monte Carlo Decomposition (80 trials; opt deg={best_pt.complexity})")
    ax1.legend(fontsize=8, loc="upper left", ncol=2)

    fig.tight_layout()
    save_figure(fig, figures_dir / "act1_bias_variance.png")
    plot_bias_variance_decomposition(points, figures_dir / "act1_bias_variance_standalone.png")
    return points


@dataclass(frozen=True)
class BaggingBoostingRow:
    """Comparison row for single tree, manual bagging, AdaBoost, and GBDT regression."""

    method: str
    train_rmse: float
    test_rmse: float
    prediction_std: float

    def to_row(self) -> dict[str, float | str]:
        return asdict(self)


def run_activity_2_bagging_boosting_diversity(
    figures_dir: Path, seed: int = 42
) -> tuple[list[BaggingBoostingRow], list[dict[str, float | str]]]:
    """Act. 2 (Slide 28): Manual Bagging vs. Boosting regression + Model Diversity on make_moons."""
    rng = np.random.default_rng(seed)
    x_all = rng.uniform(-3.0, 3.0, size=(240, 1))
    y_all = true_nonlinear_signal(x_all).ravel() + rng.normal(0.0, 0.50, size=240)
    x_tr, x_te, y_tr, y_te = train_test_split(x_all, y_all, test_size=0.35, random_state=seed)
    x_grid = np.linspace(-3.0, 3.0, 250).reshape(-1, 1)

    # Single deep tree (high variance)
    single_tree = DecisionTreeRegressor(max_depth=8, random_state=seed).fit(x_tr, y_tr)

    # Manual Bootstrap Bagging (40 deep trees in parallel)
    n_bags = 40
    bag_models: list[DecisionTreeRegressor] = []
    bag_grid_preds = []
    bag_tr_preds = []
    bag_te_preds = []
    for b in range(n_bags):
        idx = rng.integers(0, len(x_tr), size=len(x_tr))
        m = DecisionTreeRegressor(max_depth=8, random_state=seed + b).fit(x_tr[idx], y_tr[idx])
        bag_models.append(m)
        bag_grid_preds.append(m.predict(x_grid))
        bag_tr_preds.append(m.predict(x_tr))
        bag_te_preds.append(m.predict(x_te))
    bag_grid_arr = np.asarray(bag_grid_preds)
    bag_mean_grid = bag_grid_arr.mean(axis=0)
    bag_tr_mean = np.mean(bag_tr_preds, axis=0)
    bag_te_mean = np.mean(bag_te_preds, axis=0)

    # Sequential Boosting (AdaBoost & Gradient Boosting with shallow trees)
    ada = AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=3, random_state=seed),
        n_estimators=50,
        learning_rate=0.5,
        random_state=seed,
    ).fit(x_tr, y_tr)
    gbdt = GradientBoostingRegressor(
        n_estimators=60,
        learning_rate=0.08,
        max_depth=3,
        random_state=seed,
    ).fit(x_tr, y_tr)

    def _rmse(yt: np.ndarray, yp: np.ndarray) -> float:
        return float(np.sqrt(np.mean((yt - yp) ** 2)))

    reg_rows = [
        BaggingBoostingRow(
            "Single Deep Tree (depth=8)",
            _rmse(y_tr, single_tree.predict(x_tr)),
            _rmse(y_te, single_tree.predict(x_te)),
            float(np.std(single_tree.predict(x_grid) - true_nonlinear_signal(x_grid).ravel())),
        ),
        BaggingBoostingRow(
            "Manual Bagging (40 trees)",
            _rmse(y_tr, bag_tr_mean),
            _rmse(y_te, bag_te_mean),
            float(np.std(bag_mean_grid - true_nonlinear_signal(x_grid).ravel())),
        ),
        BaggingBoostingRow(
            "AdaBoost (50 depth-3 trees)",
            _rmse(y_tr, ada.predict(x_tr)),
            _rmse(y_te, ada.predict(x_te)),
            float(np.std(ada.predict(x_grid) - true_nonlinear_signal(x_grid).ravel())),
        ),
        BaggingBoostingRow(
            "Gradient Boosting (60 depth-3)",
            _rmse(y_tr, gbdt.predict(x_tr)),
            _rmse(y_te, gbdt.predict(x_te)),
            float(np.std(gbdt.predict(x_grid) - true_nonlinear_signal(x_grid).ravel())),
        ),
    ]

    # Plot Bagging vs. Boosting regression
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    ax0, ax1 = axes
    ax0.scatter(x_tr, y_tr, s=14, alpha=0.35, color=PALETTE[7], label="Train points")
    for p in bag_grid_arr[:15]:
        ax0.plot(x_grid, p, color=PALETTE[3], alpha=0.22, lw=0.9)
    ax0.plot(x_grid, true_nonlinear_signal(x_grid), ls="--", color="#111827", lw=1.8, label="True f(x)")
    ax0.plot(x_grid, bag_mean_grid, color=PALETTE[0], lw=2.3, label=f"Bagging mean (Test RMSE={reg_rows[1].test_rmse:.2f})")
    ax0.set_title("(a) Parallel Bagging: Variance Averaging (40 trees)")
    ax0.set_xlabel("x")
    ax0.set_ylabel("y")
    ax0.legend(fontsize=8, loc="upper left")

    ax1.scatter(x_tr, y_tr, s=14, alpha=0.35, color=PALETTE[7], label="Train points")
    ax1.plot(x_grid, true_nonlinear_signal(x_grid), ls="--", color="#111827", lw=1.8, label="True f(x)")
    staged = list(gbdt.staged_predict(x_grid))
    for step_idx, alpha_val in [(0, 0.45), (9, 0.55), (24, 0.65)]:
        ax1.plot(x_grid, staged[step_idx], lw=1.3, alpha=alpha_val, color=PALETTE[4], label=f"GBDT iter {step_idx + 1}" if step_idx == 0 else None)
    ax1.plot(x_grid, ada.predict(x_grid), color=PALETTE[3], lw=1.8, label=f"AdaBoost (RMSE={reg_rows[2].test_rmse:.2f})")
    ax1.plot(x_grid, gbdt.predict(x_grid), color=PALETTE[1], lw=2.3, label=f"GBDT final (RMSE={reg_rows[3].test_rmse:.2f})")
    ax1.set_title("(b) Sequential Boosting: Iterative Bias Reduction")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act2_bagging_vs_boosting.png")

    # Part 2b: Model Diversity on make_moons (homogeneous vs heterogeneous ensemble)
    Xm, ym = make_moons(n_samples=600, noise=0.28, random_state=seed)
    Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.30, stratify=ym, random_state=seed)

    base_learners = build_diverse_base_classifiers(seed)
    fitted_base: list[tuple[str, object]] = []
    base_preds: dict[str, np.ndarray] = {}
    diversity_rows: list[dict[str, float | str]] = []

    for name, est in base_learners:
        m = clone(est).fit(Xm_tr, ym_tr)
        pred = m.predict(Xm_te)
        fitted_base.append((name.upper(), m))
        base_preds[name.upper()] = pred
        diversity_rows.append(
            {
                "model": name.upper(),
                "type": "Base learner",
                "test_accuracy": float(accuracy_score(ym_te, pred)),
                "avg_pairwise_disagreement": 0.0,
            }
        )

    # Compute mean pairwise disagreement for heterogeneous base learners
    names = list(base_preds.keys())
    disagreements = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            disagreements.append(float(np.mean(base_preds[names[i]] != base_preds[names[j]])))
    hetero_disagreement = float(np.mean(disagreements))

    # Homogeneous ensemble (4 identical trees -> zero diversity)
    homo_ens = VotingClassifier(
        estimators=[(f"dt{i}", DecisionTreeClassifier(max_depth=4, random_state=seed)) for i in range(4)],
        voting="soft",
    ).fit(Xm_tr, ym_tr)
    homo_acc = float(accuracy_score(ym_te, homo_ens.predict(Xm_te)))

    # Heterogeneous soft-voting ensemble
    hetero_ens = VotingClassifier(estimators=build_diverse_base_classifiers(seed), voting="soft").fit(Xm_tr, ym_tr)
    hetero_acc = float(accuracy_score(ym_te, hetero_ens.predict(Xm_te)))

    diversity_rows.append(
        {
            "model": "Homogeneous Ensemble (4 identical DTs)",
            "type": "Homogeneous",
            "test_accuracy": homo_acc,
            "avg_pairwise_disagreement": 0.0,
        }
    )
    diversity_rows.append(
        {
            "model": "Heterogeneous Soft Voting (LR+DT+kNN+SVM)",
            "type": "Heterogeneous",
            "test_accuracy": hetero_acc,
            "avg_pairwise_disagreement": hetero_disagreement,
        }
    )

    plot_decision_boundaries_grid(
        [
            (f"{lbl} (acc={accuracy_score(ym_te, m.predict(Xm_te)):.3f})", m)
            for lbl, m in fitted_base
        ]
        + [
            (f"Homogeneous 4xDT (acc={homo_acc:.3f})", homo_ens),
            (f"Heterogeneous Ensemble (acc={hetero_acc:.3f})", hetero_ens),
        ],
        Xm_te,
        ym_te,
        figures_dir / "act2_model_diversity_moons.png",
        ncols=3,
        suptitle="Model Diversity on Interleaving Half-Moons (Test Set)",
    )
    return reg_rows, diversity_rows


def run_activity_3_voting_stacking(
    figures_dir: Path, seed: int = 42
) -> list[ClassificationResult]:
    """Act. 3 (Slide 44): Voting, Stacking, Bagging, and Boosting on Breast Cancer Wisconsin."""
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    suite = build_ensemble_suite(seed)
    results: list[ClassificationResult] = []
    for name, est in suite.items():
        cv_scores = cross_val_score(clone(est), X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=1)
        res, _, _ = evaluate_classifier(
            clone(est),
            X_tr,
            y_tr,
            X_te,
            y_te,
            model_name=name,
            dataset_name="breast_cancer",
            metadata={
                "cv5_acc_mean": float(np.mean(cv_scores)),
                "cv5_acc_std": float(np.std(cv_scores)),
            },
        )
        results.append(res)

    # Bar chart comparing 5-fold CV accuracy, Test F1, and fit time
    configure_plot_style()
    names = [r.model_name for r in results]
    cv_means = [float(r.metadata["cv5_acc_mean"]) for r in results]
    cv_stds = [float(r.metadata["cv5_acc_std"]) for r in results]
    test_f1 = [r.f1 for r in results]
    fit_ms = [r.fit_time_s * 1000.0 for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.2))
    ypos = np.arange(len(names))
    ax0 = axes[0]
    ax0.barh(ypos - 0.18, cv_means, xerr=cv_stds, height=0.35, color=PALETTE[0], alpha=0.88, label="5-Fold CV Accuracy")
    ax0.barh(ypos + 0.18, test_f1, height=0.35, color=PALETTE[2], alpha=0.88, label="Hold-out Test F1")
    ax0.set_yticks(ypos)
    ax0.set_yticklabels(names, fontsize=8.5)
    ax0.set_xlim(0.88, 1.005)
    ax0.invert_yaxis()
    ax0.set_xlabel("Score")
    ax0.set_title("(a) Predictive Performance (Breast Cancer, n=569)")
    ax0.legend(fontsize=8, loc="lower left")

    ax1 = axes[1]
    colors = [PALETTE[7] if i < 4 else PALETTE[1] for i in range(len(names))]
    ax1.barh(ypos, fit_ms, color=colors, alpha=0.88)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Training Time (ms)")
    ax1.set_title("(b) Computational Cost (Base Learners vs. Ensembles)")
    for i, ms in enumerate(fit_ms):
        ax1.text(ms + max(fit_ms) * 0.02, i, f"{ms:.1f} ms", va="center", fontsize=8)
    ax1.set_xlim(0, max(fit_ms) * 1.22)

    fig.tight_layout()
    save_figure(fig, figures_dir / "act3_voting_stacking_benchmark.png")
    return results
