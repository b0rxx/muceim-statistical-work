"""Experiments for Topic 02: Bootstrap/CLT (Act 4), RF vs ET (Act 5), Optimization (Act 6)."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import randint, skew
from sklearn.datasets import load_diabetes, make_classification
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from shared.algorithms.ensembles.bagging import (
    BootstrapCI,
    bootstrap_percentile_ci,
    fit_rf_with_oob_early_stopping,
)
from shared.core.evaluation import evaluate_classifier, evaluate_regressor
from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from shared.core.results import ClassificationResult, RegressionResult


def run_activity_4_bootstrap_clt(
    figures_dir: Path, seed: int = 42
) -> tuple[list[dict[str, float | int]], list[BootstrapCI]]:
    """Act. 4 (Slide 15): CLT convergence, ~63.2% coverage, and Bootstrap CIs on Gamma data."""
    rng = np.random.default_rng(seed)
    population = rng.gamma(shape=2.0, scale=25.0, size=50_000)
    true_mean = float(np.mean(population))
    true_med = float(np.median(population))
    true_var = float(np.var(population, ddof=1))

    # CLT check across sample sizes
    clt_rows: list[dict[str, float | int]] = []
    clt_means_map: dict[int, np.ndarray] = {}
    for n in (5, 15, 30, 60):
        draws = rng.choice(population, size=(2000, n), replace=True)
        means = draws.mean(axis=1)
        clt_means_map[n] = means
        unique_fracs = [len(np.unique(rng.integers(0, n, size=n))) / n for _ in range(500)]
        clt_rows.append(
            {
                "sample_size": n,
                "empirical_mean": float(np.mean(means)),
                "empirical_var": float(np.var(means, ddof=1)),
                "theoretical_clt_var": true_var / n,
                "skewness": float(skew(means)),
                "bootstrap_unique_pct": float(np.mean(unique_fracs) * 100.0),
            }
        )

    # Single observed sample (n=35) -> Bootstrap CIs for mean, median, variance
    obs_sample = rng.choice(population, size=35, replace=False)
    ci_mean, dist_mean = bootstrap_percentile_ci(
        obs_sample, lambda a: float(np.mean(a)), name="Mean", true_value=true_mean, seed=seed
    )
    ci_med, dist_med = bootstrap_percentile_ci(
        obs_sample, lambda a: float(np.median(a)), name="Median", true_value=true_med, seed=seed + 1
    )
    ci_var, dist_var = bootstrap_percentile_ci(
        obs_sample, lambda a: float(np.var(a, ddof=1)), name="Variance", true_value=true_var, seed=seed + 2
    )
    cis = [ci_mean, ci_med, ci_var]

    configure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    axes[0].hist(population, bins=45, density=True, color=PALETTE[7], alpha=0.55, label="Gamma(2, 25)")
    axes[0].hist(clt_means_map[30], bins=35, density=True, color=PALETTE[0], alpha=0.75, label="Sample means (n=30)")
    axes[0].axvline(true_mean, color=PALETTE[1], lw=1.8, ls="--", label=f"True mean={true_mean:.1f}")
    axes[0].set_title("(a) Skewed Pop. vs. CLT Means")
    axes[0].set_xlabel("Value")
    axes[0].set_ylabel("Density")
    axes[0].set_xlim(0, 180)
    axes[0].legend(fontsize=7.5)

    for ax, dist, ci, col, title in [
        (axes[1], dist_mean, ci_mean, PALETTE[0], "(b) Bootstrap Mean (95% CI)"),
        (axes[2], dist_med, ci_med, PALETTE[2], "(c) Bootstrap Median (95% CI)"),
    ]:
        ax.hist(dist, bins=32, density=True, color=col, alpha=0.68, edgecolor="white")
        ax.axvline(ci.ci_low, color=PALETTE[1], ls="--", lw=1.5, label=f"95% CI [{ci.ci_low:.1f}, {ci.ci_high:.1f}]")
        ax.axvline(ci.ci_high, color=PALETTE[1], ls="--", lw=1.5)
        ax.axvline(ci.true_value, color="#111827", ls="-", lw=1.8, label=f"True={ci.true_value:.1f}")
        ax.set_title(title)
        ax.set_xlabel(ci.statistic)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    save_figure(fig, figures_dir / "act4_bootstrap_clt.png")
    return clt_rows, cis


def run_activity_5_rf_vs_et(
    figures_dir: Path, seed: int = 42
) -> tuple[list[ClassificationResult], list[RegressionResult]]:
    """Act. 5 (Slide 23): Compare DT, Random Forest, and Extra Trees on Classification & Regression."""
    Xc, yc = make_classification(
        n_samples=1200,
        n_features=30,
        n_informative=12,
        n_redundant=8,
        class_sep=0.9,
        flip_y=0.05,
        random_state=seed,
    )
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.30, stratify=yc, random_state=seed)

    clf_models = [
        ("Decision Tree", DecisionTreeClassifier(random_state=seed)),
        ("Random Forest (150)", RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)),
        ("Extra Trees (150)", ExtraTreesClassifier(n_estimators=150, random_state=seed, n_jobs=1)),
    ]
    clf_results: list[ClassificationResult] = []
    for name, mdl in clf_models:
        res, _, _ = evaluate_classifier(mdl, Xc_tr, yc_tr, Xc_te, yc_te, model_name=name, dataset_name="synth_30f")
        clf_results.append(res)

    # Regression on real scikit-learn Diabetes dataset (n=442, d=10)
    Xr, yr = load_diabetes(return_X_y=True)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=seed)
    reg_models = [
        ("Decision Tree Reg", DecisionTreeRegressor(random_state=seed)),
        ("RF Regressor (150)", RandomForestRegressor(n_estimators=150, random_state=seed, n_jobs=1)),
        ("ET Regressor (150)", ExtraTreesRegressor(n_estimators=150, random_state=seed, n_jobs=1)),
    ]
    reg_results: list[RegressionResult] = []
    for name, mdl in reg_models:
        res, _ = evaluate_regressor(mdl, Xr_tr, yr_tr, Xr_te, yr_te, model_name=name, dataset_name="diabetes")
        reg_results.append(res)

    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.8))
    x = np.arange(len(clf_results))
    w = 0.35
    axes[0].bar(x - w / 2, [r.accuracy for r in clf_results], w, color=PALETTE[0], label="Accuracy")
    axes[0].bar(x + w / 2, [r.roc_auc or 0.0 for r in clf_results], w, color=PALETTE[2], label="ROC-AUC")
    for i, r in enumerate(clf_results):
        axes[0].text(i, max(r.accuracy, r.roc_auc or 0.0) + 0.015, f"{r.fit_time_s * 1000:.0f} ms", ha="center", fontsize=8, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r.model_name for r in clf_results], fontsize=8.5)
    axes[0].set_ylim(0.65, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) Classification (30 features, n=1200)")
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].bar(x - w / 2, [r.rmse for r in reg_results], w, color=PALETTE[1], label="Test RMSE (lower better)")
    ax2 = axes[1].twinx()
    ax2.plot(x, [r.r2 for r in reg_results], marker="o", color=PALETTE[0], lw=2.0, label="R² (higher better)")
    ax2.spines["top"].set_visible(False)
    for i, r in enumerate(reg_results):
        axes[1].text(i - w / 2, r.rmse + 1.8, f"{r.fit_time_s * 1000:.0f}ms", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([r.model_name for r in reg_results], fontsize=8.5)
    axes[1].set_ylabel("Test RMSE")
    ax2.set_ylabel("R²")
    axes[1].set_title("(b) Regression (Diabetes, n=442)")
    axes[1].legend(fontsize=8, loc="upper right")
    ax2.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act5_rf_vs_et.png")
    return clf_results, reg_results


def run_activity_6_optimization(
    figures_dir: Path, seed: int = 42
) -> tuple[list[dict[str, float | str | int]], list[dict[str, float | int]]]:
    """Act. 6 (Slide 38): Feature Selection, CV, OOB Early Stopping, Grid vs. Random Search & ROC."""
    X, y = make_classification(
        n_samples=700,
        n_features=80,
        n_informative=8,
        n_redundant=8,
        class_sep=0.85,
        flip_y=0.06,
        random_state=seed,
    )
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    rows: list[dict[str, float | str | int]] = []

    # 1. Baseline RF on all 80 features
    base_rf = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)
    base_cv = cross_val_score(base_rf, X_tr, y_tr, cv=cv, scoring="accuracy", n_jobs=1)
    base_res, _, _ = evaluate_classifier(base_rf, X_tr, y_tr, X_te, y_te, model_name="Baseline RF (80 feats)", dataset_name="noisy80")
    rows.append(
        {
            "strategy": "Baseline RF (all 80 features)",
            "cv_acc": float(np.mean(base_cv)),
            "test_acc": base_res.accuracy,
            "test_f1": base_res.f1,
            "roc_auc": base_res.roc_auc or 0.0,
            "fit_time_s": base_res.fit_time_s,
            "n_fits": 1,
        }
    )

    # 2. Feature Importance (MDI + Permutation) -> Select Top 12 features
    base_rf.fit(X_tr, y_tr)
    perm = permutation_importance(base_rf, X_tr, y_tr, n_repeats=5, random_state=seed, n_jobs=1)
    top_k = 12
    top_idx = np.argsort(base_rf.feature_importances_)[::-1][:top_k]
    X_tr_top, X_te_top = X_tr[:, top_idx], X_te[:, top_idx]

    fs_rf = RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=1)
    fs_cv = cross_val_score(fs_rf, X_tr_top, y_tr, cv=cv, scoring="accuracy", n_jobs=1)
    fs_res, _, _ = evaluate_classifier(fs_rf, X_tr_top, y_tr, X_te_top, y_te, model_name="RF + Top-12 FI", dataset_name="noisy80")
    rows.append(
        {
            "strategy": f"RF + Feature Selection (Top-{top_k})",
            "cv_acc": float(np.mean(fs_cv)),
            "test_acc": fs_res.accuracy,
            "test_f1": fs_res.f1,
            "roc_auc": fs_res.roc_auc or 0.0,
            "fit_time_s": fs_res.fit_time_s,
            "n_fits": 1,
        }
    )

    # 3. OOB Early Stopping on selected features
    t0 = time.perf_counter()
    oob_rf, oob_hist, stopped_at = fit_rf_with_oob_early_stopping(
        X_tr_top, y_tr, X_te_top, y_te, min_trees=10, max_trees=200, step=5, patience=6, seed=seed
    )
    oob_time = time.perf_counter() - t0
    oob_res, _, _ = evaluate_classifier(
        oob_rf, X_tr_top, y_tr, X_te_top, y_te, model_name=f"RF + OOB ES (best={oob_rf.n_estimators})", dataset_name="noisy80"
    )
    rows.append(
        {
            "strategy": f"RF + OOB Early Stop ({oob_rf.n_estimators} trees)",
            "cv_acc": float(oob_rf.oob_score_),
            "test_acc": oob_res.accuracy,
            "test_f1": oob_res.f1,
            "roc_auc": oob_res.roc_auc or 0.0,
            "fit_time_s": oob_time,
            "n_fits": len(oob_hist),
        }
    )

    # 4. RandomizedSearchCV (24 candidates x 5 folds = 120 fits)
    param_dist = {
        "n_estimators": randint(60, 220),
        "max_depth": [None, 6, 10, 16],
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 5),
        "max_features": ["sqrt", "log2", 0.5],
    }
    t0 = time.perf_counter()
    rand_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=1),
        param_distributions=param_dist,
        n_iter=24,
        cv=cv,
        scoring="accuracy",
        random_state=seed,
        n_jobs=1,
    ).fit(X_tr_top, y_tr)
    rand_time = time.perf_counter() - t0
    rand_res, _, _ = evaluate_classifier(
        rand_search.best_estimator_, X_tr_top, y_tr, X_te_top, y_te, model_name="RandomizedSearchCV", dataset_name="noisy80"
    )
    rows.append(
        {
            "strategy": "RandomizedSearchCV (24x5 fits)",
            "cv_acc": float(rand_search.best_score_),
            "test_acc": rand_res.accuracy,
            "test_f1": rand_res.f1,
            "roc_auc": rand_res.roc_auc or 0.0,
            "fit_time_s": rand_time,
            "n_fits": 24 * 5,
        }
    )

    # 5. GridSearchCV (3x3x2x2x2 = 72 candidates x 5 folds = 360 fits)
    param_grid = {
        "n_estimators": [80, 140, 200],
        "max_depth": [None, 8, 16],
        "min_samples_split": [2, 6],
        "min_samples_leaf": [1, 3],
        "max_features": ["sqrt", 0.5],
    }
    t0 = time.perf_counter()
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=1),
        param_grid=param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=1,
    ).fit(X_tr_top, y_tr)
    grid_time = time.perf_counter() - t0
    grid_res, y_pred_best, y_score_best = evaluate_classifier(
        grid_search.best_estimator_, X_tr_top, y_tr, X_te_top, y_te, model_name="GridSearchCV", dataset_name="noisy80"
    )
    rows.append(
        {
            "strategy": "GridSearchCV (72x5 fits)",
            "cv_acc": float(grid_search.best_score_),
            "test_acc": grid_res.accuracy,
            "test_f1": grid_res.f1,
            "roc_auc": grid_res.roc_auc or 0.0,
            "fit_time_s": grid_time,
            "n_fits": 72 * 5,
        }
    )

    # Figure 6: OOB early stopping curve + Top-12 Feature Importance + ROC / Confusion Matrix
    configure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7))

    # (a) OOB vs Test error curve
    nt = [h["n_trees"] for h in oob_hist]
    axes[0].plot(nt, [h["oob_error"] for h in oob_hist], marker="o", ms=3, color=PALETTE[0], lw=1.8, label="OOB Error")
    axes[0].plot(nt, [h["test_error"] for h in oob_hist], marker="s", ms=3, color=PALETTE[1], lw=1.8, label="Test Error")
    axes[0].axvline(oob_rf.n_estimators, color=PALETTE[2], ls="--", lw=1.5, label=f"Best ({oob_rf.n_estimators} trees)")
    axes[0].set_xlabel("Number of Trees")
    axes[0].set_ylabel("Classification Error")
    axes[0].set_title(f"(a) OOB Early Stopping (stop@{stopped_at})")
    axes[0].legend(fontsize=7.5)

    # (b) MDI vs Permutation Importance (top 10)
    top10 = top_idx[:10]
    ypos = np.arange(10)
    axes[1].barh(ypos - 0.18, base_rf.feature_importances_[top10], height=0.35, color=PALETTE[0], label="MDI")
    axes[1].barh(ypos + 0.18, np.maximum(perm.importances_mean[top10], 0.0), height=0.35, color=PALETTE[3], label="Permutation")
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels([f"f{i}" for i in top10], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Importance")
    axes[1].set_title("(b) Top-10 Features (80-feat dataset)")
    axes[1].legend(fontsize=7.5)

    # (c) ROC Curve + Confusion Matrix annotation (Appendix Slides 39-42)
    assert y_score_best is not None
    fpr, tpr, _ = roc_curve(y_te, y_score_best)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(y_te, y_pred_best)
    axes[2].plot(fpr, tpr, color=PALETTE[2], lw=2.2, label=f"Tuned RF (AUC={roc_auc:.3f})")
    axes[2].plot([0, 1], [0, 1], ls="--", color=PALETTE[7], lw=1.2, label="Random (AUC=0.50)")
    axes[2].text(
        0.48,
        0.18,
        f"Confusion Matrix:\nTN={cm[0,0]}  FP={cm[0,1]}\nFN={cm[1,0]}  TP={cm[1,1]}",
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].set_title("(c) ROC Curve & Confusion Matrix")
    axes[2].legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act6_rf_optimization.png")
    return rows, oob_hist
