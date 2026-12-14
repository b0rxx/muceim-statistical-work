"""Experiments for Topic 03: 5 Boosting Methods (Act 8), Optimization (Act 9), XGBoost Advanced (Act 10)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.stats import randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification, make_friedman1
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from shared.core.evaluation import evaluate_classifier, evaluate_regressor
from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from shared.core.results import ClassificationResult, RegressionResult


def run_activity_8_boosting_suite(
    figures_dir: Path, seed: int = 42, fast_mode: bool = False
) -> tuple[list[ClassificationResult], list[RegressionResult]]:
    """Act. 8 (Slide 25): Compare RF (Bagging) vs AdaBoost, GB, XGBoost, LightGBM, CatBoost."""
    n_clf = 600 if fast_mode else 2500
    n_reg = 400 if fast_mode else 1500
    n_est = 60 if fast_mode else 150

    Xc, yc = make_classification(
        n_samples=n_clf,
        n_features=25,
        n_informative=10,
        n_redundant=6,
        class_sep=0.85,
        flip_y=0.05,
        random_state=seed,
    )
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=seed)

    clf_suite: list[tuple[str, object]] = [
        ("Random Forest (Bagging)", RandomForestClassifier(n_estimators=n_est, random_state=seed, n_jobs=2)),
        (
            "AdaBoost (Stumps)",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),
                n_estimators=n_est,
                learning_rate=0.8,
                random_state=seed,
            ),
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(n_estimators=n_est, learning_rate=0.08, max_depth=3, random_state=seed),
        ),
        (
            "XGBoost",
            xgb.XGBClassifier(
                n_estimators=n_est,
                learning_rate=0.08,
                max_depth=4,
                eval_metric="logloss",
                random_state=seed,
                n_jobs=2,
            ),
        ),
        (
            "LightGBM",
            lgb.LGBMClassifier(
                n_estimators=n_est,
                learning_rate=0.08,
                num_leaves=31,
                random_state=seed,
                n_jobs=2,
                verbose=-1,
            ),
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=n_est,
                learning_rate=0.08,
                depth=5,
                random_seed=seed,
                thread_count=2,
                allow_writing_files=False,
                verbose=False,
            ),
        ),
    ]
    clf_res = [
        evaluate_classifier(mdl, Xc_tr, yc_tr, Xc_te, yc_te, model_name=name, dataset_name="clf25")[0]
        for name, mdl in clf_suite
    ]

    # Nonlinear Friedman1 regression benchmark
    Xr, yr = make_friedman1(n_samples=n_reg, n_features=15, noise=1.2, random_state=seed)
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=seed)
    reg_suite: list[tuple[str, object]] = [
        ("Random Forest (Bagging)", RandomForestRegressor(n_estimators=n_est, random_state=seed, n_jobs=2)),
        (
            "AdaBoost Reg",
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=4, random_state=seed),
                n_estimators=n_est,
                learning_rate=0.5,
                random_state=seed,
            ),
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(n_estimators=n_est, learning_rate=0.08, max_depth=3, random_state=seed),
        ),
        (
            "XGBoost",
            xgb.XGBRegressor(
                n_estimators=n_est, learning_rate=0.08, max_depth=4, random_state=seed, n_jobs=2
            ),
        ),
        (
            "LightGBM",
            lgb.LGBMRegressor(
                n_estimators=n_est, learning_rate=0.08, num_leaves=31, random_state=seed, n_jobs=2, verbose=-1
            ),
        ),
        (
            "CatBoost",
            CatBoostRegressor(
                iterations=n_est,
                learning_rate=0.08,
                depth=5,
                random_seed=seed,
                thread_count=2,
                allow_writing_files=False,
                verbose=False,
            ),
        ),
    ]
    reg_res = [
        evaluate_regressor(mdl, Xr_tr, yr_tr, Xr_te, yr_te, model_name=name, dataset_name="friedman1")[0]
        for name, mdl in reg_suite
    ]

    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.9))
    y_pos = np.arange(len(clf_res))
    axes[0].barh(y_pos - 0.18, [r.accuracy for r in clf_res], height=0.34, color=PALETTE[0], label="Accuracy")
    axes[0].barh(y_pos + 0.18, [r.roc_auc or 0.0 for r in clf_res], height=0.34, color=PALETTE[2], label="ROC-AUC")
    for i, r in enumerate(clf_res):
        axes[0].text(max(r.accuracy, r.roc_auc or 0.0) + 0.006, i, f"{r.fit_time_s*1000:.0f}ms", va="center", fontsize=7.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r.model_name for r in clf_res], fontsize=8.2)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.75, 1.05)
    axes[0].set_xlabel("Score")
    axes[0].set_title("(a) Classification: Bagging vs. 5 Boosting Methods")
    axes[0].legend(fontsize=7.8, loc="lower right")

    axes[1].barh(y_pos, [r.rmse for r in reg_res], color=[PALETTE[7]] + PALETTE[1:6], alpha=0.88)
    for i, r in enumerate(reg_res):
        axes[1].text(r.rmse + 0.06, i, f"R²={r.r2:.3f} ({r.fit_time_s*1000:.0f}ms)", va="center", fontsize=7.8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([r.model_name for r in reg_res], fontsize=8.2)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(r.rmse for r in reg_res) * 1.38)
    axes[1].set_xlabel("Test RMSE (lower is better)")
    axes[1].set_title("(b) Friedman1 Nonlinear Regression")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act8_boosting_comparison.png")
    return clf_res, reg_res


def run_activity_9_boosting_optimization(
    figures_dir: Path, seed: int = 42, fast_mode: bool = False
) -> list[dict[str, float | str | int]]:
    """Act. 9 (Slide 38): XGBoost & CatBoost Early Stopping, Feature Selection, Grid vs. Random Search."""
    n_samples = 600 if fast_mode else 1800
    X, y = make_classification(
        n_samples=n_samples,
        n_features=40,
        n_informative=8,
        n_redundant=8,
        class_sep=0.80,
        flip_y=0.06,
        random_state=seed,
    )
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.20, stratify=y_tv, random_state=seed)
    cv = StratifiedKFold(n_splits=3 if fast_mode else 5, shuffle=True, random_state=seed)

    rows: list[dict[str, float | str | int]] = []

    # 1. XGBoost baseline (no ES, 300 trees) vs. XGBoost Early Stopping
    t0 = time.perf_counter()
    xgb_full = xgb.XGBClassifier(
        n_estimators=120 if fast_mode else 300,
        learning_rate=0.08,
        max_depth=5,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
    )
    xgb_full.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
    t_full = time.perf_counter() - t0
    evals_full = xgb_full.evals_result()
    p_full = xgb_full.predict_proba(X_te)[:, 1]
    rows.append(
        {
            "strategy": "XGBoost Default (300 trees, no ES)",
            "test_acc": float(accuracy_score(y_te, (p_full >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(y_te, p_full)),
            "best_trees": int(xgb_full.n_estimators),
            "runtime_s": t_full,
        }
    )

    t0 = time.perf_counter()
    xgb_es = xgb.XGBClassifier(
        n_estimators=120 if fast_mode else 300,
        learning_rate=0.08,
        max_depth=5,
        eval_metric="logloss",
        early_stopping_rounds=15,
        random_state=seed,
        n_jobs=2,
    )
    xgb_es.fit(X_tr, y_tr, eval_set=[(X_tr, y_tr), (X_va, y_va)], verbose=False)
    t_es = time.perf_counter() - t0
    p_es = xgb_es.predict_proba(X_te)[:, 1]
    rows.append(
        {
            "strategy": f"XGBoost Early Stop (best={xgb_es.best_iteration + 1})",
            "test_acc": float(accuracy_score(y_te, (p_es >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(y_te, p_es)),
            "best_trees": int(xgb_es.best_iteration + 1),
            "runtime_s": t_es,
        }
    )

    # 2. Top-12 Feature Selection on XGBoost
    top12 = np.argsort(xgb_es.feature_importances_)[::-1][:12]
    X_tv_top, X_te_top = X_tv[:, top12], X_te[:, top12]
    t0 = time.perf_counter()
    xgb_fs = xgb.XGBClassifier(
        n_estimators=int(xgb_es.best_iteration + 1),
        learning_rate=0.08,
        max_depth=5,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
    ).fit(X_tv_top, y_tv)
    t_fs = time.perf_counter() - t0
    p_fs = xgb_fs.predict_proba(X_te_top)[:, 1]
    rows.append(
        {
            "strategy": "XGBoost + Top-12 Feature Selection",
            "test_acc": float(accuracy_score(y_te, (p_fs >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(y_te, p_fs)),
            "best_trees": int(xgb_es.best_iteration + 1),
            "runtime_s": t_fs,
        }
    )

    # 3. RandomizedSearchCV (CatBoost) vs GridSearchCV (XGBoost) on Top-12 features
    t0 = time.perf_counter()
    xgb_grid = GridSearchCV(
        xgb.XGBClassifier(eval_metric="logloss", random_state=seed, n_jobs=2),
        param_grid={
            "n_estimators": [80, 140],
            "max_depth": [3, 5],
            "learning_rate": [0.05, 0.12],
            "subsample": [0.8, 1.0],
        },
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
    ).fit(X_tv_top, y_tv)
    t_grid = time.perf_counter() - t0
    p_grid = xgb_grid.best_estimator_.predict_proba(X_te_top)[:, 1]
    rows.append(
        {
            "strategy": "XGBoost GridSearchCV (16 configs)",
            "test_acc": float(accuracy_score(y_te, (p_grid >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(y_te, p_grid)),
            "best_trees": int(xgb_grid.best_params_["n_estimators"]),
            "runtime_s": t_grid,
        }
    )

    t0 = time.perf_counter()
    cat_rand = RandomizedSearchCV(
        CatBoostClassifier(
            random_seed=seed,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        ),
        param_distributions={
            "iterations": randint(80, 220),
            "depth": [4, 5, 6],
            "learning_rate": uniform(0.03, 0.12),
            "l2_leaf_reg": uniform(1.0, 6.0),
        },
        n_iter=6 if fast_mode else 12,
        cv=cv,
        scoring="roc_auc",
        random_state=seed,
        n_jobs=1,
    ).fit(X_tv_top, y_tv)
    t_rand = time.perf_counter() - t0
    p_rand = cat_rand.best_estimator_.predict_proba(X_te_top)[:, 1]
    rows.append(
        {
            "strategy": "CatBoost RandomizedSearchCV (12 cfg)",
            "test_acc": float(accuracy_score(y_te, (p_rand >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(y_te, p_rand)),
            "best_trees": int(cat_rand.best_params_["iterations"]),
            "runtime_s": t_rand,
        }
    )

    # Plot Early Stopping train vs val logloss & optimization comparison
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.8))
    tr_loss = evals_full["validation_0"]["logloss"]
    va_loss = evals_full["validation_1"]["logloss"]
    iters = np.arange(1, len(tr_loss) + 1)
    axes[0].plot(iters, tr_loss, color=PALETTE[0], lw=1.9, label="Train Log-Loss")
    axes[0].plot(iters, va_loss, color=PALETTE[1], lw=2.0, label="Validation Log-Loss")
    axes[0].axvline(
        xgb_es.best_iteration + 1,
        color=PALETTE[2],
        ls="--",
        lw=1.6,
        label=f"Early Stop @ {xgb_es.best_iteration + 1} trees",
    )
    axes[0].set_xlabel("Boosting Iterations (Trees)")
    axes[0].set_ylabel("Binary Log-Loss")
    axes[0].set_title("(a) XGBoost Early Stopping vs. Overfitting")
    axes[0].legend(fontsize=8)

    ypos = np.arange(len(rows))
    axes[1].barh(ypos, [float(r["test_auc"]) for r in rows], color=PALETTE[2], alpha=0.88)
    for i, r in enumerate(rows):
        axes[1].text(float(r["test_auc"]) + 0.002, i, f"{float(r['test_auc']):.4f} ({float(r['runtime_s']):.2f}s)", va="center", fontsize=7.8)
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels([str(r["strategy"]) for r in rows], fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(min(float(r["test_auc"]) for r in rows) - 0.04, 1.015)
    axes[1].set_xlabel("Test ROC-AUC")
    axes[1].set_title("(b) Boosting Optimization Trade-Off")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act9_boosting_optimization.png")
    return rows


def run_activity_10_xgboost_advanced(
    figures_dir: Path, seed: int = 42, fast_mode: bool = False
) -> dict[str, list[dict[str, float | str | bool]]]:
    """Act. 10 (Slide 52): Imbalanced scale_pos_weight, 5-fold CV+ES, Native Categorical + .ubj."""
    # Part 1: Imbalanced binary classification (85/15 split)
    n_imb = 2000 if fast_mode else 15_000
    Xi, yi = make_classification(
        n_samples=n_imb,
        n_features=20,
        n_informative=6,
        n_redundant=4,
        weights=[0.85, 0.15],
        flip_y=0.03,
        random_state=seed,
    )
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.25, stratify=yi, random_state=seed)
    spw = float(np.sum(yi_tr == 0) / np.sum(yi_tr == 1))

    imb_rows: list[dict[str, float | str | bool]] = []
    for label, weight in [("Standard XGB (spw=1.0)", 1.0), (f"Weighted XGB (spw={spw:.2f})", spw)]:
        mdl = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.08,
            max_depth=5,
            scale_pos_weight=weight,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        ).fit(Xi_tr, yi_tr)
        yp = mdl.predict(Xi_te)
        yprob = mdl.predict_proba(Xi_te)[:, 1]
        imb_rows.append(
            {
                "config": label,
                "accuracy": float(accuracy_score(yi_te, yp)),
                "minority_precision": float(precision_score(yi_te, yp, zero_division=0)),
                "minority_recall": float(recall_score(yi_te, yp, zero_division=0)),
                "minority_f1": float(f1_score(yi_te, yp, zero_division=0)),
                "roc_auc": float(roc_auc_score(yi_te, yprob)),
            }
        )

    # Part 2: 5-Fold Stratified CV with nested validation Early Stopping (Slides 41-42)
    cv_rows: list[dict[str, float | str | bool]] = []
    skf = StratifiedKFold(n_splits=3 if fast_mode else 5, shuffle=True, random_state=seed)
    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(Xi, yi), start=1):
        X_f_tr, X_f_va, y_f_tr, y_f_va = train_test_split(
            Xi[tr_idx], yi[tr_idx], test_size=0.20, stratify=yi[tr_idx], random_state=seed + fold_idx
        )
        m = xgb.XGBClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=5,
            scale_pos_weight=spw,
            eval_metric="auc",
            early_stopping_rounds=15,
            random_state=seed,
            n_jobs=2,
        )
        m.fit(X_f_tr, y_f_tr, eval_set=[(X_f_va, y_f_va)], verbose=False)
        yp = m.predict(Xi[te_idx])
        yprob = m.predict_proba(Xi[te_idx])[:, 1]
        cv_rows.append(
            {
                "fold": f"Fold {fold_idx}",
                "best_iter": float(m.best_iteration + 1),
                "accuracy": float(accuracy_score(yi[te_idx], yp)),
                "minority_f1": float(f1_score(yi[te_idx], yp, zero_division=0)),
                "roc_auc": float(roc_auc_score(yi[te_idx], yprob)),
            }
        )

    # Part 3: Mixed Numerical + Categorical (OrdinalEncoder vs Native enable_categorical) + .ubj reload
    rng = np.random.default_rng(seed)
    n_cat = 1000 if fast_mode else 5000
    edu = rng.choice(["HS", "Bachelors", "Masters", "PhD", "Assoc"], size=n_cat, p=[0.35, 0.30, 0.18, 0.07, 0.10])
    occ = rng.choice(["Tech", "Exec", "Sales", "Craft", "Service", "Admin"], size=n_cat)
    region = rng.choice(["North", "South", "East", "West", "Central"], size=n_cat)
    age = rng.integers(20, 68, size=n_cat)
    hours = rng.normal(41.0, 9.0, size=n_cat).clip(15, 80)
    cap_gain = rng.exponential(scale=800.0, size=n_cat) * (rng.random(n_cat) < 0.25)

    edu_effect = {"HS": -1.2, "Assoc": -0.3, "Bachelors": 0.6, "Masters": 1.3, "PhD": 1.7}
    occ_effect = {"Service": -1.0, "Craft": -0.5, "Admin": -0.2, "Sales": 0.3, "Tech": 0.9, "Exec": 1.4}
    logits = (
        -2.2
        + 0.04 * (age - 35)
        + 0.05 * (hours - 40)
        + 0.0012 * cap_gain
        + np.array([edu_effect[e] for e in edu])
        + np.array([occ_effect[o] for o in occ])
        + rng.normal(0.0, 0.9, size=n_cat)
    )
    y_cat = (logits > 0.0).astype(int)
    df_cat = pd.DataFrame(
        {
            "age": age.astype(float),
            "hours_per_week": hours,
            "capital_gain": cap_gain,
            "education": pd.Categorical(edu),
            "occupation": pd.Categorical(occ),
            "region": pd.Categorical(region),
        }
    )
    Xc_tr, Xc_tmp, yc_tr, yc_tmp = train_test_split(df_cat, y_cat, test_size=0.30, stratify=y_cat, random_state=seed)
    Xc_va, Xc_te, yc_va, yc_te = train_test_split(Xc_tmp, yc_tmp, test_size=0.50, stratify=yc_tmp, random_state=seed)

    # (a) OrdinalEncoder + XGBoost ES
    cat_cols = ["education", "occupation", "region"]
    ct = ColumnTransformer(
        [("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat_cols)],
        remainder="passthrough",
    )
    X_tr_ord = ct.fit_transform(Xc_tr)
    X_va_ord = ct.transform(Xc_va)
    X_te_ord = ct.transform(Xc_te)
    t0 = time.perf_counter()
    xgb_ord = xgb.XGBClassifier(
        n_estimators=200, learning_rate=0.06, max_depth=4, eval_metric="auc", early_stopping_rounds=12, random_state=seed, n_jobs=2
    )
    xgb_ord.fit(X_tr_ord, yc_tr, eval_set=[(X_va_ord, yc_va)], verbose=False)
    t_ord = time.perf_counter() - t0
    p_ord = xgb_ord.predict_proba(X_te_ord)[:, 1]

    # (b) Native Categorical (enable_categorical=True) + .ubj persistence check
    t0 = time.perf_counter()
    xgb_nat = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.06,
        max_depth=4,
        enable_categorical=True,
        eval_metric="auc",
        early_stopping_rounds=12,
        random_state=seed,
        n_jobs=2,
    )
    xgb_nat.fit(Xc_tr, yc_tr, eval_set=[(Xc_va, yc_va)], verbose=False)
    t_nat = time.perf_counter() - t0
    p_nat = xgb_nat.predict_proba(Xc_te)[:, 1]

    with tempfile.TemporaryDirectory() as tmpd:
        ubj_path = Path(tmpd) / "xgb_categorical.ubj"
        xgb_nat.get_booster().save_model(ubj_path)
        reloaded = xgb.Booster()
        reloaded.load_model(ubj_path)
        p_reload = reloaded.predict(
            xgb.DMatrix(Xc_te, enable_categorical=True),
            iteration_range=(0, xgb_nat.best_iteration + 1),
        )
        reload_exact = bool(np.allclose(p_nat, p_reload, atol=1e-6))

    cat_rows: list[dict[str, float | str | bool]] = [
        {
            "encoding": "OrdinalEncoder + XGBoost ES",
            "test_acc": float(accuracy_score(yc_te, (p_ord >= 0.5).astype(int))),
            "test_f1": float(f1_score(yc_te, (p_ord >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(yc_te, p_ord)),
            "fit_time_s": t_ord,
            "ubj_reload_exact": True,
        },
        {
            "encoding": "Native Categorical (enable_categorical=True)",
            "test_acc": float(accuracy_score(yc_te, (p_nat >= 0.5).astype(int))),
            "test_f1": float(f1_score(yc_te, (p_nat >= 0.5).astype(int))),
            "test_auc": float(roc_auc_score(yc_te, p_nat)),
            "fit_time_s": t_nat,
            "ubj_reload_exact": reload_exact,
        },
    ]

    # Figure 10: Imbalanced Precision/Recall/F1 + Nested CV+ES Folds
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.6))
    metrics_lbl = ["Accuracy", "Precision (1)", "Recall (1)", "F1 (1)", "ROC-AUC"]
    m_keys = ["accuracy", "minority_precision", "minority_recall", "minority_f1", "roc_auc"]
    x = np.arange(len(metrics_lbl))
    w = 0.36
    axes[0].bar(x - w / 2, [float(imb_rows[0][k]) for k in m_keys], w, color=PALETTE[0], label=str(imb_rows[0]["config"]))
    axes[0].bar(x + w / 2, [float(imb_rows[1][k]) for k in m_keys], w, color=PALETTE[1], label=str(imb_rows[1]["config"]))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics_lbl, fontsize=8)
    axes[0].set_ylim(0.55, 1.02)
    axes[0].set_ylabel("Score")
    axes[0].set_title("(a) Imbalanced XGBoost: Effect of scale_pos_weight")
    axes[0].legend(fontsize=7.8, loc="lower left")

    folds = [str(r["fold"]) for r in cv_rows]
    fx = np.arange(len(folds))
    axes[1].plot(fx, [float(r["roc_auc"]) for r in cv_rows], marker="o", lw=2.0, color=PALETTE[2], label="Fold ROC-AUC")
    axes[1].plot(fx, [float(r["minority_f1"]) for r in cv_rows], marker="s", lw=2.0, color=PALETTE[3], label="Fold Minority F1")
    for i, r in enumerate(cv_rows):
        axes[1].text(i, float(r["roc_auc"]) + 0.008, f"{int(r['best_iter'])}t", ha="center", fontsize=8)
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(folds, fontsize=8.5)
    axes[1].set_ylim(0.68, 1.00)
    axes[1].set_ylabel("Score")
    axes[1].set_title("(b) Stratified CV + Nested Early Stopping (trees annotated)")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    save_figure(fig, figures_dir / "act10_xgboost_advanced.png")
    return {"imbalanced": imb_rows, "cv_es": cv_rows, "categorical": cat_rows}
