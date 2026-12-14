"""Model Optimization module for top Table 1 models in 02c Customer Classification.

Applies the course Model Optimization toolkit (Topics 02 & 03) selectively to the top-4
performers from Table 1 (CatBoost, XGBoost, LightGBM, Balanced Bagging HGB) plus an OOF
Stacking meta-ensemble:
  1. Stratified k-fold Cross-Validation (k=5) with per-fold Early Stopping (OOF predictions).
  2. Randomized Hyperparameter Optimization (depth, leaves, L2 regularization, subsampling,
     and Solly-style undersampling ratio for Balanced Bagging).
  3. Out-of-Fold constrained profit threshold optimization (omission <= 8%) on all 36,132
     development policies (zero test leakage).
  4. Consensus Feature Importance ranking across tuned boosting models.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from shared.core.plotting import PALETTE, configure_plot_style, save_figure
from src.pipeline import InsuranceSplit, optimize_omission_threshold


@dataclass(frozen=True)
class OptimizedModelRow:
    """Immutable benchmark record for k-fold CV + Early Stopping optimized models."""

    model_name: str
    strategy: str
    oof_auc: float
    cv_auc_std: float
    test_auc: float
    test_pr_auc: float
    test_acc: float
    test_bal_acc: float
    loss_recall: float
    loss_f1: float
    excluded_pct: float
    est_profit_eur: float
    profit_pct_max: float
    avg_best_iter: float
    total_fit_time_s: float
    threshold_used: float
    best_params: str

    def to_row(self) -> dict[str, float | str]:
        return asdict(self)


def _eval_optimized(
    model_name: str,
    strategy: str,
    oof_proba: np.ndarray,
    fold_aucs: list[float],
    test_proba: np.ndarray,
    y_dev: np.ndarray,
    y_test: np.ndarray,
    kpi_test: np.ndarray,
    avg_best_iter: float,
    total_fit_time_s: float,
    threshold: float,
    best_params: str,
) -> OptimizedModelRow:
    y_pred = (test_proba >= threshold).astype(int)
    max_profit = float(kpi_test[kpi_test > 0].sum())
    est_profit = float(kpi_test[y_pred == 0].sum())
    return OptimizedModelRow(
        model_name=model_name,
        strategy=strategy,
        oof_auc=float(roc_auc_score(y_dev, oof_proba)),
        cv_auc_std=float(np.std(fold_aucs)),
        test_auc=float(roc_auc_score(y_test, test_proba)),
        test_pr_auc=float(average_precision_score(y_test, test_proba)),
        test_acc=float(accuracy_score(y_test, y_pred)),
        test_bal_acc=float(balanced_accuracy_score(y_test, y_pred)),
        loss_recall=float(recall_score(y_test, y_pred, zero_division=0)),
        loss_f1=float(f1_score(y_test, y_pred, zero_division=0)),
        excluded_pct=float(np.mean(y_pred == 1) * 100.0),
        est_profit_eur=est_profit,
        profit_pct_max=float(100.0 * est_profit / max_profit) if max_profit > 0 else 0.0,
        avg_best_iter=float(avg_best_iter),
        total_fit_time_s=float(total_fit_time_s),
        threshold_used=float(threshold),
        best_params=best_params,
    )


def _sample_candidates(space: list[dict[str, object]], n_iter: int, rng: np.random.Generator) -> list[dict[str, object]]:
    if n_iter >= len(space):
        return list(space)
    idx = rng.choice(len(space), size=n_iter, replace=False)
    return [space[int(i)] for i in idx]


def run_top_models_optimization(
    split: InsuranceSplit,
    selected_features: list[str],
    figures_dir: Path,
    *,
    baseline_rows: list[object] | None = None,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[list[OptimizedModelRow], list[dict[str, float | str]]]:
    """Optimize only the top-4 Table 1 models via Randomized Search + k-Fold CV + Early Stopping + OOF Stacking."""
    # Combine train + val into a single leak-free development pool (36,132 policies); X_test stays strictly untouched
    X_dev = pd.concat([split.X_train[selected_features], split.X_val[selected_features]], ignore_index=True)
    y_dev = np.concatenate([split.y_train, split.y_val])
    kpi_dev = np.concatenate([split.kpi_train, split.kpi_val])
    X_te = split.X_test[selected_features].reset_index(drop=True)
    y_te = split.y_test
    kpi_te = split.kpi_test

    n_splits = 3 if fast_mode else 5
    tune_splits = 2 if fast_mode else 3
    n_candidates = 2 if fast_mode else 6
    max_rounds = 120 if fast_mode else 900
    es_rounds = 20 if fast_mode else 45

    rng = np.random.default_rng(seed)
    skf_tune = StratifiedKFold(n_splits=tune_splits, shuffle=True, random_state=seed)
    skf_full = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    opt_rows: list[OptimizedModelRow] = []
    oof_store: dict[str, np.ndarray] = {}
    test_store: dict[str, np.ndarray] = {}
    imp_accum: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. XGBoost: RandomizedSearch + 5-Fold Stratified CV + Early Stopping
    # ------------------------------------------------------------------
    xgb_space = [
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 10, "reg_lambda": 5.0, "subsample": 0.8, "colsample_bytree": 0.75},
        {"max_depth": 5, "learning_rate": 0.025, "min_child_weight": 15, "reg_lambda": 8.0, "subsample": 0.8, "colsample_bytree": 0.7},
        {"max_depth": 6, "learning_rate": 0.025, "min_child_weight": 20, "reg_lambda": 10.0, "subsample": 0.75, "colsample_bytree": 0.7},
        {"max_depth": 4, "learning_rate": 0.02, "min_child_weight": 25, "reg_lambda": 12.0, "subsample": 0.85, "colsample_bytree": 0.8},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 8, "reg_lambda": 3.0, "subsample": 0.85, "colsample_bytree": 0.8},
        {"max_depth": 3, "learning_rate": 0.04, "min_child_weight": 15, "reg_lambda": 6.0, "subsample": 0.8, "colsample_bytree": 0.8},
    ]
    t0 = time.perf_counter()
    best_xgb_cfg, best_xgb_auc = xgb_space[0], -1.0
    for cfg in _sample_candidates(xgb_space, n_candidates, rng):
        scores = []
        for tr_i, va_i in skf_tune.split(X_dev, y_dev):
            m = xgb.XGBClassifier(
                n_estimators=max_rounds,
                eval_metric="auc",
                early_stopping_rounds=es_rounds,
                random_state=seed,
                n_jobs=4,
                **cfg,
            )
            m.fit(X_dev.iloc[tr_i], y_dev[tr_i], eval_set=[(X_dev.iloc[va_i], y_dev[va_i])], verbose=False)
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(X_dev.iloc[va_i])[:, 1]))
        if float(np.mean(scores)) > best_xgb_auc:
            best_xgb_auc = float(np.mean(scores))
            best_xgb_cfg = cfg

    oof_xgb = np.zeros(len(y_dev), dtype=float)
    test_xgb = np.zeros(len(y_te), dtype=float)
    xgb_fold_aucs, xgb_iters = [], []
    xgb_imp = np.zeros(len(selected_features), dtype=float)
    for f_idx, (tr_i, va_i) in enumerate(skf_full.split(X_dev, y_dev)):
        m = xgb.XGBClassifier(
            n_estimators=max_rounds,
            eval_metric="auc",
            early_stopping_rounds=es_rounds,
            random_state=seed + f_idx,
            n_jobs=4,
            **best_xgb_cfg,
        )
        m.fit(X_dev.iloc[tr_i], y_dev[tr_i], eval_set=[(X_dev.iloc[va_i], y_dev[va_i])], verbose=False)
        oof_xgb[va_i] = m.predict_proba(X_dev.iloc[va_i])[:, 1]
        test_xgb += m.predict_proba(X_te)[:, 1] / n_splits
        xgb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_xgb[va_i])))
        xgb_iters.append(float(getattr(m, "best_iteration", max_rounds) + 1))
        xgb_imp += m.feature_importances_ / n_splits
    xgb_time = time.perf_counter() - t0
    xgb_thr, _ = optimize_omission_threshold(oof_xgb, kpi_dev, max_omission_rate=0.08)
    xgb_pstr = f"d={best_xgb_cfg['max_depth']},lr={best_xgb_cfg['learning_rate']},mcw={best_xgb_cfg['min_child_weight']},l2={best_xgb_cfg['reg_lambda']}"
    opt_rows.append(
        _eval_optimized(
            "XGBoost (5-Fold CV + ES, 0.50)", "Tuned CV + ES (Default)", oof_xgb, xgb_fold_aucs, test_xgb,
            y_dev, y_te, kpi_te, float(np.mean(xgb_iters)), xgb_time, 0.50, xgb_pstr,
        )
    )
    opt_rows.append(
        _eval_optimized(
            "XGBoost (5-Fold CV + ES, <=8%)", "Tuned CV + ES + OOF Thr", oof_xgb, xgb_fold_aucs, test_xgb,
            y_dev, y_te, kpi_te, float(np.mean(xgb_iters)), xgb_time, xgb_thr, xgb_pstr,
        )
    )
    oof_store["XGBoost"] = oof_xgb
    test_store["XGBoost"] = test_xgb
    imp_accum["XGBoost"] = xgb_imp / max(1e-12, xgb_imp.sum())

    # ------------------------------------------------------------------
    # 2. LightGBM: RandomizedSearch + 5-Fold Stratified CV + Early Stopping
    # ------------------------------------------------------------------
    lgb_space = [
        {"num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 40, "reg_lambda": 5.0, "subsample": 0.8, "colsample_bytree": 0.75},
        {"num_leaves": 23, "learning_rate": 0.025, "min_child_samples": 60, "reg_lambda": 10.0, "subsample": 0.8, "colsample_bytree": 0.7},
        {"num_leaves": 31, "learning_rate": 0.025, "min_child_samples": 80, "reg_lambda": 12.0, "subsample": 0.8, "colsample_bytree": 0.75},
        {"num_leaves": 15, "learning_rate": 0.02, "min_child_samples": 80, "reg_lambda": 15.0, "subsample": 0.85, "colsample_bytree": 0.8},
        {"num_leaves": 20, "learning_rate": 0.03, "min_child_samples": 50, "reg_lambda": 6.0, "subsample": 0.85, "colsample_bytree": 0.8},
        {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 30, "reg_lambda": 3.0, "subsample": 0.8, "colsample_bytree": 0.8},
    ]
    t0 = time.perf_counter()
    best_lgb_cfg, best_lgb_auc = lgb_space[0], -1.0
    for cfg in _sample_candidates(lgb_space, n_candidates, rng):
        scores = []
        for tr_i, va_i in skf_tune.split(X_dev, y_dev):
            m = lgb.LGBMClassifier(n_estimators=max_rounds, random_state=seed, n_jobs=4, verbose=-1, **cfg)
            m.fit(
                X_dev.iloc[tr_i],
                y_dev[tr_i],
                eval_set=[(X_dev.iloc[va_i], y_dev[va_i])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(X_dev.iloc[va_i])[:, 1]))
        if float(np.mean(scores)) > best_lgb_auc:
            best_lgb_auc = float(np.mean(scores))
            best_lgb_cfg = cfg

    oof_lgb = np.zeros(len(y_dev), dtype=float)
    test_lgb = np.zeros(len(y_te), dtype=float)
    lgb_fold_aucs, lgb_iters = [], []
    lgb_imp = np.zeros(len(selected_features), dtype=float)
    for f_idx, (tr_i, va_i) in enumerate(skf_full.split(X_dev, y_dev)):
        m = lgb.LGBMClassifier(n_estimators=max_rounds, random_state=seed + f_idx, n_jobs=4, verbose=-1, **best_lgb_cfg)
        m.fit(
            X_dev.iloc[tr_i],
            y_dev[tr_i],
            eval_set=[(X_dev.iloc[va_i], y_dev[va_i])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        oof_lgb[va_i] = m.predict_proba(X_dev.iloc[va_i])[:, 1]
        test_lgb += m.predict_proba(X_te)[:, 1] / n_splits
        lgb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_lgb[va_i])))
        lgb_iters.append(float(getattr(m, "best_iteration_", max_rounds)))
        fi = m.feature_importances_.astype(float)
        lgb_imp += (fi / max(1e-12, fi.sum())) / n_splits
    lgb_time = time.perf_counter() - t0
    lgb_thr, _ = optimize_omission_threshold(oof_lgb, kpi_dev, max_omission_rate=0.08)
    lgb_pstr = f"leaves={best_lgb_cfg['num_leaves']},lr={best_lgb_cfg['learning_rate']},mcs={best_lgb_cfg['min_child_samples']},l2={best_lgb_cfg['reg_lambda']}"
    opt_rows.append(
        _eval_optimized(
            "LightGBM (5-Fold CV + ES, 0.50)", "Tuned CV + ES (Default)", oof_lgb, lgb_fold_aucs, test_lgb,
            y_dev, y_te, kpi_te, float(np.mean(lgb_iters)), lgb_time, 0.50, lgb_pstr,
        )
    )
    opt_rows.append(
        _eval_optimized(
            "LightGBM (5-Fold CV + ES, <=8%)", "Tuned CV + ES + OOF Thr", oof_lgb, lgb_fold_aucs, test_lgb,
            y_dev, y_te, kpi_te, float(np.mean(lgb_iters)), lgb_time, lgb_thr, lgb_pstr,
        )
    )
    oof_store["LightGBM"] = oof_lgb
    test_store["LightGBM"] = test_lgb
    imp_accum["LightGBM"] = lgb_imp / max(1e-12, lgb_imp.sum())

    # ------------------------------------------------------------------
    # 3. CatBoost: RandomizedSearch + 5-Fold Stratified CV + Early Stopping
    # ------------------------------------------------------------------
    cat_space = [
        {"depth": 5, "learning_rate": 0.035, "l2_leaf_reg": 6.0},
        {"depth": 6, "learning_rate": 0.035, "l2_leaf_reg": 8.0},
        {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 12.0},
        {"depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 10.0},
        {"depth": 4, "learning_rate": 0.045, "l2_leaf_reg": 5.0},
        {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 15.0},
    ]
    t0 = time.perf_counter()
    best_cat_cfg, best_cat_auc = cat_space[0], -1.0
    for cfg in _sample_candidates(cat_space, n_candidates, rng):
        scores = []
        for tr_i, va_i in skf_tune.split(X_dev, y_dev):
            m = CatBoostClassifier(
                iterations=max_rounds,
                eval_metric="AUC",
                early_stopping_rounds=es_rounds,
                random_seed=seed,
                thread_count=4,
                allow_writing_files=False,
                verbose=False,
                **cfg,
            )
            m.fit(X_dev.iloc[tr_i], y_dev[tr_i], eval_set=(X_dev.iloc[va_i], y_dev[va_i]), verbose=False)
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(X_dev.iloc[va_i])[:, 1]))
        if float(np.mean(scores)) > best_cat_auc:
            best_cat_auc = float(np.mean(scores))
            best_cat_cfg = cfg

    oof_cat = np.zeros(len(y_dev), dtype=float)
    test_cat = np.zeros(len(y_te), dtype=float)
    cat_fold_aucs, cat_iters = [], []
    cat_imp = np.zeros(len(selected_features), dtype=float)
    for f_idx, (tr_i, va_i) in enumerate(skf_full.split(X_dev, y_dev)):
        m = CatBoostClassifier(
            iterations=max_rounds,
            eval_metric="AUC",
            early_stopping_rounds=es_rounds,
            random_seed=seed + f_idx,
            thread_count=4,
            allow_writing_files=False,
            verbose=False,
            **best_cat_cfg,
        )
        m.fit(X_dev.iloc[tr_i], y_dev[tr_i], eval_set=(X_dev.iloc[va_i], y_dev[va_i]), verbose=False)
        oof_cat[va_i] = m.predict_proba(X_dev.iloc[va_i])[:, 1]
        test_cat += m.predict_proba(X_te)[:, 1] / n_splits
        cat_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_cat[va_i])))
        cat_iters.append(float(m.get_best_iteration() + 1))
        fi = np.asarray(m.get_feature_importance(), dtype=float)
        cat_imp += (fi / max(1e-12, fi.sum())) / n_splits
    cat_time = time.perf_counter() - t0
    cat_thr, _ = optimize_omission_threshold(oof_cat, kpi_dev, max_omission_rate=0.08)
    cat_pstr = f"d={best_cat_cfg['depth']},lr={best_cat_cfg['learning_rate']},l2={best_cat_cfg['l2_leaf_reg']}"
    opt_rows.append(
        _eval_optimized(
            "CatBoost (5-Fold CV + ES, 0.50)", "Tuned CV + ES (Default)", oof_cat, cat_fold_aucs, test_cat,
            y_dev, y_te, kpi_te, float(np.mean(cat_iters)), cat_time, 0.50, cat_pstr,
        )
    )
    opt_rows.append(
        _eval_optimized(
            "CatBoost (5-Fold CV + ES, <=8%)", "Tuned CV + ES + OOF Thr", oof_cat, cat_fold_aucs, test_cat,
            y_dev, y_te, kpi_te, float(np.mean(cat_iters)), cat_time, cat_thr, cat_pstr,
        )
    )
    oof_store["CatBoost"] = oof_cat
    test_store["CatBoost"] = test_cat
    imp_accum["CatBoost"] = cat_imp / max(1e-12, cat_imp.sum())

    # ------------------------------------------------------------------
    # 4. Balanced Bagging HGB: Sampling-Ratio Tuning + 5-Fold CV + Internal ES
    # ------------------------------------------------------------------
    # Use "auto" (1.0) on tiny synthetic datasets so bootstrap draws never violate ratio bounds
    safe_ratios = (1.0, 1.0, 1.0, 1.0) if len(y_dev) < 1000 else (0.5, 0.7, 1.0, 0.6)
    bb_space = [
        {"sampling_strategy": safe_ratios[0], "learning_rate": 0.04, "max_leaf_nodes": 23, "l2_regularization": 2.0},
        {"sampling_strategy": safe_ratios[1], "learning_rate": 0.04, "max_leaf_nodes": 23, "l2_regularization": 3.0},
        {"sampling_strategy": safe_ratios[2], "learning_rate": 0.04, "max_leaf_nodes": 31, "l2_regularization": 2.0},
        {"sampling_strategy": safe_ratios[3], "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 4.0},
    ]
    n_bb_est = 6 if fast_mode else 15
    t0 = time.perf_counter()
    best_bb_cfg, best_bb_auc = bb_space[0], -1.0
    for cfg in _sample_candidates(bb_space, min(n_candidates, len(bb_space)), rng):
        scores = []
        for tr_i, va_i in skf_tune.split(X_dev, y_dev):
            base_hgb = HistGradientBoostingClassifier(
                max_iter=120 if fast_mode else 250,
                learning_rate=float(cfg["learning_rate"]),
                max_leaf_nodes=int(cfg["max_leaf_nodes"]),
                l2_regularization=float(cfg["l2_regularization"]),
                early_stopping=True,
                n_iter_no_change=15,
                random_state=seed,
            )
            bb = BalancedBaggingClassifier(
                estimator=base_hgb,
                n_estimators=max(4, n_bb_est // 2),
                sampling_strategy=float(cfg["sampling_strategy"]),
                random_state=seed,
                n_jobs=4,
            )
            bb.fit(X_dev.iloc[tr_i], y_dev[tr_i])
            scores.append(roc_auc_score(y_dev[va_i], bb.predict_proba(X_dev.iloc[va_i])[:, 1]))
        if float(np.mean(scores)) > best_bb_auc:
            best_bb_auc = float(np.mean(scores))
            best_bb_cfg = cfg

    oof_bb = np.zeros(len(y_dev), dtype=float)
    test_bb = np.zeros(len(y_te), dtype=float)
    bb_fold_aucs = []
    for f_idx, (tr_i, va_i) in enumerate(skf_full.split(X_dev, y_dev)):
        base_hgb = HistGradientBoostingClassifier(
            max_iter=120 if fast_mode else 250,
            learning_rate=float(best_bb_cfg["learning_rate"]),
            max_leaf_nodes=int(best_bb_cfg["max_leaf_nodes"]),
            l2_regularization=float(best_bb_cfg["l2_regularization"]),
            early_stopping=True,
            n_iter_no_change=15,
            random_state=seed + f_idx,
        )
        bb = BalancedBaggingClassifier(
            estimator=base_hgb,
            n_estimators=n_bb_est,
            sampling_strategy=float(best_bb_cfg["sampling_strategy"]),
            random_state=seed + f_idx,
            n_jobs=4,
        )
        bb.fit(X_dev.iloc[tr_i], y_dev[tr_i])
        oof_bb[va_i] = bb.predict_proba(X_dev.iloc[va_i])[:, 1]
        test_bb += bb.predict_proba(X_te)[:, 1] / n_splits
        bb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_bb[va_i])))
    bb_time = time.perf_counter() - t0
    bb_thr, _ = optimize_omission_threshold(oof_bb, kpi_dev, max_omission_rate=0.08)
    bb_pstr = f"ratio={best_bb_cfg['sampling_strategy']},leaves={best_bb_cfg['max_leaf_nodes']},l2={best_bb_cfg['l2_regularization']}"
    opt_rows.append(
        _eval_optimized(
            "BalBag HGB (5-Fold CV + ES, <=8%)", "Tuned CV + ES + OOF Thr", oof_bb, bb_fold_aucs, test_bb,
            y_dev, y_te, kpi_te, float(n_bb_est), bb_time, bb_thr, bb_pstr,
        )
    )
    oof_store["BalBag HGB"] = oof_bb
    test_store["BalBag HGB"] = test_bb

    # ------------------------------------------------------------------
    # 5. Calibrated OOF Stacking Meta-Ensemble (Top-4 Tuned CV Models)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    stack_cols = ["CatBoost", "XGBoost", "LightGBM", "BalBag HGB"]
    Z_oof = np.column_stack([oof_store[k] for k in stack_cols])
    Z_te = np.column_stack([test_store[k] for k in stack_cols])

    # Nested OOF evaluation of the LogisticRegression meta-learner for zero meta-overfitting
    meta_oof = np.zeros(len(y_dev), dtype=float)
    meta_fold_aucs = []
    for tr_i, va_i in skf_full.split(Z_oof, y_dev):
        meta_f = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(Z_oof[tr_i], y_dev[tr_i])
        meta_oof[va_i] = meta_f.predict_proba(Z_oof[va_i])[:, 1]
        meta_fold_aucs.append(float(roc_auc_score(y_dev[va_i], meta_oof[va_i])))
    meta_final = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(Z_oof, y_dev)
    meta_te = meta_final.predict_proba(Z_te)[:, 1]
    meta_thr, _ = optimize_omission_threshold(meta_oof, kpi_dev, max_omission_rate=0.08)
    meta_time = time.perf_counter() - t0
    w_norm = meta_final.coef_[0] / max(1e-12, np.sum(np.abs(meta_final.coef_[0])))
    meta_pstr = ",".join(f"{k[:3]}={w:.2f}" for k, w in zip(stack_cols, w_norm, strict=True))
    opt_rows.append(
        _eval_optimized(
            "Top-4 OOF Stacking (<=8% omis.)", "OOF Stacking + OOF Thr", meta_oof, meta_fold_aucs, meta_te,
            y_dev, y_te, kpi_te, float(n_splits), meta_time, meta_thr, meta_pstr,
        )
    )

    # Consensus feature importance table across the 3 tuned boosting CV ensembles
    fi_rows: list[dict[str, float | str]] = []
    for idx, feat in enumerate(selected_features):
        c_v = float(imp_accum["CatBoost"][idx])
        x_v = float(imp_accum["XGBoost"][idx])
        l_v = float(imp_accum["LightGBM"][idx])
        fi_rows.append(
            {
                "feature": feat,
                "catboost_imp": c_v,
                "xgboost_imp": x_v,
                "lightgbm_imp": l_v,
                "mean_imp": (c_v + x_v + l_v) / 3.0,
            }
        )
    fi_rows.sort(key=lambda r: float(r["mean_imp"]), reverse=True)

    # ------------------------------------------------------------------
    # Figure 3: Before vs After Model Optimization + Top-10 Consensus Feature Importance
    # ------------------------------------------------------------------
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1))

    # Panel (a): Before (Table 1 single-split) vs After (5-Fold CV + ES + RandomizedSearch + OOF Thr)
    base_map: dict[str, tuple[float, float]] = {}
    if baseline_rows:
        for r in baseline_rows:
            base_map[str(r.model_name)] = (float(r.test_auc), float(r.est_profit_eur) / 1e6)

    comp_labels = ["XGBoost", "LightGBM", "CatBoost", "BalBag HGB", "Top-4 Stack"]
    base_keys = [
        "XGBoost (Early Stop)",
        "LightGBM (Early Stop)",
        "CatBoost ES (<=8% omis.)",
        "Balanced Bagging HGB (<=8%)",
        None,
    ]
    opt_keys = [
        "XGBoost (5-Fold CV + ES, <=8%)",
        "LightGBM (5-Fold CV + ES, <=8%)",
        "CatBoost (5-Fold CV + ES, <=8%)",
        "BalBag HGB (5-Fold CV + ES, <=8%)",
        "Top-4 OOF Stacking (<=8% omis.)",
    ]
    opt_map = {r.model_name: (r.test_auc, r.est_profit_eur / 1e6) for r in opt_rows}

    x = np.arange(len(comp_labels))
    w = 0.36
    base_profs = [base_map[k][1] if (k and k in base_map) else np.nan for k in base_keys]
    opt_profs = [opt_map[k][1] for k in opt_keys]

    b1 = axes[0].bar(x[:-1] - w / 2, base_profs[:-1], width=w, color=PALETTE[7], alpha=0.82, label="Table 1 (Single Split)")
    b2 = axes[0].bar(x + np.array([w / 2, w / 2, w / 2, w / 2, 0.0]), opt_profs, width=w, color=PALETTE[0], alpha=0.92, label="5-Fold CV + ES + OOF <=8%")
    for bar, val in zip(b1, base_profs[:-1], strict=True):
        if np.isfinite(val):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}M", ha="center", va="bottom", fontsize=7.2)
    for bar, val in zip(b2, opt_profs, strict=True):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}M", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE[0])
    axes[0].axhline(1.232663, color=PALETTE[3], ls="-.", lw=1.4, label="Soriano 2024 (€1.23M)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_labels, fontsize=8.2)
    axes[0].set_ylim(0.85, max(opt_profs) * 1.16)
    axes[0].set_ylabel("Realized Test Profit (€ Millions)")
    axes[0].set_title("(a) Model Optimization Lift on Top-4 Table 1 Models")
    axes[0].legend(fontsize=7.3, loc="lower right")

    # Panel (b): Top-10 Consensus Feature Importance across Tuned 5-Fold Boosting Models
    top_fi = fi_rows[:10]
    y_fi = np.arange(len(top_fi))
    axes[1].barh(y_fi, [float(r["mean_imp"]) * 100.0 for r in top_fi], color=PALETTE[2], alpha=0.88)
    for i, r in enumerate(top_fi):
        axes[1].text(float(r["mean_imp"]) * 100.0 + 0.3, i, f"{float(r['mean_imp'])*100:.1f}%", va="center", fontsize=7.5)
    axes[1].set_yticks(y_fi)
    axes[1].set_yticklabels([str(r["feature"]) for r in top_fi], fontsize=7.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, float(top_fi[0]["mean_imp"]) * 100.0 * 1.25)
    axes[1].set_xlabel("Mean Normalized Importance (%) — 5-Fold CV Consensus")
    axes[1].set_title("(b) Top-10 Risk Predictors (XGB + LGBM + CatBoost)")

    fig.tight_layout()
    save_figure(fig, figures_dir / "fig3_model_optimization.png")
    return opt_rows, fi_rows
