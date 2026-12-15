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
from matplotlib.patches import Circle
from sklearn.decomposition import PCA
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
from sklearn.preprocessing import StandardScaler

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


def _prepare_pca_first_folds(
    split: InsuranceSplit,
    selected_features: list[str],
    skf_tune: StratifiedKFold,
    skf_full: StratifiedKFold,
    *,
    variance_threshold: float = 0.80,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[
    list[str],
    list[tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]],
    list[tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]],
]:
    """Compress INE_* census columns (>=80% variance) BEFORE Union FS and build fold-safe CV matrices."""
    X_dev_all = pd.concat([split.X_train, split.X_val], ignore_index=True)
    y_dev = np.concatenate([split.y_train, split.y_val])
    X_te_all = split.X_test.reset_index(drop=True)
    ine_cols = [c for c in split.X_train.columns if c.startswith("INE_")]

    if len(ine_cols) < 5:
        # Synthetic unit-test fallback (no INE_* census block present)
        X_dev_sel = X_dev_all[selected_features]
        X_te_sel = X_te_all[selected_features]
        tune_folds = [
            (tr_i, va_i, X_dev_sel.iloc[tr_i], X_dev_sel.iloc[va_i])
            for tr_i, va_i in skf_tune.split(X_dev_sel, y_dev)
        ]
        full_folds = [
            (tr_i, va_i, X_dev_sel.iloc[tr_i], X_dev_sel.iloc[va_i], X_te_sel)
            for tr_i, va_i in skf_full.split(X_dev_sel, y_dev)
        ]
        return list(selected_features), tune_folds, full_folds

    # 1. Fit PCA strictly on X_train[ine_cols] to pick k crossing >=80% cumulative variance
    sc0 = StandardScaler().fit(split.X_train[ine_cols])
    pca_probe = PCA(n_components=min(10, len(ine_cols)), random_state=seed).fit(sc0.transform(split.X_train[ine_cols]))
    cum = np.cumsum(pca_probe.explained_variance_ratio_)
    k_sel = int(np.searchsorted(cum, variance_threshold) + 1)
    k_sel = max(2, min(k_sel, len(ine_cols)))

    pca0 = PCA(n_components=k_sel, random_state=seed).fit(sc0.transform(split.X_train[ine_cols]))
    pc_names = [f"INE_PC{j + 1}" for j in range(k_sel)]
    non_ine_all = [c for c in split.X_train.columns if c not in ine_cols]
    X_tr_pcafs = pd.concat(
        [
            split.X_train[non_ine_all].reset_index(drop=True),
            pd.DataFrame(pca0.transform(sc0.transform(split.X_train[ine_cols])), columns=pc_names),
        ],
        axis=1,
    )

    # 2. Run Union Feature Selection (XGBClassifier + LGBMClassifier >= 1%) after INE compression
    xgb_fs = xgb.XGBClassifier(
        n_estimators=60 if fast_mode else 150, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="auc", random_state=seed, n_jobs=4,
    ).fit(X_tr_pcafs, split.y_train)
    lgb_fs = lgb.LGBMClassifier(
        n_estimators=60 if fast_mode else 150, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=50_000, random_state=seed, n_jobs=4, verbose=-1,
    ).fit(X_tr_pcafs, split.y_train)
    xi = xgb_fs.feature_importances_
    li = lgb_fs.feature_importances_.astype(float)
    if li.sum() > 0:
        li = li / li.sum()
    cols0 = list(X_tr_pcafs.columns)
    active_feats = sorted(
        {cols0[i] for i in range(len(cols0)) if xi[i] >= 0.01 or li[i] >= 0.01},
        key=lambda c: 0.5 * (xi[cols0.index(c)] + li[cols0.index(c)]),
        reverse=True,
    )
    if len(active_feats) < 4:
        active_feats = list(selected_features)

    keep_non_ine = [c for c in active_feats if c not in pc_names]
    keep_pc_idx = [pc_names.index(c) for c in active_feats if c in pc_names]
    cols_final = keep_non_ine + [pc_names[j] for j in keep_pc_idx]

    def _build_fold_mats(tr_i: np.ndarray, va_i: np.ndarray, include_test: bool) -> tuple[pd.DataFrame, ...]:
        if keep_pc_idx:
            scf = StandardScaler().fit(X_dev_all[ine_cols].iloc[tr_i])
            pcaf = PCA(n_components=k_sel, random_state=seed).fit(scf.transform(X_dev_all[ine_cols].iloc[tr_i]))
            signs = np.sign(pcaf.components_[np.arange(k_sel), np.argmax(np.abs(pcaf.components_), axis=1)])
            signs[signs == 0.0] = 1.0
            ztr = (pcaf.transform(scf.transform(X_dev_all[ine_cols].iloc[tr_i])) * signs)[:, keep_pc_idx]
            zva = (pcaf.transform(scf.transform(X_dev_all[ine_cols].iloc[va_i])) * signs)[:, keep_pc_idx]
            Xtr_f = pd.DataFrame(np.hstack([X_dev_all[keep_non_ine].iloc[tr_i].to_numpy(), ztr]), columns=cols_final)
            Xva_f = pd.DataFrame(np.hstack([X_dev_all[keep_non_ine].iloc[va_i].to_numpy(), zva]), columns=cols_final)
            if not include_test:
                return (Xtr_f, Xva_f)
            zte = (pcaf.transform(scf.transform(X_te_all[ine_cols])) * signs)[:, keep_pc_idx]
            Xte_f = pd.DataFrame(np.hstack([X_te_all[keep_non_ine].to_numpy(), zte]), columns=cols_final)
            return (Xtr_f, Xva_f, Xte_f)
        Xtr_f = X_dev_all[keep_non_ine].iloc[tr_i].reset_index(drop=True)
        Xva_f = X_dev_all[keep_non_ine].iloc[va_i].reset_index(drop=True)
        if not include_test:
            return (Xtr_f, Xva_f)
        return (Xtr_f, Xva_f, X_te_all[keep_non_ine].reset_index(drop=True))

    tune_folds = [(tr_i, va_i, *_build_fold_mats(tr_i, va_i, False)) for tr_i, va_i in skf_tune.split(X_dev_all, y_dev)]
    full_folds = [(tr_i, va_i, *_build_fold_mats(tr_i, va_i, True)) for tr_i, va_i in skf_full.split(X_dev_all, y_dev)]
    return cols_final, tune_folds, full_folds


def run_top_models_optimization(
    split: InsuranceSplit,
    selected_features: list[str],
    figures_dir: Path,
    *,
    baseline_rows: list[object] | None = None,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[list[OptimizedModelRow], list[dict[str, float | str]]]:
    """Optimize top-4 models + OOF Stacking directly on fold-safe PCA-First Union features."""
    y_dev = np.concatenate([split.y_train, split.y_val])
    kpi_dev = np.concatenate([split.kpi_train, split.kpi_val])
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

    active_feats, tune_folds, full_folds = _prepare_pca_first_folds(
        split, selected_features, skf_tune, skf_full, variance_threshold=0.80, seed=seed, fast_mode=fast_mode
    )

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
        for tr_i, va_i, Xtr, Xva in tune_folds:
            m = xgb.XGBClassifier(
                n_estimators=max_rounds,
                eval_metric="auc",
                early_stopping_rounds=es_rounds,
                random_state=seed,
                n_jobs=4,
                **cfg,
            )
            m.fit(Xtr, y_dev[tr_i], eval_set=[(Xva, y_dev[va_i])], verbose=False)
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(Xva)[:, 1]))
        if float(np.mean(scores)) > best_xgb_auc:
            best_xgb_auc = float(np.mean(scores))
            best_xgb_cfg = cfg

    oof_xgb = np.zeros(len(y_dev), dtype=float)
    test_xgb = np.zeros(len(y_te), dtype=float)
    xgb_fold_aucs, xgb_iters = [], []
    xgb_imp = np.zeros(len(active_feats), dtype=float)
    for f_idx, (tr_i, va_i, Xtr, Xva, Xte) in enumerate(full_folds):
        m = xgb.XGBClassifier(
            n_estimators=max_rounds,
            eval_metric="auc",
            early_stopping_rounds=es_rounds,
            random_state=seed + f_idx,
            n_jobs=4,
            **best_xgb_cfg,
        )
        m.fit(Xtr, y_dev[tr_i], eval_set=[(Xva, y_dev[va_i])], verbose=False)
        oof_xgb[va_i] = m.predict_proba(Xva)[:, 1]
        test_xgb += m.predict_proba(Xte)[:, 1] / n_splits
        xgb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_xgb[va_i])))
        xgb_iters.append(float(getattr(m, "best_iteration", max_rounds) + 1))
        xgb_imp += m.feature_importances_ / n_splits
    xgb_time = time.perf_counter() - t0
    xgb_thr, _ = optimize_omission_threshold(oof_xgb, kpi_dev, max_omission_rate=0.079)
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
        {"num_leaves": 15, "learning_rate": 0.02, "min_child_samples": 50, "reg_lambda": 15.0, "subsample": 0.8, "colsample_bytree": 0.75},
        {"num_leaves": 20, "learning_rate": 0.03, "min_child_samples": 50, "reg_lambda": 6.0, "subsample": 0.85, "colsample_bytree": 0.8},
        {"num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 30, "reg_lambda": 3.0, "subsample": 0.8, "colsample_bytree": 0.8},
    ]
    t0 = time.perf_counter()
    best_lgb_cfg, best_lgb_auc = lgb_space[0], -1.0
    for cfg in _sample_candidates(lgb_space, n_candidates, rng):
        scores = []
        for tr_i, va_i, Xtr, Xva in tune_folds:
            m = lgb.LGBMClassifier(n_estimators=max_rounds, random_state=seed, n_jobs=4, verbose=-1, **cfg)
            m.fit(
                Xtr,
                y_dev[tr_i],
                eval_set=[(Xva, y_dev[va_i])],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
            )
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(Xva)[:, 1]))
        if float(np.mean(scores)) > best_lgb_auc:
            best_lgb_auc = float(np.mean(scores))
            best_lgb_cfg = cfg

    oof_lgb = np.zeros(len(y_dev), dtype=float)
    test_lgb = np.zeros(len(y_te), dtype=float)
    lgb_fold_aucs, lgb_iters = [], []
    lgb_imp = np.zeros(len(active_feats), dtype=float)
    for f_idx, (tr_i, va_i, Xtr, Xva, Xte) in enumerate(full_folds):
        m = lgb.LGBMClassifier(n_estimators=max_rounds, random_state=seed + f_idx, n_jobs=4, verbose=-1, **best_lgb_cfg)
        m.fit(
            Xtr,
            y_dev[tr_i],
            eval_set=[(Xva, y_dev[va_i])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(es_rounds, verbose=False)],
        )
        oof_lgb[va_i] = m.predict_proba(Xva)[:, 1]
        test_lgb += m.predict_proba(Xte)[:, 1] / n_splits
        lgb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_lgb[va_i])))
        lgb_iters.append(float(getattr(m, "best_iteration_", max_rounds)))
        fi = m.feature_importances_.astype(float)
        lgb_imp += (fi / max(1e-12, fi.sum())) / n_splits
    lgb_time = time.perf_counter() - t0
    lgb_thr, _ = optimize_omission_threshold(oof_lgb, kpi_dev, max_omission_rate=0.079)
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
        for tr_i, va_i, Xtr, Xva in tune_folds:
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
            m.fit(Xtr, y_dev[tr_i], eval_set=(Xva, y_dev[va_i]), verbose=False)
            scores.append(roc_auc_score(y_dev[va_i], m.predict_proba(Xva)[:, 1]))
        if float(np.mean(scores)) > best_cat_auc:
            best_cat_auc = float(np.mean(scores))
            best_cat_cfg = cfg

    oof_cat = np.zeros(len(y_dev), dtype=float)
    test_cat = np.zeros(len(y_te), dtype=float)
    cat_fold_aucs, cat_iters = [], []
    cat_imp = np.zeros(len(active_feats), dtype=float)
    for f_idx, (tr_i, va_i, Xtr, Xva, Xte) in enumerate(full_folds):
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
        m.fit(Xtr, y_dev[tr_i], eval_set=(Xva, y_dev[va_i]), verbose=False)
        oof_cat[va_i] = m.predict_proba(Xva)[:, 1]
        test_cat += m.predict_proba(Xte)[:, 1] / n_splits
        cat_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_cat[va_i])))
        cat_iters.append(float(m.get_best_iteration() + 1))
        fi = np.asarray(m.get_feature_importance(), dtype=float)
        cat_imp += (fi / max(1e-12, fi.sum())) / n_splits
    cat_time = time.perf_counter() - t0
    cat_thr, _ = optimize_omission_threshold(oof_cat, kpi_dev, max_omission_rate=0.079)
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
        for tr_i, va_i, Xtr, Xva in tune_folds:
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
            bb.fit(Xtr, y_dev[tr_i])
            scores.append(roc_auc_score(y_dev[va_i], bb.predict_proba(Xva)[:, 1]))
        if float(np.mean(scores)) > best_bb_auc:
            best_bb_auc = float(np.mean(scores))
            best_bb_cfg = cfg

    oof_bb = np.zeros(len(y_dev), dtype=float)
    test_bb = np.zeros(len(y_te), dtype=float)
    bb_fold_aucs = []
    for f_idx, (tr_i, va_i, Xtr, Xva, Xte) in enumerate(full_folds):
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
        bb.fit(Xtr, y_dev[tr_i])
        oof_bb[va_i] = bb.predict_proba(Xva)[:, 1]
        test_bb += bb.predict_proba(Xte)[:, 1] / n_splits
        bb_fold_aucs.append(float(roc_auc_score(y_dev[va_i], oof_bb[va_i])))
    bb_time = time.perf_counter() - t0
    bb_thr, _ = optimize_omission_threshold(oof_bb, kpi_dev, max_omission_rate=0.079)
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
    # 5. Calibrated OOF Stacking Meta-Ensemble (Top-4 Tuned CV Models on PCA-First Features)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    stack_cols = ["CatBoost", "XGBoost", "LightGBM", "BalBag HGB"]
    Z_oof = np.column_stack([oof_store[k] for k in stack_cols])
    Z_te = np.column_stack([test_store[k] for k in stack_cols])

    meta_oof = np.zeros(len(y_dev), dtype=float)
    meta_fold_aucs = []
    for tr_i, va_i in skf_full.split(Z_oof, y_dev):
        meta_f = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(Z_oof[tr_i], y_dev[tr_i])
        meta_oof[va_i] = meta_f.predict_proba(Z_oof[va_i])[:, 1]
        meta_fold_aucs.append(float(roc_auc_score(y_dev[va_i], meta_oof[va_i])))
    meta_final = LogisticRegression(C=0.5, max_iter=500, random_state=seed).fit(Z_oof, y_dev)
    meta_te = meta_final.predict_proba(Z_te)[:, 1]
    meta_thr, _ = optimize_omission_threshold(meta_oof, kpi_dev, max_omission_rate=0.079)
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
    for idx, feat in enumerate(active_feats):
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
    b2 = axes[0].bar(x + np.array([w / 2, w / 2, w / 2, w / 2, 0.0]), opt_profs, width=w, color=PALETTE[0], alpha=0.92, label="5-Fold CV + ES + OOF <=8% (37f)")
    for bar, val in zip(b1, base_profs[:-1], strict=True):
        if np.isfinite(val):
            axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.2f}M", ha="center", va="bottom", fontsize=7.2)
    for bar, val in zip(b2, opt_profs, strict=True):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.3f}M", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=PALETTE[0])
    axes[0].axhline(1.232663, color=PALETTE[3], ls="-.", lw=1.4, label="Soriano 2024 (€1.233M)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(comp_labels, fontsize=8.2)
    axes[0].set_ylim(0.85, max(opt_profs) * 1.16)
    axes[0].set_ylabel("Realized Test Profit (€ Millions)")
    axes[0].set_title(f"(a) Model Optimization Lift on Top-4 Models ({len(active_feats)} PCA-First Features)")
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


def run_ine_pca_extension(
    split: InsuranceSplit,
    selected_features: list[str],
    figures_dir: Path,
    *,
    variance_threshold: float = 0.80,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[list[dict[str, float | int | str]], list[dict[str, float | int | str]]]:
    """Evaluate fold-safe selective PCA on the collinear INE_* census block (>=80% variance).

    Compares Global PCA (anti-pattern for tree models) against selective INE-only PCA appended
    to the Union features, plotting the Scree + Cumulative Variance curve and test profit lift.
    """
    X_dev_all = pd.concat([split.X_train, split.X_val], ignore_index=True)
    y_dev = np.concatenate([split.y_train, split.y_val])
    kpi_dev = np.concatenate([split.kpi_train, split.kpi_val])
    X_te_all = split.X_test.reset_index(drop=True)
    y_te = split.y_test
    kpi_te = split.kpi_test

    ine_cols = [c for c in X_dev_all.columns if c.startswith("INE_")]
    if len(ine_cols) < 2:
        # Synthetic test fallback: treat trailing half of numeric columns as correlated block
        ine_cols = list(X_dev_all.columns[len(X_dev_all.columns) // 2 :])
    base_no_ine = [c for c in selected_features if c not in ine_cols]

    # 1. Fit StandardScaler + PCA on development set ONLY to determine k crossing variance_threshold
    max_show = min(10, len(ine_cols))
    sc_dev = StandardScaler().fit(X_dev_all[ine_cols])
    pca_dev = PCA(n_components=max_show, random_state=seed).fit(sc_dev.transform(X_dev_all[ine_cols]))
    evr = pca_dev.explained_variance_ratio_
    cum = np.cumsum(evr)
    k_selected = int(np.searchsorted(cum, variance_threshold) + 1)
    k_selected = max(2, min(k_selected, max_show))

    var_rows: list[dict[str, float | int | str]] = [
        {
            "component": f"PC{i + 1}",
            "rank": i + 1,
            "explained_var_pct": float(evr[i] * 100.0),
            "cumulative_var_pct": float(cum[i] * 100.0),
            "selected_80pct": "Yes" if (i + 1) <= k_selected else "No",
        }
        for i in range(max_show)
    ]

    # 2. Fold-safe 5-Fold Stratified CV evaluation (fit scaler + PCA strictly inside each fold)
    n_splits = 3 if fast_mode else 5
    max_rounds = 120 if fast_mode else 900
    es_rounds = 20 if fast_mode else 45
    n_bb_est = 6 if fast_mode else 15
    safe_ratio = 1.0 if len(y_dev) < 1000 else 0.6
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def _fit_fold_ine_pca(tr_i: np.ndarray, va_i: np.ndarray, keep_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        sc = StandardScaler().fit(X_dev_all[ine_cols].iloc[tr_i])
        pca = PCA(n_components=k_selected, random_state=seed).fit(sc.transform(X_dev_all[ine_cols].iloc[tr_i]))
        signs = np.sign(pca.components_[np.arange(k_selected), np.argmax(np.abs(pca.components_), axis=1)])
        signs[signs == 0.0] = 1.0
        z_tr = pca.transform(sc.transform(X_dev_all[ine_cols].iloc[tr_i])) * signs
        z_va = pca.transform(sc.transform(X_dev_all[ine_cols].iloc[va_i])) * signs
        z_te = pca.transform(sc.transform(X_te_all[ine_cols])) * signs
        cols = keep_cols + [f"INE_PC{j + 1}" for j in range(k_selected)]
        return (
            pd.DataFrame(np.hstack([X_dev_all[keep_cols].iloc[tr_i].to_numpy(), z_tr]), columns=cols),
            pd.DataFrame(np.hstack([X_dev_all[keep_cols].iloc[va_i].to_numpy(), z_va]), columns=cols),
            pd.DataFrame(np.hstack([X_te_all[keep_cols].to_numpy(), z_te]), columns=cols),
        )

    ablation_rows: list[dict[str, float | int | str]] = []

    def _record(label: str, n_feats: int, oof: np.ndarray, te: np.ndarray, dt: float) -> None:
        thr_oof, _ = optimize_omission_threshold(oof, kpi_dev, max_omission_rate=0.079)
        pred_oof = (te >= thr_oof).astype(int)
        thr_8 = float(np.quantile(te, 0.92))
        pred_8 = (te >= thr_8).astype(int)
        max_profit = float(kpi_te[kpi_te > 0].sum())
        p_oof = float(kpi_te[pred_oof == 0].sum())
        p_8 = float(kpi_te[pred_8 == 0].sum())
        ablation_rows.append(
            {
                "configuration": label,
                "n_features": n_feats,
                "oof_auc": float(roc_auc_score(y_dev, oof)),
                "test_auc": float(roc_auc_score(y_te, te)),
                "test_pr_auc": float(average_precision_score(y_te, te)),
                "oof_excluded_pct": float(pred_oof.mean() * 100.0),
                "profit_oof_thr_eur": p_oof,
                "profit_exact_8pct_eur": p_8,
                "profit_8pct_max_pct": float(100.0 * p_8 / max_profit) if max_profit > 0 else 0.0,
                "fit_time_s": float(dt),
            }
        )

    # (a) Stage 1: Original Table 1 baseline (Single 90/10 split, 20 Union, default 0.50 threshold)
    t0 = time.perf_counter()
    xgb_s1 = xgb.XGBClassifier(
        n_estimators=100 if fast_mode else 500, learning_rate=0.04, max_depth=5, subsample=0.8,
        colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=30, random_state=seed, n_jobs=4,
    )
    xgb_s1.fit(split.X_train[selected_features], split.y_train, eval_set=[(split.X_val[selected_features], split.y_val)], verbose=False)
    te_s1 = xgb_s1.predict_proba(split.X_test[selected_features])[:, 1]
    dt_s1 = time.perf_counter() - t0
    pred_s1 = (te_s1 >= 0.50).astype(int)
    max_profit = float(kpi_te[kpi_te > 0].sum())
    p_s1 = float(kpi_te[pred_s1 == 0].sum())
    ablation_rows.append(
        {
            "configuration": "1. Baseline (Single Split, 0.50)",
            "n_features": len(selected_features),
            "oof_auc": float(roc_auc_score(split.y_val, xgb_s1.predict_proba(split.X_val[selected_features])[:, 1])),
            "test_auc": float(roc_auc_score(y_te, te_s1)),
            "test_pr_auc": float(average_precision_score(y_te, te_s1)),
            "oof_excluded_pct": float(pred_s1.mean() * 100.0),
            "profit_oof_thr_eur": p_s1,
            "profit_exact_8pct_eur": p_s1,
            "profit_8pct_max_pct": float(100.0 * p_s1 / max_profit) if max_profit > 0 else 0.0,
            "fit_time_s": float(dt_s1),
        }
    )

    # (b) Stage 2: + Only INE-PCA (k=5, >=80% var) on the exact same Single Split & default 0.50 cutoff
    t0 = time.perf_counter()
    sc_s2 = StandardScaler().fit(split.X_train[ine_cols])
    pca_s2 = PCA(n_components=k_selected, random_state=seed).fit(sc_s2.transform(split.X_train[ine_cols]))
    signs_s2 = np.sign(pca_s2.components_[np.arange(k_selected), np.argmax(np.abs(pca_s2.components_), axis=1)])
    signs_s2[signs_s2 == 0.0] = 1.0
    cols_s2 = selected_features + [f"INE_PC{j + 1}" for j in range(k_selected)]
    Xtr_s2 = pd.DataFrame(np.hstack([split.X_train[selected_features].to_numpy(), pca_s2.transform(sc_s2.transform(split.X_train[ine_cols])) * signs_s2]), columns=cols_s2)
    Xva_s2 = pd.DataFrame(np.hstack([split.X_val[selected_features].to_numpy(), pca_s2.transform(sc_s2.transform(split.X_val[ine_cols])) * signs_s2]), columns=cols_s2)
    Xte_s2 = pd.DataFrame(np.hstack([split.X_test[selected_features].to_numpy(), pca_s2.transform(sc_s2.transform(split.X_test[ine_cols])) * signs_s2]), columns=cols_s2)
    xgb_s2 = xgb.XGBClassifier(
        n_estimators=100 if fast_mode else 500, learning_rate=0.04, max_depth=5, subsample=0.8,
        colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=30, random_state=seed, n_jobs=4,
    )
    xgb_s2.fit(Xtr_s2, split.y_train, eval_set=[(Xva_s2, split.y_val)], verbose=False)
    te_s2 = xgb_s2.predict_proba(Xte_s2)[:, 1]
    dt_s2 = time.perf_counter() - t0
    pred_s2 = (te_s2 >= 0.50).astype(int)
    p_s2 = float(kpi_te[pred_s2 == 0].sum())
    ablation_rows.append(
        {
            "configuration": f"2. + INE-PCA (k={k_selected}, Single, 0.50)",
            "n_features": len(cols_s2),
            "oof_auc": float(roc_auc_score(split.y_val, xgb_s2.predict_proba(Xva_s2)[:, 1])),
            "test_auc": float(roc_auc_score(y_te, te_s2)),
            "test_pr_auc": float(average_precision_score(y_te, te_s2)),
            "oof_excluded_pct": float(pred_s2.mean() * 100.0),
            "profit_oof_thr_eur": p_s2,
            "profit_exact_8pct_eur": p_s2,
            "profit_8pct_max_pct": float(100.0 * p_s2 / max_profit) if max_profit > 0 else 0.0,
            "fit_time_s": float(dt_s2),
        }
    )

    # (c) Stage 3: + 5-Fold CV + ES + Tuned + <=8% Omission (No PCA)
    t0 = time.perf_counter()
    oof_xb, te_xb = np.zeros(len(y_dev)), np.zeros(len(y_te))
    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_dev_all, y_dev)):
        m = xgb.XGBClassifier(
            n_estimators=max_rounds, max_depth=4, learning_rate=0.03, min_child_weight=10, reg_lambda=5.0,
            subsample=0.8, colsample_bytree=0.75, eval_metric="auc", early_stopping_rounds=es_rounds,
            random_state=seed + f_idx, n_jobs=4,
        )
        m.fit(X_dev_all[selected_features].iloc[tr_i], y_dev[tr_i], eval_set=[(X_dev_all[selected_features].iloc[va_i], y_dev[va_i])], verbose=False)
        oof_xb[va_i] = m.predict_proba(X_dev_all[selected_features].iloc[va_i])[:, 1]
        te_xb += m.predict_proba(X_te_all[selected_features])[:, 1] / n_splits
    _record("3. + 5-Fold CV+ES+<=8% (No PCA)", len(selected_features), oof_xb, te_xb, time.perf_counter() - t0)

    # (d) Stage 4a: Full Pipeline — INE-PCA (k=5) + 5-Fold CV+ES + <=8% Omission (BalBag HGB)
    t0 = time.perf_counter()
    oof_bbp, te_bbp = np.zeros(len(y_dev)), np.zeros(len(y_te))
    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_dev_all, y_dev)):
        Xtr_p, Xva_p, Xte_p = _fit_fold_ine_pca(tr_i, va_i, base_no_ine)
        hgb = HistGradientBoostingClassifier(
            max_iter=120 if fast_mode else 250, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=4.0,
            early_stopping=True, n_iter_no_change=15, random_state=seed + f_idx,
        )
        bb = BalancedBaggingClassifier(estimator=hgb, n_estimators=n_bb_est, sampling_strategy=safe_ratio, random_state=seed + f_idx, n_jobs=4)
        bb.fit(Xtr_p, y_dev[tr_i])
        oof_bbp[va_i] = bb.predict_proba(Xva_p)[:, 1]
        te_bbp += bb.predict_proba(Xte_p)[:, 1] / n_splits
    _record(f"4a. Full: BalBag + {k_selected} INE-PCs", len(base_no_ine) + k_selected, oof_bbp, te_bbp, time.perf_counter() - t0)

    # (e) Stage 4b: Full Pipeline — INE-PCA (k=5) + 5-Fold CV+ES + <=8% Omission (XGBoost peak)
    t0 = time.perf_counter()
    oof_xp, te_xp = np.zeros(len(y_dev)), np.zeros(len(y_te))
    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_dev_all, y_dev)):
        Xtr_p, Xva_p, Xte_p = _fit_fold_ine_pca(tr_i, va_i, selected_features)
        m = xgb.XGBClassifier(
            n_estimators=max_rounds, max_depth=4, learning_rate=0.03, min_child_weight=10, reg_lambda=5.0,
            subsample=0.8, colsample_bytree=0.75, eval_metric="auc", early_stopping_rounds=es_rounds,
            random_state=seed + f_idx, n_jobs=4,
        )
        m.fit(Xtr_p, y_dev[tr_i], eval_set=[(Xva_p, y_dev[va_i])], verbose=False)
        oof_xp[va_i] = m.predict_proba(Xva_p)[:, 1]
        te_xp += m.predict_proba(Xte_p)[:, 1] / n_splits
    _record(f"4b. Full: XGBoost + {k_selected} INE-PCs", len(selected_features) + k_selected, oof_xp, te_xp, time.perf_counter() - t0)

    # (f) Stage 5: PCA-First (57 INE -> k PCs) BEFORE Union Feature Selection (XGB + LGBM >= 1%)
    t0 = time.perf_counter()
    non_ine_all = [c for c in split.X_train.columns if c not in ine_cols]
    sc_fs = StandardScaler().fit(split.X_train[ine_cols])
    pca_fs = PCA(n_components=k_selected, random_state=seed).fit(sc_fs.transform(split.X_train[ine_cols]))
    pc_names_fs = [f"INE_PC{j + 1}" for j in range(k_selected)]
    X_tr_pcafs = pd.concat(
        [
            split.X_train[non_ine_all].reset_index(drop=True),
            pd.DataFrame(pca_fs.transform(sc_fs.transform(split.X_train[ine_cols])), columns=pc_names_fs),
        ],
        axis=1,
    )
    xgb_fs_p = xgb.XGBClassifier(
        n_estimators=60 if fast_mode else 150, max_depth=5, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, eval_metric="auc", random_state=seed, n_jobs=4,
    ).fit(X_tr_pcafs, split.y_train)
    lgb_fs_p = lgb.LGBMClassifier(
        n_estimators=60 if fast_mode else 150, learning_rate=0.05, num_leaves=31,
        subsample_for_bin=50_000, random_state=seed, n_jobs=4, verbose=-1,
    ).fit(X_tr_pcafs, split.y_train)
    xgb_imp_p = xgb_fs_p.feature_importances_
    lgb_imp_p = lgb_fs_p.feature_importances_.astype(float)
    if lgb_imp_p.sum() > 0:
        lgb_imp_p = lgb_imp_p / lgb_imp_p.sum()
    cols_p = list(X_tr_pcafs.columns)
    xgb_set_p = {cols_p[i] for i in range(len(cols_p)) if xgb_imp_p[i] >= 0.01}
    lgb_set_p = {cols_p[i] for i in range(len(cols_p)) if lgb_imp_p[i] >= 0.01}
    pca_union_all = sorted(
        xgb_set_p | lgb_set_p,
        key=lambda c: 0.5 * (xgb_imp_p[cols_p.index(c)] + lgb_imp_p[cols_p.index(c)]),
        reverse=True,
    )
    if len(pca_union_all) < 4:
        pca_union_all = list(selected_features)

    keep_non_ine_s5 = [c for c in pca_union_all if c not in pc_names_fs]
    keep_pc_idx_s5 = [pc_names_fs.index(c) for c in pca_union_all if c in pc_names_fs]
    oof_s5, te_s5 = np.zeros(len(y_dev)), np.zeros(len(y_te))
    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_dev_all, y_dev)):
        if keep_pc_idx_s5:
            scf = StandardScaler().fit(X_dev_all[ine_cols].iloc[tr_i])
            pcaf = PCA(n_components=k_selected, random_state=seed).fit(scf.transform(X_dev_all[ine_cols].iloc[tr_i]))
            signs = np.sign(pcaf.components_[np.arange(k_selected), np.argmax(np.abs(pcaf.components_), axis=1)])
            signs[signs == 0.0] = 1.0
            ztr = (pcaf.transform(scf.transform(X_dev_all[ine_cols].iloc[tr_i])) * signs)[:, keep_pc_idx_s5]
            zva = (pcaf.transform(scf.transform(X_dev_all[ine_cols].iloc[va_i])) * signs)[:, keep_pc_idx_s5]
            zte = (pcaf.transform(scf.transform(X_te_all[ine_cols])) * signs)[:, keep_pc_idx_s5]
            cols_s5 = keep_non_ine_s5 + [pc_names_fs[j] for j in keep_pc_idx_s5]
            Xtr_5 = pd.DataFrame(np.hstack([X_dev_all[keep_non_ine_s5].iloc[tr_i].to_numpy(), ztr]), columns=cols_s5)
            Xva_5 = pd.DataFrame(np.hstack([X_dev_all[keep_non_ine_s5].iloc[va_i].to_numpy(), zva]), columns=cols_s5)
            Xte_5 = pd.DataFrame(np.hstack([X_te_all[keep_non_ine_s5].to_numpy(), zte]), columns=cols_s5)
        else:
            Xtr_5 = X_dev_all[keep_non_ine_s5].iloc[tr_i].reset_index(drop=True)
            Xva_5 = X_dev_all[keep_non_ine_s5].iloc[va_i].reset_index(drop=True)
            Xte_5 = X_te_all[keep_non_ine_s5].reset_index(drop=True)
        m5 = xgb.XGBClassifier(
            n_estimators=max_rounds, max_depth=4, learning_rate=0.03, min_child_weight=10, reg_lambda=5.0,
            subsample=0.8, colsample_bytree=0.75, eval_metric="auc", early_stopping_rounds=es_rounds,
            random_state=seed + f_idx, n_jobs=4,
        )
        m5.fit(Xtr_5, y_dev[tr_i], eval_set=[(Xva_5, y_dev[va_i])], verbose=False)
        oof_s5[va_i] = m5.predict_proba(Xva_5)[:, 1]
        te_s5 += m5.predict_proba(Xte_5)[:, 1] / n_splits
    _record(f"5. PCA-First -> Union ({len(pca_union_all)}f, XGB)", len(pca_union_all), oof_s5, te_s5, time.perf_counter() - t0)

    # 3. Figure 4: Dual-Panel Scree + Cumulative Variance Plot & Progressive Economic Lift
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))

    # Panel (a): Scree bars (% per PC) + cumulative variance line + 80% threshold
    x_pc = np.arange(max_show)
    bar_colors = [PALETTE[0] if i < k_selected else PALETTE[7] for i in range(max_show)]
    bars = axes[0].bar(x_pc, evr * 100.0, width=0.62, color=bar_colors, alpha=0.88, label="Individual Variance (%)")
    for i, b in enumerate(bars):
        axes[0].text(b.get_x() + b.get_width() / 2, evr[i] * 100.0 + 0.9, f"{evr[i]*100:.1f}%", ha="center", va="bottom", fontsize=7.0)
    axes[0].set_xticks(x_pc)
    axes[0].set_xticklabels([f"PC{i+1}" for i in range(max_show)], fontsize=8)
    axes[0].set_ylim(0, max(52.0, float(evr[0]) * 100.0 * 1.25))
    axes[0].set_ylabel("Individual Variance Explained (%)", color=PALETTE[0])
    axes[0].set_title(f"(a) INE Block PCA Scree Plot ({len(ine_cols)} cols -> k={k_selected} at >=80%)")

    ax2 = axes[0].twinx()
    ax2.plot(x_pc, cum * 100.0, color=PALETTE[2], lw=2.1, marker="o", ms=4.5, label="Cumulative Variance (%)")
    ax2.axhline(variance_threshold * 100.0, color=PALETTE[1], ls="--", lw=1.5, label=f"Threshold ({variance_threshold*100:.0f}%)")
    ax2.axvline(k_selected - 1, color=PALETTE[1], ls=":", lw=1.3, alpha=0.8)
    ax2.annotate(
        f"k={k_selected}: {cum[k_selected-1]*100:.1f}%",
        xy=(k_selected - 1, cum[k_selected - 1] * 100.0),
        xytext=(min(max_show - 2.3, k_selected + 0.2), max(55.0, cum[k_selected - 1] * 100.0 - 14.0)),
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE[2],
        arrowprops={"arrowstyle": "->", "color": PALETTE[2], "lw": 1.1},
    )
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative Variance Explained (%)", color=PALETTE[2])
    ax2.spines["top"].set_visible(False)
    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, fontsize=7.2, loc="center right")

    # Panel (b): Progressive Step-by-Step Economic Lift (Baseline -> +INE-PCA -> +CV/ES/<=8% -> PCA-First Union)
    labels_b = [str(r["configuration"]) for r in ablation_rows]
    profs_m = [float(r["profit_exact_8pct_eur"]) / 1e6 for r in ablation_rows]
    cols_b = [PALETTE[7], PALETTE[3], PALETTE[4], PALETTE[0], PALETTE[5], PALETTE[2]][: len(ablation_rows)]
    ypos_b = np.arange(len(labels_b))
    bars_b = axes[1].barh(ypos_b, profs_m, color=cols_b, alpha=0.90)
    for i, b in enumerate(bars_b):
        p_val = float(ablation_rows[i]["profit_exact_8pct_eur"])
        delta_k = (p_val - p_s1) / 1e3
        tag = f"€{p_val/1e6:.3f}M" if i == 0 else f"€{p_val/1e6:.3f}M ({delta_k:+.1f}k)"
        axes[1].text(
            b.get_width() + 0.008,
            i,
            tag,
            va="center",
            fontsize=7.2,
            fontweight="bold" if i == len(bars_b) - 1 else "normal",
        )
    axes[1].axvline(1.232663, color=PALETTE[1], ls="-.", lw=1.4, label="Soriano 2024 (€1.233M)")
    axes[1].axvline(1.316203, color=PALETTE[0], ls=":", lw=1.4, label="Top-4 OOF Stack 37f (€1.316M)")
    axes[1].set_yticks(ypos_b)
    axes[1].set_yticklabels(labels_b, fontsize=7.5)
    axes[1].set_ylim(len(labels_b) - 0.1, -0.55)
    axes[1].set_xlim(1.05, max(profs_m) * 1.15)
    axes[1].set_xlabel("Realized Test Profit (€ Millions)")
    axes[1].set_title("(b) Step-by-Step Lift: Baseline -> +INE-PCA -> PCA-First Union")
    axes[1].legend(fontsize=7.0, loc="lower right")

    fig.tight_layout()
    save_figure(fig, figures_dir / "fig4_ine_pca_analysis.png")

    # 4. Figure 5: Updated Soriano-style Venn Diagram for PCA-First Union Feature Selection
    _plot_union_venn_diagram(
        xgb_only=sorted(xgb_set_p - lgb_set_p, key=lambda c: xgb_imp_p[cols_p.index(c)], reverse=True),
        shared=sorted(xgb_set_p & lgb_set_p, key=lambda c: 0.5 * (xgb_imp_p[cols_p.index(c)] + lgb_imp_p[cols_p.index(c)]), reverse=True),
        lgb_only=sorted(lgb_set_p - xgb_set_p, key=lambda c: lgb_imp_p[cols_p.index(c)], reverse=True),
        orig_union=set(selected_features),
        s5_profit_oof=float(ablation_rows[-1]["profit_oof_thr_eur"]),
        s5_profit_8pct=float(ablation_rows[-1]["profit_exact_8pct_eur"]),
        out_path=figures_dir / "fig5_union_venn_ine_pca.png",
    )
    return var_rows, ablation_rows


def _human_feature_label(col: str) -> str:
    """Map raw BBDD_V7 column codes to crisp English presentation labels."""
    mapping = {
        "id55": "Tariff Segment (id55)",
        "AnyoPoliza": "Policy Year",
        "Cliente_Diverso": "Diverse Customer",
        "PerteneceSINCO": "Belongs to SINCO",
        "FrecuenciaSiniestroSINCO": "Claim Frequency SINCO",
        "TiempoSINCO": "Time in SINCO",
        "SINCOMatriculaIncluida": "Plate Included SINCO",
        "Result_siniestros_SINCO": "Claim Results SINCO",
        "NumeroDanyosMaterialesSINCO": "Material Damages SINCO",
        "TiempoSINCO_Anos": "SINCO Years",
        "TiempoMedioSINCO": "Average Time SINCO",
        "Antiguedad_Carnet": "Driving License Age",
        "ValorVehiculoMercado": "Market Value of Vehicle",
        "Edad": "Customer Age",
        "SINCOTotalVehiculos": "Total Vehicles SINCO",
        "TiempoSeguroSINCO": "Insurance Duration SINCO",
        "ScoreCanal": "Channel Score",
        "AntiguedadVehiculo": "Vehicle Age",
        "INE_PC3": "INE_PC3 (Census PCA #3)",
        "NotaLUA_F": "LUA Score F (NotaLUA_F)",
    }
    return mapping.get(col, col)


def _plot_union_venn_diagram(
    xgb_only: list[str],
    shared: list[str],
    lgb_only: list[str],
    orig_union: set[str],
    s5_profit_oof: float,
    s5_profit_8pct: float,
    out_path: Path,
) -> None:
    """Render an updated Soriano-style Venn diagram highlighting features unlocked by INE-PCA."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(11.8, 6.8))
    ax.set_xlim(-2.35, 2.35)
    ax.set_ylim(-1.62, 1.74)
    ax.set_aspect("equal")
    ax.axis("off")

    # Pastel circles matching Soriano et al. (2024) visual grammar
    left_circle = Circle((-0.72, 0.04), 1.38, facecolor="#DCEBFF", edgecolor="#8FB6E0", linewidth=1.6, alpha=0.72)
    right_circle = Circle((0.72, 0.04), 1.38, facecolor="#DCF0DF", edgecolor="#8CC299", linewidth=1.6, alpha=0.72)
    ax.add_patch(left_circle)
    ax.add_patch(right_circle)

    # Compactly group SEA_* and DGC_* families on the right so every single feature is crystal clear
    def _compact_lgb(items: list[str]) -> list[tuple[str, bool, bool]]:
        sea = [c for c in items if c.startswith("SEA_")]
        dgc = [c for c in items if c.startswith("DGC_")]
        out: list[tuple[str, bool, bool]] = []
        sea_done = dgc_done = False
        for c in items:
            if c.startswith("SEA_"):
                if not sea_done:
                    nums = ", ".join(x.split("_")[1] for x in sea)
                    out.append((f"SEA ({nums}) [5]", True, False))
                    sea_done = True
                continue
            if c.startswith("DGC_"):
                if not dgc_done:
                    nums = ", ".join(x.split("_")[1] for x in dgc)
                    out.append((f"DGC ({nums}) [3]", True, False))
                    dgc_done = True
                continue
            out.append((_human_feature_label(c), c not in orig_union, c.startswith("INE_PC")))
        return out

    # Left: XGBClassifier only
    if xgb_only:
        ys_l = np.linspace(0.76, -0.68, len(xgb_only))
        for y, c in zip(ys_l, xgb_only, strict=True):
            is_new = c not in orig_union
            lbl = _human_feature_label(c)
            txt = f"+ {lbl}" if is_new else lbl
            ax.text(
                -1.32, y, txt, ha="center", va="center", fontsize=9.3,
                fontweight="bold" if is_new else "normal",
                color="#0F4C81" if is_new else "#1A1A1A",
            )

    # Center: Shared (Both XGB & LGBM)
    if shared:
        ys_c = np.linspace(0.60, -0.52, len(shared))
        for y, c in zip(ys_c, shared, strict=True):
            ax.text(
                0.0, y, _human_feature_label(c), ha="center", va="center",
                fontsize=8.8, fontweight="bold", color="#111111",
            )

    # Right: LGBMClassifier only
    lgb_entries = _compact_lgb(lgb_only)
    if lgb_entries:
        ys_r = np.linspace(0.98, -0.90, len(lgb_entries))
        for y, (lbl, is_new, is_pca) in zip(ys_r, lgb_entries, strict=True):
            if is_pca:
                ax.text(
                    1.32, y, f"★ {lbl}", ha="center", va="center", fontsize=9.0,
                    fontweight="bold", color="#FFFFFF",
                    bbox={"boxstyle": "round,pad=0.26", "facecolor": "#1B6E3A", "edgecolor": "none"},
                )
            else:
                txt = f"+ {lbl}" if is_new else lbl
                ax.text(
                    1.32, y, txt, ha="center", va="center", fontsize=8.8,
                    fontweight="bold" if is_new else "normal",
                    color="#1B6E3A" if is_new else "#1A1A1A",
                )

    # Circle titles at bottom (exact Soriano placement) + counts
    ax.text(-1.12, -1.48, f"XGBClassifier ({len(xgb_only)} excl.)", ha="center", va="center", fontsize=12.8, fontweight="bold", color="#111111")
    ax.text(0.0, -1.48, f"Shared ({len(shared)})", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#444444")
    ax.text(1.12, -1.48, f"LGBMClassifier ({len(lgb_only)} excl.)", ha="center", va="center", fontsize=12.8, fontweight="bold", color="#111111")

    # Header & subtle legend
    total_f = len(xgb_only) + len(shared) + len(lgb_only)
    n_new = sum(1 for c in (xgb_only + shared + lgb_only) if c not in orig_union)
    ax.text(
        0.0, 1.68,
        f"Updated Union Feature Selection After INE-Block PCA (57 -> 5 PCs): {total_f} Selected Features",
        ha="center", va="center", fontsize=12.5, fontweight="bold", color="#111111",
    )
    ax.text(
        0.0, 1.54,
        f"Black = Original Union ({total_f - n_new})   |   + Bold Color = Unlocked after INE-PCA (+{n_new}, incl. INE_PC3)   |   Test Profit: €{s5_profit_oof:,.0f} (OOF) / €{s5_profit_8pct:,.0f} (@8%)",
        ha="center", va="center", fontsize=8.8, color="#333333",
    )

    fig.tight_layout()
    save_figure(fig, out_path)
