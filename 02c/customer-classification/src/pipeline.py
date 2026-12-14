"""Zero-leakage SOLID pipeline for Spanish auto-insurance customer classification (02c)."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedBaggingClassifier, BalancedRandomForestClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from shared.core.plotting import PALETTE, configure_plot_style, save_figure

KPI_COL = "BMA_corregido"
LEAKAGE_COLS = [
    "PrimaTotalPoliza",
    "ComisionTotalPoliza",
    "SiniestralidadTotalPoliza",
    "ExposicionTotalPoliza",
]
DROP_FROM_X = ["true_class", "BMA_pol", KPI_COL]


@dataclass(frozen=True)
class InsuranceSplit:
    """Immutable train/val/test split preserving AAP profit arrays separately from X."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    kpi_train: np.ndarray
    kpi_val: np.ndarray
    kpi_test: np.ndarray


@dataclass(frozen=True)
class InsuranceModelRow:
    """Immutable benchmark record combining statistical metrics, economic profit, and timing."""

    model_name: str
    group: str
    val_auc: float
    test_auc: float
    test_pr_auc: float
    test_acc: float
    test_bal_acc: float
    loss_recall: float
    loss_f1: float
    excluded_pct: float
    est_profit_eur: float
    profit_pct_max: float
    fit_time_s: float
    predict_time_s: float
    threshold_used: float

    def to_row(self) -> dict[str, float | str]:
        return asdict(self)


def _ascii_col(name: str) -> str:
    norm = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\W+", "_", norm)


def prepare_insurance_split(df: pd.DataFrame, seed: int = 42) -> InsuranceSplit:
    """Replicate Soriano et al. (2024) preprocessing and exact 70/30 + 90/10 split."""
    clean = df.drop(columns=[c for c in LEAKAGE_COLS if c in df.columns]).copy()
    clean.columns = [_ascii_col(c) for c in clean.columns]

    if "SINCO" in clean.columns:
        clean = clean[clean["SINCO"] != 0].reset_index(drop=True)

    clean["true_class"] = (clean[KPI_COL] <= 0.0).astype(int)
    num_cols = clean.select_dtypes(include=["number"]).columns.tolist()
    feature_cols = [c for c in num_cols if c not in DROP_FROM_X]

    X = clean[feature_cols]
    y = clean["true_class"].to_numpy(dtype=int)
    kpi = clean[KPI_COL].to_numpy(dtype=float)

    X_tv, X_test, y_tv, y_test, kpi_tv, kpi_test = train_test_split(
        X, y, kpi, test_size=0.30, random_state=seed
    )
    X_train, X_val, y_train, y_val, kpi_train, kpi_val = train_test_split(
        X_tv, y_tv, kpi_tv, test_size=0.10, random_state=seed
    )
    return InsuranceSplit(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        kpi_train=kpi_train,
        kpi_val=kpi_val,
        kpi_test=kpi_test,
    )


def select_union_features(
    split: InsuranceSplit, *, min_importance: float = 0.01, seed: int = 42
) -> list[str]:
    """Union feature selection (Slide 9): XGBoost + LightGBM importance >= min_importance on train."""
    xgb_fs = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        random_state=seed,
        n_jobs=4,
    ).fit(split.X_train, split.y_train)

    lgb_fs = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50_000,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    ).fit(split.X_train, split.y_train)

    xgb_imp = xgb_fs.feature_importances_
    lgb_imp = lgb_fs.feature_importances_.astype(float)
    if lgb_imp.sum() > 0:
        lgb_imp = lgb_imp / lgb_imp.sum()

    cols = list(split.X_train.columns)
    union = [
        cols[i]
        for i in range(len(cols))
        if xgb_imp[i] >= min_importance or lgb_imp[i] >= min_importance
    ]
    # Keep deterministic ranking by average normalized importance
    score_map = {cols[i]: 0.5 * (xgb_imp[i] + lgb_imp[i]) for i in range(len(cols))}
    union.sort(key=lambda c: score_map[c], reverse=True)
    return union if len(union) >= 8 else sorted(cols, key=lambda c: score_map[c], reverse=True)[:15]


def optimize_omission_threshold(
    val_proba: np.ndarray,
    val_kpi: np.ndarray,
    *,
    max_omission_rate: float = 0.08,
) -> tuple[float, float]:
    """Solly et al. (2026) constrained threshold: maximize validation profit with omission <= 8%."""
    best_thr = 0.5
    best_profit = float(val_kpi.sum())
    # Evaluate rejection fractions from 1% up to max_omission_rate
    for r in np.linspace(0.01, max_omission_rate, 36):
        thr = float(np.quantile(val_proba, 1.0 - r))
        accepted = val_proba < thr
        profit = float(val_kpi[accepted].sum())
        if profit > best_profit:
            best_profit = profit
            best_thr = thr
    return best_thr, best_profit


def _score_predictions(
    model_name: str,
    group: str,
    val_proba: np.ndarray,
    test_proba: np.ndarray,
    split: InsuranceSplit,
    fit_time_s: float,
    predict_time_s: float,
    *,
    threshold: float = 0.5,
) -> InsuranceModelRow:
    y_pred = (test_proba >= threshold).astype(int)
    max_profit = float(split.kpi_test[split.kpi_test > 0].sum())
    est_profit = float(split.kpi_test[y_pred == 0].sum())
    return InsuranceModelRow(
        model_name=model_name,
        group=group,
        val_auc=float(roc_auc_score(split.y_val, val_proba)),
        test_auc=float(roc_auc_score(split.y_test, test_proba)),
        test_pr_auc=float(average_precision_score(split.y_test, test_proba)),
        test_acc=float(accuracy_score(split.y_test, y_pred)),
        test_bal_acc=float(balanced_accuracy_score(split.y_test, y_pred)),
        loss_recall=float(recall_score(split.y_test, y_pred, zero_division=0)),
        loss_f1=float(f1_score(split.y_test, y_pred, zero_division=0)),
        excluded_pct=float(np.mean(y_pred == 1) * 100.0),
        est_profit_eur=est_profit,
        profit_pct_max=float(100.0 * est_profit / max_profit) if max_profit > 0 else 0.0,
        fit_time_s=fit_time_s,
        predict_time_s=predict_time_s,
        threshold_used=threshold,
    )


def run_customer_classification_benchmark(
    split: InsuranceSplit,
    selected_features: list[str],
    figures_dir: Path,
    *,
    seed: int = 42,
    fast_mode: bool = False,
) -> list[InsuranceModelRow]:
    """Run Core (Soriano 2024) + Optional (Solly 2026) benchmarks and generate 300 DPI figures."""
    X_tr = split.X_train[selected_features]
    X_va = split.X_val[selected_features]
    X_te = split.X_test[selected_features]

    n_trees = 60 if fast_mode else 200
    n_boost = 100 if fast_mode else 500
    rows: list[InsuranceModelRow] = []
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    # 1. Core sklearn models (default 0.5 threshold, mirroring Soriano et al. 2024)
    core_models: list[tuple[str, object]] = [
        ("Naive Bayes", GaussianNB()),
        ("Decision Tree (d=8)", DecisionTreeClassifier(max_depth=8, min_samples_leaf=25, random_state=seed)),
        (
            "Logistic Regression",
            Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=seed))]),
        ),
        ("Random Forest", RandomForestClassifier(n_estimators=n_trees, max_depth=14, min_samples_leaf=10, random_state=seed, n_jobs=4)),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=n_trees, max_depth=16, min_samples_leaf=10, random_state=seed, n_jobs=4)),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=n_trees, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)),
    ]

    for name, mdl in core_models:
        t0 = time.perf_counter()
        mdl.fit(X_tr, split.y_train)
        fit_t = time.perf_counter() - t0
        val_p = mdl.predict_proba(X_va)[:, 1]
        t1 = time.perf_counter()
        te_p = mdl.predict_proba(X_te)[:, 1]
        pred_t = time.perf_counter() - t1
        row = _score_predictions(name, "Core (Soriano 2024)", val_p, te_p, split, fit_t, pred_t, threshold=0.5)
        rows.append(row)
        if name in ("Logistic Regression", "Random Forest", "Extra Trees"):
            fpr, tpr, _ = roc_curve(split.y_test, te_p)
            roc_curves[name] = (fpr, tpr, row.test_auc)

    # 2. Core Advanced Boosting with Early Stopping (XGBoost, LightGBM, CatBoost)
    t0 = time.perf_counter()
    xgb_es = xgb.XGBClassifier(
        n_estimators=n_boost,
        learning_rate=0.04,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=4,
    )
    xgb_es.fit(X_tr, split.y_train, eval_set=[(X_va, split.y_val)], verbose=False)
    fit_t = time.perf_counter() - t0
    val_p = xgb_es.predict_proba(X_va)[:, 1]
    t1 = time.perf_counter()
    te_p = xgb_es.predict_proba(X_te)[:, 1]
    pred_t = time.perf_counter() - t1
    xgb_row = _score_predictions("XGBoost (Early Stop)", "Core (Soriano 2024)", val_p, te_p, split, fit_t, pred_t, threshold=0.5)
    rows.append(xgb_row)
    fpr, tpr, _ = roc_curve(split.y_test, te_p)
    roc_curves["XGBoost ES"] = (fpr, tpr, xgb_row.test_auc)

    t0 = time.perf_counter()
    lgb_es = lgb.LGBMClassifier(
        n_estimators=n_boost,
        learning_rate=0.04,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    lgb_es.fit(
        X_tr,
        split.y_train,
        eval_set=[(X_va, split.y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(30, verbose=False)],
    )
    fit_t = time.perf_counter() - t0
    val_p = lgb_es.predict_proba(X_va)[:, 1]
    t1 = time.perf_counter()
    te_p = lgb_es.predict_proba(X_te)[:, 1]
    pred_t = time.perf_counter() - t1
    lgb_row = _score_predictions("LightGBM (Early Stop)", "Core (Soriano 2024)", val_p, te_p, split, fit_t, pred_t, threshold=0.5)
    rows.append(lgb_row)
    fpr, tpr, _ = roc_curve(split.y_test, te_p)
    roc_curves["LightGBM ES"] = (fpr, tpr, lgb_row.test_auc)

    t0 = time.perf_counter()
    cat_es = CatBoostClassifier(
        iterations=n_boost,
        learning_rate=0.05,
        depth=6,
        eval_metric="AUC",
        early_stopping_rounds=30,
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    cat_es.fit(X_tr, split.y_train, eval_set=(X_va, split.y_val), verbose=False)
    fit_t = time.perf_counter() - t0
    val_p = cat_es.predict_proba(X_va)[:, 1]
    t1 = time.perf_counter()
    te_p = cat_es.predict_proba(X_te)[:, 1]
    pred_t = time.perf_counter() - t1
    cat_row = _score_predictions("CatBoost (Early Stop)", "Core (Soriano 2024)", val_p, te_p, split, fit_t, pred_t, threshold=0.5)
    rows.append(cat_row)
    fpr, tpr, _ = roc_curve(split.y_test, te_p)
    roc_curves["CatBoost ES"] = (fpr, tpr, cat_row.test_auc)

    # 3. Optional Activity (Solly et al. 2026): Balanced Ensembles + Neural Tabular + <=8% Omission Profit Tuning
    opt_models: list[tuple[str, object]] = [
        (
            "Balanced RF (<=8% omis.)",
            BalancedRandomForestClassifier(
                n_estimators=n_trees,
                max_depth=14,
                sampling_strategy="all",
                replacement=True,
                random_state=seed,
                n_jobs=4,
            ),
        ),
        (
            "Balanced Bagging HGB (<=8%)",
            BalancedBaggingClassifier(
                estimator=HistGradientBoostingClassifier(max_iter=80, learning_rate=0.06, random_state=seed),
                n_estimators=10 if fast_mode else 20,
                random_state=seed,
                n_jobs=4,
            ),
        ),
        (
            "Tabular MLP (<=8% omis.)",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "mlp",
                        MLPClassifier(
                            hidden_layer_sizes=(128, 64),
                            alpha=1e-3,
                            batch_size=256,
                            max_iter=30 if fast_mode else 60,
                            early_stopping=True,
                            n_iter_no_change=6,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        ),
    ]

    # Also apply <=8% profit-constrained ranking to CatBoost ES (best ranking model)
    cat_val_p = cat_es.predict_proba(X_va)[:, 1]
    cat_te_p = cat_es.predict_proba(X_te)[:, 1]
    cat_thr, _ = optimize_omission_threshold(cat_val_p, split.kpi_val, max_omission_rate=0.08)
    rows.append(
        _score_predictions(
            "CatBoost ES (<=8% omis.)",
            "Optional (Solly 2026)",
            cat_val_p,
            cat_te_p,
            split,
            cat_row.fit_time_s,
            cat_row.predict_time_s,
            threshold=cat_thr,
        )
    )

    profit_curve_probas: dict[str, np.ndarray] = {"CatBoost ES": cat_te_p}
    for name, mdl in opt_models:
        t0 = time.perf_counter()
        mdl.fit(X_tr, split.y_train)
        fit_t = time.perf_counter() - t0
        val_p = mdl.predict_proba(X_va)[:, 1]
        t1 = time.perf_counter()
        te_p = mdl.predict_proba(X_te)[:, 1]
        pred_t = time.perf_counter() - t1
        thr, _ = optimize_omission_threshold(val_p, split.kpi_val, max_omission_rate=0.08)
        row = _score_predictions(name, "Optional (Solly 2026)", val_p, te_p, split, fit_t, pred_t, threshold=thr)
        rows.append(row)
        profit_curve_probas[name] = te_p
        if "Balanced Bagging" in name or "MLP" in name:
            fpr, tpr, _ = roc_curve(split.y_test, te_p)
            roc_curves[name.split(" (")[0]] = (fpr, tpr, row.test_auc)

    # Figure 1: ROC AUC + Estimated Profit (€) vs. Fit Time across models
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    names = [r.model_name for r in rows]
    profits_k = [r.est_profit_eur / 1e6 for r in rows]
    colors = [PALETTE[0] if "Core" in r.group else PALETTE[2] for r in rows]
    ypos = np.arange(len(rows))

    axes[0].barh(ypos, profits_k, color=colors, alpha=0.88)
    axes[0].axvline(split.kpi_test.sum() / 1e6, color=PALETTE[1], ls="--", lw=1.6, label=f"No model (€{split.kpi_test.sum()/1e6:.2f}M)")
    axes[0].axvline(1.232663, color=PALETTE[3], ls="-.", lw=1.6, label="Soriano 2024 XGB (€1.23M)")
    axes[0].axvline(1.459411, color=PALETTE[4], ls=":", lw=1.8, label="Solly 2026 BalBag (€1.46M)")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Estimated Test Profit (€ Millions)")
    axes[0].set_title("(a) Economic Impact vs. Published Benchmarks")
    axes[0].legend(fontsize=7.2, loc="lower right")

    for i, (label, (fpr, tpr, auc_v)) in enumerate(roc_curves.items()):
        axes[1].plot(fpr, tpr, lw=1.7, color=PALETTE[i % len(PALETTE)], label=f"{label} (AUC={auc_v:.3f})")
    axes[1].plot([0, 1], [0, 1], ls="--", color=PALETTE[7], lw=1.0)
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("(b) Test Set ROC Curves (n=15,486)")
    axes[1].legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_profit_and_roc.png")

    # Figure 2: Omission-Rate vs. Test Profit curve (Solly et al. 2026 analysis)
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    omission_grid = np.linspace(0.0, 0.16, 33)
    for idx, (lbl, probs) in enumerate(profit_curve_probas.items()):
        prof_vals = []
        for r in omission_grid:
            if r == 0.0:
                prof_vals.append(float(split.kpi_test.sum()) / 1e6)
            else:
                thr = float(np.quantile(probs, 1.0 - r))
                prof_vals.append(float(split.kpi_test[probs < thr].sum()) / 1e6)
        ax.plot(omission_grid * 100.0, prof_vals, lw=2.0, marker="o", ms=3, color=PALETTE[idx], label=lbl)
    ax.axvline(8.0, color=PALETTE[1], ls="--", lw=1.5, label="Solly 2026 max omission (8%)")
    ax.axhline(1.232663, color=PALETTE[3], ls="-.", lw=1.3, label="Soriano 2024 XGB (€1.23M)")
    ax.set_xlabel("Customer Omission Rate (%)")
    ax.set_ylabel("Realized Test Profit (€ Millions)")
    ax.set_title("Profit Sensitivity to Customer-Omission Threshold (Test Set)")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig2_omission_profit_curve.png")

    return rows
