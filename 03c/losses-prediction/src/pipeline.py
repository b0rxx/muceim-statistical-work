"""Two-stage parametric hurricane loss prediction pipeline (Kingston Hotel cat bond, 03c)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    recall_score,
)
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from shared.core.plotting import PALETTE, configure_plot_style, save_figure

X_POI = -76.7738135
Y_POI = 17.9670456
LOSSES_LB = 15_000.0
LOSSES_UB = 115_000.0
MAX_PAYOUT = LOSSES_UB - LOSSES_LB  # $100,000 policy limit


@dataclass(frozen=True)
class StageAClassifierRow:
    """Immutable 3-class classification benchmark row (0=Non-payable, 1=Partial, 2=Full)."""

    model_name: str
    macro_f1: float
    weighted_f1: float
    recall_c0: float
    recall_c1: float
    recall_c2: float
    f1_c1: float
    f1_c2: float
    fit_time_s: float

    def to_row(self) -> dict[str, float | str]:
        return asdict(self)


@dataclass(frozen=True)
class StageBRegressorRow:
    """Immutable partial-loss regression benchmark row (5-fold CV over partial events)."""

    model_name: str
    cv_mae_usd: float
    cv_rmse_usd: float
    cv_r2: float
    fit_time_s: float

    def to_row(self) -> dict[str, float | str]:
        return asdict(self)


def true_parametric_payout(losses_total: np.ndarray) -> np.ndarray:
    """Map ground-truth loss to contractual cat-bond payout in [0, $100,000]."""
    return np.clip(np.asarray(losses_total, dtype=float) - LOSSES_LB, 0.0, MAX_PAYOUT)


def build_event_feature_table(
    df_events: pd.DataFrame,
    df_losses: pd.DataFrame,
    *,
    n_closest: int = 15,
) -> pd.DataFrame:
    """Replicate Slides 4-19 preprocessing: 15 closest track obs per event + physical proxies."""
    ev = df_events[["code", "x", "y", "mslp", "mws", "rmw"]].copy()
    ev["dist"] = np.sqrt((ev["x"] - X_POI) ** 2 + (ev["y"] - Y_POI) ** 2)
    ev = ev.sort_values(["code", "dist"], ascending=[True, True])
    ev["obs"] = ev.groupby("code").cumcount() + 1
    ev = ev[ev["obs"] <= n_closest]

    piv = ev.pivot(index="code", columns="obs", values=["dist", "mslp", "mws", "rmw"])
    piv.columns = [f"{col[0]}_r{col[1]}" for col in piv.columns]
    piv = piv.reset_index()

    # Forward-fill missing trailing observations (multiply ffilled distances by 2 as in Slide 14)
    dist_cols = [f"dist_r{k}" for k in range(1, n_closest + 1) if f"dist_r{k}" in piv.columns]
    for prefix in ("mslp", "mws", "rmw"):
        pcols = [f"{prefix}_r{k}" for k in range(1, n_closest + 1) if f"{prefix}_r{k}" in piv.columns]
        piv[pcols] = piv[pcols].ffill(axis=1)

    d_na = piv[dist_cols].isna()
    d_ff = piv[dist_cols].ffill(axis=1)
    piv[dist_cols] = d_ff.where(~d_na, d_ff * 2.0)

    # Compact physics-informed features at closest approach
    piv["wind_dist_ratio"] = piv["mws_r1"] / (piv["dist_r1"] + 0.10)
    piv["pressure_drop_r1"] = np.maximum(0.0, 1013.25 - piv["mslp_r1"])
    piv["rmw_dist_ratio"] = piv["rmw_r1"] / (piv["dist_r1"] * 111.0 + 1.0)

    losses = df_losses[["event_name", "losses_total"]].copy()
    losses["class"] = (losses["losses_total"] >= LOSSES_LB).astype(int) + (
        losses["losses_total"] >= LOSSES_UB
    ).astype(int)

    merged = piv.merge(losses, left_on="code", right_on="event_name", how="left")
    merged = merged.drop(columns=["event_name"])
    merged["losses_total"] = merged["losses_total"].fillna(0.0)
    merged["class"] = merged["class"].fillna(0).astype(int)
    return merged.fillna(0.0)


def _eval_multiclass(
    name: str, y_true: np.ndarray, y_pred: np.ndarray, fit_time_s: float
) -> StageAClassifierRow:
    rec = recall_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    f1s = f1_score(y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0)
    return StageAClassifierRow(
        model_name=name,
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        recall_c0=float(rec[0]),
        recall_c1=float(rec[1]),
        recall_c2=float(rec[2]),
        f1_c1=float(f1s[1]),
        f1_c2=float(f1s[2]),
        fit_time_s=fit_time_s,
    )


def run_hurricane_hybrid_benchmark(
    df_merged: pd.DataFrame,
    figures_dir: Path,
    *,
    seed: int = 42,
    fast_mode: bool = False,
) -> tuple[list[StageAClassifierRow], list[StageBRegressorRow], dict[str, float]]:
    """Run Stage (a) 3-class classification, Stage (b) partial-loss regression, and end-to-end basis risk."""
    feature_cols = [c for c in df_merged.columns if c not in ("code", "losses_total", "class")]
    X = df_merged[feature_cols].to_numpy(dtype=float)
    y = df_merged["class"].to_numpy(dtype=int)
    losses = df_merged["losses_total"].to_numpy(dtype=float)

    # Stratified 70/30 split across all 143,490 events
    X_tr, X_te, y_tr, y_te, l_tr, l_te = train_test_split(
        X, y, losses, test_size=0.30, stratify=y, random_state=seed
    )
    sw_tr = compute_sample_weight("balanced", y_tr)
    n_est = 60 if fast_mode else 180

    # --- STAGE (a): 3-Class Imbalanced Classification ---
    stage_a_rows: list[StageAClassifierRow] = []
    preds_map: dict[str, np.ndarray] = {}

    # 1. Balanced Random Forest (class_weight='balanced_subsample')
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=14,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=4,
    ).fit(X_tr, y_tr)
    t_rf = time.perf_counter() - t0
    p_rf = rf.predict(X_te)
    stage_a_rows.append(_eval_multiclass("RF (Balanced Subsample)", y_te, p_rf, t_rf))
    preds_map["RF"] = p_rf

    # 2. XGBoost 3-class (mildly dampened balanced weights to avoid excess FPs)
    sw_sqrt = np.sqrt(sw_tr)
    t0 = time.perf_counter()
    xgb_mc = xgb.XGBClassifier(
        n_estimators=n_est,
        max_depth=5,
        learning_rate=0.06,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=seed,
        n_jobs=4,
    ).fit(X_tr, y_tr, sample_weight=sw_sqrt)
    t_xgb = time.perf_counter() - t0
    p_xgb = xgb_mc.predict(X_te)
    stage_a_rows.append(_eval_multiclass("XGBoost 3-Class (Weighted)", y_te, p_xgb, t_xgb))
    preds_map["XGB-3C"] = p_xgb

    # 3. LightGBM 3-class
    t0 = time.perf_counter()
    lgb_mc = lgb.LGBMClassifier(
        n_estimators=n_est,
        learning_rate=0.05,
        num_leaves=31,
        objective="multiclass",
        num_class=3,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    ).fit(X_tr, y_tr, sample_weight=sw_sqrt)
    t_lgb = time.perf_counter() - t0
    p_lgb = lgb_mc.predict(X_te)
    stage_a_rows.append(_eval_multiclass("LightGBM 3-Class (Weighted)", y_te, p_lgb, t_lgb))
    preds_map["LGBM-3C"] = p_lgb

    # 4. CatBoost 3-class (SqrtBalanced auto weights)
    t0 = time.perf_counter()
    cat_mc = CatBoostClassifier(
        iterations=n_est,
        learning_rate=0.06,
        depth=6,
        loss_function="MultiClass",
        auto_class_weights="SqrtBalanced",
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    ).fit(X_tr, y_tr)
    t_cat = time.perf_counter() - t0
    p_cat = cat_mc.predict(X_te).ravel().astype(int)
    stage_a_rows.append(_eval_multiclass("CatBoost 3-Class (SqrtBal)", y_te, p_cat, t_cat))
    preds_map["Cat-3C"] = p_cat

    # 5. Hierarchical Two-Level Classifier (Men et al., 2025): Payable? -> Partial vs. Full
    t0 = time.perf_counter()
    y_tr_pay = (y_tr >= 1).astype(int)
    spw_pay = float(np.sqrt(np.sum(y_tr_pay == 0) / max(1, np.sum(y_tr_pay == 1))))
    lvl1 = xgb.XGBClassifier(
        n_estimators=n_est,
        max_depth=5,
        learning_rate=0.06,
        scale_pos_weight=spw_pay,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=4,
    ).fit(X_tr, y_tr_pay)
    pay_mask_tr = y_tr >= 1
    y_tr_full = (y_tr[pay_mask_tr] == 2).astype(int)
    lvl2 = CatBoostClassifier(
        iterations=120,
        learning_rate=0.05,
        depth=4,
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    ).fit(X_tr[pay_mask_tr], y_tr_full)
    t_hier = time.perf_counter() - t0

    pred_pay = lvl1.predict(X_te)
    p_hier = np.zeros_like(y_te)
    if np.any(pred_pay == 1):
        sub_full = lvl2.predict(X_te[pred_pay == 1]).ravel().astype(int)
        p_hier[pred_pay == 1] = np.where(sub_full == 1, 2, 1)
    stage_a_rows.append(_eval_multiclass("Hierarchical 2-Level (Men 2025)", y_te, p_hier, t_hier))
    preds_map["Hier-2L"] = p_hier

    # --- STAGE (b): Partial-Loss Regression (5-fold CV over all partially payable events) ---
    partial_mask = y == 1
    X_part = X[partial_mask]
    y_part = losses[partial_mask]

    reg_factories: list[tuple[str, object]] = [
        ("Ridge (Scaled)", Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=10.0))])),
        ("Random Forest Reg", RandomForestRegressor(n_estimators=150, max_depth=8, random_state=seed, n_jobs=2)),
        ("Extra Trees Reg", ExtraTreesRegressor(n_estimators=150, max_depth=10, random_state=seed, n_jobs=2)),
        ("XGBoost Reg", xgb.XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=seed, n_jobs=2)),
        ("LightGBM Reg", lgb.LGBMRegressor(n_estimators=120, num_leaves=15, min_child_samples=5, learning_rate=0.05, random_state=seed, n_jobs=2, verbose=-1)),
        (
            "CatBoost Reg",
            CatBoostRegressor(
                iterations=180, learning_rate=0.05, depth=4, random_seed=seed, thread_count=2, allow_writing_files=False, verbose=False
            ),
        ),
    ]
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    stage_b_rows: list[StageBRegressorRow] = []
    best_reg_oof: tuple[str, np.ndarray] = ("", np.array([]))
    best_rmse = float("inf")

    for name, reg in reg_factories:
        t0 = time.perf_counter()
        oof = np.zeros_like(y_part)
        for tr_i, va_i in kf.split(X_part):
            from sklearn.base import clone

            m = clone(reg).fit(X_part[tr_i], y_part[tr_i])
            oof[va_i] = np.clip(m.predict(X_part[va_i]), LOSSES_LB, LOSSES_UB)
        dt = time.perf_counter() - t0
        mae = float(mean_absolute_error(y_part, oof))
        rmse = float(np.sqrt(mean_squared_error(y_part, oof)))
        r2 = float(r2_score(y_part, oof))
        stage_b_rows.append(StageBRegressorRow(name, mae, rmse, r2, dt))
        if rmse < best_rmse:
            best_rmse = rmse
            best_reg_oof = (name, oof)

    # --- END-TO-END HYBRID BASIS RISK ON TEST SET (best Stage-A + Stage-B regressor trained ONLY on X_tr partial) ---
    best_a = max(stage_a_rows, key=lambda r: r.macro_f1)
    best_key_map = {
        "RF (Balanced Subsample)": "RF",
        "XGBoost 3-Class (Weighted)": "XGB-3C",
        "LightGBM 3-Class (Weighted)": "LGBM-3C",
        "CatBoost 3-Class (SqrtBal)": "Cat-3C",
        "Hierarchical 2-Level (Men 2025)": "Hier-2L",
    }
    best_a_pred = preds_map[best_key_map[best_a.model_name]]

    # Train best Stage-B regressor exclusively on training partial events (zero leakage!)
    tr_part_mask = y_tr == 1
    best_reg_name = best_reg_oof[0]
    best_reg_template = dict(reg_factories)[best_reg_name]
    from sklearn.base import clone

    e2e_reg = clone(best_reg_template).fit(X_tr[tr_part_mask], l_tr[tr_part_mask])

    pred_payout = np.zeros(len(y_te), dtype=float)
    pred_payout[best_a_pred == 2] = MAX_PAYOUT
    if np.any(best_a_pred == 1):
        pred_loss_part = np.clip(e2e_reg.predict(X_te[best_a_pred == 1]), LOSSES_LB, LOSSES_UB)
        pred_payout[best_a_pred == 1] = pred_loss_part - LOSSES_LB

    actual_payout = true_parametric_payout(l_te)
    total_basis_risk_hybrid = float(np.sum(np.abs(actual_payout - pred_payout)))
    total_basis_risk_zero = float(np.sum(actual_payout))  # no-model baseline
    # Compare against simple single-circle trigger baseline (dist_r1 <= r* & mws_r1 >= v* tuned on train)
    best_circle_br = total_basis_risk_zero
    best_circle_params = (0.5, 64.0)
    tr_actual_p = true_parametric_payout(l_tr)
    d1_tr, w1_tr = X_tr[:, feature_cols.index("dist_r1")], X_tr[:, feature_cols.index("mws_r1")]
    for r_deg in (0.4, 0.6, 0.8, 1.0):
        for w_kt in (64.0, 83.0, 96.0):
            circ_p = np.where((d1_tr <= r_deg) & (w1_tr >= w_kt), MAX_PAYOUT, 0.0)
            br = float(np.sum(np.abs(tr_actual_p - circ_p)))
            if br < best_circle_br:
                best_circle_br = br
                best_circle_params = (r_deg, w_kt)
    d1_te, w1_te = X_te[:, feature_cols.index("dist_r1")], X_te[:, feature_cols.index("mws_r1")]
    circle_te_payout = np.where(
        (d1_te <= best_circle_params[0]) & (w1_te >= best_circle_params[1]), MAX_PAYOUT, 0.0
    )
    circle_basis_risk = float(np.sum(np.abs(actual_payout - circle_te_payout)))

    summary = {
        "n_events_total": float(len(df_merged)),
        "n_test_events": float(len(y_te)),
        "best_stage_a_model": best_a.model_name,
        "best_stage_a_macro_f1": best_a.macro_f1,
        "best_stage_b_model": best_reg_name,
        "best_stage_b_cv_rmse": best_rmse,
        "test_total_actual_payout_usd": total_basis_risk_zero,
        "test_circle_basis_risk_usd": circle_basis_risk,
        "test_hybrid_basis_risk_usd": total_basis_risk_hybrid,
        "basis_risk_reduction_vs_circle_pct": float(
            100.0 * (circle_basis_risk - total_basis_risk_hybrid) / max(1.0, circle_basis_risk)
        ),
    }

    # --- FIGURES (300 DPI) ---
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8))
    ypos = np.arange(len(stage_a_rows))
    axes[0].barh(ypos - 0.18, [r.macro_f1 for r in stage_a_rows], height=0.34, color=PALETTE[0], label="Macro F1")
    axes[0].barh(ypos + 0.18, [r.f1_c1 for r in stage_a_rows], height=0.34, color=PALETTE[2], label="Partial Class (1) F1")
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels([r.model_name for r in stage_a_rows], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("Score (Test Set, n=43,047)")
    axes[0].set_title("(a) Stage (a): 3-Class Hurricane Classification")
    axes[0].legend(fontsize=7.8, loc="lower right")

    cm = confusion_matrix(y_te, best_a_pred, labels=[0, 1, 2])
    im = axes[1].imshow(np.log1p(cm), cmap="Blues")
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=9, fontweight="bold")
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_yticks([0, 1, 2])
    axes[1].set_xticklabels(["Non-pay (0)", "Partial (1)", "Full (2)"], fontsize=8)
    axes[1].set_yticklabels(["Non-pay (0)", "Partial (1)", "Full (2)"], fontsize=8)
    axes[1].set_xlabel("Predicted Class")
    axes[1].set_ylabel("True Class")
    axes[1].set_title(f"(b) Confusion Matrix ({best_a.model_name})")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="log(1 + count)")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_stage_a_classification.png")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.7))
    axes[0].scatter(y_part / 1e3, best_reg_oof[1] / 1e3, alpha=0.75, s=26, color=PALETTE[0], edgecolors="#111827", lw=0.4)
    axes[0].plot([15, 115], [15, 115], ls="--", color=PALETTE[1], lw=1.6, label="Perfect prediction")
    axes[0].set_xlabel("Actual Partial Loss ($k USD)")
    axes[0].set_ylabel("5-Fold OOF Predicted Loss ($k USD)")
    axes[0].set_title(f"(a) Stage (b): {best_reg_name} (RMSE=${best_rmse/1e3:.1f}k)")
    axes[0].legend(fontsize=8)

    br_labels = ["No Trigger\n(Uninsured)", "Cat-in-a-Circle\n(Binary Baseline)", "Hybrid ML\n(Stage A + B)"]
    br_vals = [total_basis_risk_zero / 1e6, circle_basis_risk / 1e6, total_basis_risk_hybrid / 1e6]
    bars = axes[1].bar(br_labels, br_vals, color=[PALETTE[7], PALETTE[3], PALETTE[2]], width=0.52)
    for b, v in zip(bars, br_vals, strict=True):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(br_vals) * 0.025, f"${v:.2f}M", ha="center", fontsize=8.8, fontweight="bold")
    axes[1].set_ylabel("Total Test Basis Risk ($M USD)")
    axes[1].set_ylim(0, max(br_vals) * 1.18)
    axes[1].set_title("(b) End-to-End Test Basis Risk Comparison")
    fig.tight_layout()
    save_figure(fig, figures_dir / "fig2_stage_b_basis_risk.png")

    return stage_a_rows, stage_b_rows, summary
