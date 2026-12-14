"""Context-aware multi-period dynamic pricing: Linear QP vs. PWL-MILP(XGBoost) vs. PSO Learnheuristic."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xgboost as xgb
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from shared.core.plotting import PALETTE, configure_plot_style, save_figure

P_MIN = 20.0
P_MAX = 80.0


@dataclass(frozen=True)
class PricingBenchmarkRow:
    """Immutable benchmark record comparing pricing strategies on realized nonlinear revenue & speed."""

    horizon_T: int
    inventory_Q: float
    method: str
    grid_M: int
    pred_revenue: float
    true_revenue: float
    true_demand_used: float
    inventory_violation: float
    solve_time_ms: float
    gap_to_oracle_pct: float

    def to_row(self) -> dict[str, float | int | str]:
        return asdict(self)


def true_nonlinear_demand(price: np.ndarray, context: np.ndarray) -> np.ndarray:
    """Ground-truth nonlinear, context-interacting demand with competitor reference-price kink.

    context columns: [income_idx, comp_price, promo_flag, seasonality]
    """
    p = np.asarray(price, dtype=float)
    inc = context[:, 0]
    comp = context[:, 1]
    promo = context[:, 2]
    seas = context[:, 3]

    base = 50.0 + 20.0 * inc + 12.0 * seas
    # Sigmoid competitor reference-price cliff + promotion boost below competitor price
    sigmoid_drop = 1.0 / (1.0 + np.exp(0.22 * (p - comp)))
    promo_boost = promo * 28.0 / (1.0 + np.exp(0.30 * (p - (comp + 4.0))))
    demand = np.maximum(0.0, base * sigmoid_drop + promo_boost)
    return demand


def generate_historical_sales(n_samples: int = 4000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate historical (price, context) -> noisy sales dataset."""
    rng = np.random.default_rng(seed)
    prices = rng.uniform(P_MIN, P_MAX, size=n_samples)
    inc = rng.normal(0.0, 0.8, size=n_samples).clip(-2.0, 2.0)
    comp = rng.uniform(35.0, 65.0, size=n_samples)
    promo = rng.binomial(1, 0.30, size=n_samples).astype(float)
    seas = np.sin(2.0 * np.pi * rng.uniform(0.0, 1.0, size=n_samples))
    ctx = np.column_stack([inc, comp, promo, seas])
    y = np.maximum(0.0, true_nonlinear_demand(prices, ctx) + rng.normal(0.0, 1.8, size=n_samples))
    X = np.column_stack([prices, ctx])
    return X, y


def generate_planning_context(horizon_T: int, seed: int = 100) -> np.ndarray:
    """Generate time-varying context vectors for T future selling periods."""
    rng = np.random.default_rng(seed + horizon_T)
    t = np.arange(horizon_T, dtype=float)
    inc = 0.5 * np.cos(2.0 * np.pi * t / max(12, horizon_T)) + rng.normal(0.0, 0.35, size=horizon_T)
    comp = 48.0 + 10.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.5, size=horizon_T)
    comp = np.clip(comp, 34.0, 68.0)
    promo = (rng.random(horizon_T) < 0.25).astype(float)
    seas = np.sin(2.0 * np.pi * t / 12.0)
    return np.column_stack([inc, comp, promo, seas])


def fit_demand_models(
    X: np.ndarray, y: np.ndarray, seed: int = 42
) -> tuple[LinearRegression, xgb.XGBRegressor, dict[str, float]]:
    """Train both OLS Linear Regression and nonlinear XGBoost demand models."""
    split = int(0.80 * len(X))
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    lin = LinearRegression().fit(X_tr, y_tr)
    xgb_reg = xgb.XGBRegressor(
        n_estimators=220,
        max_depth=5,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.9,
        random_state=seed,
        n_jobs=2,
    ).fit(X_tr, y_tr)

    lin_pred = np.maximum(0.0, lin.predict(X_te))
    xgb_pred = np.maximum(0.0, xgb_reg.predict(X_te))
    metrics = {
        "linear_rmse": float(np.sqrt(mean_squared_error(y_te, lin_pred))),
        "linear_r2": float(r2_score(y_te, lin_pred)),
        "xgb_rmse": float(np.sqrt(mean_squared_error(y_te, xgb_pred))),
        "xgb_r2": float(r2_score(y_te, xgb_pred)),
    }
    return lin, xgb_reg, metrics


def solve_linear_qp(
    lin_model: LinearRegression, context: np.ndarray, inventory_Q: float
) -> tuple[np.ndarray, float, float]:
    """Exact QP solver under linear demand D_t(p_t) = a_t + b * p_t (Juan et al. 2025 baseline)."""
    t0 = time.perf_counter()
    T = len(context)
    b = float(lin_model.coef_[0])  # negative price slope
    a = float(lin_model.intercept_) + context @ lin_model.coef_[1:]

    def neg_rev(p: np.ndarray) -> float:
        d = np.maximum(0.0, a + b * p)
        return -float(np.dot(p, d))

    def inv_constraint(p: np.ndarray) -> float:
        return inventory_Q - float(np.sum(np.maximum(0.0, a + b * p)))

    p0 = np.full(T, 0.5 * (P_MIN + P_MAX))
    res = minimize(
        neg_rev,
        p0,
        method="SLSQP",
        bounds=[(P_MIN, P_MAX)] * T,
        constraints=[{"type": "ineq", "fun": inv_constraint}],
        options={"ftol": 1e-9, "maxiter": 300},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    p_opt = np.clip(res.x, P_MIN, P_MAX)
    pred_rev = float(np.dot(p_opt, np.maximum(0.0, a + b * p_opt)))
    return p_opt, pred_rev, elapsed_ms


def solve_pwl_milp(
    demand_fn,
    context: np.ndarray,
    inventory_Q: float,
    *,
    grid_M: int = 20,
) -> tuple[np.ndarray, float, float]:
    """Optional Proposal: Context-Conditioned PWL/Discretized MILP Linearization via HiGHS.

    For each period t, context c_t is fixed at planning time, collapsing the nonlinear ML model
    D_hat(p_t, c_t) into M exact (price, demand, revenue) nodes selected via binary variables x_{t,m}
    (SOS1 multiple-choice MILP), solved globally to proven optimality by HiGHS.
    """
    t0 = time.perf_counter()
    T = len(context)
    price_grid = np.linspace(P_MIN, P_MAX, grid_M)

    # Batch-evaluate ML model over all T * M (price, context) pairs in a single vectorized call
    p_rep = np.tile(price_grid, T)
    ctx_rep = np.repeat(context, grid_M, axis=0)
    d_flat = np.maximum(0.0, np.asarray(demand_fn(p_rep, ctx_rep), dtype=float))
    r_flat = p_rep * d_flat

    # MILP: max sum r_{t,m} x_{t,m}  s.t.  sum_m x_{t,m} = 1  forall t;  sum_{t,m} d_{t,m} x_{t,m} <= Q
    n_vars = T * grid_M
    c_obj = -r_flat  # milp minimizes
    integrality = np.ones(n_vars, dtype=int)
    bounds = Bounds(lb=np.zeros(n_vars), ub=np.ones(n_vars))

    # Build sparse-like constraint matrix (T equality rows + 1 inventory row)
    A = np.zeros((T + 1, n_vars), dtype=float)
    for t in range(T):
        A[t, t * grid_M : (t + 1) * grid_M] = 1.0
    A[T, :] = d_flat
    lb_c = np.concatenate([np.ones(T), [-np.inf]])
    ub_c = np.concatenate([np.ones(T), [inventory_Q]])

    sol = milp(c=c_obj, integrality=integrality, bounds=bounds, constraints=LinearConstraint(A, lb_c, ub_c))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    x_mat = sol.x.reshape(T, grid_M)
    chosen_idx = np.argmax(x_mat, axis=1)
    p_opt = price_grid[chosen_idx]
    pred_rev = float(-sol.fun)
    return p_opt, pred_rev, elapsed_ms


def solve_pso_learnheuristic(
    xgb_model: xgb.XGBRegressor,
    context: np.ndarray,
    inventory_Q: float,
    *,
    n_particles: int = 35,
    n_iters: int = 50,
    seed: int = 42,
) -> tuple[np.ndarray, float, float]:
    """Learnheuristic baseline (Juan et al., 2025): PSO with XGBoost demand + feasibility repair."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    T = len(context)

    pos = rng.uniform(P_MIN, P_MAX, size=(n_particles, T))
    vel = rng.uniform(-4.0, 4.0, size=(n_particles, T))

    def eval_swarm(positions: np.ndarray) -> np.ndarray:
        n_p = positions.shape[0]
        X_batch = np.column_stack([positions.ravel(), np.tile(context, (n_p, 1))])
        d_mat = np.maximum(0.0, xgb_model.predict(X_batch)).reshape(n_p, T)
        rev = np.sum(positions * d_mat, axis=1)
        excess = np.maximum(0.0, np.sum(d_mat, axis=1) - inventory_Q)
        return rev - 120.0 * excess  # penalty for inventory violation

    pbest_pos = pos.copy()
    pbest_val = eval_swarm(pos)
    gbest_idx = int(np.argmax(pbest_val))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = float(pbest_val[gbest_idx])

    for it in range(n_iters):
        w = 0.72 - 0.32 * (it / max(1, n_iters - 1))
        r1 = rng.random(size=(n_particles, T))
        r2 = rng.random(size=(n_particles, T))
        vel = w * vel + 1.5 * r1 * (pbest_pos - pos) + 1.5 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, P_MIN, P_MAX)
        vals = eval_swarm(pos)
        improved = vals > pbest_val
        pbest_pos[improved] = pos[improved]
        pbest_val[improved] = vals[improved]
        idx = int(np.argmax(pbest_val))
        if pbest_val[idx] > gbest_val:
            gbest_val = float(pbest_val[idx])
            gbest_pos = pbest_pos[idx].copy()

    # Deterministic repair: nudge prices up slightly if predicted demand slightly exceeds Q
    p_opt = gbest_pos.copy()
    for _ in range(30):
        d_pred = np.maximum(0.0, xgb_model.predict(np.column_stack([p_opt, context])))
        if float(np.sum(d_pred)) <= inventory_Q:
            break
        p_opt = np.clip(p_opt + 0.5, P_MIN, P_MAX)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    d_final = np.maximum(0.0, xgb_model.predict(np.column_stack([p_opt, context])))
    pred_rev = float(np.dot(p_opt, d_final))
    return p_opt, pred_rev, elapsed_ms


def _realized_revenue(prices: np.ndarray, context: np.ndarray, inventory_Q: float) -> tuple[float, float, float]:
    """Evaluate pricing policy on true nonlinear demand, capping sales at available inventory Q."""
    d_true = true_nonlinear_demand(prices, context)
    total_d = float(np.sum(d_true))
    violation = max(0.0, total_d - inventory_Q)
    if total_d <= inventory_Q:
        return float(np.dot(prices, d_true)), total_d, 0.0
    # Proportional stockout rationing if inventory exhausted before horizon end
    sold = d_true * (inventory_Q / total_d)
    return float(np.dot(prices, sold)), inventory_Q, violation


def run_dynamic_pricing_benchmark(
    figures_dir: Path, *, seed: int = 42, fast_mode: bool = False
) -> tuple[dict[str, float], list[PricingBenchmarkRow]]:
    """Run complete benchmark across horizons T in {12, 24, 48} and grid sizes M."""
    X_hist, y_hist = generate_historical_sales(n_samples=1200 if fast_mode else 4000, seed=seed)
    lin_model, xgb_model, model_metrics = fit_demand_models(X_hist, y_hist, seed=seed)

    def xgb_fn(p: np.ndarray, ctx: np.ndarray) -> np.ndarray:
        return xgb_model.predict(np.column_stack([p, ctx]))

    horizons = [12, 24] if fast_mode else [12, 24, 48]
    rows: list[PricingBenchmarkRow] = []

    for T in horizons:
        ctx = generate_planning_context(T, seed=seed + 50)
        # Tight inventory (~72% of mid-price demand) so multi-period coupling is active
        mid_demand = float(np.sum(true_nonlinear_demand(np.full(T, 45.0), ctx)))
        Q = 0.72 * mid_demand

        # Near-exact Oracle (PWL-MILP with true nonlinear demand, M=60)
        p_or, _, _ = solve_pwl_milp(true_nonlinear_demand, ctx, Q, grid_M=60)
        oracle_rev, _, _ = _realized_revenue(p_or, ctx, Q)

        # 1. Exact Linear QP (Juan et al. baseline)
        p_lin, pred_lin, ms_lin = solve_linear_qp(lin_model, ctx, Q)
        rev_lin, d_lin, viol_lin = _realized_revenue(p_lin, ctx, Q)
        rows.append(
            PricingBenchmarkRow(
                T, Q, "Exact Linear QP (OLS)", 0, pred_lin, rev_lin, d_lin, viol_lin, ms_lin,
                100.0 * (oracle_rev - rev_lin) / oracle_rev,
            )
        )

        # 2. PSO + XGBoost Learnheuristic (Juan et al. 2025)
        p_pso, pred_pso, ms_pso = solve_pso_learnheuristic(
            xgb_model, ctx, Q, n_particles=20 if fast_mode else 35, n_iters=25 if fast_mode else 50, seed=seed
        )
        rev_pso, d_pso, viol_pso = _realized_revenue(p_pso, ctx, Q)
        rows.append(
            PricingBenchmarkRow(
                T, Q, "Learnheuristic (PSO+XGB)", 0, pred_pso, rev_pso, d_pso, viol_pso, ms_pso,
                100.0 * (oracle_rev - rev_pso) / oracle_rev,
            )
        )

        # 3. Proposed PWL-MILP Linearization of XGBoost (M = 10, 20, 40)
        grid_sizes = (15, 30) if fast_mode else (10, 20, 40)
        for M in grid_sizes:
            p_milp, pred_milp, ms_milp = solve_pwl_milp(xgb_fn, ctx, Q, grid_M=M)
            rev_milp, d_milp, viol_milp = _realized_revenue(p_milp, ctx, Q)
            rows.append(
                PricingBenchmarkRow(
                    T, Q, f"PWL-MILP(XGB, M={M})", M, pred_milp, rev_milp, d_milp, viol_milp, ms_milp,
                    100.0 * (oracle_rev - rev_milp) / oracle_rev,
                )
            )

    # Figure 1: Demand curve linearization illustration + Revenue vs Runtime scaling
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8))
    p_grid = np.linspace(P_MIN, P_MAX, 120)
    demo_ctx = np.tile(np.array([[0.3, 50.0, 1.0, 0.5]]), (len(p_grid), 1))
    d_true_c = true_nonlinear_demand(p_grid, demo_ctx)
    d_lin_c = np.maximum(0.0, lin_model.predict(np.column_stack([p_grid, demo_ctx])))
    d_xgb_c = np.maximum(0.0, xgb_model.predict(np.column_stack([p_grid, demo_ctx])))
    p_kn = np.linspace(P_MIN, P_MAX, 12)
    d_kn = np.maximum(0.0, xgb_model.predict(np.column_stack([p_kn, demo_ctx[:12]])))

    axes[0].plot(p_grid, p_grid * d_true_c, color="#111827", lw=2.2, label="True Nonlinear Revenue")
    axes[0].plot(p_grid, p_grid * d_lin_c, ls="--", color=PALETTE[1], lw=1.8, label="Linear OLS Approx.")
    axes[0].plot(p_grid, p_grid * d_xgb_c, color=PALETTE[0], lw=1.8, alpha=0.85, label="XGBoost Prediction")
    axes[0].plot(p_kn, p_kn * d_kn, marker="o", ms=4, color=PALETTE[2], lw=1.5, label="PWL-MILP Grid (M=12)")
    axes[0].axvline(50.0, color=PALETTE[7], ls=":", lw=1.2, label="Competitor price ($50)")
    axes[0].set_xlabel("Price ($)")
    axes[0].set_ylabel("Single-Period Revenue ($)")
    axes[0].set_title("(a) Context-Conditioned Revenue Curve & PWL Grid")
    axes[0].legend(fontsize=7.3, loc="lower left")

    # (b) Gap to Oracle (%) and Runtime (ms) for T=24 (or largest available)
    t_show = max(horizons)
    sub = [r for r in rows if r.horizon_T == t_show]
    y_pos = np.arange(len(sub))
    colors = [PALETTE[1], PALETTE[3]] + [PALETTE[2]] * (len(sub) - 2)
    axes[1].barh(y_pos, [r.gap_to_oracle_pct for r in sub], color=colors, alpha=0.88)
    for i, r in enumerate(sub):
        axes[1].text(r.gap_to_oracle_pct + 0.25, i, f"{r.gap_to_oracle_pct:.2f}% ({r.solve_time_ms:.1f}ms)", va="center", fontsize=8)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([r.method for r in sub], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(r.gap_to_oracle_pct for r in sub) * 1.45)
    axes[1].set_xlabel(f"Gap to Nonlinear Oracle (%) — Lower is Better (T={t_show})")
    axes[1].set_title(f"(b) Revenue Gap & Solve Time Comparison (T={t_show})")

    fig.tight_layout()
    save_figure(fig, figures_dir / "fig1_pricing_pwl_comparison.png")
    return model_metrics, rows
