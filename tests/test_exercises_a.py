"""Offline unit tests for Companion A exercises (Block A1+)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from shared.algorithms.ensembles.bias_variance import decompose_bias_variance
from shared.algorithms.ensembles.builders import build_ensemble_suite


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_topic_01_ensemble_intro(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "01" / "ensemble-intro" / "src" / "experiments.py", "exp_01")

    # Fast smoke check of bias-variance decomposition
    bv = decompose_bias_variance(
        mod._poly_factory,
        [1, 5],
        mod.true_nonlinear_signal,
        n_train=40,
        n_test=60,
        n_trials=12,
        seed=42,
    )
    assert len(bv) == 2
    assert bv[0].bias_sq > bv[1].bias_sq

    # Full activities smoke test into tmp_path
    reg_rows, div_rows = mod.run_activity_2_bagging_boosting_diversity(tmp_path, seed=42)
    assert len(reg_rows) == 4
    assert reg_rows[1].test_rmse < reg_rows[0].test_rmse  # Bagging improves over single deep tree
    assert len(div_rows) == 6
    assert (tmp_path / "act2_bagging_vs_boosting.png").exists()
    assert (tmp_path / "act2_model_diversity_moons.png").exists()

    suite = build_ensemble_suite(seed=42)
    assert {"Hard Voting", "Soft Voting", "Weighted Soft Voting", "Stacking (LR meta)"} <= set(suite.keys())


def test_topic_02_bagging_rf_et(tmp_path: Path) -> None:
    import numpy as np
    from sklearn.datasets import make_classification

    from shared.algorithms.ensembles.bagging import (
        bootstrap_percentile_ci,
        fit_rf_with_oob_early_stopping,
    )

    rng = np.random.default_rng(42)
    sample = rng.normal(loc=50.0, scale=10.0, size=60)
    ci, dist = bootstrap_percentile_ci(
        sample, lambda a: float(np.mean(a)), name="Mean", true_value=50.0, n_resamples=300, seed=42
    )
    assert len(dist) == 300
    assert ci.ci_low < ci.ci_high

    X, y = make_classification(n_samples=200, n_features=12, n_informative=6, random_state=42)
    rf, hist, stopped = fit_rf_with_oob_early_stopping(
        X[:140], y[:140], X[140:], y[140:], min_trees=15, max_trees=45, step=5, patience=3, seed=42
    )
    assert rf.n_estimators >= 15
    assert len(hist) >= 1 and stopped <= 45


def test_topic_02c_customer_classification_pipeline(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    if str(root / "02c" / "customer-classification") not in sys.path:
        sys.path.insert(0, str(root / "02c" / "customer-classification"))
    mod = _load_module(root / "02c" / "customer-classification" / "src" / "pipeline.py", "pipe_02c")
    opt_mod = _load_module(root / "02c" / "customer-classification" / "src" / "optimization.py", "opt_02c")

    rng = np.random.default_rng(42)
    n = 300
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    # Construct correlated AAP KPI (approx 20% negative)
    kpi = 180.0 + 140.0 * f0 - 90.0 * f1 + rng.normal(0.0, 120.0, size=n)
    data = {f"feat_{i}": rng.normal(size=n) for i in range(10)}
    data["feat_0"] = f0
    data["feat_1"] = f1
    data["SINCO"] = 1
    data["PrimaTotalPoliza"] = 500.0
    data["BMA_pol"] = kpi
    data["BMA_corregido"] = kpi
    df = pd.DataFrame(data)

    split = mod.prepare_insurance_split(df, seed=42)
    assert "PrimaTotalPoliza" not in split.X_train.columns
    assert "BMA_corregido" not in split.X_train.columns
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == n

    feats = mod.select_union_features(split, min_importance=0.05, seed=42)
    assert len(feats) >= 2
    rows = mod.run_customer_classification_benchmark(split, feats, tmp_path, seed=42, fast_mode=True)
    assert len(rows) == 12
    assert (tmp_path / "fig1_profit_and_roc.png").exists()
    assert (tmp_path / "fig2_omission_profit_curve.png").exists()

    opt_rows, fi_rows = opt_mod.run_top_models_optimization(
        split, feats, tmp_path, baseline_rows=rows, seed=42, fast_mode=True
    )
    assert len(opt_rows) == 8
    assert len(fi_rows) == len(feats)
    assert (tmp_path / "fig3_model_optimization.png").exists()

    ine_var, ine_abl = opt_mod.run_ine_pca_extension(
        split, feats, tmp_path, variance_threshold=0.80, seed=42, fast_mode=True
    )
    assert len(ine_var) >= 2 and len(ine_abl) == 6
    assert (tmp_path / "fig4_ine_pca_analysis.png").exists()
    assert (tmp_path / "fig5_union_venn_ine_pca.png").exists()


def test_topic_03_boosting_methods(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "03" / "boosting-methods" / "src" / "experiments.py", "exp_03")

    clf_res, reg_res = mod.run_activity_8_boosting_suite(tmp_path, seed=42, fast_mode=True)
    assert len(clf_res) == 6 and len(reg_res) == 6
    opt_rows = mod.run_activity_9_boosting_optimization(tmp_path, seed=42, fast_mode=True)
    assert len(opt_rows) == 5
    adv = mod.run_activity_10_xgboost_advanced(tmp_path, seed=42, fast_mode=True)
    assert adv["categorical"][1]["ubj_reload_exact"] is True
    assert (tmp_path / "act8_boosting_comparison.png").exists()
    assert (tmp_path / "act9_boosting_optimization.png").exists()
    assert (tmp_path / "act10_xgboost_advanced.png").exists()


def test_topic_03c_hurricane_losses_pipeline(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "03c" / "losses-prediction" / "src" / "pipeline.py", "pipe_03c")

    rng = np.random.default_rng(42)
    n_events = 180
    ev_rows = []
    loss_rows = []
    for code in range(n_events):
        is_hit = code < 30
        base_d = rng.uniform(0.05, 0.35) if is_hit else rng.uniform(2.0, 8.0)
        base_w = rng.uniform(95.0, 145.0) if is_hit else rng.uniform(35.0, 75.0)
        for step in range(4):
            ev_rows.append(
                {
                    "code": code,
                    "x": mod.X_POI + base_d + 0.1 * step,
                    "y": mod.Y_POI + 0.05 * step,
                    "mslp": 940.0 if is_hit else 1002.0,
                    "mws": max(20.0, base_w - 3.0 * step),
                    "rmw": 35.0,
                }
            )
        if code < 10:
            loss_rows.append({"event_name": code, "losses_total": float(rng.uniform(130_000, 260_000))})
        elif code < 30:
            loss_rows.append({"event_name": code, "losses_total": float(rng.uniform(20_000, 105_000))})

    merged = mod.build_event_feature_table(pd.DataFrame(ev_rows), pd.DataFrame(loss_rows), n_closest=5)
    assert len(merged) == n_events
    stage_a, stage_b, summary = mod.run_hurricane_hybrid_benchmark(merged, tmp_path, seed=42, fast_mode=True)
    assert len(stage_a) == 5 and len(stage_b) == 6
    assert summary["test_hybrid_basis_risk_usd"] >= 0.0
    assert (tmp_path / "fig1_stage_a_classification.png").exists()
    assert (tmp_path / "fig2_stage_b_basis_risk.png").exists()


def test_topic_03d_dynamic_pricing_pwl_milp(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "03d" / "dynamic-pricing" / "src" / "pricing.py", "price_03d")

    metrics, rows = mod.run_dynamic_pricing_benchmark(tmp_path, seed=42, fast_mode=True)
    assert metrics["xgb_r2"] > metrics["linear_r2"]
    assert len(rows) == 8  # 2 horizons x (QP + PSO + 2 PWL-MILP grids)
    assert (tmp_path / "fig1_pricing_pwl_comparison.png").exists()


def test_topic_08a_ts_preprocessing(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "08a" / "ts-preprocessing" / "src" / "preprocessing.py", "prep_08a")

    rng = np.random.default_rng(42)
    dates = pd.date_range("2014-01-02", "2015-12-31", freq="B")
    # Drop a few days to simulate market holidays
    trading_dates = dates.delete([10, 50, 120, 200])
    n = len(trading_dates)
    g_df = pd.DataFrame({"Date": trading_dates.strftime("%Y-%m-%d"), "Close": 500.0 + np.cumsum(rng.normal(0.3, 3.0, n))})
    ma_df = pd.DataFrame(
        {
            "date": trading_dates.strftime("%Y-%m-%d"),
            "AAPL": 80.0 + np.cumsum(rng.normal(0.05, 0.8, n)),
            "MSFT": 40.0 + np.cumsum(rng.normal(0.04, 0.4, n)),
        }
    )
    sp_df = pd.DataFrame({"date": trading_dates.strftime("%Y-%m-%d"), "SP500": 1800.0 + np.cumsum(rng.normal(0.4, 8.0, n))})

    rows, meta = mod.run_ts_preprocessing_pipeline(g_df, ma_df, sp_df, tmp_path)
    assert len(rows) == 4
    assert meta["market_holidays_filled"] == 4
    assert (tmp_path / "fig1_normalized_growth_volatility.png").exists()
    assert (tmp_path / "fig2_resampling_frequency.png").exists()


def test_topic_08b_tsa_exp_smoothing(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "08b" / "tsa-exp-smoothing" / "src" / "smoothing.py", "smooth_08b")

    rng = np.random.default_rng(42)
    months = pd.date_range("1950-01-01", periods=72, freq="MS")
    t = np.arange(72, dtype=float)
    seasonal = 1.0 + 0.25 * np.sin(2.0 * np.pi * t / 12.0)
    air_df = pd.DataFrame({"date": months, "value": (120.0 + 2.5 * t) * seasonal + rng.normal(0.0, 2.0, 72)})
    river_df = pd.DataFrame({"Temp": 18.0 + np.sin(np.linspace(0, 8, 60)) + rng.normal(0.0, 0.3, 60)})

    act14, act15 = mod.run_tsa_101_and_smoothing(air_df, river_df, tmp_path, horizon=12)
    assert len(act14) == 5 and len(act15) == 8
    hw_mul = next(r for r in act15 if r["method"] == "Holt-Winters Multiplicative")
    ses_mle = next(r for r in act15 if r["method"] == "SES (MLE optimal)")
    assert float(hw_mul["MAPE"]) < float(ses_mle["MAPE"])
    assert (tmp_path / "fig1_classical_decomposition.png").exists()
    assert (tmp_path / "fig2_exp_smoothing_forecasts.png").exists()


def test_topic_08c_tsa_arima_sarimax(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    from shared.algorithms.timeseries.diagnostics import compute_ts_accuracy, run_adf_test

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "08c" / "tsa-arima-sarimax" / "src" / "arima_pipeline.py", "arima_08c")

    rng = np.random.default_rng(42)
    wn = pd.Series(rng.normal(0.0, 1.0, 120))
    adf = run_adf_test(wn, name="white_noise")
    assert adf.is_stationary_5pct is True
    acc = compute_ts_accuracy(np.array([100.0, 200.0]), np.array([110.0, 190.0]))
    assert acc["MAD"] == 10.0 and acc["RMSE"] == 10.0

    months = pd.date_range("1950-01-01", periods=72, freq="MS")
    t = np.arange(72, dtype=float)
    air_df = pd.DataFrame({"date": months, "value": (120.0 + 2.2 * t) * (1.0 + 0.2 * np.sin(2.0 * np.pi * t / 12.0))})

    days = pd.date_range("2025-01-01", periods=120, freq="D")
    tmax = 20.0 + 5.0 * np.sin(2.0 * np.pi * np.arange(120) / 365.0) + rng.normal(0.0, 1.0, 120)
    rain = (rng.random(120) < 0.2).astype(float) * 4.0
    hol = (rng.random(120) < 0.05).astype(float)
    cons = 120.0 + 0.8 * tmax - 1.5 * rain + 5.0 * np.sin(2.0 * np.pi * np.arange(120) / 7.0) + rng.normal(0.0, 3.0, 120)
    meter_df = pd.DataFrame({"date": days, "consumption": cons, "temp_max": tmax, "rain": rain, "holiday": hol})

    adf_res, sarima_cands, bench = mod.run_arima_sarimax_study(
        air_df, meter_df, tmp_path, air_horizon=12, meter_horizon=7
    )
    assert len(adf_res) == 5
    assert len(sarima_cands) >= 1
    assert len(bench) == 6
    assert (tmp_path / "fig1_stationarity_acf_pacf.png").exists()
    assert (tmp_path / "fig2_arima_sarimax_forecasts.png").exists()


def test_topic_08d_aquawise_benchmark(tmp_path: Path) -> None:
    import numpy as np
    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    mod = _load_module(root / "08d" / "aquawise-forecasting" / "src" / "benchmark.py", "aqua_08d")

    rng = np.random.default_rng(42)
    n = 160
    days = pd.date_range("2025-01-01", periods=n, freq="D")
    dow = (days.dayofweek + 1).to_numpy(dtype=float)
    tmin = 12.0 + 4.0 * np.sin(2.0 * np.pi * np.arange(n) / 180.0) + rng.normal(0.0, 1.0, n)
    tmax = tmin + 8.0 + rng.normal(0.0, 1.0, n)
    rain = (rng.random(n) < 0.15).astype(float) * 3.0
    hol = (rng.random(n) < 0.04).astype(float)
    cons = 125.0 + 0.6 * tmax + 6.0 * (dow >= 6) - 1.2 * rain + rng.normal(0.0, 4.0, n)
    meter_df = pd.DataFrame(
        {
            "date": days,
            "consumption": cons,
            "temp_min": tmin,
            "temp_max": tmax,
            "rain": rain,
            "day_week": dow,
            "holiday": hol,
        }
    )

    fdf, cols = mod.build_causal_features(meter_df, max_lag=14)
    assert len(cols) == 30 and len(fdf) == n

    rows = mod.run_aquawise_benchmark(meter_df, tmp_path, seed=42, fast_mode=True)
    assert len(rows) == 7
    assert all(r.mean_rmse > 0.0 for r in rows)
    assert (tmp_path / "fig1_aquawise_benchmark.png").exists()

    ev = mod.render_terminal_evidence(["$ docker run aquawise-forecast:v2", "ok"], tmp_path / "term.png", "Test")
    assert ev.exists()
