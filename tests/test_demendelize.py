"""Comprehensive unit test suite (8 tests) for demendelize v0.2.0."""

import numpy as np
from scipy.optimize import minimize
from demendelize import (
    DeMendelizer,
    __version__,
    analytical_paired_se_and_test,
    estimate_panel_paired_correlation,
    paired_delong_roc_test,
    reconstruct_orthogonal_joint_model,
)


def _fit_logistic_1d(x: np.ndarray, y: np.ndarray) -> float:
    """Fast Newton-Raphson 1-predictor logistic regression slope."""
    b0 = np.log(np.clip(y.mean(), 1e-5, 1 - 1e-5) / (1.0 - np.clip(y.mean(), 1e-5, 1 - 1e-5)))
    theta = np.array([b0, 0.0], dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(8):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ theta, -25.0, 25.0)))
        w = p * (1.0 - p)
        grad = X.T @ (y - p)
        hess = -(X.T * w) @ X
        step = np.linalg.solve(hess, grad)
        theta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return float(theta[1])


def _fit_cox_breslow_1d(x: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """1-predictor Cox proportional-hazards partial-likelihood MLE (sorted descending time)."""
    order = np.argsort(-time)
    xs = x[order]
    ds = event[order]

    def neg_pl(beta_arr: np.ndarray) -> tuple[float, np.ndarray]:
        b = float(beta_arr[0])
        eb = np.exp(np.clip(b * xs, -25.0, 25.0))
        S0 = np.cumsum(eb)
        S1 = np.cumsum(eb * xs)
        ll = np.sum(ds * (b * xs - np.log(S0)))
        grad = np.sum(ds * (xs - S1 / S0))
        return -float(ll), np.array([-float(grad)])

    res = minimize(neg_pl, x0=np.array([0.0]), jac=True, method="BFGS")
    return float(res.x[0])


def test_theorem1_orthogonal_joint_dominance_and_identity() -> None:
    assert __version__ == "0.2.0"
    rng = np.random.default_rng(42)
    n = 30000
    r2 = 0.40
    g = rng.normal(0, 1.0, n)
    p_adj_true = rng.normal(0, 1.0, n)
    p = np.sqrt(r2) * g + np.sqrt(1.0 - r2) * p_adj_true
    y = 0.20 * p + rng.normal(0, 1.0, n)

    dm = DeMendelizer(mode="cis_only")
    p_adj = dm.fit_transform(p, g)

    z_u = float(np.corrcoef(p, y)[0, 1] * np.sqrt(n))
    z_a = float(np.corrcoef(p_adj, y)[0, 1] * np.sqrt(n))
    z_g = float(np.corrcoef(g, y)[0, 1] * np.sqrt(n))

    df = reconstruct_orthogonal_joint_model([z_u], [z_a], [z_g], [dm.r2_train_])
    assert abs(df["z_unadj_observed"].iloc[0] - df["z_unadj_orthogonal_recon"].iloc[0]) < 0.05
    assert bool(df["demendel_loses_signal_vs_unadj"].iloc[0]) is True
    assert bool(df["joint_improves_aic_vs_demendel"].iloc[0]) is True
    assert df["chi2_joint_2df"].iloc[0] >= df["chi2_unadj_1df"].iloc[0] - 0.5
    assert df["chi2_joint_2df"].iloc[0] > df["chi2_demendel_1df"].iloc[0] + 100.0


def test_theorem2_analytical_paired_se_matches_empirical_covariance() -> None:
    rng = np.random.default_rng(7)
    r2 = 0.36  # sqrt(1 - r2) = 0.80
    n = 2000
    b_u_list, b_a_list = [], []
    for _ in range(400):
        g = rng.normal(0, 1.0, n)
        e = rng.normal(0, 1.0, n)
        p = np.sqrt(r2) * g + np.sqrt(1.0 - r2) * e
        y = 0.15 * e + rng.normal(0, 1.0, n)
        p_adj = DeMendelizer(mode="cis_only").fit_transform(p, g)
        b_u_list.append(np.cov(p, y, ddof=1)[0, 1] / np.var(p, ddof=1))
        b_a_list.append(np.cov(p_adj, y, ddof=1)[0, 1] / np.var(p_adj, ddof=1))

    emp_se_diff = float(np.std(np.array(b_a_list) - np.array(b_u_list), ddof=1))
    se_u = float(np.std(b_u_list, ddof=1))
    se_a = float(np.std(b_a_list, ddof=1))
    res = analytical_paired_se_and_test([0.12], [se_u], [0.15], [se_a], [r2])
    assert abs(res["se_paired"].iloc[0] - emp_se_diff) / emp_se_diff < 0.08
    assert res["se_inflation_ratio"].iloc[0] > 2.1


def test_theorem2_nonlinear_logistic_and_cox_survival() -> None:
    """Verify Theorem 2 closed-form r = sqrt(1 - R^2_G) on binary Logistic and Cox PH regressions."""
    rng = np.random.default_rng(2026)
    r2 = 0.40  # analytical r = sqrt(0.60) = 0.7746
    n = 2500
    bu_log, ba_log, bu_cox, ba_cox = [], [], [], []
    for _ in range(200):
        g = rng.normal(0, 1.0, n)
        e = rng.normal(0, 1.0, n)
        p = np.sqrt(r2) * g + np.sqrt(1.0 - r2) * e
        p_adj = DeMendelizer(mode="cis_only").fit_transform(p, g)

        # Binary incident outcome (~8% prevalence, OR ~ 1.28)
        prob = 1.0 / (1.0 + np.exp(-(-2.45 + 0.25 * e)))
        y_bin = rng.binomial(1, prob)
        bu_log.append(_fit_logistic_1d(p, y_bin))
        ba_log.append(_fit_logistic_1d(p_adj, y_bin))

        # Censored survival outcome (~10% events, HR ~ 1.25)
        surv_t = rng.exponential(scale=np.exp(-0.22 * e))
        cens_t = rng.exponential(scale=9.0)
        t_obs = np.minimum(surv_t, cens_t)
        ev = (surv_t <= cens_t).astype(float)
        bu_cox.append(_fit_cox_breslow_1d(p, t_obs, ev))
        ba_cox.append(_fit_cox_breslow_1d(p_adj, t_obs, ev))

    for bu, ba in [(np.array(bu_log), np.array(ba_log)), (np.array(bu_cox), np.array(ba_cox))]:
        emp_r = float(np.corrcoef(bu, ba)[0, 1])
        emp_se_d = float(np.std(ba - bu, ddof=1))
        res = analytical_paired_se_and_test([float(bu.mean())], [float(bu.std(ddof=1))], [float(ba.mean())], [float(ba.std(ddof=1))], [r2])
        assert abs(emp_r - np.sqrt(1.0 - r2)) < 0.06
        assert abs(res["se_paired"].iloc[0] - emp_se_d) / emp_se_d < 0.09


def test_theorem3_separate_cis_trans_eliminates_pleiotropy_leverage() -> None:
    rng = np.random.default_rng(123)
    n = 40000
    s_cis = rng.normal(0, np.sqrt(0.50), n)
    s_trans = rng.normal(0, np.sqrt(0.05), n)
    p = 1.0 * s_cis + 0.03 * s_trans + rng.normal(0, np.sqrt(1.0 - 0.50 - 0.0009 * 0.05), n)
    y = 1.0 * s_trans + rng.normal(0, np.sqrt(0.95), n)

    r_scalar = DeMendelizer(mode="scalar_combined").fit_transform(p, s_cis, s_trans)
    r_sep = DeMendelizer(mode="separate_cis_trans").fit_transform(p, s_cis, s_trans)

    z_scalar = float(np.corrcoef(r_scalar, y)[0, 1] * np.sqrt(n))
    z_sep = float(np.corrcoef(r_sep, y)[0, 1] * np.sqrt(n))
    assert z_scalar < -10.0
    assert abs(z_sep) < 2.0


def test_paired_delong_roc_matches_empirical_monte_carlo() -> None:
    rng = np.random.default_rng(314)
    n = 3000
    deltas, se_paired_est, r_est = [], [], []
    for _ in range(180):
        shared = rng.normal(0, 1.0, n)
        s_u = 0.85 * shared + np.sqrt(1.0 - 0.85 ** 2) * rng.normal(0, 1.0, n)
        s_a = 0.85 * shared + np.sqrt(1.0 - 0.85 ** 2) * rng.normal(0, 1.0, n)
        prob = 1.0 / (1.0 + np.exp(-(-2.6 + 0.55 * s_a + 0.15 * s_u)))
        y = rng.binomial(1, prob)
        out = paired_delong_roc_test(y, s_u, s_a)
        deltas.append(out["delta_auc"])
        se_paired_est.append(out["se_paired"])
        r_est.append(out["r_paired_delong"])

    emp_sd = float(np.std(deltas, ddof=1))
    mean_se = float(np.mean(se_paired_est))
    assert abs(mean_se - emp_sd) / emp_sd < 0.10
    assert float(np.mean(r_est)) > 0.65


def test_panel_overlap_correlation_estimator() -> None:
    r2_map = {"P1": 0.36, "P2": 0.36, "P3": 0.36, "P4": 0.36}  # sqrt(1 - r2) = 0.80
    rho = estimate_panel_paired_correlation(["P1", "P2", "P3"], ["P1", "P2", "P4"], r2_map)
    assert abs(rho - (2.0 * 0.80 / 3.0)) < 1e-9


def test_strict_train_test_no_leakage() -> None:
    rng = np.random.default_rng(99)
    g_tr = rng.normal(0, 1, 600)
    p_tr = 0.7 * g_tr + rng.normal(0, 0.7, 600)
    dm = DeMendelizer(mode="cis_only").fit(p_tr, g_tr)
    beta_snap = dm.beta_.copy()
    _ = dm.transform(rng.normal(8.0, 3.0, 100), rng.normal(-4.0, 2.0, 100))
    np.testing.assert_allclose(dm.beta_, beta_snap)


def test_cross_fit_transform_preserves_orthogonality_without_leakage() -> None:
    rng = np.random.default_rng(77)
    n = 2500
    sc = rng.normal(0, 1.0, n)
    st = rng.normal(0, 0.5, n)
    cov = rng.normal(0, 1.0, (n, 2))
    p = 0.6 * sc + 0.1 * st + 0.3 * cov[:, 0] + rng.normal(0, 0.8, n)
    oof = DeMendelizer(mode="separate_cis_trans").cross_fit_transform(p, sc, st, covariates=cov, n_splits=5)
    assert abs(float(np.corrcoef(oof, sc)[0, 1])) < 0.03
    assert abs(float(np.corrcoef(oof, st)[0, 1])) < 0.03
