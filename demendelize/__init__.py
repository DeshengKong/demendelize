"""
demendelize (v0.2.0): Closed-form paired summary-statistic inference, orthogonal joint
risk modeling, fast nonparametric paired DeLong ROC testing, and leak-free multi-component
genetic adjustment for quantitative biomarkers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Literal, Mapping
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm, rankdata

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "benjamini_hochberg",
    "analytical_paired_se_and_test",
    "reconstruct_orthogonal_joint_model",
    "paired_delong_roc_test",
    "estimate_panel_paired_correlation",
    "DeMendelizer",
]


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Two-sided Benjamini-Hochberg FDR q-values with NaN safety."""
    p = np.asarray(pvals, dtype=float)
    mask = np.isfinite(p)
    out = np.ones_like(p, dtype=float)
    if not mask.any():
        return out
    pv = p[mask]
    order = np.argsort(pv)
    q = np.minimum.accumulate((pv[order] * len(pv) / np.arange(1, len(pv) + 1))[::-1])[::-1]
    res = np.empty_like(q)
    res[order] = np.clip(q, 0.0, 1.0)
    out[mask] = res
    return out


def analytical_paired_se_and_test(
    beta_unadj: np.ndarray,
    se_unadj: np.ndarray,
    beta_adj: np.ndarray,
    se_adj: np.ndarray,
    r2_genetic: np.ndarray,
) -> pd.DataFrame:
    """
    Theorem 2: Closed-form within-cohort paired difference test between marginal (Y ~ P)
    and genetically residualized (Y ~ P_adj) per-s.d. biomarker effect estimates using
    only summary statistics and the biomarker's genetic variance explained R^2_G.

    Because P_adj = (P - rho_PG * G) / sqrt(1 - R^2_G) is orthogonal to G on the same N
    individuals, Corr(P, P_adj) = sqrt(1 - R^2_G), yielding asymptotic estimator correlation
    r_paired = sqrt(1 - R^2_G) + O(R^2_Y) and paired difference standard error:
        SE_Delta = sqrt(SE_P^2 + SE_Padj^2 - 2 * sqrt(1 - R^2_G) * SE_P * SE_Padj).
    """
    b_u = np.asarray(beta_unadj, dtype=float)
    s_u = np.asarray(se_unadj, dtype=float)
    b_a = np.asarray(beta_adj, dtype=float)
    s_a = np.asarray(se_adj, dtype=float)
    r2 = np.clip(np.asarray(r2_genetic, dtype=float), 0.0, 0.999999)

    r_paired = np.sqrt(1.0 - r2)
    diff = b_a - b_u
    se_unpaired = np.sqrt(s_u ** 2 + s_a ** 2)
    se_paired = np.sqrt(np.maximum(s_u ** 2 + s_a ** 2 - 2.0 * r_paired * s_u * s_a, 1e-15))

    z_unpaired = diff / se_unpaired
    z_paired = diff / se_paired
    p_unpaired = 2.0 * norm.sf(np.abs(z_unpaired))
    p_paired = 2.0 * norm.sf(np.abs(z_paired))

    return pd.DataFrame({
        "delta_beta": diff,
        "r_paired_analytical": r_paired,
        "se_unpaired": se_unpaired,
        "se_paired": se_paired,
        "se_inflation_ratio": se_unpaired / se_paired,
        "z_unpaired": z_unpaired,
        "p_unpaired": p_unpaired,
        "q_unpaired": benjamini_hochberg(p_unpaired),
        "z_paired": z_paired,
        "p_paired": p_paired,
        "q_paired": benjamini_hochberg(p_paired),
    })


def reconstruct_orthogonal_joint_model(
    z_unadj: np.ndarray,
    z_adj: np.ndarray,
    z_pgs: np.ndarray,
    r2_genetic: np.ndarray,
) -> pd.DataFrame:
    """
    Theorem 1: Reconstruct the unconstrained 2-degree-of-freedom joint risk model
    (Y ~ theta_P * P + theta_G * G  <=>  Y ~ gamma_1 * P_adj + gamma_2 * G) from
    marginal summary z-scores. Since Cov(P_adj, G) = 0:
      1) z_unadj ≈ sqrt(1 - R^2_G) * z_adj + sqrt(R^2_G) * z_pgs
      2) chi2_joint (2 d.f.) = z_adj^2 + z_pgs^2 >= max(z_unadj^2, z_adj^2) by Cauchy-Schwarz
      3) delta_aic_joint_vs_demendel = 2 - z_pgs^2 (< 0 when joint model improves AIC).
    """
    zu = np.asarray(z_unadj, dtype=float)
    za = np.asarray(z_adj, dtype=float)
    zg = np.asarray(z_pgs, dtype=float)
    r2 = np.clip(np.asarray(r2_genetic, dtype=float), 0.0, 0.999999)

    z_recon = np.sqrt(1.0 - r2) * za + np.sqrt(r2) * zg
    chi2_u = zu ** 2
    chi2_a = za ** 2
    chi2_g = zg ** 2
    chi2_j = chi2_a + chi2_g
    p_j = chi2.sf(chi2_j, df=2)

    return pd.DataFrame({
        "z_unadj_observed": zu,
        "z_unadj_orthogonal_recon": z_recon,
        "chi2_unadj_1df": chi2_u,
        "chi2_demendel_1df": chi2_a,
        "chi2_pgs_discarded_1df": chi2_g,
        "chi2_joint_2df": chi2_j,
        "p_joint_2df": p_j,
        "q_joint_2df": benjamini_hochberg(p_j),
        "demendel_loses_signal_vs_unadj": chi2_a < chi2_u,
        "delta_aic_joint_vs_demendel": 2.0 - chi2_g,
        "joint_improves_aic_vs_demendel": chi2_g > 2.0,
    })


def _delong_structural_components(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    O(N log N) mid-rank placement values V10 (cases) and V01 (controls) for exact
    nonparametric DeLong ROC covariance estimation (DeLong et al., 1988; Sun & Xu, 2014).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())
    if m < 2 or n < 2:
        raise ValueError("DeLong ROC covariance requires at least 2 cases and 2 controls.")

    ranks_all = rankdata(s, method="average")
    ranks_pos = rankdata(s[pos], method="average")
    ranks_neg = rankdata(s[neg], method="average")

    v10 = (ranks_all[pos] - ranks_pos) / float(n)
    v01 = 1.0 - (ranks_all[neg] - ranks_neg) / float(m)
    auc = float(np.mean(v10))
    return auc, v10, v01


def paired_delong_roc_test(
    y_true: np.ndarray,
    score_unadj: np.ndarray,
    score_adj: np.ndarray,
) -> dict[str, float]:
    """
    Exact O(N log N) nonparametric paired DeLong test comparing unadjusted and
    genetically adjusted multi-biomarker risk scores evaluated on the same test set.
    """
    y = np.asarray(y_true, dtype=int)
    pos = y == 1
    neg = y == 0
    m = int(pos.sum())
    n = int(neg.sum())

    auc_u, v10_u, v01_u = _delong_structural_components(y, score_unadj)
    auc_a, v10_a, v01_a = _delong_structural_components(y, score_adj)

    s10 = np.cov(np.vstack([v10_u, v10_a]), ddof=1)
    s01 = np.cov(np.vstack([v01_u, v01_a]), ddof=1)
    cov_mat = s10 / float(m) + s01 / float(n)

    var_u = max(float(cov_mat[0, 0]), 1e-18)
    var_a = max(float(cov_mat[1, 1]), 1e-18)
    cov_ua = float(cov_mat[0, 1])
    se_u = float(np.sqrt(var_u))
    se_a = float(np.sqrt(var_a))
    r_delong = float(np.clip(cov_ua / (se_u * se_a), -0.999999, 0.999999))

    delta = auc_a - auc_u
    se_unpaired = float(np.sqrt(var_u + var_a))
    se_paired = float(np.sqrt(max(var_u + var_a - 2.0 * cov_ua, 1e-18)))
    z_unpaired = delta / se_unpaired
    z_paired = delta / se_paired

    return {
        "auc_unadj": auc_u,
        "auc_adj": auc_a,
        "delta_auc": delta,
        "se_unadj": se_u,
        "se_adj": se_a,
        "r_paired_delong": r_delong,
        "se_unpaired": se_unpaired,
        "se_paired": se_paired,
        "se_inflation_ratio": se_unpaired / se_paired,
        "z_unpaired": z_unpaired,
        "p_unpaired_2tail": float(2.0 * norm.sf(abs(z_unpaired))),
        "z_paired": z_paired,
        "p_paired_2tail": float(2.0 * norm.sf(abs(z_paired))),
    }


def estimate_panel_paired_correlation(
    features_unadj: Iterable[str],
    features_adj: Iterable[str],
    protein_r2_map: Mapping[str, float],
) -> float:
    """
    Analytical linear-predictor correlation benchmark between standardized equal-weight
    unadjusted and de-Mendelized multi-protein panels sharing overlapping features:
        rho_eta = sum_{j in S1 cap S2} sqrt(1 - R^2_{G,j}) / sqrt(|S1| * |S2|).
    """
    s1 = {f.strip() for f in features_unadj if str(f).strip()}
    s2 = {f.strip() for f in features_adj if str(f).strip()}
    if not s1 or not s2:
        return 0.0
    shared = s1 & s2
    num = sum(float(np.sqrt(1.0 - np.clip(protein_r2_map.get(g, 0.0), 0.0, 0.999999))) for g in shared)
    return float(np.clip(num / np.sqrt(len(s1) * len(s2)), 0.0, 0.999999))


@dataclass
class DeMendelizer:
    """
    Leak-free individual-level genetic residualization of a quantitative biomarker.
    Modes:
      - 'cis_only' (default for non-genetic discovery): P ~ 1 + S_cis (+ covariates)
      - 'separate_cis_trans' (Theorem 3 pleiotropy-safe multi-component OLS): P ~ 1 + S_cis + S_trans (+ covariates)
      - 'scalar_combined' (diagnostic baseline reproducing single-score leverage bias): P ~ 1 + (S_cis + S_trans)
    """

    mode: Literal["cis_only", "separate_cis_trans", "scalar_combined"] = "cis_only"
    beta_: np.ndarray | None = field(default=None, init=False)
    resid_mean_: float = field(default=0.0, init=False)
    resid_std_: float = field(default=1.0, init=False)
    r2_train_: float = field(default=0.0, init=False)

    def _design(
        self,
        s_cis: np.ndarray,
        s_trans: np.ndarray | None = None,
        covariates: np.ndarray | None = None,
    ) -> np.ndarray:
        n = len(s_cis)
        cols = [np.ones(n, dtype=float)]
        if self.mode == "cis_only":
            cols.append(s_cis)
        elif self.mode in ("separate_cis_trans", "scalar_combined"):
            if s_trans is None:
                raise ValueError(f"mode='{self.mode}' requires s_trans.")
            if self.mode == "separate_cis_trans":
                cols.extend([s_cis, s_trans])
            else:
                cols.append(s_cis + s_trans)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")
        if covariates is not None:
            cov = np.asarray(covariates, dtype=float)
            if cov.ndim == 1:
                cov = cov[:, None]
            cols.append(cov)
        return np.column_stack(cols)

    def fit(
        self,
        biomarker: np.ndarray,
        s_cis: np.ndarray,
        s_trans: np.ndarray | None = None,
        covariates: np.ndarray | None = None,
    ) -> "DeMendelizer":
        y = np.asarray(biomarker, dtype=float)
        X = self._design(
            np.asarray(s_cis, dtype=float),
            None if s_trans is None else np.asarray(s_trans, dtype=float),
            covariates,
        )
        self.beta_, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ self.beta_
        vy = float(np.var(y, ddof=1))
        self.r2_train_ = 1.0 - float(np.var(resid, ddof=1)) / vy if vy > 0 else 0.0
        self.resid_mean_ = float(np.mean(resid))
        sd = float(np.std(resid, ddof=1))
        self.resid_std_ = sd if sd > 1e-12 else 1.0
        return self

    def transform(
        self,
        biomarker: np.ndarray,
        s_cis: np.ndarray,
        s_trans: np.ndarray | None = None,
        covariates: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.beta_ is None:
            raise RuntimeError("Call fit() on training fold before transform().")
        y = np.asarray(biomarker, dtype=float)
        X = self._design(
            np.asarray(s_cis, dtype=float),
            None if s_trans is None else np.asarray(s_trans, dtype=float),
            covariates,
        )
        resid = y - X @ self.beta_
        return (resid - self.resid_mean_) / self.resid_std_

    def fit_transform(
        self,
        biomarker: np.ndarray,
        s_cis: np.ndarray,
        s_trans: np.ndarray | None = None,
        covariates: np.ndarray | None = None,
    ) -> np.ndarray:
        return self.fit(biomarker, s_cis, s_trans, covariates).transform(biomarker, s_cis, s_trans, covariates)

    def cross_fit_transform(
        self,
        biomarker: np.ndarray,
        s_cis: np.ndarray,
        s_trans: np.ndarray | None = None,
        covariates: np.ndarray | None = None,
        n_splits: int = 5,
        random_state: int = 42,
    ) -> np.ndarray:
        """
        K-fold out-of-fold genetic residualization so each participant's residual
        uses regression slopes estimated strictly on the remaining K - 1 folds.
        """
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2 for cross-fitting.")
        y = np.asarray(biomarker, dtype=float)
        sc = np.asarray(s_cis, dtype=float)
        st = None if s_trans is None else np.asarray(s_trans, dtype=float)
        cov = None if covariates is None else np.asarray(covariates, dtype=float)
        if cov is not None and cov.ndim == 1:
            cov = cov[:, None]

        n = len(y)
        rng = np.random.default_rng(random_state)
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_splits)
        oof = np.empty(n, dtype=float)

        for val_idx in folds:
            tr_mask = np.ones(n, dtype=bool)
            tr_mask[val_idx] = False
            fold_dm = DeMendelizer(mode=self.mode).fit(
                y[tr_mask],
                sc[tr_mask],
                None if st is None else st[tr_mask],
                None if cov is None else cov[tr_mask],
            )
            oof[val_idx] = fold_dm.transform(
                y[val_idx],
                sc[val_idx],
                None if st is None else st[val_idx],
                None if cov is None else cov[val_idx],
            )
        self.fit(y, sc, st, cov)
        return (oof - float(np.mean(oof))) / max(float(np.std(oof, ddof=1)), 1e-12)
