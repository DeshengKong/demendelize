"""
Portable CLI script reproducing all empirical validation benchmarks across 6,956
prospective UK Biobank (N = 39,871; ST2, ST5, ST9, ST10) and FinnGen (ST4) protein-disease
evaluations from Fusco et al., Nature Genetics 2026 (doi:10.1038/s41588-026-02822-5).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr, wilcoxon

from demendelize import (
    analytical_paired_se_and_test,
    benjamini_hochberg,
    estimate_panel_paired_correlation,
    reconstruct_orthogonal_joint_model,
)


def run_benchmarks(xlsx_path: pathlib.Path, out_dir: pathlib.Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    st1 = pd.read_excel(xlsx_path, sheet_name="ST1")
    st2 = pd.read_excel(xlsx_path, sheet_name="ST2")
    st4 = pd.read_excel(xlsx_path, sheet_name="ST4")
    st5 = pd.read_excel(xlsx_path, sheet_name="ST5")
    st9 = pd.read_excel(xlsx_path, sheet_name="ST9")
    st10 = pd.read_excel(xlsx_path, sheet_name="ST10")
    r2_map = dict(zip(st1["protein"], st1["R2"]))

    # UK Biobank (3,478 pairs)
    m2 = st2.merge(st1[["protein", "R2"]], on="protein", how="left")
    ukb_joint = reconstruct_orthogonal_joint_model(
        m2["zvalue_protein"].values, m2["zvalue_adjustedprotein"].values,
        m2["zvalue_pPGS"].values, m2["R2"].values,
    )
    ukb_paired = analytical_paired_se_and_test(
        m2["beta_protein"].values, m2["SE_protein"].values,
        m2["beta_adjustedprotein"].values, m2["SE_adjustedprotein"].values,
        m2["R2"].values,
    )
    r_ukb, _ = pearsonr(ukb_joint["z_unadj_observed"], ukb_joint["z_unadj_orthogonal_recon"])
    rho_ukb, _ = spearmanr(ukb_joint["z_unadj_observed"], ukb_joint["z_unadj_orthogonal_recon"])

    # FinnGen (3,478 pairs)
    m4 = st4.merge(st1[["protein", "R2"]], on="protein", how="inner")
    fg_joint = reconstruct_orthogonal_joint_model(
        m4["zscore_protein"].values, m4["zscore_adjustedprotein"].values,
        m4["zscore_pPGS"].values, m4["R2"].values,
    )
    fg_paired = analytical_paired_se_and_test(
        m4["beta_protein"].values, m4["SE_protein"].values,
        m4["beta_adjustedprotein"].values, m4["SE_adjustedprotein"].values,
        m4["R2"].values,
    )
    r_fg, _ = pearsonr(fg_joint["z_unadj_observed"], fg_joint["z_unadj_orthogonal_recon"])

    # ST5 dual cis + trans pleiotropy leverage (2,035 pairs)
    m5 = st5.merge(st2[["protein", "disease", "zvalue_adjustedprotein"]], on=["protein", "disease"], how="inner")
    m5_dual = m5.dropna(subset=["zscore_cis-adjustedprotein", "zscore_trans-adjustedprotein"]).copy()
    m5_dual["z_shift_full_minus_cis"] = m5_dual["zvalue_adjustedprotein"] - m5_dual["zscore_cis-adjustedprotein"]
    r_pleio, p_pleio = pearsonr(m5_dual["z_shift_full_minus_cis"], -m5_dual["zscore_trans-pPGS"])

    # ST9 & ST10 multi-protein prediction models (37 endpoints)
    adj9 = st9[st9["Model"] == "genetically adjusted proteins"].merge(
        st9[st9["Model"] == "unadjusted proteins"][["Disease", "AUC", "SE", "ECE", "features"]],
        on="Disease", suffixes=("_adj", "_unadj"),
    )
    rho_ov = [
        0.0 if (pd.isna(r["features_adj"]) or pd.isna(r["features_unadj"]))
        else estimate_panel_paired_correlation(str(r["features_unadj"]).split(","), str(r["features_adj"]).split(","), r2_map)
        for _, r in adj9.iterrows()
    ]
    adj9["rho_panel_overlap"] = rho_ov
    se9_ov = np.sqrt(np.maximum(adj9["SE_adj"] ** 2 + adj9["SE_unadj"] ** 2 - 2.0 * adj9["rho_panel_overlap"] * adj9["SE_adj"] * adj9["SE_unadj"], 1e-12))
    p9_ov = np.asarray(2.0 * norm.sf(np.abs(adj9["delta_AUC"].fillna(0.0).to_numpy() / se9_ov.to_numpy())), dtype=float)
    p9_ov[adj9["delta_AUC"].isna().to_numpy()] = 1.0
    q9_ov = benjamini_hochberg(p9_ov)

    valid_ece9 = adj9.dropna(subset=["ECE_adj", "ECE_unadj"])
    _, p_ece9 = wilcoxon(valid_ece9["ECE_adj"], valid_ece9["ECE_unadj"])
    adj10 = st10[st10["Model"] == "genetically adjusted proteins"].merge(
        st10[st10["Model"] == "unadjusted proteins"][["Disease", "C_index", "SE", "ECE5"]],
        on="Disease", suffixes=("_adj", "_unadj"),
    )
    valid_ece10 = adj10.dropna(subset=["ECE5_adj", "ECE5_unadj"])
    _, p_ece10 = wilcoxon(valid_ece10["ECE5_adj"], valid_ece10["ECE5_unadj"])

    unadj_sig_ukb = m2["fdr_protein"] < 0.05
    unadj_sig_fg = m4["fdr_protein"] < 0.05

    summary = {
        "total_cohort_evaluations": int(len(m2) + len(m4)),
        "ukb_orthogonal_r": round(float(r_ukb), 5),
        "ukb_orthogonal_spearman_rho": round(float(rho_ukb), 5),
        "finngen_orthogonal_r": round(float(r_fg), 5),
        "ukb_unadj_fdr05_losing_chi2_under_Padj": f"{int((unadj_sig_ukb & ukb_joint['demendel_loses_signal_vs_unadj']).sum())}/{int(unadj_sig_ukb.sum())}",
        "finngen_unadj_fdr05_losing_chi2_under_Padj": f"{int((unadj_sig_fg & fg_joint['demendel_loses_signal_vs_unadj']).sum())}/{int(unadj_sig_fg.sum())}",
        "ukb_fdr05_shifts_unpaired_vs_paired": [int((ukb_paired["q_unpaired"] < 0.05).sum()), int((ukb_paired["q_paired"] < 0.05).sum())],
        "finngen_fdr05_shifts_unpaired_vs_paired": [int((fg_paired["q_unpaired"] < 0.05).sum()), int((fg_paired["q_paired"] < 0.05).sum())],
        "st5_dual_cis_trans_pairs": int(len(m5_dual)),
        "st5_pleiotropy_leverage_pearson_r": round(float(r_pleio), 4),
        "st5_pleiotropy_leverage_p": float(p_pleio),
        "st9_panel_overlap_median_rho": round(float(np.median([x for x in rho_ov if x > 0])), 4),
        "st9_panel_overlap_fdr05_improved": int(((q9_ov < 0.05) & (adj9["delta_AUC"].fillna(0.0) > 0)).sum()),
        "st9_ece_higher_count": f"{int((valid_ece9['ECE_adj'] > valid_ece9['ECE_unadj']).sum())}/{len(valid_ece9)} (P={p_ece9:.4f})",
        "st10_ece5_higher_count": f"{int((valid_ece10['ECE5_adj'] > valid_ece10['ECE5_unadj']).sum())}/{len(valid_ece10)} (P={p_ece10:.4f})",
    }
    pd.concat([m2[["protein", "disease", "R2"]], ukb_joint, ukb_paired], axis=1).to_csv(out_dir / "ukb_3478_benchmarks.csv", index=False)
    pd.concat([m4[["protein", "disease", "R2"]], fg_joint, fg_paired], axis=1).to_csv(out_dir / "finngen_3478_benchmarks.csv", index=False)
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce 6,956 UKB + FinnGen de-Mendelization benchmarks.")
    parser.add_argument("--xlsx", type=pathlib.Path, required=True, help="Path to 41588_2026_2822_MOESM4_ESM.xlsx")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("./benchmark_results"))
    args = parser.parse_args()
    summary = run_benchmarks(args.xlsx, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
