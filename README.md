# `demendelize` (v0.2.0)

**Orthogonal joint risk modeling, closed-form paired summary-statistic inference, fast nonparametric paired DeLong ROC testing, and multi-component pleiotropy control for genetically adjusted biomarkers**

[![CI](https://github.com/DeshengKong/demendelize/actions/workflows/ci.yml/badge.svg)](https://github.com/DeshengKong/demendelize/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python >=3.9](https://img.shields.io/badge/Python-%3E%3D3.9-3776AB.svg)](pyproject.toml)

`demendelize` is a lightweight, cross-platform Python (`>=3.9`; `numpy`, `scipy`, `pandas`) biostatistical toolkit implementing exact closed-form summary-statistic theorems and leak-free individual-level estimators for genetically adjusted quantitative biomarkers ("biomarker de-Mendelization").

---

## Installation

```bash
pip install git+https://github.com/DeshengKong/demendelize.git
```

For local development and unit testing:

```bash
git clone https://github.com/DeshengKong/demendelize.git
cd demendelize
pip install -e ".[test,excel]"
pytest -q
```

---

## Core Statistical Modules

### 1. Orthogonal Sufficient Decomposition & Joint Risk Prediction (`Theorem 1`)
Reconstructs the unconstrained 2-degree-of-freedom clinical risk prediction model ($Y \sim \theta_P P + \theta_G G \iff Y \sim \gamma_1 P_{\mathrm{adj}} + \gamma_2 G$, $\chi^2_{\mathrm{joint}} = z_{P_{\mathrm{adj}}}^2 + z_G^2$) and Akaike Information Criterion ($\Delta\mathrm{AIC} = 2 - z_G^2$) prediction-dominance diagnostics directly from marginal summary $z$-statistics:

```python
from demendelize import reconstruct_orthogonal_joint_model

# Example: ALPI in venous thromboembolism (R^2_G = 0.3968)
df_joint = reconstruct_orthogonal_joint_model(
    z_unadj=[-4.098],
    z_adj=[-0.835],
    z_pgs=[-5.539],
    r2_genetic=[0.3968],
)
print(df_joint[["chi2_unadj_1df", "chi2_demendel_1df", "chi2_joint_2df", "p_joint_2df"]])
```

### 2. Closed-Form Within-Cohort Paired Summary Inference (`Theorem 2`)
Recovers the within-cohort estimator correlation $r_j = \sqrt{1 - R^2_{G,j}}$ and paired difference standard error $\mathrm{SE}_{\Delta,\mathrm{paired}} = \sqrt{\mathrm{SE}_P^2 + \mathrm{SE}_{P_{\mathrm{adj}}}^2 - 2\sqrt{1 - R^2_G}\,\mathrm{SE}_P\,\mathrm{SE}_{P_{\mathrm{adj}}}}$ directly from summary tables without individual-level data:

```python
from demendelize import analytical_paired_se_and_test

df_paired = analytical_paired_se_and_test(
    beta_unadj=[0.18],
    se_unadj=[0.04],
    beta_adj=[0.27],
    se_adj=[0.04],
    r2_genetic=[0.35],
)
print(df_paired[["r_paired_analytical", "se_unpaired", "se_paired", "p_unpaired", "p_paired"]])
```

### 3. Fast $O(N \log N)$ Nonparametric Paired DeLong ROC Test & Panel-Overlap Bounds
Computes exact structural-component nonparametric paired DeLong ROC covariance on held-out test sets (`paired_delong_roc_test`) and parameter-free feature-overlap predictor correlation bounds (`estimate_panel_paired_correlation`):

```python
import numpy as np
from demendelize import paired_delong_roc_test, estimate_panel_paired_correlation

rng = np.random.default_rng(42)
y_test = rng.binomial(1, 0.10, size=2000)
s_unadj = 0.4 * y_test + rng.normal(0, 1, size=2000)
s_adj = 0.8 * s_unadj + 0.3 * y_test + rng.normal(0, 0.6, size=2000)

res = paired_delong_roc_test(y_test, s_unadj, s_adj)
print(res["delta_auc"], res["r_paired_delong"], res["p_paired_2tail"])
```

### 4. Leak-Free Multi-Component *cis* + *trans* Residualization (`Theorem 3`)
Eliminates single-scalar *cis* + *trans* horizontal pleiotropy over-subtraction via train-fold (`fit`/`transform`) or $K$-fold out-of-fold (`cross_fit_transform`) two-covariate ordinary least squares (`P ~ 1 + S_cis + S_trans`):

```python
import numpy as np
from demendelize import DeMendelizer

rng = np.random.default_rng(123)
s_cis = rng.normal(0, 0.7, size=5000)
s_trans = rng.normal(0, 0.2, size=5000)
biomarker = 1.0 * s_cis + 0.05 * s_trans + rng.normal(0, 0.7, size=5000)

dm = DeMendelizer(mode="separate_cis_trans")
p_adj_oof = dm.cross_fit_transform(biomarker, s_cis, s_trans, n_splits=5)
```

---

## Reproducing the 6,956 UK Biobank & FinnGen Benchmarks

Download Supplementary Tables 1–10 (`41588_2026_2822_MOESM4_ESM.xlsx`) from Fusco *et al.* (*Nature Genetics*, 2026; https://doi.org/10.1038/s41588-026-02822-5) and run:

```bash
python examples/reproduce_ukb_finngen_benchmarks.py \
    --xlsx /path/to/41588_2026_2822_MOESM4_ESM.xlsx \
    --out-dir ./benchmark_results
```

---

## License & Contact

Released under the [MIT License](LICENSE).

- **Author**: Desheng Kong, MD (Department of Neurosurgery, Peking University International Hospital, Beijing, China)
- **Contact**: `kongdesheng@pkuih.edu.cn`
- **ORCID**: https://orcid.org/0000-0002-9824-8850
