# Parkinson's Gait Regularity & Short-Range Dynamics — Summary Report

## 1. Pipeline Diagnostics & Methodological Summary

- **Adaptive Relative Hysteresis + Minimum Dwell (Unsupervised):** `ON >= max(15 N, 5% F_p95)`, `OFF < max(10 N, 2% F_p95)`, `min_dwell = 0.08 s`, physiological bounds `stride in [0.40, 2.50] s`, `stance >= 0.15 s`, `swing >= 0.15 s`.
  - Retained strides: **32103** (min stride `0.7200 s`, max `2.4898 s`, min stance `0.4700 s`, min swing `0.1500 s` — **0** chatter strides `< 0.15 s`).
- **Duplicate Cross-Group Handling:** Detected `1` byte-identical cluster(s). Primary Clean Cohort excludes the unresolved cross-group duplicate pair (`JuCo26`/`JuPt01`), giving **n = 163** (`Control = 71`, `PD = 92`). Full n = 165 sensitivity is retained in `group_statistics_full165.csv`.
- **Bilateral L/R Separation & Length-Bias Control:** Features are computed separately per foot and averaged bilaterally; dynamic estimators require `sequence_length >= 10` strides + Marriott–Pope/Kendall finite-sample bias correction.
- **Physical-Scale AR(1)/OU Decoupling:** AR(1)/OU is fit on within-sequence centered strides in **seconds** (not z-scored to variance 1).
  - `corr(kappa, sigma_ou_phys) = 0.4332` (`corr(sqrt(2*kappa), sigma_ou_phys) = 0.4214`).
- **Unbiased Observed-vs-Simulated Validation:** Simulates with bias-corrected `phi_corr` and applies sample centering once.
  - `ar1_phi` median bias (`sim - obs`): mean **`0.00717`**, `sim < obs = 33/163`.
  - `sd1` median bias (`sim - obs`): mean **`-0.00156`**, `sim > obs = 16/163`.
  - Validation PASS: **148/163** (`90.8%`); OU-eligible: **155/163**; OU-eligible & Validation PASS: **141/163**.

## 2. Primary Regularity Outcomes (Primary Clean Cohort, n = 163, Unified 4-Metric Holm)

| Feature | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p (Holm) | MW p (Holm) |
|---|---:|---:|---:|---|---:|---:|---:|
| `total_sd_s` | 0.0603 | 0.0689 | -0.0086 | [-0.0176, 0.0005] | -0.2845 | 0.2864 | 0.1331 |
| `total_cv_pct` | 5.4931 | 6.1330 | -0.6399 | [-1.4567, 0.1862] | -0.2409 | 0.2901 | 0.1331 |
| `within_sd_s` | 0.0600 | 0.0679 | -0.0079 | [-0.0177, 0.0012] | -0.2627 | 0.2901 | 0.1331 |
| `within_cv_pct` | 5.4583 | 6.0480 | -0.5897 | [-1.3499, 0.2050] | -0.2207 | 0.2901 | 0.1331 |

## 3. Dynamics & Physical-Scale OU Parameters (Primary Clean Cohort)

| Feature | n C/PD | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p |
|---|---:|---:|---:|---:|---|---:|---:|
| `mean_stride_s` | 71/92 | 1.0962 | 1.1224 | -0.0262 | [-0.0598, 0.0032] | -0.2414 | 0.1113 |
| `sd1_phys_s` | 71/92 | 0.0486 | 0.0573 | -0.0087 | [-0.0170, 0.0000] | -0.3047 | 0.0524 |
| `sd2_phys_s` | 71/92 | 0.0664 | 0.0717 | -0.0052 | [-0.0154, 0.0055] | -0.1565 | 0.3232 |
| `acf1` | 71/92 | 0.2968 | 0.2328 | 0.0640 | [0.0022, 0.1235] | 0.3294 | 0.0436 |
| `ar1_phi_raw` | 71/92 | 0.2982 | 0.2231 | 0.0751 | [0.0077, 0.1383] | 0.3896 | 0.0179 |
| `ar1_phi_corr` | 71/92 | 0.3339 | 0.2644 | 0.0695 | [0.0049, 0.1305] | 0.3467 | 0.0339 |
| `ar1_innovation_sd_s` | 71/92 | 0.0543 | 0.0607 | -0.0064 | [-0.0152, 0.0030] | -0.2139 | 0.1739 |
| `kappa_per_stride` | 66/89 | 1.2049 | 1.3520 | -0.1470 | [-0.3682, 0.0953] | -0.2124 | 0.2162 |
| `tau_strides` | 66/89 | 1.2787 | 0.9700 | 0.3087 | [0.0918, 0.5335] | 0.4757 | 0.0067 |
| `sigma_ou_s_per_sqrt_stride` | 66/89 | 0.0926 | 0.0974 | -0.0048 | [-0.0228, 0.0150] | -0.0811 | 0.6260 |
| `dfa_alpha` | 69/86 | 0.8037 | 0.7825 | 0.0212 | [-0.0443, 0.0866] | 0.0991 | 0.5423 |

## 4. Validation-Gated OU Parameters (Restricted to OU-Eligible & Validation PASS)

| Feature | n C/PD | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p |
|---|---:|---:|---:|---:|---|---:|---:|
| `kappa_per_stride` | 64/77 | 1.2113 | 1.3520 | -0.1407 | [-0.3703, 0.1094] | -0.2025 | 0.2482 |
| `tau_strides` | 64/77 | 1.2443 | 0.9772 | 0.2671 | [0.0483, 0.4723] | 0.4286 | 0.0145 |
| `sigma_ou_s_per_sqrt_stride` | 64/77 | 0.0929 | 0.1013 | -0.0084 | [-0.0280, 0.0122] | -0.1380 | 0.4208 |
| `ar1_innovation_sd_s` | 64/77 | 0.0561 | 0.0613 | -0.0051 | [-0.0145, 0.0045] | -0.1726 | 0.3078 |

## 5. Covariate-Adjusted OLS + HC3 (Adjusting for Study, Age, Gender, Speed_01)

| Outcome | Model | n | Beta (PD - C) | SE (HC3) | p (HC3) | R^2 |
|---|---|---:|---:|---:|---:|---:|
| `total_cv_pct` | `M1_study` | 163 | 0.5781 | 0.3943 | 0.1446 | 0.1360 |
| `total_cv_pct` | `M2_study_age_gender` | 163 | 0.5988 | 0.4000 | 0.1364 | 0.1537 |
| `total_cv_pct` | `M3_study_age_gender_speed` | 162 | 1.1460 | 0.4741 | 0.0168 | 0.1885 |
| `within_cv_pct` | `M1_study` | 163 | 0.5301 | 0.3981 | 0.1849 | 0.1283 |
| `within_cv_pct` | `M2_study_age_gender` | 163 | 0.5581 | 0.4045 | 0.1696 | 0.1444 |
| `within_cv_pct` | `M3_study_age_gender_speed` | 162 | 1.1722 | 0.4771 | 0.0151 | 0.1885 |
| `ar1_phi_corr` | `M1_study` | 163 | -0.0665 | 0.0329 | 0.0449 | 0.0405 |
| `ar1_phi_corr` | `M2_study_age_gender` | 163 | -0.0683 | 0.0331 | 0.0409 | 0.0535 |
| `ar1_phi_corr` | `M3_study_age_gender_speed` | 162 | -0.0803 | 0.0375 | 0.0341 | 0.0567 |
| `kappa_per_stride` | `M1_study` | 155 | 0.1346 | 0.1229 | 0.2752 | 0.0251 |
| `kappa_per_stride` | `M2_study_age_gender` | 155 | 0.1380 | 0.1266 | 0.2776 | 0.0263 |
| `kappa_per_stride` | `M3_study_age_gender_speed` | 154 | 0.1955 | 0.1226 | 0.1131 | 0.0343 |
| `sigma_ou_s_per_sqrt_stride` | `M1_study` | 155 | 0.0016 | 0.0094 | 0.8610 | 0.1349 |
| `sigma_ou_s_per_sqrt_stride` | `M2_study_age_gender` | 155 | 0.0018 | 0.0096 | 0.8519 | 0.1556 |
| `sigma_ou_s_per_sqrt_stride` | `M3_study_age_gender_speed` | 154 | 0.0102 | 0.0101 | 0.3144 | 0.1710 |

## 6. Within-PD Clinical Severity & Speed Associations (Spearman rho & p-value)

| Gait Metric | Clinical Var | n | Spearman rho | p-value | 95% CI |
|---|---|---:|---:|---:|---|
| `total_cv_pct` | `hoehnyahr` | 92 | 0.3064 | 0.0030 | [0.1265, 0.4744] |
| `total_cv_pct` | `updrs` | 90 | -0.0588 | 0.5818 | [-0.2655, 0.1440] |
| `total_cv_pct` | `updrsm` | 90 | -0.0771 | 0.4704 | [-0.2866, 0.1180] |
| `total_cv_pct` | `tuag` | 89 | 0.0561 | 0.6018 | [-0.1551, 0.2655] |
| `total_cv_pct` | `speed_01` | 91 | 0.0496 | 0.6408 | [-0.1794, 0.2507] |
| `total_cv_pct` | `age` | 92 | 0.1208 | 0.2513 | [-0.0858, 0.3185] |
| `within_cv_pct` | `hoehnyahr` | 92 | 0.2751 | 0.0079 | [0.0641, 0.4399] |
| `within_cv_pct` | `updrs` | 90 | -0.0821 | 0.4416 | [-0.2830, 0.1131] |
| `within_cv_pct` | `updrsm` | 90 | -0.0933 | 0.3817 | [-0.2969, 0.1056] |
| `within_cv_pct` | `tuag` | 89 | 0.0266 | 0.8047 | [-0.1810, 0.2320] |
| `within_cv_pct` | `speed_01` | 91 | 0.0909 | 0.3917 | [-0.1057, 0.2933] |
| `within_cv_pct` | `age` | 92 | 0.0861 | 0.4144 | [-0.1124, 0.2714] |
| `kappa_per_stride` | `hoehnyahr` | 89 | 0.0246 | 0.8190 | [-0.1923, 0.2480] |
| `kappa_per_stride` | `updrs` | 87 | 0.2200 | 0.0406 | [-0.0184, 0.4150] |
| `kappa_per_stride` | `updrsm` | 87 | 0.1282 | 0.2365 | [-0.0865, 0.3446] |
| `kappa_per_stride` | `tuag` | 86 | 0.0191 | 0.8615 | [-0.1878, 0.2314] |
| `kappa_per_stride` | `speed_01` | 88 | -0.0274 | 0.8001 | [-0.2424, 0.1972] |
| `kappa_per_stride` | `age` | 89 | -0.0212 | 0.8436 | [-0.2226, 0.1854] |
| `sigma_ou_s_per_sqrt_stride` | `hoehnyahr` | 89 | 0.2370 | 0.0253 | [0.0365, 0.4281] |
| `sigma_ou_s_per_sqrt_stride` | `updrs` | 87 | -0.0458 | 0.6737 | [-0.2477, 0.1534] |
| `sigma_ou_s_per_sqrt_stride` | `updrsm` | 87 | -0.0798 | 0.4626 | [-0.2750, 0.1223] |
| `sigma_ou_s_per_sqrt_stride` | `tuag` | 86 | 0.0840 | 0.4422 | [-0.1415, 0.3023] |
| `sigma_ou_s_per_sqrt_stride` | `speed_01` | 88 | -0.0053 | 0.9610 | [-0.2224, 0.2294] |
| `sigma_ou_s_per_sqrt_stride` | `age` | 89 | 0.1762 | 0.0987 | [-0.0140, 0.3729] |

## 7. Regularity-Model Associations (Overall & Within-Group with 95% CI)

| Scope | X Metric | Y Metric | n | Pearson r | p-value | 95% CI |
|---|---|---|---:|---:|---:|---|
| overall | `total_sd_s` | `kappa_per_stride` | 155 | 0.0696 | 0.3895 | [-0.1093, 0.2384] |
| Control | `total_sd_s` | `kappa_per_stride` | 66 | 0.1681 | 0.1772 | [-0.1580, 0.4250] |
| PD | `total_sd_s` | `kappa_per_stride` | 89 | -0.0578 | 0.5903 | [-0.2454, 0.1509] |
| overall | `within_sd_s` | `kappa_per_stride` | 155 | 0.0624 | 0.4407 | [-0.1231, 0.2286] |
| Control | `within_sd_s` | `kappa_per_stride` | 66 | 0.1633 | 0.1902 | [-0.1369, 0.4016] |
| PD | `within_sd_s` | `kappa_per_stride` | 89 | -0.0672 | 0.5316 | [-0.2620, 0.1227] |
| overall | `total_cv_pct` | `kappa_per_stride` | 155 | 0.0766 | 0.3432 | [-0.1052, 0.2414] |
| Control | `total_cv_pct` | `kappa_per_stride` | 66 | 0.1697 | 0.1731 | [-0.1544, 0.4307] |
| PD | `total_cv_pct` | `kappa_per_stride` | 89 | -0.0419 | 0.6964 | [-0.2396, 0.1469] |
| overall | `within_cv_pct` | `kappa_per_stride` | 155 | 0.0703 | 0.3846 | [-0.1131, 0.2351] |
| Control | `within_cv_pct` | `kappa_per_stride` | 66 | 0.1650 | 0.1856 | [-0.1795, 0.4184] |
| PD | `within_cv_pct` | `kappa_per_stride` | 89 | -0.0482 | 0.6535 | [-0.2281, 0.1509] |
| overall | `total_sd_s` | `sigma_ou_s_per_sqrt_stride` | 155 | 0.8727 | 0.0000 | [0.8284, 0.9111] |
| Control | `total_sd_s` | `sigma_ou_s_per_sqrt_stride` | 66 | 0.8672 | 0.0000 | [0.8114, 0.9297] |
| PD | `total_sd_s` | `sigma_ou_s_per_sqrt_stride` | 89 | 0.8834 | 0.0000 | [0.8398, 0.9217] |
| overall | `within_sd_s` | `sigma_ou_s_per_sqrt_stride` | 155 | 0.8743 | 0.0000 | [0.8289, 0.9105] |
| Control | `within_sd_s` | `sigma_ou_s_per_sqrt_stride` | 66 | 0.8671 | 0.0000 | [0.8083, 0.9327] |
| PD | `within_sd_s` | `sigma_ou_s_per_sqrt_stride` | 89 | 0.8851 | 0.0000 | [0.8352, 0.9209] |
| overall | `kappa_per_stride` | `sigma_ou_s_per_sqrt_stride` | 155 | 0.4332 | 0.0000 | [0.2163, 0.6119] |
| Control | `kappa_per_stride` | `sigma_ou_s_per_sqrt_stride` | 66 | 0.5762 | 0.0000 | [0.2437, 0.7864] |
| PD | `kappa_per_stride` | `sigma_ou_s_per_sqrt_stride` | 89 | 0.2484 | 0.0189 | [0.0687, 0.4129] |
