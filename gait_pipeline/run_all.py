"""End-to-end runner for the Parkinson's Gait Regularity & Dynamics Pipeline.

Reads directly from parkinson_raw_01.zip, runs adaptive hysteresis preprocessing,
bilateral physical-scale AR(1)/OU modeling, unbiased simulation validation,
covariate-adjusted OLS+HC3, clinical severity associations, and writes all CSVs
plus a comprehensive ANALYSIS_REPORT.md to analysis_outputs/results/.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from gait_pipeline.modeling import ModelingConfig, run_modeling
from gait_pipeline.preprocessing import PreprocessingConfig, run_preprocessing, write_csv
from gait_pipeline.statistics import (
    DYNAMICS_AND_MODEL,
    PRIMARY_REGULARITY,
    clinical_severity_associations,
    covariate_adjusted_models,
    group_comparison_table,
    regularity_model_associations,
    _pearson_xy,
)


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP = ROOT / "parkinson_raw_01.zip"
DEFAULT_OUT = ROOT / "analysis_outputs" / "results"


def _fmt(v: Any, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "NA"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def build_summary_report(
    prep: dict[str, Any],
    subjects: list[dict[str, Any]],
    stats_clean: list[dict[str, Any]],
    stats_full: list[dict[str, Any]],
    stats_ou_val: list[dict[str, Any]],
    cov_models: list[dict[str, Any]],
    clin_assoc: list[dict[str, Any]],
    reg_mod: list[dict[str, Any]],
) -> str:
    clean_sub = [r for r in subjects if r["primary_clean_cohort"]]
    n_c = sum(r["group"] == "Control" for r in clean_sub)
    n_p = sum(r["group"] == "PD" for r in clean_sub)

    # Validation bias diagnostics
    val_sub = [r for r in clean_sub if r["val_eligible"]]
    ar1_diffs = [r["sim_ar1_med_minus_obs"] for r in val_sub if math.isfinite(r["sim_ar1_med_minus_obs"])]
    sd1_diffs = [r["sim_sd1_med_minus_obs"] for r in val_sub if math.isfinite(r["sim_sd1_med_minus_obs"])]
    val_pass = sum(r["val_pass"] for r in val_sub)
    ou_elig = [r for r in clean_sub if r["ou_eligible"]]
    ou_pass = [r for r in clean_sub if r["ou_and_val_pass"]]

    # OU decoupling check on physical scale
    kappas = [r["kappa_per_stride"] for r in ou_elig]
    sigmas = [r["sigma_ou_s_per_sqrt_stride"] for r in ou_elig]
    sqrt2k = [math.sqrt(2.0 * k) for k in kappas]
    corr_ks = _pearson_xy(kappas, sigmas)
    corr_s2ks = _pearson_xy(sqrt2k, sigmas)

    # Stride bounds check
    strides = prep["strides"]
    min_stride = min(r["stride_interval_s"] for r in strides)
    max_stride = max(r["stride_interval_s"] for r in strides)
    min_swing = min(r["swing_s"] for r in strides)
    min_stance = min(r["stance_s"] for r in strides)

    lines = [
        "# Parkinson's Gait Regularity & Short-Range Dynamics — Summary Report",
        "",
        "## 1. Pipeline Diagnostics & Methodological Summary",
        "",
        f"- **Adaptive Relative Hysteresis + Minimum Dwell (Unsupervised):** `ON >= max(15 N, 5% F_p95)`, `OFF < max(10 N, 2% F_p95)`, `min_dwell = 0.08 s`, physiological bounds `stride in [0.40, 2.50] s`, `stance >= 0.15 s`, `swing >= 0.15 s`.",
        f"  - Retained strides: **{len(strides)}** (min stride `{min_stride:.4f} s`, max `{max_stride:.4f} s`, min stance `{min_stance:.4f} s`, min swing `{min_swing:.4f} s` — **0** chatter strides `< 0.15 s`).",
        f"- **Duplicate Cross-Group Handling:** Detected `{len(prep['duplicate_clusters'])}` byte-identical cluster(s). Primary Clean Cohort excludes the unresolved cross-group duplicate pair (`JuCo26`/`JuPt01`), giving **n = {len(clean_sub)}** (`Control = {n_c}`, `PD = {n_p}`). Full n = 165 sensitivity is retained in `group_statistics_full165.csv`.",
        f"- **Bilateral L/R Separation & Length-Bias Control:** Features are computed separately per foot and averaged bilaterally; dynamic estimators require `sequence_length >= 10` strides + Marriott–Pope/Kendall finite-sample bias correction.",
        f"- **Physical-Scale AR(1)/OU Decoupling:** AR(1)/OU is fit on within-sequence centered strides in **seconds** (not z-scored to variance 1).",
        f"  - `corr(kappa, sigma_ou_phys) = {_fmt(corr_ks)}` (`corr(sqrt(2*kappa), sigma_ou_phys) = {_fmt(corr_s2ks)}`).",
        f"- **Unbiased Observed-vs-Simulated Validation:** Simulates with bias-corrected `phi_corr` and applies sample centering once.",
        f"  - `ar1_phi` median bias (`sim - obs`): mean **`{_fmt(statistics.mean(ar1_diffs), 5)}`**, `sim < obs = {sum(d < 0 for d in ar1_diffs)}/{len(ar1_diffs)}`.",
        f"  - `sd1` median bias (`sim - obs`): mean **`{_fmt(statistics.mean(sd1_diffs), 5)}`**, `sim > obs = {sum(d > 0 for d in sd1_diffs)}/{len(sd1_diffs)}`.",
        f"  - Validation PASS: **{val_pass}/{len(val_sub)}** (`{100.0 * val_pass / max(len(val_sub), 1):.1f}%`); OU-eligible: **{len(ou_elig)}/{len(clean_sub)}**; OU-eligible & Validation PASS: **{len(ou_pass)}/{len(clean_sub)}**.",
        "",
        "## 2. Primary Regularity Outcomes (Primary Clean Cohort, n = 163, Unified 4-Metric Holm)",
        "",
        "| Feature | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p (Holm) | MW p (Holm) |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in stats_clean:
        if r["feature"] in PRIMARY_REGULARITY:
            lines.append(
                f"| `{r['feature']}` | {_fmt(r['mean_control'])} | {_fmt(r['mean_pd'])} | "
                f"{_fmt(r['diff_control_minus_pd'])} | [{_fmt(r['ci95_lo'])}, {_fmt(r['ci95_hi'])}] | "
                f"{_fmt(r['hedges_g'])} | {_fmt(r['welch_p_holm'])} | {_fmt(r['mw_p_holm'])} |"
            )

    lines += [
        "",
        "## 3. Dynamics & Physical-Scale OU Parameters (Primary Clean Cohort)",
        "",
        "| Feature | n C/PD | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in stats_clean:
        if r["feature"] in DYNAMICS_AND_MODEL:
            lines.append(
                f"| `{r['feature']}` | {r['n_control']}/{r['n_pd']} | {_fmt(r['mean_control'])} | "
                f"{_fmt(r['mean_pd'])} | {_fmt(r['diff_control_minus_pd'])} | "
                f"[{_fmt(r['ci95_lo'])}, {_fmt(r['ci95_hi'])}] | {_fmt(r['hedges_g'])} | {_fmt(r['welch_p'])} |"
            )

    lines += [
        "",
        "## 4. Validation-Gated OU Parameters (Restricted to OU-Eligible & Validation PASS)",
        "",
        "| Feature | n C/PD | Mean Control | Mean PD | Diff (C - PD) | 95% CI | Hedges g | Welch p |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in stats_ou_val:
        lines.append(
            f"| `{r['feature']}` | {r['n_control']}/{r['n_pd']} | {_fmt(r['mean_control'])} | "
            f"{_fmt(r['mean_pd'])} | {_fmt(r['diff_control_minus_pd'])} | "
            f"[{_fmt(r['ci95_lo'])}, {_fmt(r['ci95_hi'])}] | {_fmt(r['hedges_g'])} | {_fmt(r['welch_p'])} |"
        )

    lines += [
        "",
        "## 5. Covariate-Adjusted OLS + HC3 (Adjusting for Study, Age, Gender, Speed_01)",
        "",
        "| Outcome | Model | n | Beta (PD - C) | SE (HC3) | p (HC3) | R^2 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in cov_models:
        lines.append(
            f"| `{r['outcome']}` | `{r['model']}` | {r['n']} | {_fmt(r.get('beta_pd_minus_control'))} | "
            f"{_fmt(r.get('se_hc3'))} | {_fmt(r.get('p_hc3'))} | {_fmt(r.get('r2'))} |"
        )

    lines += [
        "",
        "## 6. Within-PD Clinical Severity & Speed Associations (Spearman rho & p-value)",
        "",
        "| Gait Metric | Clinical Var | n | Spearman rho | p-value | 95% CI |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in clin_assoc:
        if r["gait_metric"] in ("total_cv_pct", "within_cv_pct", "sigma_ou_s_per_sqrt_stride", "kappa_per_stride"):
            lines.append(
                f"| `{r['gait_metric']}` | `{r['clinical_var']}` | {r['n']} | "
                f"{_fmt(r['spearman_rho'])} | {_fmt(r['spearman_p'])} | "
                f"[{_fmt(r['spearman_ci95_lo'])}, {_fmt(r['spearman_ci95_hi'])}] |"
            )

    lines += [
        "",
        "## 7. Regularity-Model Associations (Overall & Within-Group with 95% CI)",
        "",
        "| Scope | X Metric | Y Metric | n | Pearson r | p-value | 95% CI |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in reg_mod:
        lines.append(
            f"| {r['scope']} | `{r['x_metric']}` | `{r['y_metric']}` | {r['n']} | "
            f"{_fmt(r['pearson_r'])} | {_fmt(r['pearson_p'])} | "
            f"[{_fmt(r['pearson_ci95_lo'])}, {_fmt(r['pearson_ci95_hi'])}] |"
        )

    return "\n".join(lines) + "\n"


def run_all(
    zip_path: Path = DEFAULT_ZIP,
    out_dir: Path = DEFAULT_OUT,
    prep_config: PreprocessingConfig = PreprocessingConfig(),
    model_config: ModelingConfig = ModelingConfig(),
    bootstrap_resamples: int = 2000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    prep = run_preprocessing(zip_path, prep_config)
    subjects = run_modeling(prep["strides"], prep["subjects_meta"], model_config)

    clean_subjects = [r for r in subjects if r["primary_clean_cohort"]]
    ou_val_subjects = [r for r in clean_subjects if r["ou_and_val_pass"]]

    all_features = PRIMARY_REGULARITY + DYNAMICS_AND_MODEL
    stats_clean = group_comparison_table(
        clean_subjects,
        all_features,
        cohort_name="primary_clean_163",
        holm_family=PRIMARY_REGULARITY,
        resamples=bootstrap_resamples,
    )
    stats_full = group_comparison_table(
        subjects,
        all_features,
        cohort_name="full_sensitivity_165",
        holm_family=PRIMARY_REGULARITY,
        resamples=bootstrap_resamples,
    )
    stats_ou_val = group_comparison_table(
        ou_val_subjects,
        ("kappa_per_stride", "tau_strides", "sigma_ou_s_per_sqrt_stride", "ar1_innovation_sd_s"),
        cohort_name="ou_and_val_pass",
        holm_family=(),
        resamples=bootstrap_resamples,
    )

    cov_outcomes = (
        "total_cv_pct",
        "within_cv_pct",
        "ar1_phi_corr",
        "kappa_per_stride",
        "sigma_ou_s_per_sqrt_stride",
    )
    cov_models = covariate_adjusted_models(clean_subjects, cov_outcomes)
    clin_assoc = clinical_severity_associations(clean_subjects, resamples=min(bootstrap_resamples, 1000))
    reg_mod = regularity_model_associations(clean_subjects, resamples=min(bootstrap_resamples, 1000))

    write_csv(out_dir / "strides.csv", prep["strides"])
    write_csv(out_dir / "subject_features.csv", subjects)
    write_csv(out_dir / "group_statistics_clean163.csv", stats_clean)
    write_csv(out_dir / "group_statistics_full165.csv", stats_full)
    write_csv(out_dir / "ou_validation_gated_statistics.csv", stats_ou_val)
    write_csv(out_dir / "covariate_adjusted_ols_hc3.csv", cov_models)
    write_csv(out_dir / "clinical_severity_associations.csv", clin_assoc)
    write_csv(out_dir / "regularity_model_associations.csv", reg_mod)

    meta_summary = {
        "counts": prep["counts"],
        "duplicate_clusters": prep["duplicate_clusters"],
        "n_subjects_total": len(subjects),
        "n_subjects_clean": len(clean_subjects),
        "n_ou_and_val_pass": len(ou_val_subjects),
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(meta_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    report = build_summary_report(
        prep, subjects, stats_clean, stats_full, stats_ou_val, cov_models, clin_assoc, reg_mod
    )
    (out_dir / "ANALYSIS_REPORT.md").write_text(report, encoding="utf-8")

    return {
        "out_dir": out_dir,
        "summary": meta_summary,
        "report": report,
    }


if __name__ == "__main__":
    res = run_all()
    print(f"Gait analysis pipeline completed successfully -> {res['out_dir']}")
    print(json.dumps(res["summary"], indent=2))
