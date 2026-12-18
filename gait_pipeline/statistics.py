"""Statistical Inference: Unified Holm, Covariate OLS+HC3, Clinical & Model Associations.

Key inference components:
1. Primary clean cohort (n=163, excluding byte-identical cross-group duplicate
   JuCo26/JuPt01) alongside full sensitivity cohort (n=165).
2. Unified Holm-Bonferroni correction across ALL 4 primary regularity outcomes
   (total_sd_s, total_cv_pct, within_sd_s, within_cv_pct).
3. Covariate-adjusted OLS + HC3 robust SE adjusting for Study, Age, Gender,
   and walking Speed_01 from demographics.txt.
4. Within-PD clinical severity associations (Hoehn & Yahr, UPDRS, UPDRSM,
   TUAG, Speed_01) with Pearson/Spearman, p-values, and 95% bootstrap CIs.
5. Regularity-model associations with full inference (CI, p-value, within-group
   stratification) and validation-gated OU group comparisons.
"""
from __future__ import annotations

import hashlib
import math
import random
from statistics import NormalDist
from typing import Any

NAN = float("nan")


def _beta_continued_fraction(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction part of the regularized incomplete beta."""
    max_iter = 200
    eps = 3e-14
    fpmin = 1e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h

    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if a <= 0 or b <= 0:
        raise ValueError("a and b must be positive.")
    if x < 0 or x > 1:
        raise ValueError("x must be in [0, 1].")
    if x == 0:
        return 0.0
    if x == 1:
        return 1.0

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    bt = math.exp(log_bt)

    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _beta_continued_fraction(a, b, x) / a
    return 1.0 - bt * _beta_continued_fraction(b, a, 1.0 - x) / b


def sample_sd(values: list[float]) -> float:
    if len(values) < 2:
        return NAN
    mean = sum(values) / len(values)
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1))


def mean_or_nan(values: list[float]) -> float:
    return sum(values) / len(values) if values else NAN


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return NAN
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _quantile_sorted(ordered: list[float], q: float) -> float:
    if not ordered:
        return NAN
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def hedges_g(x: list[float], y: list[float]) -> float:
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return NAN
    sd1, sd2 = sample_sd(x), sample_sd(y)
    pooled_var = ((n1 - 1) * sd1 * sd1 + (n2 - 1) * sd2 * sd2) / (n1 + n2 - 2)
    if pooled_var <= 0:
        return NAN
    d = (mean_or_nan(x) - mean_or_nan(y)) / math.sqrt(pooled_var)
    correction = 1 - 3 / (4 * (n1 + n2) - 9) if (n1 + n2) > 2 else 1
    return d * correction


def cliffs_delta(x: list[float], y: list[float]) -> float:
    if not x or not y:
        return NAN
    more = less = 0
    for a in x:
        for b in y:
            if a > b:
                more += 1
            elif a < b:
                less += 1
    return (more - less) / (len(x) * len(y))


def student_t_two_sided_p_value(t_stat: float, df: float) -> float:
    if not math.isfinite(t_stat) or not math.isfinite(df) or df <= 0:
        return NAN
    t_abs = abs(t_stat)
    if t_abs == 0:
        return 1.0
    x = df / (df + t_abs * t_abs)
    return max(0.0, min(1.0, regularized_incomplete_beta(df / 2.0, 0.5, x)))


def welch_t_test(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) < 2 or len(y) < 2:
        return {"welch_t": NAN, "welch_df": NAN, "welch_p": NAN, "welch_status": "insufficient_subjects"}
    m1, m2 = mean_or_nan(x), mean_or_nan(y)
    sd1, sd2 = sample_sd(x), sample_sd(y)
    se2 = sd1 * sd1 / len(x) + sd2 * sd2 / len(y)
    if se2 <= 0:
        return {"welch_t": NAN, "welch_df": NAN, "welch_p": NAN, "welch_status": "zero_variance"}
    t_stat = (m1 - m2) / math.sqrt(se2)
    a = sd1 * sd1 / len(x)
    b = sd2 * sd2 / len(y)
    df = (a + b) ** 2 / ((a * a) / (len(x) - 1) + (b * b) / (len(y) - 1))
    p = student_t_two_sided_p_value(t_stat, df)
    return {"welch_t": t_stat, "welch_df": df, "welch_p": p, "welch_status": "ok"}


def mann_whitney_u_normal_approx(x: list[float], y: list[float]) -> dict[str, Any]:
    if len(x) < 1 or len(y) < 1:
        return {"mw_u": NAN, "mw_p": NAN, "mw_status": "insufficient_subjects"}
    combined = [(v, 0) for v in x] + [(v, 1) for v in y]
    combined.sort(key=lambda item: item[0])
    ranks = [0.0] * len(combined)
    tie_sizes = []
    i = 0
    while i < len(combined):
        j = i + 1
        while j < len(combined) and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2
        for k in range(i, j):
            ranks[k] = avg_rank
        tie_sizes.append(j - i)
        i = j
    rank_sum_x = sum(rank for rank, (_, group) in zip(ranks, combined) if group == 0)
    n1, n2 = len(x), len(y)
    u1 = rank_sum_x - n1 * (n1 + 1) / 2
    mean_u = n1 * n2 / 2
    n = n1 + n2
    tie_correction = sum(t**3 - t for t in tie_sizes) / (n * (n - 1)) if n > 1 else 0
    var_u = n1 * n2 / 12 * ((n + 1) - tie_correction)
    if var_u <= 0:
        return {"mw_u": u1, "mw_p": NAN, "mw_status": "zero_variance_or_all_ties"}
    z = (u1 - mean_u) / math.sqrt(var_u)
    p = 2 * (1 - NormalDist().cdf(abs(z)))
    return {"mw_u": u1, "mw_p": p, "mw_status": "ok_normal_approx"}


def bootstrap_mean_diff_ci(
    x: list[float],
    y: list[float],
    resamples: int,
    seed: int,
) -> tuple[float, float, str]:
    if not isinstance(resamples, int) or resamples < 1:
        raise ValueError("bootstrap_resamples must be an integer >= 1")
    if not x or not y:
        return NAN, NAN, "insufficient_subjects"
    rng = random.Random(seed)
    diffs = []
    for _ in range(resamples):
        mx = sum(x[rng.randrange(len(x))] for _ in x) / len(x)
        my = sum(y[rng.randrange(len(y))] for _ in y) / len(y)
        diffs.append(mx - my)
    diffs.sort()
    return _quantile_sorted(diffs, 0.025), _quantile_sorted(diffs, 0.975), "ok"


def holm_adjust(p_values: list[Any]) -> list[Any]:
    """Holm step-down adjusted p-values; retain missing/nonfinite entries in place."""
    adjusted = list(p_values)
    valid = []
    for index, value in enumerate(p_values):
        if value in (None, ""):
            continue
        try:
            p = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(p):
            continue
        if not 0 <= p <= 1:
            raise ValueError(f"p-value outside [0, 1] at index {index}: {p}")
        valid.append((p, index))
    valid.sort()
    running = 0.0
    m = len(valid)
    for rank, (p, index) in enumerate(valid):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[index] = running
    return adjusted
PRIMARY_REGULARITY = (
    "total_sd_s",
    "total_cv_pct",
    "within_sd_s",
    "within_cv_pct",
)
DYNAMICS_AND_MODEL = (
    "mean_stride_s",
    "sd1_phys_s",
    "sd2_phys_s",
    "acf1",
    "ar1_phi_raw",
    "ar1_phi_corr",
    "ar1_innovation_sd_s",
    "kappa_per_stride",
    "tau_strides",
    "sigma_ou_s_per_sqrt_stride",
    "dfa_alpha",
)


def _is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _seed_for(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")


def _ranks(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda t: t[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_r
        i = j
    return ranks


def _pearson_xy(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return NAN
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return NAN
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return max(-1.0, min(1.0, cov / math.sqrt(sxx * syy)))


def _corr_p_value(r: float, n: int) -> float:
    if not _is_finite(r) or n < 3:
        return NAN
    if abs(r) >= 1.0:
        return 0.0
    df = n - 2
    t_stat = r * math.sqrt(df / (1.0 - r * r))
    return student_t_two_sided_p_value(t_stat, df)


def correlation_with_inference(
    xs: list[float],
    ys: list[float],
    tag: str,
    resamples: int = 2000,
) -> dict[str, Any]:
    """Compute Pearson r, Spearman rho, two-sided p-values, and 95% bootstrap CI."""
    n = len(xs)
    if n < 3:
        return {
            "n": n,
            "pearson_r": NAN,
            "pearson_p": NAN,
            "pearson_ci95_lo": NAN,
            "pearson_ci95_hi": NAN,
            "spearman_rho": NAN,
            "spearman_p": NAN,
            "spearman_ci95_lo": NAN,
            "spearman_ci95_hi": NAN,
        }
    r = _pearson_xy(xs, ys)
    p_r = _corr_p_value(r, n)
    rho = _pearson_xy(_ranks(xs), _ranks(ys))
    p_rho = _corr_p_value(rho, n)

    rng = random.Random(_seed_for(tag))
    boot_r: list[float] = []
    boot_rho: list[float] = []
    for _ in range(resamples):
        idxs = [rng.randrange(n) for _ in range(n)]
        bx = [xs[i] for i in idxs]
        by = [ys[i] for i in idxs]
        br = _pearson_xy(bx, by)
        if _is_finite(br):
            boot_r.append(br)
        brho = _pearson_xy(_ranks(bx), _ranks(by))
        if _is_finite(brho):
            boot_rho.append(brho)
    boot_r.sort()
    boot_rho.sort()

    return {
        "n": n,
        "pearson_r": r,
        "pearson_p": p_r,
        "pearson_ci95_lo": _quantile_sorted(boot_r, 0.025) if boot_r else NAN,
        "pearson_ci95_hi": _quantile_sorted(boot_r, 0.975) if boot_r else NAN,
        "spearman_rho": rho,
        "spearman_p": p_rho,
        "spearman_ci95_lo": _quantile_sorted(boot_rho, 0.025) if boot_rho else NAN,
        "spearman_ci95_hi": _quantile_sorted(boot_rho, 0.975) if boot_rho else NAN,
    }


def group_comparison_table(
    rows: list[dict[str, Any]],
    features: tuple[str, ...],
    cohort_name: str,
    holm_family: tuple[str, ...] = (),
    resamples: int = 2000,
) -> list[dict[str, Any]]:
    """Compare Control vs PD at subject level with optional unified Holm adjustment."""
    out: list[dict[str, Any]] = []
    for feat in features:
        ctrl = [float(r[feat]) for r in rows if r["group"] == "Control" and _is_finite(r.get(feat))]
        pd = [float(r[feat]) for r in rows if r["group"] == "PD" and _is_finite(r.get(feat))]
        welch = welch_t_test(ctrl, pd)
        mw = mann_whitney_u_normal_approx(ctrl, pd)
        ci_lo, ci_hi, _ = bootstrap_mean_diff_ci(
            ctrl, pd, resamples=resamples, seed=_seed_for(f"{cohort_name}:{feat}")
        )
        mean_c = mean_or_nan(ctrl)
        mean_p = mean_or_nan(pd)
        out.append(
            {
                "cohort": cohort_name,
                "feature": feat,
                "in_holm_family": feat in holm_family,
                "n_control": len(ctrl),
                "n_pd": len(pd),
                "mean_control": mean_c,
                "sd_control": sample_sd(ctrl),
                "median_control": median(ctrl),
                "mean_pd": mean_p,
                "sd_pd": sample_sd(pd),
                "median_pd": median(pd),
                "diff_control_minus_pd": mean_c - mean_p if ctrl and pd else NAN,
                "ci95_lo": ci_lo,
                "ci95_hi": ci_hi,
                "hedges_g": hedges_g(ctrl, pd),
                "cliffs_delta": cliffs_delta(ctrl, pd),
                "welch_t": welch["welch_t"],
                "welch_p": welch["welch_p"],
                "welch_p_holm": NAN,
                "mw_p": mw["mw_p"],
                "mw_p_holm": NAN,
            }
        )

    if holm_family:
        fam_idx = [i for i, r in enumerate(out) if r["feature"] in holm_family]
        w_adj = holm_adjust([out[i]["welch_p"] for i in fam_idx])
        m_adj = holm_adjust([out[i]["mw_p"] for i in fam_idx])
        for i, wp, mp in zip(fam_idx, w_adj, m_adj):
            out[i]["welch_p_holm"] = wp
            out[i]["mw_p_holm"] = mp

    return out


def _invert_matrix(mat: list[list[float]]) -> list[list[float]] | None:
    """Gauss-Jordan matrix inversion with partial pivoting."""
    k = len(mat)
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(k)] for i, row in enumerate(mat)]
    norm = max((abs(v) for row in mat for v in row), default=0.0)
    if norm == 0.0:
        return None
    for i in range(k):
        pivot = max(range(i, k), key=lambda r: abs(aug[r][i]))
        if abs(aug[pivot][i]) <= 1e-12 * norm:
            return None
        aug[i], aug[pivot] = aug[pivot], aug[i]
        div = aug[i][i]
        aug[i] = [v / div for v in aug[i]]
        for r in range(k):
            if r != i:
                fac = aug[r][i]
                aug[r] = [a - fac * b for a, b in zip(aug[r], aug[i])]
    return [row[k:] for row in aug]


def fit_ols_hc3(
    design: list[list[float]], y: list[float], target_col: int = 1
) -> dict[str, Any]:
    """Fit OLS with conventional and HC3 heteroskedasticity-consistent SE."""
    n = len(y)
    k = len(design[0]) if design else 0
    if n <= k + 1 or k == 0:
        return {"status": "insufficient_rows", "n": n, "k": k}

    xtx = [[sum(row[i] * row[j] for row in design) for j in range(k)] for i in range(k)]
    xtx_inv = _invert_matrix(xtx)
    if xtx_inv is None:
        return {"status": "singular", "n": n, "k": k}

    xty = [sum(row[i] * yi for row, yi in zip(design, y)) for i in range(k)]
    beta = [sum(xtx_inv[i][j] * xty[j] for j in range(k)) for i in range(k)]
    resid = [yi - sum(a * b for a, b in zip(row, beta)) for row, yi in zip(design, y)]
    rss = sum(e * e for e in resid)
    df = n - k
    sigma2 = rss / df

    # Conventional SE
    se_conv = math.sqrt(max(0.0, sigma2 * xtx_inv[target_col][target_col]))
    t_conv = beta[target_col] / se_conv if se_conv > 0 else NAN
    p_conv = student_t_two_sided_p_value(t_conv, df) if _is_finite(t_conv) else NAN

    # Leverage h_i = x_i^T (X^T X)^{-1} x_i and HC3 sandwich
    leverages = []
    for row in design:
        v = [sum(xtx_inv[i][j] * row[j] for j in range(k)) for i in range(k)]
        leverages.append(sum(row[i] * v[i] for i in range(k)))
    max_lev = max(leverages)
    if max_lev >= 0.99:
        se_hc3 = t_hc3 = p_hc3 = NAN
        hc3_status = "high_leverage"
    else:
        weights = [(e * e) / ((1.0 - h) ** 2) for e, h in zip(resid, leverages)]
        meat = [
            [sum(w * row[i] * row[j] for w, row in zip(weights, design)) for j in range(k)]
            for i in range(k)
        ]
        # Sandwich = XTX_inv @ meat @ XTX_inv, only need [target_col][target_col]
        left_row = [sum(xtx_inv[target_col][m] * meat[m][j] for m in range(k)) for j in range(k)]
        var_hc3 = sum(left_row[j] * xtx_inv[j][target_col] for j in range(k))
        se_hc3 = math.sqrt(max(0.0, var_hc3))
        t_hc3 = beta[target_col] / se_hc3 if se_hc3 > 0 else NAN
        p_hc3 = student_t_two_sided_p_value(t_hc3, df) if _is_finite(t_hc3) else NAN
        hc3_status = "ok"

    # R^2
    my = sum(y) / n
    sst = sum((yi - my) ** 2 for yi in y)
    r2 = 1.0 - rss / sst if sst > 0 else NAN

    return {
        "status": "ok",
        "hc3_status": hc3_status,
        "n": n,
        "k": k,
        "df": df,
        "beta_pd_minus_control": beta[target_col],
        "se_conv": se_conv,
        "p_conv": p_conv,
        "se_hc3": se_hc3,
        "t_hc3": t_hc3,
        "p_hc3": p_hc3,
        "r2": r2,
        "max_leverage": max_lev,
    }


def covariate_adjusted_models(
    rows: list[dict[str, Any]],
    outcomes: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Run progressive OLS+HC3 models adjusting for Study, Age/Gender, and Speed_01."""
    specs = (
        ("M1_study", ()),
        ("M2_study_age_gender", ("age", "gender_female")),
        ("M3_study_age_gender_speed", ("age", "gender_female", "speed_01")),
    )
    results: list[dict[str, Any]] = []
    for outcome in outcomes:
        for model_name, covs in specs:
            design: list[list[float]] = []
            y: list[float] = []
            for r in rows:
                val = r.get(outcome)
                if not _is_finite(val):
                    continue
                if any(not _is_finite(r.get(c)) for c in covs):
                    continue
                is_pd = 1.0 if r["group"] == "PD" else 0.0
                is_ju = 1.0 if r["study"] == "Ju" else 0.0
                is_si = 1.0 if r["study"] == "Si" else 0.0
                row_x = [1.0, is_pd, is_ju, is_si] + [float(r[c]) for c in covs]
                design.append(row_x)
                y.append(float(val))
            fit = fit_ols_hc3(design, y, target_col=1)
            results.append({"outcome": outcome, "model": model_name, **fit})
    return results


def clinical_severity_associations(
    rows: list[dict[str, Any]],
    resamples: int = 2000,
) -> list[dict[str, Any]]:
    """Within-PD correlations between gait outcomes and clinical severity/speed."""
    pd_rows = [r for r in rows if r["group"] == "PD"]
    clinical_vars = ("hoehnyahr", "updrs", "updrsm", "tuag", "speed_01", "age")
    gait_vars = (
        "total_cv_pct",
        "within_cv_pct",
        "ar1_phi_corr",
        "kappa_per_stride",
        "sigma_ou_s_per_sqrt_stride",
    )
    out: list[dict[str, Any]] = []
    for gvar in gait_vars:
        for cvar in clinical_vars:
            pairs = [
                (float(r[gvar]), float(r[cvar]))
                for r in pd_rows
                if _is_finite(r.get(gvar)) and _is_finite(r.get(cvar))
            ]
            xs = [p[0] for p in pairs]
            ys = [p[1] for p in pairs]
            res = correlation_with_inference(
                xs, ys, tag=f"clinical:{gvar}:{cvar}", resamples=resamples
            )
            out.append({"gait_metric": gvar, "clinical_var": cvar, **res})
    return out


def regularity_model_associations(
    rows: list[dict[str, Any]],
    resamples: int = 2000,
) -> list[dict[str, Any]]:
    """Regularity-model associations with full CI/p-value overall and within-group."""
    pairs_spec = (
        ("total_sd_s", "kappa_per_stride"),
        ("within_sd_s", "kappa_per_stride"),
        ("total_cv_pct", "kappa_per_stride"),
        ("within_cv_pct", "kappa_per_stride"),
        ("total_sd_s", "sigma_ou_s_per_sqrt_stride"),
        ("within_sd_s", "sigma_ou_s_per_sqrt_stride"),
        ("kappa_per_stride", "sigma_ou_s_per_sqrt_stride"),
    )
    out: list[dict[str, Any]] = []
    for xvar, yvar in pairs_spec:
        for scope in ("overall", "Control", "PD"):
            sub = rows if scope == "overall" else [r for r in rows if r["group"] == scope]
            pts = [
                (float(r[xvar]), float(r[yvar]))
                for r in sub
                if _is_finite(r.get(xvar)) and _is_finite(r.get(yvar))
            ]
            res = correlation_with_inference(
                [p[0] for p in pts],
                [p[1] for p in pts],
                tag=f"regmod:{scope}:{xvar}:{yvar}",
                resamples=resamples,
            )
            out.append({"scope": scope, "x_metric": xvar, "y_metric": yvar, **res})
    return out
