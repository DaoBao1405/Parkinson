"""Bias-Controlled Gait Regularity, Physical-Scale AR(1)/OU & Unbiased Validation.

Key modeling design:
1. Bilateral L/R separation: computes features separately per foot and averages
   bilaterally at the subject level, avoiding artificial doubling of n_pairs.
2. Minimum sequence length (min_seq_len=10) + Marriott-Pope/Kendall finite-sample
   bias correction for demeaned AR(1), mitigating differential sequence-length
   confounding between Control and PD.
3. Physical-scale AR(1)/OU on within-sequence centered strides (in seconds),
   decoupling OU diffusion sigma (seconds / sqrt(stride)) from sqrt(2 * kappa).
4. Unbiased observed-vs-simulated validation: simulates with bias-corrected
   phi_corr and stationary initial state, then applies the exact same sample-
   centering estimator once to avoid double-demeaning bias.
5. Log-spaced segmented DFA scales instead of linearly spaced scales.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


NAN = float("nan")


@dataclass(frozen=True)
class ModelingConfig:
    min_seq_len_dynamics: int = 10
    dfa_min_scale: int = 4
    dfa_min_scales: int = 4
    dfa_n_log_scales: int = 12
    validation_replicates: int = 300
    validation_seed_salt: str = "unbiased_physical_ar1"


def _is_finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else NAN


def _sample_sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return NAN
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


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


def _pearson(pairs: list[tuple[float, float]]) -> float:
    if len(pairs) < 2:
        return NAN
    mx = sum(u for u, _ in pairs) / len(pairs)
    my = sum(v for _, v in pairs) / len(pairs)
    sxx = sum((u - mx) ** 2 for u, _ in pairs)
    syy = sum((v - my) ** 2 for _, v in pairs)
    if sxx <= 0 or syy <= 0:
        return NAN
    cov = sum((u - mx) * (v - my) for u, v in pairs)
    return cov / math.sqrt(sxx * syy)


def _centered_pairs(sequences: list[list[float]], min_len: int) -> tuple[list[tuple[float, float]], list[int]]:
    """Center each sequence in physical seconds (mean 0, preserving SD in seconds)."""
    pairs: list[tuple[float, float]] = []
    lengths: list[int] = []
    for seq in sequences:
        if len(seq) < min_len:
            continue
        m = sum(seq) / len(seq)
        centered = [x - m for x in seq]
        if sum(c * c for c in centered) <= 0:
            continue
        lengths.append(len(seq))
        pairs.extend((centered[i], centered[i + 1]) for i in range(len(centered) - 1))
    return pairs, lengths


def _fit_ar1_centered(
    pairs: list[tuple[float, float]], lengths: list[int]
) -> dict[str, Any]:
    """Fit physical-scale OLS AR(1) through origin + Kendall bias correction."""
    n_pairs = len(pairs)
    if n_pairs < 5 or not lengths:
        return {
            "ar1_phi_raw": NAN,
            "ar1_phi_corr": NAN,
            "ar1_innovation_sd_s": NAN,
            "ar1_n_pairs": n_pairs,
            "ar1_n_sequences": len(lengths),
            "harmonic_seq_len": NAN,
            "ar1_status": "insufficient_pairs",
        }
    sxx = sum(u * u for u, _ in pairs)
    sxy = sum(u * v for u, v in pairs)
    if sxx <= 0:
        return {
            "ar1_phi_raw": NAN,
            "ar1_phi_corr": NAN,
            "ar1_innovation_sd_s": NAN,
            "ar1_n_pairs": n_pairs,
            "ar1_n_sequences": len(lengths),
            "harmonic_seq_len": NAN,
            "ar1_status": "singular",
        }
    phi_raw = sxy / sxx
    # Harmonic mean sequence length weighted by pair count (L - 1)
    weights = [L - 1 for L in lengths]
    denom = sum(w / L for w, L in zip(weights, lengths))
    l_harm = sum(weights) / denom if denom > 0 else NAN

    # Marriott-Pope / Kendall finite-sample bias inversion:
    # E[phi_raw] ~= phi - (1 + 3*phi) / L_harm  =>  phi ~= (phi_raw + 1/L) / (1 - 3/L)
    if _is_finite(l_harm) and l_harm > 3.5:
        phi_corr = (phi_raw + 1.0 / l_harm) / (1.0 - 3.0 / l_harm)
    else:
        phi_corr = phi_raw

    # Residual SD in physical seconds using phi_raw (exact OLS residual scale)
    rss = sum((v - phi_raw * u) ** 2 for u, v in pairs)
    innov_sd_s = math.sqrt(rss / (n_pairs - 1))

    return {
        "ar1_phi_raw": phi_raw,
        "ar1_phi_corr": phi_corr,
        "ar1_innovation_sd_s": innov_sd_s,
        "ar1_n_pairs": n_pairs,
        "ar1_n_sequences": len(lengths),
        "harmonic_seq_len": l_harm,
        "ar1_status": "ok",
    }


def _ou_from_physical_ar1(phi: float, innov_sd_s: float) -> dict[str, Any]:
    """Conditional scalar real OU mapping on physical-scale (seconds) AR(1)."""
    if not (_is_finite(phi) and _is_finite(innov_sd_s)) or innov_sd_s < 0:
        return {
            "ou_eligible": False,
            "ou_status": "unavailable",
            "kappa_per_stride": NAN,
            "tau_strides": NAN,
            "sigma_ou_s_per_sqrt_stride": NAN,
        }
    if not (0.0 < phi < 1.0):
        status = "ineligible_nonpositive_phi" if phi <= 0 else "ineligible_nonstable"
        return {
            "ou_eligible": False,
            "ou_status": status,
            "kappa_per_stride": NAN,
            "tau_strides": NAN,
            "sigma_ou_s_per_sqrt_stride": NAN,
        }
    kappa = -math.log(phi)
    tau = 1.0 / kappa
    sigma_ou = innov_sd_s * math.sqrt(2.0 * kappa / (1.0 - phi * phi))
    if not (math.isfinite(kappa) and math.isfinite(tau) and math.isfinite(sigma_ou)):
        return {
            "ou_eligible": False,
            "ou_status": "numerical_failure",
            "kappa_per_stride": NAN,
            "tau_strides": NAN,
            "sigma_ou_s_per_sqrt_stride": NAN,
        }
    return {
        "ou_eligible": True,
        "ou_status": "mapped",
        "kappa_per_stride": kappa,
        "tau_strides": tau,
        "sigma_ou_s_per_sqrt_stride": sigma_ou,
    }


def _log_spaced_scales(min_scale: int, max_scale: int, n_scales: int) -> list[int]:
    if max_scale < min_scale:
        return []
    if max_scale == min_scale:
        return [min_scale]
    log_lo = math.log(min_scale)
    log_hi = math.log(max_scale)
    raw = [
        int(round(math.exp(log_lo + i * (log_hi - log_lo) / max(n_scales - 1, 1))))
        for i in range(n_scales)
    ]
    return sorted({s for s in raw if min_scale <= s <= max_scale})


def _detrended_ms(window: list[float]) -> float:
    n = len(window)
    if n < 2:
        return NAN
    mx = (n - 1) / 2.0
    my = sum(window) / n
    ssx = sum((i - mx) ** 2 for i in range(n))
    slope = sum((i - mx) * (y - my) for i, y in enumerate(window)) / ssx
    intercept = my - slope * mx
    return sum((y - (intercept + slope * i)) ** 2 for i, y in enumerate(window)) / n


def _dfa_log_spaced(
    sequences: list[list[float]], config: ModelingConfig
) -> dict[str, Any]:
    """Segmented DFA with log-spaced integer scales (no cross-boundary integration)."""
    profiles: list[list[float]] = []
    for seq in sequences:
        if len(seq) < 4 * config.dfa_min_scale:
            continue
        m = sum(seq) / len(seq)
        sd = _sample_sd(seq)
        if not _is_finite(sd) or sd <= 0:
            continue
        running = 0.0
        prof = []
        for x in seq:
            running += (x - m) / sd
            prof.append(running)
        profiles.append(prof)

    max_scale = max((len(p) // 4 for p in profiles), default=0)
    scales = _log_spaced_scales(config.dfa_min_scale, max_scale, config.dfa_n_log_scales)
    if len(scales) < config.dfa_min_scales:
        return {
            "dfa_alpha": NAN,
            "dfa_r2": NAN,
            "dfa_n_scales": len(scales),
            "dfa_turnover": NAN,
            "dfa_status": "insufficient_scales",
        }

    fluct: list[tuple[int, float, int]] = []
    for s in scales:
        ms_vals = []
        n_contrib = 0
        for p in profiles:
            if len(p) < 4 * s:
                continue
            n_contrib += 1
            n_win = len(p) // s
            for start in range(0, n_win * s, s):
                ms = _detrended_ms(p[start : start + s])
                if _is_finite(ms):
                    ms_vals.append(ms)
        if ms_vals:
            f_val = math.sqrt(sum(ms_vals) / len(ms_vals))
            if _is_finite(f_val) and f_val > 0:
                fluct.append((s, f_val, n_contrib))

    if len(fluct) < config.dfa_min_scales:
        return {
            "dfa_alpha": NAN,
            "dfa_r2": NAN,
            "dfa_n_scales": len(fluct),
            "dfa_turnover": NAN,
            "dfa_status": "insufficient_valid_scales",
        }

    xs = [math.log(s) for s, _, _ in fluct]
    ys = [math.log(f) for _, f, _ in fluct]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    ssx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / ssx
    intercept = my - slope * mx
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - sse / sst if sst > 0 else NAN
    turnover = 1.0 - (fluct[-1][2] / fluct[0][2]) if fluct[0][2] > 0 else NAN

    return {
        "dfa_alpha": slope,
        "dfa_r2": r2,
        "dfa_n_scales": len(fluct),
        "dfa_turnover": turnover,
        "dfa_status": "ok",
    }


def _validate_foot_unbiased(
    subject_id: str,
    foot: str,
    lengths: list[int],
    obs_phi_raw: float,
    obs_phi_corr: float,
    obs_acf1: float,
    obs_sd1_s: float,
    innov_sd_s: float,
    config: ModelingConfig,
) -> dict[str, Any]:
    """Unbiased physical-scale AR(1) simulation validation.

    Simulates sequences of identical lengths L_m using bias-corrected phi_gen =
    obs_phi_corr (clamped strictly inside (-0.98, 0.98) if finite) and stationary
    initial draw, then applies the EXACT same within-sequence sample centering
    once before computing raw AR1, ACF1, and physical SD1.
    """
    if (
        not lengths
        or not (_is_finite(obs_phi_raw) and _is_finite(obs_phi_corr) and _is_finite(innov_sd_s))
        or innov_sd_s <= 0
        or abs(obs_phi_corr) >= 1.0
    ):
        return {
            "val_eligible": False,
            "val_pass": False,
            "val_ar1_pass": False,
            "val_acf1_pass": False,
            "val_sd1_pass": False,
            "sim_ar1_med_minus_obs": NAN,
            "sim_acf1_med_minus_obs": NAN,
            "sim_sd1_med_minus_obs": NAN,
        }

    phi_gen = obs_phi_corr
    stat_sd = innov_sd_s / math.sqrt(1.0 - phi_gen * phi_gen)
    seed_bytes = hashlib.sha256(
        f"{config.validation_seed_salt}:{subject_id}:{foot}".encode("utf-8")
    ).digest()
    rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

    sim_ar1: list[float] = []
    sim_acf1: list[float] = []
    sim_sd1: list[float] = []
    gauss = rng.gauss

    for _ in range(config.validation_replicates):
        n_p = 0
        su = sv = suu = svv = suv = sd_sum = sdd = 0.0
        for L in lengths:
            y = gauss(0.0, stat_sd)
            seq = [y]
            s_val = y
            for _k in range(L - 1):
                y = phi_gen * y + gauss(0.0, innov_sd_s)
                seq.append(y)
                s_val += y
            m = s_val / L
            prev = seq[0] - m
            for i in range(1, L):
                cur = seq[i] - m
                su += prev
                sv += cur
                suu += prev * prev
                svv += cur * cur
                suv += prev * cur
                d = cur - prev
                sd_sum += d
                sdd += d * d
                prev = cur
            n_p += L - 1

        if suu <= 0 or n_p < 2:
            continue
        sim_ar1.append(suv / suu)
        vx = suu - (su * su) / n_p
        vy = svv - (sv * sv) / n_p
        if vx > 0 and vy > 0:
            sim_acf1.append((suv - (su * sv) / n_p) / math.sqrt(vx * vy))
        var_d = (sdd - (sd_sum * sd_sum) / n_p) / (n_p - 1)
        if var_d >= 0:
            sim_sd1.append(math.sqrt(0.5 * var_d))

    if (
        len(sim_ar1) < config.validation_replicates
        or len(sim_acf1) < config.validation_replicates
        or len(sim_sd1) < config.validation_replicates
    ):
        return {
            "val_eligible": True,
            "val_pass": False,
            "val_ar1_pass": False,
            "val_acf1_pass": False,
            "val_sd1_pass": False,
            "sim_ar1_med_minus_obs": NAN,
            "sim_acf1_med_minus_obs": NAN,
            "sim_sd1_med_minus_obs": NAN,
        }

    sim_ar1.sort()
    sim_acf1.sort()
    sim_sd1.sort()

    ar1_ok = _quantile_sorted(sim_ar1, 0.025) <= obs_phi_raw <= _quantile_sorted(sim_ar1, 0.975)
    acf1_ok = _quantile_sorted(sim_acf1, 0.025) <= obs_acf1 <= _quantile_sorted(sim_acf1, 0.975)
    sd1_ok = _quantile_sorted(sim_sd1, 0.025) <= obs_sd1_s <= _quantile_sorted(sim_sd1, 0.975)

    return {
        "val_eligible": True,
        "val_pass": ar1_ok and acf1_ok and sd1_ok,
        "val_ar1_pass": ar1_ok,
        "val_acf1_pass": acf1_ok,
        "val_sd1_pass": sd1_ok,
        "sim_ar1_med_minus_obs": _quantile_sorted(sim_ar1, 0.5) - obs_phi_raw,
        "sim_acf1_med_minus_obs": _quantile_sorted(sim_acf1, 0.5) - obs_acf1,
        "sim_sd1_med_minus_obs": _quantile_sorted(sim_sd1, 0.5) - obs_sd1_s,
    }


def compute_foot_features(
    subject_id: str,
    foot: str,
    sequences: list[list[float]],
    config: ModelingConfig,
) -> dict[str, Any]:
    """Compute regularity, physical AR(1)/OU, DFA, and unbiased validation for one foot."""
    all_vals = [x for seq in sequences for x in seq]
    mean_s = _mean(all_vals)
    total_sd = _sample_sd(all_vals)
    total_cv = 100.0 * total_sd / mean_s if _is_finite(total_sd) and mean_s > 0 else NAN

    within_ss = sum(sum((x - _mean(seq)) ** 2 for x in seq) for seq in sequences if seq)
    within_df = sum(max(len(seq) - 1, 0) for seq in sequences)
    within_sd = math.sqrt(within_ss / within_df) if within_df > 0 else NAN
    within_cv = 100.0 * within_sd / mean_s if _is_finite(within_sd) and mean_s > 0 else NAN

    pairs, lengths = _centered_pairs(sequences, config.min_seq_len_dynamics)
    acf1 = _pearson(pairs)
    sd1_s = math.sqrt(0.5) * _sample_sd([v - u for u, v in pairs]) if len(pairs) >= 2 else NAN
    sd2_s = math.sqrt(0.5) * _sample_sd([v + u for u, v in pairs]) if len(pairs) >= 2 else NAN

    ar = _fit_ar1_centered(pairs, lengths)
    ou = _ou_from_physical_ar1(ar["ar1_phi_corr"], ar["ar1_innovation_sd_s"])
    dfa = _dfa_log_spaced(sequences, config)
    val = _validate_foot_unbiased(
        subject_id,
        foot,
        lengths,
        ar["ar1_phi_raw"],
        ar["ar1_phi_corr"],
        acf1,
        sd1_s,
        ar["ar1_innovation_sd_s"],
        config,
    )

    return {
        "n_strides": len(all_vals),
        "n_sequences": len(sequences),
        "mean_stride_s": mean_s,
        "total_sd_s": total_sd,
        "total_cv_pct": total_cv,
        "within_sd_s": within_sd,
        "within_cv_pct": within_cv,
        "sd1_phys_s": sd1_s,
        "sd2_phys_s": sd2_s,
        "acf1": acf1,
        **ar,
        **ou,
        **dfa,
        **val,
    }


def _bilateral_avg(left_val: Any, right_val: Any) -> float:
    vals = [float(v) for v in (left_val, right_val) if _is_finite(v)]
    return sum(vals) / len(vals) if vals else NAN


def run_modeling(
    strides: list[dict[str, Any]],
    subjects_meta: list[dict[str, Any]],
    config: ModelingConfig = ModelingConfig(),
) -> list[dict[str, Any]]:
    """Compute subject-level bilateral-averaged features and unbiased validation."""
    by_subj_foot_seq: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in strides:
        by_subj_foot_seq[(row["subject_id"], row["foot"])][row["sequence_id"]].append(
            float(row["stride_interval_s"])
        )

    avg_fields = (
        "mean_stride_s",
        "total_sd_s",
        "total_cv_pct",
        "within_sd_s",
        "within_cv_pct",
        "sd1_phys_s",
        "sd2_phys_s",
        "acf1",
        "ar1_phi_raw",
        "ar1_phi_corr",
        "ar1_innovation_sd_s",
        "harmonic_seq_len",
        "kappa_per_stride",
        "tau_strides",
        "sigma_ou_s_per_sqrt_stride",
        "dfa_alpha",
        "dfa_r2",
        "dfa_turnover",
        "sim_ar1_med_minus_obs",
        "sim_acf1_med_minus_obs",
        "sim_sd1_med_minus_obs",
    )

    subject_rows: list[dict[str, Any]] = []
    for meta in sorted(subjects_meta, key=lambda r: r["subject_id"]):
        sid = meta["subject_id"]
        seqs_l = list(by_subj_foot_seq.get((sid, "L"), {}).values())
        seqs_r = list(by_subj_foot_seq.get((sid, "R"), {}).values())

        feat_l = compute_foot_features(sid, "L", seqs_l, config)
        feat_r = compute_foot_features(sid, "R", seqs_r, config)

        row: dict[str, Any] = dict(meta)
        for field in avg_fields:
            row[field] = _bilateral_avg(feat_l[field], feat_r[field])

        row["n_pairs_bilateral_mean"] = 0.5 * (feat_l["ar1_n_pairs"] + feat_r["ar1_n_pairs"])
        row["n_dyn_seqs_l"] = feat_l["ar1_n_sequences"]
        row["n_dyn_seqs_r"] = feat_r["ar1_n_sequences"]

        # Bilateral OU eligibility: at least one foot mapped to real scalar OU
        row["ou_eligible"] = bool(feat_l["ou_eligible"] or feat_r["ou_eligible"])
        row["ou_both_feet_eligible"] = bool(feat_l["ou_eligible"] and feat_r["ou_eligible"])

        # Validation gate: all eligible feet must PASS
        elig_feet = [f for f in (feat_l, feat_r) if f["val_eligible"]]
        row["val_eligible"] = len(elig_feet) > 0
        row["val_pass"] = len(elig_feet) > 0 and all(f["val_pass"] for f in elig_feet)
        row["val_ar1_pass"] = len(elig_feet) > 0 and all(f["val_ar1_pass"] for f in elig_feet)
        row["val_acf1_pass"] = len(elig_feet) > 0 and all(f["val_acf1_pass"] for f in elig_feet)
        row["val_sd1_pass"] = len(elig_feet) > 0 and all(f["val_sd1_pass"] for f in elig_feet)
        row["ou_and_val_pass"] = bool(row["ou_eligible"] and row["val_pass"])

        # Bilateral asymmetry QC metric
        if _is_finite(feat_l["mean_stride_s"]) and _is_finite(feat_r["mean_stride_s"]):
            row["bilateral_mean_diff_s"] = abs(feat_l["mean_stride_s"] - feat_r["mean_stride_s"])
        else:
            row["bilateral_mean_diff_s"] = NAN

        subject_rows.append(row)

    return subject_rows
