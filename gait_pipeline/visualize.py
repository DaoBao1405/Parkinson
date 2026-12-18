"""Generate 5 minimalist, easy-to-read Vietnamese PNG figures (300 DPI) for Chapter 4."""
from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "analysis_outputs" / "results"
FIG_DIR = DATA_DIR / "figures"

COL_CTRL = "#4C6B8A"
COL_PD = "#C85A32"
COL_MUTED = "#9AA5B1"
COL_GRID = "#ECEFF2"
COL_TEXT = "#1F2933"


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 10,
            "axes.labelsize": 10.5,
            "axes.edgecolor": "#B0B8C1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COL_TEXT,
            "ytick.color": COL_TEXT,
            "text.color": COL_TEXT,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _f(val: str) -> float:
    if val is None or val == "":
        return float("nan")
    return float(val)


def fig1_cv_and_regression(subs: list[dict[str, str]], ols: list[dict[str, str]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Panel A: Clean boxplot + light jitter + direct mean label
    ctrl = [_f(r["total_cv_pct"]) for r in subs if r["group"] == "Control"]
    pd = [_f(r["total_cv_pct"]) for r in subs if r["group"] == "PD"]
    rng = random.Random(42)

    bp = ax1.boxplot(
        [ctrl, pd],
        positions=[0, 1],
        widths=0.38,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"color": "#7B8794", "linewidth": 1.0},
        capprops={"color": "#7B8794", "linewidth": 1.0},
    )
    for patch, col in zip(bp["boxes"], (COL_CTRL, COL_PD)):
        patch.set_facecolor(col)
        patch.set_alpha(0.22)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.2)

    for idx, (vals, col) in enumerate(((ctrl, COL_CTRL), (pd, COL_PD))):
        xs = [idx + rng.uniform(-0.11, 0.11) for _ in vals]
        ax1.scatter(xs, vals, color=col, alpha=0.38, s=16, edgecolors="none", zorder=2)
        m = float(np.mean(vals))
        ax1.scatter([idx], [m], color=col, edgecolor="white", linewidth=1.0, marker="D", s=55, zorder=5)
        ax1.text(idx + 0.24, m, f"TB: {m:.2f}%", va="center", ha="left", fontsize=9, fontweight="bold", color=col)

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([f"Đối chứng\n(n = {len(ctrl)})", f"Parkinson\n(n = {len(pd)})"])
    ax1.set_xlim(-0.45, 1.65)
    ax1.set_ylabel("CV toàn bộ (%)")
    ax1.set_title("(a) Phân bố CV toàn bộ")
    ax1.grid(axis="y", color=COL_GRID, linewidth=0.8)
    ax1.set_axisbelow(True)

    # Panel B: Only 4 clean rows (Before speed M2 vs After speed M3)
    lookup = {(r["outcome"], r["model"]): r for r in ols}
    items = [
        ("total_cv_pct", "M2_study_age_gender", "CV toàn bộ\n(chưa hiệu chỉnh tốc độ)"),
        ("total_cv_pct", "M3_study_age_gender_speed", "CV toàn bộ\n(đã hiệu chỉnh tốc độ)"),
        ("within_cv_pct", "M2_study_age_gender", "CV trong chuỗi\n(chưa hiệu chỉnh tốc độ)"),
        ("within_cv_pct", "M3_study_age_gender_speed", "CV trong chuỗi\n(đã hiệu chỉnh tốc độ)"),
    ]
    ys = [3, 2, 0.8, -0.2]
    ax2.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    for y, (out, mod, _lbl) in zip(ys, items):
        row = lookup[(out, mod)]
        beta = _f(row["beta_pd_minus_control"])
        se = _f(row["se_hc3"])
        p = _f(row["p_hc3"])
        ci = 1.975 * se
        sig = p < 0.05
        col = COL_PD if sig else COL_MUTED
        ax2.errorbar(
            beta, y, xerr=ci, fmt="o", color=col, ecolor=col,
            elinewidth=2.2 if sig else 1.5, capsize=4, markersize=7 if sig else 5.5, zorder=4
        )
        ax2.text(
            beta + ci + 0.08, y, f"+{beta:.2f}% (p = {p:.3f})",
            va="center", ha="left", fontsize=9.2, color=col,
            fontweight="bold" if sig else "normal",
        )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([x[2] for x in items], fontsize=9.2)
    ax2.set_xlabel("Parkinson cao hơn Đối chứng (điểm %, KTC 95%)")
    ax2.set_xlim(-0.35, 3.25)
    ax2.set_ylim(-0.85, 3.65)
    ax2.set_title("(b) Chênh lệch CV khi kiểm soát tốc độ đi")
    ax2.grid(axis="x", color=COL_GRID, linewidth=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig4_1_phan_bo_cv_va_hoi_quy.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig2_short_range_and_tau(subs: list[dict[str, str]], stats: list[dict[str, str]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: Clean 2-row forest plot (ACF1 and AR(1) corrected only)
    by_feat = {r["feature"]: r for r in stats}
    feats = [
        ("acf1", "ACF1"),
        ("ar1_phi_corr", "AR(1)\nhiệu chỉnh"),
    ]
    ys = [1, 0]
    ax1.axvline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    for y, (f_key, _lbl) in zip(ys, feats):
        r = by_feat[f_key]
        diff = _f(r["diff_control_minus_pd"])
        lo = _f(r["ci95_lo"])
        hi = _f(r["ci95_hi"])
        p = _f(r["welch_p"])
        ax1.errorbar(
            diff, y, xerr=[[diff - lo], [hi - diff]], fmt="o",
            color=COL_CTRL, ecolor=COL_CTRL, elinewidth=2.2, capsize=4.5, markersize=7.5, zorder=4
        )
        ax1.text(hi + 0.006, y, f"+{diff:.3f}\n(p = {p:.3f})", va="center", fontsize=9.2, fontweight="bold", color=COL_CTRL)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([x[1] for x in feats], fontsize=10)
    ax1.set_xlabel("Đối chứng cao hơn Parkinson")
    ax1.set_xlim(-0.015, 0.19)
    ax1.set_ylim(-0.6, 1.6)
    ax1.set_title("(a) Phụ thuộc ngắn hạn (KTC 95%)")
    ax1.grid(axis="x", color=COL_GRID, linewidth=0.8)
    ax1.set_axisbelow(True)

    # Panel B: Clean boxplot of tau with direct mean labels
    ctrl_t = [_f(r["tau_strides"]) for r in subs if r["group"] == "Control" and r["ou_eligible"] == "True"]
    pd_t = [_f(r["tau_strides"]) for r in subs if r["group"] == "PD" and r["ou_eligible"] == "True"]
    rng = random.Random(7)

    bp = ax2.boxplot(
        [ctrl_t, pd_t],
        positions=[0, 1],
        widths=0.38,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"color": "#7B8794", "linewidth": 1.0},
        capprops={"color": "#7B8794", "linewidth": 1.0},
    )
    for patch, col in zip(bp["boxes"], (COL_CTRL, COL_PD)):
        patch.set_facecolor(col)
        patch.set_alpha(0.22)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.2)
    for idx, (vals, col) in enumerate(((ctrl_t, COL_CTRL), (pd_t, COL_PD))):
        xs = [idx + rng.uniform(-0.11, 0.11) for _ in vals]
        ax2.scatter(xs, vals, color=col, alpha=0.38, s=16, edgecolors="none", zorder=2)
        m = float(np.mean(vals))
        ax2.scatter([idx], [m], color=col, edgecolor="white", linewidth=1.0, marker="D", s=55, zorder=5)
        ax2.text(idx + 0.24, m, f"TB: {m:.2f}", va="center", ha="left", fontsize=9.2, fontweight="bold", color=col)

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([f"Đối chứng\n(n = {len(ctrl_t)})", f"Parkinson\n(n = {len(pd_t)})"])
    ax2.set_xlim(-0.45, 1.65)
    ax2.set_ylabel("Thời gian đặc trưng τ (stride)")
    ax2.set_title("(b) Thời gian đặc trưng τ (p = 0.0067)")
    ax2.grid(axis="y", color=COL_GRID, linewidth=0.8)
    ax2.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig4_2_dong_luc_ngan_han_va_ou.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig3_physical_ou_decoupling(subs: list[dict[str, str]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    ou = [r for r in subs if r["ou_eligible"] == "True"]

    for grp, col, lbl in (("Control", COL_CTRL, "Đối chứng"), ("PD", COL_PD, "Parkinson")):
        sub = [r for r in ou if r["group"] == grp]
        x1 = [_f(r["within_sd_s"]) for r in sub]
        y1 = [_f(r["sigma_ou_s_per_sqrt_stride"]) for r in sub]
        ax1.scatter(x1, y1, color=col, alpha=0.6, s=26, label=lbl, edgecolors="none")

        x2 = [_f(r["kappa_per_stride"]) for r in sub]
        ax2.scatter(x2, y1, color=col, alpha=0.6, s=26, edgecolors="none")

    all_x1 = np.array([_f(r["within_sd_s"]) for r in ou])
    all_y = np.array([_f(r["sigma_ou_s_per_sqrt_stride"]) for r in ou])
    m1, b1 = np.polyfit(all_x1, all_y, 1)
    xs1 = np.linspace(all_x1.min(), all_x1.max(), 100)
    ax1.plot(xs1, m1 * xs1 + b1, color="#333333", linestyle="--", linewidth=1.3)
    ax1.text(0.06, 0.90, "r = 0.87 (p < 0.001)", transform=ax1.transAxes, fontsize=10, fontweight="bold")
    ax1.set_xlabel("SD trong chuỗi (giây)")
    ax1.set_ylabel("Độ khuếch tán σ (giây/√stride)")
    ax1.set_title("(a) σ gắn chặt với biên độ biến thiên")
    ax1.grid(color=COL_GRID, linewidth=0.8)
    ax1.set_axisbelow(True)

    all_x2 = np.array([_f(r["kappa_per_stride"]) for r in ou])
    m2, b2 = np.polyfit(all_x2, all_y, 1)
    xs2 = np.linspace(all_x2.min(), all_x2.max(), 100)
    ax2.plot(xs2, m2 * xs2 + b2, color="#333333", linestyle="--", linewidth=1.3)
    ax2.text(0.06, 0.90, "r = 0.43", transform=ax2.transAxes, fontsize=10, fontweight="bold")
    ax2.set_xlabel("Tốc độ kéo về κ (stride⁻¹)")
    ax2.set_ylabel("Độ khuếch tán σ (giây/√stride)")
    ax2.set_title("(b) κ và σ tách biệt trên thang vật lý")
    ax2.grid(color=COL_GRID, linewidth=0.8)
    ax2.set_axisbelow(True)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=2.2)
    out_path = FIG_DIR / "fig4_3_tach_biet_kappa_sigma.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig4_observed_vs_simulated(subs: list[dict[str, str]]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    specs = [
        ("ar1_phi_raw", "sim_ar1_med_minus_obs", "val_ar1_pass", "AR(1): 163/163 đạt", "Quan sát", "Mô phỏng"),
        ("acf1", "sim_acf1_med_minus_obs", "val_acf1_pass", "ACF1: 161/163 đạt", "Quan sát", "Mô phỏng"),
        ("sd1_phys_s", "sim_sd1_med_minus_obs", "val_sd1_pass", "SD1: 150/163 đạt", "Quan sát (giây)", "Mô phỏng (giây)"),
    ]
    for ax, (obs_col, diff_col, pass_col, title, xlabel, ylabel) in zip(axes, specs):
        xs_all, ys_all = [], []
        for grp, col in (("Control", COL_CTRL), ("PD", COL_PD)):
            for passed, marker, sz in ((True, "o", 24), (False, "X", 50)):
                pts = [
                    (_f(r[obs_col]), _f(r[obs_col]) + _f(r[diff_col]))
                    for r in subs
                    if r["group"] == grp and (r[pass_col] == "True") == passed
                    and math.isfinite(_f(r[obs_col])) and math.isfinite(_f(r[diff_col]))
                ]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                xs_all.extend(xs)
                ys_all.extend(ys)
                ax.scatter(
                    xs, ys, color=col, marker=marker, s=sz,
                    alpha=0.72 if passed else 0.95,
                    edgecolors="white" if not passed else "none",
                    linewidth=0.5, zorder=4 if not passed else 3,
                )
        lo = min(min(xs_all), min(ys_all))
        hi = max(max(xs_all), max(ys_all))
        pad = 0.06 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="#555555", linestyle="--", linewidth=1.1, zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.grid(color=COL_GRID, linewidth=0.7)
        ax.set_axisbelow(True)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_CTRL, markersize=7.5, label="Đối chứng"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_PD, markersize=7.5, label="Parkinson"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=7, label="Đạt kiểm tra"),
        plt.Line2D([0], [0], marker="X", color="w", markerfacecolor="#555555", markersize=8, label="Không đạt"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.05), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.8)
    out_path = FIG_DIR / "fig4_4_quan_sat_mo_phong.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def fig5_clinical_hoehn_yahr(subs: list[dict[str, str]]) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9))
    pd_rows = [r for r in subs if r["group"] == "PD" and r["hoehnyahr"] != ""]
    stages = sorted({float(r["hoehnyahr"]) for r in pd_rows})
    stage_labels = [f"{s:g}" for s in stages]
    rng = random.Random(19)

    for ax, col_name, ylabel, title, note in (
        (ax1, "total_cv_pct", "CV toàn bộ (%)", "(a) CV toàn bộ theo giai đoạn bệnh", "ρ = 0.31 (p = 0.003)"),
        (ax2, "sigma_ou_s_per_sqrt_stride", "Độ khuếch tán σ (giây/√stride)", "(b) Độ khuếch tán σ theo giai đoạn bệnh", "ρ = 0.24 (p = 0.025)"),
    ):
        groups = [
            [_f(r[col_name]) for r in pd_rows if float(r["hoehnyahr"]) == st and math.isfinite(_f(r[col_name]))]
            for st in stages
        ]
        pos = list(range(len(stages)))
        means = [float(np.mean(g)) for g in groups]
        ses = [float(np.std(g, ddof=1) / math.sqrt(len(g))) if len(g) > 1 else 0.0 for g in groups]

        for idx, vals in enumerate(groups):
            xs = [idx + rng.uniform(-0.10, 0.10) for _ in vals]
            ax.scatter(xs, vals, color=COL_PD, alpha=0.28, s=20, edgecolors="none", zorder=2)

        ax.errorbar(
            pos, means, yerr=ses, fmt="o-", color=COL_PD, ecolor=COL_PD,
            linewidth=2.2, elinewidth=1.8, capsize=5, markersize=8,
            markeredgecolor="white", markeredgewidth=1.0, zorder=5
        )
        for idx, (m, se) in enumerate(zip(means, ses)):
            dy = 0.45 if col_name == "total_cv_pct" else 0.012
            ax.text(idx, m + se + dy, f"{m:.2f}" if col_name == "total_cv_pct" else f"{m:.3f}",
                    va="bottom", ha="center", fontsize=9.2, fontweight="bold", color=COL_PD)

        ax.set_xticks(pos)
        ax.set_xticklabels([f"H&Y {lbl}\n(n = {len(g)})" for lbl, g in zip(stage_labels, groups)], fontsize=9.5)
        ax.set_xlim(-0.4, len(stages) - 0.35)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.text(0.05, 0.90, note, transform=ax.transAxes, fontsize=9.8, fontweight="bold", color=COL_TEXT)
        ax.grid(axis="y", color=COL_GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    fig.tight_layout(w_pad=2.2)
    out_path = FIG_DIR / "fig4_5_lien_he_lam_sang_pd.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    _setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    subs = [r for r in _read_csv(DATA_DIR / "subject_features.csv") if r["primary_clean_cohort"] == "True"]
    stats = _read_csv(DATA_DIR / "group_statistics_clean163.csv")
    ols = _read_csv(DATA_DIR / "covariate_adjusted_ols_hc3.csv")

    paths = [
        fig1_cv_and_regression(subs, ols),
        fig2_short_range_and_tau(subs, stats),
        fig3_physical_ou_decoupling(subs),
        fig4_observed_vs_simulated(subs),
        fig5_clinical_hoehn_yahr(subs),
    ]
    for p in paths:
        print(f"Saved: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
