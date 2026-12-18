"""Unit and integration tests for the Parkinson's Gait Analysis Pipeline."""
from __future__ import annotations

import math
import random
import unittest
from pathlib import Path

from gait_pipeline.modeling import (
    ModelingConfig,
    _fit_ar1_centered,
    _ou_from_physical_ar1,
    _validate_foot_unbiased,
    compute_foot_features,
)
from gait_pipeline.preprocessing import (
    PreprocessingConfig,
    compute_adaptive_thresholds,
    detect_hysteresis_debounced_events,
    parse_demographics_txt,
    reconstruct_foot_strides,
)
from gait_pipeline.statistics import (
    correlation_with_inference,
    fit_ols_hc3,
    group_comparison_table,
)


class TestGaitPreprocessing(unittest.TestCase):
    def test_adaptive_thresholds_scale_with_force(self):
        cfg = PreprocessingConfig(on_rel_frac=0.05, off_rel_frac=0.02, on_min_newton=15.0, off_min_newton=10.0)
        # Light subject: p95 = 500 N -> T_on = 25 N, T_off = 10 N
        f_ref_l, t_on_l, t_off_l = compute_adaptive_thresholds([0.0] * 50 + [500.0] * 50, cfg)
        self.assertAlmostEqual(f_ref_l, 500.0)
        self.assertAlmostEqual(t_on_l, 25.0)
        self.assertAlmostEqual(t_off_l, 10.0)
        # Heavy subject: p95 = 1200 N -> T_on = 60 N, T_off = 24 N
        f_ref_h, t_on_h, t_off_h = compute_adaptive_thresholds([0.0] * 50 + [1200.0] * 50, cfg)
        self.assertAlmostEqual(f_ref_h, 1200.0)
        self.assertAlmostEqual(t_on_h, 60.0)
        self.assertAlmostEqual(t_off_h, 24.0)

    def test_hysteresis_and_debounce_suppress_chatter(self):
        # 100 Hz signal: swing (0 N), 1-sample spike to 50 N (chatter), real stance (500 N for 0.6s),
        # 1-sample drop to 0 N (chatter), back to swing (0 N)
        times = [i * 0.01 for i in range(150)]
        force = [0.0] * 150
        force[10] = 50.0  # 1-sample spike -> must be suppressed
        for i in range(30, 90):
            force[i] = 500.0
        force[60] = 0.0   # 1-sample drop inside stance -> must be suppressed
        events = detect_hysteresis_debounced_events(times, force, t_on=30.0, t_off=15.0, min_dwell_s=0.08)
        self.assertEqual([(e["direction"], e["sample_index"]) for e in events], [("ON", 30), ("OFF", 90)])

    def test_physiological_bounds_reject_impossible_swing(self):
        cfg = PreprocessingConfig(min_stride_s=0.40, max_stride_s=2.50, min_stance_s=0.15, min_swing_s=0.15)
        own = [
            {"sample_index": 0, "timestamp_s": 0.00, "direction": "ON", "force_N": 50.0},
            {"sample_index": 99, "timestamp_s": 0.99, "direction": "OFF", "force_N": 5.0},
            {"sample_index": 100, "timestamp_s": 1.00, "direction": "ON", "force_N": 50.0},  # swing = 0.01s!
        ]
        opp = [{"sample_index": 50, "timestamp_s": 0.50, "direction": "ON", "force_N": 50.0}]
        strides, counts = reconstruct_foot_strides(
            "Rec1", "S1", "Ga", "Control", "L", own, opp, 800.0, 40.0, 16.0, cfg
        )
        self.assertEqual(len(strides), 0)
        self.assertEqual(counts["reject_swing_too_short"], 1)

    def test_demographics_parser(self):
        txt = (
            "ID\tStudy\tGroup\tSubjnum\tGender\tAge\tHeight\tWeight\tHoehnYahr\tUPDRS\tUPDRSM\tTUAG\tSpeed_01\n"
            "GaPt04\tGa\t1\t4\t1\t68\t1.71\tNaN\t2.5\t25\t8\t11.00\t0.642\n"
            "GaCo01\tGa\t2\t1\t2\t65\t1.65\t62\t0\t0\t0\t8.50\t1.200\n"
        )
        parsed = parse_demographics_txt(txt)
        self.assertEqual(parsed["GaPt04"]["group"], "PD")
        self.assertIsNone(parsed["GaPt04"]["weight"])
        self.assertAlmostEqual(parsed["GaPt04"]["speed_01"], 0.642)
        self.assertEqual(parsed["GaCo01"]["group"], "Control")
        self.assertEqual(parsed["GaCo01"]["gender_female"], 1.0)


class TestGaitModeling(unittest.TestCase):
    def test_physical_ou_decouples_sigma_from_kappa(self):
        # Two processes with identical phi=0.5 (same kappa) but 2x different physical innovation SD
        ou1 = _ou_from_physical_ar1(0.5, 0.04)
        ou2 = _ou_from_physical_ar1(0.5, 0.08)
        self.assertTrue(ou1["ou_eligible"] and ou2["ou_eligible"])
        self.assertAlmostEqual(ou1["kappa_per_stride"], ou2["kappa_per_stride"])
        self.assertAlmostEqual(ou2["sigma_ou_s_per_sqrt_stride"], 2.0 * ou1["sigma_ou_s_per_sqrt_stride"])

    def test_kendall_bias_correction_and_unbiased_validation(self):
        # Simulate synthetic AR(1) sequences of length 20 with true phi=0.45, sigma_eps=0.05s
        rng = random.Random(12345)
        true_phi = 0.45
        sigma_eps = 0.05
        stat_sd = sigma_eps / math.sqrt(1.0 - true_phi**2)
        seqs = []
        for _ in range(15):
            y = rng.gauss(0.0, stat_sd)
            seq = [1.1 + y]
            for _k in range(19):
                y = true_phi * y + rng.gauss(0.0, sigma_eps)
                seq.append(1.1 + y)
            seqs.append(seq)

        cfg = ModelingConfig(min_seq_len_dynamics=10, validation_replicates=200)
        feat = compute_foot_features("Synth1", "L", seqs, cfg)
        # Kendall-corrected phi should be closer to true_phi than raw demeaned phi
        self.assertGreater(feat["ar1_phi_corr"], feat["ar1_phi_raw"])
        # Unbiased validation should pass with minimal systematic bias
        self.assertLess(abs(feat["sim_ar1_med_minus_obs"]), 0.04)
        self.assertTrue(feat["val_eligible"])
        self.assertTrue(feat["val_pass"])


class TestGaitStatistics(unittest.TestCase):
    def test_unified_holm_covers_all_4_primary_outcomes(self):
        rows = [
            {"group": "Control", "total_sd_s": 0.04 + 0.002 * i, "total_cv_pct": 4.0 + 0.2 * i,
             "within_sd_s": 0.038 + 0.002 * i, "within_cv_pct": 3.8 + 0.2 * i}
            for i in range(15)
        ] + [
            {"group": "PD", "total_sd_s": 0.07 + 0.002 * i, "total_cv_pct": 7.0 + 0.2 * i,
             "within_sd_s": 0.068 + 0.002 * i, "within_cv_pct": 6.8 + 0.2 * i}
            for i in range(15)
        ]
        fam = ("total_sd_s", "total_cv_pct", "within_sd_s", "within_cv_pct")
        tbl = group_comparison_table(rows, fam, "test", holm_family=fam, resamples=200)
        for r in tbl:
            self.assertTrue(r["in_holm_family"])
            self.assertTrue(math.isfinite(r["welch_p_holm"]))
            self.assertTrue(math.isfinite(r["mw_p_holm"]))
            self.assertLess(r["welch_p_holm"], 0.001)

    def test_ols_hc3_recovers_exact_beta(self):
        # y = 2.0 + 3.0 * x1 - 1.5 * x2 + tiny noise
        rng = random.Random(42)
        design, y = [], []
        for i in range(40):
            x1 = 1.0 if i >= 20 else 0.0
            x2 = (i % 10) * 0.5
            design.append([1.0, x1, x2])
            y.append(2.0 + 3.0 * x1 - 1.5 * x2 + rng.gauss(0.0, 0.05))
        fit = fit_ols_hc3(design, y, target_col=1)
        self.assertEqual(fit["status"], "ok")
        self.assertEqual(fit["hc3_status"], "ok")
        self.assertAlmostEqual(fit["beta_pd_minus_control"], 3.0, delta=0.1)
        self.assertLess(fit["p_hc3"], 1e-10)

    def test_correlation_with_inference(self):
        xs = [float(i) for i in range(1, 21)]
        ys = [2.0 * x + 1.0 for x in xs]
        res = correlation_with_inference(xs, ys, tag="test_corr", resamples=200)
        self.assertAlmostEqual(res["pearson_r"], 1.0)
        self.assertAlmostEqual(res["spearman_rho"], 1.0)
        self.assertAlmostEqual(res["pearson_p"], 0.0)


if __name__ == "__main__":
    unittest.main()
