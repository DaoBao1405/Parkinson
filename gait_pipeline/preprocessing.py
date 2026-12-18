"""Adaptive Gait Preprocessing: Relative Hysteresis + Minimum Dwell + Demographics.

Key preprocessing stages:
1. Unsupervised, per-foot relative hysteresis (ON >= max(15 N, 5% F_p95),
   OFF < max(10 N, 2% F_p95)) plus minimum phase dwell debounce (0.08 s).
2. A priori physiological bounds on stride (0.40-2.50 s), stance
   (>= 0.15 s), and swing (>= 0.15 s), eliminating chatter artifacts.
3. Automatic detection of byte-identical cross-group duplicates (e.g., JuCo26 /
   JuPt01) directly from raw SHA-256 hashes.
4. Parsing and joining full clinical/demographic covariates (Age, Gender, Height,
   Weight, HoehnYahr, UPDRS, UPDRSM, TUAG, Speed_01) from demographics.txt.
"""
from __future__ import annotations

import csv
import hashlib
import math
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PreprocessingConfig:
    """Unsupervised, a priori biomechanical preprocessing parameters."""

    on_rel_frac: float = 0.05
    off_rel_frac: float = 0.02
    on_min_newton: float = 15.0
    off_min_newton: float = 10.0
    min_dwell_s: float = 0.08
    min_stride_s: float = 0.40
    max_stride_s: float = 2.50
    min_stance_s: float = 0.15
    min_swing_s: float = 0.15
    ref_quantile: float = 0.95


DEMO_FLOAT_FIELDS = (
    "Age",
    "Height",
    "Weight",
    "HoehnYahr",
    "UPDRS",
    "UPDRSM",
    "TUAG",
    "Speed_01",
)


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    s = value.strip()
    if not s or s.lower() == "nan":
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _quantile_sorted(ordered: list[float], q: float) -> float:
    if not ordered:
        return math.nan
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def parse_demographics_txt(text: str) -> dict[str, dict[str, Any]]:
    """Parse documentation/demographics.txt from PhysioNet gaitpdb archive."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("Empty demographics.txt")
    header = [h.strip() for h in lines[0].split("\t")]
    idx = {name: i for i, name in enumerate(header) if name}
    required = ("ID", "Study", "Group", "Gender", *DEMO_FLOAT_FIELDS)
    missing = [c for c in required if c not in idx]
    if missing:
        raise ValueError(f"Missing demographics columns: {missing}")

    records: dict[str, dict[str, Any]] = {}
    for line in lines[1:]:
        cols = line.split("\t")
        sid = cols[idx["ID"]].strip() if idx["ID"] < len(cols) else ""
        if not sid:
            continue
        study = cols[idx["Study"]].strip() if idx["Study"] < len(cols) else ""
        grp_code = cols[idx["Group"]].strip() if idx["Group"] < len(cols) else ""
        # PhysioNet gaitpdb convention: Group 1 = PD, Group 2 = Control
        if grp_code == "1":
            group = "PD"
        elif grp_code == "2":
            group = "Control"
        else:
            group = ""
        gender_code = cols[idx["Gender"]].strip() if idx["Gender"] < len(cols) else ""
        # PhysioNet gaitpdb convention: 1 = Male, 2 = Female
        gender_female = 1.0 if gender_code == "2" else (0.0 if gender_code == "1" else None)

        rec: dict[str, Any] = {
            "subject_id": sid,
            "study": study,
            "group": group,
            "gender_code": gender_code,
            "gender_female": gender_female,
        }
        for field in DEMO_FLOAT_FIELDS:
            raw_val = cols[idx[field]] if idx[field] < len(cols) else None
            rec[field.lower()] = _parse_float(raw_val)
        records[sid] = rec
    return records


def parse_raw_vgrf_bytes(raw_bytes: bytes) -> tuple[list[float], list[float], list[float]]:
    """Parse 19-column PhysioNet VGRF file -> (time_s, left_N, right_N)."""
    times: list[float] = []
    left: list[float] = []
    right: list[float] = []
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 19:
            continue
        t = float(parts[0])
        lf = float(parts[17])
        rf = float(parts[18])
        if not (math.isfinite(t) and math.isfinite(lf) and math.isfinite(rf)):
            raise ValueError("Nonfinite value in raw VGRF recording")
        times.append(t)
        left.append(lf)
        right.append(rf)
    if len(times) < 2:
        raise ValueError("Too few samples in raw VGRF recording")
    return times, left, right


def compute_adaptive_thresholds(
    force: list[float], config: PreprocessingConfig
) -> tuple[float, float, float]:
    """Compute unsupervised (F_ref, T_on, T_off) from a single foot's VGRF."""
    ordered = sorted(force)
    f_ref = _quantile_sorted(ordered, config.ref_quantile)
    t_on = max(config.on_min_newton, config.on_rel_frac * f_ref)
    t_off = max(config.off_min_newton, config.off_rel_frac * f_ref)
    if t_off >= t_on:
        t_off = 0.5 * t_on
    return f_ref, t_on, t_off


def detect_hysteresis_debounced_events(
    times: list[float],
    force: list[float],
    t_on: float,
    t_off: float,
    min_dwell_s: float,
) -> list[dict[str, Any]]:
    """Detect ON/OFF transitions with hysteresis (Schmitt trigger) + dwell debounce.

    Any transient state excursion shorter than `min_dwell_s` is suppressed as
    sensor chatter by removing the short blip (both its entry and exit
    transitions), preserving strict alternating ON/OFF states.
    """
    raw_transitions: list[tuple[int, str]] = []
    state = force[0] >= t_on
    for i in range(1, len(times)):
        if not state and force[i] >= t_on:
            state = True
            raw_transitions.append((i, "ON"))
        elif state and force[i] < t_off:
            state = False
            raw_transitions.append((i, "OFF"))

    # Iteratively prune shortest transient episodes with dwell < min_dwell_s.
    # A transient episode between transition k and k+1 is pruned by removing
    # both k and k+1 (restoring the state prior to k without creating same-direction
    # consecutive transitions).
    transitions = list(raw_transitions)
    if min_dwell_s > 0:
        changed = True
        while changed and len(transitions) >= 2:
            changed = False
            shortest_idx = -1
            shortest_dur = min_dwell_s
            for k in range(len(transitions) - 1):
                dur = times[transitions[k + 1][0]] - times[transitions[k][0]]
                if dur < shortest_dur - 1e-9:
                    shortest_dur = dur
                    shortest_idx = k
            if shortest_idx >= 0:
                del transitions[shortest_idx : shortest_idx + 2]
                changed = True

    events: list[dict[str, Any]] = []
    for idx, direction in transitions:
        events.append(
            {
                "sample_index": idx,
                "timestamp_s": times[idx],
                "direction": direction,
                "force_N": force[idx],
            }
        )
    return events


def reconstruct_foot_strides(
    record_id: str,
    subject_id: str,
    study: str,
    group: str,
    foot: str,
    own_events: list[dict[str, Any]],
    opp_events: list[dict[str, Any]],
    f_ref: float,
    t_on: float,
    t_off: float,
    config: PreprocessingConfig,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Reconstruct continuous physiological strides for one foot."""
    on_events = [e for e in own_events if e["direction"] == "ON"]
    off_events = [e for e in own_events if e["direction"] == "OFF"]
    opp_on = [e for e in opp_events if e["direction"] == "ON"]

    counts = Counter()
    strides: list[dict[str, Any]] = []
    seq_num = 0
    seq_rows: list[dict[str, Any]] = []
    prev_end_sample: int | None = None

    for cand_idx, (start, end) in enumerate(zip(on_events, on_events[1:])):
        counts["candidates"] += 1
        t0, t1 = start["timestamp_s"], end["timestamp_s"]
        s0, s1 = start["sample_index"], end["sample_index"]
        interval = t1 - t0

        offs_in = [e for e in off_events if s0 < e["sample_index"] < s1]
        opps_in = [e for e in opp_on if s0 < e["sample_index"] < s1]

        reasons: list[str] = []
        if len(offs_in) != 1:
            reasons.append("off_count_not_one")
        if len(opps_in) != 1:
            reasons.append("opp_on_count_not_one")
        if not (config.min_stride_s <= interval <= config.max_stride_s):
            reasons.append("stride_out_of_physiological_bounds")

        stance = offs_in[0]["timestamp_s"] - t0 if len(offs_in) == 1 else math.nan
        swing = t1 - offs_in[0]["timestamp_s"] if len(offs_in) == 1 else math.nan
        if len(offs_in) == 1:
            if stance < config.min_stance_s:
                reasons.append("stance_too_short")
            if swing < config.min_swing_s:
                reasons.append("swing_too_short")

        if reasons:
            counts["rejected"] += 1
            for r in reasons:
                counts[f"reject_{r}"] += 1
            # Rejection breaks continuity
            prev_end_sample = None
            continue

        # Start new continuous sequence if first or after any gap/rejection
        if prev_end_sample is None or s0 != prev_end_sample:
            if seq_rows:
                for row in seq_rows:
                    row["sequence_n_strides"] = len(seq_rows)
                strides.extend(seq_rows)
            seq_num += 1
            seq_rows = []

        seq_id = f"{record_id}_{foot}_seq{seq_num:04d}"
        seq_rows.append(
            {
                "record_id": record_id,
                "subject_id": subject_id,
                "study": study,
                "group": group,
                "foot": foot,
                "sequence_id": seq_id,
                "sequence_position": len(seq_rows),
                "sequence_n_strides": 0,  # filled on sequence close
                "candidate_index": cand_idx,
                "raw_start_sample": s0,
                "raw_end_sample": s1,
                "start_contact_s": t0,
                "end_contact_s": t1,
                "stride_interval_s": interval,
                "stance_s": stance,
                "swing_s": swing,
                "f_ref_p95_N": f_ref,
                "t_on_N": t_on,
                "t_off_N": t_off,
            }
        )
        prev_end_sample = s1
        counts["retained"] += 1

    if seq_rows:
        for row in seq_rows:
            row["sequence_n_strides"] = len(seq_rows)
        strides.extend(seq_rows)

    counts["sequences"] = seq_num
    return strides, dict(counts)


def run_preprocessing(
    zip_path: Path,
    config: PreprocessingConfig = PreprocessingConfig(),
) -> dict[str, Any]:
    """Run full adaptive preprocessing directly from parkinson_raw_01.zip."""
    all_strides: list[dict[str, Any]] = []
    subject_meta: list[dict[str, Any]] = []
    total_counts = Counter()

    with zipfile.ZipFile(zip_path, "r") as zf:
        demo = parse_demographics_txt(
            zf.read("documentation/demographics.txt").decode("utf-8-sig")
        )
        raw_members = sorted(
            n for n in zf.namelist() if n.startswith("raw/") and n.endswith(".txt")
        )

        # Pass 1: hash all raw members to detect byte-identical duplicates
        raw_blobs: dict[str, bytes] = {}
        sha_to_members: dict[str, list[str]] = defaultdict(list)
        for member in raw_members:
            blob = zf.read(member)
            digest = hashlib.sha256(blob).hexdigest()
            raw_blobs[member] = blob
            sha_to_members[digest].append(member)

        cross_group_dup_sids: set[str] = set()
        duplicate_clusters: list[dict[str, Any]] = []
        for digest, members in sorted(sha_to_members.items()):
            if len(members) > 1:
                sids = [Path(m).stem.split("_")[0] for m in members]
                groups = {demo[s]["group"] for s in sids if s in demo}
                is_cross_group = len(groups) > 1
                if is_cross_group:
                    cross_group_dup_sids.update(sids)
                duplicate_clusters.append(
                    {
                        "sha256": digest,
                        "members": "|".join(sorted(members)),
                        "subject_ids": "|".join(sorted(sids)),
                        "groups": "|".join(sorted(groups)),
                        "cross_group": is_cross_group,
                    }
                )

        # Pass 2: adaptive hysteresis + physiological stride reconstruction
        for member in raw_members:
            record_id = Path(member).stem
            subject_id = record_id.split("_")[0]
            if subject_id not in demo:
                raise ValueError(f"Subject {subject_id} missing from demographics.txt")
            d = demo[subject_id]
            study = d["study"]
            group = d["group"]
            if study not in ("Ga", "Ju", "Si") or group not in ("Control", "PD"):
                raise ValueError(f"Invalid study/group for {subject_id}: {study}/{group}")

            times, left_f, right_f = parse_raw_vgrf_bytes(raw_blobs[member])
            f_ref_l, t_on_l, t_off_l = compute_adaptive_thresholds(left_f, config)
            f_ref_r, t_on_r, t_off_r = compute_adaptive_thresholds(right_f, config)

            events_l = detect_hysteresis_debounced_events(
                times, left_f, t_on_l, t_off_l, config.min_dwell_s
            )
            events_r = detect_hysteresis_debounced_events(
                times, right_f, t_on_r, t_off_r, config.min_dwell_s
            )

            strides_l, cnt_l = reconstruct_foot_strides(
                record_id, subject_id, study, group, "L",
                events_l, events_r, f_ref_l, t_on_l, t_off_l, config,
            )
            strides_r, cnt_r = reconstruct_foot_strides(
                record_id, subject_id, study, group, "R",
                events_r, events_l, f_ref_r, t_on_r, t_off_r, config,
            )

            all_strides.extend(strides_l)
            all_strides.extend(strides_r)
            for k, v in cnt_l.items():
                total_counts[k] += v
            for k, v in cnt_r.items():
                total_counts[k] += v

            subject_meta.append(
                {
                    "record_id": record_id,
                    "subject_id": subject_id,
                    "study": study,
                    "group": group,
                    "is_cross_group_duplicate": subject_id in cross_group_dup_sids,
                    "primary_clean_cohort": subject_id not in cross_group_dup_sids,
                    "gender_female": d["gender_female"],
                    "age": d["age"],
                    "height": d["height"],
                    "weight": d["weight"],
                    "hoehnyahr": d["hoehnyahr"],
                    "updrs": d["updrs"],
                    "updrsm": d["updrsm"],
                    "tuag": d["tuag"],
                    "speed_01": d["speed_01"],
                    "f_ref_l_N": f_ref_l,
                    "t_on_l_N": t_on_l,
                    "t_off_l_N": t_off_l,
                    "f_ref_r_N": f_ref_r,
                    "t_on_r_N": t_on_r,
                    "t_off_r_N": t_off_r,
                    "n_strides_l": len(strides_l),
                    "n_strides_r": len(strides_r),
                    "n_sequences_l": cnt_l.get("sequences", 0),
                    "n_sequences_r": cnt_r.get("sequences", 0),
                }
            )

    return {
        "strides": all_strides,
        "subjects_meta": subject_meta,
        "duplicate_clusters": duplicate_clusters,
        "counts": dict(total_counts),
        "config": config,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            clean = {}
            for k, v in row.items():
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    clean[k] = ""
                else:
                    clean[k] = v
            writer.writerow(clean)
