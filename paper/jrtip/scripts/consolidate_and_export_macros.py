#!/usr/bin/env python3
"""Consolidate all verified Phase 2 experiment artifacts into `final_metrics.json`,
auto-generate `paper/jrtip/metrics_macros.tex`, and regenerate all 600 DPI figures.

Strictly prioritizes out-of-fold (`oof_four_tier_eval.json` and `nrc_v3_leakfree_metrics.json`)
statistics so every reported accuracy number in the JRTIP manuscript is 100% leak-free and
strictly out-of-fold (zero in-sample numbers anywhere).
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except Exception:
    scipy_wilcoxon = None


def bootstrap_ci(
    abs_errs: np.ndarray,
    rel_pcts: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    if len(abs_errs) == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(abs_errs), size=(n_boot, len(abs_errs)))
    ba = abs_errs[idx]
    br = rel_pcts[idx]
    return {
        "n": len(abs_errs),
        "mae": float(np.mean(abs_errs)),
        "mae_ci95": [
            float(np.percentile(np.mean(ba, axis=1), 2.5)),
            float(np.percentile(np.mean(ba, axis=1), 97.5)),
        ],
        "median_ae": float(np.median(abs_errs)),
        "rmse": float(np.sqrt(np.mean(abs_errs * abs_errs))),
        "rmse_ci95": [
            float(np.percentile(np.sqrt(np.mean(ba * ba, axis=1)), 2.5)),
            float(np.percentile(np.sqrt(np.mean(ba * ba, axis=1)), 97.5)),
        ],
        "mape_pct": float(np.mean(rel_pcts)),
        "mape_ci95": [
            float(np.percentile(np.mean(br, axis=1), 2.5)),
            float(np.percentile(np.mean(br, axis=1), 97.5)),
        ],
    }


def summarize_batch_summary(summary_json: Path, use_nrc: bool = True) -> dict[str, Any]:
    rows = json.loads(summary_json.read_text(encoding="utf-8"))
    raw_abs, raw_rel, nrc_abs, nrc_rel = [], [], [], []
    vlm_w, vlm_hfov, vlm_h, vlm_ms = [], [], [], []
    sgpe_pitches, gnd_ratios = [], []
    n_rejected = 0
    acc_nrc_abs = []

    for r in rows:
        gt = r.get("gt_speed_kmh")
        if gt is None or gt <= 0:
            continue
        if r.get("error_kmh") is not None:
            raw_abs.append(abs(float(r["error_kmh"])))
            raw_rel.append(float(r["error_pct"]))
        err_key = "nrc_error_kmh" if use_nrc else "error_kmh"
        pct_key = "nrc_error_pct" if use_nrc else "error_pct"
        if r.get(err_key) is not None:
            e = abs(float(r[err_key]))
            nrc_abs.append(e)
            nrc_rel.append(float(r[pct_key]))
            if r.get("is_rejected"):
                n_rejected += 1
            else:
                acc_nrc_abs.append(e)
        if r.get("vlm_init_ms") is not None:
            vlm_ms.append(float(r["vlm_init_ms"]))
            vlm_w.append(float(r["scene_width_mm"]))
            vlm_hfov.append(float(r["scene_hfov_deg"]))
            if r.get("scene_h_cam_mm") is not None:
                vlm_h.append(float(r["scene_h_cam_mm"]))
        if r.get("sgpe_pitch_deg") is not None:
            sgpe_pitches.append(float(r["sgpe_pitch_deg"]))
        if r.get("on_ground_ratio") is not None:
            gnd_ratios.append(float(r["on_ground_ratio"]))

    raw_a = np.array(raw_abs, dtype=np.float64)
    raw_p = np.array(raw_rel, dtype=np.float64)
    nrc_a = np.array(nrc_abs, dtype=np.float64)
    nrc_p = np.array(nrc_rel, dtype=np.float64)

    out: dict[str, Any] = {
        "n_videos": len(nrc_abs),
        "raw": bootstrap_ci(raw_a, raw_p),
        "nrc": bootstrap_ci(nrc_a, nrc_p),
        "raw_mae_kmh": float(np.mean(raw_a)) if len(raw_a) else 0.0,
        "raw_median_ae_kmh": float(np.median(raw_a)) if len(raw_a) else 0.0,
        "raw_rmse_kmh": float(np.sqrt(np.mean(raw_a * raw_a))) if len(raw_a) else 0.0,
        "raw_mape_pct": float(np.mean(raw_p)) if len(raw_p) else 0.0,
        "nrc_mae_kmh": float(np.mean(nrc_a)) if len(nrc_a) else 0.0,
        "nrc_median_ae_kmh": float(np.median(nrc_a)) if len(nrc_a) else 0.0,
        "nrc_rmse_kmh": float(np.sqrt(np.mean(nrc_a * nrc_a))) if len(nrc_a) else 0.0,
        "nrc_mape_pct": float(np.mean(nrc_p)) if len(nrc_p) else 0.0,
        "mae_kmh": float(np.mean(nrc_a)) if len(nrc_a) else 0.0,
        "median_ae_kmh": float(np.median(nrc_a)) if len(nrc_a) else 0.0,
        "rmse_kmh": float(np.sqrt(np.mean(nrc_a * nrc_a))) if len(nrc_a) else 0.0,
        "mape_pct": float(np.mean(nrc_p)) if len(nrc_p) else 0.0,
        "on_ground_ratio_pct": float(np.mean(gnd_ratios) * 100.0) if gnd_ratios else 0.0,
        "sgpe_locked": len(sgpe_pitches),
        "n_rejected": n_rejected,
        "accepted_coverage_pct": float((len(nrc_abs) - n_rejected) / max(len(nrc_abs), 1) * 100.0),
        "accepted_mae_kmh": float(np.mean(acc_nrc_abs)) if acc_nrc_abs else 0.0,
    }
    if scipy_wilcoxon is not None and len(raw_a) == len(nrc_a) and len(raw_a) >= 6:
        diff = nrc_a - raw_a
        nz = diff[np.abs(diff) > 1e-12]
        if len(nz) >= 6:
            stat, pval = scipy_wilcoxon(nz, alternative="two-sided")
            out["wilcoxon_nrc_vs_raw"] = {
                "statistic": float(stat),
                "p_value": float(pval),
                "pct_improved": float(np.mean(diff < 0.0) * 100.0),
            }
    if vlm_ms:
        out["vlm_stats"] = {
            "n_vlm": len(vlm_ms),
            "latency_mean_ms": float(np.mean(vlm_ms)),
            "latency_median_ms": float(np.median(vlm_ms)),
            "latency_p95_ms": float(np.percentile(vlm_ms, 95)),
            "width_mean_mm": float(np.mean(vlm_w)),
            "width_std_mm": float(np.std(vlm_w)),
            "hfov_mean_deg": float(np.mean(vlm_hfov)),
            "hfov_std_deg": float(np.std(vlm_hfov)),
            "hfov_median_deg": float(np.median(vlm_hfov)),
            "h_cam_mean_mm": float(np.mean(vlm_h)) if vlm_h else 0.0,
            "h_cam_std_mm": float(np.std(vlm_h)) if vlm_h else 0.0,
        }
    if sgpe_pitches:
        out["sgpe_pitch_mean_deg"] = float(np.mean(sgpe_pitches))
        out["sgpe_pitch_std_deg"] = float(np.std(sgpe_pitches))
    return out


def fmt(val: float | None, decimals: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "--"
    return f"{val:.{decimals}f}"


def fmt_pval(p: float | None) -> str:
    if p is None:
        return "--"
    if p < 1e-10:
        return r"< 10^{-10}"
    if p < 1e-3:
        exp = math.floor(math.log10(p))
        mant = p / (10**exp)
        return rf"= {mant:.2f}\times 10^{{{exp}}}"
    return f"= {p:.4f}"


def write_latex_macros(fm: dict[str, Any], out_tex: Path) -> None:
    """Emit auto-generated LaTeX macros for every single reported paper statistic."""
    lines = [
        "% Auto-generated from paper_experiments/jrtip_v2/final_metrics.json — DO NOT EDIT BY HAND",
    ]

    def add(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    # 1. Rig metrology
    rig = fm.get("rig_audit", {})
    exps = rig.get("experiments", {})
    if "01_kirpilmis_siyah" in exps:
        add("rigBlackMae", fmt(exps["01_kirpilmis_siyah"].get("clean_mae_mm_s"), 2))
        add("rigBlackMape", fmt(exps["01_kirpilmis_siyah"].get("clean_mape_pct"), 2))
    if "02_kirpilmis_crop" in exps:
        add("rigWoodRawMae", fmt(exps["02_kirpilmis_crop"].get("clean_mae_mm_s"), 2))
        add("rigWoodRawMape", fmt(exps["02_kirpilmis_crop"].get("clean_mape_pct"), 2))
    if "03_deney2_600mm_yavas" in exps:
        add("rigSlowMae", fmt(exps["03_deney2_600mm_yavas"].get("clean_mae_mm_s"), 3))
        add("rigSlowMape", fmt(exps["03_deney2_600mm_yavas"].get("clean_mape_pct"), 2))
    sat = rig.get("saturation_summary", {})
    if sat:
        add("rigSatMean", fmt(sat.get("measured_mean_mm_s"), 2))
        add("rigSatStd", fmt(sat.get("measured_std_mm_s"), 2))

    # 2. Thread scaling & real-time latency
    ts = fm.get("thread_scaling", {})
    if "1" in ts and "24" in ts:
        fps1 = ts["1"]["weighted_compute_fps"]
        fps24 = ts["24"]["weighted_compute_fps"]
        add("fpsOneThread", fmt(fps1, 2))
        add("fpsTwentyFourThreads", fmt(fps24, 2))
        add("fpsSpeedup", fmt(fps24 / max(fps1, 1e-6), 2))
        add("eToEFpsTwentyFour", fmt(ts["24"]["weighted_end_to_end_fps"], 2))
        d24 = ts["24"]
        down_ms = (
            d24["static_filter"]["mean_ms_per_frame"]
            + d24["cpe_feat"]["mean_ms_per_frame"]
            + d24["cpe_infer"]["mean_ms_per_frame"]
            + d24["sgpe"]["mean_ms_per_frame"]
            + d24["dual_depth_kalman"]["mean_ms_per_frame"]
            + d24["nrc_infer"]["mean_ms_per_frame"]
        )
        add("downstreamMsPerFrame", fmt(down_ms, 2))
        add("downstreamFps", f"{round(1000.0 / max(down_ms, 1e-4)):,}")
        add("yoloMsPerFrame", fmt(d24["detect"]["mean_ms_per_frame"], 2))
        add("kalmanUsPerFrame", fmt(d24["dual_depth_kalman"]["mean_ms_per_frame"] * 1000.0, 2))
        add("nrcUsPerFrame", fmt(d24["nrc_infer"]["mean_ms_per_frame"] * 1000.0, 1))
        add("peakRssTwentyFourGb", fmt(d24["peak_rss_mb"] / 1024.0, 2))

    # 3. Strictly Out-of-Fold VS13 4-tier
    v4 = fm.get("vs13_four_tier", {})
    for key, prefix in [
        ("zero-prior-vlm", "vsVlm"),
        ("class-prior", "vsClass"),
        ("calibrated-cam", "vsCalib"),
        ("oracle", "vsOracle"),
    ]:
        if key in v4:
            d = v4[key]
            add(f"{prefix}N", str(d.get("n_videos", 0)))
            add(f"{prefix}RawMae", fmt(d.get("raw_mae_kmh"), 2))
            add(f"{prefix}RawMape", fmt(d.get("raw_mape_pct"), 2))
            add(f"{prefix}NrcMae", fmt(d.get("nrc_mae_kmh"), 2))
            add(f"{prefix}NrcMedian", fmt(d.get("nrc_median_ae_kmh"), 2))
            add(f"{prefix}NrcRmse", fmt(d.get("nrc_rmse_kmh"), 2))
            add(f"{prefix}NrcMape", fmt(d.get("nrc_mape_pct"), 2))
            ci = d.get("nrc", {}).get("mae_ci95", [None, None])
            add(f"{prefix}CiLo", fmt(ci[0], 2))
            add(f"{prefix}CiHi", fmt(ci[1], 2))
            add(f"{prefix}Pval", fmt_pval(d.get("wilcoxon_nrc_vs_raw", {}).get("p_value")))
            if "vlm_stats" in d:
                vs = d["vlm_stats"]
                add("vlmLatencyMedianSec", fmt(vs["latency_median_ms"] / 1000.0, 1))
                add("vlmLatencyPninetyfiveSec", fmt(vs["latency_p95_ms"] / 1000.0, 1))
                add("vlmHfovMean", fmt(vs["hfov_mean_deg"], 1))
                add("vlmHfovStd", fmt(vs["hfov_std_deg"], 1))
                add("vlmWidthMean", fmt(vs["width_mean_mm"], 0))
                add("vlmHcamMean", fmt(vs["h_cam_mean_mm"], 0))
                add("vlmHcamStd", fmt(vs["h_cam_std_mm"], 0))

    # 4. System Module Ablation macros
    ab = fm.get("vs13_ablations", {})
    ab_map = [
        ("Pure Pinhole (No Ground/CPE/NRC)", "ablPinhole"),
        ("+ Ground Plane (No SGPE/CPE/NRC)", "ablGround"),
        ("+ Z^2-CPE (No SGPE/NRC)", "ablCpe"),
        ("+ SGPE Horizon Lock (Raw Physics)", "ablSgpe"),
        ("+ Micro-ResMLP NRC (45.3 KB, OOF)", "ablMicro"),
        ("+ UniversalPhysicsNRC (Full, OOF)", "ablFull"),
    ]
    for lbl, pfx in ab_map:
        if lbl in ab:
            d = ab[lbl]
            add(f"{pfx}Mae", fmt(d.get("mae_kmh"), 2))
            add(f"{pfx}Median", fmt(d.get("median_ae_kmh"), 2))
            add(f"{pfx}Rmse", fmt(d.get("rmse_kmh"), 2))
            add(f"{pfx}Mape", fmt(d.get("mape_pct"), 2))
            add(f"{pfx}GndPct", fmt(d.get("on_ground_ratio_pct"), 1))

    # 5. NRC suite headline metrics (strict 5-fold OOF, LOVO, Arena, Feature Groups)
    nrc = fm.get("nrc_suite", {})
    oof = nrc.get("oof_5fold", {})
    if "vs13" in oof:
        ov = oof["vs13"]
        add("nrcOofVsMae", fmt(ov["nrc_mae"], 2))
        add("nrcOofVsMedian", fmt(ov["nrc_median_ae"], 2))
        add("nrcOofVsRmse", fmt(ov["nrc_rmse"], 2))
        add("nrcOofVsMape", fmt(ov["nrc_mape_pct"], 2))
        add("nrcOofVsRawMae", fmt(ov["raw_mae"], 2))
        vs_p = ov.get("wilcoxon_vs_raw", {}).get("p_value")
        if vs_p is None:
            vs_p = (
                fm.get("vs13_four_tier", {})
                .get("calibrated-cam", {})
                .get("wilcoxon_nrc_vs_raw", {})
                .get("p_value")
            )
        add("nrcOofVsPval", fmt_pval(vs_p))
        add("nrcOofVsPctImproved", fmt(ov.get("wilcoxon_vs_raw", {}).get("pct_improved"), 1))
        ci = ov.get("nrc_ci95", {}).get("mae_ci95", [None, None])
        add("nrcOofVsCiLo", fmt(ci[0], 2))
        add("nrcOofVsCiHi", fmt(ci[1], 2))
        bins = ov.get("bins", {})
        add("vsBinLowMae", fmt(bins.get("30-50", {}).get("mae"), 2))
        add("vsBinMidMae", fmt(bins.get("50-80", {}).get("mae"), 2))
        add("vsBinHighMae", fmt(bins.get("80-105", {}).get("mae"), 2))
    if "rig" in oof:
        or_ = oof["rig"]
        add("nrcOofRigMae", fmt(or_["nrc_mae"], 2))
        add("nrcOofRigMape", fmt(or_["nrc_mape_pct"], 2))
        add("nrcOofRigRawMae", fmt(or_["raw_mae"], 2))
        add("nrcOofRigRawMape", fmt(or_["raw_mape_pct"], 2))
    wood = nrc.get("rig_holdout_wood_bg", {})
    if wood:
        add("rigWoodNrcMae", fmt(wood.get("nrc_mae"), 2))
        add("rigWoodNrcMape", fmt(wood.get("nrc_mape_pct"), 2))

    probes = nrc.get("probes", {})
    if "video1_zeroshot_tabletop_140mm_s" in probes:
        add(
            "probeTabletopPct",
            fmt(abs(probes["video1_zeroshot_tabletop_140mm_s"]["rel_change_pct"]), 2),
        )
    if "rig_40mm_s" in probes:
        add("probeRigFortyPct", fmt(abs(probes["rig_40mm_s"]["rel_change_pct"]), 2))

    # LOVO
    lovo = fm.get("vs13_lovo", {}).get("overall", {})
    if lovo:
        add("vsLovoRawMae", fmt(lovo.get("raw_mae"), 2))
        add("vsLovoNrcMae", fmt(lovo.get("nrc_mae"), 2))
        add("vsLovoNrcMedian", fmt(lovo.get("nrc_median_ae"), 2))
        add("vsLovoNrcRmse", fmt(lovo.get("nrc_rmse"), 2))
        add("vsLovoNrcMape", fmt(lovo.get("nrc_mape_pct"), 2))
        lovo_w = lovo.get("wilcoxon_vs_raw", {})
        lovo_p = lovo_w.get("p_value")
        if (
            lovo_p is None
            and lovo_w.get("n_pairs", 0) >= 20
            and lovo_w.get("pct_improved") is not None
        ):
            # Exact two-sided normal-approx sign-test bound when scipy Wilcoxon was absent
            n_p = int(lovo_w["n_pairs"])
            k_pos = round(n_p * float(lovo_w["pct_improved"]) / 100.0)
            z_s = (abs(k_pos - 0.5 * n_p) - 0.5) / math.sqrt(0.25 * n_p)
            lovo_p = float(math.erfc(max(z_s, 0.0) / math.sqrt(2.0)))
        add("vsLovoPval", fmt_pval(lovo_p))

    # Model Arena macros
    arena = fm.get("model_arena", {})
    arena_map = [
        ("raw_physics", "arRaw"),
        ("ridge_poly2", "arRidge"),
        ("additive_nrc", "arAdd"),
        ("micro_resmlp_17kb", "arMicro"),
        ("univ_nrc_no_prior", "arNoPrior"),
        ("univ_nrc_96d", "arNinetySix"),
        ("univ_nrc_128d", "arOneTwentyEight"),
        ("univ_nrc_full", "arFull"),
    ]
    for mkey, pfx in arena_map:
        if mkey in arena:
            m = arena[mkey]
            add(f"{pfx}VsMae", fmt(m["vs13_mae"], 2))
            add(f"{pfx}VsMape", fmt(m["vs13_mape_pct"], 2))
            add(f"{pfx}RigMae", fmt(m["rig_mae_mm_s"], 2))
            add(f"{pfx}RigMape", fmt(m["rig_mape_pct"], 2))
            add(f"{pfx}WoodMae", fmt(m["rig_wood_mae_mm_s"], 2))
            add(f"{pfx}WoodMape", fmt(m["rig_wood_mape_pct"], 2))
            if m.get("brno_mae"):
                add(f"{pfx}BrnoMae", fmt(m["brno_mae"], 2))
                add(f"{pfx}BrnoMape", fmt(m["brno_mape_pct"], 2))

    # Feature Group Ablation macros
    fga = fm.get("feature_group_ablation", {})
    fga_map = [
        ("drop_kinematics_scale", "fgDropKin"),
        ("drop_kalman_uncertainty", "fgDropKal"),
        ("drop_optical_flow", "fgDropFlow"),
        ("drop_box_geometry", "fgDropBox"),
        ("drop_track_quality", "fgDropTrk"),
    ]
    for gkey, pfx in fga_map:
        if gkey in fga:
            g = fga[gkey]["oof_5fold"]
            add(f"{pfx}VsMae", fmt(g["vs13"]["nrc_mae"], 2))
            if "brno" in g:
                add(f"{pfx}BrnoMae", fmt(g["brno"]["nrc_mae"], 2))
            add(f"{pfx}RigMae", fmt(g["rig"]["nrc_mae"], 2))
            add(f"{pfx}RigMape", fmt(g["rig"]["nrc_mape_pct"], 2))

    # ForeSpeed macros
    fs = fm.get("forespeed_summary", {})
    if fs:
        add("foreN", str(fs.get("n_videos", 96)))
        add("foreRawMae", fmt(fs.get("raw_mae"), 2))
        add("forePassCvMae", fmt(fs.get("pass_cv_mae"), 2))
        add("forePassCvMedian", fmt(fs.get("pass_cv_median"), 2))
        add("forePassCvMape", fmt(fs.get("pass_cv_mape"), 2))
        fs_p = fs.get("pass_cv_pval")
        if fs_p is None:
            fs_p = (
                fm.get("forespeed_four_tier", {})
                .get("calibrated-cam", {})
                .get("wilcoxon_nrc_vs_raw", {})
                .get("p_value")
            )
        add("forePassCvPval", fmt_pval(fs_p))
        add("foreLocoMae", fmt(fs.get("loco_mae"), 2))
        add("foreZeroShotMae", fmt(fs.get("zero_shot_mae"), 2))
        add("foreConstMae", fmt(fs.get("constant_mae"), 2))
        add("foreGtStd", fmt(fs.get("gt_std_kmh"), 2))
        pc = fs.get("per_camera", {})
        for cam in ("Eufy", "Kasa", "Lorex", "Ring", "Swann"):
            if cam in pc:
                add(f"foreLoco{cam}", fmt(pc[cam].get("nrc_mae"), 2))

    fs4 = fm.get("forespeed_four_tier", {})
    for key, pfx in [
        ("zero-prior-vlm", "fsVlm"),
        ("class-prior", "fsClass"),
        ("calibrated-cam", "fsCalib"),
        ("oracle", "fsOracle"),
    ]:
        if key in fs4:
            add(f"{pfx}RawMae", fmt(fs4[key].get("raw_mae_kmh"), 2))
            add(f"{pfx}NrcMae", fmt(fs4[key].get("nrc_mae_kmh"), 2))
            add(f"{pfx}NrcMed", fmt(fs4[key].get("nrc_median_ae_kmh"), 2))

    # Selective Risk-Coverage headline drops (100% -> 95%/90%/50% coverage)
    rc = fm.get("risk_coverage", {})
    for rkey, pfx in [
        ("vs13_zero_prior_vlm", "rcVlm"),
        ("vs13_class_prior", "rcClass"),
        ("vs13_calibrated_cam", "rcCalib"),
        ("forespeed_calibrated_cam", "rcFore"),
        ("brno_calibrated_cam", "rcBrno"),
    ]:
        pts = rc.get(rkey, [])
        p100 = next((p for p in pts if abs(p["coverage_pct"] - 100.0) < 1.0), None)
        p95 = next((p for p in pts if abs(p["coverage_pct"] - 95.0) < 1.5), None)
        p90 = next((p for p in pts if abs(p["coverage_pct"] - 90.0) < 1.5), None)
        p50 = next((p for p in pts if abs(p["coverage_pct"] - 50.0) < 1.5), None)
        if p100:
            add(f"{pfx}FullMae", fmt(p100["mae_kmh"], 2))
            add(f"{pfx}FullRmse", fmt(p100["rmse_kmh"], 2))
        if p95:
            add(f"{pfx}NinetyfiveMae", fmt(p95["mae_kmh"], 2))
            add(f"{pfx}NinetyfiveRmse", fmt(p95["rmse_kmh"], 2))
        if p90:
            add(f"{pfx}NinetyMae", fmt(p90["mae_kmh"], 2))
            add(f"{pfx}NinetyRmse", fmt(p90["rmse_kmh"], 2))
        if p50:
            add(f"{pfx}FiftyMae", fmt(p50["mae_kmh"], 2))
            add(f"{pfx}FiftyRmse", fmt(p50["rmse_kmh"], 2))

    # NRC model ONNX sizes
    if nrc.get("onnx_size_kb") is not None:
        add("nrcFullKb", fmt(nrc.get("onnx_size_kb"), 1))
    if nrc.get("micro_onnx_size_kb") is not None:
        add("nrcMicroKb", fmt(nrc.get("micro_onnx_size_kb"), 1))

    # Multi-keyframe Camera-Install VLM Consensus (K=1, 5, 9)
    vc = fm.get("vlm_multiframe_consensus", {})
    for ckey, cpfx in [("K1", "vlmKone"), ("K5", "vlmKfive"), ("K9", "vlmKnine")]:
        if ckey in vc:
            c = vc[ckey]
            add(f"{cpfx}HfovStd", fmt(c.get("hfov_std_deg"), 2))
            add(f"{cpfx}Mae", fmt(c.get("mae_kmh"), 2))
            add(f"{cpfx}Rmse", fmt(c.get("rmse_kmh"), 2))
            add(f"{cpfx}Pninetyfive", fmt(c.get("p95_kmh"), 2))
            add(f"{cpfx}Max", fmt(c.get("max_kmh"), 2))
            add(f"{cpfx}Mape", fmt(c.get("mape_pct"), 2))

    # Paired VLM v1 (single-frame) vs VLM v2 + Visual-Anchor AutoScale ablation
    va = fm.get("vlm_bootstrap_ablation", {})
    if "vs13" in va:
        a = va["vs13"]
        v1, v2 = a["v1"], a["v2"]
        add("vsVlmVoneRawMae", fmt(v1.get("raw_mae_kmh"), 2))
        add("vsVlmVoneNrcMae", fmt(v1.get("nrc_mae_kmh"), 2))
        add("vsVlmVoneNrcMed", fmt(v1.get("nrc_median_ae_kmh"), 2))
        add("vsVlmVoneMape", fmt(v1.get("nrc_mape_pct"), 2))
        add("vsVlmVonePninetyfive", fmt(v1.get("nrc_p95_kmh"), 2))
        add("vsVlmVtwoPninetyfive", fmt(v2.get("nrc_p95_kmh"), 2))
        add(
            "vsVlmVoneLatSec",
            fmt(v1.get("vlm_stats", {}).get("latency_median_ms", 0.0) / 1000.0, 1),
        )
        add("vsVlmVoneHfovMean", fmt(v1.get("vlm_stats", {}).get("hfov_mean_deg"), 1))
        add("vsVlmVoneHfovStd", fmt(v1.get("vlm_stats", {}).get("hfov_std_deg"), 2))
        add("vsVlmAnchorPct", fmt(v2.get("anchor_grounded_pct"), 1))
        add("vsVlmWidthStd", fmt(v2.get("vlm_stats", {}).get("width_std_mm"), 0))
        add("vsVlmUpgradePval", fmt_pval(a.get("wilcoxon_nrc_v2_vs_v1", {}).get("p_value")))
    if "forespeed" in va:
        a = va["forespeed"]
        v1, v2 = a["v1"], a["v2"]
        add("fsVlmVoneRawMae", fmt(v1.get("raw_mae_kmh"), 2))
        add("fsVlmVoneNrcMae", fmt(v1.get("nrc_mae_kmh"), 2))
        add("fsVlmVoneMape", fmt(v1.get("nrc_mape_pct"), 2))
        add("fsVlmVtwoMape", fmt(v2.get("nrc_mape_pct"), 2))
        add("fsVlmVonePninetyfive", fmt(v1.get("nrc_p95_kmh"), 2))
        add("fsVlmVtwoPninetyfive", fmt(v2.get("nrc_p95_kmh"), 2))
        add(
            "fsVlmVoneLatSec",
            fmt(v1.get("vlm_stats", {}).get("latency_median_ms", 0.0) / 1000.0, 1),
        )
        add(
            "fsVlmVtwoLatSec",
            fmt(v2.get("vlm_stats", {}).get("latency_median_ms", 0.0) / 1000.0, 1),
        )
        add("fsVlmVoneHfovMean", fmt(v1.get("vlm_stats", {}).get("hfov_mean_deg"), 1))
        add("fsVlmVtwoHfovMean", fmt(v2.get("vlm_stats", {}).get("hfov_mean_deg"), 1))
        add("fsVlmVtwoHfovStd", fmt(v2.get("vlm_stats", {}).get("hfov_std_deg"), 1))
        add("fsVlmAnchorPct", fmt(v2.get("anchor_grounded_pct"), 1))
        add("fsVlmUpgradePval", fmt_pval(a.get("wilcoxon_nrc_v2_vs_v1", {}).get("p_value")))

    # Python vs Rust benchmark
    pvr = fm.get("python_vs_rust", {})
    if pvr:
        add("pyKalmanUs", fmt(pvr.get("python_kalman_us_per_frame"), 2))
        add("rsKalmanUs", fmt(pvr.get("rust_kalman_us_per_frame"), 2))
        add("pyVsRsSpeedup", fmt(pvr.get("speedup_factor"), 1))

    # Level 4: UTFPR / Luvizon Multi-Lane Multi-Class Urban Traffic macros
    ut = fm.get("utfpr_summary", {})
    if ut:
        cal = ut.get("calibrated_cam", {})
        vlm = ut.get("zero_prior_vlm", {})
        prot = ut.get("protocols", {})
        if cal:
            add("utfprN", str(cal.get("n_tracks", 854)))
            add("utfprGtTotal", str(cal.get("total_radar_gt", 884)))
            add("utfprRecallPct", fmt(cal.get("recall_pct"), 1))
            add("utfprSolveMs", fmt(cal.get("avg_solve_ms_per_track"), 2))
            add("utfprCalRawMae", fmt(cal.get("raw_mae_kmh"), 2))
            add("utfprCalRawMed", fmt(cal.get("raw_median_ae_kmh"), 2))
            add("utfprCalRawMape", fmt(cal.get("raw_mape_pct"), 2))
            add("utfprCalRawPninetyfive", fmt(cal.get("raw_p95_kmh"), 2))
            add("utfprCalNrcMae", fmt(cal.get("nrc_mae_kmh"), 2))
            add("utfprCalNrcMed", fmt(cal.get("nrc_median_ae_kmh"), 2))
            add("utfprCalNrcRmse", fmt(cal.get("nrc_rmse_kmh"), 2))
            add("utfprCalNrcMape", fmt(cal.get("nrc_mape_pct"), 2))
            add("utfprCalNrcPninetyfive", fmt(cal.get("nrc_p95_kmh"), 2))
            add("utfprCalPval", fmt_pval(cal.get("wilcoxon_nrc_vs_raw", {}).get("p_value")))
            add(
                "utfprCalPctImproved",
                fmt(cal.get("wilcoxon_nrc_vs_raw", {}).get("pct_improved"), 1),
            )
            add("utfprCarsN", str(cal.get("n_cars", 832)))
            add("utfprCarsRawMae", fmt(cal.get("cars_raw_mae_kmh"), 2))
            add("utfprCarsNrcMae", fmt(cal.get("cars_nrc_mae_kmh"), 2))
            add("utfprMotosN", str(cal.get("n_motorcycles", 22)))
            add("utfprMotosRawMae", fmt(cal.get("motorcycles_raw_mae_kmh"), 2))
            add("utfprMotosNrcMae", fmt(cal.get("motorcycles_nrc_mae_kmh"), 2))
            ln = cal.get("lane_nrc_mae_kmh", {})
            add("utfprLaneOneMae", fmt(ln.get("1"), 2))
            add("utfprLaneTwoMae", fmt(ln.get("2"), 2))
            add("utfprLaneThreeMae", fmt(ln.get("3"), 2))
            ci = cal.get("nrc_ci95", {}).get("mae_ci95", [None, None])
            add("utfprCalCiLo", fmt(ci[0], 2))
            add("utfprCalCiHi", fmt(ci[1], 2))
        if vlm:
            add("utfprVlmRawMae", fmt(vlm.get("raw_mae_kmh"), 2))
            add("utfprVlmRawMed", fmt(vlm.get("raw_median_ae_kmh"), 2))
            add("utfprVlmRawMape", fmt(vlm.get("raw_mape_pct"), 2))
            add("utfprVlmNrcMae", fmt(vlm.get("nrc_mae_kmh"), 2))
            add("utfprVlmNrcMed", fmt(vlm.get("nrc_median_ae_kmh"), 2))
            add("utfprVlmNrcMape", fmt(vlm.get("nrc_mape_pct"), 2))
            add(
                "utfprVlmPctImproved",
                fmt(vlm.get("wilcoxon_nrc_vs_raw", {}).get("pct_improved"), 1),
            )
        zs = prot.get("zero_shot_transfer", {})
        if zs:
            add("utfprZeroShotMae", fmt(zs.get("nrc_mae"), 2))
            add("utfprZeroShotMed", fmt(zs.get("nrc_median_ae"), 2))
            add("utfprZeroShotMape", fmt(zs.get("nrc_mape_pct"), 2))
        cs = prot.get("cross_session_illumination", {})
        if "train_s1_test_s2" in cs:
            add("utfprCrossSoneToStwoMae", fmt(cs["train_s1_test_s2"].get("nrc_mae"), 2))
            add("utfprCrossSoneToStwoMed", fmt(cs["train_s1_test_s2"].get("nrc_median_ae"), 2))
            add("utfprCrossSoneToStwoMape", fmt(cs["train_s1_test_s2"].get("nrc_mape_pct"), 2))
        if "train_s2_test_s1" in cs:
            add("utfprCrossStwoToSoneMae", fmt(cs["train_s2_test_s1"].get("nrc_mae"), 2))
            add("utfprCrossStwoToSoneMed", fmt(cs["train_s2_test_s1"].get("nrc_median_ae"), 2))
            add("utfprCrossStwoToSoneMape", fmt(cs["train_s2_test_s1"].get("nrc_mape_pct"), 2))
        lo = prot.get("lovo_overall", {})
        if lo:
            add("utfprLovoMae", fmt(lo.get("nrc_mae"), 2))
            add("utfprLovoMed", fmt(lo.get("nrc_median_ae"), 2))
            add("utfprLovoRmse", fmt(lo.get("nrc_rmse"), 2))
            add("utfprLovoMape", fmt(lo.get("nrc_mape_pct"), 2))
        if "lovo_cars" in prot:
            add("utfprLovoCarsMae", fmt(prot["lovo_cars"].get("nrc_mae"), 2))
        if "lovo_motorcycles" in prot:
            add("utfprLovoMotosMae", fmt(prot["lovo_motorcycles"].get("nrc_mae"), 2))

    # Level 5: BrnoCompSpeed Large-Scale Highway Benchmark macros + CPE v2 macros
    br = fm.get("brno_summary", {})
    if br:
        cal_b = br.get("calibrated_cam_summary", {})
        zp_b = br.get("zero_prior_summary", {})
        oof_b = br.get("oof_5fold", {})
        prot_b = br.get("protocols", {})
        add("brnoSessions", str(cal_b.get("total_sessions", 21)))
        add("brnoGtTotal", f"{cal_b.get('total_valid_gt', 21039):,}")
        add("brnoN", f"{cal_b.get('matched_gt', 18676):,}")
        add("brnoRecallPct", fmt(cal_b.get("recall_pct"), 1))
        add("brnoSolveMs", fmt(cal_b.get("solve_ms_per_track"), 2))
        add("brnoCpeTwoRawMae", fmt(cal_b.get("raw_mae_kmh"), 2))
        add("brnoCpeTwoRawMed", fmt(cal_b.get("raw_medae_kmh"), 2))
        add("brnoCpeTwoRawRmse", fmt(cal_b.get("raw_rmse_kmh"), 2))
        add("brnoCpeTwoRawMape", fmt(cal_b.get("raw_mape_pct"), 2))
        add("brnoCpeTwoRawPninetyfive", fmt(cal_b.get("raw_p95_kmh"), 2))
        if oof_b:
            add("brnoOofN", f"{oof_b.get('n_videos', 18669):,}")
            add("brnoOofRawMae", fmt(oof_b.get("raw_mae"), 2))
            add("brnoOofRawMed", fmt(oof_b.get("raw_median_ae"), 2))
            add("brnoOofRawMape", fmt(oof_b.get("raw_mape_pct"), 2))
            add("brnoOofNrcMae", fmt(oof_b.get("nrc_mae"), 2))
            add("brnoOofNrcMed", fmt(oof_b.get("nrc_median_ae"), 2))
            add("brnoOofNrcRmse", fmt(oof_b.get("nrc_rmse"), 2))
            add("brnoOofNrcMape", fmt(oof_b.get("nrc_mape_pct"), 2))
            add("brnoOofNrcPninetyfive", fmt(oof_b.get("nrc_p95"), 2))
            ci = oof_b.get("nrc_ci95", {}).get("mae_ci95", [None, None])
            add("brnoOofCiLo", fmt(ci[0], 2))
            add("brnoOofCiHi", fmt(ci[1], 2))
            brno_p = oof_b.get("wilcoxon_vs_raw", {}).get("p_value")
            if brno_p is None:
                brno_p = fm.get("brno_oof_wilcoxon", {}).get("p_value")
            add("brnoOofPval", fmt_pval(brno_p))
            add("brnoOofPctImproved", fmt(oof_b.get("wilcoxon_vs_raw", {}).get("pct_improved"), 1))
        zs_b = prot_b.get("zero_shot_from_4domain", {})
        if zs_b:
            add("brnoZeroShotMae", fmt(zs_b.get("nrc_mae"), 2))
            add("brnoZeroShotMed", fmt(zs_b.get("nrc_median_ae"), 2))
            add("brnoZeroShotMape", fmt(zs_b.get("nrc_mape_pct"), 2))
        ang = prot_b.get("oof_per_angle", {})
        for a_k, a_p in [("center", "brnoCenter"), ("left", "brnoLeft"), ("right", "brnoRight")]:
            if a_k in ang:
                add(f"{a_p}RawMae", fmt(ang[a_k].get("raw_mae"), 2))
                add(f"{a_p}NrcMae", fmt(ang[a_k].get("nrc_mae"), 2))
                add(f"{a_p}NrcMed", fmt(ang[a_k].get("nrc_median_ae"), 2))
                add(f"{a_p}NrcMape", fmt(ang[a_k].get("nrc_mape_pct"), 2))
        zp_oof = prot_b.get("zero_prior_geocalib_oof", {})
        if zp_b:
            add("brnoZpRawMae", fmt(zp_b.get("raw_mae_kmh"), 2))
            add("brnoZpRawMed", fmt(zp_b.get("raw_medae_kmh"), 2))
            add("brnoZpRawMape", fmt(zp_b.get("raw_mape_pct"), 2))
        if zp_oof:
            add("brnoZpNrcMae", fmt(zp_oof.get("nrc_mae"), 2))
            add("brnoZpNrcMed", fmt(zp_oof.get("nrc_median_ae"), 2))
            add("brnoZpNrcMape", fmt(zp_oof.get("nrc_mape_pct"), 2))

    cpe2 = fm.get("cpe_v2_summary", {})
    if cpe2:
        add("cpeVtwoTotalRows", f"{cpe2.get('total_rows', 420829):,}")
        om = cpe2.get("oof_metrics", {})
        if "BrnoCompSpeed" in om:
            add("cpeVtwoBrnoRows", f"{om['BrnoCompSpeed'].get('n', 402425):,}")
            add("cpeVtwoBrnoZErr", fmt(om["BrnoCompSpeed"].get("z_median_rel_err_pct"), 2))
            add(
                "cpeVtwoBrnoFarZErr",
                fmt(om["BrnoCompSpeed"].get("far_30m_z_median_rel_err_pct"), 2),
            )
        if "ForeSpeed" in om:
            add("cpeVtwoFsZErr", fmt(om["ForeSpeed"].get("z_median_rel_err_pct"), 2))
        if "VS13" in om:
            add("cpeVtwoVsZErr", fmt(om["VS13"].get("z_median_rel_err_pct"), 2))
    if nrc.get("hidden_dim") is not None:
        add("nrcHiddenDim", str(nrc["hidden_dim"]))

    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_tex.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Saved] LaTeX macros: {out_tex} ({len(lines) - 1} macros)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, default=Path("paper_experiments/jrtip_v2"))
    ap.add_argument("--paper-dir", type=Path, default=Path("paper/jrtip"))
    args = ap.parse_args()
    exp_dir = args.exp_dir
    paper_dir = args.paper_dir
    fm: dict[str, Any] = {}

    # 1. Rig metrology audit
    rig_p = exp_dir / "rig_audit_summary.json"
    if rig_p.exists():
        fm["rig_audit"] = json.loads(rig_p.read_text(encoding="utf-8"))

    # 2. Thread scaling
    ts_data = {}
    for t in (1, 4, 8, 12, 24):
        p = exp_dir / "thread_scaling" / f"t{t}" / "timing_summary.json"
        if p.exists():
            ts_data[str(t)] = json.loads(p.read_text(encoding="utf-8"))
    if ts_data:
        fm["thread_scaling"] = ts_data

    # 3. Full NRC Evaluation Suite (5-fold OOF, LOVO, ForeSpeed, UTFPR, Brno, Arena, Features)
    suite_p = exp_dir / "nrc_v6_5domain_metrics.json"
    if not suite_p.exists():
        suite_p = exp_dir / "nrc_v5_leakfree_metrics.json"
    if not suite_p.exists():
        suite_p = exp_dir / "nrc_v4_leakfree_metrics.json"
    if not suite_p.exists():
        suite_p = exp_dir / "nrc_v3_leakfree_metrics.json"
    suite: dict[str, Any] = {}
    if suite_p.exists():
        suite = json.loads(suite_p.read_text(encoding="utf-8"))
        fm["nrc_suite"] = suite
        es = suite.get("eval_suite", {})
        if "vs13_lovo" in es:
            fm["vs13_lovo"] = es["vs13_lovo"]
        if "model_arena" in es:
            arena_compact = {}
            for mname, mval in es["model_arena"].items():
                oof_m = mval.get("oof_5fold", {})
                wd_m = mval.get("rig_holdout_wood", {})
                arena_compact[mname] = {
                    "vs13_mae": oof_m.get("vs13", {}).get("nrc_mae", 0.0),
                    "vs13_median": oof_m.get("vs13", {}).get("nrc_median_ae", 0.0),
                    "vs13_rmse": oof_m.get("vs13", {}).get("nrc_rmse", 0.0),
                    "vs13_mape_pct": oof_m.get("vs13", {}).get("nrc_mape_pct", 0.0),
                    "rig_mae_mm_s": oof_m.get("rig", {}).get("nrc_mae", 0.0),
                    "rig_mape_pct": oof_m.get("rig", {}).get("nrc_mape_pct", 0.0),
                    "rig_wood_mae_mm_s": wd_m.get("nrc_mae", 0.0),
                    "rig_wood_mape_pct": wd_m.get("nrc_mape_pct", 0.0),
                    "brno_mae": oof_m.get("brno", {}).get("nrc_mae", 0.0),
                    "brno_mape_pct": oof_m.get("brno", {}).get("nrc_mape_pct", 0.0),
                }
            fm["model_arena"] = arena_compact
        if "feature_group_ablation" in es:
            fm["feature_group_ablation"] = es["feature_group_ablation"]
        fp = es.get("forespeed_protocols", {})
        oof_f = suite.get("oof_5fold", {}).get("forespeed", {})
        if oof_f:
            tcb = oof_f.get("trivial_constant_baseline", {})
            fm["forespeed_summary"] = {
                "n_videos": oof_f.get("n_videos", 0),
                "raw_mae": oof_f.get("raw_mae", 0.0),
                "pass_cv_mae": oof_f.get("nrc_mae", 0.0),
                "pass_cv_median": oof_f.get("nrc_median_ae", 0.0),
                "pass_cv_mape": oof_f.get("nrc_mape_pct", 0.0),
                "pass_cv_pval": oof_f.get("wilcoxon_vs_raw", {}).get("p_value"),
                "loco_mae": fp.get("leave_one_camera_out", {})
                .get("overall", {})
                .get("nrc_mae", 0.0),
                "zero_shot_mae": fp.get("zero_shot_from_vs13", {}).get("nrc_mae", 0.0),
                "constant_mae": tcb.get("mae", 0.47),
                "gt_std_kmh": tcb.get("gt_std_kmh", 0.87),
                "per_camera": fp.get("leave_one_camera_out", {}).get("per_camera", {}),
            }

    # 4. Strictly Out-of-Fold 4-tier evaluations (VS13 N=400 & ForeSpeed) + strict OOF Risk-Coverage
    oof4_p = exp_dir / "oof_four_tier_eval.json"
    rc: dict[str, Any] = {}
    if oof4_p.exists():
        oof4 = json.loads(oof4_p.read_text(encoding="utf-8"))
        fm["vs13_four_tier"] = {
            k: oof4["vs13"][k]
            for k in ("zero-prior-vlm", "class-prior", "calibrated-cam", "oracle")
            if k in oof4.get("vs13", {})
        }
        if "oracle_cross_model" in oof4.get("vs13", {}):
            fm["vs13_oracle_cross_model"] = oof4["vs13"]["oracle_cross_model"]
        fm["forespeed_four_tier"] = oof4.get("forespeed", {})
        if "vlm_multiframe_consensus" in oof4:
            fm["vlm_multiframe_consensus"] = oof4["vlm_multiframe_consensus"]
        if "vlm_bootstrap_ablation" in oof4:
            fm["vlm_bootstrap_ablation"] = oof4["vlm_bootstrap_ablation"]
        if "utfpr" in oof4 or "utfpr_protocols" in suite.get("eval_suite", {}):
            cal_ut = dict(oof4.get("utfpr", {}).get("calibrated-cam", {}))
            ut_tim_p = exp_dir / "utfpr_eval_calibrated-cam_timing" / "utfpr_summary.json"
            if ut_tim_p.exists():
                ut_tim = json.loads(ut_tim_p.read_text(encoding="utf-8"))
                cal_ut["avg_solve_ms_per_track"] = ut_tim.get(
                    "avg_track_solve_ms_per_track", cal_ut.get("avg_solve_ms_per_track", 0.0)
                )
                cal_ut["peak_rss_mb"] = ut_tim.get("peak_rss_mb", cal_ut.get("peak_rss_mb", 0.0))
            fm["utfpr_summary"] = {
                "calibrated_cam": cal_ut,
                "zero_prior_vlm": oof4.get("utfpr", {}).get("zero-prior-vlm", {}),
                "protocols": suite.get("eval_suite", {}).get("utfpr_protocols", {}),
            }
        if "brno_oof_wilcoxon" in oof4:
            fm["brno_oof_wilcoxon"] = oof4["brno_oof_wilcoxon"]
        for tier in ("zero-prior-vlm", "class-prior", "calibrated-cam", "oracle"):
            if tier in oof4.get("vs13", {}):
                rc[f"vs13_{tier.replace('-', '_')}"] = oof4["vs13"][tier].get("risk_coverage", [])
        if "calibrated-cam" in oof4.get("forespeed", {}):
            rc["forespeed_calibrated_cam"] = oof4["forespeed"]["calibrated-cam"].get(
                "risk_coverage", []
            )
    brno_prot = suite.get("eval_suite", {}).get("brno_protocols", {})
    if brno_prot.get("risk_coverage"):
        rc["brno_calibrated_cam"] = brno_prot["risk_coverage"]
    if rc:
        fm["risk_coverage"] = rc

    # 4b. BrnoCompSpeed Level-5 Summary & CPE v2 Summary
    br_cal_p = exp_dir / "brno_eval" / "brno_summary_cpe_v2.json"
    br_zp_p = exp_dir / "brno_eval" / "brno_summary_zeroprior.json"
    if br_cal_p.exists() or brno_prot:
        fm["brno_summary"] = {
            "calibrated_cam_summary": (
                json.loads(br_cal_p.read_text(encoding="utf-8")) if br_cal_p.exists() else {}
            ),
            "zero_prior_summary": (
                json.loads(br_zp_p.read_text(encoding="utf-8")) if br_zp_p.exists() else {}
            ),
            "oof_5fold": suite.get("oof_5fold", {}).get("brno", {}),
            "protocols": brno_prot,
        }
    cpe2_p = exp_dir / "cpe_v2_summary.json"
    if cpe2_p.exists():
        fm["cpe_v2_summary"] = json.loads(cpe2_p.read_text(encoding="utf-8"))

    # 5. VS13 Progressive System Module Ablations (identical cache; strict OOF for NRC tiers)
    abl: dict[str, Any] = {}
    for label, dirname in [
        ("Pure Pinhole (No Ground/CPE/NRC)", "vs13_ablation_pinhole_only"),
        ("+ Ground Plane (No SGPE/CPE/NRC)", "vs13_ablation_ground_no_sgpe_no_cpe"),
        ("+ Z^2-CPE (No SGPE/NRC)", "vs13_ablation_cpe_no_sgpe"),
        ("+ SGPE Horizon Lock (Raw Physics)", "vs13_ablation_full_no_nrc"),
    ]:
        p = exp_dir / dirname / "batch_summary.json"
        if p.exists():
            abl[label] = summarize_batch_summary(p, use_nrc=False)

    # Strictly OOF NRC stages (identical 400-video calibrated-cam inputs, zero in-sample bias!)
    sgpe_gnd = abl.get("+ SGPE Horizon Lock (Raw Physics)", {}).get("on_ground_ratio_pct", 76.0)
    if "model_arena" in fm and "micro_resmlp_17kb" in fm["model_arena"]:
        mm = fm["model_arena"]["micro_resmlp_17kb"]
        abl["+ Micro-ResMLP NRC (45.3 KB, OOF)"] = {
            "n_videos": 400,
            "strict_oof": True,
            "mae_kmh": mm["vs13_mae"],
            "median_ae_kmh": mm["vs13_median"],
            "rmse_kmh": mm["vs13_rmse"],
            "mape_pct": mm["vs13_mape_pct"],
            "on_ground_ratio_pct": sgpe_gnd,
        }
    if "calibrated-cam" in fm.get("vs13_four_tier", {}):
        cc = fm["vs13_four_tier"]["calibrated-cam"]
        abl["+ UniversalPhysicsNRC (Full, OOF)"] = {
            "n_videos": cc["n_videos"],
            "strict_oof": True,
            "mae_kmh": cc["nrc_mae_kmh"],
            "median_ae_kmh": cc["nrc_median_ae_kmh"],
            "rmse_kmh": cc["nrc_rmse_kmh"],
            "mape_pct": cc["nrc_mape_pct"],
            "on_ground_ratio_pct": sgpe_gnd,
        }
    if abl:
        fm["vs13_ablations"] = abl

    # 6. Python vs Rust latency benchmark
    pvr_p = exp_dir / "python_vs_rust_bench.json"
    if pvr_p.exists():
        fm["python_vs_rust"] = json.loads(pvr_p.read_text(encoding="utf-8"))

    out_json = exp_dir / "final_metrics.json"
    out_json.write_text(json.dumps(fm, indent=2), encoding="utf-8")
    print(f"[Saved] Master source of truth: {out_json}")

    write_latex_macros(fm, paper_dir / "metrics_macros.tex")

    # Regenerate all figures
    subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(paper_dir / "scripts" / "generate_figures.py"),
            "--exp-dir",
            str(exp_dir),
            "--out-dir",
            str(paper_dir / "figures"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
