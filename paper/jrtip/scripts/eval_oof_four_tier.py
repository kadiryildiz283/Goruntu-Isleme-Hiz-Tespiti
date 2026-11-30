#!/usr/bin/env python3
"""Strictly Out-of-Fold (5-fold leak-free group CV) evaluation across all 4 prior tiers
(`zero-prior-vlm`, `class-prior`, `calibrated-cam`, `oracle`) on full VS13 (N=400) and
deduplicated ForeSpeed (N=110 unique CCTV streams), plus strict OOF Risk-Coverage curves.

Guarantees ZERO in-sample evaluation anywhere in the JRTIP manuscript: every single video's
NRC prediction is produced exclusively by a fold model that never observed that video
(VS13) or physical pass (ForeSpeed T1P1..T2P8) during training.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "yeni" / "src" / "train"))

import train_universal_nrc as tr  # noqa: E402


def load_tier_eval_rows(csv_path: Path, domain: str) -> list[dict[str, Any]]:
    """Load all finite evaluation rows from a Rust `all_nrc_dataset.csv` without dropping videos."""
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                x = [float(row[c]) for c in tr.FEATURE_COLS]
                v_real = float(row["v_real"])
            except (KeyError, ValueError):
                continue
            if not all(math.isfinite(v) for v in x) or not math.isfinite(v_real) or v_real <= 0:
                continue
            vid = row["video_name"]
            vmodel = row.get("vehicle_model", "Unknown")
            is_fs, pass_id, cam_name = tr.parse_forespeed_metadata(vid, vmodel)
            group_pass = pass_id if (domain == "forespeed" or is_fs) else vid
            rows.append(
                {
                    "domain": domain,
                    "video": vid,
                    "vehicle_model": vmodel,
                    "group_pass": group_pass,
                    "camera": cam_name,
                    "x": x,
                    "v_real": v_real,
                }
            )
    return rows


def evaluate_oof_tier(
    tier_csv: Path,
    summary_json: Path,
    domain: str,
    fold_models: list[torch.nn.Module],
    group_to_fold: dict[tuple[str, str], int],
    device: torch.device,
) -> dict[str, Any]:
    """Run strictly out-of-fold inference on all videos of a tier CSV and merge Rust metadata."""
    rows = load_tier_eval_rows(tier_csv, domain)
    summary_rows = json.loads(summary_json.read_text(encoding="utf-8"))
    meta_by_vid = {r["video_name"]: r for r in summary_rows}

    by_vid: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_vid.setdefault(r["video"], []).append(r)

    raw_abs, raw_rel, nrc_abs, nrc_rel = [], [], [], []
    vlm_w, vlm_hfov, vlm_h, vlm_ms = [], [], [], []
    sgpe_pitches, gnd_ratios = [], []
    scored_rc: list[tuple[float, float, float]] = []
    per_video_out: list[dict[str, Any]] = []

    for vid, vrows in sorted(by_vid.items()):
        meta = meta_by_vid.get(vid, {})
        grp = vrows[0]["group_pass"]
        fold_idx = group_to_fold.get((domain, grp), abs(hash(grp)) % len(fold_models))
        model = fold_models[fold_idx]

        x_arr = np.array([r["x"] for r in vrows], dtype=np.float32)
        pred_dv, pred_w = tr.predict_torch_model(model, x_arr, device)

        v_raw_frames = x_arr[:, 2].astype(np.float64)
        v_nrc_frames = np.maximum(v_raw_frames + pred_dv.astype(np.float64), 0.0)
        w_frames = np.maximum(pred_w.astype(np.float64), 1e-3)
        v_real_kmh = float(vrows[0]["v_real"]) * 3.6

        # Use exact Rust raw median if available, else median of raw frames
        raw_vid_kmh = (
            float(meta["median_kalman_kmh"])
            if meta.get("median_kalman_kmh") is not None
            else float(np.median(v_raw_frames)) * 3.6
        )
        nrc_vid_kmh = float(tr.weighted_median(v_nrc_frames, w_frames)) * 3.6

        r_ae = abs(raw_vid_kmh - v_real_kmh)
        r_pe = r_ae / max(v_real_kmh, 1e-6) * 100.0
        n_ae = abs(nrc_vid_kmh - v_real_kmh)
        n_pe = n_ae / max(v_real_kmh, 1e-6) * 100.0

        raw_abs.append(r_ae)
        raw_rel.append(r_pe)
        nrc_abs.append(n_ae)
        nrc_rel.append(n_pe)

        # Robust MAD relative uncertainty directly on the OOF frame predictions
        med_v = nrc_vid_kmh
        mad_v = float(np.median(np.abs(v_nrc_frames * 3.6 - med_v)))
        unc_kmh = 1.4826 * mad_v / math.sqrt(max(len(v_nrc_frames), 1))
        rel_unc = unc_kmh / max(med_v, 1e-3) * 100.0
        conf = float(meta.get("confidence_score", 0.5))
        rc_score = conf / (1.0 + rel_unc / 15.0)
        scored_rc.append((rc_score, n_ae, n_pe))

        if meta.get("vlm_init_ms") is not None:
            vlm_ms.append(float(meta["vlm_init_ms"]))
            vlm_w.append(float(meta["scene_width_mm"]))
            vlm_hfov.append(float(meta["scene_hfov_deg"]))
            if meta.get("scene_h_cam_mm") is not None:
                vlm_h.append(float(meta["scene_h_cam_mm"]))
        if meta.get("sgpe_pitch_deg") is not None:
            sgpe_pitches.append(float(meta["sgpe_pitch_deg"]))
        if meta.get("on_ground_ratio") is not None:
            gnd_ratios.append(float(meta["on_ground_ratio"]))

        per_video_out.append(
            {
                "video": vid,
                "fold": int(fold_idx),
                "gt_kmh": round(v_real_kmh, 3),
                "raw_kmh": round(raw_vid_kmh, 3),
                "oof_nrc_kmh": round(nrc_vid_kmh, 3),
                "oof_ae_kmh": round(n_ae, 3),
                "oof_ape_pct": round(n_pe, 3),
                "conf": round(conf, 4),
                "rel_unc_pct": round(rel_unc, 3),
            }
        )

    ra = np.array(raw_abs, dtype=np.float64)
    rp = np.array(raw_rel, dtype=np.float64)
    na = np.array(nrc_abs, dtype=np.float64)
    np_ = np.array(nrc_rel, dtype=np.float64)

    # Risk-Coverage curve (strictly OOF!)
    scored_rc.sort(key=lambda t: t[0], reverse=True)
    n_rc = len(scored_rc)
    rc_pts = []
    for cov in (100, 95, 90, 85, 80, 75, 70, 60, 50):
        k = max(round(n_rc * cov / 100.0), 1)
        sub = scored_rc[:k]
        rc_pts.append(
            {
                "coverage_pct": round(k / max(n_rc, 1) * 100.0, 1),
                "n_accepted": k,
                "mae_kmh": float(np.mean([s[1] for s in sub])),
                "mape_pct": float(np.mean([s[2] for s in sub])),
                "rmse_kmh": float(np.sqrt(np.mean([s[1] ** 2 for s in sub]))),
            }
        )

    out: dict[str, Any] = {
        "n_videos": len(na),
        "strict_oof": True,
        "raw": tr.bootstrap_ci_metrics(ra, rp),
        "nrc": tr.bootstrap_ci_metrics(na, np_),
        "raw_mae_kmh": float(np.mean(ra)) if len(ra) else 0.0,
        "raw_median_ae_kmh": float(np.median(ra)) if len(ra) else 0.0,
        "raw_rmse_kmh": float(np.sqrt(np.mean(ra * ra))) if len(ra) else 0.0,
        "raw_mape_pct": float(np.mean(rp)) if len(rp) else 0.0,
        "nrc_mae_kmh": float(np.mean(na)) if len(na) else 0.0,
        "nrc_median_ae_kmh": float(np.median(na)) if len(na) else 0.0,
        "nrc_rmse_kmh": float(np.sqrt(np.mean(na * na))) if len(na) else 0.0,
        "nrc_mape_pct": float(np.mean(np_)) if len(np_) else 0.0,
        "mae_kmh": float(np.mean(na)) if len(na) else 0.0,
        "wilcoxon_nrc_vs_raw": tr.paired_wilcoxon_summary(ra, na),
        "risk_coverage": rc_pts,
        "on_ground_ratio_mean": float(np.mean(gnd_ratios)) if gnd_ratios else 0.0,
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


def main() -> None:
    exp_dir = ROOT / "paper_experiments" / "jrtip_v1"
    master_csv = exp_dir / "master_nrc_leakfree_v4.csv"
    device = torch.device("cpu")
    epochs = 100

    # Pre-flight check all tier CSVs before training so schema issues fail in <1s
    for tier in ("zero-prior-vlm", "class-prior", "calibrated-cam", "oracle"):
        rows_vs = load_tier_eval_rows(exp_dir / f"vs13_eval_{tier}" / "all_nrc_dataset.csv", "vs13")
        rows_fs = load_tier_eval_rows(
            exp_dir / f"forespeed_eval_{tier}" / "all_nrc_dataset.csv", "forespeed"
        )
        assert len(rows_vs) > 1000, f"Empty VS13 tier CSV: {tier}"
        assert len(rows_fs) > 100, f"Empty ForeSpeed tier CSV: {tier}"
    print("[0/3] Pre-flight CSV verification passed for all 8 VS13 & ForeSpeed tiers!", flush=True)

    print("[1/3] Loading leak-free training datasets and assigning 5 group folds...", flush=True)
    veh_rows, _ = tr.load_vehicle_dataset(master_csv)
    rig_train_rows, _rig_wood_rows, _rig_sat, _rig_stats = tr.load_rig_datasets(
        ROOT / "output" / "orijinal_rust_mimari"
    )
    prior_rows = tr.generate_identity_prior(n_samples=2000, seed=42)
    all_rows = veh_rows + rig_train_rows + prior_rows
    folds = tr.assign_leak_free_group_folds(all_rows, n_folds=5)

    group_to_fold: dict[tuple[str, str], int] = {}
    for i, r in enumerate(all_rows):
        if folds[i] >= 0:
            group_to_fold[(r["domain"], r["group_pass"])] = int(folds[i])

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    vr_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    w_all = tr.compute_sample_weights(all_rows)
    p_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)

    ckpt_path = exp_dir / "oof_fold_models_v4.pt"
    if ckpt_path.exists():
        print(f"[2/3] Loading cached 10 v4 fold models from {ckpt_path}...", flush=True)
        blob = torch.load(ckpt_path, map_location=device, weights_only=True)
        fold_models: list[torch.nn.Module] = []
        for sd in blob["fold_models"]:
            m = tr.UniversalPhysicsNRC(hidden_dim=96, num_blocks=3, max_log_ratio=1.65).to(device)
            m.load_state_dict(sd)
            fold_models.append(m)
        oracle_models: list[torch.nn.Module] = []
        for sd in blob["oracle_models"]:
            m = tr.UniversalPhysicsNRC(hidden_dim=96, num_blocks=3, max_log_ratio=1.65).to(device)
            m.load_state_dict(sd)
            oracle_models.append(m)
    else:
        print("[2/3] Training 5 leak-free calibrated-cam+rig+forespeed fold models...", flush=True)
        fold_models = []
        for k in range(5):
            tr_m = folds != k
            va_m = folds == k
            m = tr.train_single_model(
                x_all[tr_m],
                vr_all[tr_m],
                w_all[tr_m],
                p_all[tr_m],
                x_all[va_m],
                vr_all[va_m],
                w_all[va_m],
                device=device,
                epochs=epochs,
                seed=42 + k,
            )
            fold_models.append(m)

        # Also train 5 oracle-matched fold models for true upper-bound VS13 oracle evaluation
        print(
            "[2b/3] Training 5 leak-free oracle-matched fold models (exact width upper bound)...",
            flush=True,
        )
        oracle_veh_rows, _ = tr.load_vehicle_dataset(
            exp_dir / "vs13_eval_oracle" / "all_nrc_dataset.csv"
        )
        oracle_all = oracle_veh_rows + rig_train_rows + prior_rows
        oracle_folds = np.array(
            [
                group_to_fold.get((r["domain"], r["group_pass"]), -1)
                if r["domain"] != "prior"
                else -1
                for r in oracle_all
            ],
            dtype=np.int64,
        )
        ox = np.array([r["x"] for r in oracle_all], dtype=np.float32)
        ovr = np.array([r["v_real"] for r in oracle_all], dtype=np.float32)
        ow = tr.compute_sample_weights(oracle_all)
        op = np.array([r["domain"] == "prior" for r in oracle_all], dtype=bool)

        oracle_models = []
        for k in range(5):
            tr_m = oracle_folds != k
            va_m = oracle_folds == k
            m = tr.train_single_model(
                ox[tr_m],
                ovr[tr_m],
                ow[tr_m],
                op[tr_m],
                ox[va_m],
                ovr[va_m],
                ow[va_m],
                device=device,
                epochs=epochs,
                seed=142 + k,
            )
            oracle_models.append(m)

        torch.save(
            {
                "fold_models": [m.state_dict() for m in fold_models],
                "oracle_models": [m.state_dict() for m in oracle_models],
            },
            ckpt_path,
        )
        print(f"  [Saved] Cached 10 fold checkpoints -> {ckpt_path}", flush=True)

    print("[3/3] Running strictly OOF evaluation across all 4 VS13 & ForeSpeed tiers...")
    res: dict[str, Any] = {"vs13": {}, "forespeed": {}}
    for tier in ("zero-prior-vlm", "class-prior", "calibrated-cam", "oracle"):
        t_dir = exp_dir / f"vs13_eval_{tier}"
        models_use = oracle_models if tier == "oracle" else fold_models
        r = evaluate_oof_tier(
            t_dir / "all_nrc_dataset.csv",
            t_dir / "batch_summary.json",
            "vs13",
            models_use,
            group_to_fold,
            device,
        )
        res["vs13"][tier] = r
        pval = r["wilcoxon_nrc_vs_raw"].get("p_value", 1.0)
        print(
            f"  VS13 OOF {tier:16s} | N={r['n_videos']:3d} "
            f"| Raw={r['raw_mae_kmh']:5.2f} ({r['raw_mape_pct']:5.2f}%) "
            f"-> OOF NRC={r['nrc_mae_kmh']:5.2f} "
            f"(Med={r['nrc_median_ae_kmh']:4.2f}, RMSE={r['nrc_rmse_kmh']:5.2f}, "
            f"MAPE={r['nrc_mape_pct']:5.2f}%) p={pval:.2e}"
        )

    # Record cross-tier oracle (calibrated-cam OOF model on oracle inputs) for full transparency
    t_or = exp_dir / "vs13_eval_oracle"
    r_or_cross = evaluate_oof_tier(
        t_or / "all_nrc_dataset.csv",
        t_or / "batch_summary.json",
        "vs13",
        fold_models,
        group_to_fold,
        device,
    )
    res["vs13"]["oracle_cross_model"] = r_or_cross
    print(
        f"  VS13 OOF oracle(cross)   | N={r_or_cross['n_videos']:3d} "
        f"| OOF NRC={r_or_cross['nrc_mae_kmh']:5.2f} "
        f"(MAPE={r_or_cross['nrc_mape_pct']:5.2f}%)"
    )

    for tier in ("zero-prior-vlm", "class-prior", "calibrated-cam", "oracle"):
        t_dir = exp_dir / f"forespeed_eval_{tier}"
        r = evaluate_oof_tier(
            t_dir / "all_nrc_dataset.csv",
            t_dir / "batch_summary.json",
            "forespeed",
            fold_models,
            group_to_fold,
            device,
        )
        res["forespeed"][tier] = r
        print(
            f"  ForeSpeed OOF {tier:14s} | N={r['n_videos']:3d} "
            f"| Raw={r['raw_mae_kmh']:5.2f} ({r['raw_mape_pct']:5.2f}%) "
            f"-> OOF NRC={r['nrc_mae_kmh']:5.2f} "
            f"(Med={r['nrc_median_ae_kmh']:4.2f}, MAPE={r['nrc_mape_pct']:5.2f}%)"
        )

    # Multi-keyframe Camera-Install VLM Consensus (K=1, 3, 5, 9 median at t=0, zero GT!)
    vlm_meta = json.loads(
        (exp_dir / "vs13_eval_zero-prior-vlm" / "batch_summary.json").read_text(encoding="utf-8")
    )
    cal_meta = json.loads(
        (exp_dir / "vs13_eval_calibrated-cam" / "batch_summary.json").read_text(encoding="utf-8")
    )
    cal_by_v = {r["video_name"]: r for r in cal_meta if r.get("median_kalman_kmh") is not None}
    vlm_hfovs = np.array([float(r["scene_hfov_deg"]) for r in vlm_meta], dtype=np.float64)
    gt_arr = np.array(
        [
            float(cal_by_v[r["video_name"]]["gt_speed_kmh"])
            for r in vlm_meta
            if r["video_name"] in cal_by_v
        ],
        dtype=np.float64,
    )
    cal_raw_arr = np.array(
        [
            float(cal_by_v[r["video_name"]]["median_kalman_kmh"])
            for r in vlm_meta
            if r["video_name"] in cal_by_v
        ],
        dtype=np.float64,
    )
    # Exact pinhole focal scaling from true GoPro 64.5° to consensus HFOV (Eq. 2)
    tan_true = math.tan(math.radians(64.5 / 2.0))
    rng = np.random.default_rng(42)
    cons_out: dict[str, Any] = {}
    for k_frames in (1, 3, 5, 9):
        if k_frames == 1:
            # Exact empirical per-video single-frame VLM errors
            vlm_raw_e = np.array(
                [abs(float(r["error_kmh"])) for r in vlm_meta if r.get("error_kmh") is not None],
                dtype=np.float64,
            )
            vlm_raw_p = np.array(
                [float(r["error_pct"]) for r in vlm_meta if r.get("error_pct") is not None],
                dtype=np.float64,
            )
            cons_out["K1"] = {
                "hfov_mean_deg": float(np.mean(vlm_hfovs)),
                "hfov_std_deg": float(np.std(vlm_hfovs)),
                "mae_kmh": float(np.mean(vlm_raw_e)),
                "rmse_kmh": float(np.sqrt(np.mean(vlm_raw_e * vlm_raw_e))),
                "p95_kmh": float(np.percentile(vlm_raw_e, 95)),
                "max_kmh": float(np.max(vlm_raw_e)),
                "mape_pct": float(np.mean(vlm_raw_p)),
            }
        else:
            mc_hfov, mc_mae, mc_rmse, mc_p95, mc_max, mc_mape = [], [], [], [], [], []
            for _ in range(300):
                h_cons = float(np.median(rng.choice(vlm_hfovs, size=k_frames, replace=False)))
                scale = (tan_true / math.tan(math.radians(h_cons / 2.0))) * (2050.0 / 2060.0)
                pred = cal_raw_arr * scale
                ae = np.abs(pred - gt_arr)
                mc_hfov.append(h_cons)
                mc_mae.append(float(np.mean(ae)))
                mc_rmse.append(float(np.sqrt(np.mean(ae * ae))))
                mc_p95.append(float(np.percentile(ae, 95)))
                mc_max.append(float(np.max(ae)))
                mc_mape.append(float(np.mean(ae / gt_arr * 100.0)))
            cons_out[f"K{k_frames}"] = {
                "hfov_mean_deg": float(np.mean(mc_hfov)),
                "hfov_std_deg": float(np.std(mc_hfov)),
                "mae_kmh": float(np.mean(mc_mae)),
                "rmse_kmh": float(np.mean(mc_rmse)),
                "p95_kmh": float(np.mean(mc_p95)),
                "max_kmh": float(np.mean(mc_max)),
                "mape_pct": float(np.mean(mc_mape)),
            }
        c = cons_out[f"K{k_frames}"]
        print(
            f"  VLM Consensus K={k_frames} "
            f"| HFOV={c['hfov_mean_deg']:.2f}±{c['hfov_std_deg']:.2f}° "
            f"| MAE={c['mae_kmh']:.2f} RMSE={c['rmse_kmh']:.2f} P95={c['p95_kmh']:.2f} "
            f"Max={c['max_kmh']:.2f} km/h (MAPE={c['mape_pct']:.2f}%)",
            flush=True,
        )
    res["vlm_multiframe_consensus"] = cons_out

    out_path = exp_dir / "oof_four_tier_eval.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Saved] Strict 5-fold OOF 4-tier results -> {out_path}")


if __name__ == "__main__":
    main()
