#!/usr/bin/env python3
"""Strictly Out-of-Fold (5-fold leak-free group CV) evaluation across all 4 prior tiers
(`zero-prior-vlm`, `class-prior`, `calibrated-cam`, `oracle`) on full VS13 (N=400) and
deduplicated ForeSpeed (N=110 unique CCTV streams), plus strict OOF Risk-Coverage curves.

Guarantees ZERO in-sample evaluation anywhere in the JRTIP manuscript: every single video's
NRC prediction is produced exclusively by a fold model that never observed that video
(VS13) or physical pass (ForeSpeed T1P1..T2P8) during training.
"""

from __future__ import annotations

import argparse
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


def _fallback_wilcoxon_pvalue(diff: np.ndarray) -> float | None:
    """Exact two-sided normal-approx Wilcoxon signed-rank p-value when scipy is unavailable."""
    nz = diff[np.abs(diff) > 1e-12]
    n = len(nz)
    if n < 6:
        return None
    abs_d = np.abs(nz)
    order = np.argsort(abs_d)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    w_pos = float(np.sum(ranks[nz > 0]))
    w_neg = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    std_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if std_w <= 0:
        return 1.0
    z = (abs(w_stat - mean_w) - 0.5) / std_w
    return float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))


def safe_wilcoxon(err_base: np.ndarray, err_model: np.ndarray) -> dict[str, Any]:
    out = tr.paired_wilcoxon_summary(err_base, err_model)
    if out.get("p_value") is None:
        out["p_value"] = _fallback_wilcoxon_pvalue(err_model - err_base)
    return out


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
        "wilcoxon_nrc_vs_raw": safe_wilcoxon(ra, na),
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", type=Path, default=Path("paper_experiments/jrtip_v2"))
    ap.add_argument("--fold-ckpt", type=Path, default=None)
    ap.add_argument("--master-csv", type=Path, default=None)
    ap.add_argument("--rig-root", type=Path, default=None)
    ap.add_argument("--brno-csv", type=Path, default=None)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    exp_dir = args.exp_dir if args.exp_dir.is_absolute() else (ROOT / args.exp_dir)
    rig_root = (
        (args.rig_root if args.rig_root.is_absolute() else ROOT / args.rig_root)
        if args.rig_root is not None
        else (ROOT / "output" / "orijinal_rust_mimari")
    )
    if args.master_csv is not None:
        master_csv = args.master_csv if args.master_csv.is_absolute() else (ROOT / args.master_csv)
    else:
        cand = exp_dir / "master_nrc_cpe2_vs13_fs.csv"
        master_csv = cand if cand.exists() else (exp_dir / "master_nrc_leakfree_v4.csv")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[Init] Device = {device}", flush=True)
    epochs = 100
    batch_size = 1024 if device.type == "cuda" else 512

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
    utfpr_csv = exp_dir / "utfpr_eval_calibrated-cam" / "all_nrc_dataset.csv"
    utfpr_rows, _ = tr.load_utfpr_dataset(utfpr_csv) if utfpr_csv.exists() else ([], {})
    rig_train_rows, _rig_wood_rows, _rig_sat, _rig_stats = tr.load_rig_datasets(rig_root)
    prior_rows = tr.generate_identity_prior(n_samples=2500, seed=42)
    all_rows = veh_rows + utfpr_rows + rig_train_rows + prior_rows
    folds = tr.assign_leak_free_group_folds(all_rows, n_folds=5)

    group_to_fold: dict[tuple[str, str], int] = {}
    for i, r in enumerate(all_rows):
        if folds[i] >= 0:
            group_to_fold[(r["domain"], r["group_pass"])] = int(folds[i])

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    vr_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    w_all = tr.compute_sample_weights(all_rows)
    p_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)

    ckpt_path = (
        (args.fold_ckpt if args.fold_ckpt.is_absolute() else ROOT / args.fold_ckpt)
        if args.fold_ckpt is not None
        else (exp_dir / "oof_fold_models_v6.pt")
    )
    hidden_dim = 128
    if ckpt_path.exists():
        print(f"[2/3] Loading cached 5-fold checkpoints from {ckpt_path}...", flush=True)
        blob = torch.load(ckpt_path, map_location=device, weights_only=True)
        hidden_dim = int(blob.get("hidden_dim", 96))
        if "group_to_fold" in blob:
            for ks, fv in blob["group_to_fold"].items():
                d_s, g_s = ks.split("::", 1)
                group_to_fold[(d_s, g_s)] = int(fv)
        fold_models: list[torch.nn.Module] = []
        for sd in blob["fold_models"]:
            m = tr.UniversalPhysicsNRC(hidden_dim=hidden_dim, num_blocks=3, max_log_ratio=1.65).to(
                device
            )
            m.load_state_dict(sd)
            fold_models.append(m)
        if blob.get("oracle_models"):
            oracle_models: list[torch.nn.Module] = []
            for sd in blob["oracle_models"]:
                m = tr.UniversalPhysicsNRC(
                    hidden_dim=hidden_dim, num_blocks=3, max_log_ratio=1.65
                ).to(device)
                m.load_state_dict(sd)
                oracle_models.append(m)
        else:
            print(
                f"[2b/3] Training 5 leak-free oracle-matched fold models (d={hidden_dim})...",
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
                    batch_size=batch_size,
                    seed=142 + k,
                    hidden_dim=hidden_dim,
                )
                oracle_models.append(m)
            blob["oracle_models"] = [
                {kk: vv.detach().cpu() for kk, vv in m.state_dict().items()} for m in oracle_models
            ]
            torch.save(blob, ckpt_path)
            print(f"  [Saved] Updated checkpoint with oracle folds -> {ckpt_path}", flush=True)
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

    # Multi-keyframe Camera-Install VLM Consensus (K=1, 3, 5, 9 median on v1 archive, zero GT!)
    v1_vs_summary = exp_dir / "vs13_eval_zero-prior-vlm_v1" / "batch_summary.json"
    vlm_meta_path = (
        v1_vs_summary
        if v1_vs_summary.exists()
        else (exp_dir / "vs13_eval_zero-prior-vlm" / "batch_summary.json")
    )
    vlm_meta = json.loads(vlm_meta_path.read_text(encoding="utf-8"))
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

    # Paired VLM v1 (single blind 1.5s frame) vs VLM v2 + AutoScale ablation (strict OOF!)
    vlm_ablation: dict[str, Any] = {}
    for dom, v1_name, v2_name, v2_cache_name in [
        ("vs13", "vs13_eval_zero-prior-vlm_v1", "vs13_eval_zero-prior-vlm", "vlm_cache_vs13_v2"),
        (
            "forespeed",
            "forespeed_eval_zero-prior-vlm_v1",
            "forespeed_eval_zero-prior-vlm",
            "vlm_cache_forespeed_v2",
        ),
    ]:
        p1_csv = exp_dir / v1_name / "all_nrc_dataset.csv"
        p1_sum = exp_dir / v1_name / "batch_summary.json"
        if not (p1_csv.exists() and p1_sum.exists()):
            continue
        r_v1 = evaluate_oof_tier(p1_csv, p1_sum, dom, fold_models, group_to_fold, device)
        r_v2 = res[dom]["zero-prior-vlm"]

        def _per_vid_errors(t_dir: Path, dom_name: str = dom) -> dict[str, tuple[float, float]]:
            rows_d = load_tier_eval_rows(t_dir / "all_nrc_dataset.csv", dom_name)
            meta_d = {
                x["video_name"]: x
                for x in json.loads((t_dir / "batch_summary.json").read_text(encoding="utf-8"))
            }
            by_v: dict[str, list[dict[str, Any]]] = {}
            for row in rows_d:
                by_v.setdefault(row["video"], []).append(row)
            out_e: dict[str, tuple[float, float]] = {}
            for vid, vr in sorted(by_v.items()):
                meta = meta_d.get(vid, {})
                grp = vr[0]["group_pass"]
                f_idx = group_to_fold.get((dom_name, grp), abs(hash(grp)) % len(fold_models))
                x_a = np.array([row["x"] for row in vr], dtype=np.float32)
                pdv, pw = tr.predict_torch_model(fold_models[f_idx], x_a, device)
                v_raw_f = x_a[:, 2].astype(np.float64)
                v_nrc_f = np.maximum(v_raw_f + pdv.astype(np.float64), 0.0)
                w_f = np.maximum(pw.astype(np.float64), 1e-3)
                gt_k = float(vr[0]["v_real"]) * 3.6
                raw_k = (
                    float(meta["median_kalman_kmh"])
                    if meta.get("median_kalman_kmh") is not None
                    else float(np.median(v_raw_f)) * 3.6
                )
                nrc_k = float(tr.weighted_median(v_nrc_f, w_f)) * 3.6
                out_e[vid] = (abs(raw_k - gt_k), abs(nrc_k - gt_k))
            return out_e

        pv1 = _per_vid_errors(exp_dir / v1_name)
        pv2 = _per_vid_errors(exp_dir / v2_name)
        common = sorted(set(pv1) & set(pv2))
        e1_raw = np.array([pv1[v][0] for v in common], dtype=np.float64)
        e2_raw = np.array([pv2[v][0] for v in common], dtype=np.float64)
        e1_nrc = np.array([pv1[v][1] for v in common], dtype=np.float64)
        e2_nrc = np.array([pv2[v][1] for v in common], dtype=np.float64)
        w_raw = safe_wilcoxon(e1_raw, e2_raw)
        w_nrc = safe_wilcoxon(e1_nrc, e2_nrc)

        srcs: dict[str, int] = {}
        n_total_v2 = 0
        n_anchor_grounded = 0
        v2_cdir = exp_dir / v2_cache_name
        if v2_cdir.exists():
            for cf in v2_cdir.glob("*.vlm_v2.json"):
                inf = json.loads(cf.read_text(encoding="utf-8")).get("inference", {})
                auto = inf.get("autoscale") or {}
                s = str(auto.get("scale_source", "vlm_direct"))
                srcs[s] = srcs.get(s, 0) + 1
                n_total_v2 += 1
                if s in ("anchor_fused", "ratio_fused"):
                    n_anchor_grounded += 1

        vlm_ablation[dom] = {
            "n_paired": len(common),
            "v1": {
                "n_videos": r_v1["n_videos"],
                "raw_mae_kmh": r_v1["raw_mae_kmh"],
                "raw_mape_pct": r_v1["raw_mape_pct"],
                "nrc_mae_kmh": r_v1["nrc_mae_kmh"],
                "nrc_median_ae_kmh": r_v1["nrc_median_ae_kmh"],
                "nrc_rmse_kmh": r_v1["nrc_rmse_kmh"],
                "nrc_mape_pct": r_v1["nrc_mape_pct"],
                "nrc_p95_kmh": float(np.percentile(e1_nrc, 95)),
                "raw_p95_kmh": float(np.percentile(e1_raw, 95)),
                "vlm_stats": r_v1.get("vlm_stats", {}),
            },
            "v2": {
                "n_videos": r_v2["n_videos"],
                "raw_mae_kmh": r_v2["raw_mae_kmh"],
                "raw_mape_pct": r_v2["raw_mape_pct"],
                "nrc_mae_kmh": r_v2["nrc_mae_kmh"],
                "nrc_median_ae_kmh": r_v2["nrc_median_ae_kmh"],
                "nrc_rmse_kmh": r_v2["nrc_rmse_kmh"],
                "nrc_mape_pct": r_v2["nrc_mape_pct"],
                "nrc_p95_kmh": float(np.percentile(e2_nrc, 95)),
                "raw_p95_kmh": float(np.percentile(e2_raw, 95)),
                "vlm_stats": r_v2.get("vlm_stats", {}),
                "autoscale_sources": srcs,
                "anchor_grounded_pct": float(100.0 * n_anchor_grounded / max(n_total_v2, 1)),
            },
            "wilcoxon_raw_v2_vs_v1": w_raw,
            "wilcoxon_nrc_v2_vs_v1": w_nrc,
        }
        print(
            f"  [VLM v1 -> v2 {dom.upper()}] OOF NRC MAE: "
            f"{r_v1['nrc_mae_kmh']:.2f} -> {r_v2['nrc_mae_kmh']:.2f} km/h "
            f"(p={w_nrc['p_value']:.2e}, "
            f"P95 {np.percentile(e1_nrc, 95):.2f} -> {np.percentile(e2_nrc, 95):.2f}, "
            f"anchors={100.0 * n_anchor_grounded / max(n_total_v2, 1):.1f}%)",
            flush=True,
        )
    if vlm_ablation:
        res["vlm_bootstrap_ablation"] = vlm_ablation

    # Strict session-grouped Out-of-Fold evaluation on UTFPR (calibrated-cam & zero-prior-vlm)
    if utfpr_rows:
        res["utfpr"] = {}
        for tier in ("calibrated-cam", "zero-prior-vlm"):
            u_dir = exp_dir / f"utfpr_eval_{tier}"
            u_csv = u_dir / "all_nrc_dataset.csv"
            u_sum = u_dir / "utfpr_summary.json"
            if not (u_csv.exists() and u_sum.exists()):
                continue
            u_meta = json.loads(u_sum.read_text(encoding="utf-8"))
            u_rows, _ = tr.load_utfpr_dataset(u_csv)
            by_trk: dict[str, list[dict[str, Any]]] = {}
            for r in u_rows:
                by_trk.setdefault(r["video"], []).append(r)
            raw_a, raw_p, nrc_a, nrc_p = [], [], [], []
            car_r, car_n, moto_n, moto_r = [], [], [], []
            lane_errs: dict[str, list[float]] = {"1": [], "2": [], "3": []}
            for _trk_id, tr_rows in sorted(by_trk.items()):
                sess = tr_rows[0]["group_pass"]
                f_idx = group_to_fold.get(("utfpr", sess), abs(hash(sess)) % len(fold_models))
                xa = np.array([x["x"] for x in tr_rows], dtype=np.float32)
                pdv, pw = tr.predict_torch_model(fold_models[f_idx], xa, device)
                vr_f = xa[:, 2].astype(np.float64)
                vn_f = np.maximum(vr_f + pdv.astype(np.float64), 0.0)
                wf = np.maximum(pw.astype(np.float64), 1e-3)
                gt_k = float(tr_rows[0]["v_real"]) * 3.6
                raw_k = float(np.median(vr_f)) * 3.6
                nrc_k = float(tr.weighted_median(vn_f, wf)) * 3.6
                re_k = abs(raw_k - gt_k)
                ne_k = abs(nrc_k - gt_k)
                raw_a.append(re_k)
                raw_p.append(re_k / max(gt_k, 1e-6) * 100.0)
                nrc_a.append(ne_k)
                nrc_p.append(ne_k / max(gt_k, 1e-6) * 100.0)
                vm = tr_rows[0]["vehicle_model"]
                if "moto" in vm:
                    moto_r.append(re_k)
                    moto_n.append(ne_k)
                else:
                    car_r.append(re_k)
                    car_n.append(ne_k)
                for lnum in ("1", "2", "3"):
                    if vm.endswith(f"_l{lnum}"):
                        lane_errs[lnum].append(ne_k)
            ra = np.array(raw_a, dtype=np.float64)
            rp = np.array(raw_p, dtype=np.float64)
            na = np.array(nrc_a, dtype=np.float64)
            np_ = np.array(nrc_p, dtype=np.float64)
            w_ut = safe_wilcoxon(ra, na)
            res["utfpr"][tier] = {
                "n_tracks": len(by_trk),
                "total_radar_gt": u_meta.get("total_radar_gt", 884),
                "matched_radar_gt": u_meta.get("matched_radar_gt", len(by_trk)),
                "recall_pct": u_meta.get("recall_pct", 0.0),
                "avg_solve_ms_per_track": u_meta.get("avg_track_solve_ms_per_track", 0.0),
                "peak_rss_mb": u_meta.get("peak_rss_mb", 0.0),
                "raw_mae_kmh": float(np.mean(ra)),
                "raw_median_ae_kmh": float(np.median(ra)),
                "raw_rmse_kmh": float(np.sqrt(np.mean(ra * ra))),
                "raw_mape_pct": float(np.mean(rp)),
                "raw_p95_kmh": float(np.percentile(ra, 95)),
                "nrc_mae_kmh": float(np.mean(na)),
                "nrc_median_ae_kmh": float(np.median(na)),
                "nrc_rmse_kmh": float(np.sqrt(np.mean(na * na))),
                "nrc_mape_pct": float(np.mean(np_)),
                "nrc_p95_kmh": float(np.percentile(na, 95)),
                "raw_ci95": tr.bootstrap_ci_metrics(ra, rp),
                "nrc_ci95": tr.bootstrap_ci_metrics(na, np_),
                "wilcoxon_nrc_vs_raw": w_ut,
                "cars_raw_mae_kmh": float(np.mean(car_r)) if car_r else 0.0,
                "cars_nrc_mae_kmh": float(np.mean(car_n)) if car_n else 0.0,
                "n_cars": len(car_n),
                "motorcycles_raw_mae_kmh": float(np.mean(moto_r)) if moto_r else 0.0,
                "motorcycles_nrc_mae_kmh": float(np.mean(moto_n)) if moto_n else 0.0,
                "n_motorcycles": len(moto_n),
                "lane_nrc_mae_kmh": {
                    k: float(np.mean(v)) if v else 0.0 for k, v in lane_errs.items()
                },
                "rust_zeroshot_nrc_mae_kmh": u_meta.get("overall", {}).get("nrc_mae", 0.0),
            }
            print(
                f"  UTFPR [{tier:15s}] N={len(by_trk)} | "
                f"Raw={np.mean(ra):.2f} -> OOF NRC={np.mean(na):.2f} km/h "
                f"(Med={np.median(na):.2f}, MAPE={np.mean(np_):.2f}%, "
                f"P95={np.percentile(na, 95):.2f}, p={w_ut['p_value']:.2e})",
                flush=True,
            )

    # Optional exact paired Wilcoxon signed-rank p-value on BrnoCompSpeed 5-fold OOF
    if args.brno_csv is not None and args.brno_csv.exists():
        print(f"  [Brno OOF Wilcoxon] Evaluating {args.brno_csv}...", flush=True)
        b_rows, _ = tr.load_brno_dataset(args.brno_csv)
        by_btrk: dict[str, list[dict[str, Any]]] = {}
        for r in b_rows:
            by_btrk.setdefault(r["video"], []).append(r)
        by_fold: dict[int, list[int]] = {k: [] for k in range(len(fold_models))}
        for idx_r, r in enumerate(b_rows):
            f_idx = group_to_fold.get(
                ("brno", r["group_pass"]), abs(hash(r["group_pass"])) % len(fold_models)
            )
            by_fold[f_idx].append(idx_r)
        b_x = np.array([r["x"] for r in b_rows], dtype=np.float32)
        b_dv = np.zeros(len(b_rows), dtype=np.float64)
        b_w = np.ones(len(b_rows), dtype=np.float64)
        for f_idx, idxs in by_fold.items():
            if not idxs:
                continue
            pdv, pw = tr.predict_torch_model(fold_models[f_idx], b_x[idxs], device)
            b_dv[idxs] = pdv
            b_w[idxs] = pw
        vid_to_idxs: dict[str, list[int]] = {}
        for idx_r, r in enumerate(b_rows):
            vid_to_idxs.setdefault(r["video"], []).append(idx_r)
        b_ra, b_na = [], []
        for idxs in vid_to_idxs.values():
            gt_k = float(b_rows[idxs[0]]["v_real"]) * 3.6
            vr_f = b_x[idxs, 2].astype(np.float64)
            vn_f = np.maximum(vr_f + b_dv[idxs], 0.0)
            wf = np.maximum(b_w[idxs], 1e-3)
            b_ra.append(abs(float(np.median(vr_f)) * 3.6 - gt_k))
            b_na.append(abs(float(tr.weighted_median(vn_f, wf)) * 3.6 - gt_k))
        b_wstat = safe_wilcoxon(np.array(b_ra), np.array(b_na))
        res["brno_oof_wilcoxon"] = b_wstat
        print(
            f"  Brno OOF Wilcoxon | N={len(b_ra)} | "
            f"improved={b_wstat['pct_improved']:.1f}% | p={b_wstat['p_value']:.2e}",
            flush=True,
        )

    out_path = exp_dir / "oof_four_tier_eval.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n[Saved] Strict 5-fold OOF 4-tier results -> {out_path}")


if __name__ == "__main__":
    main()
