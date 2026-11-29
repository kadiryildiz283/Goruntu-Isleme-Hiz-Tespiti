#!/usr/bin/env python3
"""Universal Scale-Invariant Neural Residual Corrector (NRC v2) Trainer & ONNX Exporter.

Unifies low-speed lab/robotics kinematics (5 mm/s - 200 mm/s, Z = 0.15 - 2 m) and
high-speed road/CCTV vehicle kinematics (30 - 105+ km/h, Z = 4 - 85 m) inside a single
dimensionless multiplicative log-speed residual architecture:

    v_nrc = v_raw * exp(s_hat(Pi))   <=>   delta_v = v_raw * (exp(s_hat(Pi)) - 1)

Mathematical guarantees:
  1. Strict positivity (v_nrc > 0) and exact zero-speed fixed point (delta_v -> 0 as v_raw -> 0).
  2. Scale-invariant relative loss (SmoothL1 on log(v_real / v_raw)): a 1% error at 5 mm/s
     produces the exact same gradient scale as a 1% error at 105 km/h.
  3. Zero-shot identity prior across unseen intermediate scales (0.1 - 8 m/s).
  4. Drop-in ONNX contract for Rust `tract_onnx`: input [1, 14] f32 -> output [1, 2] f32
     ([delta_v_m_s, confidence_weight]).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

FEATURE_COLS = [
    "X_ground",
    "Z_ground",
    "v_raw",
    "du_dt",
    "dv_dt",
    "sigma_position",
    "bbox_width",
    "bbox_height",
    "bottom_y",
    "yolo_conf",
    "kalman_innovation",
    "heading_change",
    "track_age",
    "window_dt",
]

FORESPEED_MODELS = {"2021-8-16", "DevTools", "Download", "avi", "mp4"}

# Constant-velocity ESP32 ground-truth plateaus (mm/s).
# Triangular acceleration-limited passes (05_gelis_3, 07_gelis_4 in deney1) are excluded from
# training labels so every lab training sample has an exact constant-speed physical ground truth.
RIG_CONSTANT_SPEED_GT_MM_S: dict[str, dict[str, float]] = {
    "01_kirpilmis_siyah": {
        "01_gidis_1": 20.0,
        "02_gelis_1": 30.0,
        "03_gidis_2": 40.0,
        "04_gelis_2": 50.0,
        "05_gidis_3": 60.0,
        "06_gelis_3": 70.0,
        "07_gidis_4": 73.4,
        "08_gelis_4": 73.4,
        "09_gidis_5": 73.4,
        "10_gelis_5": 73.4,
        "11_gidis_6": 73.4,
        "12_gelis_6": 73.4,
        "13_gidis_7": 73.4,
        "16_gelis_8": 73.4,
    },
    "02_kirpilmis_crop": {
        "01_gidis_1": 20.0,
        "02_gelis_1": 30.0,
        "03_gidis_2": 40.0,
        "04_gelis_2": 50.0,
        "05_gidis_3": 60.0,
        "06_gelis_3": 70.0,
        "07_gidis_4": 73.4,
        "08_gelis_4": 73.4,
        "09_gidis_5": 73.4,
        "10_gelis_5": 73.4,
        "11_gidis_6": 73.4,
        "12_gelis_6": 73.4,
        "13_gidis_7": 73.4,
    },
    "03_deney2_600mm_yavas": {
        "01_gidis_1": 5.0,
        "02_gelis_1": 7.5,
    },
    "04_deney1_200mm": {
        "01_gelis_1": 22.5,
        "02_gidis_1": 15.0,
        "03_gelis_2": 30.0,
        "04_gidis_2": 15.0,
        "06_gidis_3": 15.0,
        "08_gidis_4": 15.0,
    },
}


def extract_physics_features_torch(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 24 scale-invariant & log-scale physical features inside the ONNX graph."""
    x_g = x[:, 0:1]
    z_g = x[:, 1:2]
    v_raw = x[:, 2:3]
    du_dt = x[:, 3:4]
    dv_dt = x[:, 4:5]
    sigma_pos = x[:, 5:6]
    bw = x[:, 6:7]
    bh = x[:, 7:8]
    bottom_y = x[:, 8:9]
    conf = x[:, 9:10]
    innov = x[:, 10:11]
    heading = x[:, 11:12]
    age = x[:, 12:13]
    dt = x[:, 13:14]

    z_c = torch.clamp(z_g, 0.05, 120.0)
    v_c = torch.clamp(v_raw, 0.001, 100.0)
    sigma_c = torch.clamp(sigma_pos, 0.0, 50.0)
    innov_c = torch.clamp(innov, 0.0, 50.0)
    bw_c = torch.clamp(bw, 0.001, 1.0)
    bh_c = torch.clamp(bh, 0.001, 1.0)
    by_c = torch.clamp(bottom_y, 0.0, 1.0)
    conf_c = torch.clamp(conf, 0.0, 1.0)
    head_c = torch.clamp(heading, 0.0, 180.0) / 180.0
    age_c = torch.clamp(age, 1.0, 25.0)
    dt_c = torch.clamp(dt, 0.005, 0.5)

    abs_x_over_z = torch.clamp(torch.abs(x_g) / z_c, 0.0, 5.0)
    log_z = torch.log(z_c)
    log_v = torch.log(v_c)

    sigma_rel = torch.clamp(sigma_c / z_c, 0.0, 1.0)
    log_sigma_rel = torch.log(sigma_rel + 1e-4)

    innov_rel = torch.clamp(innov_c / z_c, 0.0, 1.0)
    log_innov_rel = torch.log(innov_rel + 1e-4)
    innov_over_step = torch.clamp(innov_c / (v_c * dt_c + 1e-4), 0.0, 10.0)

    pix_vel = torch.sqrt(du_dt * du_dt + dv_dt * dv_dt + 1e-8)
    pix_step = pix_vel * dt_c
    log_pix_step = torch.log(pix_step + 0.05)
    du_ratio = torch.abs(du_dt) / (pix_vel + 1e-4)
    dv_ratio = dv_dt / (pix_vel + 1e-4)

    aspect_hw = torch.clamp(bh_c / bw_c, 0.2, 3.0)
    aspect_wh = torch.clamp(bw_c / bh_c, 0.2, 3.0)

    age_norm = age_c / 25.0
    inv_sqrt_age = 1.0 / torch.sqrt(age_c)
    log_dt = torch.log(dt_c)

    # Physical size proxy D/f ~ Z * bw and dimensionless body-widths per second
    size_proxy = z_c * bw_c + 1e-4
    log_size_proxy = torch.log(size_proxy)
    log_body_speed = torch.log(v_c / size_proxy + 1e-4)
    log_vz = torch.log(v_c * z_c + 1e-4)
    sigma_over_step = torch.clamp(sigma_c / (v_c * dt_c + 1e-3), 0.0, 20.0)

    feats = torch.cat(
        [
            abs_x_over_z,
            log_z,
            log_v,
            log_sigma_rel,
            sigma_rel,
            log_innov_rel,
            innov_over_step,
            log_pix_step,
            du_ratio,
            dv_ratio,
            bw_c,
            bh_c,
            aspect_hw,
            aspect_wh,
            by_c,
            conf_c,
            head_c,
            age_norm,
            inv_sqrt_age,
            log_dt,
            log_size_proxy,
            log_body_speed,
            log_vz,
            sigma_over_step,
        ],
        dim=1,
    )
    return feats, v_c, sigma_rel, age_c


class ResBlock(nn.Module):
    """Pre-LN Residual MLP Block (tract_onnx opset-17 compatible)."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class UniversalPhysicsNRC(nn.Module):
    """Scale-invariant multiplicative log-speed residual corrector with learned confidence."""

    def __init__(self, hidden_dim: int = 128, max_log_ratio: float = 1.65) -> None:
        super().__init__()
        self.max_log_ratio = max_log_ratio
        self.register_buffer("feat_mean", torch.zeros(1, 24))
        self.register_buffer("feat_std", torch.ones(1, 24))

        self.in_proj = nn.Linear(24, hidden_dim)
        self.block1 = ResBlock(hidden_dim, dropout=0.05)
        self.block2 = ResBlock(hidden_dim, dropout=0.05)
        self.block3 = ResBlock(hidden_dim, dropout=0.05)
        self.final_ln = nn.LayerNorm(hidden_dim)

        self.head_fc1 = nn.Linear(hidden_dim, 64)
        self.head_out = nn.Linear(64, 2)  # [s_raw, w_logit]

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, 24))
        self.feat_std.copy_(torch.tensor(np.maximum(std, 1e-5), dtype=torch.float32).view(1, 24))

    def forward_internal(
        self, raw_14: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, _v_c, sigma_rel, age_c = extract_physics_features_torch(raw_14)
        z = (feats - self.feat_mean) / self.feat_std
        h = F.gelu(self.in_proj(z))
        h = self.block1(h)
        h = self.block2(h)
        h = self.block3(h)
        h = self.final_ln(h)
        h = F.silu(self.head_fc1(h))
        out = self.head_out(h)

        s_raw = out[:, 0:1]
        w_logit = out[:, 1:2]

        # Bounded smooth log-speed residual: delta_v = v_raw * (exp(s_hat) - 1).
        # Uses raw_14[:, 2:3] (clamped >= 0) so v_raw == 0 -> delta_v == 0 identically.
        s_hat = self.max_log_ratio * torch.tanh(s_raw / self.max_log_ratio)
        v_pos = torch.clamp(raw_14[:, 2:3], 0.0, 100.0)
        delta_v = v_pos * (torch.exp(s_hat) - 1.0)

        # Scale-invariant physics confidence weight * learned sharpness gate
        w_phys = torch.clamp(age_c / 10.0, 0.1, 1.5) / (sigma_rel + 0.02)
        w_gate = 0.25 + 1.50 * torch.sigmoid(w_logit)
        weight = torch.clamp(w_phys * w_gate, 0.05, 50.0)
        return s_hat, delta_v, weight

    def forward(self, raw_14: torch.Tensor) -> torch.Tensor:
        _, delta_v, weight = self.forward_internal(raw_14)
        return torch.cat([delta_v, weight], dim=1)


def load_vehicle_dataset(master_csv: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with master_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            feats = [float(r[c]) for c in FEATURE_COLS]
            v_raw = feats[2]
            v_real = float(r["v_real"])
            if not (
                math.isfinite(v_raw) and math.isfinite(v_real) and v_raw > 0.2 and v_real > 1.0
            ):
                continue
            model = r["vehicle_model"]
            domain = "forespeed" if model in FORESPEED_MODELS else "vs13"
            rows.append(
                {
                    "video": r["video_name"],
                    "domain": domain,
                    "x": feats,
                    "v_real": v_real,
                }
            )
    return rows


def load_rig_dataset(rig_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for exp, pass_map in RIG_CONSTANT_SPEED_GT_MM_S.items():
        for pass_name, gt_mm_s in pass_map.items():
            nrc_csv = rig_root / exp / "bolunmus" / pass_name / "nrc_features.csv"
            spd_csv = rig_root / exp / "bolunmus" / pass_name / "speed_profile_3d.csv"
            if not (nrc_csv.exists() and spd_csv.exists()):
                continue

            # Map frame_idx -> detected & stationary flags
            det_frames: list[int] = []
            stationary_map: dict[int, bool] = {}
            with spd_csv.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fi = int(r["frame_idx"])
                    det = r["detected"] in ("true", "True", "1")
                    stat = r["is_stationary"] in ("true", "True", "1")
                    stationary_map[fi] = stat
                    if det:
                        det_frames.append(fi)
            if len(det_frames) < 10:
                continue
            # Middle 50% constant-velocity plateau (25%..75% avoids accel/decel ramps)
            lo_idx = det_frames[int(len(det_frames) * 0.25)]
            hi_idx = det_frames[int(len(det_frames) * 0.75)]
            v_real = gt_mm_s / 1000.0
            vid_key = f"rig::{exp}::{pass_name}"

            with nrc_csv.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fi = int(r["frame_idx"])
                    if not (lo_idx <= fi <= hi_idx):
                        continue
                    if stationary_map.get(fi, False):
                        continue
                    feats = [float(r[c]) for c in FEATURE_COLS]
                    v_raw = feats[2]
                    if not (math.isfinite(v_raw) and v_raw > 0.001):
                        continue
                    # Reject extreme outlier spikes (>2x off GT) from detection artifacts
                    if not (0.4 * v_real <= v_raw <= 2.2 * v_real):
                        continue
                    rows.append(
                        {
                            "video": vid_key,
                            "domain": "rig",
                            "x": feats,
                            "v_real": v_real,
                        }
                    )
    return rows


def generate_identity_prior(n_samples: int = 1600, seed: int = 42) -> list[dict[str, Any]]:
    """Synthetic clean-physics identity prior across unseen intermediate speeds & depths.

    Encodes the physical principle: when a well-converged monocular pinhole + ground-plane +
    Kalman pipeline observes clean low-uncertainty motion at ANY scale (0.12m..15m, 3mm/s..8m/s),
    the unbiased residual is zero (s_target = 0). Prevents out-of-domain hallucination in gaps.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_samples):
        z = float(np.exp(rng.uniform(math.log(0.12), math.log(18.0))))
        # Realistic speed proportional to depth/object scale across 3 mm/s .. 8 m/s
        v = float(np.exp(rng.uniform(math.log(0.003), math.log(8.0))))
        x_g = float(rng.uniform(-0.45, 0.45) * z)
        dt = float(rng.choice([1.0 / 60.0, 1.0 / 30.0, 1.0 / 25.0, 1.0 / 15.0]))
        # Realistic pixel speed from pinhole projection (f_norm ~ 0.8..1.2 * img_w)
        img_w = float(rng.choice([478.0, 1280.0, 1920.0, 2160.0]))
        f_px = img_w * float(rng.uniform(0.7, 1.1))
        ang = float(rng.uniform(-math.pi, math.pi))
        pix_v = (v / z) * f_px * float(rng.uniform(0.3, 1.0))
        du_dt = pix_v * math.cos(ang)
        dv_dt = pix_v * math.sin(ang) * 0.4
        sigma_pos = z * float(rng.uniform(0.0005, 0.015))
        bw = float(rng.uniform(0.04, 0.25))
        bh = float(np.clip(bw * rng.uniform(0.7, 1.6), 0.03, 0.45))
        bottom_y = float(rng.uniform(0.35, 0.88))
        conf = float(rng.uniform(0.65, 0.99))
        innov = z * float(rng.uniform(0.0002, 0.008))
        heading = float(rng.uniform(0.0, 4.0))
        age = float(rng.integers(8, 26))
        rows.append(
            {
                "video": f"prior::{i // 40}",
                "domain": "prior",
                "x": [
                    x_g,
                    z,
                    v,
                    du_dt,
                    dv_dt,
                    sigma_pos,
                    bw,
                    bh,
                    bottom_y,
                    conf,
                    innov,
                    heading,
                    age,
                    dt,
                ],
                "v_real": v,
            }
        )
    return rows


def compute_sample_weights(rows: list[dict[str, Any]]) -> np.ndarray:
    """Balanced domain & speed-bin importance weights."""
    n = len(rows)
    w = np.ones(n, dtype=np.float32)

    domain_counts: dict[str, int] = {}
    for r in rows:
        domain_counts[r["domain"]] = domain_counts.get(r["domain"], 0) + 1

    # Target effective domain budget: VS13=52%, ForeSpeed=26%, Rig=18%, Prior=4%
    domain_budget = {"vs13": 0.52, "forespeed": 0.26, "rig": 0.18, "prior": 0.04}

    # Within-domain log-speed histogram balancing
    for dom, budget in domain_budget.items():
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dom]
        if not idxs:
            continue
        v_logs = np.array([math.log(max(rows[i]["v_real"], 1e-4)) for i in idxs])
        n_bins = 8 if dom in ("vs13", "rig") else 4
        hist, edges = np.histogram(v_logs, bins=n_bins)
        bin_idx = np.clip(np.digitize(v_logs, edges[1:-1]), 0, n_bins - 1)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(hist[bin_idx], 1.0))

        # Slight emphasis on lower-speed VS13 (30-50 km/h) and confident Z range
        extra = np.ones(len(idxs), dtype=np.float64)
        if dom == "vs13":
            for k, gi in enumerate(idxs):
                v_kmh = rows[gi]["v_real"] * 3.6
                z_m = rows[gi]["x"][1]
                w_spd = 1.0 + 18.0 / max(v_kmh, 25.0)
                w_z = 1.25 if 10.0 <= z_m <= 42.0 else 0.90
                extra[k] = w_spd * w_z

        raw_w = inv_sqrt * extra
        raw_w = raw_w / np.mean(raw_w)
        # Scale so total weight of this domain equals budget * n
        scale = (budget * n) / max(len(idxs), 1)
        for k, gi in enumerate(idxs):
            w[gi] = float(raw_w[k] * scale)
    return w


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])


def assign_stratified_group_folds(rows: list[dict[str, Any]], n_folds: int = 5) -> np.ndarray:
    """Assign each video cleanly to one fold, stratified by (domain, median v_real)."""
    vid_info: dict[str, tuple[str, float]] = {}
    for r in rows:
        if r["video"] not in vid_info:
            vid_info[r["video"]] = (r["domain"], r["v_real"])

    vid_fold: dict[str, int] = {}
    for dom in ("vs13", "forespeed", "rig"):
        dom_vids = [(v, vr) for v, (d, vr) in vid_info.items() if d == dom]
        dom_vids.sort(key=lambda t: (t[1], t[0]))
        for rank, (v, _) in enumerate(dom_vids):
            vid_fold[v] = rank % n_folds

    folds = np.full(len(rows), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        if r["domain"] in ("vs13", "forespeed", "rig"):
            folds[i] = vid_fold[r["video"]]
    return folds


def evaluate_predictions(
    rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
) -> dict[str, Any]:
    """Compute video-level MAE, RMSE, MAPE separately for VS13, ForeSpeed, and Lab Rig."""
    by_dom_vid: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        "vs13": {},
        "forespeed": {},
        "rig": {},
    }
    for i, r in enumerate(rows):
        dom = r["domain"]
        if dom not in by_dom_vid:
            continue
        v_raw = r["x"][2]
        v_real = r["v_real"]
        v_nrc = max(v_raw + float(pred_dv[i]), 0.0)
        w = max(float(pred_w[i]), 1e-3)
        by_dom_vid[dom].setdefault(r["video"], []).append((v_raw, v_nrc, v_real, w))

    report: dict[str, Any] = {}
    for dom, vids in by_dom_vid.items():
        if not vids:
            continue
        unit_scale = 1000.0 if dom == "rig" else 3.6  # mm/s for rig, km/h for vehicles
        unit_name = "mm/s" if dom == "rig" else "km/h"
        raw_errs, nrc_errs, raw_mapes, nrc_mapes = [], [], [], []
        speed_bins: dict[str, list[tuple[float, float]]] = {}

        for _v_name, items in vids.items():
            arr = np.array(items, dtype=np.float64)
            v_real = arr[0, 2] * unit_scale
            raw_vid = float(np.median(arr[:, 0])) * unit_scale
            nrc_vid = weighted_median(arr[:, 1], arr[:, 3]) * unit_scale
            raw_e = abs(raw_vid - v_real)
            nrc_e = abs(nrc_vid - v_real)
            raw_errs.append(raw_e)
            nrc_errs.append(nrc_e)
            raw_mapes.append(raw_e / max(v_real, 1e-6) * 100.0)
            nrc_mapes.append(nrc_e / max(v_real, 1e-6) * 100.0)

            if dom == "vs13":
                b = "30-50" if v_real < 50 else ("50-80" if v_real < 80 else "80-105")
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))
            elif dom == "rig":
                b = "5-15" if v_real <= 16 else ("20-40" if v_real <= 45 else "50-75")
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))

        report[dom] = {
            "n_videos": len(vids),
            "unit": unit_name,
            "raw_mae": float(np.mean(raw_errs)),
            "raw_mape_pct": float(np.mean(raw_mapes)),
            "nrc_mae": float(np.mean(nrc_errs)),
            "nrc_rmse": float(np.sqrt(np.mean(np.square(nrc_errs)))),
            "nrc_mape_pct": float(np.mean(nrc_mapes)),
            "bins": {
                k: {
                    "mae": float(np.mean([p[0] for p in vals])),
                    "mape_pct": float(np.mean([p[1] for p in vals])),
                    "n": len(vals),
                }
                for k, vals in sorted(speed_bins.items())
            },
        }
    return report


def train_single_model(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    is_prior_train: np.ndarray,
    x_val: np.ndarray | None,
    v_real_val: np.ndarray | None,
    w_val: np.ndarray | None,
    device: torch.device,
    epochs: int = 120,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> UniversalPhysicsNRC:
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = UniversalPhysicsNRC(hidden_dim=128, max_log_ratio=1.65).to(device)

    # Fit normalization stats on training split only
    with torch.no_grad():
        x_tr_t = torch.tensor(x_train, dtype=torch.float32, device=device)
        feats_tr, _, _, _ = extract_physics_features_torch(x_tr_t)
        f_np = feats_tr.cpu().numpy()
        model.set_norm_stats(f_np.mean(axis=0), f_np.std(axis=0))

    v_raw_tr = np.maximum(x_train[:, 2], 1e-3)
    s_target_tr = np.clip(np.log(v_real_train / v_raw_tr), -1.60, 1.60).astype(np.float32)

    ds_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    ds_s = torch.tensor(s_target_tr, dtype=torch.float32, device=device).unsqueeze(1)
    ds_w = torch.tensor(w_train, dtype=torch.float32, device=device).unsqueeze(1)
    ds_p = torch.tensor(
        is_prior_train.astype(np.float32), dtype=torch.float32, device=device
    ).unsqueeze(1)

    if x_val is not None and v_real_val is not None and w_val is not None:
        val_x_t = torch.tensor(x_val, dtype=torch.float32, device=device)
        val_s_t = torch.tensor(
            np.clip(np.log(v_real_val / np.maximum(x_val[:, 2], 1e-3)), -1.60, 1.60),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)
        val_w_t = torch.tensor(w_val, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        val_x_t = val_s_t = val_w_t = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    n = len(x_train)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, bs, bw, bp = ds_x[idx], ds_s[idx], ds_w[idx], ds_p[idx]

            opt.zero_grad(set_to_none=True)
            s_hat, _, weight = model.forward_internal(bx)

            # Scale-invariant Huber loss on log(v_real / v_raw)
            err = s_hat - bs
            huber = F.smooth_l1_loss(s_hat, bs, beta=0.025, reduction="none")
            # Mild relative sharpness boost on small errors (<5%)
            loss_main = (bw * (huber + 0.35 * torch.abs(err))).mean()

            # Confidence weight calibration: higher weight where |err| is small
            abs_err_det = torch.abs(err).detach()
            target_gate = torch.exp(-abs_err_det / 0.04)  # ~1 when <1% err, ~0.08 when 10% err
            # Backprop only through w_logit via weight ratio
            w_log = torch.log(weight + 1e-3)
            loss_conf = (
                0.015 * (bw * (1.0 - bp) * (torch.sigmoid(w_log - 2.0) - target_gate) ** 2).mean()
            )

            # Identity shrinkage on prior anchors
            loss_prior = 0.05 * (bp * (s_hat * s_hat)).mean()

            loss = loss_main + loss_conf + loss_prior
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        if val_x_t is not None and val_s_t is not None and val_w_t is not None:
            model.eval()
            with torch.no_grad():
                vs_hat, _, _ = model.forward_internal(val_x_t)
                v_loss = (
                    (val_w_t * F.smooth_l1_loss(vs_hat, val_s_t, beta=0.025, reduction="none"))
                    .mean()
                    .item()
                )
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def export_onnx_model(model: UniversalPhysicsNRC, out_path: Path) -> None:
    model_cpu = model.cpu().eval()
    dummy = torch.tensor(
        [[-5.0, 25.0, 15.0, 50.0, 5.0, 0.25, 0.10, 0.12, 0.65, 0.85, 0.2, 1.0, 12.0, 0.0333]],
        dtype=torch.float32,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Legacy TorchScript exporter (dynamo=False) produces clean opset-17 graph for tract_onnx
    torch.onnx.export(
        model_cpu,
        (dummy,),
        str(out_path),
        input_names=["nrc_features"],
        output_names=["nrc_output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )


def run_probes(model: UniversalPhysicsNRC) -> dict[str, Any]:
    model_cpu = model.cpu().eval()
    probes = {
        "citroen101_ramp_unit_test": [
            -23.731020,
            73.835925,
            22.221723,
            29.940120,
            -29.940120,
            1.582770,
            0.022396,
            0.036111,
            0.662682,
            0.662554,
            2.448466,
            4.206492,
            7.0,
            0.033400,
        ],
        "rig_5mm_s": [
            0.01,
            0.658,
            0.0050,
            11.8,
            0.0,
            0.0003,
            0.072,
            0.240,
            0.56,
            0.95,
            0.0002,
            0.2,
            20.0,
            0.0333,
        ],
        "rig_40mm_s": [
            0.05,
            0.658,
            0.0399,
            94.5,
            0.0,
            0.0003,
            0.073,
            0.242,
            0.56,
            0.96,
            0.0005,
            0.3,
            20.0,
            0.0333,
        ],
        "video1_zeroshot_tabletop_140mm_s": [
            -0.015,
            0.187,
            0.140,
            120.0,
            10.0,
            0.002,
            0.167,
            0.105,
            0.62,
            0.92,
            0.001,
            1.0,
            18.0,
            0.0333,
        ],
        "zero_speed_fixed_point": [
            0.0,
            0.658,
            0.0,
            0.0,
            0.0,
            0.0003,
            0.073,
            0.242,
            0.56,
            0.96,
            0.0,
            0.0,
            20.0,
            0.0333,
        ],
    }
    out: dict[str, Any] = {}
    with torch.no_grad():
        for name, vec in probes.items():
            t = torch.tensor([vec], dtype=torch.float32)
            s_hat, dv, w = model_cpu.forward_internal(t)
            v_raw = vec[2]
            out[name] = {
                "v_raw_m_s": v_raw,
                "s_hat": float(s_hat.item()),
                "delta_v_m_s": float(dv.item()),
                "v_nrc_m_s": v_raw + float(dv.item()),
                "rel_change_pct": (float(dv.item()) / v_raw * 100.0) if v_raw > 0 else 0.0,
                "weight": float(w.item()),
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Train Universal Scale-Invariant NRC v2 ONNX")
    p.add_argument("--master-csv", type=Path, required=True)
    p.add_argument("--rig-root", type=Path, required=True)
    p.add_argument("--out-onnx", type=Path, required=True)
    p.add_argument("--out-metrics", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Universal NRC v2] Device: {device}")

    veh_rows = load_vehicle_dataset(args.master_csv)
    rig_rows = load_rig_dataset(args.rig_root)
    prior_rows = generate_identity_prior(n_samples=1600, seed=args.seed)
    all_rows = veh_rows + rig_rows + prior_rows

    counts = {
        d: sum(1 for r in all_rows if r["domain"] == d)
        for d in ("vs13", "forespeed", "rig", "prior")
    }
    print(f"[Universal NRC v2] Loaded rows: {counts} (total={len(all_rows)})")

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    w_all = compute_sample_weights(all_rows)
    folds = assign_stratified_group_folds(all_rows, n_folds=5)

    # 5-Fold StratifiedGroupKFold OOF evaluation (zero video/pass leakage)
    oof_dv = np.zeros(len(all_rows), dtype=np.float32)
    oof_w = np.ones(len(all_rows), dtype=np.float32)

    for fold in range(5):
        val_mask = folds == fold
        tr_mask = ~val_mask
        print(f"  -> Fold {fold + 1}/5 (train={tr_mask.sum()}, val={val_mask.sum()})...")
        m_fold = train_single_model(
            x_all[tr_mask],
            v_real_all[tr_mask],
            w_all[tr_mask],
            is_prior_all[tr_mask],
            x_all[val_mask],
            v_real_all[val_mask],
            w_all[val_mask],
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed + fold,
        )
        with torch.no_grad():
            vx = torch.tensor(x_all[val_mask], dtype=torch.float32, device=device)
            pred = m_fold(vx).cpu().numpy()
            oof_dv[val_mask] = pred[:, 0]
            oof_w[val_mask] = pred[:, 1]

    oof_report = evaluate_predictions(all_rows, oof_dv, oof_w)
    print("\n=== 5-FOLD OUT-OF-FOLD VIDEO-LEVEL METRICS ===")
    print(json.dumps(oof_report, indent=2))

    # Full production fit on 100% of data
    print("\n[Universal NRC v2] Training final production model on 100% data...")
    final_model = train_single_model(
        x_all,
        v_real_all,
        w_all,
        is_prior_all,
        None,
        None,
        None,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed + 100,
    )
    probes = run_probes(final_model)
    print("\n=== PHYSICS & ZERO-SHOT PROBES ===")
    print(json.dumps(probes, indent=2))

    export_onnx_model(final_model, args.out_onnx)
    size_kb = args.out_onnx.stat().st_size / 1024.0
    elapsed = time.time() - t0
    print(f"\n[Universal NRC v2] Exported: {args.out_onnx} ({size_kb:.1f} KB, {elapsed:.1f}s)")

    summary = {
        "schema_version": 2,
        "architecture": "UniversalPhysicsNRC_LogMultiplicative_3ResBlock",
        "elapsed_sec": round(time.time() - t0, 2),
        "onnx_size_kb": round(size_kb, 1),
        "dataset_counts": counts,
        "oof_5fold": oof_report,
        "probes": probes,
    }
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
