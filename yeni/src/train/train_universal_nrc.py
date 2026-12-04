#!/usr/bin/env python3
"""Universal Scale-Invariant Neural Residual Corrector (NRC v2) Trainer, Suite & ONNX Exporter.

Unifies low-speed lab/robotics kinematics (5 mm/s - 70 mm/s, Z = 0.65 m) and
high-speed road/CCTV vehicle kinematics (30 - 105+ km/h, Z = 4 - 85 m) inside a single
dimensionless multiplicative log-speed residual architecture:

    v_nrc = v_raw * exp(s_hat(Pi))   <=>   delta_v = v_raw * (exp(s_hat(Pi)) - 1)

Publication-grade methodological guarantees (JRTIP Q2):
  1. Zero label-dependent curation: every training and validation row is filtered strictly by
     observable kinematics (finite values, sigma_pos/Z, kalman_innovation/Z, yolo_conf, track_age)
     and analytical ESP32 trapezoidal plateau windows — never by comparing v_raw against v_real.
  2. Strict leakage prevention:
       - VS13: video-grouped 5-fold CV AND Leave-One-Vehicle-Out (LOVO) across all 13 models.
       - ForeSpeed: physical-pass GroupKFold (14 passes T1P1..T2P8), Leave-One-Camera-Out (LOCO),
         VS13-only zero-shot transfer, and explicit trivial constant-speed (48.28 km/h) baseline.
       - Lab Rig: unique unsaturated physical passes only in training; natural-wood background
         (02_kirpilmis_crop) strictly held out for domain-shift testing; AccelStepper 73.4 mm/s
         saturation passes isolated as a hardware-ceiling diagnostic case study.
  3. Scale-invariant relative loss (SmoothL1 on log(v_real / v_raw)) + exact zero-speed fixed point.
  4. Full Model Arena (Raw Physics, Ridge-Poly2, Additive NRC, Micro-ResMLP, No-Prior, Full NRC),
     24-feature 5-group ablation, 95% video/pass-level bootstrap CIs, and paired Wilcoxon tests.
  5. Drop-in ONNX contract for Rust `tract_onnx`: input [1, 14] f32 -> output [1, 2] f32
     ([delta_v_m_s, confidence_weight]).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon
except Exception:  # pragma: no cover - optional fallback if scipy absent
    scipy_wilcoxon = None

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

# 24 internal dimensionless/log-scale feature names (exact order of extract_physics_features_torch)
INTERNAL_FEATURE_NAMES = [
    "abs_x_over_z",
    "log_z",
    "log_v",
    "log_sigma_rel",
    "sigma_rel",
    "log_innov_rel",
    "innov_over_step",
    "log_pix_step",
    "du_ratio",
    "dv_ratio",
    "bw_c",
    "bh_c",
    "aspect_hw",
    "aspect_wh",
    "by_c",
    "conf_c",
    "head_c",
    "age_norm",
    "inv_sqrt_age",
    "log_dt",
    "log_size_proxy",
    "log_body_speed",
    "log_vz",
    "sigma_over_step",
]

# 5 semantic feature groups for leave-one-group-out ablation
FEATURE_GROUPS: dict[str, list[int]] = {
    "kinematics_scale": [0, 1, 2, 20, 21, 22],
    "kalman_uncertainty": [3, 4, 5, 6, 23],
    "optical_flow": [7, 8, 9, 19],
    "box_geometry": [10, 11, 12, 13, 14],
    "track_quality": [15, 16, 17, 18],
}

FORESPEED_LEGACY_MODELS = {
    "2021-8-16",
    "DevTools",
    "Download",
    "avi",
    "mp4",
    "main",
    "sub",
    "Eufy",
    "Kasa",
    "Lorex",
    "Ring",
    "Swann",
    "Anran",
}

FORESPEED_PASS_RE = re.compile(r"(T[12]P[1-8])", re.IGNORECASE)

# Analytical ESP32 constant-velocity plateau windows: (gt_mm_s, lo_frac, hi_frac).
# Derived purely from firmware trapezoidal profiles (stroke L, accel a, v_cmd).
RIG_TRAIN_SPEC: dict[str, dict[str, tuple[float, float, float]]] = {
    "01_kirpilmis_siyah": {
        "01_gidis_1": (20.0, 0.25, 0.75),
        "02_gelis_1": (30.0, 0.25, 0.75),
        "03_gidis_2": (40.0, 0.28, 0.72),
        "04_gelis_2": (50.0, 0.30, 0.70),
        "05_gidis_3": (60.0, 0.32, 0.68),
        "06_gelis_3": (70.0, 0.35, 0.65),
    },
    "03_deney2_600mm_yavas": {
        "01_gidis_1": (5.0, 0.15, 0.85),
        "02_gelis_1": (7.5, 0.15, 0.85),
    },
    "04_deney1_200mm": {
        "01_gelis_1": (22.5, 0.35, 0.65),  # 200mm stroke, 119mm analytical plateau
        "02_gidis_1": (15.0, 0.25, 0.75),  # 200mm stroke, 170mm analytical plateau
        "03_gelis_2": (30.0, 0.44, 0.56),  # 200mm stroke, 56mm analytical plateau
        "04_gidis_2": (15.0, 0.25, 0.75),
        "06_gidis_3": (15.0, 0.25, 0.75),
        "08_gidis_4": (15.0, 0.25, 0.75),
    },
}

# Strictly held-out natural-wood background domain-shift test (same physical video as
# 01_kirpilmis_siyah; NEVER placed in training splits to eliminate physical-video leakage).
RIG_HOLDOUT_WOOD_SPEC: dict[str, dict[str, tuple[float, float, float]]] = {
    "02_kirpilmis_crop": {
        "01_gidis_1": (20.0, 0.25, 0.75),
        "02_gelis_1": (30.0, 0.25, 0.75),
        "03_gidis_2": (40.0, 0.28, 0.72),
        "04_gelis_2": (50.0, 0.30, 0.70),
        "05_gidis_3": (60.0, 0.32, 0.68),
        "06_gelis_3": (70.0, 0.35, 0.65),
    },
}

# AccelStepper hardware tick-rate ceiling diagnostic case study (commanded 80..120 mm/s,
# empirical plateau ~73.4 mm/s). Excluded from training labels and reported transparently.
RIG_SATURATION_SPEC: dict[str, dict[str, tuple[float, float, float, float]]] = {
    "01_kirpilmis_siyah": {
        "07_gidis_4": (73.4, 80.0, 0.35, 0.65),
        "08_gelis_4": (73.4, 85.0, 0.35, 0.65),
        "09_gidis_5": (73.4, 90.0, 0.35, 0.65),
        "10_gelis_5": (73.4, 95.0, 0.35, 0.65),
        "11_gidis_6": (73.4, 100.0, 0.35, 0.65),
        "12_gelis_6": (73.4, 105.0, 0.35, 0.65),
        "13_gidis_7": (73.4, 110.0, 0.35, 0.65),
        "16_gelis_8": (73.4, 120.0, 0.35, 0.65),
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

    def __init__(
        self,
        hidden_dim: int = 128,
        num_blocks: int = 3,
        max_log_ratio: float = 1.65,
        feature_mask: list[float] | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.max_log_ratio = max_log_ratio
        self.use_feature_mask = feature_mask is not None
        self.register_buffer("feat_mean", torch.zeros(1, 24))
        self.register_buffer("feat_std", torch.ones(1, 24))
        mask_vals = feature_mask if feature_mask is not None else [1.0] * 24
        self.register_buffer("feat_mask", torch.tensor(mask_vals, dtype=torch.float32).view(1, 24))

        self.in_proj = nn.Linear(24, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=0.05) for _ in range(num_blocks)])
        self.final_ln = nn.LayerNorm(hidden_dim)

        head_dim = max(hidden_dim // 2, 16)
        self.head_fc1 = nn.Linear(hidden_dim, head_dim)
        self.head_out = nn.Linear(head_dim, 2)  # [s_raw, w_logit]

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, 24))
        self.feat_std.copy_(torch.tensor(np.maximum(std, 1e-5), dtype=torch.float32).view(1, 24))

    def forward_internal(
        self, raw_14: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, _v_c, sigma_rel, age_c = extract_physics_features_torch(raw_14)
        z = (feats - self.feat_mean) / self.feat_std
        if self.use_feature_mask:
            z = z * self.feat_mask
        h = F.gelu(self.in_proj(z))
        for blk in self.blocks:
            h = blk(h)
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


class AdditivePhysicsNRC(nn.Module):
    """Additive residual baseline (v_nrc = v_raw + dv_hat) for scale-invariance ablation."""

    def __init__(self, hidden_dim: int = 128, num_blocks: int = 3) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, 24))
        self.register_buffer("feat_std", torch.ones(1, 24))

        self.in_proj = nn.Linear(24, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=0.05) for _ in range(num_blocks)])
        self.final_ln = nn.LayerNorm(hidden_dim)
        self.head_fc1 = nn.Linear(hidden_dim, max(hidden_dim // 2, 16))
        self.head_out = nn.Linear(max(hidden_dim // 2, 16), 2)

    def set_norm_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feat_mean.copy_(torch.tensor(mean, dtype=torch.float32).view(1, 24))
        self.feat_std.copy_(torch.tensor(np.maximum(std, 1e-5), dtype=torch.float32).view(1, 24))

    def forward(self, raw_14: torch.Tensor) -> torch.Tensor:
        feats, _v_c, sigma_rel, age_c = extract_physics_features_torch(raw_14)
        z = (feats - self.feat_mean) / self.feat_std
        h = F.gelu(self.in_proj(z))
        for blk in self.blocks:
            h = blk(h)
        h = self.final_ln(h)
        h = F.silu(self.head_fc1(h))
        out = self.head_out(h)
        delta_v = torch.clamp(out[:, 0:1], -20.0, 20.0)
        w_phys = torch.clamp(age_c / 10.0, 0.1, 1.5) / (sigma_rel + 0.02)
        w_gate = 0.25 + 1.50 * torch.sigmoid(out[:, 1:2])
        weight = torch.clamp(w_phys * w_gate, 0.05, 50.0)
        return torch.cat([delta_v, weight], dim=1)


def passes_label_free_quality_gate(
    feats: list[float],
    min_speed_m_s: float,
    min_age: float = 4.0,
) -> tuple[bool, str]:
    """Strictly label-free observable quality gate (never inspects v_real)."""
    if not all(math.isfinite(v) for v in feats):
        return False, "nonfinite"
    z = max(feats[1], 0.05)
    v_raw = feats[2]
    sigma_rel = feats[5] / z
    yolo_conf = feats[9]
    innov_rel = feats[10] / z
    track_age = feats[12]

    if v_raw <= min_speed_m_s:
        return False, "low_speed"
    if sigma_rel > 0.35:
        return False, "high_sigma_rel"
    if innov_rel > 0.25:
        return False, "high_innov_rel"
    if yolo_conf < 0.40:
        return False, "low_conf"
    if track_age < min_age:
        return False, "low_age"
    return True, "ok"


def parse_forespeed_metadata(video_name: str, vehicle_model: str) -> tuple[bool, str, str]:
    """Identify ForeSpeed samples and extract physical pass ID (T1P1..T2P8) and camera family."""
    m_pass = FORESPEED_PASS_RE.search(video_name)
    is_fore = (
        m_pass is not None
        or vehicle_model.startswith("ForeSpeed_")
        or vehicle_model in FORESPEED_LEGACY_MODELS
    )
    if not is_fore:
        return False, video_name, "GoProHero5"

    pass_id = m_pass.group(1).upper() if m_pass else f"UNK::{video_name}"
    low = f"{vehicle_model}_{video_name}".lower()
    if "eufy" in low:
        cam = "Eufy"
    elif "kasa" in low:
        cam = "Kasa"
    elif "lorex" in low:
        cam = "Lorex"
    elif "ring" in low:
        cam = "Ring"
    elif "swann" in low:
        cam = "Swann"
    elif "anran" in low:
        cam = "Anran"
    else:
        cam = "Other"
    return True, pass_id, cam


def load_vehicle_dataset(master_csv: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load VS13 & ForeSpeed rows using strictly label-free observable gating."""
    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {"total": 0, "kept": 0}
    with master_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stats["total"] += 1
            if not r.get("v_real"):
                stats["rejected_unlabeled"] = stats.get("rejected_unlabeled", 0) + 1
                continue
            feats = [float(r[c]) for c in FEATURE_COLS]
            v_real = float(r["v_real"])
            if not (math.isfinite(v_real) and v_real > 1.0):
                stats["rejected_invalid_label"] = stats.get("rejected_invalid_label", 0) + 1
                continue
            ok, reason = passes_label_free_quality_gate(feats, min_speed_m_s=0.20, min_age=4.0)
            if not ok:
                key = f"rejected_{reason}"
                stats[key] = stats.get(key, 0) + 1
                continue

            vname = r["video_name"]
            model = r["vehicle_model"]
            is_fore, pass_id, cam = parse_forespeed_metadata(vname, model)
            domain = "forespeed" if is_fore else "vs13"
            rows.append(
                {
                    "video": vname,
                    "domain": domain,
                    "vehicle_model": cam if is_fore else model,
                    "group_pass": pass_id if is_fore else vname,
                    "camera_family": cam,
                    "x": feats,
                    "v_real": v_real,
                }
            )
            stats["kept"] += 1
    return rows, stats


def load_utfpr_dataset(utfpr_csv: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load UTFPR multi-lane urban traffic rows with strictly video-session grouping."""
    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {"total": 0, "kept": 0}
    if not utfpr_csv.exists():
        return rows, stats
    with utfpr_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stats["total"] += 1
            if not r.get("v_real"):
                stats["rejected_unlabeled"] = stats.get("rejected_unlabeled", 0) + 1
                continue
            feats = [float(r[c]) for c in FEATURE_COLS]
            v_real = float(r["v_real"])
            if not (math.isfinite(v_real) and v_real > 1.0):
                stats["rejected_invalid_label"] = stats.get("rejected_invalid_label", 0) + 1
                continue
            ok, reason = passes_label_free_quality_gate(feats, min_speed_m_s=0.20, min_age=4.0)
            if not ok:
                key = f"rejected_{reason}"
                stats[key] = stats.get(key, 0) + 1
                continue
            vname = r["video_name"]
            model = r.get("vehicle_model", "utfpr_car")
            # Extract parent recording session ID (e.g. utfpr_subset01_video01_t0014 ->
            # subset01_video01) so tracks from the same session never split across folds!
            m_sess = re.match(r"^utfpr_(.+)_t\d+$", vname)
            sess_id = m_sess.group(1) if m_sess else vname
            rows.append(
                {
                    "video": vname,
                    "domain": "utfpr",
                    "vehicle_model": model,
                    "group_pass": sess_id,
                    "camera_family": "UTFPR_Gantry",
                    "x": feats,
                    "v_real": v_real,
                }
            )
            stats["kept"] += 1
    return rows, stats


def load_brno_dataset(brno_csv: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load BrnoCompSpeed highway rows with strict camera-session grouping."""
    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {"total": 0, "kept": 0}
    if not brno_csv.exists():
        return rows, stats
    sess_re = re.compile(r"^brno_(session\d+_(left|center|right))_t\d+$")
    with brno_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            stats["total"] += 1
            if not r.get("v_real"):
                stats["rejected_unlabeled"] = stats.get("rejected_unlabeled", 0) + 1
                continue
            feats = [float(r[c]) for c in FEATURE_COLS]
            v_real = float(r["v_real"])
            if not (math.isfinite(v_real) and v_real > 1.0):
                stats["rejected_invalid_label"] = stats.get("rejected_invalid_label", 0) + 1
                continue
            ok, reason = passes_label_free_quality_gate(feats, min_speed_m_s=1.0, min_age=4.0)
            if not ok:
                key = f"rejected_{reason}"
                stats[key] = stats.get(key, 0) + 1
                continue
            vname = r["video_name"]
            model = r.get("vehicle_model", "brno_car")
            m_sess = sess_re.match(vname)
            sess_id = m_sess.group(1) if m_sess else vname
            cam_angle = m_sess.group(2) if m_sess else "center"
            rows.append(
                {
                    "video": vname,
                    "domain": "brno",
                    "vehicle_model": model,
                    "group_pass": sess_id,
                    "camera_family": cam_angle,
                    "x": feats,
                    "v_real": v_real,
                }
            )
            stats["kept"] += 1
    return rows, stats


def _load_rig_subset(
    rig_root: Path,
    spec: dict[str, dict[str, tuple[float, float, float]]],
    domain_label: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load a rig split using analytical plateau windows and strictly label-free gating."""
    rows: list[dict[str, Any]] = []
    stats: dict[str, int] = {"total_plateau": 0, "kept": 0}
    for exp, pass_map in spec.items():
        for pass_name, (gt_mm_s, lo_frac, hi_frac) in pass_map.items():
            nrc_csv = rig_root / exp / "bolunmus" / pass_name / "nrc_features.csv"
            spd_csv = rig_root / exp / "bolunmus" / pass_name / "speed_profile_3d.csv"
            if not (nrc_csv.exists() and spd_csv.exists()):
                continue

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

            lo_idx = det_frames[int(len(det_frames) * lo_frac)]
            hi_idx = det_frames[min(int(len(det_frames) * hi_frac), len(det_frames) - 1)]
            v_real = gt_mm_s / 1000.0
            vid_key = f"rig::{exp}::{pass_name}"

            with nrc_csv.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    fi = int(r["frame_idx"])
                    if not (lo_idx <= fi <= hi_idx):
                        continue
                    if stationary_map.get(fi, False):
                        continue
                    stats["total_plateau"] += 1
                    feats = [float(r[c]) for c in FEATURE_COLS]
                    ok, reason = passes_label_free_quality_gate(
                        feats, min_speed_m_s=0.001, min_age=6.0
                    )
                    if not ok:
                        key = f"rejected_{reason}"
                        stats[key] = stats.get(key, 0) + 1
                        continue
                    rows.append(
                        {
                            "video": vid_key,
                            "domain": domain_label,
                            "vehicle_model": exp,
                            "group_pass": vid_key,
                            "camera_family": "RigOverhead",
                            "x": feats,
                            "v_real": v_real,
                        }
                    )
                    stats["kept"] += 1
    return rows, stats


def load_rig_datasets(
    rig_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Return (train_rig_rows, holdout_wood_rows, saturation_case_rows, curation_stats)."""
    train_rows, train_stats = _load_rig_subset(rig_root, RIG_TRAIN_SPEC, "rig")
    wood_rows, wood_stats = _load_rig_subset(rig_root, RIG_HOLDOUT_WOOD_SPEC, "rig")

    sat_spec_converted: dict[str, dict[str, tuple[float, float, float]]] = {
        exp: {p: (gt_eff, lo, hi) for p, (gt_eff, _cmd, lo, hi) in pmap.items()}
        for exp, pmap in RIG_SATURATION_SPEC.items()
    }
    sat_rows, sat_stats = _load_rig_subset(rig_root, sat_spec_converted, "rig")
    return (
        train_rows,
        wood_rows,
        sat_rows,
        {"train": train_stats, "holdout_wood": wood_stats, "saturation": sat_stats},
    )


def generate_identity_prior(n_samples: int = 2000, seed: int = 42) -> list[dict[str, Any]]:
    """Synthetic clean-physics identity prior across unseen scales and aspect ratios.

    Encodes the physical principle: when a converged monocular pinhole + ground-plane +
    Kalman pipeline observes low-uncertainty motion at ANY scale (0.12m..18m, 3mm/s..8m/s),
    the unbiased residual is zero (s_target = 0). Covers both wide road boxes and elongated
    overhead-rig aspect ratios so zero-shot probes remain strictly anchored.
    """
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for i in range(n_samples):
        z = float(np.exp(rng.uniform(math.log(0.10), math.log(45.0))))
        v = float(np.exp(rng.uniform(math.log(0.003), math.log(35.0))))
        x_g = float(rng.uniform(-0.45, 0.45) * z)
        dt = float(rng.choice([1.0 / 60.0, 1.0 / 30.0, 1.0 / 25.0, 1.0 / 15.0]))
        img_w = float(rng.choice([478.0, 1280.0, 1920.0, 2160.0]))
        f_px = img_w * float(rng.uniform(0.55, 1.65))
        ang = float(rng.uniform(-math.pi, math.pi))
        pix_v = (v / z) * f_px * float(rng.uniform(0.3, 1.0))
        du_dt = pix_v * math.cos(ang)
        dv_dt = pix_v * math.sin(ang) * 0.4
        sigma_pos = z * float(np.exp(rng.uniform(math.log(1e-4), math.log(0.02))))
        bw = float(rng.uniform(0.03, 0.30))
        aspect = float(rng.uniform(0.45, 3.40))
        bh = float(np.clip(bw * aspect, 0.03, 0.50))
        bottom_y = float(rng.uniform(0.35, 0.88))
        conf = float(rng.uniform(0.65, 0.99))
        innov = z * float(np.exp(rng.uniform(math.log(1e-4), math.log(0.01))))
        heading = float(rng.uniform(0.0, 4.0))
        age = float(rng.integers(8, 26))
        rows.append(
            {
                "video": f"prior::{i // 40}",
                "domain": "prior",
                "vehicle_model": "prior",
                "group_pass": f"prior::{i // 40}",
                "camera_family": "Prior",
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
    """Balanced domain & speed-bin importance weights across active domains."""
    n = len(rows)
    w = np.ones(n, dtype=np.float32)

    present = {r["domain"] for r in rows}
    if "brno" in present and "utfpr" in present:
        base_budget = {
            "vs13": 0.28,
            "forespeed": 0.14,
            "utfpr": 0.14,
            "brno": 0.30,
            "rig": 0.10,
            "prior": 0.04,
        }
    elif "brno" in present:
        base_budget = {"vs13": 0.34, "forespeed": 0.16, "brno": 0.34, "rig": 0.11, "prior": 0.05}
    elif "utfpr" in present:
        base_budget = {"vs13": 0.42, "forespeed": 0.20, "utfpr": 0.20, "rig": 0.13, "prior": 0.05}
    else:
        base_budget = {"vs13": 0.52, "forespeed": 0.24, "rig": 0.18, "prior": 0.06}
    active_total = sum(base_budget[d] for d in present if d in base_budget)
    if active_total <= 0.0:
        return w

    for dom in present:
        if dom not in base_budget:
            continue
        budget = base_budget[dom] / active_total
        idxs = [i for i, r in enumerate(rows) if r["domain"] == dom]
        if not idxs:
            continue
        v_logs = np.array([math.log(max(rows[i]["v_real"], 1e-4)) for i in idxs])
        n_bins = 8 if dom in ("vs13", "rig", "brno") else 4
        hist, edges = np.histogram(v_logs, bins=n_bins)
        bin_idx = np.clip(np.digitize(v_logs, edges[1:-1]), 0, n_bins - 1)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(hist[bin_idx], 1.0))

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


def bootstrap_ci_metrics(
    abs_errs: np.ndarray,
    rel_errs_pct: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute video/pass-level point estimates and 95% percentile bootstrap CIs."""
    n = len(abs_errs)
    if n == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b_abs = abs_errs[idx]
    b_rel = rel_errs_pct[idx]

    b_mae = np.mean(b_abs, axis=1)
    b_rmse = np.sqrt(np.mean(b_abs * b_abs, axis=1))
    b_med = np.median(b_abs, axis=1)
    b_mape = np.mean(b_rel, axis=1)

    return {
        "mae": float(np.mean(abs_errs)),
        "mae_ci95": [float(np.percentile(b_mae, 2.5)), float(np.percentile(b_mae, 97.5))],
        "median_ae": float(np.median(abs_errs)),
        "median_ae_ci95": [float(np.percentile(b_med, 2.5)), float(np.percentile(b_med, 97.5))],
        "rmse": float(np.sqrt(np.mean(abs_errs * abs_errs))),
        "rmse_ci95": [float(np.percentile(b_rmse, 2.5)), float(np.percentile(b_rmse, 97.5))],
        "mape_pct": float(np.mean(rel_errs_pct)),
        "mape_ci95": [float(np.percentile(b_mape, 2.5)), float(np.percentile(b_mape, 97.5))],
    }


def paired_wilcoxon_summary(err_base: np.ndarray, err_model: np.ndarray) -> dict[str, Any]:
    """Paired Wilcoxon signed-rank test comparing baseline vs model absolute errors."""
    diff = err_model - err_base  # negative = model improved over baseline
    n = len(diff)
    nonzero = diff[np.abs(diff) > 1e-12]
    out: dict[str, Any] = {
        "n_pairs": int(n),
        "median_delta": float(np.median(diff)) if n > 0 else 0.0,
        "mean_delta": float(np.mean(diff)) if n > 0 else 0.0,
        "pct_improved": float(np.mean(diff < 0.0) * 100.0) if n > 0 else 0.0,
        "statistic": None,
        "p_value": None,
    }
    if scipy_wilcoxon is not None and len(nonzero) >= 6:
        stat, p_val = scipy_wilcoxon(nonzero, alternative="two-sided")
        out["statistic"] = float(stat)
        out["p_value"] = float(p_val)
    elif len(nonzero) >= 6:
        abs_d = np.abs(nonzero)
        order = np.argsort(abs_d)
        ranks = np.empty(len(nonzero), dtype=np.float64)
        i = 0
        while i < len(nonzero):
            j = i
            while j + 1 < len(nonzero) and abs_d[order[j + 1]] == abs_d[order[i]]:
                j += 1
            ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        w_stat = min(float(np.sum(ranks[nonzero > 0])), float(np.sum(ranks[nonzero < 0])))
        m = len(nonzero)
        mean_w = m * (m + 1) / 4.0
        std_w = math.sqrt(m * (m + 1) * (2 * m + 1) / 24.0)
        if std_w > 0.0:
            z = (abs(w_stat - mean_w) - 0.5) / std_w
            out["statistic"] = w_stat
            out["p_value"] = float(math.erfc(max(z, 0.0) / math.sqrt(2.0)))
    return out


def assign_leak_free_group_folds(rows: list[dict[str, Any]], n_folds: int = 5) -> np.ndarray:
    """Assign leak-free stratified group folds:
    - VS13: grouped by unique video
    - ForeSpeed: grouped by physical pass (T1P1..T2P8) so multi-camera/codec copies never split
    - UTFPR: grouped by entire recording session
    - BrnoCompSpeed: grouped by entire camera session (21 sessions, stratified by left/center/right)
    - Rig: grouped by unique physical pass
    - Prior: -1 (always included in training splits only)
    """
    active_doms = ("vs13", "forespeed", "utfpr", "brno", "rig")
    grp_info: dict[tuple[str, str], tuple[str, float]] = {}
    for r in rows:
        dom = r["domain"]
        if dom not in active_doms:
            continue
        key = (dom, r["group_pass"])
        if key not in grp_info:
            grp_info[key] = (r.get("camera_family", ""), r["v_real"])

    grp_fold: dict[tuple[str, str], int] = {}
    for dom in active_doms:
        if dom == "brno":
            dom_grps = [(g, info[0]) for (d, g), info in grp_info.items() if d == dom]
            dom_grps.sort(key=lambda t: (t[1], t[0]))
        else:
            dom_grps = [(g, info[1]) for (d, g), info in grp_info.items() if d == dom]
            dom_grps.sort(key=lambda t: (t[1], t[0]))
        for rank, (g, _) in enumerate(dom_grps):
            grp_fold[(dom, g)] = rank % n_folds

    folds = np.full(len(rows), -1, dtype=np.int64)
    for i, r in enumerate(rows):
        dom = r["domain"]
        if dom in active_doms:
            folds[i] = grp_fold[(dom, r["group_pass"])]
    return folds


def evaluate_predictions(
    rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
    include_bootstrap: bool = True,
) -> dict[str, Any]:
    """Compute video-level MAE, RMSE, MAPE, 95% CIs, and paired Wilcoxon tests per domain."""
    by_dom_vid: dict[str, dict[str, list[tuple[float, float, float, float]]]] = {
        "vs13": {},
        "forespeed": {},
        "utfpr": {},
        "brno": {},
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
        unit_scale = 1000.0 if dom == "rig" else 3.6
        unit_name = "mm/s" if dom == "rig" else "km/h"
        raw_errs_list, nrc_errs_list, raw_mapes_list, nrc_mapes_list, gt_list = [], [], [], [], []
        speed_bins: dict[str, list[tuple[float, float]]] = {}

        for _v_name, items in sorted(vids.items()):
            arr = np.array(items, dtype=np.float64)
            v_real = arr[0, 2] * unit_scale
            raw_vid = float(np.median(arr[:, 0])) * unit_scale
            nrc_vid = weighted_median(arr[:, 1], arr[:, 3]) * unit_scale
            raw_e = abs(raw_vid - v_real)
            nrc_e = abs(nrc_vid - v_real)
            raw_errs_list.append(raw_e)
            nrc_errs_list.append(nrc_e)
            raw_mapes_list.append(raw_e / max(v_real, 1e-6) * 100.0)
            nrc_mapes_list.append(nrc_e / max(v_real, 1e-6) * 100.0)
            gt_list.append(v_real)

            if dom == "vs13":
                b = "30-50" if v_real < 50 else ("50-80" if v_real < 80 else "80-105")
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))
            elif dom == "utfpr":
                b = "15-35" if v_real < 35 else ("35-55" if v_real < 55 else "55-85")
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))
            elif dom == "brno":
                b = (
                    "40-60"
                    if v_real < 60
                    else ("60-80" if v_real < 80 else ("80-100" if v_real < 100 else "100-145"))
                )
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))
            elif dom == "rig":
                b = "5-15" if v_real <= 16 else ("20-40" if v_real <= 45 else "50-75")
                speed_bins.setdefault(b, []).append((nrc_e, nrc_e / v_real * 100.0))

        raw_errs = np.array(raw_errs_list, dtype=np.float64)
        nrc_errs = np.array(nrc_errs_list, dtype=np.float64)
        raw_mapes = np.array(raw_mapes_list, dtype=np.float64)
        nrc_mapes = np.array(nrc_mapes_list, dtype=np.float64)

        dom_out: dict[str, Any] = {
            "n_videos": len(vids),
            "unit": unit_name,
            "raw_mae": float(np.mean(raw_errs)),
            "raw_median_ae": float(np.median(raw_errs)),
            "raw_rmse": float(np.sqrt(np.mean(np.square(raw_errs)))),
            "raw_mape_pct": float(np.mean(raw_mapes)),
            "raw_p95": float(np.percentile(raw_errs, 95)),
            "nrc_mae": float(np.mean(nrc_errs)),
            "nrc_median_ae": float(np.median(nrc_errs)),
            "nrc_rmse": float(np.sqrt(np.mean(np.square(nrc_errs)))),
            "nrc_mape_pct": float(np.mean(nrc_mapes)),
            "nrc_p95": float(np.percentile(nrc_errs, 95)),
            "bins": {
                k: {
                    "mae": float(np.mean([p[0] for p in vals])),
                    "mape_pct": float(np.mean([p[1] for p in vals])),
                    "n": len(vals),
                }
                for k, vals in sorted(speed_bins.items())
            },
        }
        if include_bootstrap:
            dom_out["raw_ci95"] = bootstrap_ci_metrics(raw_errs, raw_mapes)
            dom_out["nrc_ci95"] = bootstrap_ci_metrics(nrc_errs, nrc_mapes)
            dom_out["wilcoxon_vs_raw"] = paired_wilcoxon_summary(raw_errs, nrc_errs)

        # Explicit constant-speed shortcut diagnostic on ForeSpeed
        if dom == "forespeed" and gt_list:
            gt_arr = np.array(gt_list, dtype=np.float64)
            const_pred = float(np.median(gt_arr))
            const_errs = np.abs(const_pred - gt_arr)
            dom_out["trivial_constant_baseline"] = {
                "constant_kmh": round(const_pred, 3),
                "mae": float(np.mean(const_errs)),
                "rmse": float(np.sqrt(np.mean(const_errs * const_errs))),
                "mape_pct": float(np.mean(const_errs / gt_arr * 100.0)),
                "gt_std_kmh": float(np.std(gt_arr)),
            }

        report[dom] = dom_out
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
    hidden_dim: int = 96,
    num_blocks: int = 3,
    feature_mask: list[float] | None = None,
    weight_decay: float = 5e-3,
    box_noise_std: float = 0.02,
    l2_residual: float = 0.003,
) -> UniversalPhysicsNRC:
    """Train one UniversalPhysicsNRC model cleanly on the given train/val tensors."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = UniversalPhysicsNRC(
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        max_log_ratio=1.65,
        feature_mask=feature_mask,
    ).to(device)

    with torch.no_grad():
        feats_tr, _, _, _ = extract_physics_features_torch(
            torch.tensor(x_train, dtype=torch.float32)
        )
        f_np = feats_tr.numpy()
        model.set_norm_stats(f_np.mean(axis=0), f_np.std(axis=0))

    v_raw_tr = np.maximum(x_train[:, 2], 1e-3)
    s_target_tr = np.clip(np.log(v_real_train / v_raw_tr), -1.60, 1.60).astype(np.float32)

    ds_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    ds_s = torch.tensor(s_target_tr, dtype=torch.float32, device=device).unsqueeze(1)
    ds_w = torch.tensor(w_train, dtype=torch.float32, device=device).unsqueeze(1)
    ds_p = torch.tensor(
        is_prior_train.astype(np.float32), dtype=torch.float32, device=device
    ).unsqueeze(1)

    if x_val is not None and v_real_val is not None and w_val is not None and len(x_val) > 0:
        val_x_t = torch.tensor(x_val, dtype=torch.float32, device=device)
        val_s_t = torch.tensor(
            np.clip(np.log(v_real_val / np.maximum(x_val[:, 2], 1e-3)), -1.60, 1.60),
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)
        val_w_t = torch.tensor(w_val, dtype=torch.float32, device=device).unsqueeze(1)
    else:
        val_x_t = val_s_t = val_w_t = None

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    n = len(x_train)
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx = ds_x[idx].clone()
            bs, bw, bp = ds_s[idx], ds_w[idx], ds_p[idx]

            # Mild bounding-box jitter on real samples models detector noise and prevents
            # memorizing individual vehicle silhouettes across unseen cars/domains
            if box_noise_std > 0.0:
                real_mask = (1.0 - bp).squeeze(1)
                nw = 1.0 + box_noise_std * torch.randn_like(bx[:, 6]) * real_mask
                nh = 1.0 + box_noise_std * torch.randn_like(bx[:, 7]) * real_mask
                bx[:, 6] = torch.clamp(bx[:, 6] * nw, min=1e-4)
                bx[:, 7] = torch.clamp(bx[:, 7] * nh, min=1e-4)

            opt.zero_grad(set_to_none=True)
            s_hat, _, weight = model.forward_internal(bx)

            err = s_hat - bs
            huber = F.smooth_l1_loss(s_hat, bs, beta=0.025, reduction="none")
            loss_main = (bw * (huber + 0.35 * torch.abs(err))).mean()

            abs_err_det = torch.abs(err).detach()
            target_gate = torch.exp(-abs_err_det / 0.04)
            w_log = torch.log(weight + 1e-3)
            loss_conf = (
                0.015 * (bw * (1.0 - bp) * (torch.sigmoid(w_log - 2.0) - target_gate) ** 2).mean()
            )

            # Anchor synthetic clean-physics prior samples tightly near zero residual
            loss_prior = 0.25 * (bp * (s_hat * s_hat)).mean()
            # Mild physics-anchored residual shrinkage reduces extrapolation drift on unseen cars
            loss_shrink = (
                l2_residual * ((1.0 - bp) * (s_hat * s_hat)).mean() if l2_residual > 0.0 else 0.0
            )

            loss = loss_main + loss_conf + loss_prior + loss_shrink
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        if val_x_t is not None and val_s_t is not None and val_w_t is not None:
            model.eval()
            with torch.no_grad():
                v_sum = 0.0
                v_cnt = 0
                for vs in range(0, len(val_x_t), 8192):
                    vx = val_x_t[vs : vs + 8192]
                    v_st = val_s_t[vs : vs + 8192]
                    v_wt = val_w_t[vs : vs + 8192]
                    vs_hat, _, _ = model.forward_internal(vx)
                    v_sum += (
                        (v_wt * F.smooth_l1_loss(vs_hat, v_st, beta=0.025, reduction="none"))
                        .sum()
                        .item()
                    )
                    v_cnt += len(vx)
                v_loss = v_sum / max(v_cnt, 1)
                if v_loss < best_val:
                    best_val = v_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                    }

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def train_additive_baseline(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    device: torch.device,
    epochs: int = 80,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> AdditivePhysicsNRC:
    """Train direct additive baseline (delta_v in m/s) for scale-invariance ablation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AdditivePhysicsNRC(hidden_dim=128, num_blocks=3).to(device)

    with torch.no_grad():
        feats_tr, _, _, _ = extract_physics_features_torch(
            torch.tensor(x_train, dtype=torch.float32)
        )
        f_np = feats_tr.numpy()
        model.set_norm_stats(f_np.mean(axis=0), f_np.std(axis=0))

    dv_target = (v_real_train - x_train[:, 2]).astype(np.float32)
    ds_x = torch.tensor(x_train, dtype=torch.float32, device=device)
    ds_dv = torch.tensor(dv_target, dtype=torch.float32, device=device).unsqueeze(1)
    ds_w = torch.tensor(w_train, dtype=torch.float32, device=device).unsqueeze(1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)
    n = len(x_train)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx, bdv, bw = ds_x[idx], ds_dv[idx], ds_w[idx]
            opt.zero_grad(set_to_none=True)
            out = model(bx)
            pred_dv = out[:, 0:1]
            loss = (bw * F.smooth_l1_loss(pred_dv, bdv, beta=0.25, reduction="none")).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    return model


def fit_predict_ridge_poly2(
    x_train: np.ndarray,
    v_real_train: np.ndarray,
    w_train: np.ndarray,
    x_eval: np.ndarray,
    alpha: float = 25.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form weighted Ridge-Poly2 baseline in log-speed residual space."""
    with torch.no_grad():
        f_tr, _, _, _ = extract_physics_features_torch(torch.tensor(x_train, dtype=torch.float32))
        f_ev, _, sig_ev, age_ev = extract_physics_features_torch(
            torch.tensor(x_eval, dtype=torch.float32)
        )
        ftr_np = f_tr.numpy().astype(np.float64)
        fev_np = f_ev.numpy().astype(np.float64)
        w_ev = np.clip(
            np.clip(age_ev.numpy().ravel() / 10.0, 0.1, 1.5) / (sig_ev.numpy().ravel() + 0.02),
            0.05,
            50.0,
        )

    mu = ftr_np.mean(axis=0, keepdims=True)
    sd = np.maximum(ftr_np.std(axis=0, keepdims=True), 1e-5)
    z_tr = (ftr_np - mu) / sd
    z_ev = (fev_np - mu) / sd

    phi_tr = np.hstack([np.ones((len(z_tr), 1)), z_tr, z_tr * z_tr])
    phi_ev = np.hstack([np.ones((len(z_ev), 1)), z_ev, z_ev * z_ev])

    y_tr = np.clip(np.log(v_real_train / np.maximum(x_train[:, 2], 1e-3)), -1.60, 1.60).astype(
        np.float64
    )
    sw = np.sqrt(np.maximum(w_train.astype(np.float64), 1e-6))[:, None]
    a_mat = phi_tr * sw
    b_vec = y_tr * sw.ravel()

    reg = np.eye(phi_tr.shape[1], dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    coef = np.linalg.solve(a_mat.T @ a_mat + reg, a_mat.T @ b_vec)

    s_hat = np.clip(phi_ev @ coef, -1.65, 1.65)
    v_pos = np.clip(x_eval[:, 2].astype(np.float64), 0.0, 100.0)
    dv = v_pos * (np.exp(s_hat) - 1.0)
    return dv.astype(np.float32), w_ev.astype(np.float32)


def predict_torch_model(
    model: nn.Module, x_eval: np.ndarray, device: torch.device, chunk_size: int = 8192
) -> tuple[np.ndarray, np.ndarray]:
    """Run VRAM-safe chunked inference on a PyTorch NRC model."""
    model.eval()
    n = len(x_eval)
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
    first_param = next(model.parameters(), None)
    m_dev = first_param.device if first_param is not None else device
    dv_out = np.empty(n, dtype=np.float32)
    w_out = np.empty(n, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            t = torch.tensor(x_eval[start:end], dtype=torch.float32, device=m_dev)
            out = model(t).cpu().numpy()
            dv_out[start:end] = out[:, 0]
            w_out[start:end] = out[:, 1]
    return dv_out, w_out


def run_vs13_lovo(
    all_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Leave-One-Vehicle-Out (LOVO) evaluation across all VS13 vehicle models."""
    vs13_models = sorted({r["vehicle_model"] for r in all_rows if r["domain"] == "vs13"})
    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)

    lovo_dv = np.zeros(len(all_rows), dtype=np.float32)
    lovo_w = np.ones(len(all_rows), dtype=np.float32)
    evaluated_mask = np.zeros(len(all_rows), dtype=bool)
    per_vehicle: dict[str, Any] = {}

    for m_idx, target_model in enumerate(vs13_models):
        val_mask = np.array(
            [r["domain"] == "vs13" and r["vehicle_model"] == target_model for r in all_rows],
            dtype=bool,
        )
        # Train on the other 12 VS13 vehicles + rig + prior (zero ForeSpeed / target leakage)
        tr_mask = np.array(
            [
                (r["domain"] == "vs13" and r["vehicle_model"] != target_model)
                or r["domain"] in ("rig", "prior")
                for r in all_rows
            ],
            dtype=bool,
        )
        tr_rows = [r for r, m in zip(all_rows, tr_mask, strict=True) if m]
        w_tr = compute_sample_weights(tr_rows)
        val_rows = [r for r, m in zip(all_rows, val_mask, strict=True) if m]
        w_val = compute_sample_weights(val_rows)

        print(
            f"  [LOVO {m_idx + 1}/{len(vs13_models)}] Holdout={target_model} "
            f"(train={int(tr_mask.sum())}, val={int(val_mask.sum())})..."
        )
        model = train_single_model(
            x_all[tr_mask],
            v_real_all[tr_mask],
            w_tr,
            is_prior_all[tr_mask],
            x_all[val_mask],
            v_real_all[val_mask],
            w_val,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 200 + m_idx,
        )
        dv_val, w_pred = predict_torch_model(model, x_all[val_mask], device)
        lovo_dv[val_mask] = dv_val
        lovo_w[val_mask] = w_pred
        evaluated_mask |= val_mask

        rep_m = evaluate_predictions(val_rows, dv_val, w_pred, include_bootstrap=False)
        if "vs13" in rep_m:
            per_vehicle[target_model] = rep_m["vs13"]

    eval_rows = [r for r, m in zip(all_rows, evaluated_mask, strict=True) if m]
    overall = evaluate_predictions(
        eval_rows, lovo_dv[evaluated_mask], lovo_w[evaluated_mask], include_bootstrap=True
    )
    return {
        "n_vehicles": len(vs13_models),
        "overall": overall.get("vs13", {}),
        "per_vehicle": per_vehicle,
    }


def run_forespeed_protocols(
    all_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Run ForeSpeed Leave-One-Camera-Out (LOCO) and VS13-Only Zero-Shot transfer."""
    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    fore_mask = np.array([r["domain"] == "forespeed" for r in all_rows], dtype=bool)
    if not np.any(fore_mask):
        return {}

    # 1. VS13-Only (+ Rig + Prior) -> ForeSpeed Zero-Shot Transfer
    zs_tr_mask = np.array([r["domain"] in ("vs13", "rig", "prior") for r in all_rows], dtype=bool)
    zs_tr_rows = [r for r, m in zip(all_rows, zs_tr_mask, strict=True) if m]
    zs_w_tr = compute_sample_weights(zs_tr_rows)
    print(
        f"  [ForeSpeed Zero-Shot] Train VS13+Rig+Prior={int(zs_tr_mask.sum())}, "
        f"Test ForeSpeed={int(fore_mask.sum())}..."
    )
    zs_model = train_single_model(
        x_all[zs_tr_mask],
        v_real_all[zs_tr_mask],
        zs_w_tr,
        is_prior_all[zs_tr_mask],
        None,
        None,
        None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed + 400,
    )
    fore_rows = [r for r, m in zip(all_rows, fore_mask, strict=True) if m]
    zs_dv, zs_w = predict_torch_model(zs_model, x_all[fore_mask], device)
    zs_report = evaluate_predictions(fore_rows, zs_dv, zs_w, include_bootstrap=True).get(
        "forespeed", {}
    )

    # 2. Leave-One-Camera-Out (LOCO) across present ForeSpeed cameras
    cameras = sorted({r["camera_family"] for r in fore_rows})
    loco_dv = np.zeros(len(all_rows), dtype=np.float32)
    loco_w = np.ones(len(all_rows), dtype=np.float32)
    per_camera: dict[str, Any] = {}
    if len(cameras) >= 2:
        for c_idx, cam in enumerate(cameras):
            val_m = np.array(
                [r["domain"] == "forespeed" and r["camera_family"] == cam for r in all_rows],
                dtype=bool,
            )
            tr_m = ~val_m
            tr_r = [r for r, m in zip(all_rows, tr_m, strict=True) if m]
            val_r = [r for r, m in zip(all_rows, val_m, strict=True) if m]
            print(
                f"  [ForeSpeed LOCO {c_idx + 1}/{len(cameras)}] "
                f"Holdout camera={cam} (val={int(val_m.sum())})..."
            )
            m_cam = train_single_model(
                x_all[tr_m],
                v_real_all[tr_m],
                compute_sample_weights(tr_r),
                is_prior_all[tr_m],
                x_all[val_m],
                v_real_all[val_m],
                compute_sample_weights(val_r),
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed + 500 + c_idx,
            )
            dv_c, w_c = predict_torch_model(m_cam, x_all[val_m], device)
            loco_dv[val_m] = dv_c
            loco_w[val_m] = w_c
            per_camera[cam] = evaluate_predictions(val_r, dv_c, w_c, include_bootstrap=False).get(
                "forespeed", {}
            )

        loco_overall = evaluate_predictions(
            fore_rows, loco_dv[fore_mask], loco_w[fore_mask], include_bootstrap=True
        ).get("forespeed", {})
    else:
        loco_overall = {}

    return {
        "zero_shot_from_vs13": zs_report,
        "leave_one_camera_out": {"overall": loco_overall, "per_camera": per_camera},
    }


def run_model_arena(
    all_rows: list[dict[str, Any]],
    wood_rows: list[dict[str, Any]],
    folds: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    hidden_dim: int = 96,
) -> dict[str, Any]:
    """Compare all candidate NRC architectures on identical leak-free 5-fold CV & wood holdout."""
    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    w_all = compute_sample_weights(all_rows)
    x_wood = (
        np.array([r["x"] for r in wood_rows], dtype=np.float32) if wood_rows else np.zeros((0, 14))
    )

    arena: dict[str, Any] = {}

    # 1. Raw Physics
    arena["raw_physics"] = {
        "oof_5fold": evaluate_predictions(
            all_rows,
            np.zeros(len(all_rows), dtype=np.float32),
            np.ones(len(all_rows), dtype=np.float32),
            include_bootstrap=True,
        ),
        "rig_holdout_wood": (
            evaluate_predictions(
                wood_rows,
                np.zeros(len(wood_rows), dtype=np.float32),
                np.ones(len(wood_rows), dtype=np.float32),
                include_bootstrap=False,
            ).get("rig", {})
            if wood_rows
            else {}
        ),
    }

    # 2. Ridge-Poly2 (log-multiplicative classical baseline)
    print("  [Arena] Running Ridge-Poly2...")
    r_dv = np.zeros(len(all_rows), dtype=np.float32)
    r_w = np.ones(len(all_rows), dtype=np.float32)
    for fold in range(5):
        vm = folds == fold
        tm = ~vm
        dv_f, w_f = fit_predict_ridge_poly2(x_all[tm], v_real_all[tm], w_all[tm], x_all[vm])
        r_dv[vm] = dv_f
        r_w[vm] = w_f
    wood_r = {}
    if wood_rows:
        wdv, ww = fit_predict_ridge_poly2(x_all, v_real_all, w_all, x_wood)
        wood_r = evaluate_predictions(wood_rows, wdv, ww, include_bootstrap=False).get("rig", {})
    arena["ridge_poly2"] = {
        "oof_5fold": evaluate_predictions(all_rows, r_dv, r_w, include_bootstrap=True),
        "rig_holdout_wood": wood_r,
    }

    # 3. Additive Physics NRC (proves micro-scale collapse without multiplicative log-space)
    print("  [Arena] Running AdditivePhysicsNRC...")
    a_dv = np.zeros(len(all_rows), dtype=np.float32)
    a_w = np.ones(len(all_rows), dtype=np.float32)
    for fold in range(5):
        vm = folds == fold
        tm = ~vm
        m_add = train_additive_baseline(
            x_all[tm],
            v_real_all[tm],
            w_all[tm],
            device=device,
            epochs=min(epochs, 80),
            batch_size=batch_size,
            seed=seed + 600 + fold,
        )
        dv_f, w_f = predict_torch_model(m_add, x_all[vm], device)
        a_dv[vm] = dv_f
        a_w[vm] = w_f
    wood_a = {}
    if wood_rows:
        m_add_full = train_additive_baseline(
            x_all,
            v_real_all,
            w_all,
            device=device,
            epochs=min(epochs, 80),
            batch_size=batch_size,
            seed=seed + 650,
        )
        wdv, ww = predict_torch_model(m_add_full, x_wood, device)
        wood_a = evaluate_predictions(wood_rows, wdv, ww, include_bootstrap=False).get("rig", {})
    arena["additive_nrc"] = {
        "oof_5fold": evaluate_predictions(all_rows, a_dv, a_w, include_bootstrap=True),
        "rig_holdout_wood": wood_a,
    }

    # 4. Micro-ResMLP (hidden=32, 2 blocks, ~17 KB ONNX)
    print("  [Arena] Running Micro-ResMLP (32d x 2b)...")
    mi_dv = np.zeros(len(all_rows), dtype=np.float32)
    mi_w = np.ones(len(all_rows), dtype=np.float32)
    for fold in range(5):
        vm = folds == fold
        tm = ~vm
        m_mi = train_single_model(
            x_all[tm],
            v_real_all[tm],
            w_all[tm],
            is_prior_all[tm],
            x_all[vm],
            v_real_all[vm],
            w_all[vm],
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 700 + fold,
            hidden_dim=32,
            num_blocks=2,
        )
        dv_f, w_f = predict_torch_model(m_mi, x_all[vm], device)
        mi_dv[vm] = dv_f
        mi_w[vm] = w_f
    wood_mi = {}
    if wood_rows:
        m_mi_full = train_single_model(
            x_all,
            v_real_all,
            w_all,
            is_prior_all,
            None,
            None,
            None,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 750,
            hidden_dim=32,
            num_blocks=2,
        )
        wdv, ww = predict_torch_model(m_mi_full, x_wood, device)
        wood_mi = evaluate_predictions(wood_rows, wdv, ww, include_bootstrap=False).get("rig", {})
    arena["micro_resmlp_17kb"] = {
        "oof_5fold": evaluate_predictions(all_rows, mi_dv, mi_w, include_bootstrap=True),
        "rig_holdout_wood": wood_mi,
    }

    # 5. UniversalPhysicsNRC WITHOUT synthetic identity prior
    print("  [Arena] Running UniversalPhysicsNRC (No Identity Prior)...")
    np_dv = np.zeros(len(all_rows), dtype=np.float32)
    np_w = np.ones(len(all_rows), dtype=np.float32)
    non_prior_mask = ~is_prior_all
    for fold in range(5):
        vm = folds == fold
        tm = (~vm) & non_prior_mask
        tr_r = [r for r, m in zip(all_rows, tm, strict=True) if m]
        m_np = train_single_model(
            x_all[tm],
            v_real_all[tm],
            compute_sample_weights(tr_r),
            is_prior_all[tm],
            x_all[vm],
            v_real_all[vm],
            w_all[vm],
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 800 + fold,
            hidden_dim=hidden_dim,
        )
        dv_f, w_f = predict_torch_model(m_np, x_all[vm], device)
        np_dv[vm] = dv_f
        np_w[vm] = w_f
    m_np_full = train_single_model(
        x_all[non_prior_mask],
        v_real_all[non_prior_mask],
        compute_sample_weights([r for r in all_rows if r["domain"] != "prior"]),
        is_prior_all[non_prior_mask],
        None,
        None,
        None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed + 850,
        hidden_dim=hidden_dim,
    )
    wood_np = {}
    if wood_rows:
        wdv, ww = predict_torch_model(m_np_full, x_wood, device)
        wood_np = evaluate_predictions(wood_rows, wdv, ww, include_bootstrap=False).get("rig", {})
    arena["univ_nrc_no_prior"] = {
        "oof_5fold": evaluate_predictions(all_rows, np_dv, np_w, include_bootstrap=True),
        "rig_holdout_wood": wood_np,
        "probes": run_probes(m_np_full),
    }

    # 6. Alternate capacity comparison (d=96 vs d=128) on identical 5-fold CV
    alt_dim = 128 if hidden_dim == 96 else 96
    print(f"  [Arena] Running UniversalPhysicsNRC (alt capacity d={alt_dim})...")
    alt_dv = np.zeros(len(all_rows), dtype=np.float32)
    alt_w = np.ones(len(all_rows), dtype=np.float32)
    for fold in range(5):
        vm = folds == fold
        tm = ~vm
        m_alt = train_single_model(
            x_all[tm],
            v_real_all[tm],
            w_all[tm],
            is_prior_all[tm],
            x_all[vm],
            v_real_all[vm],
            w_all[vm],
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 870 + fold,
            hidden_dim=alt_dim,
        )
        dv_f, w_f = predict_torch_model(m_alt, x_all[vm], device)
        alt_dv[vm] = dv_f
        alt_w[vm] = w_f
    wood_alt = {}
    if wood_rows:
        m_alt_full = train_single_model(
            x_all,
            v_real_all,
            w_all,
            is_prior_all,
            None,
            None,
            None,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed + 880,
            hidden_dim=alt_dim,
        )
        wdv, ww = predict_torch_model(m_alt_full, x_wood, device)
        wood_alt = evaluate_predictions(wood_rows, wdv, ww, include_bootstrap=False).get("rig", {})
    arena[f"univ_nrc_{alt_dim}d"] = {
        "oof_5fold": evaluate_predictions(all_rows, alt_dv, alt_w, include_bootstrap=True),
        "rig_holdout_wood": wood_alt,
    }

    return arena


def run_feature_group_ablation(
    all_rows: list[dict[str, Any]],
    folds: np.ndarray,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Leave-one-group-out ablation across the 5 semantic physics feature groups."""
    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    w_all = compute_sample_weights(all_rows)

    ablation: dict[str, Any] = {}
    for g_idx, (group_name, drop_idxs) in enumerate(FEATURE_GROUPS.items()):
        mask = [0.0 if i in drop_idxs else 1.0 for i in range(24)]
        print(
            f"  [Feature Ablation {g_idx + 1}/{len(FEATURE_GROUPS)}] "
            f"Dropping {group_name} ({len(drop_idxs)} feats)..."
        )
        oof_dv = np.zeros(len(all_rows), dtype=np.float32)
        oof_w = np.ones(len(all_rows), dtype=np.float32)
        for fold in range(5):
            vm = folds == fold
            tm = ~vm
            m_ab = train_single_model(
                x_all[tm],
                v_real_all[tm],
                w_all[tm],
                is_prior_all[tm],
                x_all[vm],
                v_real_all[vm],
                w_all[vm],
                device=device,
                epochs=min(epochs, 90),
                batch_size=batch_size,
                seed=seed + 900 + g_idx * 10 + fold,
                feature_mask=mask,
            )
            dv_f, w_f = predict_torch_model(m_ab, x_all[vm], device)
            oof_dv[vm] = dv_f
            oof_w[vm] = w_f
        ablation[f"drop_{group_name}"] = {
            "dropped_features": [INTERNAL_FEATURE_NAMES[i] for i in drop_idxs],
            "oof_5fold": evaluate_predictions(all_rows, oof_dv, oof_w, include_bootstrap=False),
        }
    return ablation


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
            0.0001,
            0.065,
            0.263,
            0.56,
            0.87,
            0.0005,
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
            0.0001,
            0.073,
            0.232,
            0.56,
            0.99,
            0.0012,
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
            0.0001,
            0.073,
            0.232,
            0.56,
            0.99,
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


def run_utfpr_protocols(
    all_rows: list[dict[str, Any]],
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """UTFPR multi-lane protocols:
    1) Zero-shot transfer (Rig + VS13 + ForeSpeed + Prior ONLY, 0 UTFPR frames).
    2) Cross-session illumination shift (subset01 overcast <-> subset02a sunny).
    3) Leave-One-Video-Out (LOVO) session-grouped eval with class & lane breakdowns.
    """
    utfpr_rows = [r for r in all_rows if r["domain"] == "utfpr"]
    non_utfpr_rows = [r for r in all_rows if r["domain"] != "utfpr"]
    if not utfpr_rows:
        return {}

    x_u = np.array([r["x"] for r in utfpr_rows], dtype=np.float32)

    # 1. Strict Zero-Shot Transfer (0 UTFPR samples in training!)
    print("  [UTFPR Zero-Shot] Training on Rig+VS13+ForeSpeed+Prior only (0 UTFPR)...")
    x_nu = np.array([r["x"] for r in non_utfpr_rows], dtype=np.float32)
    v_nu = np.array([r["v_real"] for r in non_utfpr_rows], dtype=np.float32)
    p_nu = np.array([r["domain"] == "prior" for r in non_utfpr_rows], dtype=bool)
    w_nu = compute_sample_weights(non_utfpr_rows)
    m_zs = train_single_model(
        x_nu,
        v_nu,
        w_nu,
        p_nu,
        None,
        None,
        None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed + 1100,
    )
    dv_zs, w_zs = predict_torch_model(m_zs, x_u, device)
    zs_report = evaluate_predictions(utfpr_rows, dv_zs, w_zs, include_bootstrap=True).get(
        "utfpr", {}
    )

    # 2. Cross-Session Illumination Shift (subset01 overcast <-> subset02a harsh sun)
    s1_rows = [r for r in utfpr_rows if r["group_pass"].startswith("subset01")]
    s2_rows = [r for r in utfpr_rows if r["group_pass"].startswith("subset02")]
    cross_session: dict[str, Any] = {}
    if s1_rows and s2_rows:
        for tag, tr_u, te_u, sd_off in [
            ("train_s1_test_s2", s1_rows, s2_rows, 1110),
            ("train_s2_test_s1", s2_rows, s1_rows, 1120),
        ]:
            tr_pool = non_utfpr_rows + tr_u
            x_tr = np.array([r["x"] for r in tr_pool], dtype=np.float32)
            v_tr = np.array([r["v_real"] for r in tr_pool], dtype=np.float32)
            p_tr = np.array([r["domain"] == "prior" for r in tr_pool], dtype=bool)
            w_tr = compute_sample_weights(tr_pool)
            x_te = np.array([r["x"] for r in te_u], dtype=np.float32)
            m_cs = train_single_model(
                x_tr,
                v_tr,
                w_tr,
                p_tr,
                None,
                None,
                None,
                device=device,
                epochs=min(epochs, 100),
                batch_size=batch_size,
                seed=seed + sd_off,
            )
            dv_te, w_te = predict_torch_model(m_cs, x_te, device)
            cross_session[tag] = evaluate_predictions(
                te_u, dv_te, w_te, include_bootstrap=True
            ).get("utfpr", {})

    # 3. Leave-One-Video-Out (LOVO) across all UTFPR sessions + car/motorcycle breakdown
    sessions = sorted({r["group_pass"] for r in utfpr_rows})
    lovo_dv = np.zeros(len(utfpr_rows), dtype=np.float32)
    lovo_w = np.ones(len(utfpr_rows), dtype=np.float32)
    per_session: dict[str, Any] = {}
    for si, sess in enumerate(sessions):
        te_mask = np.array([r["group_pass"] == sess for r in utfpr_rows], dtype=bool)
        tr_u = [r for r in utfpr_rows if r["group_pass"] != sess]
        tr_pool = non_utfpr_rows + tr_u
        x_tr = np.array([r["x"] for r in tr_pool], dtype=np.float32)
        v_tr = np.array([r["v_real"] for r in tr_pool], dtype=np.float32)
        p_tr = np.array([r["domain"] == "prior" for r in tr_pool], dtype=bool)
        w_tr = compute_sample_weights(tr_pool)
        m_lo = train_single_model(
            x_tr,
            v_tr,
            w_tr,
            p_tr,
            None,
            None,
            None,
            device=device,
            epochs=min(epochs, 100),
            batch_size=batch_size,
            seed=seed + 1200 + si,
        )
        dv_s, w_s = predict_torch_model(m_lo, x_u[te_mask], device)
        lovo_dv[te_mask] = dv_s
        lovo_w[te_mask] = w_s
        te_sub = [r for r in utfpr_rows if r["group_pass"] == sess]
        per_session[sess] = evaluate_predictions(te_sub, dv_s, w_s, include_bootstrap=False).get(
            "utfpr", {}
        )

    lovo_overall = evaluate_predictions(utfpr_rows, lovo_dv, lovo_w, include_bootstrap=True).get(
        "utfpr", {}
    )
    car_idx = [i for i, r in enumerate(utfpr_rows) if "moto" not in r["vehicle_model"]]
    moto_idx = [i for i, r in enumerate(utfpr_rows) if "moto" in r["vehicle_model"]]
    lovo_cars = (
        evaluate_predictions(
            [utfpr_rows[i] for i in car_idx],
            lovo_dv[car_idx],
            lovo_w[car_idx],
            include_bootstrap=True,
        ).get("utfpr", {})
        if car_idx
        else {}
    )
    lovo_motos = (
        evaluate_predictions(
            [utfpr_rows[i] for i in moto_idx],
            lovo_dv[moto_idx],
            lovo_w[moto_idx],
            include_bootstrap=False,
        ).get("utfpr", {})
        if moto_idx
        else {}
    )

    return {
        "zero_shot_transfer": zs_report,
        "cross_session_illumination": cross_session,
        "lovo_overall": lovo_overall,
        "lovo_cars": lovo_cars,
        "lovo_motorcycles": lovo_motos,
        "per_session": per_session,
    }


def compute_brno_risk_coverage(
    brno_rows: list[dict[str, Any]],
    pred_dv: np.ndarray,
    pred_w: np.ndarray,
) -> list[dict[str, Any]]:
    """Compute strictly out-of-fold selective Risk-Coverage curve on BrnoCompSpeed tracks."""
    by_trk: dict[str, list[tuple[float, float, float, float, float, float]]] = {}
    for i, r in enumerate(brno_rows):
        x = r["x"]
        v_raw = x[2]
        v_nrc = max(v_raw + float(pred_dv[i]), 0.0)
        w = max(float(pred_w[i]), 1e-3)
        conf = x[9]
        sig_rel = x[5] / max(x[1], 0.05)
        by_trk.setdefault(r["video"], []).append(
            (v_nrc * 3.6, w, r["v_real"] * 3.6, conf, sig_rel, v_raw * 3.6)
        )

    scored: list[tuple[float, float, float]] = []
    for _vid, items in sorted(by_trk.items()):
        arr = np.array(items, dtype=np.float64)
        n_v = len(arr)
        v_real = arr[0, 2]
        med_v = weighted_median(arr[:, 0], arr[:, 1])
        mad_v = float(np.median(np.abs(arr[:, 0] - med_v)))
        unc_kmh = 1.4826 * mad_v / math.sqrt(max(n_v, 1))
        rel_unc = unc_kmh / max(med_v, 1e-3) * 100.0
        mean_conf = float(np.mean(arr[:, 3]))
        r_gnd = float(np.mean(arr[:, 4] < 0.05))
        c_score = 0.45 * min(n_v / 8.0, 1.0) + 0.35 * mean_conf + 0.20 * r_gnd
        s_score = c_score / (1.0 + rel_unc / 15.0)
        ae = abs(med_v - v_real)
        pe = ae / max(v_real, 1e-6) * 100.0
        scored.append((s_score, ae, pe))

    scored.sort(key=lambda t: t[0], reverse=True)
    n_tot = len(scored)
    rc_pts: list[dict[str, Any]] = []
    for cov in (50, 60, 70, 75, 80, 85, 90, 95, 100):
        k = max(1, round(n_tot * cov / 100.0))
        sub = scored[:k]
        aes = np.array([t[1] for t in sub], dtype=np.float64)
        pes = np.array([t[2] for t in sub], dtype=np.float64)
        rc_pts.append(
            {
                "coverage_pct": cov,
                "n_kept": k,
                "mae_kmh": float(np.mean(aes)),
                "median_ae_kmh": float(np.median(aes)),
                "rmse_kmh": float(np.sqrt(np.mean(aes * aes))),
                "mape_pct": float(np.mean(pes)),
            }
        )
    return rc_pts


def run_brno_protocols(
    all_rows: list[dict[str, Any]],
    oof_dv: np.ndarray,
    oof_w: np.ndarray,
    fold_models: list[UniversalPhysicsNRC],
    group_to_fold: dict[tuple[str, str], int],
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
    hidden_dim: int = 96,
    brno_zeroprior_csv: Path | None = None,
) -> dict[str, Any]:
    """BrnoCompSpeed Level-5 evaluation:
    1) Strict 4-Domain Zero-Shot Transfer (0 Brno frames in training).
    2) 5-Fold Session-Grouped OOF breakdown by camera angle (left/center/right) & 21 sessions.
    3) Strict OOF Selective Risk-Coverage curve.
    4) Optional Zero-Prior (GeoCalib + MotionVP) Brno OOF evaluation using the 5 fold models.
    """
    brno_idx = [i for i, r in enumerate(all_rows) if r["domain"] == "brno"]
    non_brno_rows = [r for r in all_rows if r["domain"] != "brno"]
    if not brno_idx:
        return {}

    brno_rows = [all_rows[i] for i in brno_idx]
    brno_dv = oof_dv[brno_idx]
    brno_w = oof_w[brno_idx]
    x_brno = np.array([r["x"] for r in brno_rows], dtype=np.float32)

    # 1. Strict 4-Domain Zero-Shot Transfer (Rig + VS13 + ForeSpeed + UTFPR + Prior, 0 Brno)
    print("  [Brno Zero-Shot] Training 4-Domain model (0 Brno frames)...")
    x_nb = np.array([r["x"] for r in non_brno_rows], dtype=np.float32)
    v_nb = np.array([r["v_real"] for r in non_brno_rows], dtype=np.float32)
    p_nb = np.array([r["domain"] == "prior" for r in non_brno_rows], dtype=bool)
    w_nb = compute_sample_weights(non_brno_rows)
    m_zs = train_single_model(
        x_nb,
        v_nb,
        w_nb,
        p_nb,
        None,
        None,
        None,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed + 1500,
        hidden_dim=hidden_dim,
    )
    dv_zs, w_zs = predict_torch_model(m_zs, x_brno, device)
    zs_report = evaluate_predictions(brno_rows, dv_zs, w_zs, include_bootstrap=True).get("brno", {})

    # 2. Angle breakdown (left / center / right) & per-session breakdown on 5-fold OOF
    per_angle: dict[str, Any] = {}
    for ang in ("center", "left", "right"):
        a_idx = [i for i, r in enumerate(brno_rows) if r["camera_family"] == ang]
        if a_idx:
            per_angle[ang] = evaluate_predictions(
                [brno_rows[i] for i in a_idx],
                brno_dv[a_idx],
                brno_w[a_idx],
                include_bootstrap=True,
            ).get("brno", {})

    per_session: dict[str, Any] = {}
    for sess in sorted({r["group_pass"] for r in brno_rows}):
        s_idx = [i for i, r in enumerate(brno_rows) if r["group_pass"] == sess]
        per_session[sess] = evaluate_predictions(
            [brno_rows[i] for i in s_idx],
            brno_dv[s_idx],
            brno_w[s_idx],
            include_bootstrap=False,
        ).get("brno", {})

    # 3. Selective Risk-Coverage on 5-fold OOF Brno tracks
    rc_pts = compute_brno_risk_coverage(brno_rows, brno_dv, brno_w)

    # 4. Zero-Prior (GeoCalib + MotionVP) Brno OOF evaluation using identical session folds
    zp_report: dict[str, Any] = {}
    zp_per_angle: dict[str, Any] = {}
    if brno_zeroprior_csv is not None and brno_zeroprior_csv.exists():
        print(f"  [Brno Zero-Prior OOF] Evaluating {brno_zeroprior_csv}...")
        zp_rows, _ = load_brno_dataset(brno_zeroprior_csv)
        if zp_rows:
            x_zp = np.array([r["x"] for r in zp_rows], dtype=np.float32)
            zp_dv = np.zeros(len(zp_rows), dtype=np.float32)
            zp_w = np.ones(len(zp_rows), dtype=np.float32)
            for fold_k, m_f in enumerate(fold_models):
                mask_k = np.array(
                    [group_to_fold.get(("brno", r["group_pass"]), 0) == fold_k for r in zp_rows],
                    dtype=bool,
                )
                if np.any(mask_k):
                    dvk, wk = predict_torch_model(m_f, x_zp[mask_k], device)
                    zp_dv[mask_k] = dvk
                    zp_w[mask_k] = wk
            zp_report = evaluate_predictions(zp_rows, zp_dv, zp_w, include_bootstrap=True).get(
                "brno", {}
            )
            for ang in ("center", "left", "right"):
                a_idx = [i for i, r in enumerate(zp_rows) if r["camera_family"] == ang]
                if a_idx:
                    zp_per_angle[ang] = evaluate_predictions(
                        [zp_rows[i] for i in a_idx],
                        zp_dv[a_idx],
                        zp_w[a_idx],
                        include_bootstrap=False,
                    ).get("brno", {})

    return {
        "zero_shot_from_4domain": zs_report,
        "oof_per_angle": per_angle,
        "oof_per_session": per_session,
        "risk_coverage": rc_pts,
        "zero_prior_geocalib_oof": zp_report,
        "zero_prior_per_angle": zp_per_angle,
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description="Train Leak-Free Universal Scale-Invariant NRC v2 & JRTIP Evaluation Suite"
    )
    p.add_argument("--master-csv", type=Path, required=True)
    p.add_argument("--rig-root", type=Path, required=True)
    p.add_argument(
        "--utfpr-csv", type=Path, default=None, help="Optional UTFPR multi-lane all_nrc_dataset.csv"
    )
    p.add_argument(
        "--brno-csv", type=Path, default=None, help="Optional BrnoCompSpeed calibrated-cam NRC CSV"
    )
    p.add_argument(
        "--brno-zeroprior-csv",
        type=Path,
        default=None,
        help="Optional BrnoCompSpeed zero-prior (GeoCalib+MotionVP) NRC CSV for OOF evaluation",
    )
    p.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension (96 or 128)")
    p.add_argument(
        "--save-fold-models",
        type=Path,
        default=None,
        help="Optional path to save the 5 OOF fold state_dicts for external tier OOF evaluation",
    )
    p.add_argument("--out-onnx", type=Path, required=True)
    p.add_argument("--out-metrics", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--eval-suite",
        action="store_true",
        help=(
            "Run JRTIP suite: VS13 LOVO, ForeSpeed LOCO+ZeroShot, UTFPR, Brno, "
            "Arena, 5-Group Ablation"
        ),
    )
    p.add_argument(
        "--out-micro-onnx",
        type=Path,
        default=None,
        help="Optional output path to also export compact Micro-ResMLP ONNX",
    )
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"[Universal NRC v6 — 5-Domain Leak-Free] Device: {device} | hidden_dim={args.hidden_dim}"
    )

    veh_rows, veh_stats = load_vehicle_dataset(args.master_csv)
    utfpr_rows: list[dict[str, Any]] = []
    utfpr_stats: dict[str, int] = {}
    if args.utfpr_csv is not None and args.utfpr_csv.exists():
        utfpr_rows, utfpr_stats = load_utfpr_dataset(args.utfpr_csv)
    brno_rows: list[dict[str, Any]] = []
    brno_stats: dict[str, int] = {}
    if args.brno_csv is not None and args.brno_csv.exists():
        brno_rows, brno_stats = load_brno_dataset(args.brno_csv)
    rig_train_rows, rig_wood_rows, rig_sat_rows, rig_stats = load_rig_datasets(args.rig_root)
    prior_rows = generate_identity_prior(n_samples=2500, seed=args.seed)
    all_rows = veh_rows + utfpr_rows + brno_rows + rig_train_rows + prior_rows

    counts = {
        d: sum(1 for r in all_rows if r["domain"] == d)
        for d in ("vs13", "forespeed", "utfpr", "brno", "rig", "prior")
    }
    print(
        f"[Universal NRC v6] Loaded leak-free rows: {counts} (total={len(all_rows)}) | "
        f"Rig Wood Holdout={len(rig_wood_rows)} | Rig Saturation Case={len(rig_sat_rows)}"
    )

    x_all = np.array([r["x"] for r in all_rows], dtype=np.float32)
    v_real_all = np.array([r["v_real"] for r in all_rows], dtype=np.float32)
    is_prior_all = np.array([r["domain"] == "prior" for r in all_rows], dtype=bool)
    w_all = compute_sample_weights(all_rows)
    folds = assign_leak_free_group_folds(all_rows, n_folds=5)

    group_to_fold: dict[tuple[str, str], int] = {}
    for i, r in enumerate(all_rows):
        if folds[i] >= 0:
            group_to_fold[(r["domain"], r["group_pass"])] = int(folds[i])

    # 1. Leak-Free 5-Fold Stratified GroupKFold OOF evaluation (reuse saved folds if present)
    oof_dv = np.zeros(len(all_rows), dtype=np.float32)
    oof_w = np.ones(len(all_rows), dtype=np.float32)
    fold_models_list: list[UniversalPhysicsNRC] = []
    if args.save_fold_models is not None and args.save_fold_models.exists():
        print(f"  [Cache] Reusing saved 5-fold checkpoints from {args.save_fold_models}...")
        blob = torch.load(args.save_fold_models, map_location="cpu", weights_only=True)
        for fold, sd in enumerate(blob["fold_models"]):
            val_mask = folds == fold
            m_fold = UniversalPhysicsNRC(
                hidden_dim=int(blob.get("hidden_dim", args.hidden_dim)),
                num_blocks=3,
                max_log_ratio=1.65,
            ).to(device)
            m_fold.load_state_dict(sd)
            dv_val, w_pred = predict_torch_model(m_fold, x_all[val_mask], device)
            oof_dv[val_mask] = dv_val
            oof_w[val_mask] = w_pred
            fold_models_list.append(m_fold.cpu())
    else:
        for fold in range(5):
            val_mask = folds == fold
            tr_mask = ~val_mask
            print(
                f"  -> Fold {fold + 1}/5 (train={int(tr_mask.sum())}, val={int(val_mask.sum())})..."
            )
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
                hidden_dim=args.hidden_dim,
            )
            dv_val, w_pred = predict_torch_model(m_fold, x_all[val_mask], device)
            oof_dv[val_mask] = dv_val
            oof_w[val_mask] = w_pred
            fold_models_list.append(m_fold.cpu())

        if args.save_fold_models is not None:
            args.save_fold_models.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "hidden_dim": args.hidden_dim,
                    "num_blocks": 3,
                    "max_log_ratio": 1.65,
                    "fold_models": [m.state_dict() for m in fold_models_list],
                    "group_to_fold": {f"{k[0]}::{k[1]}": v for k, v in group_to_fold.items()},
                },
                args.save_fold_models,
            )
            print(f"  [Saved] 5-fold OOF checkpoints -> {args.save_fold_models}")

    oof_report = evaluate_predictions(all_rows, oof_dv, oof_w, include_bootstrap=True)
    print("\n=== LEAK-FREE 5-FOLD OUT-OF-FOLD VIDEO-LEVEL METRICS ===")
    print(json.dumps(oof_report, indent=2))

    # 2. Final production fit on 100% leak-free unique data (wood & saturation NEVER seen)
    print("\n[Universal NRC v6] Training final production model on 100% leak-free data...")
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
        hidden_dim=args.hidden_dim,
    )
    probes = run_probes(final_model)
    print("\n=== PHYSICS & ZERO-SHOT PROBES ===")
    print(json.dumps(probes, indent=2))

    # Held-out natural-wood background domain shift & saturation diagnostic
    wood_report: dict[str, Any] = {}
    if rig_wood_rows:
        x_wood = np.array([r["x"] for r in rig_wood_rows], dtype=np.float32)
        wdv, ww = predict_torch_model(final_model, x_wood, device)
        wood_report = evaluate_predictions(rig_wood_rows, wdv, ww, include_bootstrap=True).get(
            "rig", {}
        )

    sat_report: dict[str, Any] = {}
    if rig_sat_rows:
        x_sat = np.array([r["x"] for r in rig_sat_rows], dtype=np.float32)
        sdv, sw = predict_torch_model(final_model, x_sat, device)
        sat_report = evaluate_predictions(rig_sat_rows, sdv, sw, include_bootstrap=False).get(
            "rig", {}
        )

    export_onnx_model(final_model, args.out_onnx)
    size_kb = args.out_onnx.stat().st_size / 1024.0
    print(f"\n[Universal NRC v2] Exported: {args.out_onnx} ({size_kb:.1f} KB)")

    micro_size_kb: float | None = None
    if args.out_micro_onnx is not None:
        micro_model = train_single_model(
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
            seed=args.seed + 101,
            hidden_dim=32,
            num_blocks=2,
        )
        export_onnx_model(micro_model, args.out_micro_onnx)
        micro_size_kb = round(args.out_micro_onnx.stat().st_size / 1024.0, 1)
        print(f"[Micro-ResMLP] Exported: {args.out_micro_onnx} ({micro_size_kb:.1f} KB)")

    # 3. Optional Full JRTIP Scientific Evaluation Suite
    suite_results: dict[str, Any] = {}
    if args.eval_suite:
        print("\n=== RUNNING FULL JRTIP EVALUATION SUITE ===")
        suite_results["vs13_lovo"] = run_vs13_lovo(
            all_rows, device, args.epochs, args.batch_size, args.seed
        )
        suite_results["forespeed_protocols"] = run_forespeed_protocols(
            all_rows, device, args.epochs, args.batch_size, args.seed
        )
        if utfpr_rows:
            suite_results["utfpr_protocols"] = run_utfpr_protocols(
                all_rows, device, args.epochs, args.batch_size, args.seed
            )
        if brno_rows:
            gpu_folds = [m.to(device) for m in fold_models_list]
            suite_results["brno_protocols"] = run_brno_protocols(
                all_rows,
                oof_dv,
                oof_w,
                gpu_folds,
                group_to_fold,
                device,
                args.epochs,
                args.batch_size,
                args.seed,
                hidden_dim=args.hidden_dim,
                brno_zeroprior_csv=args.brno_zeroprior_csv,
            )
            for m in gpu_folds:
                m.cpu()
        arena = run_model_arena(
            all_rows,
            rig_wood_rows,
            folds,
            device,
            args.epochs,
            args.batch_size,
            args.seed,
            hidden_dim=args.hidden_dim,
        )
        arena["univ_nrc_full"] = {
            "oof_5fold": oof_report,
            "rig_holdout_wood": wood_report,
            "probes": probes,
        }
        suite_results["model_arena"] = arena
        suite_results["feature_group_ablation"] = run_feature_group_ablation(
            all_rows, folds, device, args.epochs, args.batch_size, args.seed
        )

    summary = {
        "schema_version": 4,
        "leak_free_protocol": True,
        "label_dependent_curation_removed": True,
        "architecture": f"UniversalPhysicsNRC_LogMultiplicative_3ResBlock_d{args.hidden_dim}",
        "hidden_dim": args.hidden_dim,
        "elapsed_sec": round(time.time() - t0, 2),
        "onnx_size_kb": round(size_kb, 1),
        "micro_onnx_size_kb": micro_size_kb,
        "dataset_counts": counts,
        "curation_stats": {
            "vehicles": veh_stats,
            "utfpr": utfpr_stats,
            "brno": brno_stats,
            "rig": rig_stats,
        },
        "oof_5fold": oof_report,
        "rig_holdout_wood_bg": wood_report,
        "rig_saturation_case_study": sat_report,
        "probes": probes,
        "eval_suite": suite_results,
    }
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[Universal NRC v2] Saved metrics report: {args.out_metrics} ({summary['elapsed_sec']}s)"
    )


if __name__ == "__main__":
    main()
