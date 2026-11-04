"""Sentetik oturum üreteci (yalnızca altyapı testleri için).

Girdi: kamera, zemin, top yarıçapı, kare sayısı, tohum.
Çıktı: ``session.json`` + ``cpe_features.csv`` (Rust sütun düzeninde) içeren bir oturum klasörü.

UYARI: Buradaki öznitelikler Rust'ın görüntüden hesapladığı öznitelikler DEĞİLDİR;
analitik silüetten
türetilmiş yaklaşık değerlerdir. Yalnızca eğitim/dışa aktarım boru hattının uçtan uca çalıştığını
sınamak içindir; buradan elde edilen bir model gerçek veride kullanılamaz.
"""

from __future__ import annotations

import csv
import json
import math
from typing import TYPE_CHECKING

import numpy as np

from cpe.contract import FEATURE_NAMES, FEATURE_VERSION
from cpe.geometry import moment_ellipse, ray_ground_intersection, sphere_silhouette
from cpe.session import Camera, Ground

if TYPE_CHECKING:
    from pathlib import Path

HEADER = [
    "frame_idx", "timestamp_sec", "feature_version", "img_w", "img_h",
    "bbox_x", "bbox_y", "bbox_w", "bbox_h", "clipped", "mask_ok",
    "mask_cx_px", "mask_cy_px", "major_px", "minor_px", "angle_rad", "mask_area",
    "baseline_u", "baseline_v", *FEATURE_NAMES,
]  # fmt: skip


def write_synthetic_session(
    out_dir: Path,
    n_frames: int = 400,
    img_w: int = 478,
    img_h: int = 850,
    camera: Camera | None = None,
    ground: Ground | None = None,
    radius_mm: float = 42.5,
    seed: int = 0,
) -> Path:
    """Zeminde yuvarlanan bir topun sentetik oturumunu yazar.

    Returns:
        Oturum klasörü yolu.
    """
    rng = np.random.default_rng(seed)
    camera = camera or Camera(480.0, 480.0, img_w / 2, img_h / 2, True)
    ground = ground or Ground(300.0, 55.0, True)
    n = ground.normal()
    out_dir.mkdir(parents=True, exist_ok=True)
    session = {
        "ball_diameter_mm": {"value": 2 * radius_mm, "source": "measured"},
        "camera": {
            k: {"value": getattr(camera, k), "source": "measured"} for k in ("fx", "fy", "cx", "cy")
        },
        "ground": {
            "camera_height_mm": {"value": ground.camera_height_mm, "source": "measured"},
            "pitch_deg": {"value": ground.pitch_deg, "source": "measured"},
        },
        "cpe_model": None,
    }
    (out_dir / "session.json").write_text(json.dumps(session, indent=2))
    rows = []
    for i in range(n_frames):
        t = i / 30.0
        # Görüntüde birkaç gidiş-dönüş yapan temas pikseli yolu
        u_c = img_w / 2 + 0.3 * img_w * math.sin(0.7 * t)
        v_c = 0.45 * img_h + 0.3 * img_h * (0.5 + 0.5 * math.sin(0.43 * t))
        contact = ray_ground_intersection(u_c, v_c, camera, n, ground.camera_height_mm)
        center = contact - radius_mm * n
        sil = sphere_silhouette(center, radius_mm, camera, 720)
        (mx, my), major, minor = moment_ellipse(sil)
        x0, y0 = sil.min(axis=0)
        x1, y1 = sil.max(axis=0)
        # YOLO kutusu benzeri gürültü: alt kenar gölge nedeniyle birkaç piksel aşağıda
        bx, by = x0 + rng.normal(0, 1), y0 + rng.normal(0, 1)
        bw, bh = (x1 - x0) + rng.normal(0, 1.5), (y1 - y0) + abs(rng.normal(3, 1.5))
        quality = float(np.clip(rng.normal(0.93, 0.03), 0.0, 1.0))
        occ = float(np.clip(abs(rng.normal(0.03, 0.02)), 0.0, 1.0))
        norm = max(img_w, img_h)
        vec = [
            (bx + bw / 2) / img_w, (by + bh / 2) / img_h, bw / img_w, bh / img_h,
            mx / img_w, my / img_h, major / norm, minor / norm, quality, 0.9, occ, 0.8,
        ]  # fmt: skip
        rows.append([
            i, f"{t:.4f}", FEATURE_VERSION, img_w, img_h, int(bx), int(by), round(bw), round(bh),
            "false", "true", mx, my, major, minor, 0.0, math.pi / 4 * major * minor,
            int(bx) + round(bw) / 2, int(by) + round(bh), *vec,
        ])  # fmt: skip
    with (out_dir / "cpe_features.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    return out_dir
