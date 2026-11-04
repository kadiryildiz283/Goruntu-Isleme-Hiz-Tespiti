"""Sözde etiket (pseudo-label) üretimi: kare başına geometrik temas pikseli ve ağırlık.

Girdi: ``Session`` (ölçümlü kamera + zemin + Rust öznitelik tablosu, isteğe bağlı altın etiketler).
Çıktı: ``Labels`` — kare başına hedef (du/h, dv/h), etiket ağırlığı ve etiket türü.

Etiket kademeleri:
    1. ``gold``     — ``gt_contacts.csv`` (elle/işaretle). Ağırlık 1.0.
    2. ``analytic`` — temiz karelerde silüet elipsinden geometrik temas noktası.
                      Ağırlık = kalite² · (1 - örtülme).
                      Kırpılmış veya maskesiz kare analitik etiket almaz.
    3. ``temporal`` — analitik etiket alamayan kareler, komşu güvenilir karelerin
                      zemin noktalarından
                      zamanda doğrusal interpolasyonla etiketlenir. Ağırlık boşluk uzadıkça azalır.
Zemin (pitch) ölçülmemişse analitik etiket üretilemez: Fail-Closed (LabelError).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from cpe.geometry import GeometryError, contact_pixel, project, ray_ground_intersection

if TYPE_CHECKING:
    from cpe.session import Session

FloatArray = npt.NDArray[np.float64]

KIND_NONE = 0
KIND_GOLD = 1
KIND_ANALYTIC = 2
KIND_TEMPORAL = 3


class LabelError(ValueError):
    """Etiket üretimi için gerekli ölçüm eksik olduğunda fırlatılır."""


@dataclass(frozen=True)
class LabelConfig:
    """Etiket üretim eşikleri."""

    min_quality: float = 0.80  # analitik etiket için en düşük mask_quality (IoU)
    max_occlusion: float = 0.15  # analitik etiket için en yüksek occlusion_ratio
    min_weight: float = 0.05  # bunun altındaki etiketler kullanılmaz
    max_gap_frames: int = 8  # zamansal interpolasyonda en uzun boşluk
    temporal_tau_frames: float = 4.0  # zamansal ağırlık sönüm sabiti
    temporal_base_weight: float = 0.5  # zamansal etiketin en yüksek ağırlığı


@dataclass(frozen=True)
class Labels:
    """Kare başına eğitim hedefleri (``Session.table`` satırlarıyla hizalı)."""

    target: FloatArray  # (N, 2) du/h, dv/h ; etiketsiz satırlarda NaN
    contact_px: FloatArray  # (N, 2) etiket temas pikseli ; etiketsizde NaN
    weight: FloatArray  # (N,) 0 = kullanılmaz
    kind: npt.NDArray[np.int64]  # KIND_* sabitleri


def build_labels(session: Session, cfg: LabelConfig | None = None) -> Labels:
    """Bir oturum için sözde etiketleri üretir.

    Raises:
        LabelError: zemin ölçümü (pitch) yoksa — temas noktası geometrisi tanımsızdır.
    """
    cfg = cfg or LabelConfig()
    if session.ground is None:
        raise LabelError(f"{session.name}: zemin (pitch) olmadan geometrik etiket üretilemez")
    t = session.table
    n_rows = len(t)
    normal = session.ground.normal()
    contact = np.full((n_rows, 2), np.nan)
    weight = np.zeros(n_rows)
    kind = np.zeros(n_rows, dtype=np.int64)

    quality = t.features[:, 8]
    occlusion = t.features[:, 10]

    # Kademe 1 + 2
    for i in range(n_rows):
        fid = int(t.frame_idx[i])
        if fid in session.gt_contacts:
            contact[i] = session.gt_contacts[fid]
            weight[i], kind[i] = 1.0, KIND_GOLD
            continue
        if (
            t.clipped[i]
            or not t.mask_ok[i]
            or quality[i] < cfg.min_quality
            or occlusion[i] > cfg.max_occlusion
        ):
            continue
        try:
            u, v = contact_pixel(
                (float(t.mask_center[i, 0]), float(t.mask_center[i, 1])),
                float(t.major_px[i]),
                session.camera,
                normal,
            )
        except GeometryError:
            continue
        contact[i] = (u, v)
        weight[i] = float(quality[i] ** 2 * (1.0 - occlusion[i]))
        kind[i] = KIND_ANALYTIC

    # Kademe 3: güvenilir komşulardan zemin düzleminde zamansal interpolasyon
    reliable = np.where(kind != KIND_NONE)[0]
    if reliable.size >= 2:
        h = session.ground.camera_height_mm
        ground_pts = {}
        for i in reliable:
            try:
                ground_pts[int(i)] = ray_ground_intersection(
                    float(contact[i, 0]), float(contact[i, 1]), session.camera, normal, h
                )
            except GeometryError:
                continue
        keys = sorted(ground_pts)
        frames = t.frame_idx
        for i in np.where(kind == KIND_NONE)[0]:
            left = [k for k in keys if frames[k] < frames[i]]
            right = [k for k in keys if frames[k] > frames[i]]
            if not left or not right:
                continue
            a, b = left[-1], right[0]
            gap = int(frames[b] - frames[a])
            if gap > cfg.max_gap_frames:
                continue
            s = float(frames[i] - frames[a]) / gap
            p = (1 - s) * ground_pts[a] + s * ground_pts[b]
            try:
                contact[i] = project(p, session.camera)
            except GeometryError:
                continue
            dist = min(frames[i] - frames[a], frames[b] - frames[i])
            weight[i] = cfg.temporal_base_weight * math.exp(-float(dist) / cfg.temporal_tau_frames)
            kind[i] = KIND_TEMPORAL

    weight[weight < cfg.min_weight] = 0.0
    kind[weight == 0.0] = KIND_NONE
    contact[kind == KIND_NONE] = np.nan

    h_box = t.bbox[:, 3]
    target = (contact - t.baseline) / h_box[:, None]
    return Labels(target=target, contact_px=contact, weight=weight, kind=kind)
