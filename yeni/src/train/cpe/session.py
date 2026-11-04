"""Oturum (session.json) ve Rust öznitelik CSV'si okuyucu.

Girdi:
    session.json — Rust ``src/scene.rs`` ile aynı şema. Örnek::

        {
            "ball_diameter_mm": {"value": 85.0, "source": "measured"},
            "camera": {"fx": {...}, "fy": {...}, "cx": {...}, "cy": {...}} | {"hfov_deg": {...}},
            "ground": {"camera_height_mm": {...}, "pitch_deg": {...}} | null,
        }

    cpe_features.csv — Rust ``src/pipeline/mod.rs::features_csv`` çıktısı.
Çıktı: ``Session`` (kamera, zemin, top çapı, öznitelik tablosu) veri sınıfı.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from cpe.contract import FEATURE_NAMES, FEATURE_VERSION

if TYPE_CHECKING:
    from pathlib import Path

FloatArray = npt.NDArray[np.float64]


class SessionError(ValueError):
    """Oturum dosyası veya öznitelik tablosu sözleşmeye uymadığında fırlatılır."""


@dataclass(frozen=True)
class SceneValue:
    """Kaynağı etiketlenmiş tek bir ölçüm değeri."""

    value: float
    measured: bool


@dataclass(frozen=True)
class Camera:
    """Pinhole iç parametreleri (piksel)."""

    fx: float
    fy: float
    cx: float
    cy: float
    measured: bool


@dataclass(frozen=True)
class Ground:
    """Zemin düzlemi: kamera merkezinin zemine dik yüksekliği (mm) ve aşağı bakış açısı (derece).

    Düzlem kamera koordinatlarında ``n · P = h``; ``n = (0, cos p, sin p)``
    (Rust GroundPlane ile aynı).
    """

    camera_height_mm: float
    pitch_deg: float
    measured: bool

    def normal(self) -> FloatArray:
        """Zemine doğru birim normal vektörünü döner."""
        p = math.radians(self.pitch_deg)
        return np.array([0.0, math.cos(p), math.sin(p)], dtype=np.float64)


@dataclass(frozen=True)
class FeatureTable:
    """Rust'ın dışa aktardığı kare başına öznitelikler (yalnız öznitelikli tespit kareleri)."""

    frame_idx: npt.NDArray[np.int64]
    timestamp_sec: FloatArray
    img_w: int
    img_h: int
    bbox: FloatArray  # (N, 4) x, y, w, h
    clipped: npt.NDArray[np.bool_]
    mask_ok: npt.NDArray[np.bool_]
    mask_center: FloatArray  # (N, 2) piksel
    major_px: FloatArray
    minor_px: FloatArray
    angle_rad: FloatArray
    baseline: FloatArray  # (N, 2) kutunun alt-ortası (u, v)
    features: FloatArray  # (N, 12) FEATURE_NAMES sırasıyla

    def __len__(self) -> int:
        return int(self.frame_idx.shape[0])


@dataclass(frozen=True)
class Session:
    """Bir ölçümlü videonun tüm eğitim girdileri."""

    name: str
    ball_diameter_mm: SceneValue
    camera: Camera
    ground: Ground | None
    table: FeatureTable
    gt_contacts: dict[int, tuple[float, float]]
    features_path: Path

    @property
    def fully_measured(self) -> bool:
        """Tüm sahne değerleri ölçülmüş mü (varsayım yok mu)."""
        flags = [self.ball_diameter_mm.measured, self.camera.measured]
        if self.ground is not None:
            flags.append(self.ground.measured)
        return all(flags)


def _value(parent: dict[str, object], key: str) -> SceneValue:
    """``{"value": x, "source": "measured"|"assumed"}`` alanını okur.

    Raises:
        SessionError: alan eksik, değer sonlu değil veya kaynak etiketi geçersizse.
    """
    obj = parent.get(key)
    if not isinstance(obj, dict):
        raise SessionError(f"session: '{key}' alanı zorunludur")
    value = obj.get("value")
    source = obj.get("source")
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SessionError(f"session: '{key}.value' sonlu bir sayı olmalıdır")
    if source not in ("measured", "assumed"):
        raise SessionError(f"session: '{key}.source' 'measured' veya 'assumed' olmalıdır")
    return SceneValue(float(value), source == "measured")


def parse_scene(
    root: dict[str, object], img_w: int, img_h: int
) -> tuple[SceneValue, Camera, Ground | None]:
    """session.json kökünden top çapı, kamera ve zemini ayrıştırır.

    Kurallar Rust ``SceneConfig`` ile aynıdır.

    Args:
        root: ayrıştırılmış JSON.
        img_w: görüntü genişliği (HFOV'dan fx türetmek için).
        img_h: görüntü yüksekliği.

    Returns:
        (top çapı, kamera, zemin veya None)

    Raises:
        SessionError: zorunlu alan eksik veya değer geçersizse.
    """
    diameter = _value(root, "ball_diameter_mm")
    if diameter.value <= 0:
        raise SessionError("session: 'ball_diameter_mm' pozitif olmalıdır")
    cam = root.get("camera")
    if not isinstance(cam, dict):
        raise SessionError("session: 'camera' alanı zorunludur")
    if "hfov_deg" in cam:
        hfov = _value(cam, "hfov_deg")
        if not 0 < hfov.value < 180:
            raise SessionError("session: 'camera.hfov_deg' 0-180 arasında olmalıdır")
        fx = (img_w / 2.0) / math.tan(math.radians(hfov.value) / 2.0)
        camera = Camera(fx, fx, img_w / 2.0, img_h / 2.0, hfov.measured)
    else:
        vals = [_value(cam, k) for k in ("fx", "fy", "cx", "cy")]
        if vals[0].value <= 0 or vals[1].value <= 0:
            raise SessionError("session: fx ve fy pozitif olmalıdır")
        camera = Camera(*(v.value for v in vals), all(v.measured for v in vals))
    g = root.get("ground")
    ground: Ground | None = None
    if isinstance(g, dict):
        h = _value(g, "camera_height_mm")
        p = _value(g, "pitch_deg")
        if h.value <= 0 or not -90 < p.value < 90:
            raise SessionError("session: zemin yüksekliği pozitif, pitch -90..90 olmalıdır")
        ground = Ground(h.value, p.value, h.measured and p.measured)
    elif g is not None:
        raise SessionError("session: 'ground' null veya nesne olmalıdır")
    return diameter, camera, ground


def load_feature_table(path: Path) -> FeatureTable:
    """Rust ``cpe_features.csv`` dosyasını okur ve sözleşmeyi doğrular.

    Raises:
        SessionError: sütun eksikse, öznitelik sürümü uyuşmuyorsa veya tablo boşsa.
    """
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SessionError(f"{path}: öznitelik tablosu boş")
    missing = [n for n in FEATURE_NAMES if n not in rows[0]]
    if missing:
        raise SessionError(f"{path}: eksik öznitelik sütunları {missing}")
    versions = {int(r["feature_version"]) for r in rows}
    if versions != {FEATURE_VERSION}:
        raise SessionError(f"{path}: öznitelik sürümü {versions}, beklenen {FEATURE_VERSION}")

    def col(name: str) -> FloatArray:
        return np.array([float(r[name]) for r in rows], dtype=np.float64)

    def flag(name: str) -> npt.NDArray[np.bool_]:
        return np.array([r[name] == "true" for r in rows], dtype=bool)

    feats = np.stack([col(n) for n in FEATURE_NAMES], axis=1)
    if not np.all(np.isfinite(feats)):
        raise SessionError(f"{path}: sonlu olmayan öznitelik değeri")
    return FeatureTable(
        frame_idx=np.array([int(r["frame_idx"]) for r in rows], dtype=np.int64),
        timestamp_sec=col("timestamp_sec"),
        img_w=int(rows[0]["img_w"]),
        img_h=int(rows[0]["img_h"]),
        bbox=np.stack([col("bbox_x"), col("bbox_y"), col("bbox_w"), col("bbox_h")], axis=1),
        clipped=flag("clipped"),
        mask_ok=flag("mask_ok"),
        mask_center=np.stack([col("mask_cx_px"), col("mask_cy_px")], axis=1),
        major_px=col("major_px"),
        minor_px=col("minor_px"),
        angle_rad=col("angle_rad"),
        baseline=np.stack([col("baseline_u"), col("baseline_v")], axis=1),
        features=feats,
    )


def load_gt_contacts(path: Path) -> dict[int, tuple[float, float]]:
    """İsteğe bağlı altın etiket dosyasını (``frame_idx,u,v``) okur."""
    if not path.exists():
        return {}
    with path.open(newline="") as fh:
        return {int(r["frame_idx"]): (float(r["u"]), float(r["v"])) for r in csv.DictReader(fh)}


def load_session(data_dir: Path) -> Session:
    """Bir oturum klasörünü yükler: ``session.json`` + ``cpe_features.csv`` (+ ``gt_contacts.csv``).

    Raises:
        SessionError: dosyalar eksik veya sözleşmeye aykırıysa.
    """
    session_path = data_dir / "session.json"
    features_path = data_dir / "cpe_features.csv"
    for p in (session_path, features_path):
        if not p.exists():
            raise SessionError(f"eksik dosya: {p}")
    table = load_feature_table(features_path)
    root = json.loads(session_path.read_text())
    if not isinstance(root, dict):
        raise SessionError(f"{session_path}: kök bir JSON nesnesi olmalıdır")
    diameter, camera, ground = parse_scene(root, table.img_w, table.img_h)
    return Session(
        name=data_dir.name,
        ball_diameter_mm=diameter,
        camera=camera,
        ground=ground,
        table=table,
        gt_contacts=load_gt_contacts(data_dir / "gt_contacts.csv"),
        features_path=features_path,
    )
