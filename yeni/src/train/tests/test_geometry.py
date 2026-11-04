"""Küre silüeti geometrisinin sentetik kürelerle doğrulanması.

Girdi: bilinen 3B küre merkezleri, yarıçap, kamera ve zemin normali.
Çıktı: test sonucu — silüetten bulunan temas pikseli gerçek izdüşümle eşleşmeli.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from cpe.geometry import (
    GeometryError,
    contact_pixel,
    moment_ellipse,
    project,
    ray_ground_intersection,
    sphere_from_ellipse,
    sphere_silhouette,
)
from cpe.session import Camera, Ground

CAM = Camera(fx=480.0, fy=480.0, cx=239.0, cy=425.0, measured=True)


@pytest.mark.parametrize(
    "center",
    [(0.0, 0.0, 500.0), (-60.0, 90.0, 350.0), (40.0, 150.0, 260.0), (-110.0, -40.0, 600.0)],
)
def test_sphere_direction_recovered(center: tuple[float, float, float]) -> None:
    """Silüet momentlerinden küre merkez yönü ve açısal yarıçap geri bulunmalı."""
    c = np.array(center)
    r = 42.5
    (ex, ey), major, _ = moment_ellipse(sphere_silhouette(c, r, CAM, 2000))
    d, alpha = sphere_from_ellipse((ex, ey), major, CAM)
    true_d = c / np.linalg.norm(c)
    assert math.degrees(math.acos(min(1.0, float(d @ true_d)))) < 0.05
    assert abs(alpha - math.asin(r / np.linalg.norm(c))) < 1e-3


@pytest.mark.parametrize("pitch", [20.0, 45.0, 62.8])
def test_contact_pixel_matches_projection(pitch: float) -> None:
    """Temas pikseli π(C + R n) ile 0.2 px içinde eşleşmeli ve top çapından bağımsız olmalı."""
    ground = Ground(camera_height_mm=300.0, pitch_deg=pitch, measured=True)
    n = ground.normal()
    r = 42.5
    contact_world = ray_ground_intersection(250.0, 600.0, CAM, n, ground.camera_height_mm)
    center = contact_world - r * n
    (ex, ey), major, _ = moment_ellipse(sphere_silhouette(center, r, CAM, 2000))
    u, v = contact_pixel((ex, ey), major, CAM, n)
    assert abs(u - 250.0) < 0.2 and abs(v - 600.0) < 0.2
    # Çap ölçeklenince (her şey 2x) temas pikseli değişmemeli
    (ex2, ey2), major2, _ = moment_ellipse(sphere_silhouette(2 * center, 2 * r, CAM, 2000))
    u2, v2 = contact_pixel((ex2, ey2), major2, CAM, n)
    assert abs(u2 - u) < 1e-6 and abs(v2 - v) < 1e-6


def test_bbox_bottom_is_biased_under_pitch() -> None:
    """Eğik bakışta silüetin alt kenarı temas noktasının belirgin altındadır (CPE gerekçesi)."""
    ground = Ground(300.0, 60.0, True)
    n = ground.normal()
    r = 42.5
    center = ray_ground_intersection(239.0, 650.0, CAM, n, 300.0) - r * n
    sil = sphere_silhouette(center, r, CAM, 2000)
    bottom = float(sil[:, 1].max())
    _, v_contact = project(center + r * n, CAM)
    assert bottom - v_contact > 10.0


def test_degenerate_inputs_rejected() -> None:
    """Geçersiz eksen ve ufuk üstü ışın hata vermeli (Fail-Closed)."""
    with pytest.raises(GeometryError):
        sphere_from_ellipse((200.0, 300.0), 0.0, CAM)
    with pytest.raises(GeometryError):
        ray_ground_intersection(239.0, 0.0, CAM, Ground(300.0, 0.0, True).normal(), 300.0)
