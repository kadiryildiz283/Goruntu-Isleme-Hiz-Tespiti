"""Küre silüeti geometrisi: silüet elipsinden küre merkezi yönü ve zemin temas pikseli.

Girdi: silüet elipsi (merkez piksel, büyük eksen tam uzunluğu), kamera iç parametreleri,
zemin normali.
    Örnek: center=(290.9, 451.8), major_px=162.4, Camera(fx=375.2, ...), n=(0, cos p, sin p)
Çıktı: temas pikseli (u, v) — top merkezinin tam altındaki zemin noktasının görüntüsü.

Matematik (kamera çerçevesi: x sağ, y aşağı, z ileri; normalize görüntü düzlemi z=1):
    Küreye teğet ışınlar, ekseni d olan yarı açısı α olan bir koni oluşturur. Optik eksen ile d'nin
    oluşturduğu düzlemde uç ışınlar θ-α ve θ+α açılarındadır; görüntüde radyal uzaklıkları
    ρ1 = tan(θ-α), ρ2 = tan(θ+α). Silüetin büyük ekseni radyal doğrultudadır, bu yüzden
    θ = (atan ρ1 + atan ρ2)/2, α = (atan ρ2 - atan ρ1)/2. Merkez C = d·R/sin α.
    Temas noktası P = C + R·n  =>  piksel = π(P).
    R sadeleşir: temas pikseli top çapından bağımsızdır.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from cpe.session import Camera

FloatArray = npt.NDArray[np.float64]


class GeometryError(ValueError):
    """Geometrik olarak tanımsız durumlarda (dejenere elips, ufuk üstü ışın) fırlatılır."""


def sphere_from_ellipse(
    center_px: tuple[float, float], major_px: float, camera: Camera
) -> tuple[FloatArray, float]:
    """Silüet elipsinden küre merkezinin birim yön vektörünü ve açısal yarıçapını hesaplar.

    Args:
        center_px: elips merkezi (u, v) piksel.
        major_px: büyük eksen tam uzunluğu (piksel).
        camera: iç parametreler.

    Returns:
        (d, alpha): d birim merkez yönü (3,), alpha açısal yarıçap (radyan).

    Raises:
        GeometryError: eksen uzunluğu pozitif değilse veya açılar tanımsızsa.
    """
    if not (major_px > 0 and math.isfinite(major_px)):
        raise GeometryError("büyük eksen pozitif ve sonlu olmalıdır")
    f_mean = 0.5 * (camera.fx + camera.fy)
    ex = (center_px[0] - camera.cx) / camera.fx
    ey = (center_px[1] - camera.cy) / camera.fy
    rho_c = math.hypot(ex, ey)
    a_n = 0.5 * major_px / f_mean
    if rho_c < 1e-9:
        alpha = math.atan(a_n)
        return np.array([0.0, 0.0, 1.0]), alpha
    rx, ry = ex / rho_c, ey / rho_c
    phi1 = math.atan(rho_c - a_n)
    phi2 = math.atan(rho_c + a_n)
    theta = 0.5 * (phi1 + phi2)
    alpha = 0.5 * (phi2 - phi1)
    if not 0 < alpha < math.pi / 2:
        raise GeometryError(f"açısal yarıçap tanımsız: {alpha}")
    d = np.array([math.sin(theta) * rx, math.sin(theta) * ry, math.cos(theta)])
    return d, alpha


def project(point: FloatArray, camera: Camera) -> tuple[float, float]:
    """Kamera çerçevesindeki 3B noktayı piksele izdüşürür.

    Raises:
        GeometryError: nokta kameranın arkasındaysa (z ≤ 0).
    """
    if point[2] <= 1e-9:
        raise GeometryError("nokta kameranın arkasında")
    return (
        float(camera.fx * point[0] / point[2] + camera.cx),
        float(camera.fy * point[1] / point[2] + camera.cy),
    )


def contact_pixel(
    center_px: tuple[float, float], major_px: float, camera: Camera, normal: FloatArray
) -> tuple[float, float]:
    """Silüet elipsinden geometrik zemin temas pikselini hesaplar (top çapından bağımsız).

    Args:
        center_px: elips merkezi (piksel).
        major_px: büyük eksen tam uzunluğu (piksel).
        camera: iç parametreler.
        normal: zemine doğru birim normal (kamera çerçevesi).

    Returns:
        (u, v) temas pikseli.
    """
    d, alpha = sphere_from_ellipse(center_px, major_px, camera)
    center_unit_r = d / math.sin(alpha)  # R = 1 biriminde merkez
    return project(center_unit_r + normal, camera)


def ray_ground_intersection(
    u: float, v: float, camera: Camera, normal: FloatArray, height_mm: float
) -> FloatArray:
    """Pikselden zemine ışın atar (``n · P = h``) ve 3B kesişim noktasını döner (mm).

    Raises:
        GeometryError: ışın zeminle kesişmiyorsa (ufuk üstü).
    """
    ray = np.array([(u - camera.cx) / camera.fx, (v - camera.cy) / camera.fy, 1.0])
    denom = float(ray @ normal)
    if denom <= 1e-9:
        raise GeometryError("ışın ufuk çizgisinde veya üstünde")
    return ray * (height_mm / denom)


def sphere_silhouette(
    center_mm: FloatArray, radius_mm: float, camera: Camera, n_points: int = 360
) -> FloatArray:
    """Bir kürenin görüntüdeki silüet sınır noktalarını üretir (test ve sentetik veri için).

    Returns:
        (n_points, 2) piksel koordinatları.
    """
    dist = float(np.linalg.norm(center_mm))
    if dist <= radius_mm:
        raise GeometryError("kamera kürenin içinde")
    d = center_mm / dist
    alpha = math.asin(radius_mm / dist)
    helper = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    t = np.linspace(0.0, 2 * math.pi, n_points, endpoint=False)
    rays = math.cos(alpha) * d[None, :] + math.sin(alpha) * (
        np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    )
    return np.stack(
        [
            camera.fx * rays[:, 0] / rays[:, 2] + camera.cx,
            camera.fy * rays[:, 1] / rays[:, 2] + camera.cy,
        ],
        axis=1,
    )


def moment_ellipse(points: FloatArray) -> tuple[tuple[float, float], float, float]:
    """Kapalı bir sınır poligonunun içini doldurup Rust ile aynı moment yöntemiyle elips çıkarır.

    Rust ``extract_features`` dolu maskenin ikinci momentlerinden ``eksen = 4·sqrt(λ)`` hesaplar.
    Burada poligonun alan momentleri (Green teoremi) kullanılır; sonuç aynı tanımdır.

    Returns:
        ((cx, cy), major, minor) piksel.
    """
    x, y = points[:, 0], points[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    area = 0.5 * cross.sum()
    cx = ((x + xn) * cross).sum() / (6 * area)
    cy = ((y + yn) * cross).sum() / (6 * area)
    sxx = ((x**2 + x * xn + xn**2) * cross).sum() / (12 * area) - cx**2
    syy = ((y**2 + y * yn + yn**2) * cross).sum() / (12 * area) - cy**2
    sxy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cross).sum() / (24 * area) - cx * cy
    tr, det = sxx + syy, sxx * syy - sxy**2
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    return (
        (float(cx), float(cy)),
        4 * math.sqrt(tr / 2 + disc),
        4 * math.sqrt(max(tr / 2 - disc, 0.0)),
    )
