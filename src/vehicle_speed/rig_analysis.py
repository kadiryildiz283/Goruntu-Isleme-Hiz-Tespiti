"""Overhead linear-rail test-rig detection, CAD calibration, pass segmentation, and 3D speed.

Integrates directly with the core ``vehicle_speed`` optical geometry, calibration,
3D Kalman filtering, and tracking modules to evaluate monocular speed estimation (mm/s)
on the ESP32 T8-leadscrew experimental test bench.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
from scipy.signal import savgol_filter

from vehicle_speed.calibration import CameraIntrinsics, create_intrinsics_from_hfov
from vehicle_speed.detector import Detection
from vehicle_speed.filters.kalman import KalmanFilter3D
from vehicle_speed.geometry import estimate_depth, project_3d
from vehicle_speed.tracking import SpeedTracker

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

# ============================================================================
# Fiziksel Düzenek Sabitleri (generate_all_models.py CAD modelinden)
# ============================================================================

# İki 12 mm krom lineer mil arasındaki eksen mesafesi (mm)
CAD_ROD_SPACING_MM: float = 70.0

# Sarı ponpon merkezinin krom mil eksenine göre kameraya yakınlık farkı (mm)
# (Taşıyıcı üst yüzeyi +16 mm, ponpon oturma yüksekliği +13 mm = 29 mm)
CAD_POMPON_HEIGHT_OFFSET_MM: float = 29.0

# Samsung 4K dikey kayıt (2160 px kısa kenar) için varsayılan yatay görüş açısı (derece)
DEFAULT_RIG_HFOV_DEG: float = 69.5

# Çift derinlik doğrulaması (Z_pinhole) için sarı ponpon eşdeğer fiziksel çapı (mm)
DEFAULT_POMPON_DIAMETER_MM: float = 64.0

# Yedek mil aralığı ölçümü (otomatik kenar tespiti başarısız olursa fail-safe)
FALLBACK_ROD_SPACING_PX: float = 158.0
FALLBACK_RAIL_ANGLE_DEG: float = 1.876

PassDirection = Literal["gidis", "gelis"]


@dataclass(frozen=True)
class RigCalibration:
    """Üstten bakan doğrusal ray düzeneği için optik ve geometrik kalibrasyon sözleşmesi.

    Attributes:
        intrinsics: Pinhole kamera iç parametreleri.
        rod_spacing_px: Görüntüdeki üst-alt krom mil eksen aralığı (piksel).
        rail_angle_rad: Rayın görüntü yatay eksenine göre eğim açısı (radyan).
        z_rod_mm: Kameranın krom mil düzlemine uzaklığı (mm).
        z_plane_mm: Kameranın hedef (ponpon) hareket düzlemine uzaklığı (mm).
        scale_px_per_mm: Hedef hareket düzlemindeki metrik ölçek (piksel/mm).
        pompon_diameter_mm: Çift derinlik doğrulaması için hedef çapı (mm).
        calibration_source: Kalibrasyonun kaynağı ('cad_auto_rail' veya 'cad_fallback_rail').
    """

    intrinsics: CameraIntrinsics
    rod_spacing_px: float
    rail_angle_rad: float
    z_rod_mm: float
    z_plane_mm: float
    scale_px_per_mm: float
    pompon_diameter_mm: float
    calibration_source: str


@dataclass(frozen=True)
class PomponObservation:
    """Tek bir video karesindeki ponpon tespiti ve alan/çap ölçümü."""

    frame_idx: int
    timestamp_sec: float
    detection: Detection | None
    eq_diam_px: float
    area_px: float


@dataclass(frozen=True)
class RigFrameRecord:
    """Kare başına 3B konum, çift derinlik ve hız kestirimi kaydı."""

    frame_idx: int
    timestamp_sec: float
    detected: bool
    cx: float
    cy: float
    box_x: int
    box_y: int
    box_w: int
    box_h: int
    eq_diam_px: float
    s_mm: float
    x_mm: float
    y_mm: float
    z_mm: float
    z_pinhole_mm: float | None
    z_plane_mm: float
    discrepancy_pct: float
    v_raw_mm_s: float
    v_kalman_mm_s: float
    vx_mm_s: float
    vy_mm_s: float
    vz_mm_s: float
    is_stationary: bool
    pass_label: str = ""


@dataclass(frozen=True)
class PassSegment:
    """Otomatik ayrıştırılmış tek yönlü gidiş veya geliş hareketi özeti."""

    pass_index: int
    label: str
    direction: PassDirection
    start_frame: int
    end_frame: int
    start_sec: float
    end_sec: float
    duration_sec: float
    distance_mm: float
    plateau_speed_mm_s: float
    raw_plateau_speed_mm_s: float
    avg_speed_mm_s: float
    max_speed_mm_s: float
    expected_speed_mm_s: float | None
    error_pct: float | None
    is_full_stroke: bool


def detect_pompon_lab(
    frame: np.ndarray,
    roi_y: tuple[int, int] = (70, 540),
    min_area_px: float = 3000.0,
    max_area_px: float = 65000.0,
) -> tuple[Detection | None, float, float]:
    """CIE-LAB renk uzayında sarı-yeşil ponpon hedefini tespit eder.

    Hem siyah arka planlı hem de ahşap tahta arka planlı görüntülerde el ve tahta
    rengini dışlayarak yüksek kararlılıkta alt-piksel merkez (moment) hesaplar.

    Args:
        frame: BGR formatında OpenCV görüntü matrisi.
        roi_y: Düşey ilgi alanı (y_min, y_max).
        min_area_px: Geçerli hedef için asgari piksel alanı.
        max_area_px: Geçerli hedef için azami piksel alanı.

    Returns:
        tuple[Detection | None, float, float]: (Detection veya None, eşdeğer çap px, alan px²).
    """
    img_h, img_w = frame.shape[:2]
    y0 = max(0, min(roi_y[0], img_h - 1))
    y1 = max(y0 + 1, min(roi_y[1], img_h))
    roi = frame[y0:y1, :]

    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    # Sarı-yeşil ponpon imzası: yüksek parlaklık, düşük A (yeşilimsi), yüksek B (sarımsı)
    lower = np.array([166, 0, 141], dtype=np.uint8)
    upper = np.array([255, 122, 255], dtype=np.uint8)
    mask: np.ndarray = cv2.inRange(lab, lower, upper)

    k_open = np.ones((7, 7), dtype=np.uint8)
    k_close = np.ones((9, 9), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0, 0.0

    best_cnt = None
    best_area = 0.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_px or area > max_area_px:
            continue
        _x, _y, w, h = cv2.boundingRect(cnt)
        if w <= 0 or h <= 0:
            continue
        ar = w / float(h)
        if not (0.45 <= ar <= 2.2):
            continue
        if area > best_area:
            best_area = area
            best_cnt = cnt

    if best_cnt is None:
        return None, 0.0, 0.0

    x, y_local, w, h = cv2.boundingRect(best_cnt)
    y_abs = y_local + y0
    moments = cv2.moments(best_cnt)
    if moments["m00"] > 0.0:
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"]) + float(y0)
    else:
        cx = float(x) + (w / 2.0)
        cy = float(y_abs) + (h / 2.0)

    eq_diam_px = math.sqrt((4.0 * best_area) / math.pi)
    # Dairesellik ve doluluk bazlı güven skoru (0.5 - 0.99)
    perim = float(cv2.arcLength(best_cnt, True))
    circularity = (4.0 * math.pi * best_area) / (perim * perim) if perim > 0.0 else 0.0
    confidence = min(0.99, max(0.50, circularity))

    bbox_x1 = max(0, int(x))
    bbox_y1 = max(0, int(y_abs))
    bbox_x2 = min(img_w - 1, int(x + w))
    bbox_y2 = min(img_h - 1, int(y_abs + h))
    pixel_w = float(max(1, bbox_x2 - bbox_x1))
    pixel_h = float(max(1, bbox_y2 - bbox_y1))

    det = Detection(
        track_id=1,
        bbox_xyxy=(bbox_x1, bbox_y1, bbox_x2, bbox_y2),
        confidence=confidence,
        pixel_width=pixel_w,
        center_px=(cx, cy),
        aspect_ratio=pixel_w / pixel_h,
        y_normalized=float(bbox_y2) / float(img_h) if img_h > 0 else 0.0,
        class_id=32,
    )
    return det, eq_diam_px, best_area


def _measure_rail_bands_in_strip(
    gray: np.ndarray,
    x_start: int,
    x_end: int,
) -> tuple[float, float] | None:
    """Belirli bir yatay şeritte üst ve alt krom mil merkez y koordinatlarını bulur."""
    strip = gray[:, x_start:x_end]
    # Ahşap arka planda mil kenarları güçlü yatay gradyan verir; siyah arka planda parlaklık verir
    grad_y = np.abs(cv2.Sobel(strip, cv2.CV_64F, 0, 1, ksize=3))
    profile = grad_y.mean(axis=1)
    # Gürültüyü yumuşat ve üst/alt yarılarda tepe ara
    smooth: np.ndarray = cv2.GaussianBlur(
        profile.reshape(-1, 1).astype(np.float32), (1, 15), 0
    ).ravel()

    # Ray üst bandı y in [120..250], alt bandı y in [290..430]
    h = len(smooth)
    top_lo, top_hi = min(120, h - 1), min(250, h)
    bot_lo, bot_hi = min(290, h - 1), min(430, h)
    if top_hi <= top_lo + 10 or bot_hi <= bot_lo + 10:
        return None

    top_slice = smooth[top_lo:top_hi]
    bot_slice = smooth[bot_lo:bot_hi]
    if float(top_slice.max()) < 15.0 or float(bot_slice.max()) < 15.0:
        return None

    def _band_centroid(arr: np.ndarray, offset: int) -> float:
        peak_i = int(np.argmax(arr))
        lo = max(0, peak_i - 16)
        hi = min(len(arr), peak_i + 17)
        w_slice = arr[lo:hi]
        w_sum = float(np.sum(w_slice))
        if w_sum <= 0.0:
            return float(offset + peak_i)
        coords = np.arange(offset + lo, offset + hi, dtype=np.float64)
        return float(np.sum(coords * w_slice) / w_sum)

    y_top = _band_centroid(top_slice, top_lo)
    y_bot = _band_centroid(bot_slice, bot_lo)
    spacing = y_bot - y_top
    if not (130.0 <= spacing <= 190.0):
        return None
    return y_top, y_bot


def calibrate_rail_from_frame(
    frame: np.ndarray,
    hfov_deg: float = DEFAULT_RIG_HFOV_DEG,
    rod_spacing_mm: float = CAD_ROD_SPACING_MM,
    pompon_height_offset_mm: float = CAD_POMPON_HEIGHT_OFFSET_MM,
    pompon_diameter_mm: float = DEFAULT_POMPON_DIAMETER_MM,
    pompon_cx_avoid: float | None = None,
) -> RigCalibration:
    """Görüntüdeki 70 mm aralıklı krom miller üzerinden Pinhole düzlem kalibrasyonu yapar.

    Args:
        frame: Referans BGR video karesi.
        hfov_deg: Kamera yatay görüş açısı (derece).
        rod_spacing_mm: CAD modelindeki mil eksen aralığı (mm).
        pompon_height_offset_mm: Ponpon merkezinin mil düzlemine göre kameraya yakınlığı (mm).
        pompon_diameter_mm: Çift derinlik kontrolü için ponpon çapı (mm).
        pompon_cx_avoid: Taşıyıcı arabanın bulunduğu x konumu (şerit seçiminde atlanır).

    Returns:
        RigCalibration: Doğrulanmış kalibrasyon parametreleri.
    """
    img_h, img_w = frame.shape[:2]
    intrinsics = create_intrinsics_from_hfov(
        hfov_rad=math.radians(hfov_deg),
        width_px=img_w,
        height_px=img_h,
        source="datasheet",
    )

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    strips = [(700, 900), (950, 1150), (1200, 1400), (1450, 1650)]
    xs: list[float] = []
    ys_mid: list[float] = []
    spacings: list[float] = []

    for x0, x1 in strips:
        if x1 > img_w:
            continue
        x_mid = (x0 + x1) / 2.0
        if pompon_cx_avoid is not None and abs(x_mid - pompon_cx_avoid) < 220.0:
            continue
        res = _measure_rail_bands_in_strip(gray, x0, x1)
        if res is not None:
            y_top, y_bot = res
            xs.append(x_mid)
            ys_mid.append((y_top + y_bot) / 2.0)
            spacings.append(y_bot - y_top)

    if len(spacings) >= 2:
        rod_spacing_px = float(np.median(spacings))
        coeffs: np.ndarray = np.polyfit(
            np.array(xs, dtype=np.float64),
            np.array(ys_mid, dtype=np.float64),
            1,
        )
        rail_angle_rad = float(math.atan(float(coeffs[0])))
        cal_source = "cad_auto_rail"
    else:
        rod_spacing_px = FALLBACK_ROD_SPACING_PX
        rail_angle_rad = math.radians(FALLBACK_RAIL_ANGLE_DEG)
        cal_source = "cad_fallback_rail"

    # Pinhole geometrisi: s_rod = rod_spacing_px / rod_spacing_mm -> Z_rod = f_px / s_rod
    s_rod_px_per_mm = rod_spacing_px / rod_spacing_mm
    z_rod_mm = intrinsics.f_px / s_rod_px_per_mm
    z_plane_mm = max(50.0, z_rod_mm - pompon_height_offset_mm)
    scale_px_per_mm = intrinsics.f_px / z_plane_mm

    return RigCalibration(
        intrinsics=intrinsics,
        rod_spacing_px=rod_spacing_px,
        rail_angle_rad=rail_angle_rad,
        z_rod_mm=z_rod_mm,
        z_plane_mm=z_plane_mm,
        scale_px_per_mm=scale_px_per_mm,
        pompon_diameter_mm=pompon_diameter_mm,
        calibration_source=cal_source,
    )


def compute_rig_kinematics(
    observations: Sequence[PomponObservation],
    calibration: RigCalibration,
    fps: float,
    process_noise_std: float = 0.06,
    measurement_noise_std: float = 0.0012,
    raw_interval: int = 5,
    stationary_threshold_mm_s: float = 1.5,
) -> list[RigFrameRecord]:
    """Gözlemler üzerinde 3B Pinhole izdüşüm, çift derinlik ve 6 durumlu Kalman hız kestirimi yapar.

    Projenin çekirdek ``project_3d``, ``estimate_depth``, ``KalmanFilter3D`` ve
    ``SpeedTracker`` sınıflarını doğrudan kullanarak hem ham sonlu farklar hem de
    Kalman filtreli hız profillerini üretir.

    Args:
        observations: Kare sırasına göre ponpon gözlemleri.
        calibration: Düzenek optik kalibrasyon sözleşmesi.
        fps: Video kare hızı (kare/saniye).
        process_noise_std: Kalman süreç gürültüsü standart sapması (m/s²).
        measurement_noise_std: Kalman konum ölçüm gürültüsü standart sapması (m).
        raw_interval: Ham sonlu fark hız pencere aralığı (kare).
        stationary_threshold_mm_s: Durağan kabul edilecek hız eşiği (mm/s).

    Returns:
        list[RigFrameRecord]: Kare başına 3B konum ve hız kayıtları.
    """
    if fps <= 0.0:
        msg = f"FPS pozitif olmalıdır, alınan: {fps}"
        raise ValueError(msg)

    z_plane_m = calibration.z_plane_mm / 1000.0
    pompon_diam_m = calibration.pompon_diameter_mm / 1000.0
    cos_a = math.cos(calibration.rail_angle_rad)
    sin_a = math.sin(calibration.rail_angle_rad)

    kf: KalmanFilter3D | None = None
    last_kf_frame = -1
    tracker = SpeedTracker(math_interval=raw_interval)

    # Ray boyunca sıfır referansı için minimum s değerini hesapla
    valid_s: list[float] = []
    for obs in observations:
        if obs.detection is not None:
            cx, cy = obs.detection.center_px
            valid_s.append((cx * cos_a + cy * sin_a) / calibration.scale_px_per_mm)
    s_origin_mm = min(valid_s) if valid_s else 0.0

    records: list[RigFrameRecord] = []
    for obs in observations:
        det = obs.detection
        if det is None:
            if kf is not None and last_kf_frame >= 0:
                dt = max(1, obs.frame_idx - last_kf_frame) / fps
                kf.predict(dt=dt)
                last_kf_frame = obs.frame_idx
                px_m, py_m, pz_m = kf.position
                vx_m, vy_m, vz_m = kf.velocity
                v_kf_mm_s = kf.speed_ms * 1000.0
            else:
                px_m = py_m = pz_m = vx_m = vy_m = vz_m = v_kf_mm_s = 0.0

            records.append(
                RigFrameRecord(
                    frame_idx=obs.frame_idx,
                    timestamp_sec=obs.timestamp_sec,
                    detected=False,
                    cx=0.0,
                    cy=0.0,
                    box_x=0,
                    box_y=0,
                    box_w=0,
                    box_h=0,
                    eq_diam_px=0.0,
                    s_mm=0.0,
                    x_mm=px_m * 1000.0,
                    y_mm=py_m * 1000.0,
                    z_mm=pz_m * 1000.0,
                    z_pinhole_mm=None,
                    z_plane_mm=calibration.z_plane_mm,
                    discrepancy_pct=0.0,
                    v_raw_mm_s=0.0,
                    v_kalman_mm_s=v_kf_mm_s,
                    vx_mm_s=vx_m * 1000.0,
                    vy_mm_s=vy_m * 1000.0,
                    vz_mm_s=vz_m * 1000.0,
                    is_stationary=v_kf_mm_s < stationary_threshold_mm_s,
                )
            )
            continue

        cx, cy = det.center_px
        x1, y1, x2, y2 = det.bbox_xyxy
        # 1. Pinhole 3B izdüşüm (kalibre hareket düzlemi Z_plane üzerinde)
        pos_3d_m = project_3d(
            px_x=cx,
            px_y=cy,
            z_m=z_plane_m,
            f_px=calibration.intrinsics.f_px,
            optical_center=calibration.intrinsics.optical_center_px,
        )

        # 2. Çift derinlik doğrulaması (Z_pinhole: eşdeğer çaptan bağımsız derinlik kestirimi)
        z_pinhole_mm: float | None = None
        discrepancy_pct = 0.0
        if obs.eq_diam_px > 1.0:
            z_pin_m = estimate_depth(
                f_px=calibration.intrinsics.f_px,
                real_width_m=pompon_diam_m,
                pixel_width_px=obs.eq_diam_px,
            )
            z_pinhole_mm = z_pin_m * 1000.0
            discrepancy_pct = (
                abs(z_pinhole_mm - calibration.z_plane_mm) / calibration.z_plane_mm
            ) * 100.0

        # 3. Ham sonlu fark hızı (SpeedTracker taban çizgisi)
        v_raw_ms = tracker.update(
            track_id=det.track_id or 1,
            position_m=pos_3d_m,
            frame_index=obs.frame_idx,
            fps=fps,
        )

        # 4. 6 durumlu Joseph-form 3B Kalman filtresi
        if kf is None:
            kf = KalmanFilter3D(
                initial_position=pos_3d_m,
                process_noise_std=process_noise_std,
                measurement_noise_std=measurement_noise_std,
            )
            last_kf_frame = obs.frame_idx
        else:
            frame_diff = obs.frame_idx - last_kf_frame
            if frame_diff > 0:
                kf.predict(dt=frame_diff / fps)
                kf.update(measurement=pos_3d_m)
                last_kf_frame = obs.frame_idx

        fx_m, fy_m, fz_m = kf.position
        vx_m, vy_m, vz_m = kf.velocity
        v_kf_mm_s = kf.speed_ms * 1000.0
        s_mm = ((cx * cos_a + cy * sin_a) / calibration.scale_px_per_mm) - s_origin_mm

        records.append(
            RigFrameRecord(
                frame_idx=obs.frame_idx,
                timestamp_sec=obs.timestamp_sec,
                detected=True,
                cx=cx,
                cy=cy,
                box_x=x1,
                box_y=y1,
                box_w=max(1, x2 - x1),
                box_h=max(1, y2 - y1),
                eq_diam_px=obs.eq_diam_px,
                s_mm=s_mm,
                x_mm=fx_m * 1000.0,
                y_mm=fy_m * 1000.0,
                z_mm=fz_m * 1000.0,
                z_pinhole_mm=z_pinhole_mm,
                z_plane_mm=calibration.z_plane_mm,
                discrepancy_pct=discrepancy_pct,
                v_raw_mm_s=v_raw_ms * 1000.0,
                v_kalman_mm_s=v_kf_mm_s,
                vx_mm_s=vx_m * 1000.0,
                vy_mm_s=vy_m * 1000.0,
                vz_mm_s=vz_m * 1000.0,
                is_stationary=v_kf_mm_s < stationary_threshold_mm_s,
            )
        )

    return records


def segment_passes(
    records: Sequence[RigFrameRecord],
    fps: float,
    min_speed_mm_s: float = 2.0,
    min_duration_sec: float = 1.5,
    min_distance_mm: float = 120.0,
    expected_speeds_mm_s: Sequence[float] | None = None,
) -> list[PassSegment]:
    """Ray konum profilinden tek yönlü gidiş/geliş geçişlerini otomatik böler.

    Args:
        records: Kare başına 3B kinematik kayıtlar.
        fps: Video kare hızı.
        min_speed_mm_s: Hareket başlangıcı/bitişi için hız eşiği (mm/s).
        min_duration_sec: Geçerli bir geçiş için asgari süre (saniye).
        min_distance_mm: Geçerli bir geçiş için asgari yer değiştirme (mm).
        expected_speeds_mm_s: Varsa ESP32 referans hız listesi (mm/s).

    Returns:
        list[PassSegment]: Sıralı gidiş/geliş segment listesi.
    """
    n = len(records)
    if n < 35 or fps <= 0.0:
        return []

    s_arr: np.ndarray = np.array([r.s_mm for r in records], dtype=np.float64)
    det_mask: np.ndarray = np.array([r.detected for r in records], dtype=bool)
    if not np.any(det_mask):
        return []

    # Eksik kareleri doğrusal ara değerle doldur
    idx_all: np.ndarray = np.arange(n, dtype=np.float64)
    if not np.all(det_mask):
        s_arr = np.interp(idx_all, idx_all[det_mask], s_arr[det_mask])

    win = min(31, n if n % 2 == 1 else n - 1)
    if win < 5:
        return []

    s_smooth: np.ndarray = savgol_filter(s_arr, win, 3)
    v_signed: np.ndarray = savgol_filter(s_arr, win, 3, deriv=1, delta=1.0 / fps)

    sign: np.ndarray = np.zeros(n, dtype=np.int8)
    sign[v_signed > min_speed_mm_s] = 1
    sign[v_signed < -min_speed_mm_s] = -1

    gap_frames = max(1, round(0.4 * fps))
    raw_spans: list[tuple[int, int, int]] = []
    i = 0
    while i < n:
        if sign[i] != 0:
            direction_val = int(sign[i])
            j = i
            while j < n:
                if sign[j] == direction_val:
                    j += 1
                    continue
                look_end = min(n, j + gap_frames)
                ahead = sign[j:look_end]
                if np.any(ahead == direction_val) and not np.any(ahead == -direction_val):
                    j += 1
                else:
                    break
            while j > i and sign[j - 1] == 0:
                j -= 1
            raw_spans.append((i, j - 1, direction_val))
            i = j
        else:
            i += 1

    # Filtre: süre ve mesafe eşiği
    filtered: list[tuple[int, int, int, float]] = []
    for i0, i1, d_val in raw_spans:
        dur = (i1 - i0) / fps
        dist = float(abs(s_smooth[i1] - s_smooth[i0]))
        if dur >= min_duration_sec and dist >= min_distance_mm:
            filtered.append((i0, i1, d_val, dist))

    if not filtered:
        return []

    # Tam tur mesafesi referansı (üst %75 yüzdelik dilim: kısmi takılmaları dışlar)
    dists = np.array([item[3] for item in filtered], dtype=np.float64)
    ref_stroke_mm = float(np.percentile(dists, 75))

    v_kf_arr: np.ndarray = np.array([r.v_kalman_mm_s for r in records], dtype=np.float64)
    v_raw_arr: np.ndarray = np.array([r.v_raw_mm_s for r in records], dtype=np.float64)

    gidis_count = 0
    gelis_count = 0
    segments: list[PassSegment] = []

    for pass_idx, (i0, i1, d_val, dist) in enumerate(filtered, start=1):
        direction: PassDirection = "gidis" if d_val > 0 else "gelis"
        if direction == "gidis":
            gidis_count += 1
            short_name = f"gidis_{gidis_count}"
        else:
            gelis_count += 1
            short_name = f"gelis_{gelis_count}"
        label = f"{pass_idx:02d}_{short_name}"

        span = max(1, i1 - i0)
        m0 = i0 + int(0.30 * span)
        m1 = max(m0 + 1, i0 + int(0.70 * span))

        kf_seg = v_kf_arr[i0 : i1 + 1]
        kf_mid = v_kf_arr[m0 : m1 + 1]
        raw_mid = v_raw_arr[m0 : m1 + 1]

        plateau_kf = float(np.median(kf_mid))
        plateau_raw = float(np.median(raw_mid))
        avg_kf = float(np.mean(kf_seg))
        max_kf = float(np.percentile(kf_seg, 95))

        is_full = dist >= (0.85 * ref_stroke_mm)

        exp_v: float | None = None
        err_pct: float | None = None
        if expected_speeds_mm_s is not None and (pass_idx - 1) < len(expected_speeds_mm_s):
            exp_v = float(expected_speeds_mm_s[pass_idx - 1])
            if exp_v > 0.0:
                err_pct = ((plateau_kf - exp_v) / exp_v) * 100.0

        segments.append(
            PassSegment(
                pass_index=pass_idx,
                label=label,
                direction=direction,
                start_frame=i0,
                end_frame=i1,
                start_sec=records[i0].timestamp_sec,
                end_sec=records[i1].timestamp_sec,
                duration_sec=(i1 - i0) / fps,
                distance_mm=dist,
                plateau_speed_mm_s=plateau_kf,
                raw_plateau_speed_mm_s=plateau_raw,
                avg_speed_mm_s=avg_kf,
                max_speed_mm_s=max_kf,
                expected_speed_mm_s=exp_v,
                error_pct=err_pct,
                is_full_stroke=is_full,
            )
        )

    return segments


def write_speed_profile_csv(records: Sequence[RigFrameRecord], csv_path: Path) -> None:
    """Projenin 3B hız profili şemasına uyumlu CSV dosyasını diske yazar."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "frame_idx",
        "timestamp_sec",
        "detected",
        "cx",
        "cy",
        "box_w",
        "box_h",
        "eq_diam_px",
        "s_mm",
        "X_mm",
        "Y_mm",
        "Z_mm",
        "v_3d_raw_mm_s",
        "v_3d_kalman_mm_s",
        "vx_mm_s",
        "vy_mm_s",
        "vz_mm_s",
        "z_pinhole_mm",
        "z_plane_mm",
        "discrepancy_pct",
        "is_stationary",
        "pass_label",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in records:
            writer.writerow(
                [
                    r.frame_idx,
                    f"{r.timestamp_sec:.4f}",
                    r.detected,
                    f"{r.cx:.2f}",
                    f"{r.cy:.2f}",
                    r.box_w,
                    r.box_h,
                    f"{r.eq_diam_px:.2f}",
                    f"{r.s_mm:.2f}",
                    f"{r.x_mm:.2f}",
                    f"{r.y_mm:.2f}",
                    f"{r.z_mm:.2f}",
                    f"{r.v_raw_mm_s:.2f}",
                    f"{r.v_kalman_mm_s:.2f}",
                    f"{r.vx_mm_s:.2f}",
                    f"{r.vy_mm_s:.2f}",
                    f"{r.vz_mm_s:.2f}",
                    f"{r.z_pinhole_mm:.1f}" if r.z_pinhole_mm is not None else "",
                    f"{r.z_plane_mm:.1f}",
                    f"{r.discrepancy_pct:.2f}",
                    r.is_stationary,
                    r.pass_label,
                ]
            )


def write_pass_summary_csv(passes: Sequence[PassSegment], csv_path: Path) -> None:
    """Ayrıştırılmış gidiş/geliş geçiş özetlerini CSV olarak kaydeder."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "pass_index",
        "label",
        "direction",
        "start_frame",
        "end_frame",
        "start_sec",
        "end_sec",
        "duration_sec",
        "distance_mm",
        "plateau_speed_mm_s",
        "raw_plateau_speed_mm_s",
        "avg_speed_mm_s",
        "max_speed_mm_s",
        "expected_speed_mm_s",
        "error_pct",
        "is_full_stroke",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for p in passes:
            writer.writerow(
                [
                    p.pass_index,
                    p.label,
                    p.direction,
                    p.start_frame,
                    p.end_frame,
                    f"{p.start_sec:.2f}",
                    f"{p.end_sec:.2f}",
                    f"{p.duration_sec:.2f}",
                    f"{p.distance_mm:.2f}",
                    f"{p.plateau_speed_mm_s:.2f}",
                    f"{p.raw_plateau_speed_mm_s:.2f}",
                    f"{p.avg_speed_mm_s:.2f}",
                    f"{p.max_speed_mm_s:.2f}",
                    f"{p.expected_speed_mm_s:.2f}" if p.expected_speed_mm_s is not None else "",
                    f"{p.error_pct:.2f}" if p.error_pct is not None else "",
                    p.is_full_stroke,
                ]
            )
