"""Unit tests for overhead linear-rail test-rig speed analysis and pass segmentation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import cv2
import numpy as np
import pytest

from vehicle_speed.detector import Detection
from vehicle_speed.rig_analysis import (
    PomponObservation,
    calibrate_rail_from_frame,
    compute_rig_kinematics,
    detect_pompon_lab,
    segment_passes,
    write_pass_summary_csv,
    write_speed_profile_csv,
)

if TYPE_CHECKING:
    from pathlib import Path


def _make_synthetic_rig_frame(cx: int = 450, cy: int = 270) -> np.ndarray:
    """Krom miller ve sarı-yeşil ponpon içeren sentetik 2160x646 test karesi üretir."""
    frame = np.zeros((646, 2160, 3), dtype=np.uint8)
    # Üst ve alt krom miller (aralık = 158 px -> 70 mm CAD)
    cv2.line(frame, (0, 190), (2159, 190), (210, 210, 210), 20)
    cv2.line(frame, (0, 348), (2159, 348), (210, 210, 210), 20)
    # Sarı-yeşil ponpon (BGR=[190, 250, 240] -> LAB ~ [246, 115, 155])
    cv2.circle(frame, (cx, cy), 72, (190, 250, 240), -1)
    return frame


def test_detect_pompon_lab_finds_synthetic_target() -> None:
    """LAB dedektörü sentetik sarı-yeşil ponponu alt-piksel hassasiyetle tespit etmelidir."""
    frame = _make_synthetic_rig_frame(cx=980, cy=275)
    det, eq_d, area = detect_pompon_lab(frame)
    assert det is not None
    assert abs(det.center_px[0] - 980.0) < 2.0
    assert abs(det.center_px[1] - 275.0) < 2.0
    assert 135.0 <= eq_d <= 152.0
    assert area > 12000.0


def test_detect_pompon_lab_ignores_empty_frame() -> None:
    """Boş siyah karede hedef bulunmamalıdır."""
    empty = np.zeros((646, 2160, 3), dtype=np.uint8)
    det, eq_d, area = detect_pompon_lab(empty)
    assert det is None
    assert eq_d == 0.0
    assert area == 0.0


def test_calibrate_rail_from_frame_auto_and_fallback() -> None:
    """Otomatik mil kalibrasyonu 158 px aralığı ve yedek modu doğru çalıştırmalıdır."""
    frame = _make_synthetic_rig_frame(cx=450, cy=270)
    cal = calibrate_rail_from_frame(frame, pompon_cx_avoid=450.0)
    assert cal.calibration_source == "cad_auto_rail"
    assert abs(cal.rod_spacing_px - 158.0) <= 12.0
    assert cal.scale_px_per_mm > 2.0

    blank = np.zeros((646, 2160, 3), dtype=np.uint8)
    cal_fb = calibrate_rail_from_frame(blank)
    assert cal_fb.calibration_source == "cad_fallback_rail"
    assert cal_fb.z_plane_mm > 0.0


def test_kinematics_and_pass_segmentation_accuracy(tmp_path: Path) -> None:
    """Bilinen 30/50 mm/s sentetik yörüngesinde hız kestirimi <%2 hata ile çalışmalıdır."""
    fps = 30.0
    blank = np.zeros((646, 2160, 3), dtype=np.uint8)
    cal = calibrate_rail_from_frame(blank)
    # 0..1s durgun, 1..11s 30 mm/s gidiş (300 mm), 11..12s durgun, 12..18s 50 mm/s geliş (300 mm)
    s_mm_list: list[float] = []
    for k in range(int(19 * fps)):
        t = k / fps
        if t < 1.0:
            s = 0.0
        elif t < 11.0:
            s = 30.0 * (t - 1.0)
        elif t < 12.0:
            s = 300.0
        elif t < 18.0:
            s = 300.0 - 50.0 * (t - 12.0)
        else:
            s = 0.0
        s_mm_list.append(s)

    cos_a = math.cos(cal.rail_angle_rad)
    sin_a = math.sin(cal.rail_angle_rad)
    observations: list[PomponObservation] = []
    for idx, s_mm in enumerate(s_mm_list):
        s_px = s_mm * cal.scale_px_per_mm
        cx = 450.0 + s_px * cos_a
        cy = 250.0 + s_px * sin_a
        det = Detection(
            track_id=1,
            bbox_xyxy=(int(cx - 75), int(cy - 75), int(cx + 75), int(cy + 75)),
            confidence=0.95,
            pixel_width=150.0,
            center_px=(cx, cy),
            aspect_ratio=1.0,
            y_normalized=(cy + 75.0) / 646.0,
            class_id=32,
        )
        observations.append(
            PomponObservation(
                frame_idx=idx,
                timestamp_sec=idx / fps,
                detection=det,
                eq_diam_px=150.0,
                area_px=17671.0,
            )
        )

    records = compute_rig_kinematics(observations, cal, fps=fps)
    assert len(records) == len(observations)

    passes = segment_passes(
        records,
        fps=fps,
        min_distance_mm=150.0,
        expected_speeds_mm_s=[30.0, 50.0],
    )
    assert len(passes) == 2
    assert passes[0].label == "01_gidis_1"
    assert passes[1].label == "02_gelis_1"
    assert abs(passes[0].plateau_speed_mm_s - 30.0) < 0.8
    assert abs(passes[1].plateau_speed_mm_s - 50.0) < 1.2
    assert passes[0].is_full_stroke is True
    assert passes[1].is_full_stroke is True

    # CSV yazımı doğrulaması
    prof_csv = tmp_path / "speed_profile_3d.csv"
    sum_csv = tmp_path / "pass_summary.csv"
    write_speed_profile_csv(records, prof_csv)
    write_pass_summary_csv(passes, sum_csv)
    prof_lines = prof_csv.read_text(encoding="utf-8").splitlines()
    sum_lines = sum_csv.read_text(encoding="utf-8").splitlines()
    assert prof_csv.exists() and len(prof_lines) == len(records) + 1
    assert sum_csv.exists() and len(sum_lines) == 3


def test_compute_rig_kinematics_rejects_invalid_fps() -> None:
    """Sıfır veya negatif FPS fail-closed ValueError fırlatmalıdır."""
    blank = np.zeros((646, 2160, 3), dtype=np.uint8)
    cal = calibrate_rail_from_frame(blank)
    with pytest.raises(ValueError, match="FPS"):
        compute_rig_kinematics([], cal, fps=0.0)
