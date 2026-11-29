"""Overhead linear-rail test-rig batch processor, pass splitter, and HUD/BEV video renderer.

Processes test-rig videos (black-background, natural-background, and cropped segments of
the full raw recording), segments each run into individual ``gidis_N`` / ``gelis_N`` clips,
computes 3D Pinhole + Joseph Kalman speeds in mm/s, and renders project-consistent
1440x810 HUD + Bird's Eye View (BEV) Rail Radar + Live Speed Graph MP4 outputs.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from vehicle_speed.rig_analysis import (
    PomponObservation,
    RigCalibration,
    RigFrameRecord,
    calibrate_rail_from_frame,
    compute_rig_kinematics,
    detect_pompon_lab,
    segment_passes,
    write_pass_summary_csv,
    write_speed_profile_csv,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

# Proje görsel kimliği renkleri (BGR) — yeni/src/video/annotator.rs ile birebir uyumlu
BG_DARK = (22, 14, 10)  # Slate Blue #0A0E16
CARD_DARK = (36, 24, 16)  # #101824
CYAN = (255, 230, 0)  # Neon Cyan #00E6FF
GREEN = (120, 255, 40)  # Neon Green #28FF78
YELLOW = (0, 215, 255)  # Gold #FFD700
MAGENTA = (200, 0, 255)  # Neon Magenta #FF00C8
WHITE = (255, 255, 255)
MUTED = (175, 165, 155)
GRID_LINE = (58, 44, 34)
RED_ACCENT = (60, 60, 255)

OUT_W = 1440
CAM_H = 430
DASH_H = 380
OUT_H = CAM_H + DASH_H  # 810 (16:9 HD)


def _ffmpeg_bin() -> str:
    """Sistemdeki ffmpeg yürütülebilir yolunu güvenli şekilde çözümler."""
    path = shutil.which("ffmpeg")
    if path is None:
        msg = "ffmpeg sistem PATH üzerinde bulunamadı."
        raise FileNotFoundError(msg)
    return path


def _open_ffmpeg_writer(
    out_path: Path,
    width: int,
    height: int,
    fps: float,
) -> subprocess.Popen[bytes]:
    """H.264 (libx264, yuv420p, faststart) boru hattı üzerinden ffmpeg yazıcı başlatır."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _ffmpeg_bin(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)  # noqa: S603


def _build_dashboard_template(max_rail_mm: float, max_speed_plot: float) -> np.ndarray:
    """Alt gösterge paneli (HUD + BEV Radar + Canlı Hız Grafiği) statik arka plan şablonu."""
    dash = np.full((DASH_H, OUT_W, 3), BG_DARK, dtype=np.uint8)

    # Üst ayırıcı neon cyan çizgi
    cv2.line(dash, (0, 0), (OUT_W - 1, 0), CYAN, 2)

    # 3 Kart çerçevesi: Sol (HUD 460px), Orta (BEV 470px), Sağ (Hız Grafiği 462px)
    cards = [
        (12, 14, 472, DASH_H - 12, "3B HIZ & TELEMETRI HUD"),
        (484, 14, 954, DASH_H - 12, "KUS BAKISI (BEV) RAY RADARI"),
        (966, 14, OUT_W - 12, DASH_H - 12, f"CANLI HIZ PROFILI (0-{int(max_speed_plot)} MM/S)"),
    ]
    for x1, y1, x2, y2, title in cards:
        cv2.rectangle(dash, (x1, y1), (x2, y2), CARD_DARK, -1)
        cv2.rectangle(dash, (x1, y1), (x2, y2), CYAN, 2)
        cv2.rectangle(dash, (x1, y1), (x2, y1 + 30), (42, 30, 20), -1)
        cv2.line(dash, (x1, y1 + 30), (x2, y1 + 30), CYAN, 1)
        cv2.putText(
            dash,
            title,
            (x1 + 12, y1 + 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            CYAN,
            1,
            cv2.LINE_AA,
        )

    # BEV Radar sabit ızgara ve ray çizgisi
    bev_x1, bev_y1, bev_x2, bev_y2 = 510, 82, 928, 290
    cv2.rectangle(dash, (bev_x1, bev_y1), (bev_x2, bev_y2), (26, 18, 13), -1)
    cv2.rectangle(dash, (bev_x1, bev_y1), (bev_x2, bev_y2), GRID_LINE, 1)

    step_mm = 100 if max_rail_mm >= 400 else 50
    for mm_tick in range(0, int(max_rail_mm) + 1, step_mm):
        tx = int(bev_x1 + (mm_tick / max(1.0, max_rail_mm)) * (bev_x2 - bev_x1))
        cv2.line(dash, (tx, bev_y1), (tx, bev_y2), GRID_LINE, 1)
        cv2.putText(
            dash,
            f"{mm_tick}",
            (tx - 12, bev_y2 + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            MUTED,
            1,
            cv2.LINE_AA,
        )
    cv2.putText(
        dash,
        "MESAFE (MM)",
        (bev_x1 + 160, bev_y2 + 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        CYAN,
        1,
        cv2.LINE_AA,
    )

    # 3 ray hattı (üst mil, T8 vidalı mil, alt mil)
    mid_y = (bev_y1 + bev_y2) // 2
    cv2.line(dash, (bev_x1 + 6, mid_y - 38), (bev_x2 - 6, mid_y - 38), (110, 110, 110), 3)
    cv2.line(dash, (bev_x1 + 6, mid_y), (bev_x2 - 6, mid_y), (90, 95, 100), 2)
    cv2.line(dash, (bev_x1 + 6, mid_y + 38), (bev_x2 - 6, mid_y + 38), (110, 110, 110), 3)

    # Sağ kart: Hız grafiği eksen ve yatay referans ızgaraları
    px1, py1, px2, py2 = 1014, 62, OUT_W - 28, DASH_H - 46
    cv2.rectangle(dash, (px1, py1), (px2, py2), (24, 16, 12), -1)
    cv2.rectangle(dash, (px1, py1), (px2, py2), GRID_LINE, 1)

    y_step = 20 if max_speed_plot >= 60 else (5 if max_speed_plot <= 25 else 10)
    for v_tick in range(0, int(max_speed_plot) + 1, y_step):
        ty = int(py2 - (v_tick / max(1.0, max_speed_plot)) * (py2 - py1))
        cv2.line(dash, (px1, ty), (px2, ty), GRID_LINE, 1)
        cv2.putText(
            dash,
            f"{v_tick:2d}",
            (px1 - 32, ty + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            MUTED,
            1,
            cv2.LINE_AA,
        )

    return dash


def _draw_annotated_frame(
    frame_bgr: np.ndarray,
    rec: RigFrameRecord,
    idx_in_clip: int,
    total_clip_frames: int,
    records_clip: Sequence[RigFrameRecord],
    trail_cam: Sequence[tuple[int, int]],
    dash_template: np.ndarray,
    calibration: RigCalibration,
    title_badge: str,
    max_rail_mm: float,
    max_speed_plot: float,
    expected_speed_mm_s: float | None,
) -> np.ndarray:
    """Tek bir kare için üst kamera + alt HUD/BEV/grafik birleşik 1440x810 karesini çizer."""
    src_h, src_w = frame_bgr.shape[:2]
    cam = cv2.resize(frame_bgr, (OUT_W, CAM_H), interpolation=cv2.INTER_AREA)
    sx = OUT_W / float(src_w)
    sy = CAM_H / float(src_h)

    # 1) Kamera paneli üst bilgi şeridi
    cv2.rectangle(cam, (10, 10), (760, 46), BG_DARK, -1)
    cv2.rectangle(cam, (10, 10), (760, 46), CYAN, 1)
    banner = (
        f"{title_badge}  |  KARE {idx_in_clip + 1:04d}/{total_clip_frames:04d}"
        f"  |  T={rec.timestamp_sec:6.2f}s"
    )
    cv2.putText(
        cam,
        banner,
        (20, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        WHITE,
        1,
        cv2.LINE_AA,
    )

    # Sağ üst yön/durum rozeti
    if rec.is_stationary or not rec.detected:
        dir_txt, dir_col = "DURGUN", CYAN
    elif rec.vx_mm_s >= 0.0:
        dir_txt, dir_col = "GIDIS >>>", GREEN
    else:
        dir_txt, dir_col = "<<< GELIS", YELLOW
    cv2.rectangle(cam, (OUT_W - 210, 10), (OUT_W - 12, 46), BG_DARK, -1)
    cv2.rectangle(cam, (OUT_W - 210, 10), (OUT_W - 12, 46), dir_col, 2)
    cv2.putText(
        cam,
        dir_txt,
        (OUT_W - 190, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        dir_col,
        2,
        cv2.LINE_AA,
    )

    # 2) Kamera üzerinde yörünge izi, sınır kutusu ve merkez artı (+)
    if len(trail_cam) >= 2:
        for k in range(1, len(trail_cam)):
            alpha = k / float(len(trail_cam))
            col = (int(255 * alpha), int(220 * alpha), 0)
            cv2.line(cam, trail_cam[k - 1], trail_cam[k], col, 2, cv2.LINE_AA)

    if rec.detected:
        x1 = int(rec.box_x * sx)
        y1 = int(rec.box_y * sy)
        x2 = int((rec.box_x + rec.box_w) * sx)
        y2 = int((rec.box_y + rec.box_h) * sy)
        cx_s = int(rec.cx * sx)
        cy_s = int(rec.cy * sy)

        box_col = CYAN if rec.is_stationary else GREEN
        cv2.rectangle(cam, (x1, y1), (x2, y2), box_col, 2)
        # Merkez işareti (Neon Magenta)
        cv2.line(cam, (cx_s - 10, cy_s), (cx_s + 10, cy_s), MAGENTA, 2)
        cv2.line(cam, (cx_s, cy_s - 10), (cx_s, cy_s + 10), MAGENTA, 2)
        cv2.circle(cam, (cx_s, cy_s), 4, GREEN, -1)

        # Hedef üstü etiket kutusu
        lbl = f"HEDEF | {rec.v_kalman_mm_s:5.1f} mm/s"
        lx = max(10, min(OUT_W - 240, x1))
        ly = max(58, y1 - 10)
        cv2.rectangle(cam, (lx, ly - 24), (lx + 225, ly + 4), BG_DARK, -1)
        cv2.rectangle(cam, (lx, ly - 24), (lx + 225, ly + 4), box_col, 1)
        cv2.putText(
            cam,
            lbl,
            (lx + 8, ly - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_col,
            2,
            cv2.LINE_AA,
        )

    # 3) Alt gösterge paneli (şablondan hızlı kopya)
    dash = dash_template.copy()

    # --- SOL KART: HERO SPEED HUD ---
    spd_col = CYAN if rec.is_stationary else GREEN
    cv2.rectangle(dash, (24, 54), (460, 128), BG_DARK, -1)
    cv2.rectangle(dash, (24, 54), (460, 128), spd_col, 2)
    cv2.putText(
        dash,
        f"{rec.v_kalman_mm_s:5.1f} mm/s",
        (40, 106),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.55,
        spd_col,
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        dash,
        f"({rec.v_kalman_mm_s / 10.0:4.2f} cm/s | {rec.v_kalman_mm_s / 1000.0:.4f} m/s)",
        (28, 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        WHITE,
        1,
        cv2.LINE_AA,
    )

    # Dinamik hız çubuğu
    bar_x1, bar_y1, bar_x2, bar_y2 = 24, 166, 460, 184
    cv2.rectangle(dash, (bar_x1, bar_y1), (bar_x2, bar_y2), (48, 36, 26), -1)
    ratio = min(1.0, max(0.0, rec.v_kalman_mm_s / max(1.0, max_speed_plot)))
    fill_x = int(bar_x1 + ratio * (bar_x2 - bar_x1))
    if fill_x > bar_x1:
        cv2.rectangle(dash, (bar_x1, bar_y1), (fill_x, bar_y2), spd_col, -1)

    # Telemetri satırları
    pin_str = f"{rec.z_pinhole_mm:.0f} mm" if rec.z_pinhole_mm is not None else "---"
    scale_str = f"{calibration.scale_px_per_mm:.3f} px/mm"
    depth_str = (
        f"CIFT DERINLIK  : PIN={pin_str} | "
        f"DUZLEM={rec.z_plane_mm:.0f} mm ({rec.discrepancy_pct:.1f}%)"
    )
    cal_str = (
        f"KALIBRASYON    : CAD-70mm ({calibration.rod_spacing_px:.1f}px) | "
        f"{calibration.calibration_source}"
    )
    info_lines = [
        (f"HAM HIZ (Turev): {rec.v_raw_mm_s:5.1f} mm/s   |  Vx: {rec.vx_mm_s:+6.1f}", YELLOW),
        (f"3B KONUM (MM)  : X={rec.x_mm:+6.1f}  Y={rec.y_mm:+5.1f}  Z={rec.z_mm:.0f}", CYAN),
        (f"RAY MESAFESI   : S={rec.s_mm:6.1f} mm  (olcek: {scale_str})", WHITE),
        (depth_str, MAGENTA),
        (
            cal_str,
            GREEN if calibration.calibration_source == "cad_auto_rail" else YELLOW,
        ),
    ]
    if expected_speed_mm_s is not None:
        ref_str = f"ESP32 KOMUT REF: {expected_speed_mm_s:5.1f} mm/s (T8 400 step/mm)"
        info_lines.append((ref_str, YELLOW))

    for row_i, (txt, col) in enumerate(info_lines):
        cv2.putText(
            dash,
            txt,
            (24, 212 + row_i * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            col,
            1,
            cv2.LINE_AA,
        )

    # --- ORTA KART: 2D BEV RAY RADARI ---
    bev_x1, bev_y1, bev_x2, bev_y2 = 510, 82, 928, 290
    mid_y = (bev_y1 + bev_y2) // 2

    # Son 45 kare BEV izi
    t_start = max(0, idx_in_clip - 45)
    bev_pts: list[tuple[int, int]] = []
    for k in range(t_start, idx_in_clip + 1):
        rk = records_clip[k]
        if not rk.detected:
            continue
        bx = int(bev_x1 + min(1.0, max(0.0, rk.s_mm / max(1.0, max_rail_mm))) * (bev_x2 - bev_x1))
        bev_pts.append((bx, mid_y))
    for k in range(1, len(bev_pts)):
        cv2.line(dash, bev_pts[k - 1], bev_pts[k], CYAN, 4)

    if rec.detected:
        bx = int(bev_x1 + min(1.0, max(0.0, rec.s_mm / max(1.0, max_rail_mm))) * (bev_x2 - bev_x1))
        # Taşıyıcı araba dikdörtgeni (76x104 mm ölçekli)
        car_half_w = max(12, int((38.0 / max(1.0, max_rail_mm)) * (bev_x2 - bev_x1)))
        cv2.rectangle(
            dash,
            (bx - car_half_w, mid_y - 44),
            (bx + car_half_w, mid_y + 44),
            (225, 225, 230),
            2,
        )
        cv2.circle(dash, (bx, mid_y), 14, (60, 245, 240), -1)
        cv2.circle(dash, (bx, mid_y), 14, spd_col, 2)
        # Hız vektörü oku
        arrow_len = int(max(-75.0, min(75.0, (rec.vx_mm_s / max(1.0, max_speed_plot)) * 75.0)))
        if abs(arrow_len) > 4:
            cv2.arrowedLine(dash, (bx, mid_y), (bx + arrow_len, mid_y), GREEN, 3, tipLength=0.35)
        cv2.putText(
            dash,
            f"S={rec.s_mm:5.1f} mm",
            (max(bev_x1, min(bev_x2 - 110, bx - 45)), mid_y - 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            CYAN,
            1,
            cv2.LINE_AA,
        )

    # Alt bilgi: geçiş adı
    pass_txt = f"AKTIF FAZ: {rec.pass_label.upper()}" if rec.pass_label else "AKTIF FAZ: TAM KAYIT"
    cv2.putText(dash, pass_txt, (504, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.50, WHITE, 1, cv2.LINE_AA)

    # --- SAĞ KART: CANLI HIZ GRAFİĞİ ---
    px1, py1, px2, py2 = 1014, 62, OUT_W - 28, DASH_H - 46
    pw = px2 - px1
    ph = py2 - py1

    # Kayan pencere (tam videoda son 30s, bölünmüş klipte tüm klip)
    win_frames = min(total_clip_frames, 900) if total_clip_frames > 1200 else total_clip_frames
    g0 = max(0, idx_in_clip - win_frames + 1) if total_clip_frames > 1200 else 0
    g1 = idx_in_clip
    denom = max(1, (win_frames - 1) if total_clip_frames > 1200 else (total_clip_frames - 1))

    # ESP32 nominal hedef çizgisi (varsa)
    if expected_speed_mm_s is not None and 0.0 < expected_speed_mm_s <= max_speed_plot:
        ry = int(py2 - (expected_speed_mm_s / max_speed_plot) * ph)
        for dx in range(px1, px2, 12):
            cv2.line(dash, (dx, ry), (min(px2, dx + 6), ry), YELLOW, 1)
        cv2.putText(
            dash,
            f"REF {expected_speed_mm_s:.0f}",
            (px2 - 62, max(py1 + 14, ry - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            YELLOW,
            1,
            cv2.LINE_AA,
        )

    raw_pts: list[tuple[int, int]] = []
    kf_pts: list[tuple[int, int]] = []
    for k in range(g0, g1 + 1):
        rk = records_clip[k]
        gx = int(px1 + ((k - g0) / float(denom)) * pw)
        vy_raw = int(py2 - min(1.0, max(0.0, rk.v_raw_mm_s / max_speed_plot)) * ph)
        vy_kf = int(py2 - min(1.0, max(0.0, rk.v_kalman_mm_s / max_speed_plot)) * ph)
        raw_pts.append((gx, vy_raw))
        kf_pts.append((gx, vy_kf))

    if len(raw_pts) >= 2:
        cv2.polylines(
            dash,
            [np.array(raw_pts, dtype=np.int32)],
            False,
            (100, 115, 130),
            1,
            cv2.LINE_AA,
        )
        cv2.polylines(dash, [np.array(kf_pts, dtype=np.int32)], False, GREEN, 2, cv2.LINE_AA)
    if kf_pts:
        cv2.circle(dash, kf_pts[-1], 4, CYAN, -1)

    # Grafik lejandı
    leg_y = DASH_H - 18
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(dash, "Kalman 3B", (px1 + 8, leg_y), font, 0.44, GREEN, 1, cv2.LINE_AA)
    cv2.putText(dash, "Ham Turev", (px1 + 108, leg_y), font, 0.44, MUTED, 1, cv2.LINE_AA)
    if expected_speed_mm_s is not None:
        cv2.putText(dash, "ESP32 Ref", (px1 + 210, leg_y), font, 0.44, YELLOW, 1, cv2.LINE_AA)

    return np.vstack([cam, dash])


def extract_observations(
    video_path: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    crop_y: tuple[int, int] | None = None,
) -> tuple[list[PomponObservation], RigCalibration, float, tuple[int, int]]:
    """Videodan tüm karelerde ponpon gözlemlerini ve otomatik CAD kalibrasyonunu çıkarır."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        msg = f"Video açılamadı: {video_path}"
        raise RuntimeError(msg)

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = max(0, round(start_sec * fps))
    end_frame = total_frames if end_sec is None else min(total_frames, round(end_sec * fps))

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    observations: list[PomponObservation] = []
    calibration: RigCalibration | None = None
    frame_size = (2160, 646)

    for rel_idx, _abs_idx in enumerate(range(start_frame, end_frame)):
        ret, raw_frame = cap.read()
        if not ret or raw_frame is None:
            break
        frame = raw_frame[crop_y[0] : crop_y[1], :] if crop_y is not None else raw_frame
        if rel_idx == 0:
            frame_size = (frame.shape[1], frame.shape[0])

        det, eq_d, area = detect_pompon_lab(frame)
        if calibration is None:
            avoid_cx = det.center_px[0] if det is not None else None
            calibration = calibrate_rail_from_frame(frame, pompon_cx_avoid=avoid_cx)

        observations.append(
            PomponObservation(
                frame_idx=rel_idx,
                timestamp_sec=rel_idx / fps,
                detection=det,
                eq_diam_px=eq_d,
                area_px=area,
            )
        )

    cap.release()
    if calibration is None:
        msg = f"Videodan kare okunamadı: {video_path}"
        raise RuntimeError(msg)

    return observations, calibration, fps, frame_size


def render_clip_and_annotated(
    video_path: Path,
    records: Sequence[RigFrameRecord],
    calibration: RigCalibration,
    fps: float,
    out_dir: Path,
    title_badge: str,
    max_rail_mm: float,
    max_speed_plot: float,
    source_start_frame: int = 0,
    clip_start_rel: int = 0,
    clip_end_rel: int | None = None,
    crop_y: tuple[int, int] | None = None,
    expected_speed_mm_s: float | None = None,
    save_raw_clip: bool = False,
) -> tuple[Path, Path | None]:
    """Belirli kare aralığı için HUD+BEV videosunu ve isteğe bağlı ham klibi üretir."""
    end_rel = len(records) - 1 if clip_end_rel is None else min(len(records) - 1, clip_end_rel)
    start_rel = max(0, clip_start_rel)
    clip_records = records[start_rel : end_rel + 1]
    total_clip = len(clip_records)
    if total_clip == 0:
        msg = "Render edilecek kare bulunamadı."
        raise ValueError(msg)

    out_dir.mkdir(parents=True, exist_ok=True)
    annotated_path = out_dir / "speed_bev_annotated.mp4"
    raw_clip_path = (out_dir / "clip_raw.mp4") if save_raw_clip else None

    cap = cv2.VideoCapture(str(video_path))
    abs_start = source_start_frame + start_rel
    if abs_start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, abs_start)

    dash_tpl = _build_dashboard_template(max_rail_mm=max_rail_mm, max_speed_plot=max_speed_plot)
    proc_ann = _open_ffmpeg_writer(annotated_path, OUT_W, OUT_H, fps)
    proc_raw: subprocess.Popen[bytes] | None = None

    trail: list[tuple[int, int]] = []
    try:
        for i in range(total_clip):
            ret, raw_frame = cap.read()
            if not ret or raw_frame is None:
                break
            frame = raw_frame[crop_y[0] : crop_y[1], :] if crop_y is not None else raw_frame
            if save_raw_clip and proc_raw is None and raw_clip_path is not None:
                fh, fw = frame.shape[:2]
                proc_raw = _open_ffmpeg_writer(raw_clip_path, fw, fh, fps)

            if proc_raw is not None and proc_raw.stdin is not None:
                proc_raw.stdin.write(frame.tobytes())

            rec = clip_records[i]
            if rec.detected:
                sx = OUT_W / float(frame.shape[1])
                sy = CAM_H / float(frame.shape[0])
                trail.append((int(rec.cx * sx), int(rec.cy * sy)))
                if len(trail) > 45:
                    trail.pop(0)

            composed = _draw_annotated_frame(
                frame_bgr=frame,
                rec=rec,
                idx_in_clip=i,
                total_clip_frames=total_clip,
                records_clip=clip_records,
                trail_cam=trail,
                dash_template=dash_tpl,
                calibration=calibration,
                title_badge=title_badge,
                max_rail_mm=max_rail_mm,
                max_speed_plot=max_speed_plot,
                expected_speed_mm_s=expected_speed_mm_s,
            )
            if proc_ann.stdin is not None:
                proc_ann.stdin.write(composed.tobytes())
    finally:
        cap.release()
        if proc_ann.stdin is not None:
            proc_ann.stdin.close()
        proc_ann.wait()
        if proc_raw is not None:
            if proc_raw.stdin is not None:
                proc_raw.stdin.close()
            proc_raw.wait()

    return annotated_path, raw_clip_path


def process_experiment(
    name: str,
    video_path: Path,
    output_root: Path,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    crop_y: tuple[int, int] | None = None,
    expected_speeds_mm_s: Sequence[float] | None = None,
    only_full_strokes: bool = True,
    max_rail_mm: float = 500.0,
    max_speed_plot: float = 90.0,
    min_distance_mm: float = 120.0,
    render_full_video: bool = True,
) -> dict[str, object]:
    """Tek bir düzenek deney videosunu uçtan uca analiz eder, böler ve tüm çıktıları üretir."""
    logger.info("=== [%s] Analiz başlıyor: %s ===", name, video_path)
    obs, calibration, fps, frame_size = extract_observations(
        video_path=video_path,
        start_sec=start_sec,
        end_sec=end_sec,
        crop_y=crop_y,
    )
    records_full = compute_rig_kinematics(observations=obs, calibration=calibration, fps=fps)
    all_passes = segment_passes(
        records=records_full,
        fps=fps,
        min_distance_mm=min_distance_mm,
        expected_speeds_mm_s=expected_speeds_mm_s,
    )
    selected_passes = [p for p in all_passes if (p.is_full_stroke or not only_full_strokes)]

    # Kayıtlara aktif geçiş etiketlerini işaretle
    pass_lookup: dict[int, str] = {}
    for p in all_passes:
        suffix = "" if p.is_full_stroke else "_kismi"
        for f_idx in range(p.start_frame, p.end_frame + 1):
            pass_lookup[f_idx] = f"{p.label}{suffix}"

    tagged_records = [
        RigFrameRecord(
            frame_idx=r.frame_idx,
            timestamp_sec=r.timestamp_sec,
            detected=r.detected,
            cx=r.cx,
            cy=r.cy,
            box_x=r.box_x,
            box_y=r.box_y,
            box_w=r.box_w,
            box_h=r.box_h,
            eq_diam_px=r.eq_diam_px,
            s_mm=r.s_mm,
            x_mm=r.x_mm,
            y_mm=r.y_mm,
            z_mm=r.z_mm,
            z_pinhole_mm=r.z_pinhole_mm,
            z_plane_mm=r.z_plane_mm,
            discrepancy_pct=r.discrepancy_pct,
            v_raw_mm_s=r.v_raw_mm_s,
            v_kalman_mm_s=r.v_kalman_mm_s,
            vx_mm_s=r.vx_mm_s,
            vy_mm_s=r.vy_mm_s,
            vz_mm_s=r.vz_mm_s,
            is_stationary=r.is_stationary,
            pass_label=pass_lookup.get(r.frame_idx, "bekleme"),
        )
        for r in records_full
    ]

    exp_dir = output_root / name
    full_dir = exp_dir / "full"
    split_dir = exp_dir / "bolunmus"
    full_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    write_speed_profile_csv(tagged_records, full_dir / "speed_profile_3d.csv")
    write_pass_summary_csv(all_passes, full_dir / "pass_summary.csv")

    src_start_frame = max(0, round(start_sec * fps))
    if render_full_video:
        logger.info("[%s] Tam video HUD+BEV render (%d kare)...", name, len(tagged_records))
        render_clip_and_annotated(
            video_path=video_path,
            records=tagged_records,
            calibration=calibration,
            fps=fps,
            out_dir=full_dir,
            title_badge=f"{name.upper()} (TAM)",
            max_rail_mm=max_rail_mm,
            max_speed_plot=max_speed_plot,
            source_start_frame=src_start_frame,
            clip_start_rel=0,
            clip_end_rel=len(tagged_records) - 1,
            crop_y=crop_y,
            expected_speed_mm_s=None,
            save_raw_clip=False,
        )

    # Her bir temiz geçişi ayrı klasöre böl, kendi taze Kalman filtresiyle doğrula ve render et
    pad_frames = round(0.4 * fps)
    pass_results: list[dict[str, object]] = []
    for p in selected_passes:
        p_dir = split_dir / p.label
        c0 = max(0, p.start_frame - pad_frames)
        c1 = min(len(obs) - 1, p.end_frame + pad_frames)

        # Klipte zamanı 0'dan başlatıp bağımsız 3B Kalman profilini üret
        sub_obs = [
            PomponObservation(
                frame_idx=k,
                timestamp_sec=k / fps,
                detection=obs[c0 + k].detection,
                eq_diam_px=obs[c0 + k].eq_diam_px,
                area_px=obs[c0 + k].area_px,
            )
            for k in range(c1 - c0 + 1)
        ]
        sub_records_raw = compute_rig_kinematics(
            observations=sub_obs,
            calibration=calibration,
            fps=fps,
        )
        sub_records = [
            RigFrameRecord(
                frame_idx=r.frame_idx,
                timestamp_sec=r.timestamp_sec,
                detected=r.detected,
                cx=r.cx,
                cy=r.cy,
                box_x=r.box_x,
                box_y=r.box_y,
                box_w=r.box_w,
                box_h=r.box_h,
                eq_diam_px=r.eq_diam_px,
                s_mm=tagged_records[c0 + r.frame_idx].s_mm,
                x_mm=r.x_mm,
                y_mm=r.y_mm,
                z_mm=r.z_mm,
                z_pinhole_mm=r.z_pinhole_mm,
                z_plane_mm=r.z_plane_mm,
                discrepancy_pct=r.discrepancy_pct,
                v_raw_mm_s=r.v_raw_mm_s,
                v_kalman_mm_s=r.v_kalman_mm_s,
                vx_mm_s=r.vx_mm_s,
                vy_mm_s=r.vy_mm_s,
                vz_mm_s=r.vz_mm_s,
                is_stationary=r.is_stationary,
                pass_label=p.label,
            )
            for r in sub_records_raw
        ]
        write_speed_profile_csv(sub_records, p_dir / "speed_profile_3d.csv")

        ann_path, raw_path = render_clip_and_annotated(
            video_path=video_path,
            records=sub_records,
            calibration=calibration,
            fps=fps,
            out_dir=p_dir,
            title_badge=f"{name.upper()} | {p.label.upper()}",
            max_rail_mm=max_rail_mm,
            max_speed_plot=max_speed_plot,
            source_start_frame=src_start_frame + c0,
            clip_start_rel=0,
            clip_end_rel=len(sub_records) - 1,
            crop_y=crop_y,
            expected_speed_mm_s=p.expected_speed_mm_s,
            save_raw_clip=True,
        )

        # Klip bazlı bağımsız plato hızı doğrulaması
        inner_0 = p.start_frame - c0
        inner_1 = p.end_frame - c0
        span = max(1, inner_1 - inner_0)
        m0 = inner_0 + int(0.30 * span)
        m1 = max(m0 + 1, inner_0 + int(0.70 * span))
        clip_plateau_kf = float(np.median([r.v_kalman_mm_s for r in sub_records[m0 : m1 + 1]]))

        item: dict[str, object] = {
            **asdict(p),
            "clip_plateau_kalman_mm_s": round(clip_plateau_kf, 2),
            "annotated_video": str(ann_path),
            "raw_clip_video": str(raw_path) if raw_path else None,
            "csv_path": str(p_dir / "speed_profile_3d.csv"),
        }
        (p_dir / "pass_metrics.json").write_text(
            json.dumps(item, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        pass_results.append(item)
        logger.info(
            "  -> %-12s | mesafe=%5.1f mm | plato=%5.2f mm/s (ham=%5.2f) | ref=%s",
            p.label,
            p.distance_mm,
            p.plateau_speed_mm_s,
            p.raw_plateau_speed_mm_s,
            f"{p.expected_speed_mm_s:.1f}" if p.expected_speed_mm_s else "-",
        )

    summary_payload: dict[str, object] = {
        "experiment": name,
        "source_video": str(video_path),
        "frame_size": list(frame_size),
        "fps": fps,
        "total_frames": len(obs),
        "detected_frames": sum(1 for o in obs if o.detection is not None),
        "calibration": {
            "rod_spacing_px": round(calibration.rod_spacing_px, 2),
            "rail_angle_deg": round(math.degrees(calibration.rail_angle_rad), 3),
            "f_px": round(calibration.intrinsics.f_px, 2),
            "z_rod_mm": round(calibration.z_rod_mm, 1),
            "z_plane_mm": round(calibration.z_plane_mm, 1),
            "scale_px_per_mm": round(calibration.scale_px_per_mm, 4),
            "source": calibration.calibration_source,
        },
        "total_detected_passes": len(all_passes),
        "exported_clean_passes": len(selected_passes),
        "all_passes": [asdict(p) for p in all_passes],
        "exported_passes": pass_results,
    }
    (full_dir / "pass_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary_payload


def build_parser() -> argparse.ArgumentParser:
    """Komut satırı argüman ayrıştırıcısını kurar."""
    parser = argparse.ArgumentParser(
        prog="process-rig-videos",
        description="Düzenek videolarını 3B hız boru hattıyla işler ve gidiş/geliş olarak böler.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/duzenek_analiz"),
        help="Tüm çıktı klasörlerinin yazılacağı kök dizin.",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=Path("/home/kadir/Videolar/Kayitlar"),
        help="Kaynak kayıt videolarının bulunduğu dizin.",
    )
    parser.add_argument(
        "--skip-early-raw",
        action="store_true",
        help="Orijinal 24 dk kayıttaki 20:51 öncesi erken deneyleri atla.",
    )
    parser.add_argument(
        "--only-early",
        action="store_true",
        help="Yalnızca erken deneyleri (Deney 1 ve Deney 2) işle.",
    )
    return parser


def main() -> None:
    """Toplu düzenek video analizini çalıştırır."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    args = build_parser().parse_args()
    rec_dir: Path = args.recordings_dir
    out_root: Path = args.output_root
    out_root.mkdir(parents=True, exist_ok=True)

    # 450 mm deneyindeki ESP32 komut hızları (8000..32000 step/s, +4000 step/s -> 20..80 mm/s)
    exp3_cmd_speeds = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0] + [80.0] * 15
    # 600 mm yavaş deneydeki ESP32 komut hızları (2000, 3000 step/s -> 5.0, 7.5 mm/s)
    exp2_cmd_speeds = [5.0, 7.5]

    all_summaries: list[dict[str, object]] = []

    if not args.only_early:
        siyah_path = rec_dir / "20261115_173021_kirpilmis_siyah.mp4"
        if siyah_path.exists():
            all_summaries.append(
                process_experiment(
                    name="01_kirpilmis_siyah",
                    video_path=siyah_path,
                    output_root=out_root,
                    expected_speeds_mm_s=exp3_cmd_speeds,
                    only_full_strokes=True,
                    max_rail_mm=500.0,
                    max_speed_plot=90.0,
                    min_distance_mm=150.0,
                )
            )

        crop_path = rec_dir / "20261115_173021_kirpilmis_crop.mp4"
        if crop_path.exists():
            all_summaries.append(
                process_experiment(
                    name="02_kirpilmis_crop",
                    video_path=crop_path,
                    output_root=out_root,
                    expected_speeds_mm_s=exp3_cmd_speeds,
                    only_full_strokes=True,
                    max_rail_mm=500.0,
                    max_speed_plot=90.0,
                    min_distance_mm=150.0,
                )
            )

    raw_path = rec_dir / "20261115_173021.mp4"
    crop_cache = out_root / "_cropped_sources"
    d2_cached = crop_cache / "deney2_600mm_crop.mp4"
    d1_cached = crop_cache / "deney1_200mm_crop.mp4"
    if not args.skip_early_raw and (raw_path.exists() or d2_cached.exists()):
        # Deney 2: 600 mm yavaş gidiş (5.0 mm/s) + geliş (7.5 mm/s) -> 12:34..16:07
        use_d2_cache = d2_cached.exists()
        all_summaries.append(
            process_experiment(
                name="03_deney2_600mm_yavas",
                video_path=d2_cached if use_d2_cache else raw_path,
                output_root=out_root,
                start_sec=0.0 if use_d2_cache else 754.0,
                end_sec=None if use_d2_cache else 967.0,
                crop_y=None if use_d2_cache else (1108, 1754),
                expected_speeds_mm_s=exp2_cmd_speeds,
                only_full_strokes=True,
                max_rail_mm=650.0,
                max_speed_plot=20.0,
                min_distance_mm=250.0,
            )
        )
        # Deney 1: 200 mm erken git-gel testi -> 01:32..03:54
        use_d1_cache = d1_cached.exists()
        all_summaries.append(
            process_experiment(
                name="04_deney1_200mm",
                video_path=d1_cached if use_d1_cache else raw_path,
                output_root=out_root,
                start_sec=0.0 if use_d1_cache else 92.0,
                end_sec=None if use_d1_cache else 234.0,
                crop_y=None if use_d1_cache else (1108, 1754),
                expected_speeds_mm_s=None,
                only_full_strokes=True,
                max_rail_mm=300.0,
                max_speed_plot=60.0,
                min_distance_mm=120.0,
            )
        )

    master_json = out_root / "tum_deneyler_ozet.json"
    master_json.write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info("=== TÜM DENEYLER TAMAMLANDI -> %s ===", master_json)


if __name__ == "__main__":
    main()
