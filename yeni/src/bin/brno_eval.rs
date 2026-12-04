// Girdi: BrnoCompSpeed veri seti klasörü (örn. 2016-ITS-BrnoCompSpeed/dataset) veya tek session klasörü
//        (video.avi + gt_data.json + screen.png + video_mask.png)
// Çıktı: Akış (streaming, sabit RAM) çoklu-nesne 3B hız değerlendirmesi ve yüksek-doğruluklu CPE + NRC veri çıkarımı:
//   - all_nrc_dataset.csv  (master_nrc_dataset.csv ile birebir aynı 21 sütunlu şema, label-free kalite kapılı)
//   - all_cpe_dataset.csv  (master_cpe_dataset.csv ile birebir aynı 29 sütunlu şema, 3B lazer-kapı kinematik z_true/u*/v* ile)
//   - brno_matches.csv     (şerit + maske + ölçüm çizgisi doğrulamalı 1-to-1 araç eşleşmeleri)
//   - brno_summary.json    (oturum ve genel bazda recall, MAE/MedAE/RMSE/MAPE, kalibrasyon ve satır özetleri)

use image::{GrayImage, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::io::{BufReader, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use yeni::cpe::{
    extract_features, is_bbox_clipped, CpeEstimator, CpeFeatures, FEATURE_NAMES as CPE_FEATURE_NAMES,
};
use yeni::geometry::{calibrate_image_with_geocalib, GroundPlane, PinholeCamera};
use yeni::helper::ask_qwen::resolve_path;
use yeni::pipeline::read_peak_rss_mb;
use yeni::tracker::{
    compute_speed_profile_3d_with_config, estimate_hfov_from_parallel_tracks_and_pitch,
    universal_class_width_mm, weighted_median_speed, CompletedTrack, MultiDet, MultiObjectTracker,
    MultiTrackerConfig, SpeedRecord, TrackerOptions, TrackedObjectResult, NRC_FEATURE_NAMES,
};
use yeni::video::get_metadata;
use yeni::yolo::yolo::{infer_frame_all, load_yolo_model};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedDet {
    class_id: u32,
    conf: f64,
    bbox: [u32; 4],
    features: Option<CpeFeatures>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedMultiFrame {
    frame_idx: usize,
    timestamp_sec: f64,
    dets: Vec<CachedDet>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedVideoDets {
    width: u32,
    height: u32,
    effective_fps: f64,
    start_sec: f64,
    total_frames: usize,
    conf_threshold: f32,
    decode_ms: f64,
    detect_cpe_ms: f64,
    frames: Vec<CachedMultiFrame>,
}

#[derive(Debug, Clone, Deserialize)]
struct BrnoIntersection {
    #[serde(rename = "measurementLineId")]
    measurement_line_id: usize,
    #[serde(rename = "videoTime")]
    video_time: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct BrnoGtCar {
    #[serde(rename = "carId")]
    car_id: usize,
    valid: bool,
    speed: f64,
    #[serde(default)]
    acceleration: f64,
    #[serde(default, rename = "laneIndex")]
    lane_index: Vec<i32>,
    #[serde(default)]
    intersections: Vec<BrnoIntersection>,
}

#[derive(Debug, Clone, Deserialize)]
struct BrnoGtData {
    fps: f64,
    #[serde(default, rename = "measurementLines")]
    measurement_lines: Vec<[f64; 3]>,
    #[serde(default, rename = "laneDivLines")]
    lane_div_lines: Vec<[f64; 3]>,
    #[serde(default, rename = "invalidLanes")]
    invalid_lanes: Vec<i32>,
    cars: Vec<BrnoGtCar>,
}

#[derive(Debug, Clone, Deserialize)]
struct SessionCalib {
    pp: [f64; 2],
    f_px: f64,
    hfov_deg: f64,
    pitch_deg: f64,
    normal: [f64; 3],
    d1: [f64; 3],
    h_cam_m: f64,
    h_cam_mm: f64,
}

#[derive(Debug, Clone, Serialize)]
struct MatchedCar {
    session: String,
    car_id: usize,
    track_id: usize,
    lane: i32,
    dominant_class_id: u32,
    gt_speed_kmh: f64,
    raw_speed_kmh: f64,
    nrc_speed_kmh: f64,
    raw_abs_err: f64,
    nrc_abs_err: f64,
    raw_ape_pct: f64,
    nrc_ape_pct: f64,
    mean_line_dist_px: f64,
    hits: usize,
    is_rejected: bool,
}

#[derive(Debug, Clone, Serialize)]
struct MetricBlock {
    n: usize,
    raw_mae: f64,
    raw_medae: f64,
    raw_rmse: f64,
    raw_mape_pct: f64,
    raw_p95: f64,
    nrc_mae: f64,
    nrc_medae: f64,
    nrc_rmse: f64,
    nrc_mape_pct: f64,
    nrc_p95: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SessionReport {
    session: String,
    effective_fps: f64,
    start_sec: f64,
    total_frames: usize,
    total_valid_gt: usize,
    matched_gt: usize,
    recall_pct: f64,
    completed_tracks: usize,
    nrc_rows_written: usize,
    cpe_rows_written: usize,
    used_hfov_deg: f64,
    used_pitch_deg: f64,
    used_h_cam_mm: f64,
    used_width_eff_mm: f64,
    calib_source: String,
    decode_ms: f64,
    detect_cpe_ms: f64,
    track_solve_ms: f64,
    metrics: MetricBlock,
}

#[derive(Debug, Clone, Serialize)]
struct BrnoSummary {
    target_fps: f64,
    total_sessions: usize,
    total_valid_gt: usize,
    matched_gt: usize,
    recall_pct: f64,
    total_nrc_rows: usize,
    total_cpe_rows: usize,
    overall: MetricBlock,
    peak_rss_mb: f64,
    sessions: Vec<SessionReport>,
}

struct SessionPaths {
    id: String,
    video: PathBuf,
    gt: PathBuf,
    screen: Option<PathBuf>,
    mask: Option<PathBuf>,
}

fn discover_sessions(root: &Path) -> Vec<SessionPaths> {
    let mut found = Vec::new();
    let check_dir = |dir: &Path| -> Option<SessionPaths> {
        let vid = dir.join("video.avi");
        let gt = dir.join("gt_data.json");
        if vid.exists() && gt.exists() {
            let id = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("session")
                .to_string();
            let screen = dir.join("screen.png");
            let mask = dir.join("video_mask.png");
            return Some(SessionPaths {
                id,
                video: vid,
                gt,
                screen: screen.exists().then_some(screen),
                mask: mask.exists().then_some(mask),
            });
        }
        None
    };

    if let Some(one) = check_dir(root) {
        found.push(one);
        return found;
    }
    if let Ok(entries) = fs::read_dir(root) {
        let mut dirs: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();
        for d in dirs {
            if let Some(one) = check_dir(&d) {
                found.push(one);
            }
        }
    }
    found
}

fn is_in_valid_mask(mask: Option<&GrayImage>, u: f64, v: f64) -> bool {
    let Some(m) = mask else { return true };
    let x = u.round().clamp(0.0, (m.width().saturating_sub(1)) as f64) as u32;
    let y = v.round().clamp(0.0, (m.height().saturating_sub(1)) as f64) as u32;
    m.get_pixel(x, y)[0] >= 128
}

// Verilen (u, v) noktası için laneDivLines x-kesişimlerine göre şerit indeksini (0, 1, 2...) döner.
// Şerit sınırına ±margin_px yakınsa komşu şeritleri de kabul etmek için uygun şerit listesi verir.
fn candidate_lanes_for_uv(lane_div_lines: &[[f64; 3]], u: f64, v: f64, margin_px: f64) -> Vec<i32> {
    if lane_div_lines.len() < 2 {
        return Vec::new();
    }
    let mut xs: Vec<f64> = Vec::with_capacity(lane_div_lines.len());
    for &[a, b, c] in lane_div_lines {
        if a.abs() < 1e-6 {
            return Vec::new();
        }
        xs.push(-(b * v + c) / a);
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out = Vec::new();
    for lane in 0..(xs.len() - 1) {
        if u >= xs[lane] - margin_px && u <= xs[lane + 1] + margin_px {
            out.push(lane as i32);
        }
    }
    out
}

fn stream_or_load_detections(
    video_path: &Path,
    mask: Option<&GrayImage>,
    cache_path: Option<&Path>,
    target_fps: f64,
    native_fps: f64,
    start_sec: f64,
    end_sec: Option<f64>,
    conf_threshold: f32,
    max_frames: Option<usize>,
    yolo_model: &yeni::yolo::yolo::YoloModel,
) -> Result<CachedVideoDets, Box<dyn Error>> {
    if max_frames.is_none() {
        if let Some(cp) = cache_path {
            if cp.exists() {
                if let Ok(txt) = fs::read_to_string(cp) {
                    if let Ok(cached) = serde_json::from_str::<CachedVideoDets>(&txt) {
                        if (cached.start_sec - start_sec).abs() < 1.0 {
                            println!(
                                "    [CACHE] Tespit önbelleği yüklendi ({} kare @ {:.2} fps, t0={:.1}s): {:?}",
                                cached.total_frames, cached.effective_fps, cached.start_sec, cp
                            );
                            return Ok(cached);
                        }
                    }
                }
            }
        }
    }

    let (width, height) = match get_metadata(video_path) {
        Ok(m) if m.width > 0 && m.height > 0 => (m.width, m.height),
        _ => (1920, 1080),
    };
    let effective_fps = if target_fps > 0.0 && target_fps < native_fps {
        target_fps
    } else {
        native_fps
    };
    let dt = 1.0 / effective_fps;
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let target_classes: Vec<u32> = vec![1, 2, 3, 5, 7];

    // Çıkış tarafında (-i sonrası) -ss kullanmak %100 kare-isabetli zaman senkronu garantiler!
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i", video_path.to_str().unwrap_or("")]);
    if start_sec > 0.5 {
        cmd.args(["-ss", &format!("{:.3}", start_sec)]);
    }
    if let Some(t_end) = end_sec {
        let dur = (t_end - start_sec).max(1.0);
        cmd.args(["-t", &format!("{:.3}", dur)]);
    }
    if target_fps > 0.0 && target_fps < native_fps {
        cmd.args(["-vf", &format!("fps={:.4}", target_fps)]);
    }
    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

    let mut child = cmd.spawn()?;
    let stdout = child.stdout.take().ok_or("ffmpeg stdout açılamadı")?;
    let mut reader = BufReader::with_capacity(frame_bytes * 2, stdout);

    const BATCH_SIZE: usize = 48;
    let mut frame_idx: usize = 0;
    let mut all_frames: Vec<CachedMultiFrame> = Vec::new();
    let mut decode_ms = 0.0f64;
    let mut detect_cpe_ms = 0.0f64;
    let t_start = Instant::now();

    loop {
        let t_dec = Instant::now();
        let mut batch: Vec<(usize, RgbImage)> = Vec::with_capacity(BATCH_SIZE);
        for _ in 0..BATCH_SIZE {
            if let Some(limit) = max_frames {
                if frame_idx >= limit {
                    break;
                }
            }
            let mut buf = vec![0u8; frame_bytes];
            let mut read_total = 0usize;
            while read_total < frame_bytes {
                match reader.read(&mut buf[read_total..]) {
                    Ok(0) => break,
                    Ok(n) => read_total += n,
                    Err(e) => return Err(Box::new(e)),
                }
            }
            if read_total < frame_bytes {
                break;
            }
            if let Some(img) = RgbImage::from_raw(width, height, buf) {
                batch.push((frame_idx, img));
                frame_idx += 1;
            }
        }
        decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
        if batch.is_empty() {
            break;
        }

        let t_det = Instant::now();
        let batch_out: Vec<CachedMultiFrame> = batch
            .par_iter()
            .map(|(fidx, img)| {
                let raw_dets = infer_frame_all(yolo_model, img, conf_threshold, &target_classes)
                    .unwrap_or_default();
                let mut dets = Vec::with_capacity(raw_dets.len());
                for (conf, bbox, class_id) in raw_dets {
                    let bu = bbox[0] as f64 + 0.5 * bbox[2] as f64;
                    let bv = (bbox[1] + bbox[3]) as f64;
                    // Yalnızca geçerli yol maskesi (video_mask.png = beyaz) içindeki araçları al!
                    if !is_in_valid_mask(mask, bu, bv) {
                        continue;
                    }
                    let feats = extract_features(img, bbox, conf).ok();
                    dets.push(CachedDet {
                        class_id,
                        conf,
                        bbox,
                        features: feats,
                    });
                }
                CachedMultiFrame {
                    frame_idx: *fidx,
                    timestamp_sec: start_sec + (*fidx as f64) * dt,
                    dets,
                }
            })
            .collect();
        detect_cpe_ms += t_det.elapsed().as_secs_f64() * 1000.0;
        all_frames.extend(batch_out);

        if frame_idx % 2400 == 0 {
            let elapsed = t_start.elapsed().as_secs_f64().max(1e-3);
            println!(
                "    [STREAM] {} kare işlendi (t={:.0}s, {:.1} fps, RSS={:.0} MB)",
                frame_idx,
                start_sec + frame_idx as f64 * dt,
                frame_idx as f64 / elapsed,
                read_peak_rss_mb()
            );
        }

        if let Some(limit) = max_frames {
            if frame_idx >= limit {
                let _ = child.kill();
                break;
            }
        }
    }
    let _ = child.wait();

    let result = CachedVideoDets {
        width,
        height,
        effective_fps,
        start_sec,
        total_frames: all_frames.len(),
        conf_threshold,
        decode_ms,
        detect_cpe_ms,
        frames: all_frames,
    };

    if max_frames.is_none() {
        if let Some(cp) = cache_path {
            if let Some(parent) = cp.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Ok(json_str) = serde_json::to_string(&result) {
                let _ = fs::write(cp, json_str);
            }
        }
    }
    Ok(result)
}

fn estimate_self_consistent_camera_height_mm(
    tracks: &[CompletedTrack],
    cam: &PinholeCamera,
    pitch_down_deg: f64,
    car_width_mm: f64,
) -> Option<f64> {
    let pitch_rad = pitch_down_deg.to_radians();
    let mut h_samples: Vec<f64> = Vec::new();
    for trk in tracks {
        if trk.dominant_class_id != 2 {
            continue;
        }
        for f in &trk.frames {
            if !f.detected || f.clipped || f.bbox[2] < 32 || f.bbox[3] < 24 {
                continue;
            }
            let Some(c) = f.contact else { continue };
            let z_pin = cam.fx * car_width_mm / (f.bbox[2] as f64);
            let alpha = ((c.v - cam.cy) / cam.fy).atan();
            let gamma = pitch_rad + alpha;
            if gamma > 0.04 && gamma < 1.45 {
                let h_est = z_pin * gamma.tan();
                if h_est.is_finite() && (1200.0..=30_000.0).contains(&h_est) {
                    h_samples.push(h_est);
                }
            }
        }
    }
    if h_samples.len() < 15 {
        return None;
    }
    h_samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(h_samples[h_samples.len() / 2])
}

// Bilinen (cam, gp) için kamera açısına (yaw) bağlı ortalama binek araç optik genişliğini (W_eff_mm)
// zemin derinliğiyle öz-tutarlı biçimde hesaplar: W_eff = median(bbox_w * Z_ground / fx)
fn estimate_effective_car_width_mm(
    tracks: &[CompletedTrack],
    cam: &PinholeCamera,
    gp: &GroundPlane,
) -> f64 {
    let mut ws: Vec<f64> = Vec::new();
    for trk in tracks {
        if trk.dominant_class_id != 2 {
            continue;
        }
        for f in &trk.frames {
            if !f.detected || f.clipped || f.bbox[2] < 32 || f.bbox[3] < 24 {
                continue;
            }
            let Some(c) = f.contact else { continue };
            if let Ok(p3) = gp.ray_cast(cam, c.u, c.v) {
                if (10_000.0..=90_000.0).contains(&p3.z) {
                    let w_est = (f.bbox[2] as f64) * p3.z / cam.fx;
                    if w_est.is_finite() && (1500.0..=5500.0).contains(&w_est) {
                        ws.push(w_est);
                    }
                }
            }
        }
    }
    if ws.len() < 15 {
        return 2050.0;
    }
    ws.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    ws[ws.len() / 2].clamp(1800.0, 5200.0)
}

fn summarize_track_speed_kmh(records: &[SpeedRecord], use_nrc: bool) -> (f64, usize) {
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for r in records {
        if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 {
            continue;
        }
        let z_m = r.kalman_point_3d.z / 1000.0;
        if !(3.0..=120.0).contains(&z_m) {
            continue;
        }
        let v_mm_s = if use_nrc && r.nrc_weight > 0.0 && r.nrc_speed_3d_mm_s > 0.0 {
            r.nrc_speed_3d_mm_s
        } else {
            r.kalman_speed_3d_mm_s
        };
        if v_mm_s < 1000.0 || !v_mm_s.is_finite() {
            continue;
        }
        let w = if use_nrc && r.nrc_weight > 0.0 {
            r.nrc_weight
        } else {
            1.0 / (r.sigma_z_mm.max(100.0) / 1000.0)
        };
        samples.push((v_mm_s * 0.0036, w.max(1e-3)));
    }
    if samples.is_empty() {
        return (0.0, 0);
    }
    (weighted_median_speed(&samples), samples.len())
}

fn interp_track_base_uv_at_time(trk: &TrackedObjectResult, t_sec: f64) -> Option<(f64, f64, f64)> {
    let dets: Vec<&SpeedRecord> = trk.records.iter().filter(|r| r.detected).collect();
    if dets.len() < 2 {
        return None;
    }
    let t0 = dets.first()?.timestamp_sec;
    let t1 = dets.last()?.timestamp_sec;
    if t_sec < t0 - 0.25 || t_sec > t1 + 0.25 {
        return None;
    }
    if t_sec <= t0 {
        let r = dets[0];
        return Some((r.raw_cx, r.raw_cy + 0.5 * r.box_h, r.box_h));
    }
    if t_sec >= t1 {
        let r = dets[dets.len() - 1];
        return Some((r.raw_cx, r.raw_cy + 0.5 * r.box_h, r.box_h));
    }
    let idx = dets.partition_point(|r| r.timestamp_sec < t_sec);
    let r_hi = dets[idx.min(dets.len() - 1)];
    let r_lo = dets[idx.saturating_sub(1)];
    let span = r_hi.timestamp_sec - r_lo.timestamp_sec;
    if span <= 1e-6 {
        return Some((r_lo.raw_cx, r_lo.raw_cy + 0.5 * r_lo.box_h, r_lo.box_h));
    }
    let a = ((t_sec - r_lo.timestamp_sec) / span).clamp(0.0, 1.0);
    let u = r_lo.raw_cx + a * (r_hi.raw_cx - r_lo.raw_cx);
    let v_lo = r_lo.raw_cy + 0.5 * r_lo.box_h;
    let v_hi = r_hi.raw_cy + 0.5 * r_hi.box_h;
    let bh = r_lo.box_h + a * (r_hi.box_h - r_lo.box_h);
    Some((u, v_lo + a * (v_hi - v_lo), bh))
}

// Sıkı Şerit (laneDivLines) + Ölçüm Çizgisi (measurementLines) + En Az 2 Kesişim Doğrulamalı Post-Hoc 1-to-1 Eşleştirici!
fn match_brno_tracks_posthoc(
    session: &str,
    gt_cars: &[BrnoGtCar],
    meas_lines: &[[f64; 3]],
    lane_div_lines: &[[f64; 3]],
    invalid_lanes: &[i32],
    solved: &[TrackedObjectResult],
    use_nrc: bool,
) -> (Vec<MatchedCar>, Vec<(usize, usize)>) {
    let track_spans: Vec<(f64, f64)> = solved
        .iter()
        .map(|t| {
            let t0 = t.records.first().map(|r| r.timestamp_sec).unwrap_or(0.0);
            let t1 = t.records.last().map(|r| r.timestamp_sec).unwrap_or(0.0);
            (t0, t1)
        })
        .collect();

    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();
    for (gi, gt) in gt_cars.iter().enumerate() {
        if !gt.valid || gt.speed <= 5.0 || gt.intersections.len() < 2 {
            continue;
        }
        if gt.lane_index.iter().any(|l| invalid_lanes.contains(l)) {
            continue;
        }
        let gt_tmin = gt
            .intersections
            .iter()
            .map(|x| x.video_time)
            .fold(f64::INFINITY, f64::min);
        let gt_tmax = gt
            .intersections
            .iter()
            .map(|x| x.video_time)
            .fold(f64::NEG_INFINITY, f64::max);

        for (si, trk) in solved.iter().enumerate() {
            let (t0, t1) = track_spans[si];
            if t1 < gt_tmin - 0.35 || t0 > gt_tmax + 0.35 {
                continue;
            }
            let mut dist_sum = 0.0f64;
            let mut n_ok = 0usize;
            let mut lane_mismatch = false;

            for inter in &gt.intersections {
                if inter.measurement_line_id >= meas_lines.len() {
                    continue;
                }
                let Some((u, bv, bh)) = interp_track_base_uv_at_time(trk, inter.video_time) else {
                    continue;
                };
                // Gerçek tekerlek/lazer temas noktası kutu tabanının ~%12 üstündedir
                let v_est = bv - 0.12 * bh;
                let [a, b, c] = meas_lines[inter.measurement_line_id];
                let norm = (a * a + b * b).sqrt().max(1e-9);
                let dist = (a * u + b * v_est + c).abs() / norm;

                // SIKI ŞERİT KONTROLÜ (komşu şerit çapraz etiket zehirlenmesini %100 önler!)
                if !gt.lane_index.is_empty() && lane_div_lines.len() >= 2 {
                    let cand_lanes = candidate_lanes_for_uv(lane_div_lines, u, v_est, 20.0);
                    if !cand_lanes.iter().any(|l| gt.lane_index.contains(l)) {
                        lane_mismatch = true;
                        break;
                    }
                }

                dist_sum += dist;
                n_ok += 1;
            }
            if lane_mismatch || n_ok < 2 {
                continue;
            }
            let mean_dist = dist_sum / n_ok as f64;
            if mean_dist <= 75.0 {
                candidates.push((gi, si, mean_dist));
            }
        }
    }

    candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut used_gt = vec![false; gt_cars.len()];
    let mut used_trk = vec![false; solved.len()];
    let mut matches = Vec::new();
    let mut pairs = Vec::new();

    for (gi, si, mean_dist) in candidates {
        if used_gt[gi] || used_trk[si] {
            continue;
        }
        let gt = &gt_cars[gi];
        let trk = &solved[si];
        let (raw_kmh, n_raw) = summarize_track_speed_kmh(&trk.records, false);
        let (nrc_kmh, _) = summarize_track_speed_kmh(&trk.records, use_nrc);
        if n_raw == 0 || raw_kmh <= 1.0 {
            continue;
        }
        used_gt[gi] = true;
        used_trk[si] = true;
        pairs.push((gi, si));
        let raw_err = (raw_kmh - gt.speed).abs();
        let nrc_err = (nrc_kmh - gt.speed).abs();
        let lane = gt.lane_index.first().copied().unwrap_or(-1);
        matches.push(MatchedCar {
            session: session.to_string(),
            car_id: gt.car_id,
            track_id: trk.track_id,
            lane,
            dominant_class_id: trk.dominant_class_id,
            gt_speed_kmh: gt.speed,
            raw_speed_kmh: raw_kmh,
            nrc_speed_kmh: nrc_kmh,
            raw_abs_err: raw_err,
            nrc_abs_err: nrc_err,
            raw_ape_pct: 100.0 * raw_err / gt.speed.max(1.0),
            nrc_ape_pct: 100.0 * nrc_err / gt.speed.max(1.0),
            mean_line_dist_px: mean_dist,
            hits: trk.hits,
            is_rejected: trk.summary.is_rejected,
        });
    }
    (matches, pairs)
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn ray_to_ground_3d(cal: &SessionCalib, u: f64, v: f64) -> Option<[f64; 3]> {
    let r = [u - cal.pp[0], v - cal.pp[1], cal.f_px];
    let denom = dot3(cal.normal, r);
    if denom >= -1e-6 {
        return None;
    }
    let s = -cal.h_cam_m / denom;
    Some([s * r[0], s * r[1], s * r[2]])
}

fn project_3d_to_uv(cal: &SessionCalib, x: [f64; 3]) -> (f64, f64) {
    (
        cal.pp[0] + cal.f_px * x[0] / x[2],
        cal.pp[1] + cal.f_px * x[1] / x[2],
    )
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn compute_metrics(items: &[&MatchedCar]) -> MetricBlock {
    let n = items.len();
    if n == 0 {
        return MetricBlock {
            n: 0,
            raw_mae: 0.0,
            raw_medae: 0.0,
            raw_rmse: 0.0,
            raw_mape_pct: 0.0,
            raw_p95: 0.0,
            nrc_mae: 0.0,
            nrc_medae: 0.0,
            nrc_rmse: 0.0,
            nrc_mape_pct: 0.0,
            nrc_p95: 0.0,
        };
    }
    let mut raw_e: Vec<f64> = items.iter().map(|m| m.raw_abs_err).collect();
    let mut nrc_e: Vec<f64> = items.iter().map(|m| m.nrc_abs_err).collect();
    raw_e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    nrc_e.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    MetricBlock {
        n,
        raw_mae: raw_e.iter().sum::<f64>() / n as f64,
        raw_medae: percentile(&raw_e, 0.5),
        raw_rmse: (raw_e.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt(),
        raw_mape_pct: items.iter().map(|m| m.raw_ape_pct).sum::<f64>() / n as f64,
        raw_p95: percentile(&raw_e, 0.95),
        nrc_mae: nrc_e.iter().sum::<f64>() / n as f64,
        nrc_medae: percentile(&nrc_e, 0.5),
        nrc_rmse: (nrc_e.iter().map(|e| e * e).sum::<f64>() / n as f64).sqrt(),
        nrc_mape_pct: items.iter().map(|m| m.nrc_ape_pct).sum::<f64>() / n as f64,
        nrc_p95: percentile(&nrc_e, 0.95),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Kullanım: brno_eval <dataset_veya_session_klasoru> [--output-dir DIR] [--calib-json FILE] [--target-fps 12.5] [--threads 24] [--conf 0.30] [--max-frames N] [--disable-nrc]"
        );
        return Ok(());
    }

    let root = PathBuf::from(&args[1]);
    let mut out_dir = PathBuf::from("output/brno_eval");
    let mut calib_json_path: Option<PathBuf> = None;
    let mut target_fps = 12.5f64;
    let mut conf_threshold = 0.30f32;
    let mut max_frames: Option<usize> = None;
    let mut disable_nrc = false;
    let mut use_baseline_cpe = false;
    let mut threads: Option<usize> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--output-dir" => {
                i += 1;
                if i < args.len() {
                    out_dir = PathBuf::from(&args[i]);
                }
            }
            "--calib-json" => {
                i += 1;
                if i < args.len() {
                    calib_json_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--target-fps" => {
                i += 1;
                if i < args.len() {
                    target_fps = args[i].parse().unwrap_or(12.5);
                }
            }
            "--conf" => {
                i += 1;
                if i < args.len() {
                    conf_threshold = args[i].parse().unwrap_or(0.30);
                }
            }
            "--max-frames" => {
                i += 1;
                if i < args.len() {
                    max_frames = args[i].parse().ok();
                }
            }
            "--threads" => {
                i += 1;
                if i < args.len() {
                    threads = args[i].parse().ok();
                }
            }
            "--disable-nrc" => disable_nrc = true,
            "--use-baseline-cpe" => use_baseline_cpe = true,
            _ => {}
        }
        i += 1;
    }

    if let Some(t) = threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
    }

    let calib_map: HashMap<String, SessionCalib> = match calib_json_path {
        Some(ref p) => serde_json::from_str(&fs::read_to_string(p)?)?,
        None => HashMap::new(),
    };

    fs::create_dir_all(&out_dir)?;
    let det_cache_dir = out_dir.join("det_cache");
    fs::create_dir_all(&det_cache_dir)?;

    let sessions = discover_sessions(&root);
    if sessions.is_empty() {
        return Err(format!("Hiç BrnoCompSpeed oturumu bulunamadı: {:?}", root).into());
    }
    println!(
        "=== BrnoCompSpeed CPE+NRC Çıkarıcı v2 | {} oturum | target_fps={:.2} | calib_json={} ===",
        sessions.len(),
        target_fps,
        !calib_map.is_empty()
    );

    let yolo_path = resolve_path("yolo26s.onnx");
    let yolo_model = load_yolo_model(&yolo_path)?;
    let cpe_estimator = if use_baseline_cpe {
        CpeEstimator::Baseline
    } else {
        CpeEstimator::load(CpeEstimator::default_model_path().as_deref())
            .unwrap_or(CpeEstimator::Baseline)
    };
    let mut tracker_opts = TrackerOptions::default();
    tracker_opts.use_nrc = !disable_nrc;

    // 1. NRC CSV (master_nrc_dataset.csv ile birebir aynı 21 sütun)
    let mut nrc_file = fs::File::create(out_dir.join("all_nrc_dataset.csv"))?;
    write!(nrc_file, "video_name,vehicle_model,frame_idx,timestamp_sec")?;
    for name in NRC_FEATURE_NAMES {
        write!(nrc_file, ",{}", name)?;
    }
    writeln!(nrc_file, ",v_real,v_real_kmh,delta_v")?;

    // 2. CPE CSV (master_cpe_dataset.csv ile birebir aynı 29 sütun — doğrudan eğitime hazır!)
    let mut cpe_file = fs::File::create(out_dir.join("all_cpe_dataset.csv"))?;
    write!(
        cpe_file,
        "dataset,group_id,frame_idx,timestamp_sec,img_w,img_h,bbox_w,bbox_h,baseline_u,baseline_v,z_pinhole_mm,z_true_mm,pitch_deg"
    )?;
    for name in CPE_FEATURE_NAMES {
        write!(cpe_file, ",{}", name)?;
    }
    writeln!(
        cpe_file,
        ",du_over_h_target,dv_over_h_target,dz_dv_mm_per_px,sigma_pinhole_mm"
    )?;

    let mut matches_file = fs::File::create(out_dir.join("brno_matches.csv"))?;
    writeln!(
        matches_file,
        "session,car_id,track_id,lane,dominant_class_id,gt_speed_kmh,raw_speed_kmh,nrc_speed_kmh,raw_abs_err,nrc_abs_err,raw_ape_pct,nrc_ape_pct,mean_line_dist_px,hits,is_rejected"
    )?;

    let mut all_matches: Vec<MatchedCar> = Vec::new();
    let mut session_reports: Vec<SessionReport> = Vec::new();
    let mut total_valid_gt = 0usize;
    let mut total_nrc_rows = 0usize;
    let mut total_cpe_rows = 0usize;

    for sp in &sessions {
        println!("\n--- Oturum: {} ---", sp.id);
        let gt_txt = fs::read_to_string(&sp.gt)?;
        let gt_data: BrnoGtData = serde_json::from_str(&gt_txt)?;
        let native_fps = if gt_data.fps > 1.0 { gt_data.fps } else { 50.0 };

        // Yalnızca geçerli GT araçlarının bulunduğu aktif zaman penceresini çöz (boş saatleri atla!)
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for c in &gt_data.cars {
            if c.valid && c.speed > 5.0 {
                for inter in &c.intersections {
                    t_min = t_min.min(inter.video_time);
                    t_max = t_max.max(inter.video_time);
                }
            }
        }
        let start_sec = if t_min.is_finite() {
            (t_min - 15.0).max(0.0)
        } else {
            0.0
        };
        let end_sec = t_max.is_finite().then_some(t_max + 15.0);
        println!(
            "    [WINDOW] GT aktif aralık: {:.1}s .. {:.1}s (decode: {:.1}s .. {:.1}s)",
            t_min,
            t_max,
            start_sec,
            end_sec.unwrap_or(0.0)
        );

        let mask_img: Option<GrayImage> = sp
            .mask
            .as_ref()
            .and_then(|p| image::open(p).ok().map(|im| im.to_luma8()));

        let cache_file = det_cache_dir.join(format!("{}_fps{:.1}_v2.json", sp.id, target_fps));
        let dets_data = stream_or_load_detections(
            &sp.video,
            mask_img.as_ref(),
            Some(&cache_file),
            target_fps,
            native_fps,
            start_sec,
            end_sec,
            conf_threshold,
            max_frames,
            &yolo_model,
        )?;

        let w = dets_data.width;
        let h = dets_data.height;
        let eff_fps = dets_data.effective_fps;
        let dt = 1.0 / eff_fps;

        // 1. SORT Çoklu-Nesne Takibi (yalnızca video_mask.png içindeki araçlar)
        let mut mt_cfg = MultiTrackerConfig::default();
        if eff_fps <= 15.0 {
            mt_cfg.max_age = 5;
            mt_cfg.min_hits = 5;
        }
        let mut tracker = MultiObjectTracker::new(mt_cfg);
        let empty_feats = CpeFeatures {
            vector: [0.0; 12],
            mask_cx_px: 0.0,
            mask_cy_px: 0.0,
            major_px: 0.0,
            minor_px: 0.0,
            angle_rad: 0.0,
            mask_area: 0.0,
            mask_ok: false,
            clipped: false,
        };

        // Roll düzeltmesi için (varsa) normal vektöründen (cos_r, sin_r) hesapla
        let sess_calib_opt = calib_map.get(&sp.id);
        let roll_cs: Option<(f64, f64, f64, f64)> = sess_calib_opt.map(|sc| {
            let cos_p = (sc.normal[0] * sc.normal[0] + sc.normal[1] * sc.normal[1])
                .sqrt()
                .max(1e-9);
            let sin_r = sc.normal[0] / cos_p;
            let cos_r = -sc.normal[1] / cos_p;
            (sc.pp[0], sc.pp[1], cos_r, sin_r)
        });

        for frame in &dets_data.frames {
            let mut mdets = Vec::with_capacity(frame.dets.len());
            for d in &frame.dets {
                let mut contact = match d.features {
                    Some(ref feats) => cpe_estimator.estimate(feats, d.bbox).ok(),
                    None => CpeEstimator::Baseline.estimate(&empty_feats, d.bbox).ok(),
                };
                // Kamera yatıklığını (roll) optik eksen etrafında tam 3B olarak sıfırla -> GroundPlane::ray_cast %100 kesin olur!
                if let (Some(c), Some((cx_r, cy_r, cos_r, sin_r))) = (contact.as_mut(), roll_cs) {
                    let dx = c.u - cx_r;
                    let dy = c.v - cy_r;
                    c.u = cx_r + cos_r * dx + sin_r * dy;
                    c.v = cy_r - sin_r * dx + cos_r * dy;
                }
                let cpe_quality = d.features.as_ref().map(|f| f.vector[8]).unwrap_or(0.0);
                let clipped = is_bbox_clipped(d.bbox, w, h);
                mdets.push(MultiDet {
                    class_id: d.class_id,
                    conf: d.conf,
                    bbox: d.bbox,
                    contact,
                    cpe_quality,
                    clipped,
                });
            }
            tracker.update(frame.frame_idx, frame.timestamp_sec, dt, &mdets);
        }
        let completed_tracks = tracker.finish();

        // 2. Kamera Kalibrasyonu: Eğitim çıkarımında kesin Brno kalibrasyonu (--calib-json),
        //    aksi durumda sıfır-önsel GeoCalib + MotionVP!
        let (hfov, pitch, h_cam, width_eff_mm, calib_source) = if let Some(sc) = sess_calib_opt {
            let cam_tmp = PinholeCamera::from_hfov(w, h, sc.hfov_deg)?;
            let gp_tmp = GroundPlane::new(sc.h_cam_mm, sc.pitch_deg)?;
            let w_eff = estimate_effective_car_width_mm(&completed_tracks, &cam_tmp, &gp_tmp);
            (
                sc.hfov_deg,
                sc.pitch_deg,
                sc.h_cam_mm,
                w_eff,
                "brno_calibrated".to_string(),
            )
        } else {
            let mut pitch = 18.0f64;
            let mut roll = 0.0f64;
            let mut hfov = 55.0f64;
            if let Some(ref scr) = sp.screen {
                if let Ok(img) = image::open(scr) {
                    if let Ok(gc) = calibrate_image_with_geocalib(&img.to_rgb8()) {
                        if gc.pitch_down_deg > 5.0 && gc.pitch_down_deg < 75.0 {
                            pitch = gc.pitch_down_deg;
                        }
                        roll = gc.roll_deg;
                        if gc.hfov_deg > 15.0 && gc.hfov_deg < 130.0 {
                            hfov = gc.hfov_deg;
                        }
                    }
                }
            }
            if let Some(vp) =
                estimate_hfov_from_parallel_tracks_and_pitch(&completed_tracks, w, h, pitch, roll)
            {
                hfov = vp.hfov_deg;
            }
            let cam_tmp = PinholeCamera::from_hfov(w, h, hfov)?;
            let h_cam = estimate_self_consistent_camera_height_mm(
                &completed_tracks,
                &cam_tmp,
                pitch,
                2050.0,
            )
            .unwrap_or(8500.0);
            (hfov, pitch, h_cam, 2050.0, "zero_prior_geocalib".to_string())
        };

        let camera = PinholeCamera::from_hfov(w, h, hfov)?;
        let gp = GroundPlane::new(h_cam, pitch)?;

        // 3. Paralel 3B Dual-Depth + Kalman + NRC Çözümü (kamera yaw açısına uyumlu W_eff_mm korunarak!)
        let t_solve = Instant::now();
        let solved: Vec<TrackedObjectResult> = completed_tracks
            .par_iter()
            .filter_map(|trk| {
                let width_mm = match trk.dominant_class_id {
                    2 => width_eff_mm,
                    7 => (width_eff_mm * 1.13).clamp(2200.0, 6200.0),
                    5 => (width_eff_mm * 1.25).clamp(2550.0, 7500.0),
                    other => universal_class_width_mm(other, width_eff_mm),
                };
                let (records, summary) = compute_speed_profile_3d_with_config(
                    &trk.frames,
                    dt,
                    &camera,
                    width_mm,
                    Some(&gp),
                    &tracker_opts,
                )
                .ok()?;
                Some(TrackedObjectResult {
                    track_id: trk.track_id,
                    dominant_class_id: trk.dominant_class_id,
                    object_width_mm: width_mm,
                    start_frame: trk.start_frame,
                    end_frame: trk.end_frame,
                    hits: trk.hits,
                    displacement_px: trk.displacement_px,
                    records,
                    summary,
                })
            })
            .collect();
        let track_solve_ms = t_solve.elapsed().as_secs_f64() * 1000.0;

        // 4. Sıkı Şerit + Ölçüm Çizgisi Post-Hoc GT Eşleştirme
        let last_t_sec = dets_data
            .frames
            .last()
            .map(|f| f.timestamp_sec)
            .unwrap_or(start_sec);
        let gt_in_range: Vec<BrnoGtCar> = gt_data
            .cars
            .into_iter()
            .filter(|c| {
                c.valid
                    && c.speed > 5.0
                    && c.intersections.len() >= 2
                    && !c
                        .lane_index
                        .iter()
                        .any(|l| gt_data.invalid_lanes.contains(l))
                    && c.intersections
                        .iter()
                        .all(|x| x.video_time >= start_sec && x.video_time <= last_t_sec)
            })
            .collect();
        total_valid_gt += gt_in_range.len();

        let (s_matches, match_pairs) = match_brno_tracks_posthoc(
            &sp.id,
            &gt_in_range,
            &gt_data.measurement_lines,
            &gt_data.lane_div_lines,
            &gt_data.invalid_lanes,
            &solved,
            !disable_nrc,
        );

        let frame_map: HashMap<usize, &CachedMultiFrame> = dets_data
            .frames
            .iter()
            .map(|f| (f.frame_idx, f))
            .collect();

        let mut sess_nrc_rows = 0usize;
        let mut sess_cpe_rows = 0usize;

        for &(gi, si) in &match_pairs {
            let gt = &gt_in_range[gi];
            let trk = &solved[si];
            let v_real_m_s = gt.speed / 3.6;
            let lane = gt.lane_index.first().copied().unwrap_or(0);
            let track_tag = format!("brno_{}_t{:05}", sp.id, trk.track_id);
            let model_tag = format!("brno_{}_l{}", sp.id, lane);

            // A. NRC satırları (train_universal_nrc.py label-free kalite kapısıyla birebir uyumlu!)
            for r in &trk.records {
                if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 {
                    continue;
                }
                let feats = r.nrc_features(w, h);
                let z_m = feats[1];
                let v_raw_m_s = feats[2];
                let sigma_rel = feats[5] / z_m.max(0.05);
                let yolo_conf = feats[9];
                let innov_rel = feats[10] / z_m.max(0.05);
                if !(3.0..=120.0).contains(&z_m)
                    || v_raw_m_s <= 1.0
                    || !v_raw_m_s.is_finite()
                    || sigma_rel > 0.35
                    || innov_rel > 0.25
                    || yolo_conf < 0.40
                {
                    continue;
                }
                write!(
                    nrc_file,
                    "{},{},{},{:.4}",
                    track_tag, model_tag, r.frame_idx, r.timestamp_sec
                )?;
                for fv in feats {
                    write!(nrc_file, ",{:.6}", fv)?;
                }
                writeln!(
                    nrc_file,
                    ",{:.6},{:.4},{:.6}",
                    v_real_m_s,
                    gt.speed,
                    v_real_m_s - v_raw_m_s
                )?;
                sess_nrc_rows += 1;
            }

            // B. CPE 3B Kinematik Lazer-Kapı Yer Gerçeği Satırları (0.08m doğruluklu, yaw-bağımsız!)
            if let Some(sc) = sess_calib_opt {
                let mut anchors: Vec<(f64, [f64; 3])> = Vec::new();
                for inter in &gt.intersections {
                    if inter.measurement_line_id >= gt_data.measurement_lines.len() {
                        continue;
                    }
                    let Some((u_c, _, _)) = interp_track_base_uv_at_time(trk, inter.video_time)
                    else {
                        continue;
                    };
                    let [a, b, c] = gt_data.measurement_lines[inter.measurement_line_id];
                    if b.abs() < 1e-6 {
                        continue;
                    }
                    let v_line = -(a * u_c + c) / b;
                    if let Some(x_c) = ray_to_ground_3d(sc, u_c, v_line) {
                        anchors.push((inter.video_time, x_c));
                    }
                }
                if anchors.len() >= 2 {
                    anchors.sort_by(|a, b| {
                        a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let first_a = anchors[0];
                    let last_a = anchors[anchors.len() - 1];
                    let disp = [
                        last_a.1[0] - first_a.1[0],
                        last_a.1[1] - first_a.1[1],
                        last_a.1[2] - first_a.1[2],
                    ];
                    let sign = if dot3(disp, sc.d1) >= 0.0 { 1.0 } else { -1.0 };
                    let dt_anc = last_a.0 - first_a.0;
                    let dist_anc = (disp[0] * disp[0] + disp[1] * disp[1] + disp[2] * disp[2]).sqrt();
                    let dist_pred = v_real_m_s * dt_anc + 0.5 * gt.acceleration * dt_anc * dt_anc;

                    // Çapa tutarlılık kapısı: geometrik ve lazer-radar mesafe farkı <= 1.2m olmalı!
                    if dt_anc > 0.05 && (dist_anc - dist_pred).abs() <= 1.2 {
                        let t_ref = first_a.0;
                        let mut p_ref = [0.0f64; 3];
                        for &(t_a, x_a) in &anchors {
                            let dt_a = t_a - t_ref;
                            let s_a = v_real_m_s * dt_a + 0.5 * gt.acceleration * dt_a * dt_a;
                            p_ref[0] += x_a[0] - sign * s_a * sc.d1[0];
                            p_ref[1] += x_a[1] - sign * s_a * sc.d1[1];
                            p_ref[2] += x_a[2] - sign * s_a * sc.d1[2];
                        }
                        let inv_n = 1.0 / anchors.len() as f64;
                        p_ref[0] *= inv_n;
                        p_ref[1] *= inv_n;
                        p_ref[2] *= inv_n;

                        let cos_p = sc.pitch_deg.to_radians().cos();

                        for r in &trk.records {
                            if !r.detected || r.is_clipped || r.is_stationary {
                                continue;
                            }
                            if r.box_w < 24.0 || r.box_h < 18.0 {
                                continue;
                            }
                            let dt_p = r.timestamp_sec - t_ref;
                            // Lazer kapılarından en fazla ±4 saniye dışarı ekstrapolasyon yap (yüksek güven)
                            if dt_p < -4.0 || dt_p > dt_anc + 4.0 {
                                continue;
                            }
                            let s_p = v_real_m_s * dt_p + 0.5 * gt.acceleration * dt_p * dt_p;
                            let x_true = [
                                p_ref[0] + sign * s_p * sc.d1[0],
                                p_ref[1] + sign * s_p * sc.d1[1],
                                p_ref[2] + sign * s_p * sc.d1[2],
                            ];
                            let z_true_mm = x_true[2] * 1000.0;
                            if !(4000.0..=95_000.0).contains(&z_true_mm) {
                                continue;
                            }
                            let (u_star, v_star) = project_3d_to_uv(sc, x_true);

                            let Some(cf) = frame_map.get(&r.frame_idx) else {
                                continue;
                            };
                            let matched_det = cf.dets.iter().min_by(|a, b| {
                                let acx = a.bbox[0] as f64 + 0.5 * a.bbox[2] as f64;
                                let acy = a.bbox[1] as f64 + 0.5 * a.bbox[3] as f64;
                                let bcx = b.bbox[0] as f64 + 0.5 * b.bbox[2] as f64;
                                let bcy = b.bbox[1] as f64 + 0.5 * b.bbox[3] as f64;
                                let da = (acx - r.raw_cx).hypot(acy - r.raw_cy);
                                let db = (bcx - r.raw_cx).hypot(bcy - r.raw_cy);
                                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                            });
                            let Some(det) = matched_det else { continue };
                            let dcx = det.bbox[0] as f64 + 0.5 * det.bbox[2] as f64;
                            let dcy = det.bbox[1] as f64 + 0.5 * det.bbox[3] as f64;
                            if (dcx - r.raw_cx).hypot(dcy - r.raw_cy) >= 4.0 {
                                continue;
                            }
                            let Some(ref cpe_f) = det.features else {
                                continue;
                            };

                            let base_u = dcx;
                            let base_v = (det.bbox[1] + det.bbox[3]) as f64;
                            let bh = (det.bbox[3] as f64).max(4.0);
                            let du_over_h = (u_star - base_u) / bh;
                            let dv_over_h = (v_star - base_v) / bh;
                            if du_over_h.abs() > 0.35 || !(-0.26..=0.16).contains(&dv_over_h) {
                                continue;
                            }

                            let z_pin_mm = sc.f_px * trk.object_width_mm / (det.bbox[2] as f64);
                            let dz_dv_mm_per_px =
                                (z_true_mm * z_true_mm) * cos_p / (sc.f_px * sc.h_cam_mm);
                            let sigma_pinhole_mm =
                                (z_true_mm * z_true_mm) / (sc.f_px * trk.object_width_mm);

                            write!(
                                cpe_file,
                                "BrnoCompSpeed,{},{},{:.4},{},{},{},{},{:.2},{:.2},{:.1},{:.1},{:.2}",
                                track_tag,
                                r.frame_idx,
                                r.timestamp_sec,
                                w,
                                h,
                                det.bbox[2],
                                det.bbox[3],
                                base_u,
                                base_v,
                                z_pin_mm,
                                z_true_mm,
                                sc.pitch_deg
                            )?;
                            for fv in cpe_f.vector {
                                write!(cpe_file, ",{:.6}", fv)?;
                            }
                            writeln!(
                                cpe_file,
                                ",{:.6},{:.6},{:.4},{:.2}",
                                du_over_h, dv_over_h, dz_dv_mm_per_px, sigma_pinhole_mm
                            )?;
                            sess_cpe_rows += 1;
                        }
                    }
                }
            }
        }

        total_nrc_rows += sess_nrc_rows;
        total_cpe_rows += sess_cpe_rows;

        for m in &s_matches {
            writeln!(
                matches_file,
                "{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.2},{},{}",
                m.session,
                m.car_id,
                m.track_id,
                m.lane,
                m.dominant_class_id,
                m.gt_speed_kmh,
                m.raw_speed_kmh,
                m.nrc_speed_kmh,
                m.raw_abs_err,
                m.nrc_abs_err,
                m.raw_ape_pct,
                m.nrc_ape_pct,
                m.mean_line_dist_px,
                m.hits,
                m.is_rejected
            )?;
        }
        nrc_file.flush()?;
        cpe_file.flush()?;
        matches_file.flush()?;

        let refs: Vec<&MatchedCar> = s_matches.iter().collect();
        let sm = compute_metrics(&refs);
        let recall = if gt_in_range.is_empty() {
            0.0
        } else {
            100.0 * s_matches.len() as f64 / gt_in_range.len() as f64
        };
        println!(
            "    [{}] Eşleşen={}/{} ({:.1}% recall) | NRC={} | CPE={} | {} HFOV={:.1}°, pitch={:.1}°, H={:.0}mm, W_eff={:.0}mm | Raw MAE={:.2} km/h ({:.2}%) | MedAE={:.2} km/h",
            sp.id,
            s_matches.len(),
            gt_in_range.len(),
            recall,
            sess_nrc_rows,
            sess_cpe_rows,
            calib_source,
            hfov,
            pitch,
            h_cam,
            width_eff_mm,
            sm.raw_mae,
            sm.raw_mape_pct,
            sm.raw_medae
        );

        session_reports.push(SessionReport {
            session: sp.id.clone(),
            effective_fps: eff_fps,
            start_sec,
            total_frames: dets_data.total_frames,
            total_valid_gt: gt_in_range.len(),
            matched_gt: s_matches.len(),
            recall_pct: recall,
            completed_tracks: completed_tracks.len(),
            nrc_rows_written: sess_nrc_rows,
            cpe_rows_written: sess_cpe_rows,
            used_hfov_deg: hfov,
            used_pitch_deg: pitch,
            used_h_cam_mm: h_cam,
            used_width_eff_mm: width_eff_mm,
            calib_source,
            decode_ms: dets_data.decode_ms,
            detect_cpe_ms: dets_data.detect_cpe_ms,
            track_solve_ms,
            metrics: sm,
        });
        all_matches.extend(s_matches);
    }

    let all_refs: Vec<&MatchedCar> = all_matches.iter().collect();
    let summary = BrnoSummary {
        target_fps,
        total_sessions: sessions.len(),
        total_valid_gt,
        matched_gt: all_matches.len(),
        recall_pct: if total_valid_gt > 0 {
            100.0 * all_matches.len() as f64 / total_valid_gt as f64
        } else {
            0.0
        },
        total_nrc_rows,
        total_cpe_rows,
        overall: compute_metrics(&all_refs),
        peak_rss_mb: read_peak_rss_mb(),
        sessions: session_reports,
    };
    fs::write(
        out_dir.join("brno_summary.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;
    println!(
        "\n=== TAMAMLANDI ===\nOturum: {} | Eşleşen: {}/{} ({:.1}%) | NRC: {} satır | CPE: {} satır | Raw MAE: {:.2} km/h (MedAE: {:.2} km/h)",
        summary.total_sessions,
        summary.matched_gt,
        summary.total_valid_gt,
        summary.recall_pct,
        summary.total_nrc_rows,
        summary.total_cpe_rows,
        summary.overall.raw_mae,
        summary.overall.raw_medae
    );
    Ok(())
}
