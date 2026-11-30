// Girdi: UTFPR / Luvizon Urban Roadway Speed Dataset klasörü (örn. datasets/utfpr/part1/subset01)
//        veya tek bir videoXX klasörü (video.h264 + vehicles.xml)
// Çıktı: Akış (streaming, sabit RAM <350MB) çoklu-nesne 3B hız değerlendirmesi:
//   - all_nrc_dataset.csv  (batch_runner ile birebir aynı 14 NRC özniteliği şeması)
//   - utfpr_matches.csv    (eşleşen her radar aracı/motosikleti için GT vs ham vs NRC hız raporu)
//   - utfpr_summary.json   (genel, araç/motosiklet, şerit bazlı MAE/MedAE/RMSE/MAPE/P95 + gecikme/RSS)
//
// Sıfır Sızıntı Garantisi:
//   vehicles.xml yalnızca tüm takip, kalibrasyon ve 3B hız çözümü %100 tamamlandıktan SONRA
//   post-hoc doğrulama ve NRC eğitim etiketi için okunur.

use image::RgbImage;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fs;
use std::io::{BufReader, Read, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;
use yeni::cpe::{extract_features, is_bbox_clipped, CpeEstimate, CpeEstimator, CpeFeatures};
use yeni::geometry::{calibrate_image_with_geocalib, GroundPlane, PinholeCamera};
use yeni::helper::ask_qwen::{infer_scene_with_vlm_cached, resolve_path};
use yeni::pipeline::read_peak_rss_mb;
use yeni::tracker::{
    estimate_hfov_from_parallel_tracks_and_pitch, solve_tracks_3d_parallel, weighted_median_speed,
    CompletedTrack, MultiDet, MultiObjectTracker, MultiTrackerConfig, SpeedRecord, TrackerOptions,
    TrackedObjectResult, NRC_FEATURE_NAMES,
};
use yeni::video::get_metadata;
use yeni::yolo::yolo::{infer_frame_all, load_yolo_model};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalMode {
    ZeroPriorVlm,
    CalibratedCam,
}

impl EvalMode {
    fn as_str(&self) -> &'static str {
        match self {
            EvalMode::ZeroPriorVlm => "zero-prior-vlm",
            EvalMode::CalibratedCam => "calibrated-cam",
        }
    }
}

// Diskte önbelleklenen kare başına çoklu tespit + CPE özniteliği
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
    dets: Vec<CachedDet>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedVideoDets {
    width: u32,
    height: u32,
    total_frames: usize,
    conf_threshold: f32,
    decode_ms: f64,
    detect_cpe_ms: f64,
    frames: Vec<CachedMultiFrame>,
}

// UTFPR vehicles.xml içindeki sertifikalı indüktif-döngü yer gerçeği kaydı
#[derive(Debug, Clone)]
struct UtfprGtVehicle {
    idx: usize,
    iframe: usize,
    lane: u32,
    is_moto: bool,
    plate_region: [f64; 4], // [x, y, w, h]
    frame_start: usize,
    frame_end: usize,
    speed_kmh: f64,
}

#[derive(Debug, Clone, Serialize)]
struct MatchedPass {
    video_id: String,
    gt_idx: usize,
    track_id: usize,
    lane: u32,
    is_moto: bool,
    dominant_class_id: u32,
    gt_speed_kmh: f64,
    raw_speed_kmh: f64,
    nrc_speed_kmh: f64,
    raw_abs_err: f64,
    nrc_abs_err: f64,
    raw_ape_pct: f64,
    nrc_ape_pct: f64,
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
struct VideoReport {
    video_id: String,
    total_frames: usize,
    total_radar_gt: usize,
    matched_radar_gt: usize,
    recall_pct: f64,
    completed_tracks: usize,
    used_hfov_deg: f64,
    used_pitch_deg: f64,
    used_h_cam_mm: f64,
    used_width_mm: f64,
    vp_calibrated: bool,
    vp_hfov_deg: Option<f64>,
    geocalib_pitch_deg: Option<f64>,
    geocalib_hfov_deg: Option<f64>,
    vlm_hfov_deg: Option<f64>,
    decode_ms: f64,
    detect_cpe_ms: f64,
    track_solve_ms: f64,
    metrics: MetricBlock,
}

#[derive(Debug, Clone, Serialize)]
struct UtfprSummary {
    eval_mode: String,
    fps: f64,
    total_videos: usize,
    total_radar_gt: usize,
    matched_radar_gt: usize,
    recall_pct: f64,
    overall: MetricBlock,
    cars: MetricBlock,
    motorcycles: MetricBlock,
    lane1: MetricBlock,
    lane2: MetricBlock,
    lane3: MetricBlock,
    peak_rss_mb: f64,
    avg_track_solve_ms_per_track: f64,
    videos: Vec<VideoReport>,
}

fn print_usage() {
    println!("Kullanım: utfpr_eval <utfpr_dir_veya_video_dir> [SEÇENEKLER]");
    println!("  --out <KLASÖR>          Çıktı klasörü");
    println!("  --eval-mode <KİP>       zero-prior-vlm | calibrated-cam (varsayılan: zero-prior-vlm)");
    println!("  --fps <DEĞER>           Gerçek FPS (UTFPR Luvizon için 30.15)");
    println!("  --hfov <DERECE>         calibrated-cam HFOV (varsayılan: 38.3)");
    println!("  --pitch-deg <DERECE>    calibrated-cam pitch (varsayılan: 27.7)");
    println!("  --cam-height-mm <MM>    calibrated-cam yükseklik (0 = kendinden tutarlı otomatik çözüm)");
    println!("  --det-cache-dir <DIR>   Streaming YOLO+CPE tespit önbellek klasörü");
    println!("  --vlm-cache-dir <DIR>   VLM v2 + GeoCalib önbellek klasörü");
    println!("  --nrc-model <YOL>       Özel NRC ONNX model yolu");
    println!("  --disable-nrc           NRC'yi kapat (ham fizik taban çizgisi)");
    println!("  --max-frames <N>        Video başına maksimum kare sayısı (hızlı test için)");
    println!("  --conf <EŞİK>           YOLO güven eşiği (varsayılan: 0.25)");
}

// Basit, bağımlılıksız XML öznitelik okuyucu (vehicles.xml için güvenli ve hızlı)
fn xml_attr(tag: &str, name: &str) -> Option<String> {
    let needle = format!("{}=\"", name);
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

// UTFPR vehicles.xml dosyasından sertifikalı radar="True" araçları okur (post-hoc!)
fn parse_vehicles_xml(xml_path: &Path) -> Result<Vec<UtfprGtVehicle>, Box<dyn Error>> {
    let text = fs::read_to_string(xml_path)?;
    let mut out = Vec::new();
    let mut cur_vehicle: Option<(usize, u32, bool, bool)> = None; // (iframe, lane, is_moto, is_radar)
    let mut cur_region: Option<[f64; 4]> = None;
    let mut cur_radar: Option<(usize, usize, f64)> = None;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.starts_with("<vehicle ") {
            let iframe = xml_attr(line, "iframe").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
            let lane = xml_attr(line, "lane").and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            let is_moto = xml_attr(line, "moto").map(|s| s == "True").unwrap_or(false);
            let is_radar = xml_attr(line, "radar").map(|s| s == "True").unwrap_or(false);
            cur_vehicle = Some((iframe, lane, is_moto, is_radar));
            cur_region = None;
            cur_radar = None;
        } else if line.starts_with("<region ") {
            let x = xml_attr(line, "x").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let y = xml_attr(line, "y").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let w = xml_attr(line, "w").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            let h = xml_attr(line, "h").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            cur_region = Some([x, y, w, h]);
        } else if line.starts_with("<radar ") {
            let fs = xml_attr(line, "frame_start").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
            let fe = xml_attr(line, "frame_end").and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
            let sp = xml_attr(line, "speed").and_then(|s| s.parse::<f64>().ok()).unwrap_or(0.0);
            cur_radar = Some((fs, fe, sp));
        } else if line.starts_with("</vehicle>") {
            if let (Some((iframe, lane, is_moto, is_radar)), Some(reg), Some((fs, fe, sp))) =
                (cur_vehicle, cur_region, cur_radar)
            {
                if is_radar && sp > 3.0 && sp < 200.0 {
                    out.push(UtfprGtVehicle {
                        idx: out.len(),
                        iframe,
                        lane,
                        is_moto,
                        plate_region: reg,
                        frame_start: fs,
                        frame_end: fe,
                        speed_kmh: sp,
                    });
                }
            }
            cur_vehicle = None;
            cur_region = None;
            cur_radar = None;
        }
    }
    Ok(out)
}

// Verilen klasör ağacındaki tüm (video.h264, vehicles.xml) çiftlerini sıralı toplar
fn discover_utfpr_videos(root: &Path) -> Vec<(String, PathBuf, PathBuf)> {
    let mut found = Vec::new();
    fn walk(dir: &Path, base: &Path, out: &mut Vec<(String, PathBuf, PathBuf)>) {
        let vid = dir.join("video.h264");
        let xml = dir.join("vehicles.xml");
        if vid.exists() && xml.exists() {
            let rel = dir
                .strip_prefix(base)
                .unwrap_or(dir)
                .to_string_lossy()
                .replace('/', "_");
            let id = if rel.is_empty() {
                dir.file_name().and_then(|s| s.to_str()).unwrap_or("video").to_string()
            } else {
                rel
            };
            out.push((id, vid, xml));
            return;
        }
        if let Ok(entries) = fs::read_dir(dir) {
            let mut dirs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_dir())
                .collect();
            dirs.sort();
            for d in dirs {
                walk(&d, base, out);
            }
        }
    }
    walk(root, root, &mut found);
    found.sort_by(|a, b| a.0.cmp(&b.0));
    found
}

// Sabit bellekli (<350 MB RAM) streaming ffmpeg -> 16-kare paralel YOLO26s + CPE öznitelik çıkarıcı
fn stream_or_load_detections(
    video_path: &Path,
    cache_path: Option<&Path>,
    conf_threshold: f32,
    max_frames: Option<usize>,
    yolo_model: &yeni::yolo::yolo::YoloModel,
) -> Result<CachedVideoDets, Box<dyn Error>> {
    if max_frames.is_none() {
        if let Some(cp) = cache_path {
            if cp.exists() {
                if let Ok(txt) = fs::read_to_string(cp) {
                    if let Ok(cached) = serde_json::from_str::<CachedVideoDets>(&txt) {
                        println!(
                            "    [CACHE] Tespit önbelleği yüklendi ({} kare): {:?}",
                            cached.total_frames, cp
                        );
                        return Ok(cached);
                    }
                }
            }
        }
    }

    let (width, height) = match get_metadata(video_path) {
        Ok(m) if m.width > 0 && m.height > 0 => (m.width, m.height),
        _ => (1920, 1080),
    };
    let frame_bytes = (width as usize) * (height as usize) * 3;
    let target_classes: Vec<u32> = vec![1, 2, 3, 5, 7]; // bicycle, car, motorcycle, bus, truck

    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            video_path.to_str().unwrap_or(""),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()?;

    let stdout = child.stdout.take().ok_or("ffmpeg stdout açılamadı")?;
    let mut reader = BufReader::with_capacity(frame_bytes * 2, stdout);

    const BATCH_SIZE: usize = 48;
    let mut frame_idx: usize = 0;
    let mut all_frames: Vec<CachedMultiFrame> = Vec::new();
    let mut decode_ms = 0.0f64;
    let mut detect_cpe_ms = 0.0f64;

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
                for (conf, bbox, cls_id) in raw_dets {
                    if bbox[2] < 16 || bbox[3] < 16 {
                        continue;
                    }
                    let features = extract_features(img, bbox, conf.clamp(0.0, 1.0)).ok();
                    dets.push(CachedDet {
                        class_id: cls_id,
                        conf,
                        bbox,
                        features,
                    });
                }
                CachedMultiFrame {
                    frame_idx: *fidx,
                    dets,
                }
            })
            .collect();
        detect_cpe_ms += t_det.elapsed().as_secs_f64() * 1000.0;

        all_frames.extend(batch_out);
        if frame_idx % 2000 == 0 {
            println!(
                "    ... {} kare işlendi (decode={:.1}s, detect+cpe={:.1}s, RSS={:.0}MB)",
                frame_idx,
                decode_ms / 1000.0,
                detect_cpe_ms / 1000.0,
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
        total_frames: frame_idx,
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

// Sabit kameradaki belirli kare indekslerini (tam kare-isabetli, .h264 FPS kayması olmadan)
// tek bir ffmpeg çağrısıyla keskin RgbImage vektörü olarak çıkarır
fn extract_exact_frames(
    video_path: &Path,
    frame_indices: &[usize],
    width: u32,
    height: u32,
) -> Vec<RgbImage> {
    if frame_indices.is_empty() {
        return Vec::new();
    }
    let mut sorted = frame_indices.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let max_idx = *sorted.last().unwrap();
    let expr = sorted
        .iter()
        .map(|i| format!("eq(n\\,{})", i))
        .collect::<Vec<_>>()
        .join("+");
    let vf = format!("select={}", expr);
    let max_str = sorted.len().to_string();
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-i",
            video_path.to_str().unwrap_or(""),
            "-vf",
            &vf,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &max_str,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output();
    let _ = max_idx;
    let Ok(o) = out else { return Vec::new() };
    let fbytes = (width as usize) * (height as usize) * 3;
    if fbytes == 0 {
        return Vec::new();
    }
    let n_got = o.stdout.len() / fbytes;
    let mut imgs = Vec::with_capacity(n_got);
    for k in 0..n_got {
        let slice = o.stdout[k * fbytes..(k + 1) * fbytes].to_vec();
        if let Some(im) = RgbImage::from_raw(width, height, slice) {
            imgs.push(im);
        }
    }
    imgs
}

// Videodaki ilk 2500 kare içinden ardışık 7 kare boyunca tamamen boş (nesnesiz) kalmış
// en fazla 5 ayrık arka plan karesi indeksini seçer (sıfır sızıntı, dev otobüs/gölge aykırılarına dayanıklı)
fn select_clean_empty_frame_indices(frames: &[CachedMultiFrame], max_count: usize) -> Vec<usize> {
    let limit = frames.len().min(3000);
    if limit < 7 {
        return Vec::new();
    }
    let mut quiet: Vec<usize> = Vec::new();
    for i in 3..(limit - 3) {
        if (i - 3..=i + 3).all(|k| frames[k].dets.is_empty()) {
            quiet.push(frames[i].frame_idx);
        }
    }
    if quiet.is_empty() {
        for i in 0..limit {
            if frames[i].dets.is_empty() {
                quiet.push(frames[i].frame_idx);
            }
        }
    }
    if quiet.len() <= max_count {
        return quiet;
    }
    let mut chosen = Vec::with_capacity(max_count);
    for k in 0..max_count {
        let pos = (k * (quiet.len() - 1)) / (max_count - 1).max(1);
        chosen.push(quiet[pos]);
    }
    chosen
}

// Z_pinhole == Z_ground tutarlılığından videodaki tüm kırpılmamış otomobil gözlemleri üzerinden
// kapalı-form kamera yüksekliği H_cam (mm) kestirimi (sıfır manuel giriş!)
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
                if h_est.is_finite() && (1200.0..=25_000.0).contains(&h_est) {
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

// Tek bir iz için kırpılmamış, yakınsamış hız kayıtlarından ağırlıklı medyan özet hızı (km/h)
fn summarize_track_speed_kmh(records: &[SpeedRecord], use_nrc: bool) -> (f64, usize) {
    let mut samples: Vec<(f64, f64)> = Vec::new();
    for r in records {
        if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 {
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

// Post-hoc 1-to-1 XML yer gerçeği <-> tamamlanmış iz eşleştirici (sıfır sızıntı!)
fn match_tracks_posthoc(
    video_id: &str,
    gt_list: &[UtfprGtVehicle],
    solved: &[TrackedObjectResult],
    use_nrc: bool,
) -> (Vec<MatchedPass>, Vec<(usize, usize)>) {
    // Aday (gt_idx, solved_idx, dist_score) çiftleri
    let mut candidates: Vec<(usize, usize, f64)> = Vec::new();

    for (gi, gt) in gt_list.iter().enumerate() {
        let px = gt.plate_region[0] + 0.5 * gt.plate_region[2];
        let py = gt.plate_region[1] + 0.5 * gt.plate_region[3];

        for (si, trk) in solved.iter().enumerate() {
            // Zamansal örtüşme kontrolü (en azından iframe +-12 kare veya [frame_start, frame_end] kesişimi)
            if trk.end_frame + 12 < gt.frame_start || trk.start_frame > gt.frame_end + 12 {
                continue;
            }
            // iframe'e en yakın tespit karesini bul
            let best_rec = trk
                .records
                .iter()
                .filter(|r| r.detected)
                .min_by_key(|r| (r.frame_idx as isize - gt.iframe as isize).unsigned_abs());

            let Some(rec) = best_rec else { continue };
            let f_diff = (rec.frame_idx as isize - gt.iframe as isize).unsigned_abs();
            if f_diff > 10 {
                continue;
            }
            let x1 = rec.raw_cx - 0.5 * rec.box_w;
            let y1 = rec.raw_cy - 0.5 * rec.box_h;
            let x2 = rec.raw_cx + 0.5 * rec.box_w;
            let y2 = rec.raw_cy + 0.5 * rec.box_h;
            // Plaka kutusunun araç kutusunun içinde (veya çok yakınında) olması
            let margin_x = 0.25 * rec.box_w.max(40.0);
            let margin_y = 0.30 * rec.box_h.max(40.0);
            let inside = px >= x1 - margin_x && px <= x2 + margin_x && py >= y1 - margin_y && py <= y2 + margin_y;
            if !inside {
                continue;
            }
            let dist = (px - rec.raw_cx).hypot(py - rec.raw_cy);
            let norm_dist = dist / rec.box_w.hypot(rec.box_h).max(40.0);
            let score = norm_dist + 0.05 * f_diff as f64;
            candidates.push((gi, si, score));
        }
    }

    candidates.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    let mut used_gt = vec![false; gt_list.len()];
    let mut used_trk = vec![false; solved.len()];
    let mut matches = Vec::new();
    let mut pairs = Vec::new();

    for (gi, si, _sc) in candidates {
        if used_gt[gi] || used_trk[si] {
            continue;
        }
        let trk = &solved[si];
        let (raw_kmh, n_raw) = summarize_track_speed_kmh(&trk.records, false);
        let (nrc_kmh, _) = summarize_track_speed_kmh(&trk.records, use_nrc);
        if n_raw < 3 || raw_kmh <= 1.0 {
            continue;
        }
        used_gt[gi] = true;
        used_trk[si] = true;
        let gt = &gt_list[gi];
        let raw_err = (raw_kmh - gt.speed_kmh).abs();
        let nrc_err = (nrc_kmh - gt.speed_kmh).abs();
        matches.push(MatchedPass {
            video_id: video_id.to_string(),
            gt_idx: gt.idx,
            track_id: trk.track_id,
            lane: gt.lane,
            is_moto: gt.is_moto,
            dominant_class_id: trk.dominant_class_id,
            gt_speed_kmh: gt.speed_kmh,
            raw_speed_kmh: raw_kmh,
            nrc_speed_kmh: nrc_kmh,
            raw_abs_err: raw_err,
            nrc_abs_err: nrc_err,
            raw_ape_pct: 100.0 * raw_err / gt.speed_kmh.max(1e-3),
            nrc_ape_pct: 100.0 * nrc_err / gt.speed_kmh.max(1e-3),
            hits: trk.hits,
            is_rejected: trk.summary.is_rejected,
        });
        pairs.push((gi, si));
    }
    (matches, pairs)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len().saturating_sub(1) as f64)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn compute_metrics(items: &[&MatchedPass]) -> MetricBlock {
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
    let mut r_errs: Vec<f64> = items.iter().map(|m| m.raw_abs_err).collect();
    let mut n_errs: Vec<f64> = items.iter().map(|m| m.nrc_abs_err).collect();
    r_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    n_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let nf = n as f64;
    MetricBlock {
        n,
        raw_mae: r_errs.iter().sum::<f64>() / nf,
        raw_medae: percentile(&r_errs, 50.0),
        raw_rmse: (r_errs.iter().map(|e| e * e).sum::<f64>() / nf).sqrt(),
        raw_mape_pct: items.iter().map(|m| m.raw_ape_pct).sum::<f64>() / nf,
        raw_p95: percentile(&r_errs, 95.0),
        nrc_mae: n_errs.iter().sum::<f64>() / nf,
        nrc_medae: percentile(&n_errs, 50.0),
        nrc_rmse: (n_errs.iter().map(|e| e * e).sum::<f64>() / nf).sqrt(),
        nrc_mape_pct: items.iter().map(|m| m.nrc_ape_pct).sum::<f64>() / nf,
        nrc_p95: percentile(&n_errs, 95.0),
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    let root = PathBuf::from(&args[1]);
    let mut out_dir = PathBuf::from("paper_experiments/jrtip_v1/utfpr_eval");
    let mut eval_mode = EvalMode::ZeroPriorVlm;
    let mut fps = 30.15f64;
    let mut cal_hfov = 38.3f64;
    let mut cal_pitch = 27.7f64;
    let mut cal_h_cam_mm = 0.0f64; // 0 = self-consistent otomatik çözüm
    let mut det_cache_dir: Option<PathBuf> = None;
    let mut vlm_cache_dir: Option<PathBuf> = None;
    let mut nrc_model_path: Option<PathBuf> = None;
    let mut disable_nrc = false;
    let mut max_frames: Option<usize> = None;
    let mut conf_threshold = 0.25f32;
    let mut only_ids: Option<Vec<String>> = None;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--only" if i + 1 < args.len() => {
                only_ids = Some(
                    args[i + 1]
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--eval-mode" if i + 1 < args.len() => {
                eval_mode = match args[i + 1].as_str() {
                    "calibrated-cam" | "calibrated" => EvalMode::CalibratedCam,
                    _ => EvalMode::ZeroPriorVlm,
                };
                i += 2;
            }
            "--fps" if i + 1 < args.len() => {
                fps = args[i + 1].parse()?;
                i += 2;
            }
            "--hfov" if i + 1 < args.len() => {
                cal_hfov = args[i + 1].parse()?;
                i += 2;
            }
            "--pitch-deg" if i + 1 < args.len() => {
                cal_pitch = args[i + 1].parse()?;
                i += 2;
            }
            "--cam-height-mm" if i + 1 < args.len() => {
                cal_h_cam_mm = args[i + 1].parse()?;
                i += 2;
            }
            "--det-cache-dir" if i + 1 < args.len() => {
                det_cache_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--vlm-cache-dir" if i + 1 < args.len() => {
                vlm_cache_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--nrc-model" if i + 1 < args.len() => {
                nrc_model_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--disable-nrc" => {
                disable_nrc = true;
                i += 1;
            }
            "--max-frames" if i + 1 < args.len() => {
                max_frames = Some(args[i + 1].parse()?);
                i += 2;
            }
            "--conf" if i + 1 < args.len() => {
                conf_threshold = args[i + 1].parse()?;
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut videos = discover_utfpr_videos(&root);
    if let Some(ref allow) = only_ids {
        videos.retain(|(id, _, _)| allow.iter().any(|a| a == id));
    }
    if videos.is_empty() {
        return Err(format!("UTFPR video.h264 + vehicles.xml bulunamadı: {:?}", root).into());
    }
    fs::create_dir_all(&out_dir)?;

    println!("================================================================================");
    println!("  UTFPR / LUVIZON ÇOKLU-ŞERİT EVRENSEL 3B HIZ DEĞERLENDİRİCİ (SAF RUST STREAMING)");
    println!("================================================================================");
    println!("  Kök klasör  : {:?} ({} video)", root, videos.len());
    println!("  Kip / FPS   : {} | {:.2} FPS", eval_mode.as_str(), fps);
    println!("  Çıktı       : {:?}", out_dir);

    let yolo_path = resolve_path("yolo26s.onnx");
    let yolo_model = load_yolo_model(&yolo_path)?;
    let cpe = CpeEstimator::load(CpeEstimator::default_model_path().as_deref())
        .unwrap_or(CpeEstimator::Baseline);

    let tracker_opts = TrackerOptions {
        use_nrc: !disable_nrc,
        nrc_model_path,
        force_nrc: false,
    };
    let dt = 1.0 / fps;

    let nrc_csv_path = out_dir.join("all_nrc_dataset.csv");
    let mut nrc_file = fs::File::create(&nrc_csv_path)?;
    write!(nrc_file, "video_name,vehicle_model,frame_idx,timestamp_sec")?;
    for name in NRC_FEATURE_NAMES {
        write!(nrc_file, ",{}", name)?;
    }
    writeln!(nrc_file, ",v_real,v_real_kmh,delta_v")?;

    let matches_csv_path = out_dir.join("utfpr_matches.csv");
    let mut matches_file = fs::File::create(&matches_csv_path)?;
    writeln!(
        matches_file,
        "video_id,gt_idx,track_id,lane,is_moto,dominant_class_id,gt_speed_kmh,raw_speed_kmh,nrc_speed_kmh,raw_abs_err,nrc_abs_err,raw_ape_pct,nrc_ape_pct,hits,is_rejected"
    )?;

    let mut all_matches: Vec<MatchedPass> = Vec::new();
    let mut video_reports: Vec<VideoReport> = Vec::new();
    let mut total_radar_gt = 0usize;
    let mut total_solve_ms = 0.0f64;
    let mut total_solved_tracks = 0usize;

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

    for (vid_id, vid_path, xml_path) in &videos {
        println!("\n>>> Video işleniyor: {} ({:?})", vid_id, vid_path);
        let det_cache_file = det_cache_dir
            .as_ref()
            .map(|d| d.join(format!("{}.dets.json", vid_id)));

        let dets_data = stream_or_load_detections(
            vid_path,
            det_cache_file.as_deref(),
            conf_threshold,
            max_frames,
            &yolo_model,
        )?;
        let (w, h) = (dets_data.width, dets_data.height);

        // 1. Saf Rust SORT-benzeri Çoklu Nesne İzleme (sıfır GT sızıntısı!)
        let mut tracker = MultiObjectTracker::new(MultiTrackerConfig::default());
        for frame in &dets_data.frames {
            let ts = frame.frame_idx as f64 * dt;
            let mut mdets = Vec::with_capacity(frame.dets.len());
            for d in &frame.dets {
                let contact: Option<CpeEstimate> = match &d.features {
                    Some(f) => cpe.estimate(f, d.bbox).ok(),
                    None => CpeEstimator::Baseline.estimate(&empty_feats, d.bbox).ok(),
                };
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
            tracker.update(frame.frame_idx, ts, dt, &mdets);
        }
        let completed_tracks = tracker.finish();

        // 2. Faz 1 Optik + Zemin Kalibrasyonu (sıfır GT sızıntısı!)
        let mut vp_calibrated = false;
        let mut vp_hfov_opt: Option<f64> = None;
        let mut geo_pitch_opt: Option<f64> = None;
        let mut geo_hfov_opt: Option<f64> = None;
        let mut vlm_hfov_opt: Option<f64> = None;

        let (used_hfov, used_pitch, used_h_cam, used_width) = match eval_mode {
            EvalMode::CalibratedCam => {
                let cam_tmp = PinholeCamera::from_hfov(w, h, cal_hfov)?;
                let h_auto = if cal_h_cam_mm > 100.0 {
                    cal_h_cam_mm
                } else {
                    estimate_self_consistent_camera_height_mm(&completed_tracks, &cam_tmp, cal_pitch, 2050.0)
                        .unwrap_or(7800.0)
                };
                (cal_hfov, cal_pitch, h_auto, 2050.0)
            }
            EvalMode::ZeroPriorVlm => {
                let vlm_dir = vlm_cache_dir
                    .clone()
                    .unwrap_or_else(|| out_dir.join("vlm_cache"));
                let (vlm, _vlm_ms, _cached) = infer_scene_with_vlm_cached(
                    vid_path,
                    &vlm_dir,
                    vid_id,
                    Some("vehicle"),
                )?;
                let cfg = vlm.to_scene_config();
                let mut hfov = match cfg.camera {
                    yeni::scene::CameraSpec::Hfov(v) => v.value,
                    _ => vlm.estimated_hfov_deg,
                };
                vlm_hfov_opt = Some(hfov);
                let mut pitch = cfg
                    .ground
                    .as_ref()
                    .map(|g| g.pitch_deg.value)
                    .unwrap_or(vlm.estimated_pitch_deg);
                let mut roll = 0.0f64;
                let mut gc_best = vlm.geocalib;
                // Eğer ilk kaba aday karelerde yoğun trafik nedeniyle GeoCalib güveni düşükse (<%0.8),
                // dedektörün ardışık 7 kare boş (nesnesiz) gördüğü en fazla 5 ayrık tam-çözünürlüklü
                // arka plan karesi üzerinde GeoCalib medyan konsensüsü çalıştır!
                if gc_best.map(|g| g.high_conf_up_ratio < 0.008).unwrap_or(true) {
                    let empty_idxs = select_clean_empty_frame_indices(&dets_data.frames, 5);
                    let empty_imgs = extract_exact_frames(vid_path, &empty_idxs, w, h);
                    let gc_valid: Vec<yeni::geometry::GeoCalibResult> = empty_imgs
                        .iter()
                        .filter_map(|im| calibrate_image_with_geocalib(im).ok())
                        .filter(|g| g.pitch_down_deg > 8.0 && g.pitch_down_deg < 75.0 && g.roll_deg.abs() < 10.0)
                        .collect();
                    // Sabit kameralarda dikey güveni (up_ratio) en yüksek ve yatıklık sapması (|roll|)
                    // en düşük geometrik çözümü seç (düşük up_ratio + aşırı roll kaymasını eler)
                    if let Some(&best) = gc_valid.iter().max_by(|a, b| {
                        let sa = a.high_conf_up_ratio / (1.0 + (a.roll_deg / 2.5).powi(2));
                        let sb = b.high_conf_up_ratio / (1.0 + (b.roll_deg / 2.5).powi(2));
                        sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                    }) {
                        println!(
                            "    [GeoCalib-EmptyBG K={}/{}] HFOV={:.1}°, pitch={:.1}°, roll={:+.1}° (up={:.2}%, lat={:.2}%)",
                            gc_valid.len(),
                            empty_imgs.len(),
                            best.hfov_deg,
                            best.pitch_down_deg,
                            best.roll_deg,
                            best.high_conf_up_ratio * 100.0,
                            best.high_conf_lat_ratio * 100.0
                        );
                        gc_best = Some(best);
                    }
                }
                if let Some(gc) = gc_best {
                    geo_pitch_opt = Some(gc.pitch_down_deg);
                    geo_hfov_opt = Some(gc.hfov_deg);
                    roll = gc.roll_deg;
                    if gc.pitch_down_deg > 10.0 && gc.pitch_down_deg < 75.0 {
                        // Temiz boş arka plan üzerindeki GeoCalib yerçekimi eğimi (nesneden bağımsız)
                        pitch = gc.pitch_down_deg;
                    }
                }
                let width_mm = cfg.ball_diameter_mm.value;

                // Kapalı-form Çoklu-İz Hareket Kaçış Noktası (VP) + GeoCalib Eğimi -> HFOV!
                if let Some(vp) = estimate_hfov_from_parallel_tracks_and_pitch(
                    &completed_tracks,
                    w,
                    h,
                    pitch,
                    roll,
                ) {
                    println!(
                        "    [MotionVP+GeoCalib] VP=({:.1},{:.1}), tracks={}, med_ang={:.2}° -> HFOV={:.2}° (VLM={:.1}°, GeoPitch={:.1}°)",
                        vp.vp_x, vp.vp_y, vp.used_tracks, vp.median_angle_err_deg, vp.hfov_deg, hfov, pitch
                    );
                    vp_calibrated = true;
                    vp_hfov_opt = Some(vp.hfov_deg);
                    hfov = vp.hfov_deg;
                }

                let cam_tmp = PinholeCamera::from_hfov(w, h, hfov)?;
                let h_cam = estimate_self_consistent_camera_height_mm(
                    &completed_tracks,
                    &cam_tmp,
                    pitch,
                    width_mm,
                )
                .unwrap_or(vlm.estimated_camera_height_mm.max(2000.0));
                (hfov, pitch, h_cam, width_mm)
            }
        };

        let camera = PinholeCamera::from_hfov(w, h, used_hfov)?;
        let gp = GroundPlane::new(used_h_cam, used_pitch)?;

        // 3. Paralel (rayon) Çoklu-Nesne 3B Dual-Depth + Kalman + Evrensel NRC Çözümü (saf Faz 2 süresi!)
        let t_solve = Instant::now();
        let solved = solve_tracks_3d_parallel(
            &completed_tracks,
            dt,
            &camera,
            used_width,
            Some(&gp),
            &tracker_opts,
        );
        let track_solve_ms = t_solve.elapsed().as_secs_f64() * 1000.0;
        total_solve_ms += track_solve_ms;
        total_solved_tracks += solved.len();

        // 4. POST-HOC XML Yer Gerçeği Eşleştirme ve Metrik Hesabı
        let gt_all = parse_vehicles_xml(xml_path)?;
        // Eğer --max-frames verildiyse yalnızca o aralık içindeki GT araçlarını say
        let gt_in_range: Vec<UtfprGtVehicle> = match max_frames {
            Some(lim) => gt_all
                .into_iter()
                .filter(|g| g.frame_end < lim)
                .collect(),
            None => gt_all,
        };
        total_radar_gt += gt_in_range.len();

        let (v_matches, match_pairs) =
            match_tracks_posthoc(vid_id, &gt_in_range, &solved, !disable_nrc);

        // 14 NRC özniteliği eğitim/OOF veri setini yaz (batch_runner ile birebir aynı şema!)
        for &(gi, si) in &match_pairs {
            let gt = &gt_in_range[gi];
            let trk = &solved[si];
            let v_real_m_s = gt.speed_kmh / 3.6;
            let track_tag = format!("utfpr_{}_t{:04}", vid_id, trk.track_id);
            let model_tag = if gt.is_moto {
                format!("utfpr_moto_l{}", gt.lane)
            } else {
                format!("utfpr_car_l{}", gt.lane)
            };
            for r in &trk.records {
                if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 {
                    continue;
                }
                let v_raw_m_s = r.kalman_speed_3d_mm_s / 1000.0;
                if v_raw_m_s <= 1.0 || !v_raw_m_s.is_finite() {
                    continue;
                }
                let feats = r.nrc_features(w, h);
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
                    gt.speed_kmh,
                    v_real_m_s - v_raw_m_s
                )?;
            }
        }

        for m in &v_matches {
            writeln!(
                matches_file,
                "{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{:.3},{},{}",
                m.video_id,
                m.gt_idx,
                m.track_id,
                m.lane,
                m.is_moto,
                m.dominant_class_id,
                m.gt_speed_kmh,
                m.raw_speed_kmh,
                m.nrc_speed_kmh,
                m.raw_abs_err,
                m.nrc_abs_err,
                m.raw_ape_pct,
                m.nrc_ape_pct,
                m.hits,
                m.is_rejected
            )?;
        }

        let refs: Vec<&MatchedPass> = v_matches.iter().collect();
        let vm = compute_metrics(&refs);
        let recall = if gt_in_range.is_empty() {
            0.0
        } else {
            100.0 * v_matches.len() as f64 / gt_in_range.len() as f64
        };
        println!(
            "    [{}] Eşleşen={}/{} ({:.1}% recall) | HFOV={:.1}°, pitch={:.1}°, H={:.0}mm | Raw MAE={:.2} km/h ({:.2}% MAPE) | NRC MAE={:.2} km/h ({:.2}% MAPE) | solve={:.1}ms",
            vid_id,
            v_matches.len(),
            gt_in_range.len(),
            recall,
            used_hfov,
            used_pitch,
            used_h_cam,
            vm.raw_mae,
            vm.raw_mape_pct,
            vm.nrc_mae,
            vm.nrc_mape_pct,
            track_solve_ms
        );

        video_reports.push(VideoReport {
            video_id: vid_id.clone(),
            total_frames: dets_data.total_frames,
            total_radar_gt: gt_in_range.len(),
            matched_radar_gt: v_matches.len(),
            recall_pct: recall,
            completed_tracks: completed_tracks.len(),
            used_hfov_deg: used_hfov,
            used_pitch_deg: used_pitch,
            used_h_cam_mm: used_h_cam,
            used_width_mm: used_width,
            vp_calibrated,
            vp_hfov_deg: vp_hfov_opt,
            geocalib_pitch_deg: geo_pitch_opt,
            geocalib_hfov_deg: geo_hfov_opt,
            vlm_hfov_deg: vlm_hfov_opt,
            decode_ms: dets_data.decode_ms,
            detect_cpe_ms: dets_data.detect_cpe_ms,
            track_solve_ms,
            metrics: vm,
        });
        all_matches.extend(v_matches);
    }

    let all_refs: Vec<&MatchedPass> = all_matches.iter().collect();
    let car_refs: Vec<&MatchedPass> = all_matches.iter().filter(|m| !m.is_moto).collect();
    let moto_refs: Vec<&MatchedPass> = all_matches.iter().filter(|m| m.is_moto).collect();
    let l1_refs: Vec<&MatchedPass> = all_matches.iter().filter(|m| m.lane == 1).collect();
    let l2_refs: Vec<&MatchedPass> = all_matches.iter().filter(|m| m.lane == 2).collect();
    let l3_refs: Vec<&MatchedPass> = all_matches.iter().filter(|m| m.lane == 3).collect();

    let summary = UtfprSummary {
        eval_mode: eval_mode.as_str().to_string(),
        fps,
        total_videos: videos.len(),
        total_radar_gt,
        matched_radar_gt: all_matches.len(),
        recall_pct: if total_radar_gt > 0 {
            100.0 * all_matches.len() as f64 / total_radar_gt as f64
        } else {
            0.0
        },
        overall: compute_metrics(&all_refs),
        cars: compute_metrics(&car_refs),
        motorcycles: compute_metrics(&moto_refs),
        lane1: compute_metrics(&l1_refs),
        lane2: compute_metrics(&l2_refs),
        lane3: compute_metrics(&l3_refs),
        peak_rss_mb: read_peak_rss_mb(),
        avg_track_solve_ms_per_track: if total_solved_tracks > 0 {
            total_solve_ms / total_solved_tracks as f64
        } else {
            0.0
        },
        videos: video_reports,
    };

    let sum_path = out_dir.join("utfpr_summary.json");
    fs::write(&sum_path, serde_json::to_string_pretty(&summary)?)?;

    println!("\n================================================================================");
    println!("  UTFPR TOPLU ÖZET ({})", summary.eval_mode);
    println!("================================================================================");
    println!(
        "  Eşleşen Radar Geçişi : {}/{} ({:.1}% recall)",
        summary.matched_radar_gt, summary.total_radar_gt, summary.recall_pct
    );
    println!(
        "  GENEL (N={})         : Raw MAE={:.2} km/h (Med={:.2}, MAPE={:.2}%, P95={:.2}) | NRC MAE={:.2} km/h (Med={:.2}, MAPE={:.2}%, P95={:.2})",
        summary.overall.n,
        summary.overall.raw_mae, summary.overall.raw_medae, summary.overall.raw_mape_pct, summary.overall.raw_p95,
        summary.overall.nrc_mae, summary.overall.nrc_medae, summary.overall.nrc_mape_pct, summary.overall.nrc_p95
    );
    println!(
        "  OTOMOBİL (N={})      : Raw MAE={:.2} km/h ({:.2}%) | NRC MAE={:.2} km/h ({:.2}%)",
        summary.cars.n, summary.cars.raw_mae, summary.cars.raw_mape_pct, summary.cars.nrc_mae, summary.cars.nrc_mape_pct
    );
    println!(
        "  MOTOSİKLET (N={})    : Raw MAE={:.2} km/h ({:.2}%) | NRC MAE={:.2} km/h ({:.2}%)",
        summary.motorcycles.n, summary.motorcycles.raw_mae, summary.motorcycles.raw_mape_pct, summary.motorcycles.nrc_mae, summary.motorcycles.nrc_mape_pct
    );
    println!(
        "  ŞERİTLER (L1/L2/L3)  : Raw MAE = {:.2} / {:.2} / {:.2} km/h | NRC MAE = {:.2} / {:.2} / {:.2} km/h",
        summary.lane1.raw_mae, summary.lane2.raw_mae, summary.lane3.raw_mae,
        summary.lane1.nrc_mae, summary.lane2.nrc_mae, summary.lane3.nrc_mae
    );
    println!(
        "  BELLEK / HIZ         : Peak RSS = {:.1} MB | Çözüm = {:.2} ms/iz",
        summary.peak_rss_mb, summary.avg_track_solve_ms_per_track
    );
    println!("  Özet JSON            : {:?}", sum_path);
    println!("================================================================================");

    Ok(())
}
