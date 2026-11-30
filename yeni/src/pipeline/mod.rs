// Girdi: video_path (.mp4), output_dir, max_frames (isteğe bağlı), conf_threshold, SceneConfig (session.json)
//   Örnek: process_video_and_compute_speed("src/video1.mp4", "output", None, 0.25, &scene)
// Çıktı: PipelineOutput (SpeedSummary, CSV yolları, MP4 video yolu, SpeedRecord vektörü) ve diskte:
//   output/speed_profile_3d.csv  — kare başına 3B kinematik, CPE ve çift derinlik sonuçları
//   output/cpe_features.csv      — kare başına 12 kutsal CPE özniteliği + ham ölçümler (eğitim girdisi)
//   output/speed_bev_side_by_side.mp4 — kamera + kuş bakışı yan yana video

use crate::cpe::{extract_features, is_bbox_clipped, CpeEstimate, CpeEstimator, CpeFeatures, FEATURE_NAMES, FEATURE_VERSION};
use crate::geometry::{calibrate_video_ground_plane, GroundPlane, PinholeCamera};
use crate::helper::ask_qwen::resolve_path;
use crate::scene::{coco_id_to_name, CameraSpec, SceneConfig, ValueSource};
use crate::tracker::{
    compute_speed_profile_3d_with_config, SpeedRecord, SpeedSummary, TrackerFrame, TrackerOptions,
    NRC_FEATURE_NAMES,
};
use crate::video::load_frames_to_ram;
use crate::yolo::yolo::{draw_bbox, infer_frame_all, load_yolo_model};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

// Ham tespit sonucu ve (tespit varsa) CPE öznitelikleri
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[allow(dead_code)]
pub struct FrameDetection {
    pub frame_idx: usize,
    pub timestamp_sec: f64,
    pub detected: bool,
    pub conf: f64,
    pub bbox: [u32; 4],
    // Öznitelik çıkarımı başarısızsa None (CPE taban çizgisi kutudan çalışmaya devam eder)
    pub features: Option<CpeFeatures>,
    pub class_id: u32,
}

// Çoklu ablasyon ve değerlendirme kipi kıyaslamaları için dedektör+CPE ham tespit önbelleği
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VideoDetectionCache {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub conf_threshold: f32,
    pub target_classes: Vec<u32>,
    pub decode_ms: f64,
    pub detect_ms: f64,
    pub static_filter_ms: f64,
    pub cpe_feat_ms: f64,
    pub detections: Vec<FrameDetection>,
}

// Modül bazlı gerçek zamanlılık gecikme ve bellek (RSS) profili (JRTIP değerlendirmesi için)
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct PipelineTimings {
    pub total_frames: usize,
    pub detected_frames: usize,
    pub width: u32,
    pub height: u32,
    pub video_fps: f64,
    pub rayon_threads: usize,
    pub decode_ms: f64,
    pub detect_ms: f64,
    pub static_filter_ms: f64,
    pub cpe_feat_ms: f64,
    pub cpe_infer_ms: f64,
    pub sgpe_ms: f64,
    pub dual_depth_kalman_ms: f64,
    pub nrc_infer_ms: f64,
    pub csv_write_ms: f64,
    pub render_bev_ms: f64,
    pub total_compute_ms: f64,
    pub total_end_to_end_ms: f64,
    pub compute_fps: f64,
    pub end_to_end_fps: f64,
    pub peak_rss_mb: f64,
}

// Linux /proc/self/status üzerinden sürecin tepe bellek kullanımını (VmHWM, MB) okur
pub fn read_peak_rss_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f64>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

// Boru hattı çalışma ve ablasyon yapılandırması
#[derive(Debug, Clone)]
pub struct PipelineOptions {
    pub render_video: bool,
    pub active_time_window_sec: Option<(f64, f64)>,
    pub detector: DetectorKind,
    pub force_nrc: bool,
    pub disable_sgpe: bool,
    pub disable_nrc: bool,
    pub nrc_model_override: Option<PathBuf>,
    pub write_csvs: bool,
    pub det_cache_path: Option<PathBuf>,
}

impl Default for PipelineOptions {
    // Varsayılan tam boru hattı: YOLO26s + SGPE + CPE + DualDepth + Kalman + Evrensel NRC
    fn default() -> Self {
        Self {
            render_video: false,
            active_time_window_sec: None,
            detector: DetectorKind::Yolo,
            force_nrc: false,
            disable_sgpe: false,
            disable_nrc: false,
            nrc_model_override: None,
            write_csvs: true,
            det_cache_path: None,
        }
    }
}

// Analiz süreci tam çıktı paketi
#[allow(dead_code)]
pub struct PipelineOutput {
    pub summary: SpeedSummary,
    pub timings: PipelineTimings,
    pub sgpe_used: bool,
    pub sgpe_pitch_deg: Option<f64>,
    pub csv_path: PathBuf,
    pub features_csv_path: PathBuf,
    pub nrc_csv_path: PathBuf,
    pub video_path: PathBuf,
    pub records: Vec<SpeedRecord>,
    pub width: u32,
    pub height: u32,
}

// Sahne sözleşmesinden Pinhole kamera modelini kurar
fn build_camera(scene: &SceneConfig, width: u32, height: u32) -> Result<PinholeCamera, Box<dyn std::error::Error>> {
    match scene.camera {
        CameraSpec::Hfov(h) => PinholeCamera::from_hfov(width, height, h.value),
        CameraSpec::Intrinsics { fx, fy, cx, cy } => PinholeCamera::from_intrinsics(width, height, fx.value, fy.value, cx.value, cy.value),
    }
}

// Bir .mp4 videosunu RAM'e alır, her karede hedef nesneyi tespit eder, CPE öznitelik/temas kestirimi yapar,
// çift derinlik + adaptif Kalman ile 3B hızı hesaplar ve sonuçları diske yazar (video çizimi dahil)
#[allow(dead_code)]
pub fn process_video_and_compute_speed(
    video_path: &Path,
    output_dir: &Path,
    max_frames: Option<usize>,
    conf_threshold: f32,
    scene: &SceneConfig,
) -> Result<PipelineOutput, Box<dyn std::error::Error>> {
    process_video_options(video_path, output_dir, max_frames, conf_threshold, scene, true, None)
}

// Seçenekli video işleme: toplu veri seti taramalarında video çizimini atlayarak (render_video = false)
// ve isteğe bağlı aktif zaman penceresi (active_time_window_sec) kullanarak çok yüksek hızda
// yalnızca CSV özniteliklerini çıkarmayı sağlar
// Hedef nesne kutusu tespit motoru seçimi (yalnızca Aşama 3.1'i değiştirir; geri kalan tüm mimari aynıdır)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectorKind {
    Yolo,
    PomponLab,
}

// sRGB -> CIE-LAB (OpenCV 0..255 ölçeği) dönüşümü
#[inline]
fn rgb_to_cv_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    #[inline]
    fn lin(c: u8) -> f32 {
        let v = c as f32 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    }
    #[inline]
    fn f_xyz(t: f32) -> f32 {
        if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
    }
    let rl = lin(r);
    let gl = lin(g);
    let bl = lin(b);
    let x = (0.412453 * rl + 0.357580 * gl + 0.180423 * bl) / 0.950456;
    let y = 0.212671 * rl + 0.715160 * gl + 0.072169 * bl;
    let z = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;
    let fx = f_xyz(x);
    let fy = f_xyz(y);
    let fz = f_xyz(z);
    let l_star = (116.0 * fy - 16.0).clamp(0.0, 100.0);
    let a_star = 500.0 * (fx - fy);
    let b_star = 200.0 * (fy - fz);
    (l_star * 2.55, a_star + 128.0, b_star + 128.0)
}

// Düzenek üzerindeki sarı-yeşil ponpon hedefini CIE-LAB renk uzayında tespit edip [x, y, w, h] kutusu döner
fn detect_pompon_lab_rgb(frame: &image::RgbImage) -> Vec<(f64, [u32; 4], u32)> {
    let (w, h) = frame.dimensions();
    if w < 16 || h < 16 {
        return Vec::new();
    }
    // 2x2 örnekleme ile hızlı bağlantılı bileşen analizi
    let step = 2usize;
    let gw = (w as usize) / step;
    let gh = (h as usize) / step;
    let y_min_g = (70usize / step).min(gh);
    let y_max_g = (540usize / step).min(gh);

    let mut mask = vec![false; gw * gh];
    for gy in y_min_g..y_max_g {
        let py = (gy * step) as u32;
        for gx in 0..gw {
            let px = (gx * step) as u32;
            let p = frame.get_pixel(px, py);
            let (l, a, b) = rgb_to_cv_lab(p[0], p[1], p[2]);
            if l > 165.0 && a < 123.0 && b > 140.0 {
                mask[gy * gw + gx] = true;
            }
        }
    }

    let mut visited = vec![false; gw * gh];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(1024);
    let mut best: Option<(usize, usize, usize, usize, usize)> = None; // (area_cells, x0, y0, x1, y1)

    for gy in y_min_g..y_max_g {
        for gx in 0..gw {
            let start = gy * gw + gx;
            if !mask[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            stack.clear();
            stack.push((gx, gy));
            let (mut x0, mut x1, mut y0, mut y1) = (gx, gx, gy, gy);
            let mut count = 0usize;

            while let Some((cx, cy)) = stack.pop() {
                count += 1;
                if cx < x0 { x0 = cx; }
                if cx > x1 { x1 = cx; }
                if cy < y0 { y0 = cy; }
                if cy > y1 { y1 = cy; }

                let neighbors = [
                    (cx.wrapping_sub(1), cy),
                    (cx + 1, cy),
                    (cx, cy.wrapping_sub(1)),
                    (cx, cy + 1),
                ];
                for (nx, ny) in neighbors {
                    if nx < gw && ny >= y_min_g && ny < y_max_g {
                        let ni = ny * gw + nx;
                        if mask[ni] && !visited[ni] {
                            visited[ni] = true;
                            stack.push((nx, ny));
                        }
                    }
                }
            }

            let area_px = count * step * step;
            if !(3000..=65000).contains(&area_px) {
                continue;
            }
            let bw = ((x1 - x0 + 1) * step) as f64;
            let bh = ((y1 - y0 + 1) * step) as f64;
            let ar = bw / bh.max(1.0);
            if !(0.45..=2.2).contains(&ar) {
                continue;
            }
            if best.map_or(true, |(ba, ..)| area_px > ba) {
                best = Some((area_px, x0 * step, y0 * step, (x1 + 1) * step, (y1 + 1) * step));
            }
        }
    }

    match best {
        Some((area_px, x0, y0, x1, y1)) => {
            let bw = (x1.saturating_sub(x0)).max(1) as u32;
            let bh = (y1.saturating_sub(y0)).max(1) as u32;
            let fill = (area_px as f64 / (bw as f64 * bh as f64)).clamp(0.0, 1.0);
            let conf = (fill / 0.785).clamp(0.55, 0.99);
            vec![(conf, [x0 as u32, y0 as u32, bw, bh], 32)]
        }
        None => Vec::new(),
    }
}

pub fn process_video_options(
    video_path: &Path,
    output_dir: &Path,
    max_frames: Option<usize>,
    conf_threshold: f32,
    scene: &SceneConfig,
    render_video: bool,
    active_time_window_sec: Option<(f64, f64)>,
) -> Result<PipelineOutput, Box<dyn std::error::Error>> {
    process_video_with_detector(
        video_path,
        output_dir,
        max_frames,
        conf_threshold,
        scene,
        render_video,
        active_time_window_sec,
        DetectorKind::Yolo,
        false,
    )
}

// Geriye dönük uyumlu sarmalayıcı: dedektör seçimiyle tam boru hattını çalıştırır
pub fn process_video_with_detector(
    video_path: &Path,
    output_dir: &Path,
    max_frames: Option<usize>,
    conf_threshold: f32,
    scene: &SceneConfig,
    render_video: bool,
    active_time_window_sec: Option<(f64, f64)>,
    detector: DetectorKind,
    force_nrc: bool,
) -> Result<PipelineOutput, Box<dyn std::error::Error>> {
    let opts = PipelineOptions {
        render_video,
        active_time_window_sec,
        detector,
        force_nrc,
        ..PipelineOptions::default()
    };
    process_video_with_config(video_path, output_dir, max_frames, conf_threshold, scene, &opts)
}

// Yapılandırılabilir ve modül bazlı zamanlamalı (JRTIP profiler) uçtan uca 3B hız boru hattı
pub fn process_video_with_config(
    video_path: &Path,
    output_dir: &Path,
    max_frames: Option<usize>,
    conf_threshold: f32,
    scene: &SceneConfig,
    opts: &PipelineOptions,
) -> Result<PipelineOutput, Box<dyn std::error::Error>> {
    let render_video = opts.render_video;
    let active_time_window_sec = opts.active_time_window_sec;
    let detector = opts.detector;
    let t_total_start = Instant::now();

    // İsteğe bağlı ham tespit + CPE öznitelik önbelleği (yalnızca video çizimi kapalı ve tam videoda)
    let loaded_cache: Option<VideoDetectionCache> = if !render_video
        && max_frames.is_none()
        && active_time_window_sec.is_none()
        && detector == DetectorKind::Yolo
    {
        opts.det_cache_path.as_ref().and_then(|p| {
            let raw = fs::read_to_string(p).ok()?;
            let cache: VideoDetectionCache = serde_json::from_str(&raw).ok()?;
            if (cache.conf_threshold - conf_threshold).abs() < 1e-6
                && cache.target_classes == scene.target_classes
                && !cache.detections.is_empty()
            {
                Some(cache)
            } else {
                None
            }
        })
    } else {
        None
    };

    let (
        meta,
        mut frames,
        decode_ms,
        detect_ms,
        static_filter_ms,
        cpe_feat_ms,
        detections,
        camera,
        ground_plane,
        cpe,
    ) = if let Some(cache) = loaded_cache {
        let meta = crate::video::VideoMetadata {
            width: cache.width,
            height: cache.height,
            fps: cache.fps,
            total_frames: Some(cache.detections.len()),
        };
        let camera = build_camera(scene, meta.width, meta.height)?;
        let ground_plane = match scene.ground {
            Some(g) => Some(GroundPlane::new(g.camera_height_mm.value, g.pitch_deg.value)?),
            None => None,
        };
        let cpe = CpeEstimator::load(scene.cpe_model.as_deref())?;
        (
            meta,
            Vec::new(),
            cache.decode_ms,
            cache.detect_ms,
            cache.static_filter_ms,
            cache.cpe_feat_ms,
            cache.detections,
            camera,
            ground_plane,
            cpe,
        )
    } else {
        println!(">>> 1. Video RAM'e yükleniyor: {:?}", video_path);
        let t0 = Instant::now();
        let (meta, mut frames) = load_frames_to_ram(video_path, max_frames)?;
        let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "    RAM'e {} kare yüklendi ({}x{}, {:.2} FPS) [{:.1} ms]",
            frames.len(),
            meta.width,
            meta.height,
            meta.fps,
            decode_ms
        );
        if frames.is_empty() {
            return Err("Videodan hiç kare okunamadı".into());
        }

        let camera = build_camera(scene, meta.width, meta.height)?;
        println!(
            "    Pinhole Modeli: fx={:.1}px, fy={:.1}px, cx={:.1}, cy={:.1} (HFOV: {:.1}°)",
            camera.fx, camera.fy, camera.cx, camera.cy, camera.hfov_deg
        );
        let ground_plane = match scene.ground {
            Some(g) => Some(GroundPlane::new(g.camera_height_mm.value, g.pitch_deg.value)?),
            None => None,
        };
        match ground_plane {
            Some(gp) => println!("    Zemin Düzlemi: h_cam={:.1}mm, pitch={:.1}°", gp.h_cam_mm, gp.pitch_deg),
            None => println!("    Zemin Düzlemi: YOK (zemin ışını ve çift derinlik kapalı)"),
        }
        if scene.has_assumptions() {
            println!("    UYARI: Sahnede ölçülmemiş (ASSUMED) değerler var; metrik sonuçlar doğrulanmış değildir.");
        }

        // CPE kestiricisi: model verilmişse yüklenir ve doğrulanır, verilmemişse taban çizgisi
        let cpe = CpeEstimator::load(scene.cpe_model.as_deref())?;
        println!("    CPE: {}", cpe.label());

        // 2. Hedef dedektörü hazırlığı (YOLO26s veya düzenek ponpon LAB)
        let yolo_model = match detector {
            DetectorKind::Yolo => {
                println!(">>> 2. YOLO26s ONNX modeli hazırlanıyor...");
                Some(load_yolo_model(&resolve_path("yolo26s.onnx"))?)
            }
            DetectorKind::PomponLab => {
                println!(">>> 2. Hedef dedektörü: POMPON-LAB (geri kalan tüm mimari orijinal CPE/Kalman/NRC/BEV)");
                None
            }
        };

        // 3. Tespit + CPE öznitelikleri (Rayon paralel). Öznitelikler kutu çizilmeden ÖNCE hesaplanır.
        println!(">>> 3. Kareler üzerinde nesne tespiti ve CPE öznitelik çıkarımı (Rayon paralel)...");
        let t_detect_start = Instant::now();
        let dt_local = if meta.fps > 0.0 { 1.0 / meta.fps } else { 1.0 / 30.0 };

        // Aşama 3.1: Tüm karelerde (veya aktif zaman penceresinde) aday hedef nesneleri çıkar
        let frame_candidates: Vec<Vec<(f64, [u32; 4], u32)>> = frames
            .par_iter()
            .enumerate()
            .map(|(idx, frame)| {
                if let Some((t_min, t_max)) = active_time_window_sec {
                    let ts = idx as f64 * dt_local;
                    if ts < t_min || ts > t_max {
                        return Vec::new();
                    }
                }
                match (&yolo_model, detector) {
                    (Some(model), DetectorKind::Yolo) => {
                        infer_frame_all(model, frame, conf_threshold, &scene.target_classes).unwrap_or_default()
                    }
                    (_, DetectorKind::PomponLab) => detect_pompon_lab_rgb(frame),
                    _ => Vec::new(),
                }
            })
            .collect();
        let detect_ms = t_detect_start.elapsed().as_secs_f64() * 1000.0;
        let t_static_start = Instant::now();

        // Aşama 3.2: Statik arka plan tespiti (örn. otopark veya yol kenarında duran durağan araçlar)
        struct StaticAnchor {
            cx: f64,
            cy: f64,
            w: f64,
            h: f64,
            count: usize,
        }

        let mut anchors: Vec<StaticAnchor> = Vec::new();
        for candidates in &frame_candidates {
            for &(_conf, bbox, _cls) in candidates {
                let cx = bbox[0] as f64 + bbox[2] as f64 / 2.0;
                let cy = bbox[1] as f64 + bbox[3] as f64 / 2.0;
                let w = bbox[2] as f64;
                let h = bbox[3] as f64;
                let mut matched = false;
                for a in &mut anchors {
                    if (a.cx - cx).abs() < 25.0 && (a.cy - cy).abs() < 25.0 && (a.w - w).abs() < 30.0 && (a.h - h).abs() < 30.0 {
                        let n = a.count as f64;
                        a.cx = (a.cx * n + cx) / (n + 1.0);
                        a.cy = (a.cy * n + cy) / (n + 1.0);
                        a.w = (a.w * n + w) / (n + 1.0);
                        a.h = (a.h * n + h) / (n + 1.0);
                        a.count += 1;
                        matched = true;
                        break;
                    }
                }
                if !matched {
                    anchors.push(StaticAnchor { cx, cy, w, h, count: 1 });
                }
            }
        }

        let active_frame_count = match active_time_window_sec {
            Some((t_min, t_max)) => {
                let f_min = (t_min / dt_local).floor().max(0.0) as usize;
                let f_max = ((t_max / dt_local).ceil() as usize).min(frames.len());
                f_max.saturating_sub(f_min)
            }
            None => frames.len(),
        };
        let min_static_frames = (active_frame_count * 45 / 100).max(55);
        let static_anchors: Vec<StaticAnchor> = if scene.ball_diameter_mm.value >= 500.0 {
            anchors.into_iter().filter(|a| a.count >= min_static_frames).collect()
        } else {
            Vec::new()
        };
        if !static_anchors.is_empty() {
            println!("    Statik arka plan ayrıştırma: {} adet durağan nesne filtrelendi (park halindeki araçlar)", static_anchors.len());
        }

        let is_static_box = |bbox: &[u32; 4]| -> bool {
            let cx = bbox[0] as f64 + bbox[2] as f64 / 2.0;
            let cy = bbox[1] as f64 + bbox[3] as f64 / 2.0;
            let w = bbox[2] as f64;
            let h = bbox[3] as f64;
            static_anchors.iter().any(|a| {
                (a.cx - cx).abs() < 25.0 && (a.cy - cy).abs() < 25.0 && (a.w - w).abs() < 25.0 && (a.h - h).abs() < 25.0
            })
        };

        // Aşama 3.3: Her kare için hareketli hedef nesneyi uzamsal süreklilikle seç ve izole sahte pozitifleri ele
        let is_vehicle_scene = scene.ball_diameter_mm.value >= 500.0;
        let mut chosen_per_frame: Vec<Option<(f64, [u32; 4], u32)>> = Vec::with_capacity(frames.len());
        let mut last_valid_center: Option<(usize, f64, f64)> = None;

        for (idx, candidates) in frame_candidates.iter().enumerate() {
            let moving: Vec<(f64, [u32; 4], u32)> = if is_vehicle_scene && !static_anchors.is_empty() {
                let non_static: Vec<_> = candidates.iter().copied().filter(|(_, bbox, _)| !is_static_box(bbox)).collect();
                if !non_static.is_empty() {
                    non_static
                } else {
                    candidates.clone()
                }
            } else {
                candidates.clone()
            };

            let chosen = if moving.is_empty() {
                None
            } else if let Some((last_idx, lcx, lcy)) = last_valid_center {
                if idx - last_idx <= 5 {
                    moving
                        .iter()
                        .copied()
                        .min_by(|a, b| {
                            let acx = a.1[0] as f64 + a.1[2] as f64 / 2.0;
                            let acy = a.1[1] as f64 + a.1[3] as f64 / 2.0;
                            let bcx = b.1[0] as f64 + b.1[2] as f64 / 2.0;
                            let bcy = b.1[1] as f64 + b.1[3] as f64 / 2.0;
                            let da = (acx - lcx).hypot(acy - lcy) - a.0 * 80.0;
                            let db = (bcx - lcx).hypot(bcy - lcy) - b.0 * 80.0;
                            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                        })
                } else {
                    moving.first().copied()
                }
            } else {
                moving.first().copied()
            };

            if let Some((_, bbox, _)) = chosen {
                let cx = bbox[0] as f64 + bbox[2] as f64 / 2.0;
                let cy = bbox[1] as f64 + bbox[3] as f64 / 2.0;
                last_valid_center = Some((idx, cx, cy));
            }
            chosen_per_frame.push(chosen);
        }

        // İzole 1 karelik uzamsal sıçramaları temizle
        let n_frames = chosen_per_frame.len();
        for i in 0..n_frames {
            if let Some((_, bbox, _)) = chosen_per_frame[i] {
                let cx = bbox[0] as f64 + bbox[2] as f64 / 2.0;
                let cy = bbox[1] as f64 + bbox[3] as f64 / 2.0;
                let prev_near = (1..=3).filter_map(|k| i.checked_sub(k)).find_map(|p| chosen_per_frame[p]);
                let next_near = (1..=3).map(|k| i + k).filter(|&n| n < n_frames).find_map(|n| chosen_per_frame[n]);

                let is_outlier = match (prev_near, next_near) {
                    (Some((_, pb, _)), Some((_, nb, _))) => {
                        let pcx = pb[0] as f64 + pb[2] as f64 / 2.0;
                        let pcy = pb[1] as f64 + pb[3] as f64 / 2.0;
                        let ncx = nb[0] as f64 + nb[2] as f64 / 2.0;
                        let ncy = nb[1] as f64 + nb[3] as f64 / 2.0;
                        let d_prev = (cx - pcx).hypot(cy - pcy);
                        let d_next = (cx - ncx).hypot(cy - ncy);
                        let d_bridge = (ncx - pcx).hypot(ncy - pcy);
                        d_prev > 250.0 && d_next > 250.0 && d_bridge < d_prev
                    }
                    (None, None) => true,
                    _ => false,
                };
                if is_outlier {
                    chosen_per_frame[i] = None;
                }
            }
        }

        let static_filter_ms = t_static_start.elapsed().as_secs_f64() * 1000.0;

        // Aşama 3.4: Seçilen hedefler için CPE özniteliklerini çıkar ve kutu çiz
        let t_cpe_feat_start = Instant::now();
        let detections: Vec<FrameDetection> = frames
            .par_iter_mut()
            .enumerate()
            .map(|(idx, frame)| {
                let ts = idx as f64 * dt_local;
                match chosen_per_frame[idx] {
                    Some((conf, bbox, class_id)) => {
                        let features = extract_features(frame, bbox, conf.clamp(0.0, 1.0)).ok();
                        if render_video {
                            draw_bbox(frame, conf, bbox, coco_id_to_name(class_id));
                        }
                        FrameDetection { frame_idx: idx, timestamp_sec: ts, detected: true, conf, bbox, features, class_id }
                    }
                    None => FrameDetection { frame_idx: idx, timestamp_sec: ts, detected: false, conf: 0.0, bbox: [0; 4], features: None, class_id: 0 },
                }
            })
            .collect();

        let cpe_feat_ms = t_cpe_feat_start.elapsed().as_secs_f64() * 1000.0;
        let detected_count = detections.iter().filter(|d| d.detected).count();
        let feature_fail = detections.iter().filter(|d| d.detected && d.features.is_none()).count();
        println!(
            "    {} / {} karede nesne bulundu, {} karede öznitelik çıkarılamadı [detect={:.1}ms, cpe_feat={:.1}ms]",
            detected_count,
            detections.len(),
            feature_fail,
            detect_ms,
            cpe_feat_ms
        );

        // Önbellek yolu verildiyse ham tespit + CPE özniteliklerini diske kaydet
        if max_frames.is_none() && active_time_window_sec.is_none() && detector == DetectorKind::Yolo {
            if let Some(ref cache_path) = opts.det_cache_path {
                if let Some(parent) = cache_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let cache = VideoDetectionCache {
                    width: meta.width,
                    height: meta.height,
                    fps: meta.fps,
                    conf_threshold,
                    target_classes: scene.target_classes.clone(),
                    decode_ms,
                    detect_ms,
                    static_filter_ms,
                    cpe_feat_ms,
                    detections: detections.clone(),
                };
                if let Ok(json_str) = serde_json::to_string(&cache) {
                    let _ = fs::write(cache_path, json_str);
                }
            }
        }

        (
            meta,
            frames,
            decode_ms,
            detect_ms,
            static_filter_ms,
            cpe_feat_ms,
            detections,
            camera,
            ground_plane,
            cpe,
        )
    };
    let detected_count = detections.iter().filter(|d| d.detected).count();
    let dt = if meta.fps > 0.0 { 1.0 / meta.fps } else { 1.0 / 30.0 };

    // 4. CPE temas kestirimi + izleyici girdileri
    println!(">>> 4. CPE temas kestirimi, çift derinlik (χ²) ve adaptif Kalman hesaplanıyor...");
    let t_cpe_infer_start = Instant::now();
    let mut tracker_frames = Vec::with_capacity(detections.len());
    let mut cpe_features_per_frame = Vec::with_capacity(detections.len());
    for d in &detections {
        let (contact, quality): (Option<CpeEstimate>, f64) = if d.detected {
            let est = match &d.features {
                Some(f) => cpe.estimate(f, d.bbox)?,
                // Öznitelik yoksa öğrenilmiş model çalıştırılamaz; kutudan taban çizgisi kullanılır
                None => CpeEstimator::Baseline.estimate(&empty_features(), d.bbox)?,
            };
            (Some(est), d.features.map(|f| f.vector[8]).unwrap_or(0.0))
        } else {
            (None, 0.0)
        };
        cpe_features_per_frame.push(d.features);
        tracker_frames.push(TrackerFrame {
            frame_idx: d.frame_idx,
            timestamp_sec: d.timestamp_sec,
            detected: d.detected,
            conf: d.conf,
            bbox: d.bbox,
            contact,
            cpe_quality: quality,
            clipped: d.detected && is_bbox_clipped(d.bbox, meta.width, meta.height),
        });
    }
    let cpe_infer_ms = t_cpe_infer_start.elapsed().as_secs_f64() * 1000.0;

    // Bakış açısına (yaw) duyarlı sabit yörünge etkin genişliği:
    // Yalnızca araç genişliği Assumed (varsayılan/VLM) olduğunda (500..3000 mm), kırpılmamış
    // karelerdeki medyan en/boy oranından sabit bir etkin genişlik hesaplanır (dW/dt = 0).
    let active_diameter_mm = if scene.ball_diameter_mm.source == ValueSource::Assumed
        && (500.0..3000.0).contains(&scene.ball_diameter_mm.value)
    {
        let mut ars: Vec<f64> = tracker_frames
            .iter()
            .filter(|f| f.detected && !f.clipped && f.bbox[2] >= 24 && f.bbox[3] >= 16)
            .map(|f| f.bbox[2] as f64 / f.bbox[3] as f64)
            .collect();
        if !ars.is_empty() {
            ars.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let med_ar = ars[ars.len() / 2];
            crate::tracker::dual_depth::effective_vehicle_width_mm(
                scene.ball_diameter_mm.value,
                med_ar * 100.0,
                100.0,
            )
        } else {
            scene.ball_diameter_mm.value
        }
    } else {
        scene.ball_diameter_mm.value
    };

    // kutsal_amac.md Madde 5: Zemin düzlemi ölçülmemişse (Assumed veya None) ve araç takibi ise
    // SGPE v1 (14->3) + SGPE v2 (7->2) ONNX modelleriyle videodan otomatik zemin/ufuk kalibrasyonu yap
    let t_sgpe_start = Instant::now();
    let mut active_ground_plane = ground_plane;
    let mut sgpe_used = false;
    let mut sgpe_pitch_deg: Option<f64> = None;
    let should_auto_sgpe = !opts.disable_sgpe
        && active_diameter_mm >= 500.0
        && match scene.ground {
            None => true,
            Some(g) => g.pitch_deg.source == ValueSource::Assumed || g.camera_height_mm.source == ValueSource::Assumed,
        };
    if should_auto_sgpe {
        let nominal_h = scene.ground.map(|g| g.camera_height_mm.value).unwrap_or(1500.0);
        if let Some(cal) = calibrate_video_ground_plane(
            &tracker_frames,
            &cpe_features_per_frame,
            &camera,
            active_diameter_mm,
            nominal_h,
        ) {
            println!(
                "    SGPE v1+v2 Otomatik Zemin Kalibrasyonu: pitch={:.2}° (h_cam={:.0}mm, R²={:.2}, q={:.2}, N={})",
                cal.est_pitch_deg,
                cal.ground_plane.h_cam_mm,
                cal.r2_fit,
                cal.mean_point_quality,
                cal.valid_points
            );
            active_ground_plane = Some(cal.ground_plane);
            sgpe_used = true;
            sgpe_pitch_deg = Some(cal.est_pitch_deg);
        }
    }
    let sgpe_ms = t_sgpe_start.elapsed().as_secs_f64() * 1000.0;

    let tracker_opts = TrackerOptions {
        use_nrc: !opts.disable_nrc,
        nrc_model_path: opts.nrc_model_override.clone(),
        force_nrc: opts.force_nrc,
    };
    let (records, summary) = compute_speed_profile_3d_with_config(
        &tracker_frames,
        dt,
        &camera,
        active_diameter_mm,
        active_ground_plane.as_ref(),
        &tracker_opts,
    )?;

    // 5. CSV çıktıları
    let t_csv_start = Instant::now();
    let csv_path = output_dir.join("speed_profile_3d.csv");
    let features_csv_path = output_dir.join("cpe_features.csv");
    let nrc_csv_path = output_dir.join("nrc_features.csv");
    if opts.write_csvs {
        fs::create_dir_all(output_dir)?;
        fs::write(&csv_path, speed_csv(&records))?;
        println!(">>> 5. 3B Hız profili kaydedildi: {:?}", csv_path);

        fs::write(&features_csv_path, features_csv(&detections, meta.width, meta.height))?;
        println!("    CPE öznitelikleri (eğitim girdisi) kaydedildi: {:?}", features_csv_path);

        let ref_speed_kmh = scene.reference_speed_kmh.map(|s| s.value);
        fs::write(&nrc_csv_path, nrc_features_csv(&records, meta.width, meta.height, ref_speed_kmh))?;
        println!("    14 NRC özniteliği (kutsal_amac.md) kaydedildi: {:?}", nrc_csv_path);
    }
    let csv_write_ms = t_csv_start.elapsed().as_secs_f64() * 1000.0;

    // 6. Yan yana video ve Homografi Kuş Bakışı (Toplu taramada render_video=false ise atlanır)
    let t_render_start = Instant::now();
    let video_out_path = output_dir.join("speed_bev_side_by_side.mp4");
    let homography_bev_path = output_dir.join("speed_bev_homography_only.mp4");
    if render_video {
        fs::create_dir_all(output_dir)?;
        // Önce temiz karelerle bağımsız Homografi Kuş Bakışı (IPM BEV) videosunu üret
        let _ = crate::video::annotator::render_homography_bev_video(
            &frames,
            &records,
            &homography_bev_path,
            meta.fps,
            Some(&camera),
            active_ground_plane.as_ref(),
        );

        let hud = crate::video::annotator::HudContext { cpe_label: cpe.label(), scene_assumed: scene.has_assumptions() };
        // Ardından asimetrik yan yana (Büyük Kamera + Kompakt Kuş Bakışı Radar/Homografi) videoyu üret
        crate::video::annotator::render_side_by_side_video(
            &mut frames,
            &records,
            &video_out_path,
            meta.fps,
            &hud,
            Some(&camera),
            active_ground_plane.as_ref(),
        )?;
    }
    let render_bev_ms = t_render_start.elapsed().as_secs_f64() * 1000.0;

    let total_compute_ms = detect_ms
        + static_filter_ms
        + cpe_feat_ms
        + cpe_infer_ms
        + sgpe_ms
        + summary.dual_depth_kalman_ms
        + summary.nrc_infer_ms;
    let total_end_to_end_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
    let total_frames = detections.len();
    let compute_fps = if total_compute_ms > 0.0 {
        total_frames as f64 / (total_compute_ms / 1000.0)
    } else {
        0.0
    };
    let end_to_end_fps = if total_end_to_end_ms > 0.0 {
        total_frames as f64 / (total_end_to_end_ms / 1000.0)
    } else {
        0.0
    };
    let timings = PipelineTimings {
        total_frames,
        detected_frames: detected_count,
        width: meta.width,
        height: meta.height,
        video_fps: meta.fps,
        rayon_threads: rayon::current_num_threads(),
        decode_ms,
        detect_ms,
        static_filter_ms,
        cpe_feat_ms,
        cpe_infer_ms,
        sgpe_ms,
        dual_depth_kalman_ms: summary.dual_depth_kalman_ms,
        nrc_infer_ms: summary.nrc_infer_ms,
        csv_write_ms,
        render_bev_ms,
        total_compute_ms,
        total_end_to_end_ms,
        compute_fps,
        end_to_end_fps,
        peak_rss_mb: read_peak_rss_mb(),
    };

    Ok(PipelineOutput {
        summary,
        timings,
        sgpe_used,
        sgpe_pitch_deg,
        csv_path,
        features_csv_path,
        nrc_csv_path,
        video_path: video_out_path,
        records,
        width: meta.width,
        height: meta.height,
    })
}

// Öznitelik çıkarılamayan karede taban çizgisi için boş öznitelik kaydı
fn empty_features() -> CpeFeatures {
    CpeFeatures {
        vector: [0.0; 12],
        mask_cx_px: 0.0,
        mask_cy_px: 0.0,
        major_px: 0.0,
        minor_px: 0.0,
        angle_rad: 0.0,
        mask_area: 0.0,
        mask_ok: false,
        clipped: false,
    }
}

// Opsiyonel sayıyı CSV hücresine çevirir (yoksa boş)
fn opt(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.*}", prec, x),
        _ => String::new(),
    }
}

// speed_profile_3d.csv içeriğini üretir
fn speed_csv(records: &[SpeedRecord]) -> String {
    let mut s = String::from(
        "frame_idx,timestamp_sec,detected,cx,cy,box_w,box_h,X_mm,Y_mm,Z_mm,sigma_z_mm,v_3d_raw_mm_s,v_3d_kalman_mm_s,vx_mm_s,vy_mm_s,vz_mm_s,\
contact_u,contact_v,contact_sigma_v,cpe_source,cpe_quality,z_pinhole_mm,z_ground_mm,chi2,discrepancy_pct,is_on_ground,is_clipped,is_out_of_view,is_stationary,\
nrc_delta_v_m_s,v_3d_nrc_mm_s,v_nrc_kmh,v_smoothed_kmh,is_converged\n",
    );
    for r in records {
        let src = match r.cpe_source {
            Some(crate::cpe::CpeSource::Learned) => "learned",
            Some(crate::cpe::CpeSource::Baseline) => "baseline",
            None => "",
        };
        let _ = writeln!(
            s,
            "{},{:.4},{},{:.1},{:.1},{:.1},{:.1},{},{},{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{},{:.3},{},{},{},{:.1},{},{},{},{},{:.4},{:.2},{:.2},{:.2},{}",
            r.frame_idx,
            r.timestamp_sec,
            r.detected,
            r.raw_cx,
            r.raw_cy,
            r.box_w,
            r.box_h,
            opt(r.point_3d.map(|p| p.x), 1),
            opt(r.point_3d.map(|p| p.y), 1),
            opt(r.point_3d.map(|p| p.z), 1),
            opt(Some(r.sigma_z_mm), 2),
            r.raw_speed_3d_mm_s,
            r.kalman_speed_3d_mm_s,
            r.kalman_vx_mm_s,
            r.kalman_vy_mm_s,
            r.kalman_vz_mm_s,
            opt(r.detected.then_some(r.contact_u), 1),
            opt(r.detected.then_some(r.contact_v), 1),
            opt(r.detected.then_some(r.contact_sigma_v), 2),
            src,
            r.cpe_quality,
            opt(r.z_pinhole_mm, 1),
            opt(r.z_ground_mm, 1),
            opt(r.chi2, 3),
            r.discrepancy_pct,
            r.is_on_ground,
            r.is_clipped,
            r.is_out_of_view,
            r.is_stationary,
            r.nrc_delta_v_m_s,
            r.nrc_speed_3d_mm_s,
            r.nrc_speed_3d_mm_s * 0.0036,
            r.smoothed_speed_kmh,
            r.is_converged
        );
    }
    s
}

// cpe_features.csv içeriğini üretir (yalnızca öznitelik çıkarılmış tespit kareleri)
fn features_csv(detections: &[FrameDetection], img_w: u32, img_h: u32) -> String {
    let mut s = String::from(
        "frame_idx,timestamp_sec,feature_version,img_w,img_h,bbox_x,bbox_y,bbox_w,bbox_h,clipped,mask_ok,\
mask_cx_px,mask_cy_px,major_px,minor_px,angle_rad,mask_area,baseline_u,baseline_v",
    );
    for n in FEATURE_NAMES {
        s.push(',');
        s.push_str(n);
    }
    s.push('\n');
    for d in detections {
        let Some(f) = d.features else { continue };
        let [x, y, w, h] = d.bbox;
        let _ = write!(
            s,
            "{},{:.4},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.5},{},{:.1},{:.1}",
            d.frame_idx,
            d.timestamp_sec,
            FEATURE_VERSION,
            img_w,
            img_h,
            x,
            y,
            w,
            h,
            f.clipped,
            f.mask_ok,
            f.mask_cx_px,
            f.mask_cy_px,
            f.major_px,
            f.minor_px,
            f.angle_rad,
            f.mask_area,
            x as f64 + w as f64 / 2.0,
            (y + h) as f64
        );
        for v in f.vector {
            let _ = write!(s, ",{:.6}", v);
        }
        s.push('\n');
    }
    s
}

// nrc_features.csv içeriğini üretir (kutsal_amac.md:69-83'teki 14 öznitelik + referans hız)
pub fn nrc_features_csv(
    records: &[SpeedRecord],
    img_w: u32,
    img_h: u32,
    ref_speed_kmh: Option<f64>,
) -> String {
    let mut s = String::from("frame_idx,timestamp_sec");
    for name in NRC_FEATURE_NAMES {
        s.push(',');
        s.push_str(name);
    }
    s.push_str(",v_real,v_real_kmh,delta_v\n");

    let v_real_m_s = ref_speed_kmh.map(|kmh| kmh / 3.6);

    for r in records {
        if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 {
            continue;
        }
        let feats = r.nrc_features(img_w, img_h);
        if !feats.iter().all(|v| v.is_finite()) {
            continue;
        }
        let _ = write!(s, "{},{:.4}", r.frame_idx, r.timestamp_sec);
        for val in feats {
            let _ = write!(s, ",{:.6}", val);
        }
        match v_real_m_s {
            Some(v_gt) => {
                let delta_v = v_gt - feats[2]; // delta_v = v_real - v_raw
                let _ = writeln!(s, ",{:.4},{:.2},{:.4}", v_gt, ref_speed_kmh.unwrap(), delta_v);
            }
            None => {
                s.push_str(",,,\n");
            }
        }
    }
    s
}
