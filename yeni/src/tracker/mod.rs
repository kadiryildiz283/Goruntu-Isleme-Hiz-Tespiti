// Girdi: Kare başına izleyici girdisi (TrackerFrame: kare no, zaman, tespit, kutu, CPE temas kestirimi, kırpılma),
//        zaman adımı (dt), Pinhole kamera modeli, gerçek top çapı (mm), isteğe bağlı zemin düzlemi
//   Örnek: TrackerFrame { frame_idx: 0, timestamp_sec: 0.0, detected: true, bbox: [172,34,80,89],
//                         contact: Some(CpeEstimate{u:212,v:123,σu:4.5,σv:26.7,..}), cpe_quality: 0.91, clipped: false }
// Çıktı: Her kare için 3B konum (X, Y, Z mm) ± σ, ham 3B hız (mm/s), Kalman filtreli 3B hız (mm/s),
//        çift derinlik (χ²) sonuçları ve özet istatistikler

pub mod dual_depth;
pub mod multi;
pub mod nrc;
#[allow(unused_imports)]
pub use dual_depth::{DualDepthResult, DualDepthVerifier};
#[allow(unused_imports)]
pub use multi::{
    estimate_hfov_from_parallel_tracks_and_pitch, solve_tracks_3d_parallel, universal_class_width_mm,
    CompletedTrack, MotionVpCalibration, MultiDet, MultiObjectTracker, MultiTrackerConfig, TrackedObjectResult,
};
#[allow(unused_imports)]
pub use nrc::{infer_nrc, load_default_nrc_model, load_nrc_model, weighted_median_speed, NrcOnnxModel, DEFAULT_NRC_ONNX};

use crate::cpe::{CpeEstimate, CpeSource};
use crate::geometry::{GroundPlane, PinholeCamera, Point3D};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::time::Instant;

// İzleyici ve NRC çıkarımı için ablasyon/çalıştırma seçenekleri
#[derive(Debug, Clone)]
pub struct TrackerOptions {
    pub use_nrc: bool,
    pub nrc_model_path: Option<PathBuf>,
    pub force_nrc: bool,
}

impl Default for TrackerOptions {
    // Varsayılan seçenekler: Evrensel NRC ONNX aktif, varsayılan şampiyon model kullanılır
    fn default() -> Self {
        Self {
            use_nrc: true,
            nrc_model_path: None,
            force_nrc: false,
        }
    }
}

// İzleyicinin bir kare için aldığı girdi
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackerFrame {
    pub frame_idx: usize,
    pub timestamp_sec: f64,
    pub detected: bool,
    pub conf: f64,
    pub bbox: [u32; 4],
    // CPE temas noktası kestirimi (tespit varsa zorunlu)
    pub contact: Option<CpeEstimate>,
    // CPE maske kalitesi (öznitelik 9), HUD için
    pub cpe_quality: f64,
    // Kutu görüntü kenarında kırpılmış mı
    pub clipped: bool,
}

// kutsal_amac.md:69-83'te tanımlanan 14 NRC özniteliğinin isimleri
pub const NRC_FEATURE_NAMES: [&str; 14] = [
    "X_ground",
    "Z_ground",
    "v_raw",
    "du_dt",
    "dv_dt",
    "sigma_position",
    "bbox_width",
    "bbox_height",
    "bottom_y",
    "yolo_conf",
    "kalman_innovation",
    "heading_change",
    "track_age",
    "window_dt",
];

// Her karedeki 3B kinematik ve filtreleme kayıtlarını tutan veri yapısı
#[derive(Debug, Clone)]
pub struct SpeedRecord {
    pub frame_idx: usize,
    pub timestamp_sec: f64,
    pub detected: bool,
    pub raw_cx: f64,
    pub raw_cy: f64,
    pub box_w: f64,
    pub box_h: f64,
    // Ölçüm olarak Kalman'a verilen 3B nokta (füzyon derinliğiyle, mm); ölçüm yoksa None
    pub point_3d: Option<Point3D>,
    // Ölçüm derinliğinin belirsizliği (mm); ölçüm yoksa sonsuz
    pub sigma_z_mm: f64,
    // Ham 3B hız (türev bazlı, mm/s)
    pub raw_speed_3d_mm_s: f64,
    // Kalman ile filtrelenmiş 3B konum (mm)
    pub kalman_point_3d: Point3D,
    // Kalman ile filtrelenmiş 3B hız (mm/s)
    pub kalman_speed_3d_mm_s: f64,
    pub kalman_vx_mm_s: f64,
    pub kalman_vy_mm_s: f64,
    pub kalman_vz_mm_s: f64,
    // CPE alanları
    pub contact_u: f64,
    pub contact_v: f64,
    pub contact_sigma_v: f64,
    pub cpe_source: Option<CpeSource>,
    pub cpe_quality: f64,
    // Çift derinlik alanları (top merkezi derinlikleri)
    pub z_pinhole_mm: Option<f64>,
    pub z_ground_mm: Option<f64>,
    pub chi2: Option<f64>,
    pub discrepancy_pct: f64,
    pub is_on_ground: bool,
    // Takip ve durum bayrakları
    pub is_clipped: bool,
    pub is_out_of_view: bool,
    pub is_stationary: bool,
    // kutsal_amac.md 14 NRC özniteliği alanları
    pub du_dt: f64,
    pub dv_dt: f64,
    pub yolo_conf: f64,
    pub kalman_innovation_m: f64,
    pub heading_change_deg: f64,
    pub track_age: usize,
    pub window_dt: f64,
    // kutsal_amac.md ONNX NRC (Neural Residual Corrector) çıktıları
    pub nrc_delta_v_m_s: f64,
    pub nrc_speed_3d_mm_s: f64,
    pub nrc_weight: f64,
    // Kararlı ve filtrelenmiş gösterge hızı
    pub is_converged: bool,
    pub smoothed_speed_kmh: f64,
}

impl SpeedRecord {
    // kutsal_amac.md:69-83'te tanımlanan 14 NRC özniteliğini sırayla döner:
    // [1: X_ground (m), 2: Z_ground (m), 3: v_raw (m/s), 4: du_dt (px/s), 5: dv_dt (px/s),
    //  6: sigma_position (m), 7: bbox_width (0-1), 8: bbox_height (0-1), 9: bottom_y (0-1),
    //  10: yolo_conf (0-1), 11: kalman_innovation (m), 12: heading_change (deg),
    //  13: track_age (kare), 14: window_dt (s)]
    pub fn nrc_features(&self, img_w: u32, img_h: u32) -> [f64; 14] {
        let x_ground_m = self.kalman_point_3d.x / 1000.0;
        let z_ground_m = self.kalman_point_3d.z / 1000.0;
        let v_raw_m_s = self.kalman_speed_3d_mm_s / 1000.0;
        let sigma_pos_m = if self.sigma_z_mm.is_finite() {
            self.sigma_z_mm / 1000.0
        } else {
            1.0
        };
        let bbox_w_norm = if img_w > 0 {
            (self.box_w / img_w as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bbox_h_norm = if img_h > 0 {
            (self.box_h / img_h as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let bottom_y_norm = if img_h > 0 {
            (self.contact_v / img_h as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };

        [
            x_ground_m,
            z_ground_m,
            v_raw_m_s,
            self.du_dt,
            self.dv_dt,
            sigma_pos_m,
            bbox_w_norm,
            bbox_h_norm,
            bottom_y_norm,
            self.yolo_conf,
            self.kalman_innovation_m,
            self.heading_change_deg,
            (self.track_age.min(25)) as f64,
            self.window_dt,
        ]
    }
}

// Tüm video boyunca elde edilen 3B hareket ve hız özet raporu
#[derive(Debug, Clone)]
#[allow(dead_code)]
pub struct SpeedSummary {
    pub total_frames: usize,
    pub detected_frames: usize,
    pub tracking_duration_sec: f64,
    pub total_distance_3d_mm: f64,
    pub max_raw_speed_mm_s: f64,
    pub max_filtered_speed_mm_s: f64,
    pub avg_moving_speed_mm_s: f64,
    pub avg_depth_z_mm: f64,
    // ONNX NRC düzeltmeli hız özet metrikleri (mm/s)
    pub max_nrc_speed_mm_s: f64,
    pub avg_nrc_speed_mm_s: f64,
    // kutsal_amac.md Madde 7: Hız belirsizliği (±σ_v) ve düşük güven reddi (rejection gate)
    pub speed_uncertainty_mm_s: f64,
    pub confidence_score: f64,
    pub is_rejected: bool,
    pub rejection_reason: Option<String>,
    // Gerçek zamanlılık (JRTIP) zamanlama dökümü: Çift-Derinlik + Kalman (ms) ve NRC ONNX (ms)
    pub dual_depth_kalman_ms: f64,
    pub nrc_infer_ms: f64,
}

// 1B Sabit Hızlı Kalman Filtresi: [konum, hız] durum vektörünü izler
#[derive(Debug, Clone, Copy)]
struct Kalman1D {
    pos: f64,
    vel: f64,
    p_pos: f64,
    p_vel: f64,
    p_pos_vel: f64,
    q_acc: f64, // süreç (ivme) gürültüsü
    r_meas: f64, // ölçüm gürültüsü
    initialized: bool,
}

impl Kalman1D {
    // Yeni bir 1B Kalman filtresi başlatır
    fn new(q_acc: f64, r_meas: f64) -> Self {
        let p_vel_init = if q_acc > 1000.0 { 225_000_000.0 } else { 1000.0 };
        Self {
            pos: 0.0,
            vel: 0.0,
            p_pos: 100.0,
            p_vel: p_vel_init,
            p_pos_vel: 0.0,
            q_acc,
            r_meas,
            initialized: false,
        }
    }

    // İlk ölçüm ile filtreyi kurar
    fn init(&mut self, pos: f64) {
        self.pos = pos;
        self.vel = 0.0;
        self.initialized = true;
    }

    // Tahmin adımı (x = x + v*dt)
    fn predict(&mut self, dt: f64) {
        if !self.initialized {
            return;
        }
        self.pos += self.vel * dt;

        let dt2 = dt * dt;
        let dt3 = dt2 * dt / 2.0;
        let dt4 = dt2 * dt2 / 4.0;

        self.p_pos += 2.0 * dt * self.p_pos_vel + dt2 * self.p_vel + dt4 * self.q_acc;
        self.p_pos_vel += dt * self.p_vel + dt3 * self.q_acc;
        self.p_vel += dt2 * self.q_acc;
    }

    // Güncelleme adımı (Ölçüm ile düzeltme, opsiyonel fiziksel ivme sınırlayıcı ile)
    fn update(&mut self, meas_pos: f64, adaptive_r: Option<f64>, max_delta_v: Option<f64>) {
        if !self.initialized {
            self.init(meas_pos);
            if self.q_acc > 1000.0 {
                if let Some(r_val) = adaptive_r {
                    self.p_pos = r_val.max(100.0);
                    self.p_vel = (r_val * 20.0).clamp(150_000_000.0, 350_000_000.0);
                }
            }
            return;
        }

        let r = adaptive_r.unwrap_or(self.r_meas).max(1e-6);
        let p_pos_prior = self.p_pos;
        let p_pv_prior = self.p_pos_vel;
        let p_vel_prior = self.p_vel;

        let s = p_pos_prior + r;
        if s <= 0.0 || !s.is_finite() {
            return;
        }

        let k_pos = p_pos_prior / s;
        let k_vel = p_pv_prior / s;

        let y = meas_pos - self.pos;
        self.pos += k_pos * y;

        let raw_delta_v = k_vel * y;
        let delta_v = match max_delta_v {
            Some(max_dv) if max_dv > 0.0 => raw_delta_v.clamp(-max_dv, max_dv),
            _ => raw_delta_v,
        };
        self.vel += delta_v;

        self.p_pos = ((1.0 - k_pos) * p_pos_prior).max(1e-3);
        self.p_pos_vel = (1.0 - k_pos) * p_pv_prior;
        self.p_vel = (p_vel_prior - k_vel * p_pv_prior).max(1e-3);
    }

    // Hızı sönümle (Hedef kaybolurken veya dururken sönümleme)
    fn damp_velocity(&mut self, factor: f64) {
        self.vel *= factor;
    }

    // Hızı sıfırla (ZUPT: Zero-Velocity Update)
    fn zero_velocity(&mut self) {
        self.vel = 0.0;
        self.p_vel = 10.0;
        self.p_pos_vel = 0.0;
    }

    // Durağan halden harekete geçişte hız varyansını canlandır (sluggish lag önlenir)
    fn wake_from_stationary(&mut self) {
        if self.q_acc <= 1000.0 && self.p_vel < 500.0 {
            self.p_vel = 500.0;
        }
    }

    // Yeniden tespit edildiğinde konumu ata ve hızı sıfırla (Re-entry reset)
    fn reset_pos(&mut self, pos: f64) {
        self.pos = pos;
        self.vel = 0.0;
        self.p_pos = 100.0;
        self.p_pos_vel = 0.0;
        self.p_vel = if self.q_acc > 1000.0 { 225_000_000.0 } else { 500.0 };
        self.initialized = true;
    }

    // Ölçüm belirsizliği (r_init) ile konumu ata ve hızı sıfırla (uzak mesafe başlangıç yakınsaması için)
    fn reset_pos_with_r(&mut self, pos: f64, r_init: f64) {
        self.pos = pos;
        self.vel = 0.0;
        self.p_pos = if self.q_acc > 1000.0 { r_init.max(100.0) } else { 100.0 };
        self.p_pos_vel = 0.0;
        self.p_vel = if self.q_acc > 1000.0 {
            (r_init * 20.0).clamp(150_000_000.0, 350_000_000.0)
        } else {
            500.0
        };
        self.initialized = true;
    }

    // Kısa süreli kayıp sonrası konumu güncelle ama hızı (momentum) koru
    fn reset_pos_keep_vel(&mut self, pos: f64) {
        self.pos = pos;
        self.p_pos = 100.0;
        self.p_pos_vel = 0.0;
        self.p_vel = (self.p_vel * 1.5).max(100.0);
        self.initialized = true;
    }
}

// 3B Uzayda [X, Y, Z] eksenlerini bağımsız izleyen Kalman Filtre Kümesi
struct KalmanFilter3D {
    kx: Kalman1D,
    ky: Kalman1D,
    kz: Kalman1D,
}

impl KalmanFilter3D {
    // 3B Kalman filtresini süreç ve ölçüm parametreleriyle başlatır
    fn new(is_vehicle: bool) -> Self {
        if is_vehicle {
            Self {
                // Araç dinamikleri (sabit hızlı seyirde pürüzsüz hız ve uzak mesafede hızlı yakınsama)
                kx: Kalman1D::new(1_500_000.0, 9.0),
                ky: Kalman1D::new(500_000.0, 9.0),
                kz: Kalman1D::new(2_500_000.0, 25.0),
            }
        } else {
            Self {
                kx: Kalman1D::new(100.0, 9.0),  // Yatay: 3mm titreme payı
                ky: Kalman1D::new(100.0, 9.0),  // Dikey: 3mm titreme payı
                kz: Kalman1D::new(200.0, 25.0), // Derinlik: Z^2 gürültüsüne duyarlı
            }
        }
    }

    // Zaman adımı tahmini
    fn predict(&mut self, dt: f64) {
        self.kx.predict(dt);
        self.ky.predict(dt);
        self.kz.predict(dt);
    }

    // 3B nokta ölçümü ile güncelleme yapar; eksen başına ölçüm varyansı (mm²) CPE/derinlik σ'sından gelir
    fn update(&mut self, pt: &Point3D, r: [f64; 3], max_delta_v: Option<f64>) {
        self.kx.update(pt.x, Some(r[0]), max_delta_v);
        self.ky.update(pt.y, Some(r[1]), max_delta_v);
        self.kz.update(pt.z, Some(r[2]), max_delta_v);
    }

    // 3B Konumu yeniden konumlandır ama hızı (momentum) koru
    fn reset_pos_keep_vel(&mut self, pt: &Point3D) {
        self.kx.reset_pos_keep_vel(pt.x);
        self.ky.reset_pos_keep_vel(pt.y);
        self.kz.reset_pos_keep_vel(pt.z);
    }

    // Güncel filtrelenmiş 3B konumu döner
    fn current_point(&self) -> Point3D {
        Point3D {
            x: self.kx.pos,
            y: self.ky.pos,
            z: self.kz.pos,
        }
    }

    // Güncel filtrelenmiş 3B hız büyüklüğünü (mm/s) döner
    fn current_speed_3d(&self) -> f64 {
        (self.kx.vel.powi(2) + self.ky.vel.powi(2) + self.kz.vel.powi(2)).sqrt()
    }

    // 3B Hız vektörünü sönümle
    fn damp_velocity(&mut self, factor: f64) {
        self.kx.damp_velocity(factor);
        self.ky.damp_velocity(factor);
        self.kz.damp_velocity(factor);
    }

    // 3B Hız vektörünü sıfırla (ZUPT)
    fn zero_velocity(&mut self) {
        self.kx.zero_velocity();
        self.ky.zero_velocity();
        self.kz.zero_velocity();
    }

    // Durağan halden harekete geçişte 3B hız varyansını canlandır
    fn wake_from_stationary(&mut self) {
        self.kx.wake_from_stationary();
        self.ky.wake_from_stationary();
        self.kz.wake_from_stationary();
    }

    // 3B Konumu yeniden konumlandır ve hızı sıfırla
    #[allow(dead_code)]
    fn reset_pos(&mut self, pt: &Point3D) {
        self.kx.reset_pos(pt.x);
        self.ky.reset_pos(pt.y);
        self.kz.reset_pos(pt.z);
    }

    // 3B Konumu ölçüm varyanslarıyla yeniden konumlandır ve hızı sıfırla
    fn reset_pos_with_r(&mut self, pt: &Point3D, r: [f64; 3]) {
        self.kx.reset_pos_with_r(pt.x, r[0]);
        self.ky.reset_pos_with_r(pt.y, r[1]);
        self.kz.reset_pos_with_r(pt.z, r[2]);
    }
}

// Bir ölçüm noktası için eksen başına Kalman ölçüm varyansını (mm²) üretir.
// X = (u-cx) Z / fx  =>  σ_X² ≈ ((u-cx)/fx)² σ_Z² + (Z/fx)² σ_px²  (Y için benzer); R_Z = σ_Z²
fn measurement_variance(camera: &PinholeCamera, u: f64, v: f64, z: f64, sigma_z: f64) -> [f64; 3] {
    const SIGMA_PX: f64 = 1.0;
    let ax = (u - camera.cx) / camera.fx;
    let ay = (v - camera.cy) / camera.fy;
    let floor = 1e-6;
    [
        (ax * ax * sigma_z * sigma_z + (z / camera.fx).powi(2) * SIGMA_PX * SIGMA_PX).max(floor),
        (ay * ay * sigma_z * sigma_z + (z / camera.fy).powi(2) * SIGMA_PX * SIGMA_PX).max(floor),
        (sigma_z * sigma_z).max(floor),
    ]
}

// Kare girdilerinden 3B konum, ham hız, adaptif Kalman hızı ve çift derinlik doğrulamasını hesaplar
//
// Args: frames - kare başına izleyici girdisi; dt - kare aralığı (s); camera; ball_real_diameter_mm;
//       ground_plane - isteğe bağlı zemin (None ise zemin yolu kapalı)
// Returns: (SpeedRecord listesi, SpeedSummary)
// Raises: dt ≤ 0 veya tespit edilmiş karede CPE kestirimi eksikse hata (Fail-Closed)
#[allow(dead_code)]
pub fn compute_speed_profile_3d(
    frames: &[TrackerFrame],
    dt: f64,
    camera: &PinholeCamera,
    ball_real_diameter_mm: f64,
    ground_plane: Option<&GroundPlane>,
) -> Result<(Vec<SpeedRecord>, SpeedSummary), Box<dyn std::error::Error>> {
    compute_speed_profile_3d_with_options(frames, dt, camera, ball_real_diameter_mm, ground_plane, false)
}

pub fn compute_speed_profile_3d_with_options(
    frames: &[TrackerFrame],
    dt: f64,
    camera: &PinholeCamera,
    ball_real_diameter_mm: f64,
    ground_plane: Option<&GroundPlane>,
    force_nrc: bool,
) -> Result<(Vec<SpeedRecord>, SpeedSummary), Box<dyn std::error::Error>> {
    let opts = TrackerOptions {
        use_nrc: true,
        nrc_model_path: None,
        force_nrc,
    };
    compute_speed_profile_3d_with_config(frames, dt, camera, ball_real_diameter_mm, ground_plane, &opts)
}

// Yapılandırılabilir izleyici: NRC açma/kapama, özel NRC ONNX modeli ve ayrıntılı ms zamanlaması destekler
pub fn compute_speed_profile_3d_with_config(
    frames: &[TrackerFrame],
    dt: f64,
    camera: &PinholeCamera,
    ball_real_diameter_mm: f64,
    ground_plane: Option<&GroundPlane>,
    opts: &TrackerOptions,
) -> Result<(Vec<SpeedRecord>, SpeedSummary), Box<dyn std::error::Error>> {
    // Kural 2.2: Zaman adımı dt <= 0 durumunda hız hesaplanamaz (Fail-Closed)
    if dt <= 0.0 || !dt.is_finite() {
        return Err("Zaman adımı (dt) sıfırdan büyük ve sonlu olmalıdır".into());
    }

    let verifier = DualDepthVerifier::default();
    let mut records = Vec::with_capacity(frames.len());
    let is_vehicle = ball_real_diameter_mm >= 500.0;
    let mut kalman = KalmanFilter3D::new(is_vehicle);
    // Evrensel ölçekten bağımsız çarpımsal NRC v2 (5 mm/s .. 105+ km/h) ablasyon bayrağına göre yüklenir
    let _ = opts.force_nrc;
    let nrc_onnx = if !opts.use_nrc {
        None
    } else if let Some(ref custom_path) = opts.nrc_model_path {
        Some(load_nrc_model(custom_path)?)
    } else {
        load_default_nrc_model()
    };

    let t_tracker_start = Instant::now();
    let mut nrc_infer_total_ms = 0.0f64;

    let mut prev_detected_3d: Option<(Point3D, f64)> = None;
    let mut prev_bbox: Option<[u32; 4]> = None;
    let mut static_window: VecDeque<(f64, f64, f64, f64, f64)> = VecDeque::with_capacity(32);
    let mut prev_was_stationary = false;
    let mut seen_unclipped_meas = false;
    let mut prev_center: Option<(f64, f64, f64)> = None;
    let mut prev_heading_rad: Option<f64> = None;
    let mut current_track_age: usize = 0;
    let mut stationary_count: usize = 0;
    let mut consecutive_lost: usize = 0;
    let mut total_distance_3d = 0.0;
    let mut depth_sum = 0.0;
    let mut depth_count = 0usize;
    let mut last_valid_nrc_delta_v: Option<f64> = None;
    let mut last_valid_nrc_speed_mm_s: Option<f64> = None;

    for f in frames {
        let (idx, ts, detected, bbox) = (f.frame_idx, f.timestamp_sec, f.detected, f.bbox);
        let (cx, cy, bw, bh) = if detected {
            (bbox[0] as f64 + bbox[2] as f64 / 2.0, bbox[1] as f64 + bbox[3] as f64 / 2.0, bbox[2] as f64, bbox[3] as f64)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        if detected {
            current_track_age += 1;
        } else {
            current_track_age = 0;
        }
        let mut track_age = current_track_age;

        let mut du_dt = 0.0;
        let mut dv_dt = 0.0;
        if detected {
            if let Some((pcx, pcy, pts)) = prev_center {
                let delta_t = ts - pts;
                if delta_t > 1e-4 {
                    du_dt = (cx - pcx) / delta_t;
                    dv_dt = (cy - pcy) / delta_t;
                }
            }
            prev_center = Some((cx, cy, ts));
        } else {
            prev_center = None;
        }

        // 1. Ölçüm: CPE temas noktası + çift derinlik (χ²) + füzyon
        let mut measurement: Option<(Point3D, [f64; 3], f64)> = None;
        let mut dual: Option<DualDepthResult> = None;
        if detected {
            let contact = f
                .contact
                .ok_or_else(|| format!("Kare {}: tespit var ama CPE temas kestirimi yok", idx))?;
            let res = verifier.verify(camera, ground_plane, bbox, &contact, ball_real_diameter_mm, f.clipped)?;
            if let Some(z) = res.fused_z {
                // Top merkezinin görüntüsü kutu merkezine yaklaşık eşittir
                let pt = Point3D { x: (cx - camera.cx) * z / camera.fx, y: (cy - camera.cy) * z / camera.fy, z };
                measurement = Some((pt, measurement_variance(camera, cx, cy, z, res.sigma_fused), res.sigma_fused));
                depth_sum += z;
                depth_count += 1;
            }
            dual = Some(res);
        }

        // 2. Durur hal (çok-kareli kayan zaman penceresi ZUPT) kontrolü:
        //    Tek karelik piksel adımı küçük olsa bile 0.45 sn boyunca sürekli yer değiştirme varsa
        //    (örn. 5 mm/s = 0.4 px/kare yavaş hareket) durur hal tetiklenmez; yalnızca gerçek salınım kilitlenir.
        const STATIC_WINDOW_SEC: f64 = 0.45;
        let is_subpixel_static = match (detected, prev_bbox) {
            (true, Some(p)) => {
                let du = cx - (p[0] as f64 + p[2] as f64 / 2.0);
                let dv = cy - (p[1] as f64 + p[3] as f64 / 2.0);
                let dw = bw - p[2] as f64;
                let dh = bh - p[3] as f64;
                let step_static = du.abs() < 1.5 && dv.abs() < 1.5 && dw.abs() < 1.5 && dh.abs() < 2.0;
                let is_exact_dup = du.abs() < 0.25 && dv.abs() < 0.25 && dw.abs() < 0.25 && dh.abs() < 0.25;
                let window_static = if let Some(&(_, ox, oy, obw, obh)) = static_window.front() {
                    let net_disp = (cx - ox).hypot(cy - oy);
                    let net_dw = (bw - obw).abs();
                    let net_dh = (bh - obh).abs();
                    net_disp < 2.2 && net_dw < 2.5 && net_dh < 3.0
                } else {
                    true
                };
                let pixel_static = step_static && window_static;
                if is_vehicle {
                    // Araç uzaktayken (Z > 5m) piksel değişimi doğal olarak küçüktür; ancak video başı donuk kareler (is_exact_dup) durağan sayılır
                    let is_close = measurement.as_ref().map(|(pt, _, _)| pt.z < 5000.0).unwrap_or(true);
                    (pixel_static && is_close) || (is_exact_dup && kalman.current_speed_3d() < 3000.0)
                } else {
                    pixel_static
                }
            }
            _ => false,
        };
        if detected {
            stationary_count = if is_subpixel_static { stationary_count + 1 } else { 0 };
            prev_bbox = Some(bbox);
            static_window.push_back((ts, cx, cy, bw, bh));
            while static_window.len() > 2 {
                if let Some(&(front_ts, ..)) = static_window.front() {
                    if ts - front_ts > STATIC_WINDOW_SEC {
                        static_window.pop_front();
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        } else {
            stationary_count = 0;
            prev_bbox = None;
            static_window.clear();
        }
        let is_stationary = detected && stationary_count >= 2;
        if prev_was_stationary && !is_stationary && detected && !is_vehicle {
            kalman.wake_from_stationary();
        }
        prev_was_stationary = is_stationary;

        // 3. Görüş dışı ve kayıp takip yönetimi
        let max_lost_for_coasting = if is_vehicle { 6 } else { 1 };
        let was_lost = consecutive_lost > max_lost_for_coasting;
        let is_out_of_view = if !detected {
            consecutive_lost += 1;
            consecutive_lost >= 2
        } else {
            consecutive_lost = 0;
            false
        };

        // 4. Hız ve Kalman
        let mut raw_speed_3d_mm_s = 0.0;
        let mut kalman_innovation_m = 0.0;
        match measurement {
            Some((current_pt, r, _)) => {
                let pred_pt = kalman.current_point();
                let ix = (current_pt.x - pred_pt.x) / 1000.0;
                let iy = (current_pt.y - pred_pt.y) / 1000.0;
                let iz = (current_pt.z - pred_pt.z) / 1000.0;
                kalman_innovation_m = (ix * ix + iy * iy + iz * iz).sqrt();

                let can_coast_momentum = is_vehicle
                    && consecutive_lost > 0
                    && consecutive_lost <= max_lost_for_coasting
                    && kalman.kz.initialized
                    && kalman.current_speed_3d() > 2500.0;

                let first_unclipped_after_entry = !f.clipped && !seen_unclipped_meas && kalman.kz.initialized;
                if !f.clipped {
                    seen_unclipped_meas = true;
                }

                if can_coast_momentum && !first_unclipped_after_entry {
                    // Kısa süreli takip kaybında araç durmaz; momentum korunur
                    kalman.reset_pos_keep_vel(&current_pt);
                    du_dt = 0.0;
                    dv_dt = 0.0;
                } else if was_lost || !kalman.kz.initialized || first_unclipped_after_entry {
                    // Yeniden giriş veya kenar-kırpılmalı girişten ilk temiz tam kareye geçiş:
                    // kırpılma sırasında ezilmiş düşük p_vel taşınmaz, temiz ölçüm varyansıyla hızla kenetlenilir
                    kalman.reset_pos_with_r(&current_pt, r);
                    kalman_innovation_m = 0.0;
                    du_dt = 0.0;
                    dv_dt = 0.0;
                    current_track_age = 1;
                    track_age = 1;
                    prev_heading_rad = None;
                } else if is_stationary {
                    if is_vehicle {
                        // Video başındaki tekrarlı/donuk karelerde (pre-roll freeze) hız varyansını çökertme;
                        // araç gerçekten harekete başladığında temiz yakınsaması için filtreyi hazır tut
                        kalman.reset_pos_with_r(&current_pt, r);
                        kalman_innovation_m = 0.0;
                        du_dt = 0.0;
                        dv_dt = 0.0;
                        current_track_age = 1;
                        track_age = 1;
                        prev_heading_rad = None;
                    } else {
                        // ZUPT: fiziksel olarak duran cisimde hız gürültüsü söndürülür
                        kalman.predict(dt);
                        kalman.update(&current_pt, r, None);
                        kalman.damp_velocity(0.2);
                        if stationary_count >= 4 {
                            kalman.zero_velocity();
                        }
                    }
                } else {
                    let mut teleported = false;
                    if let Some((prev_pt, prev_ts)) = prev_detected_3d {
                        let delta_t = ts - prev_ts;
                        // Kural 2.2: Δt > 0; boşluk üzerinden türev alınmaz
                        if delta_t > 1e-4 && delta_t < dt * 2.5 {
                            let d_3d = current_pt.distance_to(&prev_pt);
                            let max_step_dist = if is_vehicle { 5000.0 } else { 1500.0 };
                            if d_3d > max_step_dist {
                                // 1 karede 5 metreden (>540 km/h) fazla zıplama: arka plan veya farklı araç atlaması
                                kalman.reset_pos_with_r(&current_pt, r);
                                kalman_innovation_m = 0.0;
                                du_dt = 0.0;
                                dv_dt = 0.0;
                                current_track_age = 1;
                                track_age = 1;
                                prev_heading_rad = None;
                                teleported = true;
                            } else {
                                let raw_v = d_3d / delta_t;
                                // Fiziksel sınır kontrolü (sanity check: araçlar için 100 m/s = 360 km/h, top için 10 m/s)
                                let max_sanity_v = if is_vehicle { 100_000.0 } else { 10_000.0 };
                                if raw_v < max_sanity_v {
                                    raw_speed_3d_mm_s = raw_v;
                                    total_distance_3d += d_3d;
                                }
                            }
                        }
                    }
                    if !teleported {
                        kalman.predict(dt);
                        let max_dv = if is_vehicle && track_age >= 6 { Some(3500.0) } else { None };
                        kalman.update(&current_pt, r, max_dv);
                    }
                }
                prev_detected_3d = Some((current_pt, ts));
            }
            None => {
                // Ölçüm yok (tespit yok veya kırpılmış kutu + zemin yok): türev zinciri kırılır
                prev_detected_3d = None;
                if detected || consecutive_lost == 1 {
                    kalman.predict(dt);
                } else if is_vehicle && consecutive_lost <= 6 {
                    // Araçlarda kısa süreli görüş kaybında ataletle sabit hızda ilerleme (inertial coasting)
                    kalman.predict(dt);
                } else if consecutive_lost < 4 {
                    kalman.damp_velocity(0.4);
                    kalman.predict(dt);
                } else {
                    kalman.zero_velocity();
                }
            }
        }

        let k_pt = kalman.current_point();
        let k_speed_3d = if is_out_of_view || (is_stationary && stationary_count >= 3) {
            0.0
        } else {
            kalman.current_speed_3d()
        };

        let mut heading_change_deg = 0.0;
        let current_vx = kalman.kx.vel;
        let current_vz = kalman.kz.vel;
        let horizontal_speed = (current_vx * current_vx + current_vz * current_vz).sqrt();
        if detected && horizontal_speed > 50.0 {
            let current_heading = current_vx.atan2(current_vz);
            if let Some(prev_h) = prev_heading_rad {
                let mut diff = (current_heading - prev_h).abs();
                while diff > std::f64::consts::PI {
                    diff = (2.0 * std::f64::consts::PI - diff).abs();
                }
                heading_change_deg = diff.to_degrees();
            }
            prev_heading_rad = Some(current_heading);
        }

        let (contact_u, contact_v, contact_sigma_v, cpe_source) = match (detected, f.contact) {
            (true, Some(c)) => (c.u, c.v, c.sigma_v, Some(c.source)),
            _ => (0.0, 0.0, f64::INFINITY, None),
        };

        let is_converged = detected
            && track_age >= 5
            && k_speed_3d >= 2500.0
            && (k_pt.z < 70_000.0 || track_age >= 8);

        let mut rec = SpeedRecord {
            frame_idx: idx,
            timestamp_sec: ts,
            detected,
            raw_cx: cx,
            raw_cy: cy,
            box_w: bw,
            box_h: bh,
            point_3d: measurement.map(|m| m.0),
            sigma_z_mm: measurement.map(|m| m.2).unwrap_or(f64::INFINITY),
            raw_speed_3d_mm_s,
            kalman_point_3d: k_pt,
            kalman_speed_3d_mm_s: k_speed_3d,
            kalman_vx_mm_s: if is_out_of_view { 0.0 } else { kalman.kx.vel },
            kalman_vy_mm_s: if is_out_of_view { 0.0 } else { kalman.ky.vel },
            kalman_vz_mm_s: if is_out_of_view { 0.0 } else { kalman.kz.vel },
            contact_u,
            contact_v,
            contact_sigma_v,
            cpe_source,
            cpe_quality: if detected { f.cpe_quality } else { 0.0 },
            z_pinhole_mm: dual.and_then(|d| d.z_pinhole),
            z_ground_mm: dual.and_then(|d| d.z_ground),
            chi2: dual.and_then(|d| d.chi2),
            discrepancy_pct: dual.map(|d| d.relative_discrepancy_pct).unwrap_or(0.0),
            is_on_ground: dual.map(|d| d.is_on_ground).unwrap_or(false),
            is_clipped: detected && f.clipped,
            is_out_of_view,
            is_stationary,
            du_dt,
            dv_dt,
            yolo_conf: f.conf,
            kalman_innovation_m,
            heading_change_deg,
            track_age,
            window_dt: dt,
            nrc_delta_v_m_s: 0.0,
            nrc_speed_3d_mm_s: k_speed_3d,
            nrc_weight: 0.0,
            is_converged,
            smoothed_speed_kmh: 0.0,
        };

        // Tüm ölçeklerde (düşük hızlı düzenek/masaüstü + yüksek hızlı araçlar) Evrensel ONNX NRC v2 düzeltmesi
        let is_near_exit_border = is_vehicle && (k_pt.z < 5800.0 || bw > (camera.width as f64 * 0.36));
        let nrc_speed_gate = if is_vehicle { 2500.0 } else { 1.0 };
        if detected && !rec.is_clipped && !is_near_exit_border && !rec.is_stationary && track_age >= 4 && k_speed_3d > nrc_speed_gate {
            if let Some(ref nrc_model) = nrc_onnx {
                let feats = rec.nrc_features(camera.width, camera.height);
                let t_nrc = Instant::now();
                let nrc_res = infer_nrc(nrc_model, &feats);
                nrc_infer_total_ms += t_nrc.elapsed().as_secs_f64() * 1000.0;
                if let Ok((dv_m_s, weight)) = nrc_res {
                    rec.nrc_delta_v_m_s = dv_m_s;
                    rec.nrc_speed_3d_mm_s = (k_speed_3d + dv_m_s * 1000.0).max(0.0);
                    rec.nrc_weight = weight;
                    last_valid_nrc_delta_v = Some(dv_m_s);
                    if k_pt.z >= 6500.0 && k_pt.z <= 45000.0 {
                        last_valid_nrc_speed_mm_s = Some(rec.nrc_speed_3d_mm_s);
                    } else if last_valid_nrc_speed_mm_s.is_none() {
                        last_valid_nrc_speed_mm_s = Some(rec.nrc_speed_3d_mm_s);
                    }
                }
            }
        } else if is_vehicle && detected && (rec.is_clipped || is_near_exit_border) {
            // Kırpılma başladığında (video sonu araç sahneden çıkarken) kutu daralması kaynaklı
            // hız çökmesini engellemek için son doğrulanmış tam gövde hızını koru
            if let Some(last_v) = last_valid_nrc_speed_mm_s {
                rec.nrc_speed_3d_mm_s = last_v;
                rec.nrc_delta_v_m_s = (last_v - k_speed_3d) / 1000.0;
                rec.nrc_weight = 0.5;
            } else if let Some(dv_m_s) = last_valid_nrc_delta_v {
                rec.nrc_delta_v_m_s = dv_m_s;
                rec.nrc_speed_3d_mm_s = (k_speed_3d + dv_m_s * 1000.0).max(0.0);
                rec.nrc_weight = 0.5;
            }
        } else if is_vehicle && !detected && consecutive_lost <= 6 {
            // Kısa tespit kayıplarında önceki NRC hızını koru
            if let Some(last_v) = last_valid_nrc_speed_mm_s {
                rec.nrc_speed_3d_mm_s = last_v;
                rec.nrc_delta_v_m_s = (last_v - k_speed_3d) / 1000.0;
            } else if let Some(dv_m_s) = last_valid_nrc_delta_v {
                rec.nrc_delta_v_m_s = dv_m_s;
                rec.nrc_speed_3d_mm_s = (k_speed_3d + dv_m_s * 1000.0).max(0.0);
            }
        }

        records.push(rec);
    }

    // Video HUD ve zaman serisi analizi için çift taraflı kayan pencere (Rolling Median + Kinematic Rate Limiter)
    let n = records.len();
    let mut smoothed_speeds = vec![0.0f64; n];
    for i in 0..n {
        let r = &records[i];
        if !r.detected || r.is_out_of_view || r.is_stationary {
            smoothed_speeds[i] = 0.0;
            continue;
        }
        if is_vehicle {
            let win_start = i.saturating_sub(6);
            let win_end = (i + 7).min(n);
            let mut window_vals = Vec::new();
            for j in win_start..win_end {
                let rj = &records[j];
                if rj.detected && !rj.is_stationary && rj.track_age >= 4 && rj.nrc_speed_3d_mm_s > 1000.0 {
                    window_vals.push(rj.nrc_speed_3d_mm_s * 0.0036);
                }
            }
            if window_vals.is_empty() {
                for j in win_start..win_end {
                    let rj = &records[j];
                    if rj.detected && !rj.is_stationary && rj.nrc_speed_3d_mm_s > 1000.0 {
                        window_vals.push(rj.nrc_speed_3d_mm_s * 0.0036);
                    }
                }
            }
            if !window_vals.is_empty() {
                window_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                smoothed_speeds[i] = window_vals[window_vals.len() / 2];
            } else {
                smoothed_speeds[i] = r.nrc_speed_3d_mm_s * 0.0036;
            }
        } else {
            smoothed_speeds[i] = if r.nrc_weight > 0.0 { r.nrc_speed_3d_mm_s } else { r.kalman_speed_3d_mm_s };
        }
    }

    for (i, r) in records.iter_mut().enumerate() {
        r.smoothed_speed_kmh = smoothed_speeds[i];
    }

    // Özet metrikler
    let detected_records: Vec<_> = records.iter().filter(|r| r.detected).collect();
    let max_raw = detected_records.iter().map(|r| r.raw_speed_3d_mm_s).fold(0.0, f64::max);
    let max_filtered = detected_records.iter().map(|r| r.kalman_speed_3d_mm_s).fold(0.0, f64::max);
    let max_nrc = detected_records.iter().map(|r| r.nrc_speed_3d_mm_s).fold(0.0, f64::max);
    let moving_speed_floor = if is_vehicle { 5.0 } else { 1.0 };
    let moving: Vec<_> = detected_records
        .iter()
        .filter(|r| !r.is_stationary && r.kalman_speed_3d_mm_s > moving_speed_floor)
        .collect();
    let avg_moving = if moving.is_empty() {
        0.0
    } else {
        moving.iter().map(|r| r.kalman_speed_3d_mm_s).sum::<f64>() / moving.len() as f64
    };
    let nrc_weighted_pairs: Vec<(f64, f64)> = moving
        .iter()
        .filter(|r| r.nrc_weight > 0.0)
        .map(|r| (r.nrc_speed_3d_mm_s, r.nrc_weight))
        .collect();
    let avg_nrc = if !nrc_weighted_pairs.is_empty() {
        weighted_median_speed(&nrc_weighted_pairs)
    } else {
        avg_moving
    };

    // kutsal_amac.md Madde 7: Hız belirsizliği (±σ_v) ve düşük güven reddi (rejection gate)
    let speed_samples: Vec<f64> = if !nrc_weighted_pairs.is_empty() {
        nrc_weighted_pairs.iter().map(|&(v, _)| v).collect()
    } else {
        moving.iter().map(|r| r.kalman_speed_3d_mm_s).collect()
    };
    let speed_uncertainty_mm_s = if speed_samples.len() >= 2 {
        let mut sorted = speed_samples.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = sorted[sorted.len() / 2];
        let mut abs_devs: Vec<f64> = sorted.iter().map(|&v| (v - med).abs()).collect();
        abs_devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad = abs_devs[abs_devs.len() / 2];
        // Normal dağılım tutarlılık faktörü 1.4826 * MAD / sqrt(N) + ölçeğe uygun taban belirsizlik
        let unc_floor = if is_vehicle { 15.0 } else { 0.5 };
        (1.4826 * mad / (speed_samples.len() as f64).sqrt()).max(unc_floor)
    } else {
        0.0
    };

    let mean_yolo_conf = if !moving.is_empty() {
        moving.iter().map(|r| r.yolo_conf).sum::<f64>() / moving.len() as f64
    } else {
        0.0
    };
    let on_ground_ratio = if !moving.is_empty() {
        moving.iter().filter(|r| r.is_on_ground).count() as f64 / moving.len() as f64
    } else {
        0.0
    };
    let sample_factor = (moving.len() as f64 / 8.0).clamp(0.0, 1.0);
    let confidence_score = if moving.is_empty() {
        0.0
    } else if ground_plane.is_some() {
        (0.45 * sample_factor + 0.35 * mean_yolo_conf + 0.20 * on_ground_ratio).clamp(0.0, 1.0)
    } else {
        (0.55 * sample_factor + 0.45 * mean_yolo_conf).clamp(0.0, 1.0)
    };

    let (is_rejected, rejection_reason) = if detected_records.len() < 3 {
        (true, Some(format!("Yetersiz tespit karesi ({} < 3)", detected_records.len())))
    } else if !moving.is_empty() && avg_nrc > 100.0 && (speed_uncertainty_mm_s / avg_nrc) > 0.35 {
        (
            true,
            Some(format!(
                "Yüksek bağıl hız belirsizliği (±%{:.1} > %35.0)",
                (speed_uncertainty_mm_s / avg_nrc) * 100.0
            )),
        )
    } else if !moving.is_empty() && confidence_score < 0.30 {
        (
            true,
            Some(format!("Düşük izleme güven skoru ({:.2} < 0.30)", confidence_score)),
        )
    } else {
        (false, None)
    };

    let total_tracker_ms = t_tracker_start.elapsed().as_secs_f64() * 1000.0;
    let dual_depth_kalman_ms = (total_tracker_ms - nrc_infer_total_ms).max(0.0);

    let summary = SpeedSummary {
        total_frames: records.len(),
        detected_frames: detected_records.len(),
        tracking_duration_sec: records.len() as f64 * dt,
        total_distance_3d_mm: total_distance_3d,
        max_raw_speed_mm_s: max_raw,
        max_filtered_speed_mm_s: max_filtered,
        avg_moving_speed_mm_s: avg_moving,
        avg_depth_z_mm: if depth_count > 0 { depth_sum / depth_count as f64 } else { 0.0 },
        max_nrc_speed_mm_s: max_nrc,
        avg_nrc_speed_mm_s: avg_nrc,
        speed_uncertainty_mm_s,
        confidence_score,
        is_rejected,
        rejection_reason,
        dual_depth_kalman_ms,
        nrc_infer_ms: nrc_infer_total_ms,
    };

    Ok((records, summary))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test için taban çizgisi CPE kestirimli kare girdisi üretir
    fn frame(idx: usize, dt: f64, detected: bool, bbox: [u32; 4]) -> TrackerFrame {
        let contact = detected.then(|| CpeEstimate {
            u: bbox[0] as f64 + bbox[2] as f64 / 2.0,
            v: (bbox[1] + bbox[3]) as f64,
            sigma_u: 0.05 * bbox[3] as f64,
            sigma_v: 0.3 * bbox[3] as f64,
            source: CpeSource::Baseline,
        });
        TrackerFrame {
            frame_idx: idx,
            timestamp_sec: idx as f64 * dt,
            detected,
            conf: if detected { 0.9 } else { 0.0 },
            bbox,
            contact,
            cpe_quality: 0.9,
            clipped: false,
        }
    }

    // 1 piksellik kutu gürültüsüyle duran topta hızın 0'a kilitlendiğini doğrular (ZUPT)
    #[test]
    fn test_stationary_deadzone_locks_zero_speed() {
        let cam = PinholeCamera::from_hfov(478, 850, 65.0).unwrap();
        let dt = 1.0 / 30.0;
        let boxes = [[100, 100, 50, 50], [100, 101, 51, 50], [101, 100, 50, 51], [100, 100, 50, 50], [100, 101, 51, 50], [101, 100, 50, 50]];
        let frames: Vec<_> = boxes.iter().enumerate().map(|(i, b)| frame(i, dt, true, *b)).collect();
        let (records, _) = compute_speed_profile_3d(&frames, dt, &cam, 40.0, None).unwrap();
        assert!(records[2].is_stationary);
        assert_eq!(records[2].raw_speed_3d_mm_s, 0.0);
        assert_eq!(records[4].kalman_speed_3d_mm_s, 0.0);
        assert_eq!(records[5].kalman_speed_3d_mm_s, 0.0);
    }

    // Yavaş ama sürekli hareketin (0.4 px/kare ≈ 5 mm/s) çok-kareli ZUPT tarafından sıfırlanmadığını doğrular
    #[test]
    fn test_slow_continuous_motion_not_zeroed_by_zupt() {
        let cam = PinholeCamera::from_hfov(2160, 646, 69.5).unwrap();
        let gp = GroundPlane::new(691.0, 89.0).unwrap();
        let dt = 1.0 / 30.0;
        // 5.0 mm/s hız -> Z=658 mm, fx≈1555 -> ~0.394 px/kare (120 kare = 4 saniye)
        let px_per_frame = 5.0 * dt * cam.fx / 657.8;
        let frames: Vec<_> = (0..120)
            .map(|i| {
                let x = (400.0 + i as f64 * px_per_frame).round() as u32;
                frame(i, dt, true, [x, 250, 157, 157])
            })
            .collect();
        let (records, summary) = compute_speed_profile_3d(&frames, dt, &cam, 66.5, Some(&gp)).unwrap();
        let late_moving = records[30..].iter().filter(|r| !r.is_stationary).count();
        assert!(late_moving >= 85, "yavaş sürekli hareket ZUPT ile kesilmemeli: late_moving={}", late_moving);
        assert!(
            (summary.avg_moving_speed_mm_s - 5.0).abs() < 0.7,
            "5 mm/s beklenen yavaş hız doğru ölçülmeli: {:.2} mm/s",
            summary.avg_moving_speed_mm_s
        );
    }

    // Görüş dışına çıkışta hızın sönümlendiğini ve yeniden girişte sahte türev alınmadığını doğrular
    #[test]
    fn test_consecutive_lost_velocity_decay_and_reentry() {
        let cam = PinholeCamera::from_hfov(478, 850, 65.0).unwrap();
        let dt = 1.0 / 30.0;
        let mut frames = vec![
            frame(0, dt, true, [100, 200, 50, 50]),
            frame(1, dt, true, [100, 250, 50, 50]),
            frame(2, dt, true, [100, 300, 50, 50]),
        ];
        for i in 3..7 {
            frames.push(frame(i, dt, false, [0, 0, 0, 0]));
        }
        frames.push(frame(7, dt, true, [100, 150, 50, 50]));
        let (records, _) = compute_speed_profile_3d(&frames, dt, &cam, 40.0, None).unwrap();
        assert!(records[4].is_out_of_view);
        assert_eq!(records[6].kalman_speed_3d_mm_s, 0.0);
        assert_eq!(records[7].raw_speed_3d_mm_s, 0.0);
        assert!(!records[7].is_out_of_view);
    }

    // Kırpılmış kutu + zemin yok: ölçüm üretilmez, uydurma derinlik yok, türev zinciri kırılır
    #[test]
    fn test_clipped_without_ground_has_no_measurement() {
        let cam = PinholeCamera::from_hfov(478, 850, 65.0).unwrap();
        let dt = 1.0 / 30.0;
        let mut frames = vec![frame(0, dt, true, [100, 200, 50, 50]), frame(1, dt, true, [0, 210, 30, 50])];
        frames[1].clipped = true;
        frames.push(frame(2, dt, true, [100, 220, 50, 50]));
        let (records, _) = compute_speed_profile_3d(&frames, dt, &cam, 40.0, None).unwrap();
        assert!(records[1].is_clipped);
        assert!(records[1].point_3d.is_none());
        assert!(records[1].sigma_z_mm.is_infinite());
        assert_eq!(records[2].raw_speed_3d_mm_s, 0.0);
    }

    // Tespit edilmiş karede CPE kestirimi yoksa hata verildiğini doğrular (Fail-Closed)
    #[test]
    fn test_missing_contact_fails_closed() {
        let cam = PinholeCamera::from_hfov(478, 850, 65.0).unwrap();
        let mut f = frame(0, 0.033, true, [100, 200, 50, 50]);
        f.contact = None;
        assert!(compute_speed_profile_3d(&[f], 0.033, &cam, 40.0, None).is_err());
    }

    // 14 NRC özniteliğinin kutsal_amac.md sırasına göre sonlu ve doğru üretildiğini doğrular
    #[test]
    fn test_nrc_14_features() {
        let cam = PinholeCamera::from_hfov(640, 480, 65.0).unwrap();
        let dt = 1.0 / 30.0;
        let frames = vec![
            frame(0, dt, true, [100, 100, 50, 50]),
            frame(1, dt, true, [110, 105, 52, 50]),
        ];
        let (records, _) = compute_speed_profile_3d(&frames, dt, &cam, 40.0, None).unwrap();
        let f1 = records[1].nrc_features(640, 480);
        assert_eq!(f1.len(), 14);
        assert_eq!(records[1].track_age, 2);
        assert!((f1[9] - 0.9).abs() < 1e-4); // yolo_conf
        assert!(f1.iter().all(|v| v.is_finite()));
    }

    // TrackerOptions::use_nrc = false iken NRC ONNX çıkarımının tamamen atlandığını doğrular
    #[test]
    fn test_tracker_options_disable_nrc() {
        let cam = PinholeCamera::from_hfov(1920, 1080, 64.5).unwrap();
        let dt = 1.0 / 30.0;
        let frames: Vec<TrackerFrame> = (0..12)
            .map(|i| frame(i, dt, true, [600 + i as u32 * 8, 450, 180 + i as u32 * 4, 140]))
            .collect();
        let opts = TrackerOptions {
            use_nrc: false,
            nrc_model_path: None,
            force_nrc: false,
        };
        let (records, summary) =
            compute_speed_profile_3d_with_config(&frames, dt, &cam, 2060.0, None, &opts).unwrap();
        assert_eq!(summary.nrc_infer_ms, 0.0);
        assert!(summary.dual_depth_kalman_ms >= 0.0);
        assert!(records.iter().all(|r| r.nrc_weight == 0.0 && r.nrc_delta_v_m_s == 0.0));
    }
}
