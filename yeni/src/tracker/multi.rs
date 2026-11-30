// Girdi: Kare başına çoklu nesne tespitleri (MultiDet: COCO sınıfı, güven, bbox, CPE temas kestirimi, kırpılma)
// Çıktı: Saf Rust SORT-benzeri Çoklu Nesne Zemin İzleyici (MultiObjectTracker) ve rayon paralel
//        3B kinematik/Dual-Depth/Kalman/NRC hız profilleri (TrackedObjectResult)
//
// Evrensel Zemin Felsefesi:
//   Otomobil, motosiklet, bisiklet, yaya, otobüs, kamyon, top veya zeminde hareket eden herhangi
//   bir nesneyi aynı anda takip eder; her iz için bağımsız 3B Dual-Depth + Kalman + Evrensel NRC
//   hız kestirimi yürütür. Park/durağan arka plan nesnelerini 2B yer değiştirme kapısıyla eler.

use crate::cpe::CpeEstimate;
use crate::geometry::{GroundPlane, PinholeCamera};
use crate::tracker::{
    compute_speed_profile_3d_with_config, SpeedRecord, SpeedSummary, TrackerFrame, TrackerOptions,
};
use rayon::prelude::*;
use std::collections::HashMap;

// Tek bir karedeki tek nesne tespiti (sınıf + kutu + CPE temas noktası)
#[derive(Debug, Clone, Copy)]
pub struct MultiDet {
    pub class_id: u32,
    pub conf: f64,
    pub bbox: [u32; 4],
    pub contact: Option<CpeEstimate>,
    pub cpe_quality: f64,
    pub clipped: bool,
}

// Çoklu izleyici yapılandırma parametreleri
#[derive(Debug, Clone, Copy)]
pub struct MultiTrackerConfig {
    // Eşleştirme için minimum IoU eşiği
    pub min_iou: f64,
    // IoU küçük ama hızlı nesne (ör. motosiklet/top) için normalize merkez mesafe eşiği
    pub max_norm_center_dist: f64,
    // Kaç ardışık kayıp kareden sonra izin sonlandırılacağı
    pub max_age: usize,
    // Geçerli tamamlanmış iz sayılması için minimum gözlem karesi
    pub min_hits: usize,
    // Durağan/park nesne elemesi için minimum 2B piksel yer değiştirmesi
    pub min_displacement_px: f64,
}

impl Default for MultiTrackerConfig {
    fn default() -> Self {
        Self {
            min_iou: 0.18,
            max_norm_center_dist: 0.70,
            max_age: 8,
            min_hits: 8,
            min_displacement_px: 28.0,
        }
    }
}

// Kaba sınıf grubu (ör. pickup aracın car<->truck arası gidip gelmesinde kimliği korur;
// ama araç ile motosiklet/yaya/top birbirine karışmaz)
#[inline]
fn coarse_class_group(class_id: u32) -> u8 {
    match class_id {
        2 | 5 | 7 => 1, // dört+ tekerli motorlu taşıtlar (car, bus, truck)
        1 | 3 => 2,     // iki tekerliler (bicycle, motorcycle)
        0 => 3,         // yaya (person)
        32 => 4,        // spor topu (ball)
        _ => 5,         // diğer genel zemin nesneleri
    }
}

// Evrensel sınıf -> gerçek fiziksel genişlik/çap önseli (mm).
// Araç-dışı/özel nesnelerde (top, robot, özel hedef) VLM/AutoScale'den gelen fallback_width_mm doğrudan korunur.
pub fn universal_class_width_mm(class_id: u32, fallback_width_mm: f64) -> f64 {
    match class_id {
        2 => {
            // Binek otomobil: VLM/AutoScale segment genişliği (1550..2500 mm) geldiyse koru
            if (1550.0..=2500.0).contains(&fallback_width_mm) {
                fallback_width_mm
            } else {
                2050.0
            }
        }
        7 => {
            // Kamyonet / pickup / hafif ticari araç
            if (2000.0..=2750.0).contains(&fallback_width_mm) {
                fallback_width_mm
            } else {
                2320.0
            }
        }
        5 => 2550.0, // Otobüs (standart 2.55 m)
        3 => 600.0,  // Motosiklet (arka/ön optik gövde+gidon genişliği ~0.60 m)
        1 => 550.0,  // Bisiklet (~0.55 m)
        0 => 500.0,  // Yaya (omuz genişliği ~0.50 m)
        _ => fallback_width_mm.max(5.0),
    }
}

#[inline]
fn bbox_to_cxcywh(b: [u32; 4]) -> [f64; 4] {
    let w = b[2] as f64;
    let h = b[3] as f64;
    [b[0] as f64 + 0.5 * w, b[1] as f64 + 0.5 * h, w, h]
}

#[inline]
fn cxcywh_to_xyxy(c: [f64; 4]) -> [f64; 4] {
    [
        c[0] - 0.5 * c[2],
        c[1] - 0.5 * c[3],
        c[0] + 0.5 * c[2],
        c[1] + 0.5 * c[3],
    ]
}

#[inline]
fn compute_iou_xyxy(a: [f64; 4], b: [f64; 4]) -> f64 {
    let x1 = a[0].max(b[0]);
    let y1 = a[1].max(b[1]);
    let x2 = a[2].min(b[2]);
    let y2 = a[3].min(b[3]);
    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - inter;
    if union <= 1e-9 {
        0.0
    } else {
        inter / union
    }
}

// Aktif iz durumu (2B sabit-hızlı öngörülü)
#[derive(Debug, Clone)]
struct ActiveTrack {
    track_id: usize,
    class_votes: HashMap<u32, usize>,
    state: [f64; 4], // [cx, cy, w, h]
    vel: [f64; 4],   // [vx, vy, vw, vh] px/frame
    last_frame_idx: usize,
    missed_frames: usize,
    hits: usize,
    start_frame: usize,
    end_frame: usize,
    first_center: [f64; 2],
    last_center: [f64; 2],
    frames: Vec<TrackerFrame>,
}

impl ActiveTrack {
    fn new(track_id: usize, frame_idx: usize, timestamp_sec: f64, det: &MultiDet) -> Self {
        let st = bbox_to_cxcywh(det.bbox);
        let mut class_votes = HashMap::new();
        class_votes.insert(det.class_id, 1);
        let tf = TrackerFrame {
            frame_idx,
            timestamp_sec,
            detected: true,
            conf: det.conf,
            bbox: det.bbox,
            contact: det.contact,
            cpe_quality: det.cpe_quality,
            clipped: det.clipped,
        };
        Self {
            track_id,
            class_votes,
            state: st,
            vel: [0.0; 4],
            last_frame_idx: frame_idx,
            missed_frames: 0,
            hits: 1,
            start_frame: frame_idx,
            end_frame: frame_idx,
            first_center: [st[0], st[1]],
            last_center: [st[0], st[1]],
            frames: vec![tf],
        }
    }

    fn dominant_class(&self) -> u32 {
        self.class_votes
            .iter()
            .max_by(|(k1, v1), (k2, v2)| v1.cmp(v2).then_with(|| k2.cmp(k1)))
            .map(|(&k, _)| k)
            .unwrap_or(2)
    }

    // Bir sonraki karedeki öngörülen 2B kutuyu [cx, cy, w, h] döner
    fn predict_bbox(&self, target_frame_idx: usize) -> [f64; 4] {
        let df = target_frame_idx.saturating_sub(self.last_frame_idx).max(1) as f64;
        [
            self.state[0] + self.vel[0] * df,
            self.state[1] + self.vel[1] * df,
            (self.state[2] + self.vel[2] * df).max(4.0),
            (self.state[3] + self.vel[3] * df).max(4.0),
        ]
    }

    // Yeni gözlemle izi güncelle (aradaki kayıp kareleri detected=false olarak doldur)
    fn update(&mut self, frame_idx: usize, timestamp_sec: f64, dt_sec: f64, det: &MultiDet) {
        let df = frame_idx.saturating_sub(self.last_frame_idx);
        if df > 1 {
            // Aradaki boş kareler için detected=false boşluk kayıtları ekle (Kalman atalet sürüşü için)
            for gap in 1..df {
                let g_idx = self.last_frame_idx + gap;
                let g_ts = timestamp_sec - ((df - gap) as f64) * dt_sec;
                self.frames.push(TrackerFrame {
                    frame_idx: g_idx,
                    timestamp_sec: g_ts.max(0.0),
                    detected: false,
                    conf: 0.0,
                    bbox: [0, 0, 0, 0],
                    contact: None,
                    cpe_quality: 0.0,
                    clipped: false,
                });
            }
        }
        let obs = bbox_to_cxcywh(det.bbox);
        let step_f = df.max(1) as f64;
        let alpha = if self.hits <= 2 { 0.7 } else { 0.45 };
        for i in 0..4 {
            let inst_v = (obs[i] - self.state[i]) / step_f;
            self.vel[i] = (1.0 - alpha) * self.vel[i] + alpha * inst_v;
        }
        self.state = obs;
        self.last_frame_idx = frame_idx;
        self.missed_frames = 0;
        self.hits += 1;
        self.end_frame = frame_idx;
        self.last_center = [obs[0], obs[1]];
        *self.class_votes.entry(det.class_id).or_insert(0) += 1;
        self.frames.push(TrackerFrame {
            frame_idx,
            timestamp_sec,
            detected: true,
            conf: det.conf,
            bbox: det.bbox,
            contact: det.contact,
            cpe_quality: det.cpe_quality,
            clipped: det.clipped,
        });
    }

    fn displacement_px(&self) -> f64 {
        (self.last_center[0] - self.first_center[0]).hypot(self.last_center[1] - self.first_center[1])
    }

    fn into_completed(self) -> CompletedTrack {
        let dominant_class_id = self.dominant_class();
        let displacement_px = self.displacement_px();
        CompletedTrack {
            track_id: self.track_id,
            dominant_class_id,
            start_frame: self.start_frame,
            end_frame: self.end_frame,
            hits: self.hits,
            displacement_px,
            frames: self.frames,
        }
    }
}

// Tamamlanmış (hareketli ve yeterince uzun) tek nesne izi
#[derive(Debug, Clone)]
pub struct CompletedTrack {
    pub track_id: usize,
    pub dominant_class_id: u32,
    pub start_frame: usize,
    pub end_frame: usize,
    pub hits: usize,
    pub displacement_px: f64,
    pub frames: Vec<TrackerFrame>,
}

// 3B kinematik/Dual-Depth/Kalman/NRC çözümü tamamlanmış nesne sonucu
#[derive(Debug, Clone)]
pub struct TrackedObjectResult {
    pub track_id: usize,
    pub dominant_class_id: u32,
    pub object_width_mm: f64,
    pub start_frame: usize,
    pub end_frame: usize,
    pub hits: usize,
    pub displacement_px: f64,
    pub records: Vec<SpeedRecord>,
    pub summary: SpeedSummary,
}

// Çoklu paralel zemin izlerinden (şerit/koridor/ray) kaçış noktası + GeoCalib yerçekimi eğimi ile
// sıfır-etiketli kapalı-form odak uzaklığı ve HFOV kalibrasyonu sonucu
#[derive(Debug, Clone, Copy)]
pub struct MotionVpCalibration {
    pub vp_x: f64,
    pub vp_y: f64,
    pub focal_px: f64,
    pub hfov_deg: f64,
    pub used_tracks: usize,
    pub median_angle_err_deg: f64,
}

// Çoklu düz zemin izinin kesişiminden hareket kaçış noktasını (VP) bulup,
// f = (cy - vy) / tan(pitch) kapalı-form projektif özdeşliğiyle HFOV hesaplar (100% nesneden bağımsız)
pub fn estimate_hfov_from_parallel_tracks_and_pitch(
    tracks: &[CompletedTrack],
    img_w: u32,
    img_h: u32,
    pitch_down_deg: f64,
    roll_deg: f64,
) -> Option<MotionVpCalibration> {
    if !(12.0..=78.0).contains(&pitch_down_deg) || img_w < 64 || img_h < 64 {
        return None;
    }

    // Her düz hareketli iz için PCA (toplam en küçük kareler) 2B doğru denklemi çıkar
    struct TrackLine {
        nu: f64,
        nv: f64,
        c: f64,
        mean_u: f64,
        mean_v: f64,
        du: f64,
        dv: f64,
    }

    let mut lines: Vec<TrackLine> = Vec::new();
    for trk in tracks {
        if trk.hits < 8 || trk.displacement_px < 70.0 {
            continue;
        }
        let pts: Vec<(f64, f64)> = trk
            .frames
            .iter()
            .filter(|f| f.detected && !f.clipped)
            .filter_map(|f| f.contact.map(|c| (c.u, c.v)))
            .collect();
        if pts.len() < 8 {
            continue;
        }
        let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut sum_u, mut sum_v) = (0.0, 0.0);
        for &(u, v) in &pts {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
            sum_u += u;
            sum_v += v;
        }
        if vmax - vmin < 0.10 * img_h as f64 {
            continue;
        }
        let n = pts.len() as f64;
        let mu = sum_u / n;
        let mv = sum_v / n;
        let (mut cuu, mut cuv, mut cvv) = (0.0, 0.0, 0.0);
        for &(u, v) in &pts {
            let du = u - mu;
            let dv = v - mv;
            cuu += du * du;
            cuv += du * dv;
            cvv += dv * dv;
        }
        cuu /= n;
        cuv /= n;
        cvv /= n;

        // 2x2 simetrik kovaryans özdeğerleri
        let tr = cuu + cvv;
        let det = (cuu * cvv - cuv * cuv).max(0.0);
        let disc = ((tr * tr - 4.0 * det).max(0.0)).sqrt();
        let lam_max = 0.5 * (tr + disc);
        let lam_min = 0.5 * (tr - disc);
        if lam_max < 25.0 || (lam_min / lam_max) > 0.02 {
            // Eğri veya çok kısa iz -> atla
            continue;
        }
        // Ana yön vektörü (du, dv)
        let (du, dv) = if (cuu - lam_max).abs() < (cvv - lam_max).abs() {
            let v1 = cuv;
            let v2 = lam_max - cuu;
            let norm = v1.hypot(v2).max(1e-9);
            (v1 / norm, v2 / norm)
        } else {
            let v1 = lam_max - cvv;
            let v2 = cuv;
            let norm = v1.hypot(v2).max(1e-9);
            (v1 / norm, v2 / norm)
        };
        let nu = -dv;
        let nv = du;
        let c = -(nu * mu + nv * mv);
        lines.push(TrackLine {
            nu,
            nv,
            c,
            mean_u: mu,
            mean_v: mv,
            du,
            dv,
        });
    }

    if lines.len() < 3 {
        return None;
    }

    // Yeterli yatay yayılım kontrolü (tek şerit değil, en az 2 paralel yol/şerit yayılımı)
    let u_min = lines.iter().map(|l| l.mean_u).fold(f64::INFINITY, f64::min);
    let u_max = lines.iter().map(|l| l.mean_u).fold(f64::NEG_INFINITY, f64::max);
    if u_max - u_min < 0.16 * img_w as f64 {
        return None;
    }

    // İteratif Huber-ağırlıklı en küçük kareler (IRLS) ile kaçış noktası (vp_x, vp_y)
    let mut weights = vec![1.0f64; lines.len()];
    let (mut vx, mut vy) = (0.5 * img_w as f64, -0.5 * img_h as f64);

    for _iter in 0..8 {
        let (mut a00, mut a01, mut a11) = (0.0, 0.0, 0.0);
        let (mut b0, mut b1) = (0.0, 0.0);
        for (l, &w) in lines.iter().zip(weights.iter()) {
            a00 += w * l.nu * l.nu;
            a01 += w * l.nu * l.nv;
            a11 += w * l.nv * l.nv;
            b0 -= w * l.nu * l.c;
            b1 -= w * l.nv * l.c;
        }
        let det = a00 * a11 - a01 * a01;
        let tr = a00 + a11;
        if det <= 1e-4 * tr * tr || !det.is_finite() {
            return None;
        }
        vx = (a11 * b0 - a01 * b1) / det;
        vy = (-a01 * b0 + a00 * b1) / det;
        if !vx.is_finite() || !vy.is_finite() {
            return None;
        }

        // Huber ağırlıklarını açısal artık (radyan) üzerinden güncelle
        for (i, l) in lines.iter().enumerate() {
            let rx = vx - l.mean_u;
            let ry = vy - l.mean_v;
            let rlen = rx.hypot(ry).max(1.0);
            let sin_ang = ((l.du * ry - l.dv * rx) / rlen).abs().min(1.0);
            let ang_deg = sin_ang.asin().to_degrees();
            weights[i] = if ang_deg <= 1.5 { 1.0 } else { 1.5 / ang_deg };
        }
    }

    // Medyan açısal tutarlılık doğrulaması
    let mut ang_errs: Vec<f64> = lines
        .iter()
        .map(|l| {
            let rx = vx - l.mean_u;
            let ry = vy - l.mean_v;
            let rlen = rx.hypot(ry).max(1.0);
            (((l.du * ry - l.dv * rx) / rlen).abs().min(1.0))
                .asin()
                .to_degrees()
        })
        .collect();
    ang_errs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_ang = ang_errs[ang_errs.len() / 2];
    if med_ang > 3.5 {
        return None;
    }

    // Kamera yatıklığını (roll) düzelterek ufuk yüksekliğini hesapla: dy = cy - vy_derotated
    let cx = 0.5 * img_w as f64;
    let cy = 0.5 * img_h as f64;
    let dx0 = vx - cx;
    let dy0 = vy - cy;
    let r = (-roll_deg).to_radians();
    let y_rot = dx0 * r.sin() + dy0 * r.cos();
    let horizon_above_cy = -y_rot;
    if horizon_above_cy < 0.35 * img_h as f64 {
        return None;
    }

    let f_px = horizon_above_cy / pitch_down_deg.to_radians().tan();
    if !f_px.is_finite() || f_px < 200.0 || f_px > 20_000.0 {
        return None;
    }
    let hfov_deg = 2.0 * ((0.5 * img_w as f64) / f_px).atan().to_degrees();
    if !(20.0..=125.0).contains(&hfov_deg) {
        return None;
    }

    Some(MotionVpCalibration {
        vp_x: vx,
        vp_y: vy,
        focal_px: f_px,
        hfov_deg,
        used_tracks: lines.len(),
        median_angle_err_deg: med_ang,
    })
}

// Saf Rust Çoklu Nesne Zemin İzleyici (SORT-benzeri)
pub struct MultiObjectTracker {
    config: MultiTrackerConfig,
    next_track_id: usize,
    active: Vec<ActiveTrack>,
    completed: Vec<CompletedTrack>,
}

impl MultiObjectTracker {
    pub fn new(config: MultiTrackerConfig) -> Self {
        Self {
            config,
            next_track_id: 1,
            active: Vec::new(),
            completed: Vec::new(),
        }
    }

    // Bir karedeki tüm tespitleri mevcut izlerle eşleştirir, yeni izler başlatır, eskiyen izleri kapatır
    pub fn update(&mut self, frame_idx: usize, timestamp_sec: f64, dt_sec: f64, dets: &[MultiDet]) {
        // 1. Aday (track_idx, det_idx, score) çiftlerini üret
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        for (ti, trk) in self.active.iter().enumerate() {
            let pred = trk.predict_bbox(frame_idx);
            let pred_xyxy = cxcywh_to_xyxy(pred);
            let pred_diag = pred[2].hypot(pred[3]).max(10.0);
            let trk_grp = coarse_class_group(trk.dominant_class());

            for (di, det) in dets.iter().enumerate() {
                let det_grp = coarse_class_group(det.class_id);
                if trk_grp != det_grp {
                    continue;
                }
                let obs = bbox_to_cxcywh(det.bbox);
                let obs_xyxy = cxcywh_to_xyxy(obs);
                let iou = compute_iou_xyxy(pred_xyxy, obs_xyxy);
                let center_dist = (obs[0] - pred[0]).hypot(obs[1] - pred[1]);
                let ref_diag = pred_diag.max(obs[2].hypot(obs[3]).max(10.0));
                let norm_dist = center_dist / ref_diag;

                if iou >= self.config.min_iou || norm_dist <= self.config.max_norm_center_dist {
                    let score = iou - 0.18 * norm_dist;
                    pairs.push((ti, di, score));
                }
            }
        }

        // 2. Yüksek skordan düşüğe açgözlü (greedy) bire-bir eşleştirme
        pairs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let mut matched_tracks = vec![false; self.active.len()];
        let mut matched_dets = vec![false; dets.len()];

        for (ti, di, _score) in pairs {
            if matched_tracks[ti] || matched_dets[di] {
                continue;
            }
            matched_tracks[ti] = true;
            matched_dets[di] = true;
            self.active[ti].update(frame_idx, timestamp_sec, dt_sec, &dets[di]);
        }

        // 3. Eşleşmeyen izlerin kayıp sayacını artır ve max_age aşanları sonlandır
        let mut still_active = Vec::with_capacity(self.active.len());
        for (ti, mut trk) in self.active.drain(..).enumerate() {
            if !matched_tracks[ti] {
                trk.missed_frames += 1;
            }
            if trk.missed_frames > self.config.max_age {
                if trk.hits >= self.config.min_hits && trk.displacement_px() >= self.config.min_displacement_px {
                    self.completed.push(trk.into_completed());
                }
            } else {
                still_active.push(trk);
            }
        }
        self.active = still_active;

        // 4. Eşleşmeyen tespitlerden yeni izler başlat
        for (di, det) in dets.iter().enumerate() {
            if !matched_dets[di] {
                let id = self.next_track_id;
                self.next_track_id += 1;
                self.active
                    .push(ActiveTrack::new(id, frame_idx, timestamp_sec, det));
            }
        }
    }

    // Video sonunda hala aktif olan tüm geçerli izleri tamamlanmış listeye aktarır
    pub fn finish(&mut self) -> Vec<CompletedTrack> {
        for trk in self.active.drain(..) {
            if trk.hits >= self.config.min_hits && trk.displacement_px() >= self.config.min_displacement_px {
                self.completed.push(trk.into_completed());
            }
        }
        self.completed.sort_by_key(|t| t.track_id);
        std::mem::take(&mut self.completed)
    }

    // Akış (streaming) sırasında tamamlanan izleri bellek biriktirmeden boşaltmak için
    #[allow(dead_code)]
    pub fn drain_completed(&mut self) -> Vec<CompletedTrack> {
        std::mem::take(&mut self.completed)
    }
}

// Tamamlanmış çoklu nesne izlerini rayon ile paralel olarak 3B Dual-Depth + Kalman + Evrensel NRC'den geçirir
pub fn solve_tracks_3d_parallel(
    tracks: &[CompletedTrack],
    dt: f64,
    camera: &PinholeCamera,
    fallback_width_mm: f64,
    ground_plane: Option<&GroundPlane>,
    options: &TrackerOptions,
) -> Vec<TrackedObjectResult> {
    tracks
        .par_iter()
        .filter_map(|trk| {
            let width_mm = universal_class_width_mm(trk.dominant_class_id, fallback_width_mm);
            let (records, summary) = compute_speed_profile_3d_with_config(
                &trk.frames,
                dt,
                camera,
                width_mm,
                ground_plane,
                options,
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
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpe::CpeSource;

    fn make_det(cls: u32, x: u32, y: u32, w: u32, h: u32) -> MultiDet {
        let u = x as f64 + 0.5 * w as f64;
        let v = (y + h) as f64;
        MultiDet {
            class_id: cls,
            conf: 0.9,
            bbox: [x, y, w, h],
            contact: Some(CpeEstimate {
                u,
                v,
                sigma_u: 3.0,
                sigma_v: 4.0,
                source: CpeSource::Baseline,
            }),
            cpe_quality: 0.9,
            clipped: false,
        }
    }

    #[test]
    fn test_multi_tracker_separates_simultaneous_car_motorcycle_and_ball_and_rejects_static() {
        let mut tracker = MultiObjectTracker::new(MultiTrackerConfig::default());
        let dt = 1.0 / 30.0;

        for f in 0..25usize {
            let ts = f as f64 * dt;
            let mut dets = vec![
                // 1) Şerit 1'de hareket eden otomobil (class 2)
                make_det(2, 200, 100 + (f as u32) * 18, 220, 160),
                // 2) Şerit 3'te hareket eden motosiklet (class 3)
                make_det(3, 1200, 120 + (f as u32) * 22, 85, 110),
                // 3) Zeminde yuvarlanan top (class 32)
                make_det(32, 700 + (f as u32) * 14, 500, 42, 42),
                // 4) Park halinde statik otomobil (elenmeli!)
                make_det(2, 1600, 300, 200, 150),
            ];
            // 10. ve 11. karede motosiklet kısa süreli gizlensin (occluded -> coasting ile kimlik korunmalı)
            if f == 10 || f == 11 {
                dets.remove(1);
            }
            tracker.update(f, ts, dt, &dets);
        }

        let completed = tracker.finish();
        assert_eq!(completed.len(), 3, "Park araç elenip 3 hareketli iz (car, moto, ball) kalmalı");
        let classes: Vec<u32> = completed.iter().map(|t| t.dominant_class_id).collect();
        assert!(classes.contains(&2));
        assert!(classes.contains(&3));
        assert!(classes.contains(&32));

        let moto = completed.iter().find(|t| t.dominant_class_id == 3).unwrap();
        assert_eq!(moto.hits, 23, "2 kare gizlenmeye rağmen motosiklet izi bölünmemeli");
    }

    #[test]
    fn test_universal_class_width_mm_preserves_custom_non_vehicle_sizes() {
        assert!((universal_class_width_mm(32, 40.0) - 40.0).abs() < 1e-6);
        assert!((universal_class_width_mm(32, 215.0) - 215.0).abs() < 1e-6);
        assert!((universal_class_width_mm(3, 2050.0) - 600.0).abs() < 1e-6);
        assert!((universal_class_width_mm(2, 2110.0) - 2110.0).abs() < 1e-6);
        assert!((universal_class_width_mm(0, 2050.0) - 500.0).abs() < 1e-6);
    }

    #[test]
    fn test_parallel_3d_solving_on_multi_tracks() {
        let cam = PinholeCamera::from_hfov(1920, 1080, 40.0).unwrap();
        let gp = GroundPlane::new(6500.0, 28.0).unwrap();
        let mut tracker = MultiObjectTracker::new(MultiTrackerConfig::default());
        let dt = 1.0 / 30.15;

        // Zemin düzleminden 2 farklı şeritte sentetik gerçek 3B projeksiyonla hareketli otomobil + motosiklet
        for f in 0..25usize {
            let ts = f as f64 * dt;
            let z_car = 18_500.0 - 14_000.0 * ts; // 14 m/s = 50.4 km/h (tam kare içinde, y>=10)
            let z_moto = 19_500.0 - 11_000.0 * ts; // 11 m/s = 39.6 km/h

            let mut dets = Vec::new();
            if let Some((u, v)) = gp.ground_to_pixel(&cam, -2500.0, z_car) {
                let w_px = (2050.0 * cam.fx / z_car).round() as u32;
                let h_px = (w_px as f64 * 0.78).round() as u32;
                if v > h_px as f64 + 10.0 && v < 1070.0 {
                    let x = (u - 0.5 * w_px as f64).max(10.0) as u32;
                    let y = (v - h_px as f64).round() as u32;
                    dets.push(make_det(2, x, y, w_px, h_px));
                }
            }
            if let Some((u, v)) = gp.ground_to_pixel(&cam, 2500.0, z_moto) {
                let w_px = (600.0 * cam.fx / z_moto).round() as u32;
                let h_px = (w_px as f64 * 1.4).round() as u32;
                if v > h_px as f64 + 10.0 && v < 1070.0 {
                    let x = (u - 0.5 * w_px as f64).max(10.0) as u32;
                    let y = (v - h_px as f64).round() as u32;
                    dets.push(make_det(3, x, y, w_px, h_px));
                }
            }
            tracker.update(f, ts, dt, &dets);
        }

        let completed = tracker.finish();
        assert_eq!(completed.len(), 2);
        let opts = TrackerOptions {
            use_nrc: false,
            nrc_model_path: None,
            force_nrc: false,
        };
        let solved = solve_tracks_3d_parallel(&completed, dt, &cam, 2050.0, Some(&gp), &opts);
        assert_eq!(solved.len(), 2);
        let car_res = solved.iter().find(|r| r.dominant_class_id == 2).unwrap();
        let moto_res = solved.iter().find(|r| r.dominant_class_id == 3).unwrap();
        let car_kmh = car_res.summary.avg_moving_speed_mm_s * 0.0036;
        let moto_kmh = moto_res.summary.avg_moving_speed_mm_s * 0.0036;
        assert!(
            (car_kmh - 50.4).abs() < 6.0,
            "Sentetik otomobil hızı ~50.4 km/h olmalı, bulunan={:.2}",
            car_kmh
        );
        assert!(
            (moto_kmh - 39.6).abs() < 6.0,
            "Sentetik motosiklet hızı ~39.6 km/h olmalı, bulunan={:.2}",
            moto_kmh
        );
    }

    #[test]
    fn test_motion_vp_recovers_exact_telephoto_hfov_without_ground_truth() {
        // Sentetik 3-şeritli telefoto kamera: HFOV=38.5°, pitch=28.0°, roll=0°
        let cam = PinholeCamera::from_hfov(1920, 1080, 38.5).unwrap();
        let gp = GroundPlane::new(6500.0, 28.0).unwrap();
        let dt = 1.0 / 30.15;

        let mut tracks = Vec::new();
        for (tid, &x_lane) in [-3300.0f64, 0.0, 3300.0].iter().enumerate() {
            let mut frames = Vec::new();
            for f in 0..25usize {
                let ts = f as f64 * dt;
                let z = 28_000.0 - 500.0 * f as f64;
                if let Some((u, v)) = gp.ground_to_pixel(&cam, x_lane, z) {
                    if u > 40.0 && u < 1880.0 && v > 40.0 && v < 1040.0 {
                        let w_px = (2050.0 * cam.fx / z).round() as u32;
                        let h_px = (w_px as f64 * 0.75).round() as u32;
                        frames.push(TrackerFrame {
                            frame_idx: f,
                            timestamp_sec: ts,
                            detected: true,
                            conf: 0.95,
                            bbox: [
                                (u - 0.5 * w_px as f64).max(1.0) as u32,
                                (v - h_px as f64).max(1.0) as u32,
                                w_px,
                                h_px,
                            ],
                            contact: Some(CpeEstimate {
                                u,
                                v,
                                sigma_u: 2.0,
                                sigma_v: 3.0,
                                source: CpeSource::Baseline,
                            }),
                            cpe_quality: 0.95,
                            clipped: false,
                        });
                    }
                }
            }
            tracks.push(CompletedTrack {
                track_id: tid + 1,
                dominant_class_id: 2,
                start_frame: 0,
                end_frame: 24,
                hits: frames.len(),
                displacement_px: 400.0,
                frames,
            });
        }

        let vp = estimate_hfov_from_parallel_tracks_and_pitch(&tracks, 1920, 1080, 28.0, 0.0)
            .expect("3 paralel şeritten VP + HFOV çözülmeli");
        assert!(
            (vp.hfov_deg - 38.5).abs() < 0.5,
            "VP+GeoCalib HFOV ~38.5° olmalı, bulunan={:.2}°",
            vp.hfov_deg
        );
    }
}
