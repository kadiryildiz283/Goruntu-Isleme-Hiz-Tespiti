// Girdi: Kare başına tespitler + CPE temas noktaları, Pinhole kamera modeli, varsayılan kamera yüksekliği (h_cam_mm) ve gerçek nesne genişliği (mm)
// Çıktı: SGPE v1 (14 -> 3) ve SGPE v2 (7 -> 2) ONNX modelleriyle kalibre edilmiş zemin düzlemi (GroundPlane: h_cam_mm, pitch_deg)

use crate::cpe::CpeFeatures;
use crate::geometry::{GroundPlane, PinholeCamera};
use crate::helper::ask_qwen::resolve_path;
use crate::tracker::TrackerFrame;
use std::error::Error;
use std::sync::{Arc, OnceLock};
use tract_onnx::prelude::*;

pub type SgpeOnnxModel = Arc<TypedRunnableModel>;

pub const DEFAULT_SGPE_V1_ONNX: &str = "sgpe_v1.onnx";
pub const DEFAULT_SGPE_V2_ONNX: &str = "sgpe_v2.onnx";

// kutsal_amac.md: SGPE v1 (14 özellik -> 3 çıktı: Aday zemin noktasının kalitesi ve konum belirsizliği)
#[allow(dead_code)]
pub const SGPE_V1_FEATURE_NAMES: [&str; 14] = [
    "u_norm",
    "v_norm",
    "w_norm",
    "h_norm",
    "aspect_ratio",
    "inv_w_norm",
    "du_dt_norm",
    "dv_dt_norm",
    "dw_dt_rel",
    "dh_dt_rel",
    "cpe_quality",
    "ground_prob",
    "occlusion_ratio",
    "yolo_conf",
];

// kutsal_amac.md: SGPE v2 (7 küme özelliği -> 2 çıktı: Ön kalibrasyon üzerinden akıllı nokta seçimi ve hız riski optimizasyonu)
#[allow(dead_code)]
pub const SGPE_V2_FEATURE_NAMES: [&str; 7] = [
    "slope_raw",
    "intercept_raw",
    "r2_fit",
    "v_span",
    "inv_w_span",
    "mean_quality",
    "n_points_norm",
];

static CACHED_SGPE_V1: OnceLock<Option<SgpeOnnxModel>> = OnceLock::new();
static CACHED_SGPE_V2: OnceLock<Option<SgpeOnnxModel>> = OnceLock::new();

// SGPE kalibrasyon çıktısı
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SgpeCalibration {
    pub ground_plane: GroundPlane,
    pub est_pitch_deg: f64,
    pub est_h_scale: f64,
    pub r2_fit: f64,
    pub mean_point_quality: f64,
    pub valid_points: usize,
}

// SGPE v1 (14->3) ONNX modelini önbellekli yükler
pub fn load_sgpe_v1_model() -> Option<&'static SgpeOnnxModel> {
    CACHED_SGPE_V1
        .get_or_init(|| {
            let path = resolve_path(DEFAULT_SGPE_V1_ONNX);
            if !path.exists() {
                return None;
            }
            tract_onnx::onnx()
                .model_for_path(&path)
                .ok()?
                .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 14)))
                .ok()?
                .into_optimized()
                .ok()?
                .into_runnable()
                .ok()
        })
        .as_ref()
}

// SGPE v2 (7->2) ONNX modelini önbellekli yükler
pub fn load_sgpe_v2_model() -> Option<&'static SgpeOnnxModel> {
    CACHED_SGPE_V2
        .get_or_init(|| {
            let path = resolve_path(DEFAULT_SGPE_V2_ONNX);
            if !path.exists() {
                return None;
            }
            tract_onnx::onnx()
                .model_for_path(&path)
                .ok()?
                .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 7)))
                .ok()?
                .into_optimized()
                .ok()?
                .into_runnable()
                .ok()
        })
        .as_ref()
}

// SGPE v1 çıkarımı: [1, 14] -> [point_quality, d_sin_pitch, log_sigma_v]
pub fn infer_sgpe_v1(model: &SgpeOnnxModel, feats_14: &[f64; 14]) -> Result<[f64; 3], Box<dyn Error>> {
    let input_vec: Vec<f32> = feats_14.iter().map(|&x| x as f32).collect();
    let input_tensor: Tensor = tract_ndarray::Array2::from_shape_vec((1, 14), input_vec)?.into();
    let result = model.run(tvec!(input_tensor.into()))?;
    let out_view = result[0].to_plain_array_view::<f32>()?;
    let slice = out_view.as_slice().ok_or("SGPE v1 çıktısı okunamadı")?;
    if slice.len() < 3 {
        return Err("SGPE v1 çıktısı 3 elemanlı olmalıdır".into());
    }
    Ok([
        (slice[0] as f64).clamp(0.02, 1.0),
        (slice[1] as f64).clamp(-0.35, 0.35),
        (slice[2] as f64).clamp(-6.0, 0.0),
    ])
}

// SGPE v2 çıkarımı: [1, 7] -> [est_pitch_deg, est_h_scale]
pub fn infer_sgpe_v2(model: &SgpeOnnxModel, feats_7: &[f64; 7]) -> Result<[f64; 2], Box<dyn Error>> {
    let input_vec: Vec<f32> = feats_7.iter().map(|&x| x as f32).collect();
    let input_tensor: Tensor = tract_ndarray::Array2::from_shape_vec((1, 7), input_vec)?.into();
    let result = model.run(tvec!(input_tensor.into()))?;
    let out_view = result[0].to_plain_array_view::<f32>()?;
    let slice = out_view.as_slice().ok_or("SGPE v2 çıktısı okunamadı")?;
    if slice.len() < 2 {
        return Err("SGPE v2 çıktısı 2 elemanlı olmalıdır".into());
    }
    Ok([
        (slice[0] as f64).clamp(-30.0, 42.0),
        (slice[1] as f64).clamp(0.80, 1.20),
    ])
}

// IRLS Huber-ağırlıklı doğrusal regresyon: y = intercept + slope * x
fn weighted_theil_sen_1d(x: &[f64], y: &[f64], w: &[f64]) -> (f64, f64, f64) {
    let n = x.len();
    if n < 3 {
        return (1.0, 0.0, 0.0);
    }
    let w_sum: f64 = w.iter().sum::<f64>().max(1e-9);
    let mut xm: f64 = x.iter().zip(w.iter()).map(|(xi, wi)| xi * wi).sum::<f64>() / w_sum;
    let mut ym: f64 = y.iter().zip(w.iter()).map(|(yi, wi)| yi * wi).sum::<f64>() / w_sum;

    let mut denom: f64 = x.iter().zip(w.iter()).map(|(xi, wi)| wi * (xi - xm).powi(2)).sum();
    if denom < 1e-9 {
        return (1.0, ym, 0.0);
    }
    let mut slope: f64 = x
        .iter()
        .zip(y.iter())
        .zip(w.iter())
        .map(|((xi, yi), wi)| wi * (xi - xm) * (yi - ym))
        .sum::<f64>()
        / denom;
    let mut intercept = ym - slope * xm;

    // 3 adım IRLS Huber sağlamlaştırma
    let mut w_curr = w.to_vec();
    for _ in 0..3 {
        let mut abs_res: Vec<f64> = x
            .iter()
            .zip(y.iter())
            .map(|(xi, yi)| (yi - (intercept + slope * xi)).abs())
            .collect();
        abs_res.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad = abs_res[abs_res.len() / 2].max(1e-4);
        for i in 0..n {
            let res = (y[i] - (intercept + slope * x[i])).abs();
            let huber = (1.5 * mad / res.max(1.5 * mad)).min(1.0);
            w_curr[i] = w[i] * huber;
        }
        let ws: f64 = w_curr.iter().sum::<f64>().max(1e-9);
        xm = x.iter().zip(w_curr.iter()).map(|(xi, wi)| xi * wi).sum::<f64>() / ws;
        ym = y.iter().zip(w_curr.iter()).map(|(yi, wi)| yi * wi).sum::<f64>() / ws;
        denom = x
            .iter()
            .zip(w_curr.iter())
            .map(|(xi, wi)| wi * (xi - xm).powi(2))
            .sum();
        if denom > 1e-9 {
            slope = x
                .iter()
                .zip(y.iter())
                .zip(w_curr.iter())
                .map(|((xi, yi), wi)| wi * (xi - xm) * (yi - ym))
                .sum::<f64>()
                / denom;
            intercept = ym - slope * xm;
        }
    }

    let ss_res: f64 = x
        .iter()
        .zip(y.iter())
        .zip(w.iter())
        .map(|((xi, yi), wi)| wi * (yi - (intercept + slope * xi)).powi(2))
        .sum();
    let ss_tot: f64 = y
        .iter()
        .zip(w.iter())
        .map(|(yi, wi)| wi * (yi - ym).powi(2))
        .sum::<f64>()
        + 1e-9;
    let r2 = (1.0 - ss_res / ss_tot).clamp(0.0, 1.0);
    (slope, intercept, r2)
}

fn percentile_sorted(sorted: &[f64], pct: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * (pct / 100.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

// Videodaki kırpılmamış tespitlerden SGPE v1 (14->3) ve SGPE v2 (7->2) ONNX modellerini
// çalıştırarak sahneye özel zemin düzlemini (pitch_deg ve h_cam_mm) otomatik kalibre eder.
pub fn calibrate_video_ground_plane(
    tracker_frames: &[TrackerFrame],
    cpe_features_per_frame: &[Option<CpeFeatures>],
    camera: &PinholeCamera,
    real_diameter_mm: f64,
    nominal_h_cam_mm: f64,
) -> Option<SgpeCalibration> {
    let v1_model = load_sgpe_v1_model()?;
    let v2_model = load_sgpe_v2_model()?;

    struct ValidPt {
        ts: f64,
        u: f64,
        v: f64,
        bw: f64,
        bh: f64,
        cpe_q: f64,
        ground_prob: f64,
        occ_ratio: f64,
        yolo_conf: f64,
        z_pinhole: f64,
    }

    let mut pts = Vec::new();
    for (idx, tf) in tracker_frames.iter().enumerate() {
        if !tf.detected || tf.clipped {
            continue;
        }
        let Some(contact) = tf.contact else { continue };
        let bw = tf.bbox[2] as f64;
        let bh = tf.bbox[3] as f64;
        if bw < 18.0 || bh < 14.0 {
            continue;
        }
        let w_eff = if real_diameter_mm >= 500.0 {
            let pad_px = 2.8 * (camera.width as f64 / 1920.0);
            (bw - pad_px).max(bw * 0.82)
        } else {
            bw
        };
        let z_pinhole = camera.fx * real_diameter_mm / w_eff;
        if !(2500.0..=75000.0).contains(&z_pinhole) {
            continue;
        }
        let (ground_prob, occ_ratio) = match cpe_features_per_frame.get(idx).and_then(|x| x.as_ref()) {
            Some(f) => (f.vector[9], f.vector[10]),
            None => (0.85, 0.05),
        };
        pts.push(ValidPt {
            ts: tf.timestamp_sec,
            u: contact.u,
            v: contact.v,
            bw,
            bh,
            cpe_q: tf.cpe_quality,
            ground_prob,
            occ_ratio,
            yolo_conf: tf.conf,
            z_pinhole,
        });
    }

    if pts.len() < 8 {
        return None;
    }

    let img_w = camera.width as f64;
    let img_h = camera.height as f64;
    let mut v_norm_vec = Vec::with_capacity(pts.len());
    let mut x_ratio_vec = Vec::with_capacity(pts.len());
    let mut q_vec = Vec::with_capacity(pts.len());
    let mut dsp_vec = Vec::with_capacity(pts.len());
    let mut sigv_vec = Vec::with_capacity(pts.len());

    for i in 0..pts.len() {
        let prev = &pts[i.saturating_sub(1)];
        let next = &pts[(i + 1).min(pts.len() - 1)];
        let curr = &pts[i];
        let dt = (next.ts - prev.ts).max(1e-3);

        let u_norm = (curr.u - camera.cx) / camera.fx;
        let v_norm = (curr.v - camera.cy) / camera.fy;
        let w_norm = curr.bw / img_w;
        let h_norm = curr.bh / img_h;
        let aspect = curr.bw / curr.bh.max(1.0);
        let inv_w_norm = 1.0 / (w_norm * 20.0).max(0.05);

        let du_dt_norm = ((next.u - prev.u) / dt) / img_w;
        let dv_dt_norm = ((next.v - prev.v) / dt) / img_h;
        let dw_dt_rel = ((next.bw - prev.bw) / dt) / curr.bw.max(1.0);
        let dh_dt_rel = ((next.bh - prev.bh) / dt) / curr.bh.max(1.0);

        let feats_14 = [
            u_norm,
            v_norm,
            w_norm,
            h_norm,
            aspect,
            inv_w_norm,
            du_dt_norm,
            dv_dt_norm,
            dw_dt_rel,
            dh_dt_rel,
            curr.cpe_q,
            curr.ground_prob,
            curr.occ_ratio,
            curr.yolo_conf,
        ];

        let out_3 = infer_sgpe_v1(v1_model, &feats_14).ok()?;
        v_norm_vec.push(v_norm);
        x_ratio_vec.push(nominal_h_cam_mm / curr.z_pinhole);
        q_vec.push(out_3[0]);
        dsp_vec.push(out_3[1]);
        sigv_vec.push(out_3[2].exp());
    }

    let w_vec: Vec<f64> = q_vec
        .iter()
        .zip(sigv_vec.iter())
        .map(|(q, sv)| (q * q) / (sv * sv).max(1e-5))
        .collect();

    let (slope_raw, _intercept_raw, r2_fit) = weighted_theil_sen_1d(&x_ratio_vec, &v_norm_vec, &w_vec);

    // Tam trigonometrik ufuk açısı hesabı: θ_i = atan(h_cam / Z_pinhole,i) - atan((v_c,i - cy) / fy)
    // Uzak-orta-yakın tüm mesafelerde doğrusal yaklaşım hatası olmadan tam kamera eğimini verir.
    let mut trig_thetas: Vec<f64> = x_ratio_vec
        .iter()
        .zip(v_norm_vec.iter())
        .filter(|&(&xr, _)| xr >= nominal_h_cam_mm / 50000.0)
        .map(|(&xr, &vn)| xr.atan() - vn.atan())
        .collect();
    if trig_thetas.len() < 5 {
        trig_thetas = x_ratio_vec
            .iter()
            .zip(v_norm_vec.iter())
            .map(|(&xr, &vn)| xr.atan() - vn.atan())
            .collect();
    }
    trig_thetas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let med_theta_rad = trig_thetas[trig_thetas.len() / 2];

    let mut v_sorted = v_norm_vec.clone();
    v_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut x_sorted = x_ratio_vec.clone();
    x_sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let v_span = percentile_sorted(&v_sorted, 90.0) - percentile_sorted(&v_sorted, 10.0);
    let inv_w_span = percentile_sorted(&x_sorted, 90.0) - percentile_sorted(&x_sorted, 10.0);
    let eff_intercept = -med_theta_rad.tan();

    let mean_q = q_vec.iter().sum::<f64>() / q_vec.len() as f64;
    let n_pts_norm = (pts.len() as f64 / 100.0).min(2.0);

    let feats_7 = [
        slope_raw.clamp(0.2, 2.5),
        eff_intercept.clamp(-0.75, 0.55),
        r2_fit,
        v_span,
        inv_w_span,
        mean_q,
        n_pts_norm,
    ];

    let out_2 = infer_sgpe_v2(v2_model, &feats_7).ok()?;
    let trig_pitch_deg = med_theta_rad.to_degrees().clamp(-30.0, 42.0);
    // SGPE v2 artık düzeltmesini trigonometrik medyan etrafında ±0.15° ile sınırla
    let est_pitch_deg = out_2[0].clamp(trig_pitch_deg - 0.15, trig_pitch_deg + 0.15);
    let est_h_scale = out_2[1];
    let calibrated_h_cam = nominal_h_cam_mm.max(300.0);
    let gp = GroundPlane::new(calibrated_h_cam, est_pitch_deg).ok()?;

    Some(SgpeCalibration {
        ground_plane: gp,
        est_pitch_deg,
        est_h_scale,
        r2_fit,
        mean_point_quality: mean_q,
        valid_points: pts.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sgpe_v1_and_v2_onnx_models_load_and_infer() {
        let m1 = load_sgpe_v1_model().expect("sgpe_v1.onnx yüklenemedi");
        let m2 = load_sgpe_v2_model().expect("sgpe_v2.onnx yüklenemedi");

        let sample_v1: [f64; 14] = [
            -0.02, 0.06, 0.08, 0.12, 1.25, 0.62, 0.01, 0.04, 0.15, 0.14, 0.92, 0.90, 0.02, 0.88,
        ];
        let out_v1 = infer_sgpe_v1(m1, &sample_v1).expect("SGPE v1 çıkarımı başarısız");
        assert!(out_v1[0] >= 0.02 && out_v1[0] <= 1.0, "point_quality aralık dışı: {}", out_v1[0]);
        assert!(out_v1[1].abs() <= 0.35, "d_sin_pitch aralık dışı: {}", out_v1[1]);
        assert!(out_v1[2] >= -6.0 && out_v1[2] <= 0.0, "log_sigma_v aralık dışı: {}", out_v1[2]);

        let sample_v2: [f64; 7] = [0.98, -0.025, 0.88, 0.14, 0.12, 0.85, 0.45];
        let out_v2 = infer_sgpe_v2(m2, &sample_v2).expect("SGPE v2 çıkarımı başarısız");
        assert!(out_v2[0] >= -30.0 && out_v2[0] <= 42.0, "est_pitch_deg aralık dışı: {}", out_v2[0]);
        assert!(out_v2[1] >= 0.80 && out_v2[1] <= 1.20, "est_h_scale aralık dışı: {}", out_v2[1]);
    }
}
