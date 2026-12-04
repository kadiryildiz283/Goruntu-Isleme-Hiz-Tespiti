// Girdi: 14 NRC özniteliği ([f64; 14]) ve ONNX model dosya yolu (örn. "nrc_deep_physics.onnx")
//   Örnek: infer_nrc(&model, &[x_m, z_m, v_raw, du_dt, dv_dt, sigma_m, bw, bh, by, conf, innov, h_deg, age, dt])
// Çıktı: Result<(f64, f64), Box<dyn Error>> -> (delta_v_m_s, confidence_weight)

use crate::helper::ask_qwen::resolve_path;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tract_onnx::prelude::*;

pub type NrcOnnxModel = Arc<TypedRunnableModel>;

// Varsayılan aktif şampiyon NRC ONNX model dosya adı (models/active/nrc/, 5-Domain v6)
pub const DEFAULT_NRC_ONNX: &str = "nrc_universal_v6.onnx";

// NRC ONNX modelini diskten bir kez yükleyip yol bazlı önbellekte tutar (ablasyonlarda çoklu model destekli).
// Girdi şekli: [1, 14] f32, Çıktı şekli: [1, 2] f32 -> [delta_v_m_s, confidence_weight]
pub fn load_nrc_model(model_path: &Path) -> Result<NrcOnnxModel, Box<dyn std::error::Error>> {
    static CACHED_NRCS: OnceLock<Mutex<HashMap<PathBuf, NrcOnnxModel>>> = OnceLock::new();
    let cache = CACHED_NRCS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(cached) = guard.get(model_path) {
            return Ok(cached.clone());
        }
    }
    let model = tract_onnx::onnx()
        .model_for_path(model_path)?
        .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 14)))?
        .into_optimized()?
        .into_runnable()?;
    if let Ok(mut guard) = cache.lock() {
        guard.insert(model_path.to_path_buf(), model.clone());
    }
    Ok(model)
}

// Varsayılan şampiyon NRC modelini ("nrc_deep_physics.onnx") çözer ve yükler
pub fn load_default_nrc_model() -> Option<NrcOnnxModel> {
    let path_str = resolve_path(DEFAULT_NRC_ONNX);
    let path = Path::new(&path_str);
    if !path.exists() {
        return None;
    }
    load_nrc_model(path).ok()
}

// 14 NRC özniteliği üzerinden ONNX çıkarımı yaparak (delta_v_m_s, confidence_weight) döner
pub fn infer_nrc(model: &NrcOnnxModel, features: &[f64; 14]) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    if !features.iter().all(|v| v.is_finite()) {
        return Ok((0.0, 0.0));
    }
    let input_vec: Vec<f32> = features.iter().map(|&v| v as f32).collect();
    let input_tensor: Tensor = tract_ndarray::Array2::from_shape_vec((1, 14), input_vec)?.into();
    let result = model.run(tvec!(input_tensor.into()))?;
    let out_view = result[0].to_plain_array_view::<f32>()?;
    let slice = out_view.as_slice().ok_or("NRC ONNX çıktı dilimi okunamadı")?;
    if slice.len() < 2 {
        return Err("NRC ONNX çıktısı en az 2 eleman [delta_v, weight] içermelidir".into());
    }
    let delta_v_m_s = (slice[0] as f64).clamp(-20.0, 20.0);
    let weight = (slice[1] as f64).clamp(0.01, 50.0);
    Ok((delta_v_m_s, weight))
}

// Ağırlıklı medyan hesabı: bir videodaki karelerin NRC hızlarını (mm/s veya km/h)
// modelin ürettiği güven ağırlıklarıyla birleştirir
pub fn weighted_median_speed(speeds_and_weights: &[(f64, f64)]) -> f64 {
    if speeds_and_weights.is_empty() {
        return 0.0;
    }
    let mut items: Vec<(f64, f64)> = speeds_and_weights
        .iter()
        .copied()
        .filter(|(s, w)| s.is_finite() && w.is_finite() && *w > 0.0)
        .collect();
    if items.is_empty() {
        return 0.0;
    }
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total_w: f64 = items.iter().map(|(_, w)| *w).sum();
    let cutoff = total_w * 0.5;
    let mut acc = 0.0;
    for (s, w) in &items {
        acc += *w;
        if acc >= cutoff {
            return *s;
        }
    }
    items.last().map(|(s, _)| *s).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nrc_onnx_models_load_and_infer() {
        // CitroenC4Picasso_101 (GT = 101 km/h = 28.0556 m/s) erken yakınsama karesi (track_age = 7, Z = 73.84 m, v_raw = 22.22 m/s)
        let ramp_features: [f64; 14] = [
            -23.731020,
            73.835925,
            22.221723,
            29.940120,
            -29.940120,
            1.582770,
            0.022396,
            0.036111,
            0.662682,
            0.662554,
            2.448466,
            4.206492,
            7.0,
            0.033400,
        ];

        // Arşivlenmiş v1/v2 modelleri için geriye dönük tutarlılık testi
        for model_name in [
            "nrc_v2_deep_physics.onnx",
            "nrc_v1_micro_resmlp.onnx",
            "nrc_v1_dual_head.onnx",
        ] {
            let p_str = resolve_path(model_name);
            let path = Path::new(&p_str);
            assert!(path.exists(), "NRC ONNX dosyası bulunamadı: {:?}", path);
            let model = load_nrc_model(path).expect("NRC ONNX yüklenemedi");
            let (dv, w) = infer_nrc(&model, &ramp_features).expect("NRC çıkarımı başarısız");
            assert!(dv.is_finite() && w > 0.0);
            assert!(
                dv > 0.5 && dv < 10.0,
                "{} beklenen pozitif düzeltme aralığında değil: dv={}",
                model_name,
                dv
            );
        }

        // Aktif evrensel NRC modelinin gerçekçi yol gözleminde sonlu ve kararlı çıktı ürettiğini doğrula
        let active_model = load_default_nrc_model().expect("Varsayılan aktif NRC ONNX yüklenemedi");
        let (dv_act, w_act) = infer_nrc(&active_model, &ramp_features).expect("Aktif NRC çıkarımı başarısız");
        assert!(dv_act.is_finite() && dv_act.abs() < 20.0 && w_act > 0.0);
    }

    // Evrensel ölçekten bağımsız NRC v2 modelinin sıfır hızda tam 0, düşük hızda patlamasız
    // ve görülmemiş ara ölçeklerde (video1.mp4 140 mm/s) kimlik koruyucu çalıştığını doğrular
    #[test]
    fn test_universal_nrc_scale_invariance() {
        let model = load_default_nrc_model().expect("Varsayılan NRC v2 ONNX yüklenemedi");

        // 1. Tam sıfır hız (v_raw = 0.0): çarpımsal formül gereği delta_v = 0.0 olmalıdır
        let zero_feats: [f64; 14] = [0.0, 0.658, 0.0, 0.0, 0.0, 0.0003, 0.073, 0.242, 0.56, 0.96, 0.0, 0.0, 20.0, 0.0333];
        let (dv0, w0) = infer_nrc(&model, &zero_feats).unwrap();
        assert!(dv0.abs() < 1e-6 && w0 > 0.0, "v_raw=0 iken delta_v=0 olmalı: dv={}", dv0);

        // 2. Düşük hız laboratuvar düzeneği (40 mm/s = 0.040 m/s): eski +0.45 m/s patlaması kesinlikle olmamalı
        let rig_feats: [f64; 14] = [0.05, 0.658, 0.0399, 94.5, 0.0, 0.0003, 0.073, 0.242, 0.56, 0.96, 0.0005, 0.3, 20.0, 0.0333];
        let (dv_rig, _) = infer_nrc(&model, &rig_feats).unwrap();
        assert!(dv_rig.abs() < 0.005, "40 mm/s düzenekte NRC sapması <5 mm/s olmalı: dv={} m/s", dv_rig);

        // 3. Görülmemiş masaüstü ölçeği (video1.mp4, Z=0.187m, v=140 mm/s): kimlik önceliği korunmalı (<%5)
        let ball_feats: [f64; 14] = [-0.015, 0.187, 0.140, 120.0, 10.0, 0.002, 0.167, 0.105, 0.62, 0.92, 0.001, 1.0, 18.0, 0.0333];
        let (dv_ball, _) = infer_nrc(&model, &ball_feats).unwrap();
        assert!(dv_ball.abs() < 0.007, "video1.mp4 sıfır-atış sapması <%5 olmalı: dv={} m/s", dv_ball);
    }
}
