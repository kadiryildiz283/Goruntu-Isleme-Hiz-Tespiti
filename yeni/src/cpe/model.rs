// Girdi: CpeFeatures (12 öznitelik), YOLO kutusu [x, y, w, h];
//        isteğe bağlı eğitilmiş model: cpe_vN.onnx + cpe_vN.meta.json
//   Örnek meta: {"schema":"cpe_meta","model_version":"cpe_v1","feature_version":1,
//                "feature_names":[...12 ad...],"outputs":["du_over_h","dv_over_h",
//                "log_sigma_u_over_h","log_sigma_v_over_h"],"normalization_baked":true}
// Çıktı: CpeEstimate — zemin temas noktası (u, v piksel), belirsizlik (σu, σv piksel) ve kaynak
//        (Learned: eğitilmiş model / Baseline: kutunun alt-orta noktası, kalibre edilmemiş)

use super::features::{CpeFeatures, FEATURE_NAMES, FEATURE_VERSION};
use crate::helper::ask_qwen::resolve_path;
use serde_json::Value;
use std::collections::HashMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use tract_onnx::prelude::*;

// Varsayılan Z²-duyarlı eğitilmiş CPE ONNX model dosya adı (Brno 3B lazer-kapı + VS13/ForeSpeed)
#[allow(dead_code)]
pub const DEFAULT_CPE_ONNX: &str = "cpe_v2.onnx";

// Modelin çıktı sözleşmesi (sıra sabit): kutu yüksekliğine bölünmüş düzeltme ve log-belirsizlik
pub const OUTPUT_NAMES: [&str; 4] = ["du_over_h", "dv_over_h", "log_sigma_u_over_h", "log_sigma_v_over_h"];

// Taban çizgisi belirsizliği (kutu yüksekliği oranı). Ölçüm: video1'de geometrik temas noktası
// kutunun altından kutu yüksekliğinin %2–34'ü kadar yukarıda kalıyor; σv bu yüzden geniş tutulur.
pub const BASELINE_SIGMA_U_OVER_H: f64 = 0.05;
pub const BASELINE_SIGMA_V_OVER_H: f64 = 0.30;

// Temas noktası kestiriminin kaynağı
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpeSource {
    // Eğitilmiş ONNX modeli (meta doğrulanmış)
    Learned,
    // Kutunun alt-orta noktası; öğrenilmiş düzeltme yok, belirsizlik kalibre edilmemiş
    Baseline,
}

// Tek kare için temas noktası kestirimi
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpeEstimate {
    pub u: f64,
    pub v: f64,
    pub sigma_u: f64,
    pub sigma_v: f64,
    pub source: CpeSource,
}

// Doğrulanmış model meta verisi
#[derive(Debug, Clone, PartialEq)]
pub struct CpeMeta {
    pub model_version: String,
    pub feature_version: u32,
}

// Çalışma anında kullanılan CPE kestiricisi
pub enum CpeEstimator {
    Baseline,
    Learned { model: std::sync::Arc<TypedRunnableModel>, meta: CpeMeta },
}

// Kutunun taban çizgisi referans noktası (alt-orta) ve kare içine kırpılmış yüksekliği
fn baseline_reference(bbox: [u32; 4]) -> (f64, f64, f64) {
    let [x, y, w, h] = bbox;
    (x as f64 + w as f64 / 2.0, (y + h) as f64, h as f64)
}

// Model dosyasının yanındaki meta dosyası yolunu üretir: cpe_v1.onnx -> cpe_v1.meta.json
pub fn meta_path_for(model_path: &Path) -> PathBuf {
    let stem = model_path.file_stem().and_then(|s| s.to_str()).unwrap_or("cpe");
    model_path.with_file_name(format!("{}.meta.json", stem))
}

// Meta JSON'unu Rust'ın öznitelik/çıktı sözleşmesine karşı doğrular (Fail-Closed)
//
// Args: root - ayrıştırılmış meta.json
// Returns: CpeMeta
// Raises: şema, öznitelik sürümü, öznitelik sırası, çıktı sırası veya normalizasyon uyuşmazsa hata
pub fn validate_meta(root: &Value) -> Result<CpeMeta, Box<dyn Error>> {
    if root.get("schema").and_then(Value::as_str) != Some("cpe_meta") {
        return Err("CPE meta: 'schema' alanı \"cpe_meta\" olmalıdır".into());
    }
    let model_version = root
        .get("model_version")
        .and_then(Value::as_str)
        .ok_or("CPE meta: 'model_version' eksik")?
        .to_string();
    let fv = root.get("feature_version").and_then(Value::as_u64).ok_or("CPE meta: 'feature_version' eksik")?;
    if fv != FEATURE_VERSION as u64 {
        return Err(format!(
            "CPE meta: öznitelik sürümü uyuşmuyor (model={}, kod={}). Model yeniden eğitilmelidir",
            fv, FEATURE_VERSION
        )
        .into());
    }
    let names: Vec<&str> = root
        .get("feature_names")
        .and_then(Value::as_array)
        .ok_or("CPE meta: 'feature_names' eksik")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    if names != FEATURE_NAMES {
        return Err(format!("CPE meta: öznitelik sırası uyuşmuyor: {:?}", names).into());
    }
    let outputs: Vec<&str> = root
        .get("outputs")
        .and_then(Value::as_array)
        .ok_or("CPE meta: 'outputs' eksik")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    if outputs != OUTPUT_NAMES {
        return Err(format!("CPE meta: çıktı sırası uyuşmuyor: {:?}", outputs).into());
    }
    if root.get("normalization_baked").and_then(Value::as_bool) != Some(true) {
        return Err("CPE meta: normalizasyon ve σ ölçeği ONNX grafiğine gömülü olmalıdır (normalization_baked=true)".into());
    }
    Ok(CpeMeta { model_version, feature_version: fv as u32 })
}

impl CpeEstimator {
    // Model yolu verilmişse ONNX + meta yükler ve doğrular; verilmemişse taban çizgisi döner
    //
    // Raises: model yolu verildiği halde dosya yoksa veya meta/ONNX geçersizse hata (sessiz geri dönüş yok)
    pub fn load(model_path: Option<&Path>) -> Result<Self, Box<dyn Error>> {
        let Some(path) = model_path else {
            return Ok(CpeEstimator::Baseline);
        };
        static CACHED_CPES: OnceLock<Mutex<HashMap<PathBuf, (Arc<TypedRunnableModel>, CpeMeta)>>> =
            OnceLock::new();
        let cache = CACHED_CPES.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some((cached_model, cached_meta)) = guard.get(path) {
                return Ok(CpeEstimator::Learned {
                    model: cached_model.clone(),
                    meta: cached_meta.clone(),
                });
            }
        }
        let meta_path = meta_path_for(path);
        let meta_text = fs::read_to_string(&meta_path)
            .map_err(|e| format!("CPE meta okunamadı {:?}: {}", meta_path, e))?;
        let meta = validate_meta(&serde_json::from_str(&meta_text)?)?;
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .map_err(|e| format!("CPE ONNX okunamadı {:?}: {}", path, e))?
            .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, FEATURE_NAMES.len())))?
            .into_optimized()?
            .into_runnable()?;
        if let Ok(mut guard) = cache.lock() {
            guard.insert(path.to_path_buf(), (model.clone(), meta.clone()));
        }
        Ok(CpeEstimator::Learned { model, meta })
    }

    // Varsayılan eğitilmiş CPE modelini (models/active/cpe/cpe_v2.onnx) çözer; dosya mevcutsa Some(PathBuf) döner
    #[allow(dead_code)]
    pub fn default_model_path() -> Option<PathBuf> {
        let resolved = resolve_path(DEFAULT_CPE_ONNX);
        let p = PathBuf::from(resolved);
        if p.exists() && meta_path_for(&p).exists() {
            Some(p)
        } else {
            None
        }
    }

    // Kestiricinin kısa etiketi (HUD/CSV için)
    pub fn label(&self) -> String {
        match self {
            CpeEstimator::Baseline => "BASELINE (UNCALIBRATED)".to_string(),
            CpeEstimator::Learned { meta, .. } => format!("LEARNED {}", meta.model_version.to_uppercase()),
        }
    }

    // Tek kare için temas noktası ve belirsizlik kestirir
    pub fn estimate(&self, features: &CpeFeatures, bbox: [u32; 4]) -> Result<CpeEstimate, Box<dyn Error>> {
        let (ref_u, ref_v, h) = baseline_reference(bbox);
        if h <= 0.0 {
            return Err("CPE: kutu yüksekliği sıfır".into());
        }
        match self {
            CpeEstimator::Baseline => Ok(CpeEstimate {
                u: ref_u,
                v: ref_v,
                sigma_u: BASELINE_SIGMA_U_OVER_H * h,
                sigma_v: BASELINE_SIGMA_V_OVER_H * h,
                source: CpeSource::Baseline,
            }),
            CpeEstimator::Learned { model, .. } => {
                let input: Vec<f32> = features.vector.iter().map(|&v| v as f32).collect();
                let tensor = Tensor::from(tract_ndarray::Array2::from_shape_vec((1, input.len()), input)?);
                let out = model.run(tvec!(tensor.into()))?;
                let view = out[0].to_plain_array_view::<f32>()?;
                let vals: Vec<f64> = view.iter().map(|&v| v as f64).collect();
                if vals.len() != OUTPUT_NAMES.len() || vals.iter().any(|v| !v.is_finite()) {
                    return Err(format!("CPE: model çıktısı geçersiz: {:?}", vals).into());
                }
                Ok(CpeEstimate {
                    u: ref_u + vals[0] * h,
                    v: ref_v + vals[1] * h,
                    sigma_u: vals[2].clamp(-8.0, 3.0).exp() * h,
                    sigma_v: vals[3].clamp(-8.0, 3.0).exp() * h,
                    source: CpeSource::Learned,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Geçerli bir meta örneği üretir
    fn valid_meta() -> Value {
        json!({
            "schema": "cpe_meta",
            "model_version": "cpe_v1",
            "feature_version": FEATURE_VERSION,
            "feature_names": FEATURE_NAMES,
            "outputs": OUTPUT_NAMES,
            "normalization_baked": true
        })
    }

    // Geçerli meta kabul edilir; sürüm/sıra/normalizasyon uyuşmazlığı reddedilir
    #[test]
    fn test_meta_validation() {
        assert_eq!(validate_meta(&valid_meta()).unwrap().model_version, "cpe_v1");

        let mut bad_version = valid_meta();
        bad_version["feature_version"] = json!(FEATURE_VERSION + 1);
        assert!(validate_meta(&bad_version).is_err());

        let mut bad_order = valid_meta();
        let mut names: Vec<&str> = FEATURE_NAMES.to_vec();
        names.swap(0, 1);
        bad_order["feature_names"] = json!(names);
        assert!(validate_meta(&bad_order).is_err());

        let mut not_baked = valid_meta();
        not_baked["normalization_baked"] = json!(false);
        assert!(validate_meta(&not_baked).is_err());
    }

    // Taban çizgisi kestiricisi kutunun alt-ortasını ve geniş σ'yı döner
    #[test]
    fn test_baseline_estimate() {
        let est = CpeEstimator::Baseline;
        let f = CpeFeatures {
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
        let e = est.estimate(&f, [100, 200, 80, 100]).unwrap();
        assert_eq!((e.u, e.v), (140.0, 300.0));
        assert!((e.sigma_v - 30.0).abs() < 1e-9);
        assert_eq!(e.source, CpeSource::Baseline);
    }

    // Model yolu verilip dosya yoksa sessizce taban çizgisine düşmeden hata verilir
    #[test]
    fn test_missing_model_fails_closed() {
        assert!(CpeEstimator::load(Some(Path::new("/nonexistent/cpe_v1.onnx"))).is_err());
        assert!(matches!(CpeEstimator::load(None).unwrap(), CpeEstimator::Baseline));
    }

    // RTX 5090 üzerinde eğitilen Z²-duyarlı aktif cpe_v2.onnx + cpe_v2.meta.json modelinin
    // yüklenmesini ve 12 kutsal öznitelik üzerinden temas noktası kestirimini doğrular
    #[test]
    fn test_learned_cpe_onnx_inference() {
        let path = CpeEstimator::default_model_path().expect("cpe_v2.onnx bulunamadı");
        let est = CpeEstimator::load(Some(&path)).expect("cpe_v2.onnx yüklenemedi");
        assert_eq!(est.label(), "LEARNED CPE_V2");

        // Mazda3_96 kare 103 (Z ≈ 40m) gerçek 12 CPE özniteliği
        let f = CpeFeatures {
            vector: [
                0.282292, 0.473611, 0.040625, 0.054630,
                0.280997, 0.474609, 0.041500, 0.032266,
                0.693119, 1.000000, 0.177184, 0.873287,
            ],
            mask_cx_px: 539.5,
            mask_cy_px: 512.6,
            major_px: 79.7,
            minor_px: 61.9,
            angle_rad: -0.072,
            mask_area: 3190.0,
            mask_ok: true,
            clipped: false,
        };
        let e = est.estimate(&f, [503, 482, 78, 59]).expect("CPE çıkarımı başarısız");
        assert_eq!(e.source, CpeSource::Learned);
        assert!(e.u.is_finite() && e.v.is_finite());
        assert!(e.sigma_u > 0.0 && e.sigma_v > 0.0 && e.sigma_v < 25.0);
    }
}
