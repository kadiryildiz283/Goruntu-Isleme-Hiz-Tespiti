// Girdi: <video>.session.json dosya yolu
//   Örnek: {"video":"video1.mp4","ball_diameter_mm":{"value":40.0,"source":"assumed"},
//           "camera":{"hfov_deg":{"value":65.0,"source":"assumed"}},
//           "ground":{"camera_height_mm":{"value":98.9,"source":"assumed"},"pitch_deg":{"value":62.8,"source":"assumed"}},
//           "cpe_model":null}
// Çıktı: SceneConfig (top çapı, kamera iç parametresi, isteğe bağlı zemin, isteğe bağlı CPE model yolu,
//        her değerin ölçülmüş mü / varsayılmış mı olduğu bilgisi)

use serde_json::Value;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

// Bir sahne değerinin kaynağı: cetvel/ölçümle mi alındı, yoksa varsayım mı
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueSource {
    Measured,
    Assumed,
}

// Kaynağı etiketlenmiş tek bir sayısal sahne değeri
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneValue {
    pub value: f64,
    pub source: ValueSource,
}

// Kamera iç parametre tanımı: ya HFOV'dan türetilir ya da doğrudan fx/fy/cx/cy verilir
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraSpec {
    Hfov(SceneValue),
    Intrinsics { fx: SceneValue, fy: SceneValue, cx: SceneValue, cy: SceneValue },
}

// Zemin düzlemi ölçümleri (kamera yüksekliği ve aşağı bakış açısı)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroundSpec {
    pub camera_height_mm: SceneValue,
    pub pitch_deg: SceneValue,
}

// Bir video için tüm sahne sözleşmesi
#[derive(Debug, Clone, PartialEq)]
pub struct SceneConfig {
    pub ball_diameter_mm: SceneValue,
    pub camera: CameraSpec,
    pub ground: Option<GroundSpec>,
    pub cpe_model: Option<PathBuf>,
    pub target_classes: Vec<u32>,
    pub reference_speed_kmh: Option<SceneValue>,
}

impl SceneConfig {
    // session.json dosyasını okur ve doğrular (Fail-Closed: eksik/geçersiz alan hata verir)
    //
    // Args: path - session.json yolu
    // Returns: SceneConfig
    // Raises: dosya okunamazsa, JSON bozuksa veya zorunlu alan eksik/geçersizse hata
    pub fn load(path: &Path) -> Result<Self, Box<dyn Error>> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Sahne dosyası okunamadı {:?}: {}", path, e))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Sahne dosyası geçerli JSON değil {:?}: {}", path, e))?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        Self::from_json(&root, base_dir)
    }

    // Ayrıştırılmış JSON kökünden sahneyi kurar; göreli model yolu base_dir'e göre çözülür
    pub fn from_json(root: &Value, base_dir: &Path) -> Result<Self, Box<dyn Error>> {
        let ball_diameter_mm = parse_value(root, "ball_diameter_mm")?;
        require_positive("ball_diameter_mm", ball_diameter_mm.value)?;

        let cam = root.get("camera").ok_or("Sahne: 'camera' alanı zorunludur")?;
        let camera = if cam.get("hfov_deg").is_some() {
            let hfov = parse_value(cam, "hfov_deg")?;
            if !(hfov.value > 0.0 && hfov.value < 180.0) {
                return Err("Sahne: 'camera.hfov_deg' 0 ile 180 arasında olmalıdır".into());
            }
            CameraSpec::Hfov(hfov)
        } else {
            let fx = parse_value(cam, "fx")?;
            let fy = parse_value(cam, "fy")?;
            let cx = parse_value(cam, "cx")?;
            let cy = parse_value(cam, "cy")?;
            require_positive("camera.fx", fx.value)?;
            require_positive("camera.fy", fy.value)?;
            CameraSpec::Intrinsics { fx, fy, cx, cy }
        };

        let ground = match root.get("ground") {
            None | Some(Value::Null) => None,
            Some(g) => {
                let camera_height_mm = parse_value(g, "camera_height_mm")?;
                let pitch_deg = parse_value(g, "pitch_deg")?;
                require_positive("ground.camera_height_mm", camera_height_mm.value)?;
                if !(pitch_deg.value > -90.0 && pitch_deg.value < 90.0) {
                    return Err("Sahne: 'ground.pitch_deg' -90 ile 90 arasında olmalıdır".into());
                }
                Some(GroundSpec { camera_height_mm, pitch_deg })
            }
        };

        let cpe_model = match root.get("cpe_model") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) if !s.trim().is_empty() => {
                let p = PathBuf::from(s);
                Some(if p.is_absolute() { p } else { base_dir.join(p) })
            }
            Some(_) => return Err("Sahne: 'cpe_model' null veya boş olmayan bir dosya yolu olmalıdır".into()),
        };

        let target_classes = parse_target_classes(root)?;

        let reference_speed_kmh = match root.get("reference_speed_kmh") {
            None | Some(Value::Null) => None,
            Some(_) => Some(parse_value(root, "reference_speed_kmh")?),
        };

        Ok(Self {
            ball_diameter_mm,
            camera,
            ground,
            cpe_model,
            target_classes,
            reference_speed_kmh,
        })
    }

    // Sahnede varsayılmış (ölçülmemiş) en az bir değer olup olmadığını döner
    pub fn has_assumptions(&self) -> bool {
        let mut sources = vec![self.ball_diameter_mm.source];
        match self.camera {
            CameraSpec::Hfov(h) => sources.push(h.source),
            CameraSpec::Intrinsics { fx, fy, cx, cy } => {
                sources.extend([fx.source, fy.source, cx.source, cy.source])
            }
        }
        if let Some(g) = self.ground {
            sources.extend([g.camera_height_mm.source, g.pitch_deg.source]);
        }
        if let Some(ref_v) = self.reference_speed_kmh {
            sources.push(ref_v.source);
        }
        sources.iter().any(|s| *s == ValueSource::Assumed)
    }
}

// COCO sınıf adı ile sınıf ID eşleştirmesi
pub fn coco_name_to_id(name: &str) -> Option<u32> {
    match name.to_lowercase().trim() {
        "person" => Some(0),
        "bicycle" => Some(1),
        "car" => Some(2),
        "motorcycle" => Some(3),
        "airplane" => Some(4),
        "bus" => Some(5),
        "train" => Some(6),
        "truck" => Some(7),
        "boat" => Some(8),
        "ball" | "sports ball" | "sports_ball" => Some(32),
        _ => None,
    }
}

// COCO sınıf ID'sinden okunabilir isim döner
pub fn coco_id_to_name(id: u32) -> &'static str {
    match id {
        0 => "person",
        1 => "bicycle",
        2 => "car",
        3 => "motorcycle",
        4 => "airplane",
        5 => "bus",
        6 => "train",
        7 => "truck",
        8 => "boat",
        32 => "ball",
        _ => "object",
    }
}

// JSON içinden hedef tespit sınıflarını okur (kutsal_amac.md Madde 1)
// Yoksa varsayılan olarak [32] (sports ball) döner
fn parse_target_classes(root: &Value) -> Result<Vec<u32>, Box<dyn Error>> {
    let raw = root.get("target_classes").or_else(|| root.get("target_class"));
    match raw {
        None | Some(Value::Null) => Ok(vec![32]), // Varsayılan: ball (COCO 32)
        Some(Value::Array(arr)) => {
            let mut list = Vec::new();
            for item in arr {
                list.push(parse_single_class(item)?);
            }
            if list.is_empty() {
                return Err("Sahne: 'target_classes' listesi boş olamaz".into());
            }
            Ok(list)
        }
        Some(single) => Ok(vec![parse_single_class(single)?]),
    }
}

fn parse_single_class(val: &Value) -> Result<u32, Box<dyn Error>> {
    match val {
        Value::Number(n) => {
            let id = n.as_u64().ok_or("Geçersiz sınıf ID sayısı")? as u32;
            Ok(id)
        }
        Value::String(s) => {
            coco_name_to_id(s).ok_or_else(|| format!("Bilinmeyen COCO sınıf adı: '{}'", s).into())
        }
        _ => Err("Sınıf ID tam sayı veya isim dizesi olmalıdır".into()),
    }
}

// Videonun yanındaki varsayılan sahne dosyası yolunu üretir: video1.mp4 -> video1.session.json
pub fn default_session_path(video_path: &Path) -> PathBuf {
    let stem = video_path.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
    video_path.with_file_name(format!("{}.session.json", stem))
}

// {"value": x, "source": "measured"|"assumed"} biçimli alanı okur
fn parse_value(parent: &Value, key: &str) -> Result<SceneValue, Box<dyn Error>> {
    let obj = parent.get(key).ok_or_else(|| format!("Sahne: '{}' alanı zorunludur", key))?;
    let value = obj
        .get("value")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("Sahne: '{}.value' sonlu bir sayı olmalıdır", key))?;
    let source = match obj.get("source").and_then(Value::as_str) {
        Some("measured") => ValueSource::Measured,
        Some("assumed") => ValueSource::Assumed,
        _ => return Err(format!("Sahne: '{}.source' \"measured\" veya \"assumed\" olmalıdır", key).into()),
    };
    Ok(SceneValue { value, source })
}

// Pozitif olması gereken bir değeri doğrular
fn require_positive(name: &str, v: f64) -> Result<(), Box<dyn Error>> {
    if v > 0.0 && v.is_finite() {
        Ok(())
    } else {
        Err(format!("Sahne: '{}' sıfırdan büyük ve sonlu olmalıdır", name).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Tam ve geçerli bir sahne JSON'unun doğru ayrıştırıldığını doğrular
    #[test]
    fn test_scene_parse_full() {
        let j = json!({
            "ball_diameter_mm": {"value": 85.0, "source": "measured"},
            "camera": {"hfov_deg": {"value": 65.0, "source": "assumed"}},
            "ground": {"camera_height_mm": {"value": 120.0, "source": "measured"},
                       "pitch_deg": {"value": 40.0, "source": "measured"}},
            "cpe_model": "models/cpe_v1.onnx"
        });
        let s = SceneConfig::from_json(&j, Path::new("/data/s1")).unwrap();
        assert_eq!(s.ball_diameter_mm.value, 85.0);
        assert!(s.has_assumptions());
        assert_eq!(s.cpe_model.unwrap(), PathBuf::from("/data/s1/models/cpe_v1.onnx"));
        assert_eq!(s.ground.unwrap().pitch_deg.value, 40.0);
    }

    // Kaynak etiketi eksikse veya değer geçersizse sahnenin reddedildiğini doğrular (Fail-Closed)
    #[test]
    fn test_scene_rejects_invalid() {
        let no_source = json!({"ball_diameter_mm": {"value": 85.0}, "camera": {"hfov_deg": {"value": 65.0, "source": "measured"}}});
        assert!(SceneConfig::from_json(&no_source, Path::new(".")).is_err());
        let neg = json!({"ball_diameter_mm": {"value": -1.0, "source": "measured"}, "camera": {"hfov_deg": {"value": 65.0, "source": "measured"}}});
        assert!(SceneConfig::from_json(&neg, Path::new(".")).is_err());
        let no_cam = json!({"ball_diameter_mm": {"value": 85.0, "source": "measured"}});
        assert!(SceneConfig::from_json(&no_cam, Path::new(".")).is_err());
    }

    // Tüm değerler ölçülmüşse ve zemin yoksa varsayım bayrağının kapalı olduğunu doğrular
    #[test]
    fn test_scene_all_measured_no_ground() {
        let j = json!({
            "ball_diameter_mm": {"value": 85.0, "source": "measured"},
            "camera": {"fx": {"value": 480.0, "source": "measured"}, "fy": {"value": 480.0, "source": "measured"},
                       "cx": {"value": 239.0, "source": "measured"}, "cy": {"value": 425.0, "source": "measured"}},
            "ground": null
        });
        let s = SceneConfig::from_json(&j, Path::new(".")).unwrap();
        assert!(!s.has_assumptions());
        assert!(s.ground.is_none());
        assert!(s.cpe_model.is_none());
        assert_eq!(s.target_classes, vec![32]); // varsayılan ball
        assert!(s.reference_speed_kmh.is_none());
    }

    // Hedef sınıfların ve referans hızın doğru ayrıştırıldığını doğrular
    #[test]
    fn test_scene_target_classes_and_ref_speed() {
        let j = json!({
            "ball_diameter_mm": {"value": 1800.0, "source": "measured"},
            "camera": {"hfov_deg": {"value": 68.0, "source": "measured"}},
            "target_classes": ["car", "bus", "truck"],
            "reference_speed_kmh": {"value": 101.0, "source": "measured"}
        });
        let s = SceneConfig::from_json(&j, Path::new(".")).unwrap();
        assert_eq!(s.target_classes, vec![2, 5, 7]);
        assert_eq!(s.reference_speed_kmh.unwrap().value, 101.0);
        assert!(!s.has_assumptions());
    }
}
