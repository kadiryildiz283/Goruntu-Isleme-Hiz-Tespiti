// Girdi: prompt (&str), image (&str veya base64), config.json
// Çıktı: Result<Value, Box<dyn std::error::Error>> (Qwen analiz JSON yanıtı) ve
//        Result<VlmSceneInference, Box<dyn std::error::Error>> (Otomatik sahne ve metrik ölçek çıkarımı)

use base64::{engine::general_purpose::STANDARD, Engine};
use image::RgbImage;
use serde_json::{json, Value};
use std::io::Cursor;
use std::{fs, path::{Path, PathBuf}};

use crate::cpe::CpeEstimator;
use crate::scene::{coco_name_to_id, CameraSpec, GroundSpec, SceneConfig, SceneValue, ValueSource};

// VLM tarafından tespit edilen referans nesneler ve yaklaşık boyutları
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VlmReferenceObject {
    pub name: String,
    #[serde(default)]
    pub estimated_dimension_mm: f64,
}

// VLM (Qwen Vision) otomatik sahne, zemin ve metrik ölçek çıkarımı çıktısı
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VlmSceneInference {
    pub target_description: String,
    pub target_classes: Vec<String>,
    #[serde(default)]
    pub coco_class_id: Option<u32>,
    pub estimated_target_width_mm: f64,
    pub target_width_confidence: f64,
    pub scene_type: String,
    pub ground_surface: String,
    pub camera_perspective: String,
    pub estimated_camera_height_mm: f64,
    pub estimated_pitch_deg: f64,
    pub estimated_hfov_deg: f64,
    #[serde(default)]
    pub reference_objects: Vec<VlmReferenceObject>,
}

impl VlmSceneInference {
    // VLM çıkarımını Pinhole 3B hız motorunun SceneConfig sözleşmesine dönüştürür
    pub fn to_scene_config(&self) -> SceneConfig {
        let is_vehicle = self.estimated_target_width_mm >= 500.0
            || self.target_classes.iter().any(|c| {
                let l = c.to_lowercase();
                l.contains("car") || l.contains("truck") || l.contains("bus") || l.contains("vehicle") || l.contains("automobile")
            });

        // Hedef COCO sınıflarını eşle
        let mut target_classes = Vec::new();
        for name in &self.target_classes {
            if let Some(id) = coco_name_to_id(name) {
                if !target_classes.contains(&id) {
                    target_classes.push(id);
                }
            }
        }
        if target_classes.is_empty() {
            if let Some(id) = self.coco_class_id {
                target_classes.push(id);
            } else if is_vehicle {
                target_classes = vec![2, 5, 7]; // car, bus, truck
            } else {
                target_classes = vec![32]; // ball
            }
        }

        // Araçlar için YOLO kutusu aynaları da içerdiğinden binek araç gövde genişliğini ayna payıyla düzelt
        let effective_width_mm = if is_vehicle && (1600.0..=1900.0).contains(&self.estimated_target_width_mm) {
            2050.0
        } else {
            self.estimated_target_width_mm.max(10.0)
        };

        let h_cam = self.estimated_camera_height_mm.max(50.0);
        let pitch = self.estimated_pitch_deg.clamp(-15.0, 85.0);
        let hfov = self.estimated_hfov_deg.clamp(35.0, 130.0);

        SceneConfig {
            ball_diameter_mm: SceneValue {
                value: effective_width_mm,
                source: ValueSource::Assumed,
            },
            camera: CameraSpec::Hfov(SceneValue {
                value: hfov,
                source: ValueSource::Assumed,
            }),
            ground: Some(GroundSpec {
                camera_height_mm: SceneValue {
                    value: h_cam,
                    source: ValueSource::Assumed,
                },
                pitch_deg: SceneValue {
                    value: pitch,
                    source: ValueSource::Assumed,
                },
            }),
            cpe_model: if is_vehicle { CpeEstimator::default_model_path() } else { None },
            target_classes,
            reference_speed_kmh: None,
        }
    }
}

// Verilen göreceli dosya yolunu çalışma ve paket dizinlerine göre çözümler
pub fn resolve_path(rel: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = vec![
        PathBuf::from(rel),
        manifest.join(rel),
        manifest.join("src").join(rel),
        manifest.join("src/yolo").join(rel),
        manifest.join("src/helper").join(rel),
    ];
    if rel.contains("imagres") {
        let alt = rel.replace("imagres", "images");
        paths.extend([PathBuf::from(&alt), manifest.join(&alt), manifest.join("src").join(&alt)]);
    } else if rel.contains("images") {
        let alt = rel.replace("images", "imagres");
        paths.extend([PathBuf::from(&alt), manifest.join(&alt), manifest.join("src").join(&alt)]);
    }
    paths.into_iter().find(|p| p.exists()).unwrap_or_else(|| manifest.join(rel))
}

// Markdown bloklarını (```json ... ```) temizler
fn clean_json_str(s: &str) -> &str {
    let mut trimmed = s.trim();
    if let Some(pos) = trimmed.find("```json") {
        trimmed = &trimmed[pos + 7..];
    } else if let Some(pos) = trimmed.find("```") {
        trimmed = &trimmed[pos + 3..];
    }
    if let Some(pos) = trimmed.rfind("```") {
        trimmed = &trimmed[..pos];
    }
    trimmed.trim()
}

// Bellekteki RgbImage görselini JPEG formatında base64 dizesine dönüştürür
#[allow(dead_code)]
pub fn rgb_image_to_base64_jpeg(img: &RgbImage) -> Result<String, Box<dyn std::error::Error>> {
    let mut buffer = Cursor::new(Vec::new());
    img.write_to(&mut buffer, image::ImageFormat::Jpeg)?;
    Ok(STANDARD.encode(buffer.into_inner()))
}

// Qwen modeline prompt ve görseli ileterek modelin yanıtını JSON olarak döner
pub fn ask_qwen(prompt: &str, image: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let cfg_file = resolve_path("config.json");
    let cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_file).map_err(|e| format!("config.json okunamadı ({:?}): {}", cfg_file, e))?)?;
    let ip = cfg["qwen"].as_str().unwrap_or("172.16.10.142");
    let model = cfg["model"].as_str().unwrap_or("qwen3.8:27b");
    let host = if ip.contains(':') { ip.to_string() } else { format!("{}:11434", ip) };
    let url = if host.starts_with("http") { format!("{}/api/generate", host) } else { format!("http://{}/api/generate", host) };

    let mut payload = json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "format": "json"
    });

    if !image.is_empty() {
        let b64 = if image.starts_with('/') || image.ends_with(".png") || image.ends_with(".jpg") || image.ends_with(".jpeg") {
            let img_path = resolve_path(image);
            fs::read(&img_path).map(|b| STANDARD.encode(b)).unwrap_or_else(|_| image.to_string())
        } else {
            image.to_string()
        };
        payload["images"] = json!([b64]);
    }

    let res: Value = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(90))
        .build()?
        .post(url).json(&payload).send()?.error_for_status()?.json()?;
    if let Some(error) = res.get("error") {
        return Err(format!("Qwen hatası: {error}").into());
    }
    let response = res.get("response").and_then(Value::as_str)
        .ok_or("Qwen yanıtında response metni eksik")?;
    let content = response.rsplit_once("</think>").map_or(response, |(_, tail)| tail).trim();
    let cleaned = clean_json_str(content);
    Ok(serde_json::from_str(cleaned)
        .map_err(|e| format!("Qwen geçerli JSON döndürmedi: {e}\nİçerik: {cleaned}"))?)
}

// kutsal_amac.md Madde 2 & 3: VLM ile otomatik hedef tespiti, sahne sınırları ve metrik boyut çıkarımı
pub fn infer_scene_with_vlm(image_base64_or_path: &str) -> Result<VlmSceneInference, Box<dyn std::error::Error>> {
    let prompt = r#"Analyze this video frame for an automated 3D speed and distance estimation system.
Identify the primary target object / vehicle of interest, scene environment, ground/surface, camera perspective, and estimate metric dimensions.
Respond ONLY with a valid JSON object matching this schema:
{
  "target_description": "brief description of target object or vehicle",
  "target_classes": ["ball" or "car" or "truck" or "person" or "bicycle" or "motorcycle" or "bus"],
  "coco_class_id": 32,
  "estimated_target_width_mm": 40.0,
  "target_width_confidence": 0.85,
  "scene_type": "indoor_floor" or "highway" or "parking" or "street",
  "ground_surface": "carpet" or "asphalt" or "concrete" or "table" or "grass",
  "camera_perspective": "high_angle_downward" or "roadside_tripod" or "dashcam" or "pole_cctv",
  "estimated_camera_height_mm": 120.0,
  "estimated_pitch_deg": 62.0,
  "estimated_hfov_deg": 65.0,
  "reference_objects": [
     {"name": "description", "estimated_dimension_mm": 200.0}
  ]
}
"#;

    let json_val = ask_qwen(prompt, image_base64_or_path)?;
    let parsed: VlmSceneInference = serde_json::from_value(json_val)
        .map_err(|e| format!("VLM sahne çıktısı beklenen şemaya uymadı: {e}"))?;
    Ok(parsed)
}

// JSON girdisindeki prompt ve görsel parametreleriyle ask_qwen fonksiyonunu çağırır
#[allow(dead_code)]
pub fn ask_qwen_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    ask_qwen(input["prompt"].as_str().unwrap_or(""), input["image"].as_str().unwrap_or(""))
}
