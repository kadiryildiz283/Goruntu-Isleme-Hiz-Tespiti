// Girdi: video_path veya görsel(ler), hedef sınıf ipucu (isteğe bağlı), config.json
// Çıktı: VlmSceneInference (VLM v2 görsel-çapa göreceli ölçek + AutoScale olasılıksal çözüm)
//        ve SceneConfig (Pinhole 3B hız motorunun sahne sözleşmesi)
//
// Faz 1 (t=0) VLM v2 + AutoScale Mimarisi:
//   1. Akıllı Çoklu Kare Seçimi: Kör t=1.5s yerine videodan eşit aralıklı aday kareler çekilir;
//      hareket enerjisi + YOLO (varsa) ile hareketli, kırpılmamış, en net hedef karesi + ikincil sahne karesi
//      + (küçük hedefte) yakın kırpım seçilir.
//   2. Görsel Koordinat Cetveli (Visual Prompting): Ana kareye 0..1000 normalize eksen işaretleri ve
//      (varsa) TARGET kutusu çizilerek VLM'in çapa nesneleri piksel koordinatlarıyla işaretlemesi sağlanır.
//   3. Deterministik Çoklu-Görselli Çıkarım: temperature=0.0, seed=42, çapasız (örnek sayısız) JSON şeması;
//      sahne çapaları -> göreceli oran -> gerçek cm + optik distorsiyon/lens sınıfı -> HFOV.
//   4. Rust AutoScale Füzyonu: Çapaların piksel-cm ölçekleri ile VLM doğrudan tahmini log-uzayında
//      ters-varyans birleştirilir; çoklu-çağrı kurulum konsensüsü (K>=1) medyan ile desteklenir.

use base64::{engine::general_purpose::STANDARD, Engine};
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, Rgb, RgbImage};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::io::Cursor;
use std::process::Command;
use std::time::Instant;
use std::{
    fs,
    path::{Path, PathBuf},
};

use crate::cpe::{is_bbox_clipped, CpeEstimator};
use crate::geometry::{
    calibrate_image_with_geocalib, resolve_autoscale_with_geocalib, AutoScaleResult, GeoCalibResult, OpticsPrior,
    TargetMetricPrior, VlmAnchor,
};
use crate::scene::{coco_name_to_id, CameraSpec, GroundSpec, SceneConfig, SceneValue, ValueSource};
use crate::video::{annotator::draw_text, get_metadata};
use crate::yolo::yolo::{infer_frame_all, load_yolo_model};

// Geriye dönük uyumlu referans nesne yapısı
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmReferenceObject {
    pub name: String,
    #[serde(default)]
    pub estimated_dimension_mm: f64,
}

// VLM v2 (Qwen Vision + AutoScale) otomatik sahne, göreceli çapa ve metrik ölçek çıkarımı çıktısı
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VlmSceneInference {
    pub target_description: String,
    pub target_classes: Vec<String>,
    #[serde(default)]
    pub coco_class_id: Option<u32>,
    // Nihai AutoScale birleştirilmiş metrik hedef genişliği/çapı (mm)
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
    // --- VLM v2 / AutoScale genişletilmiş alanları (eski önbelleklerle serde(default) uyumlu) ---
    #[serde(default)]
    pub schema_version: u32,
    #[serde(default)]
    pub anchors: Vec<VlmAnchor>,
    #[serde(default)]
    pub target_metric: Option<TargetMetricPrior>,
    #[serde(default)]
    pub optics: Option<OpticsPrior>,
    #[serde(default)]
    pub autoscale: Option<AutoScaleResult>,
    #[serde(default)]
    pub geocalib: Option<GeoCalibResult>,
    #[serde(default)]
    pub keyframes_used: usize,
    #[serde(default)]
    pub scale_reasoning: String,
}

// VLM v2'nin doğrudan döndüreceği ham JSON yanıt şeması (cm birimli, çapa koordinatlı)
#[derive(Debug, Clone, Deserialize)]
struct RawVlmV2Response {
    #[serde(default)]
    scale_reasoning: String,
    #[serde(default)]
    target_description: String,
    #[serde(default)]
    target_classes: Vec<String>,
    #[serde(default)]
    coco_class_id: Option<u32>,
    #[serde(default)]
    scene_type: String,
    #[serde(default)]
    ground_surface: String,
    #[serde(default)]
    camera_perspective: String,
    #[serde(default)]
    anchors: Vec<VlmAnchor>,
    #[serde(default)]
    target_metric: TargetMetricPrior,
    #[serde(default)]
    optics: OpticsPrior,
    // Geriye dönük güvenlik: model düz alanlara düşerse yakala
    #[serde(default)]
    estimated_target_width_cm: Option<f64>,
    #[serde(default)]
    estimated_target_width_mm: Option<f64>,
    #[serde(default)]
    estimated_hfov_deg: Option<f64>,
    #[serde(default)]
    estimated_camera_height_cm: Option<f64>,
    #[serde(default)]
    estimated_camera_height_mm: Option<f64>,
    #[serde(default)]
    estimated_pitch_deg: Option<f64>,
}

// Akıllı anahtar kare seçimi sonucu VLM'e gönderilecek görsel paketi
#[derive(Debug, Clone)]
pub struct VlmVisualPacket {
    pub images_b64: Vec<String>,
    pub image_descriptions: Vec<String>,
    pub primary_width: u32,
    pub primary_height: u32,
    pub detected_target_bbox_1000: Option<[f64; 4]>,
    pub detected_class_id: Option<u32>,
    pub keyframes_used: usize,
    pub metadata_hfov_deg: Option<f64>,
    pub geocalib: Option<GeoCalibResult>,
}

impl VlmSceneInference {
    pub fn is_vehicle(&self) -> bool {
        let seg = self
            .target_metric
            .as_ref()
            .map(|t| t.body_segment.to_lowercase())
            .unwrap_or_default();
        let seg_vehicle = seg.contains("car")
            || seg.contains("sedan")
            || seg.contains("suv")
            || seg.contains("hatch")
            || seg.contains("pickup")
            || seg.contains("truck")
            || seg.contains("van")
            || seg.contains("bus")
            || seg.contains("crossover")
            || seg.contains("mpv");
        let cls_vehicle = self.target_classes.iter().any(|c| {
            let l = c.to_lowercase();
            l.contains("car")
                || l.contains("truck")
                || l.contains("bus")
                || l.contains("vehicle")
                || l.contains("automobile")
                || l.contains("van")
                || l.contains("suv")
                || l.contains("pickup")
        });
        seg_vehicle || cls_vehicle || self.estimated_target_width_mm >= 900.0
    }

    // VLM + AutoScale çıkarımını Pinhole 3B hız motorunun SceneConfig sözleşmesine dönüştürür
    pub fn to_scene_config(&self) -> SceneConfig {
        let is_vehicle = self.is_vehicle();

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

        // Eğer AutoScale v2 zaten çalıştıysa onun segment-duyarlı + çapa-füzyonlu değerini KORU (2050'ye ezme!).
        // Yalnızca eski v1 önbellekleri (schema_version < 2) için eski güvenlik kuralını koru.
        let (effective_width_mm, effective_hfov_deg, effective_pitch_deg) = if let Some(ref auto) = self.autoscale {
            let p = if auto.geocalib_used_pitch {
                auto.pitch_down_deg.clamp(-15.0, 85.0)
            } else {
                self.estimated_pitch_deg.clamp(-15.0, 85.0)
            };
            (auto.width_mm.max(5.0), auto.hfov_deg.clamp(22.0, 135.0), p)
        } else {
            let w = if is_vehicle
                && (self.estimated_target_width_mm < 500.0
                    || (1600.0..=1900.0).contains(&self.estimated_target_width_mm))
            {
                2050.0
            } else {
                self.estimated_target_width_mm.max(10.0)
            };
            (w, self.estimated_hfov_deg.clamp(22.0, 135.0), self.estimated_pitch_deg.clamp(-15.0, 85.0))
        };

        let h_cam = self.estimated_camera_height_mm.max(50.0);
        let pitch = effective_pitch_deg;

        SceneConfig {
            ball_diameter_mm: SceneValue {
                value: effective_width_mm,
                source: ValueSource::Assumed,
            },
            camera: CameraSpec::Hfov(SceneValue {
                value: effective_hfov_deg,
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
            cpe_model: if is_vehicle {
                CpeEstimator::default_model_path()
            } else {
                None
            },
            target_classes,
            reference_speed_kmh: None,
        }
    }
}

// Verilen göreceli dosya yolunu çalışma, aktif/arşiv model, varlık ve paket dizinlerine göre çözümler
pub fn resolve_path(rel: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let stripped = rel.strip_prefix("src/").unwrap_or(rel);
    let mut paths = vec![
        PathBuf::from(rel),
        manifest.join(rel),
        manifest.join("models/active/vision").join(stripped),
        manifest.join("models/active/cpe").join(stripped),
        manifest.join("models/active/sgpe").join(stripped),
        manifest.join("models/active/nrc").join(stripped),
        manifest.join("models/archive/cpe_v1").join(stripped),
        manifest.join("models/archive/nrc_legacy").join(stripped),
        manifest.join("assets").join(stripped),
        manifest.join("src").join(rel),
        manifest.join("src/yolo").join(stripped),
        manifest.join("src/helper").join(stripped),
    ];
    if rel.contains("imagres") {
        let alt = rel.replace("imagres", "images");
        paths.extend([
            PathBuf::from(&alt),
            manifest.join(&alt),
            manifest.join("assets").join(&alt),
            manifest.join("src").join(&alt),
        ]);
    } else if rel.contains("images") {
        let alt = rel.replace("images", "imagres");
        paths.extend([
            PathBuf::from(&alt),
            manifest.join(&alt),
            manifest.join("assets").join(&alt),
            manifest.join("src").join(&alt),
        ]);
    }
    paths
        .into_iter()
        .find(|p| p.exists())
        .unwrap_or_else(|| manifest.join(rel))
}

// Markdown bloklarını (```json ... ```) ve baştaki/sondaki metin kırıntılarını temizler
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
    trimmed = trimmed.trim();
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}')) {
        if end >= start {
            return &trimmed[start..=end];
        }
    }
    trimmed
}

// Bellekteki RgbImage görselini (isteğe bağlı max genişliğe ölçekleyerek) JPEG base64 dizesine dönüştürür
pub fn rgb_image_to_base64_jpeg_resized(
    img: &RgbImage,
    max_width: u32,
    quality: u8,
) -> Result<String, Box<dyn std::error::Error>> {
    let resized_cow;
    let src: &RgbImage = if max_width > 0 && img.width() > max_width {
        let scale = max_width as f64 / img.width() as f64;
        let new_h = ((img.height() as f64 * scale).round() as u32).max(1);
        resized_cow = image::imageops::resize(img, max_width, new_h, FilterType::Triangle);
        &resized_cow
    } else {
        img
    };
    let mut buffer = Cursor::new(Vec::new());
    let mut enc = JpegEncoder::new_with_quality(&mut buffer, quality);
    enc.encode(src.as_raw(), src.width(), src.height(), image::ExtendedColorType::Rgb8)?;
    Ok(STANDARD.encode(buffer.into_inner()))
}

// Bellekteki RgbImage görselini JPEG formatında base64 dizesine dönüştürür
#[allow(dead_code)]
pub fn rgb_image_to_base64_jpeg(img: &RgbImage) -> Result<String, Box<dyn std::error::Error>> {
    rgb_image_to_base64_jpeg_resized(img, 1024, 85)
}

// Qwen modeline çoklu görsel ve deterministik parametrelerle (temperature=0) istek atar
pub fn ask_qwen_multi(
    prompt: &str,
    images_b64_or_paths: &[String],
) -> Result<Value, Box<dyn std::error::Error>> {
    let cfg_file = resolve_path("config.json");
    let cfg: Value = serde_json::from_str(
        &fs::read_to_string(&cfg_file)
            .map_err(|e| format!("config.json okunamadı ({:?}): {}", cfg_file, e))?,
    )?;
    let ip = cfg["qwen"].as_str().unwrap_or("172.16.10.142");
    let model = cfg["model"].as_str().unwrap_or("qwen3.8:27b");
    let host = if ip.contains(':') {
        ip.to_string()
    } else {
        format!("{}:11434", ip)
    };
    let url = if host.starts_with("http") {
        format!("{}/api/generate", host)
    } else {
        format!("http://{}/api/generate", host)
    };

    let think_flag = cfg["think"].as_bool().unwrap_or(false);
    let mut payload = json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "format": "json",
        "think": think_flag,
        "options": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "num_predict": if think_flag { 4096 } else { 1536 }
        }
    });

    let mut encoded_imgs = Vec::new();
    for image in images_b64_or_paths {
        if image.is_empty() {
            continue;
        }
        let b64 = if image.starts_with('/')
            || image.ends_with(".png")
            || image.ends_with(".jpg")
            || image.ends_with(".jpeg")
        {
            let img_path = resolve_path(image);
            fs::read(&img_path)
                .map(|b| STANDARD.encode(b))
                .unwrap_or_else(|_| image.to_string())
        } else {
            image.to_string()
        };
        encoded_imgs.push(b64);
    }
    if !encoded_imgs.is_empty() {
        payload["images"] = json!(encoded_imgs);
    }

    let res: Value = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?
        .post(url)
        .json(&payload)
        .send()?
        .error_for_status()?
        .json()?;
    if let Some(error) = res.get("error") {
        return Err(format!("Qwen hatası: {error}").into());
    }
    let response = res
        .get("response")
        .and_then(Value::as_str)
        .ok_or("Qwen yanıtında response metni eksik")?;
    let content = response
        .rsplit_once("</think>")
        .map_or(response, |(_, tail)| tail)
        .trim();
    let cleaned = clean_json_str(content);
    Ok(serde_json::from_str(cleaned)
        .map_err(|e| format!("Qwen geçerli JSON döndürmedi: {e}\nİçerik: {cleaned}"))?)
}

// Tek görselli geriye dönük uyumlu Qwen çağrısı
pub fn ask_qwen(prompt: &str, image: &str) -> Result<Value, Box<dyn std::error::Error>> {
    if image.is_empty() {
        ask_qwen_multi(prompt, &[])
    } else {
        ask_qwen_multi(prompt, &[image.to_string()])
    }
}

// Video container metadata etiketlerinden (varsa) gerçek optik HFOV / 35mm odak bilgisini okur.
// Dosya adı/klasör adı ASLA okunmaz (sıfır veri seti sızıntısı).
pub fn probe_optical_metadata_hfov(video_path: &Path) -> Option<f64> {
    let output = Command::new("ffprobe")
        .args(["-v", "quiet", "-print_format", "json", "-show_format", "-show_streams"])
        .arg(video_path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let json: Value = serde_json::from_slice(&output.stdout).ok()?;
    let mut tag_maps: Vec<&serde_json::Map<String, Value>> = Vec::new();
    if let Some(m) = json.get("format").and_then(|f| f.get("tags")).and_then(Value::as_object) {
        tag_maps.push(m);
    }
    if let Some(streams) = json.get("streams").and_then(Value::as_array) {
        for s in streams {
            if let Some(m) = s.get("tags").and_then(Value::as_object) {
                tag_maps.push(m);
            }
        }
    }
    for tags in tag_maps {
        for (k, v) in tags {
            let kl = k.to_lowercase();
            let vs = v.as_str().unwrap_or("").trim();
            if (kl == "hfov" || kl == "hfov_deg" || kl == "horizontal_fov") && !vs.is_empty() {
                if let Ok(deg) = vs.trim_end_matches("deg").trim().parse::<f64>() {
                    if (30.0..=145.0).contains(&deg) {
                        return Some(deg);
                    }
                }
            }
            // 35mm eşdeğer odak uzaklığı varsa: HFOV = 2 * atan(36 / (2 * f_35))
            if (kl.contains("focal_length_in_35mm") || kl == "focal_length_35mm") && !vs.is_empty() {
                if let Ok(f35) = vs.trim_end_matches("mm").trim().parse::<f64>() {
                    if (12.0..=200.0).contains(&f35) {
                        let hfov = 2.0 * (18.0 / f35).atan().to_degrees();
                        if (30.0..=145.0).contains(&hfov) {
                            return Some(hfov);
                        }
                    }
                }
            }
        }
    }
    None
}

// ffprobe ile video süresini (saniye) okur
fn probe_video_duration_sec(video_path: &Path) -> Option<f64> {
    let out = Command::new("ffprobe")
        .args([
            "-v",
            "quiet",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(video_path)
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    s.trim().parse::<f64>().ok().filter(|d| d.is_finite() && *d > 0.05)
}

// ffmpeg ile belirtilen saniyeden tek bir RGB kareyi belleğe okur (raw .h264 akışları için sıralı yedekli)
pub fn extract_rgb_frame_at(video_path: &Path, ts_sec: f64, width: u32, height: u32) -> Option<RgbImage> {
    let expected = (width * height * 3) as usize;
    let ts_arg = format!("{:.3}", ts_sec.max(0.0));
    let path_str = video_path.to_str().unwrap_or("");
    let is_raw_elementary = video_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| matches!(e.to_lowercase().as_str(), "h264" | "264" | "hevc" | "h265"))
        .unwrap_or(false);

    if !is_raw_elementary {
        if let Ok(out) = Command::new("ffmpeg")
            .args([
                "-v", "error", "-ss", &ts_arg, "-i", path_str, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ])
            .output()
        {
            if out.stdout.len() >= expected {
                return RgbImage::from_raw(width, height, out.stdout[..expected].to_vec());
            }
        }
    }

    // Raw .h264 veya kapsayıcı indeksi olmayan akışlar için -i sonrası güvenli sıralı seek
    let out = Command::new("ffmpeg")
        .args([
            "-v", "error", "-i", path_str, "-ss", &ts_arg, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        .output()
        .ok()?;
    if out.stdout.len() < expected {
        return None;
    }
    RgbImage::from_raw(width, height, out.stdout[..expected].to_vec())
}

// İki eşit boyutlu RGB görüntü arasındaki belirtilen kutu içi ortalama mutlak piksel farkını (hareket enerjisi) ölçer
fn bbox_motion_energy(a: &RgbImage, b: &RgbImage, bbox: [u32; 4]) -> f64 {
    let (w, h) = a.dimensions();
    if b.dimensions() != (w, h) || w == 0 || h == 0 {
        return 0.0;
    }
    let x1 = bbox[0].min(w - 1);
    let y1 = bbox[1].min(h - 1);
    let x2 = (bbox[0] + bbox[2]).min(w);
    let y2 = (bbox[1] + bbox[3]).min(h);
    if x2 <= x1 || y2 <= y1 {
        return 0.0;
    }
    let step_x = ((x2 - x1) / 24).max(1);
    let step_y = ((y2 - y1) / 24).max(1);
    let mut sum = 0.0;
    let mut count = 0usize;
    let mut y = y1;
    while y < y2 {
        let mut x = x1;
        while x < x2 {
            let pa = a.get_pixel(x, y);
            let pb = b.get_pixel(x, y);
            sum += (pa[0] as f64 - pb[0] as f64).abs()
                + (pa[1] as f64 - pb[1] as f64).abs()
                + (pa[2] as f64 - pb[2] as f64).abs();
            count += 3;
            x += step_x;
        }
        y += step_y;
    }
    if count > 0 {
        sum / count as f64
    } else {
        0.0
    }
}

// Ana kare kopyası üzerine 0..1000 normalize koordinat cetveli ve (varsa) TARGET kutusu çizer (Visual Prompting)
pub fn annotate_frame_with_coordinate_grid(
    src: &RgbImage,
    target_bbox_px: Option<[u32; 4]>,
    max_width: u32,
) -> RgbImage {
    let (orig_w, orig_h) = src.dimensions();
    let scale = if max_width > 0 && orig_w > max_width {
        max_width as f64 / orig_w as f64
    } else {
        1.0
    };
    let mut img = if scale < 1.0 {
        let new_h = ((orig_h as f64 * scale).round() as u32).max(1);
        image::imageops::resize(src, max_width, new_h, FilterType::Triangle)
    } else {
        src.clone()
    };
    let (w, h) = img.dimensions();
    let tick_color = Rgb([255, 235, 60]); // Yüksek kontrastlı sarı cetvel
    let shadow_color = Rgb([15, 15, 15]);
    let font_scale = (w / 480).clamp(1, 2);

    // 200, 400, 600, 800 normalize eksen işaretleri (kenarlarda + çok hafif kesikli iç ızgara)
    for norm in [200u32, 400, 600, 800] {
        let x = ((norm as f64 / 1000.0) * w as f64).round() as u32;
        let y = ((norm as f64 / 1000.0) * h as f64).round() as u32;
        let label = format!("{}", norm);

        // Üst kenar çentik + etiket
        if x < w {
            for dy in 0..10.min(h) {
                img.put_pixel(x, dy, tick_color);
                if dy < 10 && x + 1 < w {
                    img.put_pixel(x + 1, dy, shadow_color);
                }
            }
            // Seyrek kesikli dikey kılavuz (görüntüyü bozmadan 16 pikselde 1 nokta)
            let mut yy = 24;
            while yy < h {
                img.put_pixel(x, yy, tick_color);
                yy += 16;
            }
            let lx = x.saturating_sub(14).min(w.saturating_sub(28));
            draw_text(&mut img, lx + 1, 13, &label, font_scale, shadow_color);
            draw_text(&mut img, lx, 12, &label, font_scale, tick_color);
        }

        // Sol kenar çentik + etiket
        if y < h {
            for dx in 0..10.min(w) {
                img.put_pixel(dx, y, tick_color);
                if y + 1 < h {
                    img.put_pixel(dx, y + 1, shadow_color);
                }
            }
            let mut xx = 28;
            while xx < w {
                img.put_pixel(xx, y, tick_color);
                xx += 16;
            }
            let ly = y.saturating_sub(5).min(h.saturating_sub(14));
            draw_text(&mut img, 13, ly + 1, &label, font_scale, shadow_color);
            draw_text(&mut img, 12, ly, &label, font_scale, tick_color);
        }
    }

    // Hedef kutusu biliniyorsa parlak yeşil çerçeve + TARGET etiketi çiz
    if let Some(tb) = target_bbox_px {
        let x1 = ((tb[0] as f64 * scale).round() as u32).min(w.saturating_sub(1));
        let y1 = ((tb[1] as f64 * scale).round() as u32).min(h.saturating_sub(1));
        let x2 = (((tb[0] + tb[2]) as f64 * scale).round() as u32).min(w.saturating_sub(1));
        let y2 = (((tb[1] + tb[3]) as f64 * scale).round() as u32).min(h.saturating_sub(1));
        let box_color = Rgb([40, 255, 90]);
        for t in 0..2u32 {
            let xa = x1.saturating_sub(t);
            let xb = (x2 + t).min(w - 1);
            let ya = y1.saturating_sub(t);
            let yb = (y2 + t).min(h - 1);
            for x in xa..=xb {
                img.put_pixel(x, ya, box_color);
                img.put_pixel(x, yb, box_color);
            }
            for y in ya..=yb {
                img.put_pixel(xa, y, box_color);
                img.put_pixel(xb, y, box_color);
            }
        }
        let tag_y = y1.saturating_sub(14);
        draw_text(&mut img, x1 + 1, tag_y + 1, "TARGET", font_scale, shadow_color);
        draw_text(&mut img, x1, tag_y, "TARGET", font_scale, box_color);
    }

    img
}

// Hedef etrafında yerel çevreyi (tekerlek, şerit, masaüstü komşu çapalar) gösteren yakın kırpım üretir
fn build_target_context_crop(src: &RgbImage, bbox: [u32; 4], max_width: u32) -> Option<RgbImage> {
    let (w, h) = src.dimensions();
    if bbox[2] == 0 || bbox[3] == 0 || w == 0 || h == 0 {
        return None;
    }
    // Hedef zaten görüntünün %38'inden genişse ayrıca kırpmaya gerek yok
    if (bbox[2] as f64 / w as f64) > 0.38 {
        return None;
    }
    let cx = bbox[0] as f64 + 0.5 * bbox[2] as f64;
    let cy = bbox[1] as f64 + 0.5 * bbox[3] as f64;
    let crop_w = (bbox[2] as f64 * 2.8).max(w as f64 * 0.28).min(w as f64);
    let crop_h = (bbox[3] as f64 * 2.8).max(h as f64 * 0.28).min(h as f64);
    let x1 = (cx - 0.5 * crop_w).clamp(0.0, (w as f64 - crop_w).max(0.0)).round() as u32;
    let y1 = (cy - 0.5 * crop_h).clamp(0.0, (h as f64 - crop_h).max(0.0)).round() as u32;
    let cw = (crop_w.round() as u32).clamp(16, w - x1);
    let ch = (crop_h.round() as u32).clamp(16, h - y1);
    let cropped = image::imageops::crop_imm(src, x1, y1, cw, ch).to_image();
    if max_width > 0 && cropped.width() > max_width {
        let s = max_width as f64 / cropped.width() as f64;
        let nh = ((cropped.height() as f64 * s).round() as u32).max(1);
        Some(image::imageops::resize(&cropped, max_width, nh, FilterType::Triangle))
    } else {
        Some(cropped)
    }
}

// Hedef sınıf ipucu metninden ("car, bus, truck" veya "ball") COCO ID listesi çıkarır
fn parse_hint_classes(target_class_hint: Option<&str>) -> Vec<u32> {
    let Some(h) = target_class_hint else {
        return Vec::new();
    };
    let mut ids = Vec::new();
    for tok in h.split([',', '/', '|', ';']) {
        if let Some(id) = coco_name_to_id(tok) {
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    ids
}

// Sabit kameradaki çoklu aday karelerin piksel-bazlı zamansal medyan arka planını çıkarır (<15 ms).
// Hareketli tüm ön plan nesnelerini (araç, yaya, top, robot) silerek GeoCalib'e tertemiz sahne geometrisi verir.
fn compute_temporal_median_background(candidates: &[(usize, RgbImage)], max_long_edge: u32) -> RgbImage {
    let (w0, h0) = candidates[0].1.dimensions();
    let long0 = w0.max(h0).max(1);
    let scale = if long0 > max_long_edge {
        max_long_edge as f64 / long0 as f64
    } else {
        1.0
    };
    let nw = ((w0 as f64 * scale).round() as u32).max(64);
    let nh = ((h0 as f64 * scale).round() as u32).max(64);

    let scaled: Vec<Vec<u8>> = candidates
        .par_iter()
        .map(|(_, img)| {
            if img.width() == nw && img.height() == nh {
                img.as_raw().clone()
            } else {
                image::imageops::resize(img, nw, nh, FilterType::Triangle).into_raw()
            }
        })
        .collect();

    let n = scaled.len();
    let mid = n / 2;
    let total_bytes = (nw as usize) * (nh as usize) * 3;
    let mut out = vec![0u8; total_bytes];
    out.par_chunks_mut(3 * nw as usize)
        .enumerate()
        .for_each(|(row, row_slice)| {
            let base = row * 3 * nw as usize;
            let mut vals = vec![0u8; n];
            for col in 0..(3 * nw as usize) {
                let idx = base + col;
                for (k, buf) in scaled.iter().enumerate() {
                    vals[k] = buf[idx];
                }
                vals.sort_unstable();
                row_slice[col] = vals[mid];
            }
        });
    RgbImage::from_raw(nw, nh, out).unwrap_or_else(|| candidates[0].1.clone())
}

// Akıllı Çoklu Anahtar Kare Seçici:
// Videodan eşit aralıklı aday kareler çıkarır; hareket + YOLO (varsa) ile en net hareketli hedef karesini,
// ikincil zamansal bağlam karesini ve (küçük hedefte) yakın kırpımı seçerek VlmVisualPacket oluşturur.
pub fn build_vlm_visual_packet(
    video_path: &Path,
    target_class_hint: Option<&str>,
) -> Result<VlmVisualPacket, Box<dyn std::error::Error>> {
    let meta = get_metadata(video_path)?;
    let metadata_hfov_deg = probe_optical_metadata_hfov(video_path);
    let duration_sec = probe_video_duration_sec(video_path).or_else(|| {
        meta.total_frames
            .map(|nf| nf as f64 / meta.fps.max(1.0))
    });

    // 60+ saniyelik CCTV kayıtlarında dahi geçiş anını yakalamak için tüm klip boyunca (120 sn'ye kadar)
    // 10 eşit aralıklı aday zaman damgası örnekle (paralel hızlı ffmpeg seek < 0.4 sn)
    let span_sec = duration_sec.unwrap_or(6.0).min(120.0).max(0.5);
    let n_cand = 10usize;
    let timestamps: Vec<f64> = (0..n_cand)
        .map(|i| {
            let frac = 0.06 + 0.88 * (i as f64 / (n_cand - 1) as f64);
            (span_sec * frac).min((span_sec - 0.05).max(0.0))
        })
        .collect();

    // Aday kareleri paralel çıkar
    let mut candidates: Vec<(usize, RgbImage)> = timestamps
        .par_iter()
        .enumerate()
        .filter_map(|(idx, &ts)| extract_rgb_frame_at(video_path, ts, meta.width, meta.height).map(|img| (idx, img)))
        .collect();
    candidates.sort_by_key(|(idx, _)| *idx);

    if candidates.is_empty() {
        // Fallback: tek kare (0. sn)
        if let Some(f0) = extract_rgb_frame_at(video_path, 0.0, meta.width, meta.height) {
            candidates.push((0, f0));
        } else {
            return Err("Videodan VLM için hiç aday kare çıkarılamadı".into());
        }
    }

    // YOLO modeli varsa hedef adaylarını paralel tespit et (hareketli vs park ayrımıyla!)
    let hint_classes = parse_hint_classes(target_class_hint);
    let yolo_classes: Vec<u32> = if !hint_classes.is_empty() {
        hint_classes.clone()
    } else {
        vec![0, 1, 2, 3, 5, 7, 32] // person, bicycle, car, motorcycle, bus, truck, ball
    };
    let yolo_path = resolve_path("yolo26s.onnx");
    let yolo_model = if yolo_path.exists() {
        load_yolo_model(&yolo_path).ok()
    } else {
        None
    };

    struct FrameScore {
        cand_pos: usize,
        score: f64,
        best_bbox: Option<[u32; 4]>,
        best_cls: Option<u32>,
    }

    let n_frames = candidates.len();
    let frame_scores: Vec<FrameScore> = if let Some(ref model) = yolo_model {
        candidates
            .par_iter()
            .enumerate()
            .map(|(pos, (_, img))| {
                let ref_pos = if pos + n_frames / 2 < n_frames {
                    pos + n_frames / 2
                } else {
                    pos.saturating_sub(n_frames / 2).min(n_frames - 1)
                };
                let ref_img = &candidates[ref_pos].1;
                let dets = infer_frame_all(model, img, 0.25, &yolo_classes).unwrap_or_default();

                let mut best_score = 0.0f64;
                let mut best_bbox: Option<[u32; 4]> = None;
                let mut best_cls: Option<u32> = None;

                for (conf, bbox, cls_id) in dets {
                    let clipped = is_bbox_clipped(bbox, meta.width, meta.height);
                    let w_frac = bbox[2] as f64 / meta.width as f64;
                    let h_frac = bbox[3] as f64 / meta.height as f64;
                    if w_frac < 0.015 || h_frac < 0.015 {
                        continue;
                    }
                    // Hareket enerjisi: park halindeki araçları (statik) bastırıp hareketli hedefi öne çıkar
                    let motion = if n_frames >= 2 && ref_pos != pos {
                        bbox_motion_energy(img, ref_img, bbox)
                    } else {
                        15.0
                    };
                    let motion_mult = if motion >= 14.0 {
                        3.0
                    } else if motion >= 7.0 {
                        1.5
                    } else {
                        0.22
                    };
                    let clip_mult = if clipped { 0.25 } else { 1.0 };
                    // Orta-yakın net görünür boyutu ödüllendir (ufukta 15px nokta yerine net araç/top)
                    let size_mult = if w_frac <= 0.42 {
                        (w_frac / 0.18).clamp(0.15, 2.2)
                    } else {
                        (0.42 / w_frac).max(0.35)
                    };
                    let sc = conf * motion_mult * clip_mult * size_mult;
                    if sc > best_score {
                        best_score = sc;
                        best_bbox = Some(bbox);
                        best_cls = Some(cls_id);
                    }
                }

                // YOLO tespit yoksa genel kare hareket enerjisiyle puanla (masaüstü özel cisimler için)
                if best_bbox.is_none() && n_frames >= 2 && ref_pos != pos {
                    let full_motion = bbox_motion_energy(img, ref_img, [0, 0, meta.width, meta.height]);
                    best_score = full_motion * 0.005;
                }

                FrameScore {
                    cand_pos: pos,
                    score: best_score,
                    best_bbox,
                    best_cls,
                }
            })
            .collect()
    } else {
        (0..n_frames)
            .map(|pos| FrameScore {
                cand_pos: pos,
                score: if pos == n_frames / 2 { 1.0 } else { 0.5 },
                best_bbox: None,
                best_cls: None,
            })
            .collect()
    };

    let primary_fs = frame_scores
        .iter()
        .max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap();
    let primary_pos = primary_fs.cand_pos;
    let primary_img = &candidates[primary_pos].1;

    // İkincil sahne karesi: ana kareden zamansal olarak en uzak (perspektif/arka plan karşılaştırması için)
    let secondary_pos = if n_frames >= 2 {
        let mut best_sec = if primary_pos == 0 { n_frames - 1 } else { 0 };
        let mut max_dist = (best_sec as isize - primary_pos as isize).abs();
        for p in 0..n_frames {
            if p == primary_pos {
                continue;
            }
            let d = (p as isize - primary_pos as isize).abs();
            // Hem uzak hem de mümkünse başka bir hareketli tespit içeren kareyi tercih et
            let bonus = if frame_scores[p].best_bbox.is_some() { 1 } else { 0 };
            if d + bonus > max_dist {
                max_dist = d + bonus;
                best_sec = p;
            }
        }
        Some(best_sec)
    } else {
        None
    };

    let mut images_b64 = Vec::new();
    let mut image_descriptions = Vec::new();

    // Görüntü 1: 0..1000 koordinat cetvelli + (varsa) TARGET kutulu ana kare
    let annotated_primary = annotate_frame_with_coordinate_grid(primary_img, primary_fs.best_bbox, 1024);
    images_b64.push(rgb_image_to_base64_jpeg_resized(&annotated_primary, 1024, 85)?);
    image_descriptions.push(
        "Image 1: Primary frame with a 0..1000 normalized coordinate ruler along top/left borders (and green TARGET box if pre-detected).".to_string()
    );

    // Görüntü 2: Farklı zamandan ikincil sahne karesi (hareketli hedef vs statik çevre + lens geometrisi teyidi)
    let mut keyframes_used = 1usize;
    if let Some(sec_pos) = secondary_pos {
        let sec_img = &candidates[sec_pos].1;
        images_b64.push(rgb_image_to_base64_jpeg_resized(sec_img, 960, 82)?);
        image_descriptions.push(
            "Image 2: Unannotated context frame from a different timestamp of the SAME fixed camera (helps distinguish the moving target from parked/static objects and verify lens distortion).".to_string()
        );
        keyframes_used += 1;
    }

    // Görüntü 3 (isteğe bağlı): Hedef küçükse yakın kırpım (araç segmenti / tekerlek / masaüstü dokusu için)
    if let Some(tb) = primary_fs.best_bbox {
        if let Some(crop) = build_target_context_crop(primary_img, tb, 512) {
            images_b64.push(rgb_image_to_base64_jpeg_resized(&crop, 512, 85)?);
            image_descriptions.push(
                "Image 3: Zoomed close-up crop around the moving TARGET and its immediate surroundings (for accurate object type/segment and nearby anchor comparison).".to_string()
            );
        }
    }

    let detected_target_bbox_1000 = primary_fs.best_bbox.map(|tb| {
        let iw = meta.width as f64;
        let ih = meta.height as f64;
        [
            (tb[0] as f64 / iw) * 1000.0,
            (tb[1] as f64 / ih) * 1000.0,
            ((tb[0] + tb[2]) as f64 / iw) * 1000.0,
            ((tb[1] + tb[3]) as f64 / ih) * 1000.0,
        ]
    });

    // Faz 1 saf optik geometri: GeoCalib ONNX + LM (nesneden bağımsız pitch/roll/HFOV)
    // Sabit kameradaki aday karelerin piksel-bazlı zamansal medyan arka planını çıkar (hareketli
    // araç/yaya/top/engelleri %100 temizleyip saf yol çizgisi/bina/zemin geometrisini bırakır!).
    let geocalib = if candidates.len() >= 3 {
        let bg_img = compute_temporal_median_background(&candidates, 640);
        calibrate_image_with_geocalib(&bg_img).ok()
    } else {
        calibrate_image_with_geocalib(primary_img).ok()
    };

    Ok(VlmVisualPacket {
        images_b64,
        image_descriptions,
        primary_width: meta.width,
        primary_height: meta.height,
        detected_target_bbox_1000,
        detected_class_id: primary_fs.best_cls,
        keyframes_used,
        metadata_hfov_deg,
        geocalib,
    })
}

// Geriye dönük uyumlu tek kare çıkarıcı (1.5s veya ilk kare)
pub fn extract_keyframe_for_vlm(video_path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let output = Command::new("ffmpeg")
        .args([
            "-y",
            "-ss",
            "00:00:01.5",
            "-i",
            video_path.to_str().unwrap_or(""),
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
        ])
        .output();

    let jpeg_bytes = match output {
        Ok(out) if !out.stdout.is_empty() => out.stdout,
        _ => {
            let out2 = Command::new("ffmpeg")
                .args([
                    "-y",
                    "-i",
                    video_path.to_str().unwrap_or(""),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-",
                ])
                .output()?;
            if out2.stdout.is_empty() {
                return Err("Videodan VLM için örnek kare çıkarılamadı".into());
            }
            out2.stdout
        }
    };
    Ok(STANDARD.encode(jpeg_bytes))
}

// VLM v2 göreceli ölçek + optik sınıflama promptunu oluşturur (sayısal çapa / anchoring içermez!)
fn build_vlm_v2_prompt(
    target_class_hint: Option<&str>,
    image_descriptions: &[String],
    detected_target_bbox_1000: Option<[f64; 4]>,
    img_w: u32,
    img_h: u32,
) -> String {
    let hint_line = match target_class_hint {
        Some(h) if !h.trim().is_empty() => format!(
            "- User-specified coarse target category: '{}'. Focus on the MOVING object of this category (ignore stationary/parked background objects).\n",
            h.trim()
        ),
        _ => String::new(),
    };
    let bbox_line = match detected_target_bbox_1000 {
        Some(b) => format!(
            "- Pre-detected green TARGET box in Image 1 (0..1000 normalized [x1, y1, x2, y2]): [{:.0}, {:.0}, {:.0}, {:.0}]. Use this exact object as the primary target if it matches the moving target.\n",
            b[0], b[1], b[2], b[3]
        ),
        None => String::new(),
    };
    let imgs_block = if image_descriptions.is_empty() {
        format!("- Image 1: Video frame to analyze ({}x{} px).\n", img_w, img_h)
    } else {
        image_descriptions
            .iter()
            .map(|d| format!("- {}\n", d))
            .collect::<String>()
    };

    format!(
        r#"You are a precision visual metrology assistant for a monocular 3D speed estimation system.
Analyze the provided image(s) from a fixed camera (Image 1 resolution: {img_w}x{img_h} px; note that 0..1000 X maps to {img_w} px width and 0..1000 Y maps to {img_h} px height):
{imgs_block}{hint_line}{bbox_line}
Perform relative-scale metric estimation in CENTIMETERS (cm) step-by-step:
1. ANCHORS (Relative Scale Grounding): Identify 2 to 4 visible real-world objects with well-known STANDARD physical sizes (examples: road lane width ~300-350 cm, car tire/wheel diameter ~63-70 cm, license plate ~52 cm EU / 30.5 cm US, pedestrian height ~170 cm, curb height ~15 cm, house front door width ~90 cm, human foot/shoe length ~25-27 cm, A4 paper 21x29.7 cm, keyboard ~44 cm, pen ~14.5 cm, human hand ~18 cm, wall socket ~8.5 cm, ruler/rail). Avoid non-standard decorative textures (like rug motifs or trees) unless nothing else exists—if used, set uncertainty_pct >= 35. For each anchor in Image 1, provide its 0..1000 normalized bounding box [x1, y1, x2, y2], the axis you measured ("width", "height", "length", "diameter", or "diagonal"), its standard real-world size in cm, realistic prior uncertainty (%), and depth relative to the target ("same_plane" ONLY if at nearly the same distance/vertical ground level as the target; otherwise "closer" or "farther").
2. TARGET METRIC SIZE (cm): Compare the target's visible pixel extent (accounting for {img_w}x{img_h} aspect ratio) against your best same-plane anchor (ratio = target_size / anchor_size) AND apply semantic object knowledge.
   - If the target is a road vehicle, classify its body_segment (compact_hatchback / sedan / suv_crossover / pickup_truck / van / bus / truck) and estimate its MIRROR-INCLUSIVE width in cm (set includes_mirrors=true; note that modern cars are ~175-190 cm body-only, which equals **198-215 cm WITH side mirrors**, while full-size pickups/vans are **220-245 cm with mirrors**), plus body_only_width_cm if known.
   - If the target is a small indoor/tabletop object (e.g., ball, toy, block), do NOT guess arbitrarily large sizes; ground its diameter/width strictly against nearby anchors (feet, hands, paper, tiles, rails, fixtures) in cm.
3. CAMERA OPTICS, VANTAGE HEIGHT & HFOV (CRITICAL — USE GEOMETRY, DO NOT GUESS):
   First check the horizon / vanishing-point vertical position (Y on the 0..1000 ruler) and straight lines near the image borders:
   - ROADSIDE TRIPOD / LINEAR ACTION-CAM ("action_cam_linear", perspective="roadside_tripod"): Camera is low near eye/chest height (100 to 160 cm above road), pitch is shallow (0 to 8 deg), horizon/vanishing point is near the vertical middle (Y ~ 380 to 580), you see approaching/receding cars at windshield/headlight level (NOT steeply down onto roofs), and trees/poles/road edges are straight ("lens_distortion": "none"). Typical HFOV is **60 to 72 deg**.
   - ZOOMED TELEPHOTO / OVERHEAD TRAFFIC GANTRY ("telephoto", perspective="high_angle_downward"): Camera is mounted high above a road/corridor using a **narrow zoomed rectilinear lens** — NO sky, NO horizon, and NO wide residential panorama (no houses/front yards/trees filling the sides); ONLY the road surface (2 to 4 lanes) fills almost 100% of the frame width from left edge to right edge, a single lane spans ~25% to 45% of the image width, license plates are sharp, and long straight painted lane stripes remain straight ("lens_distortion": "none"; do NOT confuse naturally rounded street-corner curbs with barrel lens distortion!). Typical HFOV is **30 to 48 deg**.
   - ELEVATED WIDE SECURITY / CCTV ("wide_cctv", perspective="pole_cctv"): Camera is mounted high on a house wall, porch, eave, or pole (250 to 600 cm above ground), pitch is downward (12 to 40 deg), showing a **WIDE contextual panorama** including houses, yards, driveways, sidewalks, lawns, parked cars, or trees alongside the street (often with a camera timestamp watermark and visible barrel curvature along straight curbs/walls). Typical HFOV is **85 to 112 deg** ("mild_barrel" for standard 85-105 deg CCTV; use "strong_fisheye" ONLY if straight curbs/buildings bend dramatically into obvious arcs >110 deg).
   - INDOOR HANDHELD / SMARTPHONE ("smartphone" or "webcam"): Indoor floor/carpet/tabletop view -> "lens_distortion": "none", typical HFOV **58 to 72 deg** (NEVER classify indoor smartphone clips as "wide_cctv").

Respond ONLY with a valid JSON object matching this exact structure (all numbers must reflect THIS scene, not placeholders):
{{
  "scale_reasoning": "<2-3 concise sentences: compare target pixel size to best anchor in cm, and justify lens_distortion & HFOV from straight edges/vantage point>",
  "target_description": "<concise description of the moving target>",
  "target_classes": ["<one or more of: ball, car, truck, bus, person, bicycle, motorcycle>"],
  "coco_class_id": <integer COCO id: person=0, bicycle=1, car=2, motorcycle=3, bus=5, truck=7, ball=32>,
  "scene_type": "<indoor_tabletop | indoor_floor | highway | rural_road | residential_street | parking>",
  "ground_surface": "<asphalt | concrete | carpet | wood | table | grass | tile>",
  "camera_perspective": "<high_angle_downward | roadside_tripod | dashcam | pole_cctv | overhead_planar>",
  "anchors": [
    {{
      "name": "<anchor object description>",
      "bbox_1000": [<x1>, <y1>, <x2>, <y2>],
      "measured_axis": "<width | height | diameter | diagonal>",
      "known_dimension_cm": <positive number in cm>,
      "uncertainty_pct": <number 3..40>,
      "depth_relation": "<same_plane | closer | farther>"
    }}
  ],
  "target_metric": {{
    "target_bbox_1000": [<x1>, <y1>, <x2>, <y2>],
    "body_segment": "<compact_hatchback | sedan | suv_crossover | pickup_truck | van | bus | truck | ball | other>",
    "direct_width_cm": <positive number in cm (mirror-inclusive for vehicles)>,
    "body_only_width_cm": <number in cm or null>,
    "includes_mirrors": <true | false | null>,
    "width_sigma_pct": <estimated relative uncertainty %, e.g. 6..45>,
    "best_anchor_name": "<name of best same_plane anchor or null>",
    "target_to_anchor_ratio": <positive ratio target_size / anchor_size or null>
  }},
  "optics": {{
    "lens_distortion": "<none | mild_barrel | strong_fisheye>",
    "camera_class": "<telephoto | action_cam_linear | smartphone | wide_cctv | dashcam | ultrawide_fisheye | webcam>",
    "estimated_hfov_deg": <horizontal field of view in degrees>,
    "hfov_sigma_deg": <uncertainty in degrees>,
    "estimated_camera_height_cm": <camera height above ground/surface in cm>,
    "estimated_pitch_deg": <downward pitch angle in degrees>
  }}
}}"#
    )
}

// Ham VLM v2 JSON yanıtını AutoScale + GeoCalib olasılıksal çözücüyle birleştirip VlmSceneInference'a dönüştürür
fn finalize_vlm_v2_response(
    raw: RawVlmV2Response,
    img_w: u32,
    img_h: u32,
    detected_target_bbox_1000: Option<[f64; 4]>,
    detected_class_id: Option<u32>,
    keyframes_used: usize,
    metadata_hfov_deg: Option<f64>,
    geocalib: Option<GeoCalibResult>,
) -> VlmSceneInference {
    let mut target_metric = raw.target_metric;
    // YOLO'nun kesin tespit kutusu varsa VLM'in olası kayık kutusu yerine onu önceliklendir
    if let Some(yolo_b) = detected_target_bbox_1000 {
        if target_metric.target_bbox_1000.is_none() {
            target_metric.target_bbox_1000 = Some(yolo_b);
        }
    }
    if target_metric.direct_width_cm <= 0.0 {
        if let Some(cm) = raw.estimated_target_width_cm {
            target_metric.direct_width_cm = cm;
        } else if let Some(mm) = raw.estimated_target_width_mm {
            target_metric.direct_width_cm = mm / 10.0;
        }
    }

    let mut optics = raw.optics;
    if optics.estimated_hfov_deg <= 0.0 {
        if let Some(h) = raw.estimated_hfov_deg {
            optics.estimated_hfov_deg = h;
        }
    }
    if optics.estimated_camera_height_cm <= 0.0 {
        if let Some(hcm) = raw.estimated_camera_height_cm {
            optics.estimated_camera_height_cm = hcm;
        } else if let Some(hmm) = raw.estimated_camera_height_mm {
            optics.estimated_camera_height_cm = hmm / 10.0;
        } else {
            optics.estimated_camera_height_cm = 150.0;
        }
    }
    if optics.estimated_pitch_deg == 0.0 {
        if let Some(p) = raw.estimated_pitch_deg {
            optics.estimated_pitch_deg = p;
        }
    }

    let mut target_classes = raw.target_classes;
    if target_classes.is_empty() {
        if let Some(cid) = raw.coco_class_id.or(detected_class_id) {
            target_classes.push(crate::scene::coco_id_to_name(cid).to_string());
        }
    }

    let seg_l = target_metric.body_segment.to_lowercase();
    let is_vehicle = seg_l.contains("car")
        || seg_l.contains("sedan")
        || seg_l.contains("suv")
        || seg_l.contains("hatch")
        || seg_l.contains("pickup")
        || seg_l.contains("truck")
        || seg_l.contains("van")
        || seg_l.contains("bus")
        || seg_l.contains("crossover")
        || target_classes.iter().any(|c| {
            let l = c.to_lowercase();
            l.contains("car") || l.contains("truck") || l.contains("bus") || l.contains("vehicle")
        });

    let autoscale = resolve_autoscale_with_geocalib(
        &target_metric,
        &raw.anchors,
        &optics,
        is_vehicle,
        img_w,
        img_h,
        metadata_hfov_deg,
        geocalib,
    );

    let reference_objects: Vec<VlmReferenceObject> = raw
        .anchors
        .iter()
        .map(|a| VlmReferenceObject {
            name: format!("{} ({}, {})", a.name, a.measured_axis, a.depth_relation.as_str()),
            estimated_dimension_mm: a.known_dimension_cm * 10.0,
        })
        .collect();

    let h_cam_mm = (optics.estimated_camera_height_cm * 10.0).clamp(50.0, 25_000.0);
    let pitch_deg = autoscale.pitch_down_deg.clamp(-15.0, 85.0);

    VlmSceneInference {
        target_description: raw.target_description,
        target_classes,
        coco_class_id: raw.coco_class_id.or(detected_class_id),
        estimated_target_width_mm: autoscale.width_mm,
        target_width_confidence: autoscale.scale_confidence,
        scene_type: raw.scene_type,
        ground_surface: raw.ground_surface,
        camera_perspective: raw.camera_perspective,
        estimated_camera_height_mm: h_cam_mm,
        estimated_pitch_deg: pitch_deg,
        estimated_hfov_deg: autoscale.hfov_deg,
        reference_objects,
        schema_version: 2,
        anchors: raw.anchors,
        target_metric: Some(target_metric),
        optics: Some(optics),
        autoscale: Some(autoscale),
        geocalib,
        keyframes_used,
        scale_reasoning: raw.scale_reasoning,
    }
}

// Video dosyasından tam VLM v2 + Görsel Çapa + AutoScale çıkarımı (önerilen ana giriş noktası)
pub fn infer_scene_from_video_v2(
    video_path: &Path,
    target_class_hint: Option<&str>,
) -> Result<VlmSceneInference, Box<dyn std::error::Error>> {
    let packet = build_vlm_visual_packet(video_path, target_class_hint)?;
    let prompt = build_vlm_v2_prompt(
        target_class_hint,
        &packet.image_descriptions,
        packet.detected_target_bbox_1000,
        packet.primary_width,
        packet.primary_height,
    );
    let json_val = ask_qwen_multi(&prompt, &packet.images_b64)?;
    let raw: RawVlmV2Response = serde_json::from_value(json_val)
        .map_err(|e| format!("VLM v2 sahne çıktısı beklenen şemaya uymadı: {e}"))?;
    Ok(finalize_vlm_v2_response(
        raw,
        packet.primary_width,
        packet.primary_height,
        packet.detected_target_bbox_1000,
        packet.detected_class_id,
        packet.keyframes_used,
        packet.metadata_hfov_deg,
        packet.geocalib,
    ))
}

// Tek görsel (base64 veya dosya yolu) üzerinden VLM v2 + AutoScale çıkarımı
#[allow(dead_code)]
pub fn infer_scene_with_vlm_hint(
    image_base64_or_path: &str,
    target_class_hint: Option<&str>,
) -> Result<VlmSceneInference, Box<dyn std::error::Error>> {
    let prompt = build_vlm_v2_prompt(target_class_hint, &[], None, 1920, 1080);
    let json_val = ask_qwen(&prompt, image_base64_or_path)?;
    let raw: RawVlmV2Response = serde_json::from_value(json_val)
        .map_err(|e| format!("VLM v2 sahne çıktısı beklenen şemaya uymadı: {e}"))?;
    Ok(finalize_vlm_v2_response(raw, 1920, 1080, None, None, 1, None, None))
}

// Varsayılan ipuçsuz VLM sahne çıkarımı (mevcut çağrılarla geriye dönük uyumlu)
#[allow(dead_code)]
pub fn infer_scene_with_vlm(
    image_base64_or_path: &str,
) -> Result<VlmSceneInference, Box<dyn std::error::Error>> {
    infer_scene_with_vlm_hint(image_base64_or_path, None)
}

// Çoklu-çağrı VLM çıkarımlarını (örn. sabit kamera kurulumunda K=3..5 farklı klip/kare)
// aykırı değerlere dayanıklı medyan ile birleştirir (gerçek Rust kamera-kurulum konsensüsü!)
#[allow(dead_code)]
pub fn aggregate_vlm_consensus(inferences: &[VlmSceneInference]) -> Option<VlmSceneInference> {
    if inferences.is_empty() {
        return None;
    }
    if inferences.len() == 1 {
        return Some(inferences[0].clone());
    }
    fn median(vals: &mut [f64]) -> f64 {
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let m = vals.len() / 2;
        if vals.len() % 2 == 1 {
            vals[m]
        } else {
            0.5 * (vals[m - 1] + vals[m])
        }
    }

    let mut widths: Vec<f64> = inferences.iter().map(|x| x.estimated_target_width_mm).collect();
    let mut hfovs: Vec<f64> = inferences.iter().map(|x| x.estimated_hfov_deg).collect();
    let mut hcams: Vec<f64> = inferences.iter().map(|x| x.estimated_camera_height_mm).collect();
    let mut pitches: Vec<f64> = inferences.iter().map(|x| x.estimated_pitch_deg).collect();
    let mut confs: Vec<f64> = inferences.iter().map(|x| x.target_width_confidence).collect();

    let med_w = median(&mut widths);
    let med_h = median(&mut hfovs);
    let med_hcam = median(&mut hcams);
    let med_pitch = median(&mut pitches);
    let med_conf = median(&mut confs);

    // En yüksek güven skorlu temsili kaydı taban alıp sayısal parametreleri konsensüs medyanıyla güncelle
    let mut base = inferences
        .iter()
        .max_by(|a, b| {
            a.target_width_confidence
                .partial_cmp(&b.target_width_confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap()
        .clone();

    base.estimated_target_width_mm = med_w;
    base.estimated_hfov_deg = med_h;
    base.estimated_camera_height_mm = med_hcam;
    base.estimated_pitch_deg = med_pitch;
    base.target_width_confidence = med_conf;
    base.keyframes_used = inferences.iter().map(|x| x.keyframes_used.max(1)).sum();
    if let Some(ref mut auto) = base.autoscale {
        auto.width_mm = med_w;
        auto.hfov_deg = med_h;
        auto.scale_confidence = med_conf;
    }
    Some(base)
}

// Disk önbellekli (reproducible) VLM sahne çıkarımı: (VlmSceneInference, vlm_latency_ms, from_cache) döner
#[derive(Debug, Clone, Serialize, Deserialize)]
#[allow(dead_code)]
struct CachedVlmEntry {
    inference: VlmSceneInference,
    vlm_latency_ms: f64,
}

// Bir video için tek seferlik (t=0) VLM v2 + AutoScale çıkarımını önbellekli çalıştırır ve gecikmesini (ms) ölçer
#[allow(dead_code)]
pub fn infer_scene_with_vlm_cached(
    video_path: &Path,
    cache_dir: &Path,
    cache_key: &str,
    target_class_hint: Option<&str>,
) -> Result<(VlmSceneInference, f64, bool), Box<dyn std::error::Error>> {
    fs::create_dir_all(cache_dir)?;
    let safe_key: String = cache_key
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    // v2 önbelleği: eski v1 önbellekleriyle çakışmaz; eski dizin gösterilirse v1'i de okuyabilir
    let cache_path_v2 = cache_dir.join(format!("{}.vlm_v2.json", safe_key));
    let cache_path_v1 = cache_dir.join(format!("{}.vlm.json", safe_key));
    if cache_path_v2.exists() {
        if let Ok(raw) = fs::read_to_string(&cache_path_v2) {
            if let Ok(entry) = serde_json::from_str::<CachedVlmEntry>(&raw) {
                return Ok((entry.inference, entry.vlm_latency_ms, true));
            }
        }
    } else if cache_path_v1.exists() && std::env::var("FORCE_VLM_V2").is_err() {
        // Eski v1 önbellek klasörü özellikle verilmişse (reproducibility), onu bozma
        if let Ok(raw) = fs::read_to_string(&cache_path_v1) {
            if let Ok(entry) = serde_json::from_str::<CachedVlmEntry>(&raw) {
                return Ok((entry.inference, entry.vlm_latency_ms, true));
            }
        }
    }

    let t0 = Instant::now();
    let inference = infer_scene_from_video_v2(video_path, target_class_hint)?;
    let vlm_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let entry = CachedVlmEntry {
        inference: inference.clone(),
        vlm_latency_ms,
    };
    let _ = fs::write(&cache_path_v2, serde_json::to_string_pretty(&entry)?);
    Ok((inference, vlm_latency_ms, false))
}

// JSON girdisindeki prompt ve görsel parametreleriyle ask_qwen fonksiyonunu çağırır
#[allow(dead_code)]
pub fn ask_qwen_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    ask_qwen(
        input["prompt"].as_str().unwrap_or(""),
        input["image"].as_str().unwrap_or(""),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vlm_v2_json_parse_and_autoscale_integration() {
        let sample = json!({
            "target_description": "Small white table tennis ball rolling on carpet",
            "target_classes": ["ball"],
            "coco_class_id": 32,
            "scene_type": "indoor_floor",
            "ground_surface": "carpet",
            "camera_perspective": "high_angle_downward",
            "anchors": [
                {
                    "name": "A4 paper sheet",
                    "bbox_1000": [100, 400, 310, 700],
                    "measured_axis": "width",
                    "known_dimension_cm": 21.0,
                    "uncertainty_pct": 4.0,
                    "depth_relation": "same_plane"
                }
            ],
            "target_metric": {
                "target_bbox_1000": [500, 500, 540, 560],
                "body_segment": "ball",
                "direct_width_cm": 18.0,
                "body_only_width_cm": null,
                "includes_mirrors": null,
                "width_sigma_pct": 45.0,
                "best_anchor_name": "A4 paper sheet",
                "target_to_anchor_ratio": 0.19
            },
            "optics": {
                "lens_distortion": "none",
                "camera_class": "smartphone",
                "estimated_hfov_deg": 66.0,
                "hfov_sigma_deg": 6.0,
                "estimated_camera_height_cm": 11.0,
                "estimated_pitch_deg": 60.0
            }
        });

        let raw: RawVlmV2Response = serde_json::from_value(sample).unwrap();
        let inf = finalize_vlm_v2_response(raw, 1000, 1000, None, None, 2, None, None);
        assert_eq!(inf.schema_version, 2);
        assert!(inf.autoscale.is_some());
        // Çapa 21cm / 210px = 0.1 cm/px -> 40px top = 40mm!
        assert!(
            (inf.estimated_target_width_mm - 40.0).abs() < 12.0,
            "AutoScale ~40mm civarına çekmeliydi, bulunan: {:.1}mm",
            inf.estimated_target_width_mm
        );
        let cfg = inf.to_scene_config();
        assert!((cfg.ball_diameter_mm.value - inf.estimated_target_width_mm).abs() < 1e-6);
    }

    #[test]
    fn test_vlm_consensus_median_rejects_hfov_outlier() {
        let mk = |hfov: f64, w: f64| VlmSceneInference {
            target_description: "car".to_string(),
            target_classes: vec!["car".to_string()],
            coco_class_id: Some(2),
            estimated_target_width_mm: w,
            target_width_confidence: 0.8,
            scene_type: "rural_road".to_string(),
            ground_surface: "asphalt".to_string(),
            camera_perspective: "roadside_tripod".to_string(),
            estimated_camera_height_mm: 1300.0,
            estimated_pitch_deg: 5.0,
            estimated_hfov_deg: hfov,
            reference_objects: vec![],
            schema_version: 2,
            anchors: vec![],
            target_metric: None,
            optics: None,
            autoscale: None,
            geocalib: None,
            keyframes_used: 2,
            scale_reasoning: String::new(),
        };
        let list = vec![
            mk(65.0, 2040.0),
            mk(68.0, 2060.0),
            mk(95.0, 2050.0), // uç outlier!
            mk(66.0, 2030.0),
            mk(67.0, 2055.0),
        ];
        let agg = aggregate_vlm_consensus(&list).unwrap();
        assert!((agg.estimated_hfov_deg - 67.0).abs() < 1e-6);
        assert!((agg.estimated_target_width_mm - 2050.0).abs() < 1e-6);
        assert_eq!(agg.keyframes_used, 10);
    }

    #[test]
    fn test_coordinate_grid_overlay_preserves_dimensions() {
        let img = RgbImage::from_pixel(1920, 1080, Rgb([40, 40, 40]));
        let out = annotate_frame_with_coordinate_grid(&img, Some([800, 400, 200, 150]), 1024);
        assert_eq!(out.width(), 1024);
        assert_eq!(out.height(), 576);
    }
}
