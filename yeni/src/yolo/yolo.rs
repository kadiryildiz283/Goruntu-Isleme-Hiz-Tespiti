// Girdi: image_url (&str), yolo26s.onnx, metrics.json
// Çıktı: Result<Value, Box<dyn std::error::Error>> (tespit metrikleri JSON) ve images/detected_ball.jpeg

use crate::helper::ask_qwen::resolve_path;
use image::Rgb;
use serde_json::{json, Value};
use std::{fs, path::Path};
use tract_onnx::prelude::*;

// Karakterlerin 3x5 piksel bitmap glif karşılığını döner
fn glyph(c: char) -> u16 {
    match c {
        '0' => 0b111_101_101_101_111,
        '1' => 0b010_110_010_010_111,
        '2' => 0b111_001_111_100_111,
        '3' => 0b111_001_111_001_111,
        '4' => 0b101_101_111_001_001,
        '5' => 0b111_100_111_001_111,
        '6' => 0b111_100_111_101_111,
        '7' => 0b111_001_001_001_001,
        '8' => 0b111_101_111_101_111,
        '9' => 0b111_101_111_001_111,
        '.' => 0b000_000_000_000_010,
        ':' => 0b000_010_000_010_000,
        'b' | 'B' => 0b100_100_111_101_111,
        'a' | 'A' => 0b010_101_111_101_101,
        'l' | 'L' => 0b100_100_100_100_111,
        _ => 0,
    }
}

// Görsel üzerine verilen ölçek ve renkte piksel tabanlı metin çizer
fn draw_text(img: &mut image::RgbImage, start_x: u32, start_y: u32, text: &str, scale: u32, color: Rgb<u8>) {
    let (img_w, img_h) = img.dimensions();
    let mut curr_x = start_x;
    for c in text.chars() {
        let bits = glyph(c);
        for row in 0..5 {
            for col in 0..3 {
                if (bits >> (14 - (row * 3 + col))) & 1 == 1 {
                    for dy in 0..scale {
                        for dx in 0..scale {
                            let px = curr_x + col * scale + dx;
                            let py = start_y + row * scale + dy;
                            if px < img_w && py < img_h {
                                img.put_pixel(px, py, color);
                            }
                        }
                    }
                }
            }
        }
        curr_x += 4 * scale;
    }
}

pub type YoloModel = std::sync::Arc<tract_onnx::prelude::TypedRunnableModel>;

// ONNX modelini diskten bir defa belleğe yükleyip süreç boyunca önbellekte (OnceLock) tutar
pub fn load_yolo_model(model_path: &Path) -> Result<YoloModel, Box<dyn std::error::Error>> {
    static CACHED_MODEL: std::sync::OnceLock<(std::path::PathBuf, YoloModel)> = std::sync::OnceLock::new();
    if let Some((cached_path, cached_model)) = CACHED_MODEL.get() {
        if cached_path == model_path {
            return Ok(cached_model.clone());
        }
    }
    let model = tract_onnx::onnx()
        .model_for_path(model_path)?
        .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, 640, 640)))?
        .into_optimized()?
        .into_runnable()?;
    let _ = CACHED_MODEL.set((model_path.to_path_buf(), model.clone()));
    Ok(model)
}

// Görseli en-boy oranını koruyarak hedef boyuta gri dolguyla (letterbox) yerleştirir
pub fn letterbox(
    img: &image::RgbImage,
    target_w: u32,
    target_h: u32,
) -> (image::RgbImage, f32, f32, f32) {
    let (img_w, img_h) = img.dimensions();
    let scale = (target_w as f32 / img_w as f32).min(target_h as f32 / img_h as f32);
    let new_w = ((img_w as f32 * scale).round() as u32).max(1);
    let new_h = ((img_h as f32 * scale).round() as u32).max(1);

    let pad_x = ((target_w - new_w) as f32 / 2.0).floor();
    let pad_y = ((target_h - new_h) as f32 / 2.0).floor();

    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Triangle);
    let mut canvas = image::RgbImage::from_pixel(target_w, target_h, Rgb([114, 114, 114]));

    image::imageops::overlay(&mut canvas, &resized, pad_x as i64, pad_y as i64);

    (canvas, scale, pad_x, pad_y)
}

// İki sınırlayıcı kutu arasındaki Kesişim / Birleşim (IoU) oranını hesaplar
pub fn compute_iou(b1: &[u32; 4], b2: &[u32; 4]) -> f64 {
    let x1 = b1[0].max(b2[0]);
    let y1 = b1[1].max(b2[1]);
    let x2 = (b1[0] + b1[2]).min(b2[0] + b2[2]);
    let y2 = (b1[1] + b1[3]).min(b2[1] + b2[3]);
    if x2 <= x1 || y2 <= y1 {
        return 0.0;
    }
    let inter = ((x2 - x1) * (y2 - y1)) as f64;
    let area1 = (b1[2] * b1[3]) as f64;
    let area2 = (b2[2] * b2[3]) as f64;
    let union = area1 + area2 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

// Yüklenmiş model ile tek bir görüntü üzerindeki TÜM hedef sınıf tespitlerini döner (NMS uygulanmış)
pub fn infer_frame_all(
    model: &YoloModel,
    img: &image::RgbImage,
    threshold: f32,
    target_classes: &[u32],
) -> Result<Vec<(f64, [u32; 4], u32)>, Box<dyn std::error::Error>> {
    let (img_w, img_h) = img.dimensions();
    if img_w == 0 || img_h == 0 || !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err("Görüntü boyutları veya güven eşiği geçersiz".into());
    }
    let (letterboxed, scale, pad_x, pad_y) = letterbox(img, 640, 640);

    let classes: &[u32] = if target_classes.is_empty() {
        &[32] // Varsayılan: ball (COCO 32)
    } else {
        target_classes
    };

    let mut input_data = vec![0.0f32; 3 * 640 * 640];
    let plane = 640 * 640;
    let raw = letterboxed.as_raw();
    for (idx, px) in raw.chunks_exact(3).enumerate() {
        input_data[idx] = px[0] as f32 * (1.0 / 255.0);
        input_data[plane + idx] = px[1] as f32 * (1.0 / 255.0);
        input_data[2 * plane + idx] = px[2] as f32 * (1.0 / 255.0);
    }

    let tensor = Tensor::from(tract_ndarray::Array4::from_shape_vec((1, 3, 640, 640), input_data)?);
    let result = model.run(tvec!(tensor.into()))?;
    let output = result[0].to_plain_array_view::<f32>()?;
    let shape = output.shape();

    let (channels_first, end_to_end, count) = match shape {
        [1, n, 6] => (false, true, *n),
        [1, 84, n] => (true, false, *n),
        [1, n, 84] => (false, false, *n),
        _ => return Err(format!(
            "Desteklenmeyen ONNX çıktı şekli: {shape:?}; [1,N,6], [1,84,N] veya [1,N,84] bekleniyor"
        ).into()),
    };

    let mut raw_candidates: Vec<(f32, [u32; 4], u32)> = Vec::new();

    for i in 0..count {
        let get_val = |ch: usize| -> f32 {
            if channels_first { output[[0, ch, i]] } else { output[[0, i, ch]] }
        };

        let (score, detected_class) = if end_to_end {
            let class_id = get_val(5).round() as u32;
            if !classes.contains(&class_id) {
                continue;
            }
            (get_val(4), class_id)
        } else {
            let mut max_s = 0.0f32;
            let mut max_c = classes[0];
            for &cls in classes {
                let s = get_val(4 + cls as usize);
                if s > max_s {
                    max_s = s;
                    max_c = cls;
                }
            }
            (max_s, max_c)
        };

        if !score.is_finite() || score < threshold || score > 1.0 {
            continue;
        }

        let [a, b, c, d] = [get_val(0), get_val(1), get_val(2), get_val(3)];
        if ![a, b, c, d].iter().all(|v| v.is_finite()) {
            continue;
        }
        let [left, top, right, bottom] = if end_to_end {
            [a, b, c, d]
        } else {
            [a - c / 2.0, b - d / 2.0, a + c / 2.0, b + d / 2.0]
        };
        if right <= left || bottom <= top {
            continue;
        }

        // Letterbox dolgusu ve ölçeğini geri alarak orijinal piksel koordinatlarına dönüştür
        let orig_left = ((left - pad_x) / scale).clamp(0.0, img_w as f32);
        let orig_top = ((top - pad_y) / scale).clamp(0.0, img_h as f32);
        let orig_right = ((right - pad_x) / scale).clamp(0.0, img_w as f32);
        let orig_bottom = ((bottom - pad_y) / scale).clamp(0.0, img_h as f32);

        let x1 = orig_left.floor() as u32;
        let y1 = orig_top.floor() as u32;
        let x2 = orig_right.ceil() as u32;
        let y2 = orig_bottom.ceil() as u32;
        if x2 <= x1 || y2 <= y1 {
            continue;
        }
        raw_candidates.push((score, [x1, y1, x2 - x1, y2 - y1], detected_class));
    }

    // Güven skoruna göre büyükten küçüğe sırala
    raw_candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    // NMS ile örtüşen kutuları bastır (IoU > 0.45)
    let mut nms_results: Vec<(f64, [u32; 4], u32)> = Vec::new();
    for (score, bbox, class_id) in raw_candidates {
        let mut suppress = false;
        for (_, existing_bbox, _) in &nms_results {
            if compute_iou(&bbox, existing_bbox) > 0.45 {
                suppress = true;
                break;
            }
        }
        if !suppress {
            nms_results.push((score as f64, bbox, class_id));
        }
    }

    Ok(nms_results)
}

// Yüklenmiş model ile tek bir görüntü üzerinde en yüksek güvenli hedef sınıfın çıkarımını yapar
pub fn infer_frame(
    model: &YoloModel,
    img: &image::RgbImage,
    threshold: f32,
    target_classes: &[u32],
) -> Result<Option<(f64, [u32; 4], u32)>, Box<dyn std::error::Error>> {
    let all = infer_frame_all(model, img, threshold, target_classes)?;
    Ok(all.into_iter().next())
}

// Görsel üzerine tespit kutusu ve etiketini çizer
pub fn draw_bbox(img: &mut image::RgbImage, conf: f64, [x, y, w, h]: [u32; 4], class_name: &str) {
    let (img_w, img_h) = img.dimensions();
    let color = if conf >= 0.5 { Rgb([0, 255, 0]) } else { Rgb([255, 0, 0]) };

    let scale = ((img_h as f64) / 360.0).round().clamp(2.0, 4.0) as u32;
    let thickness = (scale + 1).min(6);
    let (right, bottom) = (x + w - 1, y + h - 1);
    for t in 0..thickness.min(w).min(h) {
        for px in x..=right {
            img.put_pixel(px, y + t, color);
            img.put_pixel(px, bottom - t, color);
        }
        for py in y..=bottom {
            img.put_pixel(x + t, py, color);
            img.put_pixel(right - t, py, color);
        }
    }

    let label = format!("{}: {:.2}", class_name, conf);
    let text_w = label.len() as u32 * 4 * scale;
    let text_h = 5 * scale;
    let banner_y = if y >= text_h + 6 { y - text_h - 6 } else { y + thickness };
    let banner_x = x;

    for by in banner_y..=(banner_y + text_h + 4).min(img_h - 1) {
        for bx in banner_x..=(banner_x + text_w + 4).min(img_w - 1) {
            img.put_pixel(bx, by, color);
        }
    }
    draw_text(img, banner_x + 2, banner_y + 2, &label, scale, Rgb([0, 0, 0]));
}

// yolo26s.onnx modelini çalıştırarak en yüksek skorlu top tespitini ve koordinatlarını döner
#[allow(dead_code)]
fn infer_yolo_onnx(model_path: &Path, img: &image::RgbImage, threshold: f32) -> Result<(f64, [u32; 4]), Box<dyn std::error::Error>> {
    let model = load_yolo_model(model_path)?;
    match infer_frame(&model, img, threshold, &[32])? {
        Some((conf, bbox, _)) => Ok((conf, bbox)),
        None => Err("Model ile tespit edilen nesne bulunamadı".into()),
    }
}


// Görseldeki topu yolo26s.onnx ile tespit edip sınırlayıcı kutu ve etiket çizerek dosyaya kaydeder
#[allow(dead_code)]
pub fn detect_ball(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let metrics_file = resolve_path("metrics.json");
    let mut metrics: Value = fs::read_to_string(&metrics_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    let mut res = process_yolo(metrics.clone(), image_url, "yolo26s");

    let src = resolve_path(image_url);
    let out_dir = {
        let p = resolve_path("images");
        if p.is_dir() { p } else {
            let p2 = resolve_path("imagres");
            if p2.is_dir() { p2 } else {
                let d = Path::new(env!("CARGO_MANIFEST_DIR")).join("images");
                fs::create_dir_all(&d)?;
                d
            }
        }
    };

    let target = out_dir.join("detected_ball.jpeg");
    let mut img = image::open(&src)?.to_rgb8();

    let model_path = resolve_path("yolo26s.onnx");
    let threshold = metrics.get("conf").and_then(Value::as_f64).unwrap_or(0.25);
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err("conf değeri 0 ile 1 arasında olmalı".into());
    }
    let (conf, [x, y, w, h]) = infer_yolo_onnx(&model_path, &img, threshold as f32)?;

    draw_bbox(&mut img, conf, [x, y, w, h], "ball");

    img.save(&target)?;

    if let Some(map) = metrics.as_object_mut() {
        map.insert("confidence".into(), json!(conf));
        map.insert("bbox".into(), json!([x, y, w, h]));
        map.insert("model".into(), json!("yolo26s.onnx"));
        if let Ok(json_str) = serde_json::to_string_pretty(&metrics) {
            let _ = fs::write(&metrics_file, json_str);
        }
    }

    if let Value::Object(ref mut map) = res {
        map.insert("target".into(), json!("ball"));
        map.insert("confidence".into(), json!(conf));
        map.insert("bbox".into(), json!([x, y, w, h]));
        map.insert("model".into(), json!("yolo26s.onnx"));
        map.insert("color".into(), json!(if conf >= 0.5 { "green" } else { "red" }));
        map.insert("saved_path".into(), json!(target.to_string_lossy()));
    }

    Ok(res)
}

// Metrik JSON nesnesine görsel yolunu ve YOLO sürüm bilgisini ekler
#[allow(dead_code)]
pub fn process_yolo(mut metrics: Value, image_url: &str, yolo_v: &str) -> Value {
    if let Value::Object(ref mut map) = metrics {
        map.insert("image_url".into(), json!(image_url));
        map.insert("yolo_version".into(), json!(yolo_v));
        metrics
    } else {
        json!({
            "metrics": metrics,
            "image_url": image_url,
            "yolo_version": yolo_v
        })
    }
}

// YOLO tespit sürecini başlatan yardımcı fonksiyon
#[allow(dead_code)]
pub fn detect(metrics: Value, image_url: &str, yolo_v: &str) -> Value {
    process_yolo(metrics, image_url, yolo_v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_letterbox_wide_proportions() {
        // 1600x900 geniş görsel testi (16:9)
        let img = image::RgbImage::new(1600, 900);
        let (canvas, scale, pad_x, pad_y) = letterbox(&img, 640, 640);

        assert_eq!(canvas.dimensions(), (640, 640));
        assert!((scale - 0.4).abs() < 1e-4);
        assert_eq!(pad_x, 0.0);
        assert_eq!(pad_y, 140.0);

        // Dolgu alanının 114 gri değerinde olduğunu doğrula
        let top_pad_pixel = canvas.get_pixel(320, 50);
        assert_eq!(*top_pad_pixel, Rgb([114, 114, 114]));
    }

    #[test]
    fn test_letterbox_tall_proportions() {
        // 900x1600 dikey görsel testi (9:16)
        let img = image::RgbImage::new(900, 1600);
        let (canvas, scale, pad_x, pad_y) = letterbox(&img, 640, 640);

        assert_eq!(canvas.dimensions(), (640, 640));
        assert!((scale - 0.4).abs() < 1e-4);
        assert_eq!(pad_x, 140.0);
        assert_eq!(pad_y, 0.0);

        // Sol dolgu alanının 114 gri değerinde olduğunu doğrula
        let left_pad_pixel = canvas.get_pixel(50, 320);
        assert_eq!(*left_pad_pixel, Rgb([114, 114, 114]));
    }

    #[test]
    fn test_compute_iou() {
        let b1 = [100, 100, 50, 50]; // Alan = 2500
        let b2 = [125, 100, 50, 50]; // Kesişim = 25 * 50 = 1250, Birleşim = 2500 + 2500 - 1250 = 3750 -> IoU = 1/3
        let iou = compute_iou(&b1, &b2);
        assert!((iou - (1.0 / 3.0)).abs() < 1e-4);

        // Sıfır kesişim
        let b3 = [200, 200, 50, 50];
        assert_eq!(compute_iou(&b1, &b3), 0.0);

        // Birebir aynı kutu
        assert!((compute_iou(&b1, &b1) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_infer_eufy_pass() {
        let sample_path = Path::new("/home/kadir/.gemini/antigravity-cli/brain/44795d87-e25e-46c2-9351-32f75b9490bd/eufy_pass.jpeg");
        if !sample_path.exists() {
            return;
        }
        let model_path = Path::new("src/yolo26s.onnx");
        if !model_path.exists() {
            return;
        }
        let model = load_yolo_model(&model_path).unwrap();
        let img = image::open(sample_path).unwrap().to_rgb8();
        let results = infer_frame_all(&model, &img, 0.25, &[2, 5, 7]).unwrap();
        println!("test_infer_eufy_pass tespit sayısı: {}", results.len());
        for (i, (conf, bbox, cls)) in results.iter().enumerate() {
            println!("  [{}] cls={}, conf={:.3}, bbox={:?}, cx={}, cy={}", i, cls, conf, bbox, bbox[0] + bbox[2]/2, bbox[1] + bbox[3]/2);
        }
        assert!(!results.is_empty(), "En az bir araç tespit edilmeli");
    }
}
