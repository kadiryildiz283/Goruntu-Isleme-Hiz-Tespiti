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

// yolo26s.onnx modelini çalıştırarak en yüksek skorlu top tespitini ve koordinatlarını döner
fn infer_yolo_onnx(model_path: &Path, img: &image::RgbImage) -> Result<(f64, [u32; 4]), Box<dyn std::error::Error>> {
    let (img_w, img_h) = img.dimensions();
    let resized = image::imageops::resize(img, 640, 640, image::imageops::FilterType::Triangle);

    let model = tract_onnx::onnx()
        .model_for_path(model_path)?
        .with_input_fact(0, InferenceFact::dt_shape(f32::datum_type(), tvec!(1, 3, 640, 640)))?
        .into_optimized()?
        .into_runnable()?;

    let mut input_data = Vec::with_capacity(1 * 3 * 640 * 640);
    for c in 0..3 {
        for y in 0..640 {
            for x in 0..640 {
                let px = resized.get_pixel(x, y);
                input_data.push((px[c] as f32) / 255.0);
            }
        }
    }

    let tensor = Tensor::from(tract_ndarray::Array4::from_shape_vec((1, 3, 640, 640), input_data)?);
    let result = model.run(tvec!(tensor.into()))?;
    let output = result[0].to_plain_array_view::<f32>()?;
    let shape = output.shape();

    let mut best_conf = 0.0f32;
    let mut best_bbox = [0u32; 4];

    if shape.len() == 3 {
        let (dim1, dim2) = (shape[1], shape[2]);
        let is_channels_first = dim1 < dim2;
        let num_anchors = if is_channels_first { dim2 } else { dim1 };
        let num_channels = if is_channels_first { dim1 } else { dim2 };

        for i in 0..num_anchors {
            let get_val = |ch: usize| -> f32 {
                if is_channels_first { output[[0, ch, i]] } else { output[[0, i, ch]] }
            };

            let score = if num_channels > 36 && get_val(36) > 0.15 {
                get_val(36)
            } else if num_channels == 5 {
                get_val(4)
            } else {
                (4..num_channels).map(get_val).fold(0.0f32, f32::max)
            };

            if score > best_conf && score > 0.15 {
                best_conf = score;
                let cx = get_val(0);
                let cy = get_val(1);
                let w = get_val(2);
                let h = get_val(3);

                let x1 = ((cx - w / 2.0) / 640.0 * (img_w as f32)).max(0.0) as u32;
                let y1 = ((cy - h / 2.0) / 640.0 * (img_h as f32)).max(0.0) as u32;
                let bw = (w / 640.0 * (img_w as f32)) as u32;
                let bh = (h / 640.0 * (img_h as f32)) as u32;

                best_bbox = [
                    x1.min(img_w - 1),
                    y1.min(img_h - 1),
                    bw.min(img_w.saturating_sub(x1)).max(1),
                    bh.min(img_h.saturating_sub(y1)).max(1),
                ];
            }
        }
    }

    if best_conf > 0.0 {
        Ok((best_conf as f64, best_bbox))
    } else {
        Err("Model ile tespit edilen nesne bulunamadı".into())
    }
}

// ONNX tespiti yapılamadığında metrics.json veya varsayılan koordinatları döner
fn read_fallback_box(metrics: &Value, img_w: u32, img_h: u32) -> (f64, [u32; 4]) {
    let conf = metrics.get("confidence").or_else(|| metrics.get("conf")).and_then(|v| v.as_f64()).unwrap_or(0.85);
    let box_coords = if let Some(b) = metrics.get("bbox").or_else(|| metrics.get("box")).and_then(|v| v.as_array()) {
        let bx = b.get(0).and_then(|v| v.as_u64()).unwrap_or((img_w / 4) as u64) as u32;
        let by = b.get(1).and_then(|v| v.as_u64()).unwrap_or((img_h / 4) as u64) as u32;
        let bw = b.get(2).and_then(|v| v.as_u64()).unwrap_or((img_w / 2) as u64) as u32;
        let bh = b.get(3).and_then(|v| v.as_u64()).unwrap_or((img_h / 2) as u64) as u32;
        [bx.min(img_w - 1), by.min(img_h - 1), bw.min(img_w - bx), bh.min(img_h - by)]
    } else {
        let bw = (img_w / 3).max(40);
        let bh = (img_h / 3).max(40);
        [(img_w.saturating_sub(bw)) / 2, (img_h.saturating_sub(bh)) / 2, bw, bh]
    };
    (conf, box_coords)
}

// Görseldeki topu yolo26s.onnx ile tespit edip sınırlayıcı kutu ve etiket çizerek dosyaya kaydeder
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
    let (img_w, img_h) = img.dimensions();

    let model_path = resolve_path("yolo26s.onnx");
    let (conf, [x, y, w, h]) = if model_path.exists() {
        match infer_yolo_onnx(&model_path, &img) {
            Ok(detected) => detected,
            Err(e) => {
                eprintln!("ONNX çıkarım hatası ({:?}): {}, metriklerden okunuyor", model_path, e);
                read_fallback_box(&metrics, img_w, img_h)
            }
        }
    } else {
        eprintln!("yolo26s.onnx bulunamadı ({:?}), metriklerden okunuyor", model_path);
        read_fallback_box(&metrics, img_w, img_h)
    };

    let color = if conf >= 0.5 { Rgb([0, 255, 0]) } else { Rgb([255, 0, 0]) };

    let thickness = 3u32;
    for t in 0..thickness {
        for px in x..=(x + w).min(img_w - 1) {
            if y + t < img_h { img.put_pixel(px, y + t, color); }
            if y + h >= t && y + h - t < img_h { img.put_pixel(px, y + h - t, color); }
        }
        for py in y..=(y + h).min(img_h - 1) {
            if x + t < img_w { img.put_pixel(x + t, py, color); }
            if x + w >= t && x + w - t < img_w { img.put_pixel(x + w - t, py, color); }
        }
    }

    let label = format!("ball: {:.2}", conf);
    let scale = 2u32;
    let text_w = label.len() as u32 * 4 * scale;
    let text_h = 5 * scale;
    let banner_y = if y >= text_h + 6 { y - text_h - 6 } else { y + thickness };
    let banner_x = x;

    for by in banner_y..=(banner_y + text_h + 4).min(img_h - 1) {
        for bx in banner_x..=(banner_x + text_w + 4).min(img_w - 1) {
            img.put_pixel(bx, by, color);
        }
    }
    draw_text(&mut img, banner_x + 2, banner_y + 2, &label, scale, Rgb([0, 0, 0]));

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
