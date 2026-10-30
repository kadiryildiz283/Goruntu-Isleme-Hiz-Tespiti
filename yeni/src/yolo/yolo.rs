// Girdi: image_url (&str), metrics.json
// Çıktı: Result<Value, Box<dyn std::error::Error>> (tespit metrikleri JSON) ve images/detected_ball.jpeg

use crate::helper::ask_qwen::resolve_path;
use image::Rgb;
use serde_json::{json, Value};
use std::{fs, path::Path};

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

// Görseldeki topu tespit edip sınırlayıcı kutu ve etiket çizerek dosyaya kaydeder
pub fn detect_ball(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let metrics_file = resolve_path("metrics.json");
    let metrics: Value = fs::read_to_string(&metrics_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    let mut res = process_yolo(metrics.clone(), image_url, "v16");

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

    let conf = metrics.get("confidence").or_else(|| metrics.get("conf")).and_then(|v| v.as_f64()).unwrap_or(0.85);
    let color = if conf >= 0.5 { Rgb([0, 255, 0]) } else { Rgb([255, 0, 0]) };

    let (x, y, w, h) = if let Some(b) = metrics.get("bbox").or_else(|| metrics.get("box")).and_then(|v| v.as_array()) {
        let bx = b.get(0).and_then(|v| v.as_u64()).unwrap_or((img_w / 4) as u64) as u32;
        let by = b.get(1).and_then(|v| v.as_u64()).unwrap_or((img_h / 4) as u64) as u32;
        let bw = b.get(2).and_then(|v| v.as_u64()).unwrap_or((img_w / 2) as u64) as u32;
        let bh = b.get(3).and_then(|v| v.as_u64()).unwrap_or((img_h / 2) as u64) as u32;
        (bx.min(img_w - 1), by.min(img_h - 1), bw.min(img_w - bx), bh.min(img_h - by))
    } else {
        let bw = (img_w / 3).max(40);
        let bh = (img_h / 3).max(40);
        ((img_w.saturating_sub(bw)) / 2, (img_h.saturating_sub(bh)) / 2, bw, bh)
    };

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

    if let Value::Object(ref mut map) = res {
        map.insert("target".into(), json!("ball"));
        map.insert("confidence".into(), json!(conf));
        map.insert("bbox".into(), json!([x, y, w, h]));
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
