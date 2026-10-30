use image::{Rgb, RgbImage};

/// YOLO tespiti sonucu
#[derive(Debug, Clone)]
pub struct Detection {
    pub class_name: String,
    pub confidence: f32,
    pub x1: u32,
    pub y1: u32,
    pub x2: u32,
    pub y2: u32,
}

/// Resimdeki nesneleri YOLO ile tespit eder ve kare içine alınmış görüntüyü döndürür.
///
/// # Args
/// * `image_path` - Girdi resminin yolu
/// * `model_path` - YOLO ONNX model dosyasının yolu
///
/// # Returns
/// * `Result<RgbImage, Box<dyn std::error::Error>>` - Kare içine alınmış görüntü
pub fn detect_and_box(image_path: &str, model_path: &str) -> Result<RgbImage, Box<dyn std::error::Error>> {
    let mut img = image::open(image_path)?.to_rgb8();
    let detections = yolo_infer(&img, model_path)?;

    for det in &detections {
        draw_bbox(&mut img, det);
    }

    Ok(img)
}

/// YOLO ONNX modeli ile inference yapar ve tespitleri döndürür.
fn yolo_infer(img: &RgbImage, model_path: &str) -> Result<Vec<Detection>, Box<dyn std::error::Error>> {
    let session = ort::Session::builder()?
        .commit_from_file(model_path)?;

    let (w, h) = (img.width() as f32, img.height() as f32);
    let input_size = 640f32;
    let scale = (input_size / w.max(h)).min(1.0);
    let new_w = (w * scale) as u32;
    let new_h = (h * scale) as u32;

    // Girdi tensori hazırla: [1, 3, 640, 640] normalize
    let mut input = vec![0.0f32; 1 * 3 * 640 * 640];
    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Lanczos3);

    for (y, row) in resized.enumerate_rows() {
        for (x, pixel) in row.enumerate() {
            let px = (x as f32 / scale) as u32;
            let py = (y as f32 / scale) as u32;
            if px < 640 && py < 640 {
                let idx = |c: usize| c * 640 * 640 + py * 640 + px;
                input[idx(0)] = pixel[0] as f32 / 255.0;
                input[idx(1)] = pixel[1] as f32 / 255.0;
                input[idx(2)] = pixel[2] as f32 / 255.0;
            }
        }
    }

    let input_tensor = ort::Tensor::from_array([1, 3, 640, 640], input)?;
    let outputs = session.run(ort::inputs![input_tensor])?;

    // Çıktıyı parse et ve NMS uygula
    let raw = outputs[0].try_extract_raw::<f32>()?;
    let detections = postprocess(raw, scale, new_w, new_h, w, h);

    Ok(detections)
}

/// Ham YOLO çıktısını parse eder, NMS uygular ve orijinal koordinatlara çevirir.
fn postprocess(
    raw: &[f32],
    scale: f32,
    new_w: u32,
    new_h: u32,
    orig_w: f32,
    orig_h: f32,
) -> Vec<Detection> {
    let conf_threshold = 0.40f32;
    let iou_threshold = 0.45f32;
    let num_classes = 80; // COCO sınıfları

    let mut boxes: Vec<(f32, f32, f32, f32, f32, usize)> = Vec::new();

    for i in 0..raw.len() / (5 + num_classes) {
        let base = i * (5 + num_classes);
        let cx = raw[base];
        let cy = raw[base + 1];
        let bw = raw[base + 2];
        let bh = raw[base + 3];
        let obj_conf = raw[base + 4];

        let mut best_class = 0usize;
        let mut best_score = 0.0f32;
        for c in 0..num_classes {
            let score = raw[base + 5 + c] * obj_conf;
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }

        if best_score < conf_threshold {
            continue;
        }

        // Orta nokta + boyut -> köşe koordinatlarına çevir
        let x1 = ((cx - bw / 2.0) / scale) as u32;
        let y1 = ((cy - bh / 2.0) / scale) as u32;
        let x2 = ((cx + bw / 2.0) / scale) as u32;
        let y2 = ((cy + bh / 2.0) / scale) as u32;

        boxes.push((x1 as f32, y1 as f32, x2 as f32, y2 as f32, best_score, best_class));
    }

    // NMS
    let mut boxes = boxes;
    boxes.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    let mut kept: Vec<(f32, f32, f32, f32, f32, usize)> = Vec::new();

    for box in boxes {
        let mut suppress = false;
        for k in &kept {
            if k.5 == box.5 && iou(&box, k) > iou_threshold {
                suppress = true;
                break;
            }
        }
        if !suppress {
            kept.push(box);
        }
    }

    // Orijinal koordinatlara çevir ve sınırla
    let class_names = coco_class_names();
    kept
        .into_iter()
        .map(|(x1, y1, x2, y2, conf, cls)| Detection {
            class_name: class_names.get(cls).copied().unwrap_or("unknown").to_string(),
            confidence: conf,
            x1: x1 as u32,
            y1: y1 as u32,
            x2: x2.min(orig_w) as u32,
            y2: y2.min(orig_h) as u32,
        })
        .collect()
}

fn iou(a: &(f32, f32, f32, f32, f32, usize), b: &(f32, f32, f32, f32, f32, usize)) -> f32 {
    let x1 = a.0.max(b.0);
    let y1 = a.1.max(b.1);
    let x2 = a.2.min(b.2);
    let y2 = a.3.min(b.3);

    let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
    let area_a = (a.2 - a.0) * (a.3 - a.1);
    let area_b = (b.2 - b.0) * (b.3 - b.1);
    let union = area_a + area_b - inter;

    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Görüntüye kare (bounding box) çizer.
fn draw_bbox(img: &mut RgbImage, det: &Detection) {
    let (w, h) = (img.width(), img.height());
    let color = Rgb([0, 255, 0]);
    let thickness = 2u32;

    let x1 = det.x1.min(w.saturating_sub(1));
    let y1 = det.y1.min(h.saturating_sub(1));
    let x2 = det.x2.min(w.saturating_sub(1));
    let y2 = det.y2.min(h.saturating_sub(1));

    // Üst kenar
    for x in x1.saturating_sub(thickness)..=x2.saturating_add(thickness) {
        for t in 0..thickness {
            let y = y1.saturating_add(t);
            if x < w && y < h {
                *img.get_mut(x, y) = color;
            }
        }
    }
    // Alt kenar
    for x in x1.saturating_sub(thickness)..=x2.saturating_add(thickness) {
        for t in 0..thickness {
            let y = y2.saturating_sub(t);
            if x < w && y < h {
                *img.get_mut(x, y) = color;
            }
        }
    }
    // Sol kenar
    for y in y1.saturating_sub(thickness)..=y2.saturating_add(thickness) {
        for t in 0..thickness {
            let x = x1.saturating_add(t);
            if x < w && y < h {
                *img.get_mut(x, y) = color;
            }
        }
    }
    // Sağ kenar
    for y in y1.saturating_sub(thickness)..=y2.saturating_add(thickness) {
        for t in 0..thickness {
            let x = x2.saturating_sub(t);
            if x < w && y < h {
                *img.get_mut(x, y) = color;
            }
        }
    }
}

/// COCO 80 sınıf adları
fn coco_class_names() -> Vec<&'static str> {
    vec![
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
        "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
        "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
        "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
        "toothbrush",
    ]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image_path = args.get(1).cloned().unwrap_or_else(|| "test.jpg".to_string());
    let model_path = args.get(2).cloned().unwrap_or_else(|| "yolov8n.onnx".to_string());

    match detect_and_box(&image_path, &model_path) {
        Ok(annotated) => {
            let output_path = "output.jpg";
            annotated.save(output_path).expect("Çıktı kaydedilemedi");
            println!("Tespit tamamlandı: {}", output_path);
        }
        Err(e) => {
            eprintln!("Hata: {}", e);
            std::process::exit(1);
        }
    }
}
