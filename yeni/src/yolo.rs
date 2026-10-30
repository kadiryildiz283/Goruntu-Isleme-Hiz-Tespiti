use image::{Rgb, RgbImage};

const INPUT_SIZE: usize = 960;
const CONF_THRESHOLD: f32 = 0.15;
const IOU_THRESHOLD: f32 = 0.45;
const NUM_CLASSES: usize = 80;
const TARGET_CLASS: usize = 32; // classes=32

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

    let (orig_w, orig_h) = (img.width(), img.height());
    let input_size_f = INPUT_SIZE as f32;

    // Letterbox: ölçekle + kare padding ekle (ultralytics yöntemi)
    let scale = (input_size_f / orig_w.max(orig_h) as f32).min(1.0);
    let new_w = (orig_w as f32 * scale).round() as u32;
    let new_h = (orig_h as f32 * scale).round() as u32;

    let resized = image::imageops::resize(img, new_w, new_h, image::imageops::FilterType::Lanczos3);

    let pad_x = (INPUT_SIZE as u32 - new_w) / 2;
    let pad_y = (INPUT_SIZE as u32 - new_h) / 2;

    // Girdi tensori hazırla: [1, 3, 960, 960] padding rengi = 114 (ultralytics varsayılanı)
    let mut input = vec![114.0f32 / 255.0; 1 * 3 * INPUT_SIZE * INPUT_SIZE];

    for (y, row) in resized.enumerate_rows() {
        for (x, pixel) in row.enumerate() {
            let lx = x + pad_x as usize;
            let ly = y + pad_y as usize;
            if lx < INPUT_SIZE && ly < INPUT_SIZE {
                let idx = |c: usize| c * INPUT_SIZE * INPUT_SIZE + ly * INPUT_SIZE + lx;
                input[idx(0)] = pixel[0] as f32 / 255.0;
                input[idx(1)] = pixel[1] as f32 / 255.0;
                input[idx(2)] = pixel[2] as f32 / 255.0;
            }
        }
    }

    let input_tensor = ort::Tensor::from_array([1, 3, INPUT_SIZE, INPUT_SIZE], input)?;
    let outputs = session.run(ort::inputs![input_tensor])?;

    // Çıktıyı parse et ve NMS uygula
    let raw = outputs[0].try_extract_raw::<f32>()?;
    let detections = postprocess(raw, scale, pad_x as f32, pad_y as f32, orig_w as f32, orig_h as f32);

    Ok(detections)
}

/// Ham YOLO çıktısını parse eder, NMS uygular ve orijinal koordinatlara çevirir.
fn postprocess(
    raw: &[f32],
    scale: f32,
    pad_x: f32,
    pad_y: f32,
    orig_w: f32,
    orig_h: f32,
) -> Vec<Detection> {
    let channels = 4 + NUM_CLASSES;
    let num_predictions = raw.len() / channels;

    let mut boxes: Vec<(f32, f32, f32, f32, f32, usize)> = Vec::new();

    for i in 0..num_predictions {
        // YOLOv8 formatı: [1, 4+nc, N] → channel-major indeksleme
        let cx = raw[0 * num_predictions + i];
        let cy = raw[1 * num_predictions + i];
        let bw = raw[2 * num_predictions + i];
        let bh = raw[3 * num_predictions + i];

        // Objectness yok; doğrudan sınıf skorları
        let mut best_class = 0usize;
        let mut best_score = 0.0f32;
        for c in 0..NUM_CLASSES {
            let score = raw[(4 + c) * num_predictions + i];
            if score > best_score {
                best_score = score;
                best_class = c;
            }
        }

        if best_score < CONF_THRESHOLD || best_class != TARGET_CLASS {
            continue;
        }

        // Letterbox koordinatlarından orijinal koordinatlara çevir
        let x1 = ((cx - bw / 2.0 - pad_x) / scale).clamp(0.0, orig_w);
        let y1 = ((cy - bh / 2.0 - pad_y) / scale).clamp(0.0, orig_h);
        let x2 = ((cx + bw / 2.0 - pad_x) / scale).clamp(0.0, orig_w);
        let y2 = ((cy + bh / 2.0 - pad_y) / scale).clamp(0.0, orig_h);

        boxes.push((x1, y1, x2, y2, best_score, best_class));
    }

    // NMS
    boxes.sort_by(|a, b| b.4.partial_cmp(&a.4).unwrap());
    let mut kept: Vec<(f32, f32, f32, f32, f32, usize)> = Vec::new();

    for candidate in boxes {
        let mut suppress = false;
        for k in &kept {
            if k.5 == candidate.5 && iou(&candidate, k) > IOU_THRESHOLD {
                suppress = true;
                break;
            }
        }
        if !suppress {
            kept.push(candidate);
        }
    }

    let class_names = coco_class_names();
    kept
        .into_iter()
        .map(|(x1, y1, x2, y2, conf, cls)| Detection {
            class_name: class_names.get(cls).copied().unwrap_or("unknown").to_string(),
            confidence: conf,
            x1: x1 as u32,
            y1: y1 as u32,
            x2: x2 as u32,
            y2: y2 as u32,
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
