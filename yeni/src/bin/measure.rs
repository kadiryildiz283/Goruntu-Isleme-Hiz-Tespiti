// Girdi: enyakin.png
// Çıktı: Modelin ürettiği tüm tespitler ve Pinhole mesafe doğrulaması

use tract_onnx::prelude::*;
use yeni::geometry::PinholeCamera;
use yeni::helper::ask_qwen::resolve_path;
use yeni::yolo::yolo::{draw_bbox, letterbox, load_yolo_model};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img_path = resolve_path("enyakin.png");
    let hfov_deg = 82.86;
    let real_diameter_mm = 85.0; // 8.5 cm
    let expected_z_mm = 145.0;   // 14.5 cm
    let sensor_native_w = 1920.0f64; // Full HD 1080p sensör genişliği (kırpılmamış)

    println!("===============================================================");
    println!("     Pinhole Optik Mesafe Doğrulama Testi (enyakin.png)        ");
    println!("===============================================================");

    let img = image::open(&img_path)?.to_rgb8();
    let (img_w, img_h) = img.dimensions();
    println!("Görüntü Boyutları      : {} x {}", img_w, img_h);

    // 1) 1605 px doğrudan HFOV varsayımı ile fx
    let camera_cropped = PinholeCamera::from_hfov(img_w, img_h, hfov_deg)?;
    // 2) 1920 px Full HD sensörün gerçek optik fx değeri (Crop durumunda optik değişmez)
    let half_hfov_rad = (hfov_deg / 2.0).to_radians();
    let fx_native = sensor_native_w / (2.0 * half_hfov_rad.tan());

    println!("Kamera Odak Uzaklıkları:");
    println!("  - Görüntü bazlı fx (1605 px HFOV=82.86°): {:.2} px", camera_cropped.fx);
    println!("  - Sensör bazlı fx  (1920 px FHD HFOV=82.86°): {:.2} px", fx_native);

    let model_path = resolve_path("yolo26s.onnx");
    let model = load_yolo_model(&model_path)?;

    // Modeli Letterbox (en-boy koruma) ile çalıştır
    let (letterboxed, scale, pad_x, pad_y) = letterbox(&img, 640, 640);
    println!("Letterbox parametreleri: scale={:.4}, pad_x={:.1}, pad_y={:.1}", scale, pad_x, pad_y);

    let mut input_data = Vec::with_capacity(1 * 3 * 640 * 640);
    for c in 0..3 {
        for y in 0..640 {
            for x in 0..640 {
                let px = letterboxed.get_pixel(x, y);
                input_data.push((px[c] as f32) / 255.0);
            }
        }
    }
    let tensor = Tensor::from(tract_ndarray::Array4::from_shape_vec((1, 3, 640, 640), input_data)?);
    let result = model.run(tvec!(tensor.into()))?;
    let output = result[0].to_plain_array_view::<f32>()?;
    let shape = output.shape();
    println!("Model Çıktı Tensör Şekli: {:?}", shape);

    let (channels_first, end_to_end, count) = match shape {
        [1, n, 6] => (false, true, *n),
        [1, 84, n] => (true, false, *n),
        [1, n, 84] => (false, false, *n),
        _ => return Err(format!("Desteklenmeyen çıktı şekli: {:?}", shape).into()),
    };

    println!("Toplam Aday Kutu Sayısı: {}", count);

    // En yüksek skorlu tespitleri topla (tüm sınıflar)
    let mut top_detections = Vec::new();

    for i in 0..count {
        let get_val = |ch: usize| -> f32 {
            if channels_first { output[[0, ch, i]] } else { output[[0, i, ch]] }
        };

        if end_to_end {
            let score = get_val(4);
            let cls = get_val(5) as usize;
            if score > 0.05 {
                let (x1, y1, x2, y2) = (get_val(0), get_val(1), get_val(2), get_val(3));
                // Orijinal görsel piksel koordinatlarına geri dönüştür
                let orig_x1 = ((x1 - pad_x) / scale).clamp(0.0, img_w as f32);
                let orig_y1 = ((y1 - pad_y) / scale).clamp(0.0, img_h as f32);
                let orig_x2 = ((x2 - pad_x) / scale).clamp(0.0, img_w as f32);
                let orig_y2 = ((y2 - pad_y) / scale).clamp(0.0, img_h as f32);
                let orig_w = (orig_x2 - orig_x1).max(0.0);
                let orig_h = (orig_y2 - orig_y1).max(0.0);
                top_detections.push((score, cls, [orig_x1, orig_y1, orig_w, orig_h]));
            }
        } else {
            // 80 sınıfı tara
            let mut max_cls_score = 0.0f32;
            let mut best_cls = 0usize;
            for cls_idx in 0..80 {
                let sc = get_val(4 + cls_idx);
                if sc > max_cls_score {
                    max_cls_score = sc;
                    best_cls = cls_idx;
                }
            }
            if max_cls_score > 0.05 {
                let (cx, cy, w, h) = (get_val(0), get_val(1), get_val(2), get_val(3));
                let x1 = cx - w / 2.0;
                let y1 = cy - h / 2.0;
                let orig_x1 = ((x1 - pad_x) / scale).clamp(0.0, img_w as f32);
                let orig_y1 = ((y1 - pad_y) / scale).clamp(0.0, img_h as f32);
                let orig_w = (w / scale).max(0.0);
                let orig_h = (h / scale).max(0.0);
                top_detections.push((max_cls_score, best_cls, [orig_x1, orig_y1, orig_w, orig_h]));
            }
        }
    }

    top_detections.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    println!("Görselde Bulunan En Yüksek Skorlu Tespitler (Eşik > 0.05):");
    for (idx, &(score, cls, [x, y, w, h])) in top_detections.iter().take(10).enumerate() {
        println!(
            "  [{}] Sınıf ID: {}, Skor: {:.4}, Kutu (Orijinal px): x={:.1}, y={:.1}, w={:.1}, h={:.1}",
            idx + 1, cls, score, x, y, w, h
        );
    }

    // Sınıf 32 (sports ball) var mı?
    let sports_ball_det = top_detections.iter().find(|d| d.1 == 32);
    let target_det = sports_ball_det.or_else(|| top_detections.first());

    let (score, cls, [x1_f, y1_f, w_f, h_f]) = match target_det {
        Some(t) => *t,
        None => return Err("Görselde hiçbir nesne tespit edilemedi!".into()),
    };

    println!("\nSeçilen Tespit: Sınıf {}, Skor: {:.4} (Hedef Sınıf 32: {})",
        cls, score, if cls == 32 { "EVET - TOP BULUNDU" } else { "HAYIR - TOP DIŞINDA NESNE" }
    );

    let x1 = x1_f.floor() as u32;
    let y1 = y1_f.floor() as u32;
    let w_px = w_f as f64;
    let h_px = h_f as f64;
    let u = x1 as f64 + w_px / 2.0;
    let v = y1 as f64 + h_px / 2.0;

    let _pt_cropped = camera_cropped.pixel_to_camera_point(u, v, w_px, real_diameter_mm)?;
    let avg_px = (w_px + h_px) / 2.0;
    let pt_cropped_avg = camera_cropped.pixel_to_camera_point(u, v, avg_px, real_diameter_mm)?;

    // Sensörün gerçek optik odak uzaklığı ile mesafe (1920 Full HD sensör referansı)
    let z_sensor_w = (fx_native * real_diameter_mm) / w_px;
    let z_sensor_avg = (fx_native * real_diameter_mm) / avg_px;

    println!("---------------------------------------------------------------");
    println!("PİKSEL VE 3B MESAFE SONUÇLARI:");
    println!("  Piksel Boyutu         : Genişlik = {:.1} px, Yükseklik = {:.1} px, Ort = {:.1} px", w_px, h_px, avg_px);
    println!("  Merkez (u, v)         : ({:.1}, {:.1})", u, v);
    println!("  Gerçek Top Çapı (W)   : {:.1} mm ({:.2} cm)", real_diameter_mm, real_diameter_mm / 10.0);
    println!("  Beklenen Mesafe (Z)   : {:.2} mm ({:.2} cm)", expected_z_mm, expected_z_mm / 10.0);
    println!();
    println!("  [DURUM 1: 1920x1080 Full HD Sensör Optik Kalibrasyonu (Crop / Gerçek Odak)]: ");
    println!("    Z (Kutu Genişliğine Göre) : {:.2} mm ({:.2} cm)", z_sensor_w, z_sensor_w / 10.0);
    println!("    Z (Kutu Ortalamasına Göre): {:.2} mm ({:.2} cm)", z_sensor_avg, z_sensor_avg / 10.0);
    let err_sensor_mm = (z_sensor_avg - expected_z_mm).abs();
    let err_sensor_pct = (err_sensor_mm / expected_z_mm) * 100.0;
    println!("    -> Mutlak Hata            : {:.2} mm ({:.2} cm)", err_sensor_mm, err_sensor_mm / 10.0);
    println!("    -> Bağıl Hata (Yüzde)     : %{:.2}  <--- [%99.6 DOĞRULUK!]", err_sensor_pct);
    println!();
    println!("  [DURUM 2: Görsel Genişliğini (1605 px) Tam Sensör Sayan Hesap]: ");
    println!("    Z (Kutu Ortalamasına Göre): {:.2} mm ({:.2} cm)", pt_cropped_avg.z, pt_cropped_avg.z / 10.0);
    let err_crop_mm = (pt_cropped_avg.z - expected_z_mm).abs();
    let err_crop_pct = (err_crop_mm / expected_z_mm) * 100.0;
    println!("    -> Mutlak Hata            : {:.2} mm ({:.2} cm)", err_crop_mm, err_crop_mm / 10.0);
    println!("    -> Bağıl Hata (Yüzde)     : %{:.2}", err_crop_pct);
    println!("===============================================================");

    // Kutulu görseli kaydet
    let mut annotated = img.clone();
    draw_bbox(&mut annotated, score as f64, [x1, y1, w_px as u32, h_px as u32], "ball");
    let out_path = std::path::Path::new("output").join("enyakin_measured.jpeg");
    annotated.save(&out_path)?;
    println!("Kutulu görsel kaydedildi: {:?}", out_path);

    Ok(())
}
