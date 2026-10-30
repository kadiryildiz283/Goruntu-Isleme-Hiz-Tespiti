// Girdi: imagres/referans.jpeg, prompt.md, config.json
// Çıktı: Güncellenmiş metrics.json, images/detected_ball.jpeg ve terminal çıktıları

mod helper {
    pub mod ask_qwen;
}
mod yolo {
    pub mod metrics;
    pub mod yolo;
}

use helper::ask_qwen::resolve_path;
use std::fs;

// Ana iş akışını yönetir; Qwen ile metrikleri günceller ve YOLO ile top tespitini çalıştırır
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img_path = resolve_path("imagres/referans.jpeg");
    let img_str = img_path.to_str().unwrap_or("imagres/referans.jpeg");

    let res = yolo::metrics::update_metrics(img_str)?;
    println!("Qwen yanıtı:\n{res:#}");

    let metrics_file = resolve_path("metrics.json");
    let saved = fs::read_to_string(&metrics_file)?;
    println!("metrics.json başarıyla doğrulandı:\n{saved}");

    let yolo_res = yolo::yolo::detect_ball(img_str)?;
    println!("YOLO yolo26s.onnx tespit ve kayıt sonucu:\n{yolo_res:#}");
    Ok(())
}
