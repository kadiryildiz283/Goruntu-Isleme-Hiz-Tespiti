mod yolo;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let image_path = args.get(1).cloned().unwrap_or_else(|| "test.jpg".to_string());
    let model_path = args.get(2).cloned().unwrap_or_else(|| "yolov8n.onnx".to_string());

    match yolo::detect_and_box(&image_path, &model_path) {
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
