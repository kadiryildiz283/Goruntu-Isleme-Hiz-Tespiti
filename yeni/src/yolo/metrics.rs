// Girdi: image_url (&str), prompt.md
// Çıktı: Result<Value, Box<dyn std::error::Error>> ve güncellenmiş metrics.json

use crate::helper::ask_qwen::{ask_qwen, resolve_path};
use serde_json::{json, Value};
use std::fs;

// Qwen parametrelerini doğrular; eski tespit sonuçlarını taşımadan metrics.json dosyasını yeniler
pub fn update_metrics(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let prompt_file = resolve_path("prompt.md");
    let prompt = fs::read_to_string(&prompt_file).map_err(|e| format!("prompt.md okunamadı ({:?}): {}", prompt_file, e))?;
    let res = ask_qwen(&prompt, image_url)?;

    let params = res.as_object().ok_or("Qwen yanıtı JSON nesnesi olmalı")?;
    let expected = json!({
        "imgsz": 640,
        "iou": 0.60,
        "max_det": 1,
        "classes": [32],
        "augment": false,
        "rect": false,
        "agnostic_nms": false,
        "nms": false
    });
    if params.len() != 9 {
        return Err("Qwen tam olarak dokuz parametre döndürmeli".into());
    }
    for (key, value) in expected.as_object().ok_or("Parametre sözleşmesi geçersiz")? {
        if params.get(key) != Some(value) {
            return Err(format!("Qwen parametresi mevcut çıkarımla uyumsuz: {key}").into());
        }
    }
    let conf = params.get("conf").and_then(Value::as_f64)
        .ok_or("Qwen conf değeri sayısal olmalı")?;
    if conf != 0.15 && conf != 0.25 {
        return Err("Qwen conf değeri 0.15 veya 0.25 olmalı".into());
    }

    let metrics_file = resolve_path("metrics.json");
    fs::write(&metrics_file, serde_json::to_string_pretty(&res)?)?;
    Ok(res)
}

// JSON girdisinden görsel yolunu alarak update_metrics fonksiyonunu çağırır
#[allow(dead_code)]
pub fn update_metrics_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    update_metrics(input["image_url"].as_str().unwrap_or(""))
}
