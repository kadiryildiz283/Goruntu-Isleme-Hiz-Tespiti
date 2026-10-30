// Girdi: image_url (&str), prompt.md
// Çıktı: Result<Value, Box<dyn std::error::Error>> ve güncellenmiş metrics.json

use crate::helper::ask_qwen::{ask_qwen, resolve_path};
use serde_json::{json, Value};
use std::fs;

// prompt.md ile Qwen'den analiz sonucunu alıp metrics.json dosyasını günceller
pub fn update_metrics(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let prompt_file = resolve_path("prompt.md");
    let prompt = fs::read_to_string(&prompt_file).map_err(|e| format!("prompt.md okunamadı ({:?}): {}", prompt_file, e))?;
    let res = ask_qwen(&prompt, image_url)?;

    let metrics_file = resolve_path("metrics.json");
    let mut metrics = fs::read_to_string(&metrics_file)
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .unwrap_or_else(|| json!({}));

    if let (Some(dst), Some(src)) = (metrics.as_object_mut(), res.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
    } else {
        metrics = res.clone();
    }

    fs::write(&metrics_file, serde_json::to_string_pretty(&metrics)?)?;
    Ok(res)
}

// JSON girdisinden görsel yolunu alarak update_metrics fonksiyonunu çağırır
#[allow(dead_code)]
pub fn update_metrics_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    update_metrics(input["image_url"].as_str().unwrap_or(""))
}
