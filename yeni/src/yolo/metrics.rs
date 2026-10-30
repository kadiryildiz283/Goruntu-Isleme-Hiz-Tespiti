use crate::helper::ask_qwen::ask_qwen;
use serde_json::{json, Value};
use std::{fs, path::Path};

pub fn update_metrics(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let prompt_path = ["prompt.md", "yeni/prompt.md"].into_iter().find(|p| Path::new(p).exists()).unwrap_or("prompt.md");
    let res = ask_qwen(&fs::read_to_string(prompt_path)?, image_url)?;
    let metrics_path = ["metrics.json", "yeni/metrics.json"].into_iter().find(|p| Path::new(p).exists()).unwrap_or(if Path::new("yeni").is_dir() { "yeni/metrics.json" } else { "metrics.json" });
    let mut metrics = fs::read_to_string(metrics_path)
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

    fs::write(metrics_path, serde_json::to_string_pretty(&metrics)?)?;
    Ok(res)
}

pub fn update_metrics_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    update_metrics(input["image_url"].as_str().unwrap_or(""))
}
