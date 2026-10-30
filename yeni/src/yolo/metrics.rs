use crate::helper::ask_qwen::ask_qwen;
use serde_json::{json, Value};
use std::fs;

pub fn update_metrics(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let res = ask_qwen(&fs::read_to_string("prompt.md")?, image_url)?;
    let mut metrics = fs::read_to_string("metrics.json")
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

    fs::write("metrics.json", serde_json::to_string_pretty(&metrics)?)?;
    Ok(res)
}

pub fn update_metrics_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    update_metrics(input["image_url"].as_str().unwrap_or(""))
}
