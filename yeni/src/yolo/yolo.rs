use crate::helper::ask_qwen::resolve_path;
use serde_json::{json, Value};
use std::{fs, path::Path};

pub fn detect_ball(image_url: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let metrics_file = resolve_path("metrics.json");
    let metrics: Value = fs::read_to_string(&metrics_file)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({}));

    let mut res = process_yolo(metrics, image_url, "v16");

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
    if src.exists() {
        fs::copy(&src, &target)?;
    }

    if let Value::Object(ref mut map) = res {
        map.insert("target".into(), json!("ball"));
        map.insert("saved_path".into(), json!(target.to_string_lossy()));
    }

    Ok(res)
}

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

#[allow(dead_code)]
pub fn detect(metrics: Value, image_url: &str, yolo_v: &str) -> Value {
    process_yolo(metrics, image_url, yolo_v)
}
