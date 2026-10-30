//AI! dizindeki metrics.json'dan metrikleri alarak yolo v16 ile içine aldığı image_url'deki topu tespit edip tekrar images/ altına kaydeden fonksiyonu yaz mainde kullan
use serde_json::{json, Value};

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
