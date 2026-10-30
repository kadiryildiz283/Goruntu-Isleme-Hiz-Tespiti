use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{fs, path::Path};

pub fn ask_qwen(prompt: &str, image: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let cfg_path = ["config.json", "yeni/config.json"].into_iter().find(|p| Path::new(p).exists()).unwrap_or("config.json");
    let cfg: Value = serde_json::from_str(&fs::read_to_string(cfg_path)?)?;
    let ip = cfg["qwen"].as_str().unwrap_or("localhost");
    let model = cfg["model"].as_str().unwrap_or("qwen3.8:38b");
    let host = if ip.contains(':') { ip.to_string() } else { format!("{}:11434", ip) };
    let url = if host.starts_with("http") { format!("{}/api/generate", host) } else { format!("http://{}/api/generate", host) };

    let mut payload = json!({
        "model": model,
        "prompt": prompt,
        "stream": false,
        "format": "json"
    });

    if !image.is_empty() {
        let img_path = [image, &format!("yeni/{image}")].into_iter().find(|p| Path::new(p).exists()).map(|s| s.as_str()).unwrap_or(image);
        let b64 = fs::read(img_path).map(|b| STANDARD.encode(b)).unwrap_or_else(|_| image.to_string());
        payload["images"] = json!([b64]);
    }

    let res: Value = reqwest::blocking::Client::new().post(url).json(&payload).send()?.json()?;
    Ok(res["response"].as_str().and_then(|s| serde_json::from_str(s).ok()).unwrap_or(res))
}

pub fn ask_qwen_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    ask_qwen(input["prompt"].as_str().unwrap_or(""), input["image"].as_str().unwrap_or(""))
}
