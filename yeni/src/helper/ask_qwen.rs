// Girdi: prompt (&str), image (&str veya base64), config.json
// Çıktı: Result<Value, Box<dyn std::error::Error>> (Qwen analiz JSON yanıtı)

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{fs, path::{Path, PathBuf}};

// Verilen göreceli dosya yolunu çalışma ve paket dizinlerine göre çözümler
pub fn resolve_path(rel: &str) -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut paths = vec![
        PathBuf::from(rel),
        manifest.join(rel),
        manifest.join("src").join(rel),
        manifest.join("src/yolo").join(rel),
        manifest.join("src/helper").join(rel),
    ];
    if rel.contains("imagres") {
        let alt = rel.replace("imagres", "images");
        paths.extend([PathBuf::from(&alt), manifest.join(&alt), manifest.join("src").join(&alt)]);
    } else if rel.contains("images") {
        let alt = rel.replace("images", "imagres");
        paths.extend([PathBuf::from(&alt), manifest.join(&alt), manifest.join("src").join(&alt)]);
    }
    paths.into_iter().find(|p| p.exists()).unwrap_or_else(|| manifest.join(rel))
}

// Qwen modeline prompt ve görseli ileterek modelin yanıtını JSON olarak döner
pub fn ask_qwen(prompt: &str, image: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let cfg_file = resolve_path("config.json");
    let cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_file).map_err(|e| format!("config.json okunamadı ({:?}): {}", cfg_file, e))?)?;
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
        let img_path = resolve_path(image);
        let b64 = fs::read(&img_path).map(|b| STANDARD.encode(b)).unwrap_or_else(|_| image.to_string());
        payload["images"] = json!([b64]);
    }

    let res: Value = reqwest::blocking::Client::new()
        .post(url).json(&payload).send()?.error_for_status()?.json()?;
    if let Some(error) = res.get("error") {
        return Err(format!("Qwen hatası: {error}").into());
    }
    let response = res.get("response").and_then(Value::as_str)
        .ok_or("Qwen yanıtında response metni eksik")?;
    let content = response.rsplit_once("</think>").map_or(response, |(_, tail)| tail).trim();
    Ok(serde_json::from_str(content)
        .map_err(|e| format!("Qwen geçerli JSON döndürmedi: {e}"))?)
}

// JSON girdisindeki prompt ve görsel parametreleriyle ask_qwen fonksiyonunu çağırır
#[allow(dead_code)]
pub fn ask_qwen_json(input: &Value) -> Result<Value, Box<dyn std::error::Error>> {
    ask_qwen(input["prompt"].as_str().unwrap_or(""), input["image"].as_str().unwrap_or(""))
}
