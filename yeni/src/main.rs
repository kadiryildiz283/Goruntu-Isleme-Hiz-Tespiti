mod helper {
    pub mod ask_qwen;
}
mod yolo {
    pub mod metrics;
    pub mod yolo;
}

use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = [
        "images/referans.jpeg",
        "imagres/referans.jpeg",
        "yeni/images/referans.jpeg",
        "yeni/imagres/referans.jpeg",
    ]
    .into_iter()
    .find(|p| Path::new(p).exists())
    .unwrap_or("images/referans.jpeg");

    let res = yolo::metrics::update_metrics(img)?;
    println!("Qwen yanıtı:\n{res:#}");

    let metrics_path = ["metrics.json", "yeni/metrics.json"].into_iter().find(|p| Path::new(p).exists()).unwrap_or("metrics.json");
    let saved = fs::read_to_string(metrics_path)?;
    println!("metrics.json başarıyla doğrulandı:\n{saved}");
    Ok(())
}
