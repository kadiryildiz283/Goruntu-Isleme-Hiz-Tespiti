mod helper {
    pub mod ask_qwen;
}
mod yolo {
    pub mod metrics;
    pub mod yolo;
}

use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = ["imagres/referans.jpeg", "images/referans.jpeg"]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or("imagres/referans.jpeg");

    let res = yolo::metrics::update_metrics(img)?;
    println!("Qwen yanıtı:\n{res:#}");

    let saved = fs::read_to_string("metrics.json")?;
    println!("metrics.json başarıyla doğrulandı:\n{saved}");
    Ok(())
}
