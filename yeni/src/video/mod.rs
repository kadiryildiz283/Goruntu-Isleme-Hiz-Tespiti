// Video işleme modülü: ffprobe ile metadata okur, ffmpeg ile kareleri RAM'e çeker.

pub mod annotator;
pub mod bev;

use image::RgbImage;
use serde_json::Value;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone)]
pub struct VideoMetadata {
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    #[allow(dead_code)]
    pub total_frames: Option<usize>,
}

// ffprobe kullanarak video çözünürlüğünü ve FPS bilgisini okur
pub fn get_metadata(path: &Path) -> Result<VideoMetadata, Box<dyn std::error::Error>> {
    let output = Command::new("ffprobe")
        .args([
            "-v", "quiet",
            "-print_format", "json",
            "-show_streams",
        ])
        .arg(path)
        .output()?;

    if !output.status.success() {
        return Err(format!("ffprobe başarısız oldu: {:?}", path).into());
    }

    let json: Value = serde_json::from_slice(&output.stdout)?;
    let stream = json["streams"]
        .as_array()
        .and_then(|streams| {
            streams.iter().find(|s| s["codec_type"].as_str() == Some("video"))
        })
        .ok_or("Videoda video akışı bulunamadı")?;

    let width = stream["width"].as_u64().ok_or("Genişlik okunamadı")? as u32;
    let height = stream["height"].as_u64().ok_or("Yükseklik okunamadı")? as u32;

    let fps = if let Some(r_fps) = stream["r_frame_rate"].as_str() {
        if let Some((num, den)) = r_fps.split_once('/') {
            let n: f64 = num.parse().unwrap_or(30.0);
            let d: f64 = den.parse().unwrap_or(1.0);
            if d > 0.0 { n / d } else { 30.0 }
        } else {
            30.0
        }
    } else {
        30.0
    };

    let total_frames = stream["nb_frames"]
        .as_str()
        .and_then(|s| s.parse::<usize>().ok());

    Ok(VideoMetadata {
        width,
        height,
        fps,
        total_frames,
    })
}

// ffmpeg pipe üzerinden belirtilen sayıda veya tüm kareleri RAM'e (Vec<RgbImage>) yükler
pub fn load_frames_to_ram(
    path: &Path,
    max_frames: Option<usize>,
) -> Result<(VideoMetadata, Vec<RgbImage>), Box<dyn std::error::Error>> {
    let meta = get_metadata(path)?;
    let frame_bytes = (meta.width * meta.height * 3) as usize;

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-i"]).arg(path);

    if let Some(limit) = max_frames {
        cmd.args(["-vframes", &limit.to_string()]);
    }

    cmd.args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]);
    cmd.stdout(Stdio::piped());

    let mut child = cmd.spawn()?;
    let mut stdout = child.stdout.take().ok_or("ffmpeg stdout açılamadı")?;

    let mut frames = Vec::new();
    let mut buffer = vec![0u8; frame_bytes];

    while stdout.read_exact(&mut buffer).is_ok() {
        if let Some(img) = RgbImage::from_raw(meta.width, meta.height, buffer.clone()) {
            frames.push(img);
        }
    }

    let _ = child.wait();
    Ok((meta, frames))
}
