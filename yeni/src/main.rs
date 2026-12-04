// Girdi: Komut satırı bayrakları (--video, --preset, --width-mm, --hfov, --cam-height-mm, --pitch-deg,
//        --target-classes, --conf, --max-frames, --window, --no-render, --out, --session, --save-session, --gt-kmh)
//   Örnek 1 (Hazır profil ile sıfır JSON):
//     ./target/release/yeni --video ../datasets/vs13/Mazda3/Mazda3_101.MP4 --preset vs13 --no-render
//   Örnek 2 (Özel kamera / araç parametreleri ve BEV MP4 video kaydı):
//     ./target/release/yeni -v video.mp4 --width-mm 2050 --hfov 64.5 --cam-height-mm 1200 --out output/demo
// Çıktı: output/speed_profile_3d.csv, output/cpe_features.csv, output/nrc_features.csv,
//        (isteğe bağlı) output/speed_bev_side_by_side.mp4 ve zengin terminal 3B hız raporu

mod cpe;
mod geometry;
mod helper {
    pub mod ask_qwen;
}
mod pipeline;
mod scene;
mod tracker;
mod video;
mod yolo {
    pub mod yolo;
}

use cpe::CpeEstimator;
use scene::{ coco_name_to_id, CameraSpec, GroundSpec, SceneConfig, SceneValue, ValueSource };
use std::env;
use std::fs;
use std::path::{ Path, PathBuf };

fn print_help() {
    println!("================================================================================");
    println!("  3B Pinhole Geometri, Z²-CPE, SGPE v1/v2, Kalman & NRC Hız Analiz Motoru (CLI)");
    println!("================================================================================");
    println!();
    println!("KULLANIM:");
    println!("  cargo run --release --bin yeni -- [BAYRAKLAR] [video.mp4]");
    println!("  ./target/release/yeni [BAYRAKLAR] [video.mp4]");
    println!();
    println!("TEMEL BAYRAKLAR:");
    println!("  -a, --auto, --full-auto     TAM OTOMATİK MOD: Videoyu verin; VLM sahneyi çözer,");
    println!("                              çıkan parametreleri anında .session.json olarak kaydeder,");
    println!("                              ardından yan yana 3B BEV radarlı .mp4 videosunu ve hız CSV'lerini üretir.");
    println!("  -v, --video <YOL>           İşlenecek video dosyası (.mp4, .avi, .mov)");
    println!("  -o, --out <KLASÖR>          Çıktı klasörü (varsayılan: output)");
    println!("  -p, --preset <PROFİL>       Hazır sahne profili: 'vs13' | 'forespeed' | 'ball' | 'auto'");
    println!("  -m, --vlm, --auto-vlm       RTX 5090 Qwen Vision VLM ile sahneyi, hedef nesneyi, ortamı,");
    println!("                              zemin bakış açısını ve metrik boyutları videodan otomatik çıkar");
    println!("  -s, --session <DOSYA.json>  Mevcut bir .session.json sahne sözleşmesi yükle");
    println!("      --save-session <YOL>    Geçerli CLI parametrelerini .session.json olarak kaydet");
    println!();
    println!("FİZİKSEL VE GEOMETRİK PARAMETRELER (JSON olmadan doğrudan çalışma):");
    println!("  -w, --width-mm <MM>         Hedef nesnenin gerçek fiziksel genişliği/çapı (mm)");
    println!("                              (Örn: Araç=2050, Kamyonet yan=5890, Top=40)");
    println!("      --hfov <DERECE>         Kamera yatay görüş açısı (HFOV derece, örn: 64.5 veya 95.0)");
    println!("      --cam-height-mm <MM>    Kameranın yerden yüksekliği (mm, örn: 1200 veya 2500)");
    println!("      --pitch-deg <DERECE>    Kamera aşağı eğim açısı (verilmezse SGPE v1+v2 otomatik bulur)");
    println!("      --auto-sgpe             Pitch verilse bile SGPE v1+v2 otomatik zemin kalibrasyonunu zorla");
    println!("      --gt-kmh <KM/H>         Karşılaştırma için yer gerçeği (Ground Truth) hızı (km/h)");
    println!();
    println!("TESPİT, PERFORMANS VE ÇIKTI BAYRAKLARI:");
    println!("  -c, --target-classes <LİSTE> Hedef sınıflar (virgülle ayrılmış isim veya COCO ID)");
    println!("                               Örn: 'car,bus,truck' veya '2,5,7' veya 'ball'");
    println!("      --conf <EŞİK>           YOLO güven eşiği (0.05 - 0.95, varsayılan: 0.25)");
    println!("  -n, --max-frames <SAYI|all> İşlenecek maksimum kare sayısı (varsayılan: all)");
    println!("      --window <T1,T2>        Yalnızca [T1, T2] saniye aralığında YOLO çalıştır (örn: 2.0,5.5)");
    println!("      --render-video          Yan yana (Kamera + 3B BEV Radar) MP4 videosu üret (varsayılan)");
    println!("      --no-render, --fast     MP4 video çizimini atla; yalnızca CSV ve hız raporu üret (çok hızlı)");
    println!("      --cpe-model <YOL|none>  CPE ONNX model yolu (varsayılan: models/active/cpe/cpe_v2.onnx, 'none'=taban çizgisi)");
    println!("  -h, --help                  Bu yardım ekranını gösterir");
    println!();
    println!("ÖRNEK KOMUTLAR:");
    println!("  # 1) VS13 veri setinden bir aracı hızlı modda (SGPE + CPE v1 + NRC v2 ile) analiz et:");
    println!("  ./target/release/yeni -v ../datasets/vs13/Mazda3/Mazda3_101.MP4 --preset vs13 --no-render");
    println!();
    println!("  # 2) Yan yana 3B Kuş Bakışı (BEV) radarlı MP4 videosu üret:");
    println!("  ./target/release/yeni -v ../datasets/vs13/Mazda3/Mazda3_101.MP4 --preset vs13 --render-video -o output/demo_mazda3");
    println!();
    println!("  # 3) Herhangi bir yeni kamera videosunu JSON dosyası olmadan doğrudan parametrelerle çalıştır:");
    println!("  ./target/release/yeni -v yol_videosu.mp4 --width-mm 2060 --hfov 70.0 --cam-height-mm 1500 --auto-sgpe");
    println!("================================================================================");
}

// VS13 veri setindeki araç modellerinin fabrika toplam genişlikleri (yan aynalar dahil mm)
fn detect_vs13_vehicle_width_mm(path_str: &str) -> f64 {
    let lower = path_str.to_lowercase();
    if lower.contains("citroenc4") {
        2117.0
    } else if lower.contains("kiasportage") {
        2080.0
    } else if lower.contains("mazda3") {
        2050.0
    } else if lower.contains("mercedesamg") {
        2060.0
    } else if lower.contains("mercedesgla") {
        2020.0
    } else if lower.contains("nissanqashqai") {
        2070.0
    } else if lower.contains("opelinsignia") {
        2090.0
    } else if lower.contains("peugeot208") {
        1960.0
    } else if lower.contains("peugeot3008") {
        2098.0
    } else if lower.contains("peugeot307") {
        1980.0
    } else if lower.contains("renaultcaptur") {
        2003.0
    } else if lower.contains("renaultscenic") {
        2080.0
    } else if lower.contains("passat") {
        2060.0
    } else {
        2060.0
    }
}

// ForeSpeed makalesi Tablo 1'deki yer gerçeği hızlarını dosya adından çıkarır
fn detect_forespeed_gt(video_name: &str) -> Option<f64> {
    let mph_to_kmh = 1.609344;
    let upper = video_name.to_uppercase();
    if upper.contains("T1P1") { Some(29.0 * mph_to_kmh) }
    else if upper.contains("T1P2") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T1P3") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T1P4") { Some(31.0 * mph_to_kmh) }
    else if upper.contains("T1P5") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T1P6") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P1") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P2") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P3") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P4") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P5") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P6") { Some(31.0 * mph_to_kmh) }
    else if upper.contains("T2P7") { Some(30.0 * mph_to_kmh) }
    else if upper.contains("T2P8") { Some(29.0 * mph_to_kmh) }
    else { None }
}

fn parse_classes_flag(raw: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut classes = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(id) = trimmed.parse::<u32>() {
            classes.push(id);
        } else if let Some(id) = coco_name_to_id(trimmed) {
            classes.push(id);
        } else {
            return Err(format!("Bilinmeyen hedef sınıf: '{}'", trimmed).into());
        }
    }
    if classes.is_empty() {
        return Err("En az bir geçerli hedef sınıf belirtilmelidir".into());
    }
    Ok(classes)
}

fn save_scene_to_json(scene: &SceneConfig, video_path: &Path, dest: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let src_str = |s: ValueSource| match s {
        ValueSource::Measured => "measured",
        ValueSource::Assumed => "assumed",
    };
    let cam_json = match scene.camera {
        CameraSpec::Hfov(h) => serde_json::json!({
            "hfov_deg": { "value": h.value, "source": src_str(h.source) }
        }),
        CameraSpec::Intrinsics { fx, fy, cx, cy } => serde_json::json!({
            "fx": { "value": fx.value, "source": src_str(fx.source) },
            "fy": { "value": fy.value, "source": src_str(fy.source) },
            "cx": { "value": cx.value, "source": src_str(cx.source) },
            "cy": { "value": cy.value, "source": src_str(cy.source) }
        }),
    };
    let gnd_json = match scene.ground {
        Some(g) => serde_json::json!({
            "camera_height_mm": { "value": g.camera_height_mm.value, "source": src_str(g.camera_height_mm.source) },
            "pitch_deg": { "value": g.pitch_deg.value, "source": src_str(g.pitch_deg.source) }
        }),
        None => serde_json::Value::Null,
    };
    let root = serde_json::json!({
        "video": video_path.file_name().and_then(|s| s.to_str()).unwrap_or("video.mp4"),
        "ball_diameter_mm": {
            "value": scene.ball_diameter_mm.value,
            "source": src_str(scene.ball_diameter_mm.source)
        },
        "camera": cam_json,
        "ground": gnd_json,
        "target_classes": scene.target_classes,
        "cpe_model": scene.cpe_model.as_ref().map(|p| p.to_string_lossy().to_string()),
        "reference_speed_kmh": scene.reference_speed_kmh.map(|r| serde_json::json!({
            "value": r.value,
            "source": src_str(r.source)
        }))
    });
    fs::write(dest, serde_json::to_string_pretty(&root)?)?;
    Ok(())
}

// Videodan VLM için örnek kare çıkarımı ortak helper::ask_qwen modülünden kullanılır
#[allow(dead_code)]
fn extract_keyframe_for_vlm(video_path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    helper::ask_qwen::extract_keyframe_for_vlm(video_path)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print_help();
        return Ok(());
    }

    let mut positional: Vec<String> = Vec::new();
    let mut video_arg: Option<String> = None;
    let mut session_arg: Option<String> = None;
    let mut save_session_arg: Option<String> = None;
    let mut out_arg: Option<String> = None;
    let mut preset_arg: Option<String> = None;
    let mut auto_mode = false;
    let mut vlm_flag = false;
    let mut width_mm_arg: Option<f64> = None;
    let mut hfov_arg: Option<f64> = None;
    let mut cam_height_mm_arg: Option<f64> = None;
    let mut pitch_deg_arg: Option<f64> = None;
    let mut auto_sgpe = false;
    let mut gt_kmh_arg: Option<f64> = None;
    let mut target_classes_arg: Option<Vec<u32>> = None;
    let mut conf_threshold = 0.25f32;
    let mut max_frames_arg: Option<Option<usize>> = None;
    let mut window_arg: Option<(f64, f64)> = None;
    let mut render_video = true;
    let mut cpe_model_arg: Option<String> = None;
    let mut detector_kind = pipeline::DetectorKind::Yolo;
    let mut force_nrc = false;

    let mut it = args.iter().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "-v" | "--video" => {
                video_arg = Some(it.next().ok_or("--video bir dosya yolu bekler")?.clone());
            }
            "-o" | "--out" => {
                out_arg = Some(it.next().ok_or("--out bir klasör yolu bekler")?.clone());
            }
            "-s" | "--session" => {
                session_arg = Some(it.next().ok_or("--session bir dosya yolu bekler")?.clone());
            }
            "--save-session" => {
                save_session_arg = Some(it.next().ok_or("--save-session bir dosya yolu bekler")?.clone());
            }
            "-p" | "--preset" => {
                preset_arg = Some(it.next().ok_or("--preset bir profil adı bekler (vs13|forespeed|ball|auto)")?.to_lowercase());
            }
            "-a" | "--auto" | "--full-auto" => {
                auto_mode = true;
                vlm_flag = true;
                render_video = true;
            }
            "-m" | "--vlm" | "--auto-vlm" => {
                vlm_flag = true;
            }
            "-w" | "--width-mm" | "--diameter-mm" => {
                let val = it.next().ok_or("--width-mm sayısal bir değer (mm) bekler")?;
                width_mm_arg = Some(val.parse::<f64>().map_err(|_| format!("Geçersiz --width-mm: {}", val))?);
            }
            "--hfov" => {
                let val = it.next().ok_or("--hfov sayısal bir açı (derece) bekler")?;
                hfov_arg = Some(val.parse::<f64>().map_err(|_| format!("Geçersiz --hfov: {}", val))?);
            }
            "--cam-height-mm" => {
                let val = it.next().ok_or("--cam-height-mm sayısal bir yükseklik (mm) bekler")?;
                cam_height_mm_arg = Some(val.parse::<f64>().map_err(|_| format!("Geçersiz --cam-height-mm: {}", val))?);
            }
            "--pitch-deg" => {
                let val = it.next().ok_or("--pitch-deg sayısal bir açı (derece) bekler")?;
                pitch_deg_arg = Some(val.parse::<f64>().map_err(|_| format!("Geçersiz --pitch-deg: {}", val))?);
            }
            "--auto-sgpe" => {
                auto_sgpe = true;
            }
            "--gt-kmh" => {
                let val = it.next().ok_or("--gt-kmh sayısal bir hız (km/h) bekler")?;
                gt_kmh_arg = Some(val.parse::<f64>().map_err(|_| format!("Geçersiz --gt-kmh: {}", val))?);
            }
            "-c" | "--target-classes" | "--classes" => {
                let val = it.next().ok_or("--target-classes sınıf listesi bekler (örn: car,bus,truck)")?;
                target_classes_arg = Some(parse_classes_flag(val)?);
            }
            "--conf" => {
                let val = it.next().ok_or("--conf sayısal bir güven eşiği bekler (örn: 0.25)")?;
                conf_threshold = val.parse::<f32>().map_err(|_| format!("Geçersiz --conf: {}", val))?;
            }
            "-n" | "--max-frames" => {
                let val = it.next().ok_or("--max-frames kare sayısı veya 'all' bekler")?;
                if val.eq_ignore_ascii_case("all") {
                    max_frames_arg = Some(None);
                } else {
                    max_frames_arg = Some(Some(val.parse::<usize>().map_err(|_| format!("Geçersiz --max-frames: {}", val))?));
                }
            }
            "--window" => {
                let val = it.next().ok_or("--window 't_baslangic,t_bitis' (saniye) bekler")?;
                let (s1, s2) = val.split_once(',').ok_or("--window formatı 'T1,T2' olmalıdır (örn: 2.0,5.5)")?;
                let t1 = s1.trim().parse::<f64>()?;
                let t2 = s2.trim().parse::<f64>()?;
                window_arg = Some((t1, t2));
            }
            "--render-video" => {
                render_video = true;
            }
            "--no-render" | "--fast" => {
                render_video = false;
            }
            "--cpe-model" => {
                cpe_model_arg = Some(it.next().ok_or("--cpe-model bir dosya yolu veya 'none' bekler")?.clone());
            }
            "--detector" => {
                let val = it.next().ok_or("--detector 'yolo' veya 'pompon' bekler")?.to_lowercase();
                detector_kind = match val.as_str() {
                    "yolo" => pipeline::DetectorKind::Yolo,
                    "pompon" | "lab" => pipeline::DetectorKind::PomponLab,
                    _ => return Err(format!("Geçersiz --detector: {} ('yolo' veya 'pompon')", val).into()),
                };
            }
            "--force-nrc" => {
                force_nrc = true;
            }
            other if other.starts_with('-') => {
                eprintln!("HATA: Bilinmeyen bayrak: '{}'. Yardım için --help kullanın.", other);
                return Err(format!("Bilinmeyen bayrak: {}", other).into());
            }
            _ => positional.push(a.clone()),
        }
    }

    let raw_path = video_arg
        .or_else(|| positional.first().cloned())
        .unwrap_or_else(|| "assets/video1.mp4".to_string());
    let video_path = helper::ask_qwen::resolve_path(&raw_path);
    let max_frames = match max_frames_arg {
        Some(m) => m,
        None => match positional.get(1) {
            Some(v) if v.eq_ignore_ascii_case("all") => None,
            Some(v) => Some(v.parse::<usize>().map_err(|_| format!("Geçersiz kare sınırı: {}", v))?),
            None => None,
        },
    };
    let output_dir = PathBuf::from(out_arg.unwrap_or_else(|| "output".to_string()));

    println!("===============================================================");
    println!("     3B Pinhole Geometri, Kinematik Hız ve Kalman Analiz Motoru");
    println!("===============================================================");

    if !video_path.exists() {
        eprintln!("HATA: Video dosyası bulunamadı: {:?}", video_path);
        eprintln!("Yardım için: cargo run --release --bin yeni -- --help");
        return Err("Video dosyası bulunamadı".into());
    }

    // Yanında VS13 .txt etiketi veya ForeSpeed dosya adı varsa otomatik GT ve geçiş zamanı algıla
    let txt_path = video_path.with_extension("txt");
    let mut _auto_pass_time_sec: Option<f64> = None;
    let mut detected_gt_kmh: Option<f64> = gt_kmh_arg;
    if txt_path.exists() {
        if let Ok(content) = fs::read_to_string(&txt_path) {
            let parts: Vec<&str> = content.split_whitespace().collect();
            if detected_gt_kmh.is_none() {
                detected_gt_kmh = parts.first().and_then(|s| s.parse::<f64>().ok());
            }
            if let Some(val) = parts.get(1).and_then(|s| s.parse::<f64>().ok()) {
                _auto_pass_time_sec = Some(val);
            }
        }
    } else if detected_gt_kmh.is_none() {
        let vname = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("");
        detected_gt_kmh = detect_forespeed_gt(vname);
    }

    // Sahne sözleşmesini (SceneConfig) oluştur veya yükle
    let default_sess = scene::default_session_path(&video_path);
    let is_known_dataset = txt_path.exists()
        || detected_gt_kmh.is_some()
        || video_path.to_string_lossy().to_lowercase().contains("vs13")
        || video_path.to_string_lossy().to_lowercase().contains("forespeed");
    let has_cli_scene_overrides = preset_arg.is_some()
        || width_mm_arg.is_some()
        || hfov_arg.is_some()
        || cam_height_mm_arg.is_some()
        || pitch_deg_arg.is_some()
        || is_known_dataset;

    let should_run_vlm = vlm_flag || (session_arg.is_none() && !default_sess.exists() && !has_cli_scene_overrides);

    let mut scene_cfg = if should_run_vlm {
        println!(">>> 0. VLM v2 (Qwen Vision 27B + Görsel Çapa + AutoScale) Başlatılıyor...");
        let hint_str: Option<String> = target_classes_arg.as_ref().map(|ids| {
            ids.iter()
                .map(|&id| scene::coco_id_to_name(id))
                .collect::<Vec<_>>()
                .join(", ")
        });
        let vlm_res = helper::ask_qwen::infer_scene_from_video_v2(&video_path, hint_str.as_deref())?;
        println!("---------------------------------------------------------------");
        println!("VLM v2 + AUTOSCALE OTOMATİK SAHNE VE METRİK ÇIKARIM RAPORU:");
        if !vlm_res.scale_reasoning.is_empty() {
            println!("  Göreceli Ölçek Mantığı    : {}", vlm_res.scale_reasoning);
        }
        println!("  Hedef Nesne Açıklaması    : {}", vlm_res.target_description);
        println!("  Tespit Edilen Sınıflar    : {:?}", vlm_res.target_classes);
        println!(
            "  Tahmini Metrik Çap/Genişlik: {:.1} mm ({:.1} cm | Güven: %{:.0})",
            vlm_res.estimated_target_width_mm,
            vlm_res.estimated_target_width_mm / 10.0,
            vlm_res.target_width_confidence * 100.0
        );
        if let Some(ref auto) = vlm_res.autoscale {
            println!(
                "  AutoScale Kaynak / Belirs.: {} (±%{:.1} | {} geçerli çapa | {} anahtar kare)",
                auto.scale_source, auto.width_sigma_pct, auto.n_valid_anchors, vlm_res.keyframes_used
            );
            for ae in &auto.anchor_estimates {
                println!(
                    "    ↳ Çapa Ölçeği           : {} [{}] -> {:.1} mm (±%{:.0}) [{}]",
                    ae.anchor_name,
                    ae.method,
                    ae.implied_target_mm,
                    ae.sigma_pct,
                    if ae.accepted { "KABUL" } else { "ELENDİ" }
                );
            }
        }
        if let Some(ref opt) = vlm_res.optics {
            println!(
                "  Lens / Kamera Sınıfı      : {} / {} (HFOV: {:.1}° ±{:.1}°)",
                opt.lens_distortion,
                opt.camera_class,
                vlm_res.estimated_hfov_deg,
                vlm_res.autoscale.as_ref().map(|a| a.hfov_sigma_deg).unwrap_or(opt.hfov_sigma_deg)
            );
        } else {
            println!("  Tahmini Kamera HFOV       : {:.1}°", vlm_res.estimated_hfov_deg);
        }
        if let Some(ref gc) = vlm_res.geocalib {
            println!(
                "  GeoCalib Optik Geometri   : HFOV={:.1}°, pitch={:+.1}°, roll={:+.1}° (up={:.1}%, lat={:.1}%, {:.0} ms)",
                gc.hfov_deg,
                gc.pitch_down_deg,
                gc.roll_deg,
                gc.high_conf_up_ratio * 100.0,
                gc.high_conf_lat_ratio * 100.0,
                gc.latency_ms
            );
        }
        println!("  Ortam ve Zemin Türü       : {} / {}", vlm_res.scene_type, vlm_res.ground_surface);
        println!("  Kamera Perspektifi        : {}", vlm_res.camera_perspective);
        println!("  Tahmini Kamera Yüksekliği : {:.1} mm ({:.1} cm)", vlm_res.estimated_camera_height_mm, vlm_res.estimated_camera_height_mm / 10.0);
        println!("  Tahmini Kamera Eğim Açısı : {:.1}° (SGPE ile hassaslaştırılacak)", vlm_res.estimated_pitch_deg);
        for ro in &vlm_res.reference_objects {
            println!("  Referans Çapa             : {} (~{:.1} cm)", ro.name, ro.estimated_dimension_mm / 10.0);
        }
        println!("---------------------------------------------------------------");
        let mut cfg = vlm_res.to_scene_config();
        if let Some(gt) = detected_gt_kmh {
            cfg.reference_speed_kmh = Some(SceneValue { value: gt, source: ValueSource::Measured });
        }
        let sess_dest = save_session_arg.as_ref().map(PathBuf::from).unwrap_or_else(|| {
            let stem = video_path.file_stem().and_then(|s| s.to_str()).unwrap_or("video");
            output_dir.join(format!("{}.session.json", stem))
        });
        if auto_mode || save_session_arg.is_some() {
            let _ = fs::create_dir_all(&output_dir);
            if let Err(e) = save_scene_to_json(&cfg, &video_path, &sess_dest) {
                eprintln!("    UYARI: Sahne JSON dosyası kaydedilemedi: {}", e);
            } else {
                println!(">>> VLM Sahne Sözleşmesi Kaydedildi: {:?}", sess_dest);
            }
        }
        cfg
    } else if let Some(ref s_path) = session_arg {
        let p = PathBuf::from(s_path);
        println!(">>> Sahne dosyası yüklendi: {:?}", p);
        SceneConfig::load(&p)?
    } else if default_sess.exists() && !has_cli_scene_overrides {
        println!(">>> Varsayılan sahne dosyası yüklendi: {:?}", default_sess);
        SceneConfig::load(&default_sess)?
    } else {
        // Otomatik veya CLI parametreli sahne kurulumu
        let path_str = video_path.to_string_lossy().to_lowercase();
        let effective_preset = preset_arg.as_deref().unwrap_or_else(|| {
            if path_str.contains("vs13") || txt_path.exists() {
                "vs13"
            } else if path_str.contains("forespeed") || detect_forespeed_gt(&path_str).is_some() {
                "forespeed"
            } else if width_mm_arg.unwrap_or(2060.0) < 300.0 {
                "ball"
            } else {
                "auto"
            }
        });

        println!(">>> Sahne Profili (CLI): '{}'", effective_preset.to_uppercase());
        match effective_preset {
            "vs13" => {
                let w_mm = width_mm_arg.unwrap_or_else(|| detect_vs13_vehicle_width_mm(&path_str));
                let hfov = hfov_arg.unwrap_or(64.5);
                let h_cam = cam_height_mm_arg.unwrap_or(1200.0);
                let (pitch, p_src) = match pitch_deg_arg {
                    Some(p) if !auto_sgpe => (p, ValueSource::Measured),
                    Some(p) => (p, ValueSource::Assumed),
                    None => (1.45, ValueSource::Assumed),
                };
                SceneConfig {
                    ball_diameter_mm: SceneValue { value: w_mm, source: ValueSource::Measured },
                    camera: CameraSpec::Hfov(SceneValue { value: hfov, source: ValueSource::Measured }),
                    ground: Some(GroundSpec {
                        camera_height_mm: SceneValue { value: h_cam, source: ValueSource::Measured },
                        pitch_deg: SceneValue { value: pitch, source: p_src },
                    }),
                    cpe_model: CpeEstimator::default_model_path(),
                    target_classes: target_classes_arg.clone().unwrap_or_else(|| vec![2, 5, 7]),
                    reference_speed_kmh: detected_gt_kmh.map(|v| SceneValue { value: v, source: ValueSource::Measured }),
                }
            }
            "forespeed" => {
                let default_hfov = if path_str.contains("eufy") {
                    108.0
                } else if path_str.contains("kasa") {
                    85.0
                } else if path_str.contains("ring") {
                    110.0
                } else if path_str.contains("cam8") {
                    105.0
                } else {
                    95.0
                };
                let is_t1 = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_uppercase().contains("T1");
                let w_mm = width_mm_arg.unwrap_or(if is_t1 { 5890.0 } else { 2459.0 });
                let hfov = hfov_arg.unwrap_or(default_hfov);
                let h_cam = cam_height_mm_arg.unwrap_or(2500.0);
                let (pitch, p_src) = match pitch_deg_arg {
                    Some(p) if !auto_sgpe => (p, ValueSource::Measured),
                    Some(p) => (p, ValueSource::Assumed),
                    None => (19.6, ValueSource::Assumed),
                };
                SceneConfig {
                    ball_diameter_mm: SceneValue { value: w_mm, source: ValueSource::Measured },
                    camera: CameraSpec::Hfov(SceneValue { value: hfov, source: ValueSource::Measured }),
                    ground: Some(GroundSpec {
                        camera_height_mm: SceneValue { value: h_cam, source: ValueSource::Assumed },
                        pitch_deg: SceneValue { value: pitch, source: p_src },
                    }),
                    cpe_model: CpeEstimator::default_model_path(),
                    target_classes: target_classes_arg.clone().unwrap_or_else(|| vec![2, 5, 7]),
                    reference_speed_kmh: detected_gt_kmh.map(|v| SceneValue { value: v, source: ValueSource::Measured }),
                }
            }
            "ball" => {
                let w_mm = width_mm_arg.unwrap_or(40.0);
                let hfov = hfov_arg.unwrap_or(65.0);
                let h_cam = cam_height_mm_arg.unwrap_or(98.9);
                let pitch = pitch_deg_arg.unwrap_or(62.8);
                SceneConfig {
                    ball_diameter_mm: SceneValue { value: w_mm, source: ValueSource::Assumed },
                    camera: CameraSpec::Hfov(SceneValue { value: hfov, source: ValueSource::Assumed }),
                    ground: Some(GroundSpec {
                        camera_height_mm: SceneValue { value: h_cam, source: ValueSource::Assumed },
                        pitch_deg: SceneValue { value: pitch, source: ValueSource::Assumed },
                    }),
                    cpe_model: None,
                    target_classes: target_classes_arg.clone().unwrap_or_else(|| vec![32]),
                    reference_speed_kmh: detected_gt_kmh.map(|v| SceneValue { value: v, source: ValueSource::Measured }),
                }
            }
            _ => {
                // Genel 'auto' araç/nesne profili
                let w_mm = width_mm_arg.unwrap_or(2060.0);
                let hfov = hfov_arg.unwrap_or(70.0);
                let h_cam = cam_height_mm_arg.unwrap_or(1500.0);
                let (pitch, p_src) = match pitch_deg_arg {
                    Some(p) if !auto_sgpe => (p, ValueSource::Measured),
                    Some(p) => (p, ValueSource::Assumed),
                    None => (5.0, ValueSource::Assumed),
                };
                let default_classes = if w_mm >= 500.0 { vec![2, 5, 7] } else { vec![32] };
                SceneConfig {
                    ball_diameter_mm: SceneValue { value: w_mm, source: ValueSource::Assumed },
                    camera: CameraSpec::Hfov(SceneValue { value: hfov, source: ValueSource::Assumed }),
                    ground: Some(GroundSpec {
                        camera_height_mm: SceneValue { value: h_cam, source: ValueSource::Assumed },
                        pitch_deg: SceneValue { value: pitch, source: p_src },
                    }),
                    cpe_model: if w_mm >= 500.0 { CpeEstimator::default_model_path() } else { None },
                    target_classes: target_classes_arg.clone().unwrap_or(default_classes),
                    reference_speed_kmh: detected_gt_kmh.map(|v| SceneValue { value: v, source: ValueSource::Measured }),
                }
            }
        }
    };

    // Mevcut bir session.json yüklense bile CLI bayrakları verilmişse üzerine yaz (override)
    if let Some(w_mm) = width_mm_arg {
        scene_cfg.ball_diameter_mm = SceneValue { value: w_mm, source: ValueSource::Measured };
    }
    if let Some(hfov) = hfov_arg {
        scene_cfg.camera = CameraSpec::Hfov(SceneValue { value: hfov, source: ValueSource::Measured });
    }
    if cam_height_mm_arg.is_some() || pitch_deg_arg.is_some() || auto_sgpe {
        let cur_h = cam_height_mm_arg
            .or_else(|| scene_cfg.ground.map(|g| g.camera_height_mm.value))
            .unwrap_or(1500.0);
        let cur_p = pitch_deg_arg
            .or_else(|| scene_cfg.ground.map(|g| g.pitch_deg.value))
            .unwrap_or(5.0);
        let p_src = if auto_sgpe || pitch_deg_arg.is_none() {
            ValueSource::Assumed
        } else {
            ValueSource::Measured
        };
        scene_cfg.ground = Some(GroundSpec {
            camera_height_mm: SceneValue { value: cur_h, source: ValueSource::Measured },
            pitch_deg: SceneValue { value: cur_p, source: p_src },
        });
    }
    if let Some(classes) = target_classes_arg {
        scene_cfg.target_classes = classes;
    }
    if let Some(gt) = detected_gt_kmh {
        scene_cfg.reference_speed_kmh = Some(SceneValue { value: gt, source: ValueSource::Measured });
    }
    if let Some(ref cpe_str) = cpe_model_arg {
        if cpe_str.eq_ignore_ascii_case("none") || cpe_str.eq_ignore_ascii_case("baseline") {
            scene_cfg.cpe_model = None;
        } else {
            scene_cfg.cpe_model = Some(PathBuf::from(cpe_str));
        }
    }

    if let Some(ref save_path) = save_session_arg {
        let dest = PathBuf::from(save_path);
        save_scene_to_json(&scene_cfg, &video_path, &dest)?;
        println!(">>> Sahne konfigürasyonu kaydedildi: {:?}", dest);
    }

    // Aktif zaman penceresi: yalnızca kullanıcı açıkça --window verdiyse sınırla; aksi halde tüm videoyu işle
    let active_window = window_arg;

    let output = pipeline::process_video_with_detector(
        &video_path,
        &output_dir,
        max_frames,
        conf_threshold,
        &scene_cfg,
        render_video,
        active_window,
        detector_kind,
        force_nrc,
    )?;

    let s = &output.summary;
    println!("---------------------------------------------------------------");
    println!("3B HIZ VE KİNEMATİK ANALİZ RAPORU:");
    println!("  Toplam İşlenen Kare        : {}", s.total_frames);
    println!(
        "  Hedef Tespit Edilen Kare   : {} ({:.1}%)",
        s.detected_frames,
        (s.detected_frames as f64 / s.total_frames.max(1) as f64) * 100.0
    );
    println!("  İzleme Süresi              : {:.2} saniye", s.tracking_duration_sec);
    println!(
        "  Ortalama Derinlik (Z)      : {:.1} mm ({:.2} metre)",
        s.avg_depth_z_mm,
        s.avg_depth_z_mm / 1000.0
    );
    println!(
        "  3B Kat Edilen Mesafe       : {:.1} mm ({:.2} metre)",
        s.total_distance_3d_mm,
        s.total_distance_3d_mm / 1000.0
    );
    println!(
        "  Maksimum Ham 3B Hız (Türev): {:.2} mm/s ({:.2} km/h)",
        s.max_raw_speed_mm_s,
        s.max_raw_speed_mm_s * 0.0036
    );
    println!(
        "  Maksimum 3B Kalman Hızı    : {:.2} mm/s ({:.2} km/h)",
        s.max_filtered_speed_mm_s,
        s.max_filtered_speed_mm_s * 0.0036
    );
    println!(
        "  Ortalama 3B Hareket Hızı   : {:.2} mm/s ({:.2} km/h)",
        s.avg_moving_speed_mm_s,
        s.avg_moving_speed_mm_s * 0.0036
    );
    println!(
        "  NRC Nihai Hız ± Belirsizlik: {:.2} ± {:.2} km/h (Güven: {:.2}, Durum: {})",
        s.avg_nrc_speed_mm_s * 0.0036,
        s.speed_uncertainty_mm_s * 0.0036,
        s.confidence_score,
        if s.is_rejected {
            format!("REDDEDİLDİ - {}", s.rejection_reason.as_deref().unwrap_or("Düşük güven"))
        } else {
            "GEÇERLİ".to_string()
        }
    );
    if let Some(gt) = detected_gt_kmh {
        let pred_kmh = s.avg_nrc_speed_mm_s * 0.0036;
        let err_kmh = pred_kmh - gt;
        let err_pct = (err_kmh.abs() / gt.max(1e-3)) * 100.0;
        println!(
            "  Yer Gerçeği (GT) Kıyaslama : GT = {:.2} km/h | Hata = {:+.2} km/h (%{:.2})",
            gt, err_kmh, err_pct
        );
    }
    let t = &output.timings;
    println!(
        "  Gerçek Zamanlılık (Rust)   : {:.1} FPS (hesap={:.1} ms | detect={:.1}, cpe_f={:.1}, cpe_nn={:.1}, sgpe={:.1}, kf={:.1}, nrc={:.1} ms | RSS={:.0} MB, {}T)",
        t.compute_fps,
        t.total_compute_ms,
        t.detect_ms,
        t.cpe_feat_ms,
        t.cpe_infer_ms,
        t.sgpe_ms,
        t.dual_depth_kalman_ms,
        t.nrc_infer_ms,
        t.peak_rss_mb,
        t.rayon_threads
    );
    println!("  3B Hız Tablosu (CSV)       : {:?}", output.csv_path);
    println!("  CPE Öznitelikleri (CSV)    : {:?}", output.features_csv_path);
    println!("  14 NRC Öznitelikleri (CSV) : {:?}", output.nrc_csv_path);
    if render_video {
        println!("  3B Göstergeli Video (.mp4) : {:?}", output.video_path);
    } else {
        println!("  3B Göstergeli Video (.mp4) : ATLANDI (--no-render aktif)");
    }
    println!("===============================================================");

    Ok(())
}
