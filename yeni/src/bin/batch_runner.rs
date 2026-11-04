// Girdi: Veri seti klasörü (ör. ../datasets/vs13), çıktı klasörü, filtre seçenekleri
// Çıktı: Tüm videolar üzerinde toplu 3B hız tespiti, kutsal_amac.md 14 NRC özniteliği çıktısı
//        (all_nrc_dataset.csv), video bazlı karşılaştırma tablosu (batch_summary.csv/json)

use std::error::Error;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;
use yeni::cpe::CpeEstimator;
use yeni::pipeline::process_video_options;
use yeni::scene::{CameraSpec, GroundSpec, SceneConfig, SceneValue, ValueSource};
use yeni::tracker::{weighted_median_speed, NRC_FEATURE_NAMES};

// Toplu çalıştırma için video sonucu özeti
#[derive(Debug, Clone, serde::Serialize)]
struct VideoBatchResult {
    pub video_name: String,
    pub vehicle_model: String,
    pub gt_speed_kmh: Option<f64>,
    pub pass_time_sec: Option<f64>,
    pub detected_frames: usize,
    pub total_frames: usize,
    pub median_kalman_kmh: f64,
    pub max_kalman_kmh: f64,
    pub error_kmh: Option<f64>,
    pub error_pct: Option<f64>,
    pub median_nrc_kmh: f64,
    pub nrc_error_kmh: Option<f64>,
    pub nrc_error_pct: Option<f64>,
    pub nrc_rows: usize,
}

fn print_usage() {
    println!("Kullanım: cargo run --release --bin batch_runner -- <veri_seti_klasoru> [SEÇENEKLER]");
    println!();
    println!("Seçenekler:");
    println!("  --out <klasor>           Çıktı klasörü (varsayılan: output/batch_vs13)");
    println!("  --max-videos <N>         İşlenecek maksimum video sayısı (varsayılan: hepsi)");
    println!("  --vehicle <isim>         Yalnızca bu aracı/klasörü filtrele (ör. CitroenC4Picasso)");
    println!("  --max-frames <N>         Video başına maksimum kare sayısı (varsayılan: hepsi)");
    println!("  --conf <esik>            YOLO güven eşiği (varsayılan: 0.25)");
    println!("  --render-video           Yan yana MP4 videosunu kaydet (varsayılan: kapalı - hızlı mod)");
    println!("  --target-classes <idler> Virgülle ayrılmış COCO sınıf listesi (varsayılan: 2,5,7)");
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        print_usage();
        return Ok(());
    }

    let input_dir = PathBuf::from(&args[1]);
    if !input_dir.exists() {
        return Err(format!("Veri seti klasörü bulunamadı: {:?}", input_dir).into());
    }

    let mut output_dir = PathBuf::from("output/batch_vs13");
    let mut max_videos: Option<usize> = None;
    let mut vehicle_filter: Option<String> = None;
    let mut max_frames: Option<usize> = None;
    let mut conf_threshold: f32 = 0.25;
    let mut render_video = false;
    let mut labeled_only = false;
    let mut target_classes = vec![2, 5, 7]; // car, bus, truck

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i < args.len() { output_dir = PathBuf::from(&args[i]); }
            }
            "--max-videos" | "--limit" => {
                i += 1;
                if i < args.len() { max_videos = args[i].parse().ok(); }
            }
            "--labeled-only" => {
                labeled_only = true;
            }
            "--vehicle" => {
                i += 1;
                if i < args.len() { vehicle_filter = Some(args[i].clone()); }
            }
            "--max-frames" => {
                i += 1;
                if i < args.len() { max_frames = args[i].parse().ok(); }
            }
            "--conf" => {
                i += 1;
                if i < args.len() { conf_threshold = args[i].parse().unwrap_or(0.25); }
            }
            "--render-video" => {
                render_video = true;
            }
            "--target-classes" => {
                i += 1;
                if i < args.len() {
                    target_classes = args[i]
                        .split(',')
                        .filter_map(|s| s.trim().parse::<u32>().ok())
                        .collect();
                }
            }
            _ => {
                eprintln!("Bilinmeyen argüman: {}", args[i]);
            }
        }
        i += 1;
    }

    println!("===============================================================");
    println!("     Toplu Veri Seti Tarayıcı & 14 NRC Öznitelik Çıkarıcı      ");
    println!("===============================================================");
    println!("  Girdi Klasörü   : {:?}", input_dir);
    println!("  Çıktı Klasörü   : {:?}", output_dir);
    println!("  Hedef Sınıflar  : {:?}", target_classes);
    println!("  Güven Eşiği     : {:.2}", conf_threshold);
    println!("  Video Render    : {}", if render_video { "AÇIK" } else { "KAPALI (hızlı)" });
    if let Some(ref v) = vehicle_filter {
        println!("  Araç Filtresi   : {}", v);
    }
    if let Some(m) = max_videos {
        println!("  Maksimum Video  : {}", m);
    }
    println!("---------------------------------------------------------------");

    // 1. Videoları topla
    let mut video_paths = collect_videos(&input_dir)?;
    if let Some(ref filter) = vehicle_filter {
        video_paths.retain(|p| p.to_string_lossy().contains(filter));
    }
    if labeled_only {
        video_paths.retain(|p| {
            let txt = p.with_extension("txt");
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            txt.exists() || parse_forespeed_gt(name).is_some()
        });
    }
    video_paths.sort();

    println!(">>> Toplam bulunan video sayısı: {}", video_paths.len());
    if video_paths.is_empty() {
        println!("Hiç video bulunamadı, çıkılıyor.");
        return Ok(());
    }

    let to_process = if let Some(m) = max_videos {
        video_paths.into_iter().take(m).collect()
    } else {
        video_paths
    };

    println!(">>> İşlenecek video sayısı: {}", to_process.len());
    fs::create_dir_all(&output_dir)?;

    // 2. Birleşik NRC veri seti CSV dosyasını başlat (varsa kaldığı yerden devam et / resume)
    let all_nrc_path = output_dir.join("all_nrc_dataset.csv");
    let mut processed_videos = std::collections::HashSet::new();
    if all_nrc_path.exists() {
        if let Ok(existing) = fs::read_to_string(&all_nrc_path) {
            for line in existing.lines().skip(1) {
                if let Some((vname, _)) = line.split_once(',') {
                    processed_videos.insert(vname.to_string());
                }
            }
        }
    }

    let mut nrc_file = if !processed_videos.is_empty() {
        println!(">>> Kaldığı yerden devam ediliyor (Resume): {} video zaten all_nrc_dataset.csv içinde mevcut.", processed_videos.len());
        fs::OpenOptions::new().append(true).open(&all_nrc_path)?
    } else {
        let mut f = fs::File::create(&all_nrc_path)?;
        write!(f, "video_name,vehicle_model,frame_idx,timestamp_sec")?;
        for name in NRC_FEATURE_NAMES {
            write!(f, ",{}", name)?;
        }
        writeln!(f, ",v_real,v_real_kmh,delta_v")?;
        f
    };

    let mut results = Vec::new();
    let start_all = Instant::now();

    for (v_idx, video_path) in to_process.iter().enumerate() {
        let video_name = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("video").to_string();
        let parent_dir = video_path.parent().unwrap_or(Path::new("."));
        let vehicle_model = parent_dir.file_name().and_then(|s| s.to_str()).unwrap_or("unknown").to_string();

        if processed_videos.contains(&video_name) {
            println!(
                "[{}/{}] Atlanıyor (Zaten işlendi): {} ({})",
                v_idx + 1,
                to_process.len(),
                video_name,
                vehicle_model
            );
            continue;
        }

        println!(
            "\n[{}/{}] İşleniyor: {} ({})",
            v_idx + 1,
            to_process.len(),
            video_name,
            vehicle_model
        );

        // Hız etiketini bul (.txt veya ForeSpeed dosya adı kuralı T1P1 vb.)
        let txt_path = video_path.with_extension("txt");
        let (gt_speed_kmh, pass_time_sec) = if txt_path.exists() {
            parse_vs13_label(&txt_path)?
        } else if let Some(speed) = parse_forespeed_gt(&video_name) {
            (Some(speed), None)
        } else {
            (None, None)
        };

        if let Some(speed) = gt_speed_kmh {
            println!("    Gerçek Hız (GT): {:.1} km/h (Geçiş zamanı: {:?} s)", speed, pass_time_sec);
        }

        let is_forespeed = video_path.to_string_lossy().to_lowercase().contains("forespeed")
            || parse_forespeed_gt(&video_name).is_some();

        // Sahne konfigürasyonunu hazırla
        let session_file = video_path.with_extension("session.json");
        let scene = if session_file.exists() {
            SceneConfig::load(&session_file)?
        } else if is_forespeed {
            build_forespeed_scene(video_path, gt_speed_kmh, target_classes.clone())
        } else {
            // VS13 için standart GoPro Session araç sahnesi
            build_vs13_scene(gt_speed_kmh, target_classes.clone(), &vehicle_model)
        };

        let video_out_dir = output_dir.join(&vehicle_model).join(video_path.file_stem().and_then(|s| s.to_str()).unwrap_or("v"));
        fs::create_dir_all(&video_out_dir)?;

        // Tüm mesafe bölgelerinde (uzak-orta-yakın) ve tam video çıkarımıyla birebir aynı yörüngeyi üretmek için
        // aktif zaman penceresini kırpma (active_window = None)
        let active_window = None;

        let pipe_out = match process_video_options(
            video_path,
            &video_out_dir,
            max_frames,
            conf_threshold,
            &scene,
            render_video,
            active_window,
        ) {
            Ok(out) => out,
            Err(e) => {
                eprintln!("    HATA: Video işlenirken hata oluştu: {}", e);
                continue;
            }
        };

        // Yaklaşma ve geçiş penceresindeki hızları topla (en yüksek çözünürlüklü fiziksel bölge)
        let active_speeds: Vec<f64> = if is_forespeed {
            // ForeSpeed'de statik arka plan ayrıştırıldığı için tüm tespit edilen kareler
            // doğrudan hedef hareketli araca aittir
            pipe_out
                .records
                .iter()
                .filter(|r| r.detected && !r.is_clipped && r.kalman_speed_3d_mm_s > 2500.0)
                .map(|r| r.kalman_speed_3d_mm_s * 0.0036)
                .collect()
        } else {
            let approach_speeds: Vec<f64> = pipe_out
                .records
                .iter()
                .filter(|r| {
                    if !r.detected || r.is_clipped {
                        return false;
                    }
                    if let Some(t_pass) = pass_time_sec {
                        // Geçiş anının 1.5 sn öncesi ile geçiş anı arası (yaklaşma bölgesi)
                        r.timestamp_sec >= t_pass - 1.5 && r.timestamp_sec <= t_pass + 0.1
                    } else {
                        // Etiketli geçiş anı yoksa kutu boyutu 80px ile 700px arasındaki kareler
                        r.box_w >= 80.0 && r.box_w <= 700.0
                    }
                })
                .filter(|r| r.kalman_speed_3d_mm_s > 2500.0) // > 9 km/h hareket
                .map(|r| r.kalman_speed_3d_mm_s * 0.0036) // mm/s -> km/h
                .collect();

            // Eğer yaklaşma penceresinde yeterli kare yoksa tüm kırpılmamış hareketli kareleri al
            if approach_speeds.len() >= 3 {
                approach_speeds
            } else {
                pipe_out
                    .records
                    .iter()
                    .filter(|r| r.detected && r.kalman_speed_3d_mm_s > 2500.0 && !r.is_clipped)
                    .map(|r| r.kalman_speed_3d_mm_s * 0.0036)
                    .collect()
            }
        };

        let median_kalman_kmh = if !active_speeds.is_empty() {
            let mut sorted = active_speeds.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            sorted[sorted.len() / 2]
        } else {
            0.0
        };

        let max_kalman_kmh = active_speeds.iter().cloned().fold(0.0, f64::max);

        // NRC ONNX düzeltmeli hızları (ve güven ağırlıklarını) topla
        let nrc_pairs: Vec<(f64, f64)> = pipe_out
            .records
            .iter()
            .filter(|r| {
                if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 || r.kalman_speed_3d_mm_s <= 2500.0 || r.nrc_weight <= 0.0 {
                    return false;
                }
                if !is_forespeed {
                    if let Some(t_pass) = pass_time_sec {
                        r.timestamp_sec >= t_pass - 2.0 && r.timestamp_sec <= t_pass + 0.1
                    } else {
                        r.box_w >= 70.0
                    }
                } else {
                    true
                }
            })
            .map(|r| (r.nrc_speed_3d_mm_s * 0.0036, r.nrc_weight))
            .collect();

        let median_nrc_kmh = if !nrc_pairs.is_empty() {
            weighted_median_speed(&nrc_pairs)
        } else {
            median_kalman_kmh
        };

        let (error_kmh, error_pct) = match gt_speed_kmh {
            Some(gt) if median_kalman_kmh > 0.0 => {
                let err = median_kalman_kmh - gt;
                let pct = (err.abs() / gt) * 100.0;
                (Some(err), Some(pct))
            }
            _ => (None, None),
        };

        let (nrc_error_kmh, nrc_error_pct) = match gt_speed_kmh {
            Some(gt) if median_nrc_kmh > 0.0 => {
                let err = median_nrc_kmh - gt;
                let pct = (err.abs() / gt) * 100.0;
                (Some(err), Some(pct))
            }
            _ => (None, None),
        };

        if let (Some(err_k), Some(err_n)) = (error_kmh, nrc_error_kmh) {
            println!(
                "    Ham Kalman : {:.1} km/h (Hata: {:+.1} km/h, %{:.1}) | NRC ONNX Hızı: {:.1} km/h (Hata: {:+.1} km/h, %{:.1})",
                median_kalman_kmh,
                err_k,
                error_pct.unwrap_or(0.0),
                median_nrc_kmh,
                err_n,
                nrc_error_pct.unwrap_or(0.0)
            );
        }

        // 14 NRC satırlarını ana CSV'ye ekle (Yalnızca ısınmış, kırpılmamış ve aktif hareketli kareler)
        let mut nrc_rows = 0;
        let v_real_m_s = gt_speed_kmh.map(|s| s / 3.6);
        for r in &pipe_out.records {
            if !r.detected || r.is_clipped || r.is_stationary || r.track_age < 4 || r.kalman_speed_3d_mm_s <= 2500.0 {
                continue;
            }
            if !is_forespeed {
                if let Some(t_pass) = pass_time_sec {
                    if r.timestamp_sec < t_pass - 2.0 || r.timestamp_sec > t_pass + 0.1 {
                        continue;
                    }
                } else if r.box_w < 70.0 {
                    continue;
                }
            }
            let feats = r.nrc_features(pipe_out.width, pipe_out.height);
            if !feats.iter().all(|v| v.is_finite()) {
                continue;
            }
            write!(
                nrc_file,
                "{},{},{},{:.4}",
                video_name, vehicle_model, r.frame_idx, r.timestamp_sec
            )?;
            for val in feats {
                write!(nrc_file, ",{:.6}", val)?;
            }
            match v_real_m_s {
                Some(gt_m_s) => {
                    let delta_v = gt_m_s - feats[2];
                    writeln!(nrc_file, ",{:.4},{:.2},{:.4}", gt_m_s, gt_speed_kmh.unwrap(), delta_v)?;
                }
                None => {
                    writeln!(nrc_file, ",,,")?;
                }
            }
            nrc_rows += 1;
        }

        results.push(VideoBatchResult {
            video_name,
            vehicle_model,
            gt_speed_kmh,
            pass_time_sec,
            detected_frames: pipe_out.summary.detected_frames,
            total_frames: pipe_out.summary.total_frames,
            median_kalman_kmh,
            max_kalman_kmh,
            error_kmh,
            error_pct,
            median_nrc_kmh,
            nrc_error_kmh,
            nrc_error_pct,
            nrc_rows,
        });
    }

    nrc_file.flush()?;

    // 3. Özet raporlarını diske yaz
    let summary_csv_path = output_dir.join("batch_summary.csv");
    let mut sum_csv = fs::File::create(&summary_csv_path)?;
    writeln!(
        sum_csv,
        "video_name,vehicle_model,gt_speed_kmh,pass_time_sec,detected_frames,total_frames,median_kalman_kmh,max_kalman_kmh,error_kmh,error_pct,median_nrc_kmh,nrc_error_kmh,nrc_error_pct,nrc_rows"
    )?;
    for r in &results {
        writeln!(
            sum_csv,
            "{},{},{},{},{},{},{:.2},{:.2},{},{},{:.2},{},{},{}",
            r.video_name,
            r.vehicle_model,
            r.gt_speed_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.pass_time_sec.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.detected_frames,
            r.total_frames,
            r.median_kalman_kmh,
            r.max_kalman_kmh,
            r.error_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.error_pct.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.median_nrc_kmh,
            r.nrc_error_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.nrc_error_pct.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.nrc_rows
        )?;
    }

    let summary_json_path = output_dir.join("batch_summary.json");
    fs::write(&summary_json_path, serde_json::to_string_pretty(&results)?)?;

    // 4. Nihai istatistikler ve tablosu
    let valid_errors: Vec<f64> = results.iter().filter_map(|r| r.error_kmh).collect();
    let valid_nrc_errors: Vec<f64> = results.iter().filter_map(|r| r.nrc_error_kmh).collect();
    let total_nrc_records: usize = results.iter().map(|r| r.nrc_rows).sum();

    println!("\n===============================================================");
    println!("                   TOPLU ÇALIŞTIRMA TAMAMLANDI                 ");
    println!("===============================================================");
    println!("  Toplam Süre               : {:.2?}", start_all.elapsed());
    println!("  Başarıyla İşlenen Video  : {} / {}", results.len(), to_process.len());
    println!("  Üretilen Toplam NRC Satırı: {}", total_nrc_records);
    println!("  Birleşik NRC Veri Seti    : {:?}", all_nrc_path);
    println!("  Özet Tablosu (CSV)        : {:?}", summary_csv_path);
    println!("  Özet Raporu (JSON)        : {:?}", summary_json_path);

    if !valid_errors.is_empty() {
        let mae = valid_errors.iter().map(|e| e.abs()).sum::<f64>() / valid_errors.len() as f64;
        let mse = valid_errors.iter().map(|e| e.powi(2)).sum::<f64>() / valid_errors.len() as f64;
        let rmse = mse.sqrt();
        let mape = results.iter().filter_map(|r| r.error_pct).sum::<f64>() / valid_errors.len() as f64;

        let nrc_mae = valid_nrc_errors.iter().map(|e| e.abs()).sum::<f64>() / valid_nrc_errors.len().max(1) as f64;
        let nrc_mse = valid_nrc_errors.iter().map(|e| e.powi(2)).sum::<f64>() / valid_nrc_errors.len().max(1) as f64;
        let nrc_rmse = nrc_mse.sqrt();
        let nrc_mape = results.iter().filter_map(|r| r.nrc_error_pct).sum::<f64>() / valid_nrc_errors.len().max(1) as f64;

        println!("---------------------------------------------------------------");
        println!("  1) HAM FİZİK MOTORU (Kalman vs Yer Gerçeği):");
        println!("     MAE  : {:.2} km/h | RMSE : {:.2} km/h | MAPE : %{:.2}", mae, rmse, mape);
        println!("  2) NRC ONNX MODELİ SONRASI (Kalman + Δv_NRC vs Yer Gerçeği):");
        println!("     MAE  : {:.2} km/h | RMSE : {:.2} km/h | MAPE : %{:.2}", nrc_mae, nrc_rmse, nrc_mape);
        println!("---------------------------------------------------------------");
    }
    println!("===============================================================");

    Ok(())
}

// Klasörü yinelemeli tarayarak video dosyalarını toplar
fn collect_videos(dir: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
    let mut list = Vec::new();
    if dir.is_dir() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                list.extend(collect_videos(&path)?);
            } else if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
                let ext_lower = ext.to_lowercase();
                if ext_lower == "mp4" || ext_lower == "avi" || ext_lower == "mov" {
                    list.push(path);
                }
            }
        }
    }
    Ok(list)
}

// VS13 etiket dosyasını (.txt) okur: "101.0 7.49" -> (Some(101.0), Some(7.49))
fn parse_vs13_label(txt_path: &Path) -> Result<(Option<f64>, Option<f64>), Box<dyn Error>> {
    let content = fs::read_to_string(txt_path)?;
    let parts: Vec<&str> = content.split_whitespace().collect();
    let speed = parts.first().and_then(|s| s.parse::<f64>().ok());
    let ts = parts.get(1).and_then(|s| s.parse::<f64>().ok());
    Ok((speed, ts))
}

// ForeSpeed makalesi Tablo 1'deki yer gerçeği hızlarını dosya adından çıkarır (mph -> km/h)
fn parse_forespeed_gt(video_name: &str) -> Option<f64> {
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

// VS13 veri setindeki araç modellerinin fabrika toplam genişlikleri (yan aynalar dahil mm)
// YOLO kutusu aracı aynalar dahil çevrelediği için aynalı genişlik tam optik derinliği üretir.
fn vs13_vehicle_width_mm(vehicle_model: &str) -> f64 {
    let lower = vehicle_model.to_lowercase();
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
        2060.0 // Varsayılan binek araç genişliği
    }
}

// ForeSpeed veri seti CCTV kameraları ve 2020 Ford F-150 sahne sözleşmesini üretir
fn build_forespeed_scene(video_path: &Path, gt_speed_kmh: Option<f64>, target_classes: Vec<u32>) -> SceneConfig {
    let path_str = video_path.to_string_lossy().to_lowercase();
    let hfov_deg = if path_str.contains("eufy") {
        108.0 // Eufy Solo OutdoorCam Pro 2K (T8441)
    } else if path_str.contains("kasa") {
        85.0  // Kasa Spot KC105 (3.3mm lens, 1/2.7" sensör)
    } else if path_str.contains("ring") {
        110.0 // Ring 2nd Gen
    } else if path_str.contains("cam8") {
        105.0 // Lorex 4K Cam8
    } else {
        95.0  // Lorex / Swann / Anran 1080p analog kameralar
    };

    // T1 (düşük perspektif) geçişlerinde araç kameranın önünden dik (yan profil) geçer:
    // Görüntüdeki kutu genişliği aracın uzunluğuna (5890 mm) karşılık gelir.
    // T2 (güçlü perspektif) geçişlerinde araç kameraya doğru/uzaklaşarak boyuna geçer:
    // Görüntüdeki kutu genişliği aracın toplam fabrika enine (2459 mm) karşılık gelir.
    let is_t1_side = video_path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_uppercase().contains("T1");
    let vehicle_dim_mm = if is_t1_side {
        5890.0 // 2020 Ford F-150 SuperCrew toplam boyu (mm)
    } else {
        2459.0 // 2020 Ford F-150 SuperCrew toplam genişliği (aynalar dahil mm)
    };

    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: vehicle_dim_mm,
            source: ValueSource::Measured,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: hfov_deg,
            source: ValueSource::Measured,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 2500.0, // Yaklaşık 2.5 metre nominal montaj yüksekliği
                source: ValueSource::Assumed,
            },
            pitch_deg: SceneValue {
                value: 19.6, // Başlangıç tahmini; SGPE v1+v2 her videoda otomatik kalibre eder
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: gt_speed_kmh.map(|v| SceneValue {
            value: v,
            source: ValueSource::Measured,
        }),
    }
}

// VS13 GoPro Hero5 Session kamera kurulumu için sahne sözleşmesi üretir
fn build_vs13_scene(gt_speed_kmh: Option<f64>, target_classes: Vec<u32>, vehicle_model: &str) -> SceneConfig {
    let width_mm = vs13_vehicle_width_mm(vehicle_model);
    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: width_mm, // Araç modeli gerçek genişliği (mm)
            source: ValueSource::Measured,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: 64.5, // GoPro Hero5 Session 1080p Linear HFOV kalibrasyonu
            source: ValueSource::Measured,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 1200.0, // 1.2 metre tripod yüksekliği
                source: ValueSource::Measured,
            },
            pitch_deg: SceneValue {
                value: 1.45, // Başlangıç tahmini; SGPE v1+v2 her videoda otomatik kalibre eder
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: gt_speed_kmh.map(|v| SceneValue {
            value: v,
            source: ValueSource::Measured,
        }),
    }
}
