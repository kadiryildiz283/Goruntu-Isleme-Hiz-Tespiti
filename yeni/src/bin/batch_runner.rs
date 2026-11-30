// Girdi: Veri seti klasörü (ör. ../datasets/vs13), çıktı klasörü, değerlendirme modu (--eval-mode),
//        ablasyon bayrakları (--disable-sgpe, --disable-ground, --disable-nrc, --cpe-model) ve iş parçacığı sayısı (--threads)
// Çıktı: Sızıntısız (pass_time_sec'siz) toplu 3B hız değerlendirmesi, 14 NRC özniteliği veri seti (all_nrc_dataset.csv),
//        video bazlı belirsizlik/red ve doğruluk özetleri (batch_summary.csv/json) ile
//        modül bazlı gerçek zamanlılık zamanlama profili (timing_summary.json)

use std::error::Error;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;
use yeni::cpe::CpeEstimator;
use yeni::helper::ask_qwen::infer_scene_with_vlm_cached;
use yeni::pipeline::{process_video_with_config, read_peak_rss_mb, PipelineOptions, PipelineTimings};
use yeni::scene::{coco_id_to_name, CameraSpec, GroundSpec, SceneConfig, SceneValue, ValueSource};
use yeni::tracker::{weighted_median_speed, SpeedRecord, NRC_FEATURE_NAMES};

// Bilimsel değerlendirme protokolü kademeleri (sıfır-önselden üst sınır oracle'a kadar)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalMode {
    ZeroPriorVlm,
    ClassPrior,
    CalibratedCam,
    Oracle,
}

impl EvalMode {
    // CLI metninden değerlendirme modunu çözümler
    fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_lowercase().as_str() {
            "zero-prior-vlm" | "vlm" => Ok(Self::ZeroPriorVlm),
            "class-prior" | "class_prior" => Ok(Self::ClassPrior),
            "calibrated-cam" | "calibrated_cam" => Ok(Self::CalibratedCam),
            "oracle" => Ok(Self::Oracle),
            other => Err(format!(
                "Geçersiz --eval-mode değeri: '{}'. Geçerli değerler: zero-prior-vlm, class-prior, calibrated-cam, oracle",
                other
            )),
        }
    }

    // Raporlama için standart kip adını döner
    fn as_str(&self) -> &'static str {
        match self {
            Self::ZeroPriorVlm => "zero-prior-vlm",
            Self::ClassPrior => "class-prior",
            Self::CalibratedCam => "calibrated-cam",
            Self::Oracle => "oracle",
        }
    }
}

// VLM başlatma ve sahne kurulum meta verileri
#[derive(Debug, Clone, Default)]
struct SceneBuildMeta {
    pub vlm_init_ms: Option<f64>,
    pub vlm_from_cache: Option<bool>,
    pub vlm_fallback: bool,
}

// Toplu çalıştırma için video bazlı doğruluk, belirsizlik/red ve zamanlama özeti
#[derive(Debug, Clone, serde::Serialize)]
struct VideoBatchResult {
    pub video_name: String,
    pub vehicle_model: String,
    pub eval_mode: String,
    pub gt_speed_kmh: Option<f64>,
    pub pass_time_sec_metadata: Option<f64>,
    pub scene_width_mm: f64,
    pub scene_hfov_deg: f64,
    pub scene_h_cam_mm: Option<f64>,
    pub scene_init_pitch_deg: Option<f64>,
    pub sgpe_used: bool,
    pub sgpe_pitch_deg: Option<f64>,
    pub vlm_init_ms: Option<f64>,
    pub vlm_from_cache: Option<bool>,
    pub vlm_fallback: bool,
    pub detected_frames: usize,
    pub total_frames: usize,
    pub eval_frames: usize,
    pub median_kalman_kmh: f64,
    pub max_kalman_kmh: f64,
    pub error_kmh: Option<f64>,
    pub error_pct: Option<f64>,
    pub median_nrc_kmh: f64,
    pub nrc_error_kmh: Option<f64>,
    pub nrc_error_pct: Option<f64>,
    pub speed_uncertainty_kmh: f64,
    pub relative_uncertainty_pct: f64,
    pub confidence_score: f64,
    pub on_ground_ratio: f64,
    pub is_rejected: bool,
    pub rejection_reason: Option<String>,
    pub nrc_rows: usize,
    pub timings: PipelineTimings,
}

// Tek bir zamanlama aşaması için ortalama/medyan/p95 özet istatistiği (ms/kare)
#[derive(Debug, Clone, serde::Serialize)]
struct StageStatsMs {
    pub mean_ms_per_frame: f64,
    pub median_ms_per_frame: f64,
    pub p95_ms_per_frame: f64,
    pub total_ms: f64,
}

// VLM başlatma (t=0, tek seferlik) zamanlama özeti
#[derive(Debug, Clone, serde::Serialize)]
struct VlmTimingSummary {
    pub n_total: usize,
    pub n_live: usize,
    pub n_cached: usize,
    pub n_fallback: usize,
    pub mean_ms: f64,
    pub median_ms: f64,
    pub p95_ms: f64,
}

// Tüm toplu koşu için JRTIP gerçek zamanlılık, bellek ve doğruluk özet raporu
#[derive(Debug, Clone, serde::Serialize)]
struct TimingSummaryReport {
    pub eval_mode: String,
    pub rayon_threads: usize,
    pub n_videos: usize,
    pub total_frames: usize,
    pub total_wall_sec: f64,
    pub peak_rss_mb: f64,
    pub weighted_compute_fps: f64,
    pub weighted_end_to_end_fps: f64,
    pub mean_compute_fps: f64,
    pub median_compute_fps: f64,
    pub decode: StageStatsMs,
    pub detect: StageStatsMs,
    pub static_filter: StageStatsMs,
    pub cpe_feat: StageStatsMs,
    pub cpe_infer: StageStatsMs,
    pub sgpe: StageStatsMs,
    pub dual_depth_kalman: StageStatsMs,
    pub nrc_infer: StageStatsMs,
    pub csv_write: StageStatsMs,
    pub render_bev: StageStatsMs,
    pub total_compute: StageStatsMs,
    pub total_end_to_end: StageStatsMs,
    pub vlm_init: Option<VlmTimingSummary>,
    pub raw_mae_kmh: Option<f64>,
    pub raw_rmse_kmh: Option<f64>,
    pub raw_mape_pct: Option<f64>,
    pub nrc_mae_kmh: Option<f64>,
    pub nrc_rmse_kmh: Option<f64>,
    pub nrc_mape_pct: Option<f64>,
    pub n_rejected: usize,
    pub accepted_coverage_pct: f64,
    pub accepted_nrc_mae_kmh: Option<f64>,
}

// Komut satırı kullanım kılavuzunu yazdırır
fn print_usage() {
    println!("Kullanım: cargo run --release --bin batch_runner -- <veri_seti_klasoru> [SEÇENEKLER]");
    println!();
    println!("Seçenekler:");
    println!("  --out <klasor>           Çıktı klasörü (varsayılan: output/batch_vs13)");
    println!("  --eval-mode <kip>        Değerlendirme kipi: zero-prior-vlm | class-prior | calibrated-cam | oracle");
    println!("                           (varsayılan: class-prior — sıfır marka/model sızıntısı)");
    println!("  --vlm-cache-dir <klasor> VLM yanıt önbellek dizini (varsayılan: <out>/vlm_cache)");
    println!("  --max-videos <N>         İşlenecek maksimum video sayısı (varsayılan: hepsi)");
    println!("  --vehicle <isim>         Yalnızca bu aracı/klasörü filtrele (ör. CitroenC4Picasso)");
    println!("  --max-frames <N>         Video başına maksimum kare sayısı (varsayılan: hepsi)");
    println!("  --conf <esik>            YOLO güven eşiği (varsayılan: 0.25)");
    println!("  --labeled-only           Yalnızca hız etiketi (.txt / ForeSpeed) bulunan videoları işle");
    println!("  --render-video           Yan yana MP4 videosunu kaydet (varsayılan: kapalı - hızlı mod)");
    println!("  --target-classes <idler> Virgülle ayrılmış COCO sınıf listesi (varsayılan: 2,5,7)");
    println!("  --disable-sgpe           SGPE v1+v2 otomatik ufuk/pitch kalibrasyonunu kapat (ablasyon)");
    println!("  --disable-ground         Zemin düzlemini tamamen kapat (saf Pinhole ablasyonu)");
    println!("  --disable-nrc            NRC ONNX düzelticisini kapat (ham Kalman ablasyonu)");
    println!("  --cpe-model <yol|none>   Özel CPE ONNX modeli veya 'none' (taban çizgisi ablasyonu)");
    println!("  --nrc-model <yol>        Özel NRC ONNX modeli (ör. LOVO veya sıfır-atış katmanı)");
    println!("  --det-cache-dir <klasor> Ham YOLO+CPE tespit önbellek dizini (hızlı ablasyon tekrarı için)");
    println!("  --threads <N>            Rayon iş parçacığı sayısı (CPU ölçeklenme kıyaslaması için)");
    println!("  --no-csvs                Video başına CSV dosyalarını yazma (saf hesaplama gecikmesi modu)");
    println!("  --no-resume              Var olan all_nrc_dataset.csv dosyasını sıfırlayıp baştan başla");
}

// Ana toplu çalıştırıcı giriş noktası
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
    let mut eval_mode = EvalMode::ClassPrior;
    let mut vlm_cache_dir: Option<PathBuf> = None;
    let mut max_videos: Option<usize> = None;
    let mut vehicle_filter: Option<String> = None;
    let mut max_frames: Option<usize> = None;
    let mut conf_threshold: f32 = 0.25;
    let mut render_video = false;
    let mut labeled_only = false;
    let mut target_classes = vec![2, 5, 7]; // car, bus, truck
    let mut disable_sgpe = false;
    let mut disable_ground = false;
    let mut disable_nrc = false;
    let mut cpe_model_arg: Option<String> = None;
    let mut nrc_model_override: Option<PathBuf> = None;
    let mut det_cache_dir: Option<PathBuf> = None;
    let mut num_threads: Option<usize> = None;
    let mut write_csvs = true;
    let mut no_resume = false;

    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i < args.len() {
                    output_dir = PathBuf::from(&args[i]);
                }
            }
            "--eval-mode" => {
                i += 1;
                if i < args.len() {
                    eval_mode = EvalMode::parse(&args[i])?;
                }
            }
            "--vlm-cache-dir" => {
                i += 1;
                if i < args.len() {
                    vlm_cache_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--max-videos" | "--limit" => {
                i += 1;
                if i < args.len() {
                    max_videos = args[i].parse().ok();
                }
            }
            "--labeled-only" => {
                labeled_only = true;
            }
            "--vehicle" => {
                i += 1;
                if i < args.len() {
                    vehicle_filter = Some(args[i].clone());
                }
            }
            "--max-frames" => {
                i += 1;
                if i < args.len() {
                    max_frames = args[i].parse().ok();
                }
            }
            "--conf" => {
                i += 1;
                if i < args.len() {
                    conf_threshold = args[i].parse().unwrap_or(0.25);
                }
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
            "--disable-sgpe" => {
                disable_sgpe = true;
            }
            "--disable-ground" => {
                disable_ground = true;
                disable_sgpe = true;
            }
            "--disable-nrc" => {
                disable_nrc = true;
            }
            "--cpe-model" => {
                i += 1;
                if i < args.len() {
                    cpe_model_arg = Some(args[i].clone());
                }
            }
            "--nrc-model" => {
                i += 1;
                if i < args.len() {
                    nrc_model_override = Some(PathBuf::from(&args[i]));
                }
            }
            "--det-cache-dir" => {
                i += 1;
                if i < args.len() {
                    det_cache_dir = Some(PathBuf::from(&args[i]));
                }
            }
            "--threads" => {
                i += 1;
                if i < args.len() {
                    num_threads = args[i].parse().ok();
                }
            }
            "--no-csvs" => {
                write_csvs = false;
            }
            "--no-resume" => {
                no_resume = true;
            }
            _ => {
                eprintln!("Bilinmeyen argüman: {}", args[i]);
            }
        }
        i += 1;
    }

    if let Some(t) = num_threads {
        if t > 0 {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(t).build_global();
        }
    }
    let active_threads = rayon::current_num_threads();
    let effective_vlm_cache = vlm_cache_dir.unwrap_or_else(|| output_dir.join("vlm_cache"));
    let class_hint = build_vlm_class_hint(&target_classes);

    println!("===============================================================");
    println!("   Sızıntısız Toplu 3B Hız Değerlendirici & JRTIP Profiler     ");
    println!("===============================================================");
    println!("  Girdi Klasörü   : {:?}", input_dir);
    println!("  Çıktı Klasörü   : {:?}", output_dir);
    println!("  Değerlendirme   : {} (pass_time_sec KAPALI)", eval_mode.as_str());
    println!("  Hedef Sınıflar  : {:?} (VLM ipucu: '{}')", target_classes, class_hint);
    println!("  Rayon Threads   : {}", active_threads);
    println!("  Güven Eşiği     : {:.2}", conf_threshold);
    println!(
        "  Ablasyonlar     : SGPE={} | Ground={} | NRC={} | CPE={}",
        if disable_sgpe { "KAPALI" } else { "AÇIK" },
        if disable_ground { "KAPALI" } else { "AÇIK" },
        if disable_nrc { "KAPALI" } else { "AÇIK" },
        cpe_model_arg.as_deref().unwrap_or("varsayılan")
    );
    println!(
        "  Çıktı Modu      : Render={} | Per-Video CSV={}",
        if render_video { "AÇIK" } else { "KAPALI" },
        if write_csvs { "AÇIK" } else { "KAPALI" }
    );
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

    let to_process: Vec<PathBuf> = if let Some(m) = max_videos {
        video_paths.into_iter().take(m).collect()
    } else {
        video_paths
    };

    println!(">>> İşlenecek video sayısı: {}", to_process.len());
    fs::create_dir_all(&output_dir)?;

    // 2. Birleşik NRC veri seti CSV dosyasını başlat
    let all_nrc_path = output_dir.join("all_nrc_dataset.csv");
    let mut processed_videos = std::collections::HashSet::new();
    if !no_resume && all_nrc_path.exists() {
        if let Ok(existing) = fs::read_to_string(&all_nrc_path) {
            for line in existing.lines().skip(1) {
                if let Some((vname, _)) = line.split_once(',') {
                    processed_videos.insert(vname.to_string());
                }
            }
        }
    }

    let mut nrc_file = if !no_resume && !processed_videos.is_empty() {
        println!(
            ">>> Kaldığı yerden devam ediliyor (Resume): {} video zaten all_nrc_dataset.csv içinde mevcut.",
            processed_videos.len()
        );
        fs::OpenOptions::new().append(true).open(&all_nrc_path)?
    } else {
        processed_videos.clear();
        let mut f = fs::File::create(&all_nrc_path)?;
        write!(f, "video_name,vehicle_model,frame_idx,timestamp_sec")?;
        for name in NRC_FEATURE_NAMES {
            write!(f, ",{}", name)?;
        }
        writeln!(f, ",v_real,v_real_kmh,delta_v")?;
        f
    };

    let pipe_opts = PipelineOptions {
        render_video,
        active_time_window_sec: None,
        disable_sgpe,
        disable_nrc,
        nrc_model_override: nrc_model_override.clone(),
        write_csvs,
        ..PipelineOptions::default()
    };

    let mut results = Vec::new();
    let start_all = Instant::now();

    for (v_idx, video_path) in to_process.iter().enumerate() {
        let video_name = video_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("video")
            .to_string();
        let parent_dir = video_path.parent().unwrap_or(Path::new("."));
        let is_forespeed = video_path.to_string_lossy().to_lowercase().contains("forespeed")
            || parse_forespeed_gt(&video_name).is_some();
        let vehicle_model = if is_forespeed {
            forespeed_camera_family(video_path).to_string()
        } else {
            parent_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        };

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
            "\n[{}/{}] İşleniyor: {} ({}) [kip={}]",
            v_idx + 1,
            to_process.len(),
            video_name,
            vehicle_model,
            eval_mode.as_str()
        );

        // Hız etiketini YALNIZCA sonradan puanlama ve CSV etiket sütunu için oku (çıkarıma ASLA verilmez!)
        let txt_path = video_path.with_extension("txt");
        let (gt_speed_kmh, pass_time_sec_metadata) = if txt_path.exists() {
            parse_vs13_label(&txt_path)?
        } else if let Some(speed) = parse_forespeed_gt(&video_name) {
            (Some(speed), None)
        } else {
            (None, None)
        };

        if let Some(speed) = gt_speed_kmh {
            println!("    Gerçek Hız (GT, yalnızca değerlendirme): {:.1} km/h", speed);
        }

        // Değerlendirme kipine göre tamamen temiz sahne sözleşmesi üret
        let (mut scene, scene_meta) = build_scene_for_mode(
            eval_mode,
            video_path,
            &vehicle_model,
            is_forespeed,
            &target_classes,
            &effective_vlm_cache,
            &class_hint,
        )?;
        apply_ablation_overrides(&mut scene, disable_ground, cpe_model_arg.as_deref());

        let scene_width_mm = scene.ball_diameter_mm.value;
        let scene_hfov_deg = match scene.camera {
            CameraSpec::Hfov(h) => h.value,
            CameraSpec::Intrinsics { .. } => 0.0,
        };
        let scene_h_cam_mm = scene.ground.map(|g| g.camera_height_mm.value);
        let scene_init_pitch_deg = scene.ground.map(|g| g.pitch_deg.value);

        let video_out_dir = output_dir
            .join(&vehicle_model)
            .join(video_path.file_stem().and_then(|s| s.to_str()).unwrap_or("v"));
        if write_csvs || render_video {
            fs::create_dir_all(&video_out_dir)?;
        }

        let mut video_pipe_opts = pipe_opts.clone();
        if let Some(ref cdir) = det_cache_dir {
            let safe_vname: String = video_name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
                .collect();
            video_pipe_opts.det_cache_path = Some(cdir.join(format!("{}__{}.det.json", vehicle_model, safe_vname)));
        }

        let pipe_out = match process_video_with_config(
            video_path,
            &video_out_dir,
            max_frames,
            conf_threshold,
            &scene,
            &video_pipe_opts,
        ) {
            Ok(out) => out,
            Err(e) => {
                eprintln!("    HATA: Video işlenirken hata oluştu: {}", e);
                continue;
            }
        };

        // Sızıntısız geometrik pencere seçimi (pass_time_sec ASLA kullanılmaz!)
        let active_speeds = select_kalman_eval_speeds(&pipe_out.records, pipe_out.width, is_forespeed);
        let median_kalman_kmh = median_f64(&active_speeds).unwrap_or(0.0);
        let max_kalman_kmh = active_speeds.iter().cloned().fold(0.0, f64::max);

        let nrc_pairs = select_nrc_eval_pairs(&pipe_out.records, pipe_out.width, is_forespeed);
        let median_nrc_kmh = if !disable_nrc && !nrc_pairs.is_empty() {
            weighted_median_speed(&nrc_pairs)
        } else {
            median_kalman_kmh
        };

        let (error_kmh, error_pct) = compute_speed_error(median_kalman_kmh, gt_speed_kmh);
        let (nrc_error_kmh, nrc_error_pct) = compute_speed_error(median_nrc_kmh, gt_speed_kmh);

        let speed_uncertainty_kmh = pipe_out.summary.speed_uncertainty_mm_s * 0.0036;
        let relative_uncertainty_pct = if median_nrc_kmh > 1e-3 {
            (speed_uncertainty_kmh / median_nrc_kmh) * 100.0
        } else {
            100.0
        };
        let moving_recs: Vec<&SpeedRecord> = pipe_out
            .records
            .iter()
            .filter(|r| r.detected && !r.is_stationary && r.kalman_speed_3d_mm_s > 2500.0)
            .collect();
        let on_ground_ratio = if !moving_recs.is_empty() {
            moving_recs.iter().filter(|r| r.is_on_ground).count() as f64 / moving_recs.len() as f64
        } else {
            0.0
        };

        if let (Some(err_k), Some(err_n)) = (error_kmh, nrc_error_kmh) {
            println!(
                "    Ham Kalman : {:.1} km/h ({:+.1}, %{:.1}) | NRC: {:.1} km/h ({:+.1}, %{:.1}) | ±{:.2} km/h | Güven: {:.2} | {:.1} FPS",
                median_kalman_kmh,
                err_k,
                error_pct.unwrap_or(0.0),
                median_nrc_kmh,
                err_n,
                nrc_error_pct.unwrap_or(0.0),
                speed_uncertainty_kmh,
                pipe_out.summary.confidence_score,
                pipe_out.timings.compute_fps
            );
        }

        // Eğitim ve analiz için 14 NRC özniteliğini sızıntısız aynı geometrik kapıyla CSV'ye yaz
        let nrc_train_recs = select_nrc_training_records(&pipe_out.records, pipe_out.width, is_forespeed);
        let mut nrc_rows = 0;
        let v_real_m_s = gt_speed_kmh.map(|s| s / 3.6);
        for r in nrc_train_recs {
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
                    writeln!(
                        nrc_file,
                        ",{:.4},{:.2},{:.4}",
                        gt_m_s,
                        gt_speed_kmh.unwrap(),
                        delta_v
                    )?;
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
            eval_mode: eval_mode.as_str().to_string(),
            gt_speed_kmh,
            pass_time_sec_metadata,
            scene_width_mm,
            scene_hfov_deg,
            scene_h_cam_mm,
            scene_init_pitch_deg,
            sgpe_used: pipe_out.sgpe_used,
            sgpe_pitch_deg: pipe_out.sgpe_pitch_deg,
            vlm_init_ms: scene_meta.vlm_init_ms,
            vlm_from_cache: scene_meta.vlm_from_cache,
            vlm_fallback: scene_meta.vlm_fallback,
            detected_frames: pipe_out.summary.detected_frames,
            total_frames: pipe_out.summary.total_frames,
            eval_frames: active_speeds.len(),
            median_kalman_kmh,
            max_kalman_kmh,
            error_kmh,
            error_pct,
            median_nrc_kmh,
            nrc_error_kmh,
            nrc_error_pct,
            speed_uncertainty_kmh,
            relative_uncertainty_pct,
            confidence_score: pipe_out.summary.confidence_score,
            on_ground_ratio,
            is_rejected: pipe_out.summary.is_rejected,
            rejection_reason: pipe_out.summary.rejection_reason.clone(),
            nrc_rows,
            timings: pipe_out.timings,
        });
    }

    nrc_file.flush()?;
    let total_wall_sec = start_all.elapsed().as_secs_f64();

    // 3. Video bazlı özet CSV ve JSON dosyalarını diske yaz
    let summary_csv_path = output_dir.join("batch_summary.csv");
    let mut sum_csv = fs::File::create(&summary_csv_path)?;
    writeln!(
        sum_csv,
        "video_name,vehicle_model,eval_mode,gt_speed_kmh,scene_width_mm,scene_hfov_deg,sgpe_used,sgpe_pitch_deg,vlm_init_ms,detected_frames,total_frames,eval_frames,median_kalman_kmh,max_kalman_kmh,error_kmh,error_pct,median_nrc_kmh,nrc_error_kmh,nrc_error_pct,speed_uncertainty_kmh,relative_uncertainty_pct,confidence_score,on_ground_ratio,is_rejected,nrc_rows,compute_fps,total_compute_ms"
    )?;
    for r in &results {
        writeln!(
            sum_csv,
            "{},{},{},{},{:.1},{:.2},{},{},{},{},{},{},{:.2},{:.2},{},{},{:.2},{},{},{:.3},{:.2},{:.3},{:.3},{},{},{:.2},{:.2}",
            r.video_name,
            r.vehicle_model,
            r.eval_mode,
            r.gt_speed_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.scene_width_mm,
            r.scene_hfov_deg,
            r.sgpe_used,
            r.sgpe_pitch_deg.map(|v| format!("{:.3}", v)).unwrap_or_default(),
            r.vlm_init_ms.map(|v| format!("{:.1}", v)).unwrap_or_default(),
            r.detected_frames,
            r.total_frames,
            r.eval_frames,
            r.median_kalman_kmh,
            r.max_kalman_kmh,
            r.error_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.error_pct.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.median_nrc_kmh,
            r.nrc_error_kmh.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.nrc_error_pct.map(|v| format!("{:.2}", v)).unwrap_or_default(),
            r.speed_uncertainty_kmh,
            r.relative_uncertainty_pct,
            r.confidence_score,
            r.on_ground_ratio,
            r.is_rejected,
            r.nrc_rows,
            r.timings.compute_fps,
            r.timings.total_compute_ms
        )?;
    }

    let summary_json_path = output_dir.join("batch_summary.json");
    fs::write(&summary_json_path, serde_json::to_string_pretty(&results)?)?;

    // 4. Modül bazlı gerçek zamanlılık profili (timing_summary.json) üret
    let timing_report = build_timing_summary(eval_mode, active_threads, total_wall_sec, &results);
    let timing_json_path = output_dir.join("timing_summary.json");
    fs::write(&timing_json_path, serde_json::to_string_pretty(&timing_report)?)?;

    let total_nrc_records: usize = results.iter().map(|r| r.nrc_rows).sum();
    println!("\n===============================================================");
    println!("              SIZINTISIZ TOPLU ÇALIŞTIRMA TAMAMLANDI           ");
    println!("===============================================================");
    println!("  Değerlendirme Kipi        : {}", eval_mode.as_str());
    println!("  Toplam Süre               : {:.2} s (Rayon: {} thread)", total_wall_sec, active_threads);
    println!("  Başarıyla İşlenen Video   : {} / {}", results.len(), to_process.len());
    println!("  Toplam İşlenen Kare       : {}", timing_report.total_frames);
    println!(
        "  Gerçek Zamanlı Hız (FPS)  : {:.1} FPS (hesaplama) | {:.1} FPS (uçtan uca) | Tepe RAM: {:.1} MB",
        timing_report.weighted_compute_fps, timing_report.weighted_end_to_end_fps, timing_report.peak_rss_mb
    );
    println!("  Üretilen Toplam NRC Satırı: {}", total_nrc_records);
    println!("  Birleşik NRC Veri Seti    : {:?}", all_nrc_path);
    println!("  Özet Raporu (JSON)        : {:?}", summary_json_path);
    println!("  Zamanlama Profili (JSON)  : {:?}", timing_json_path);

    if let (Some(raw_mae), Some(nrc_mae)) = (timing_report.raw_mae_kmh, timing_report.nrc_mae_kmh) {
        println!("---------------------------------------------------------------");
        println!(
            "  1) HAM FİZİK MOTORU : MAE={:.2} km/h | RMSE={:.2} km/h | MAPE=%{:.2}",
            raw_mae,
            timing_report.raw_rmse_kmh.unwrap_or(0.0),
            timing_report.raw_mape_pct.unwrap_or(0.0)
        );
        println!(
            "  2) NRC ONNX SONRASI : MAE={:.2} km/h | RMSE={:.2} km/h | MAPE=%{:.2}",
            nrc_mae,
            timing_report.nrc_rmse_kmh.unwrap_or(0.0),
            timing_report.nrc_mape_pct.unwrap_or(0.0)
        );
        println!(
            "  3) SEÇİCİ RED KAPISI: Reddedilen={}/{} | Kapsam=%{:.1} | Kabul Edilen NRC MAE={:.2} km/h",
            timing_report.n_rejected,
            timing_report.n_videos,
            timing_report.accepted_coverage_pct,
            timing_report.accepted_nrc_mae_kmh.unwrap_or(0.0)
        );
        println!("---------------------------------------------------------------");
    }
    println!("===============================================================");

    Ok(())
}

// Hedef COCO sınıf kimliklerinden VLM için kaba kategori ipucu metni üretir (sıfır marka/model bilgisi)
fn build_vlm_class_hint(target_classes: &[u32]) -> String {
    let names: Vec<&str> = target_classes.iter().map(|&id| coco_id_to_name(id)).collect();
    if names.is_empty() {
        "moving object".to_string()
    } else {
        names.join(", ")
    }
}

// Değerlendirme kipine uygun, GT/etiket sızıntısından arındırılmış SceneConfig üretir
fn build_scene_for_mode(
    mode: EvalMode,
    video_path: &Path,
    vehicle_model: &str,
    is_forespeed: bool,
    target_classes: &[u32],
    vlm_cache_dir: &Path,
    class_hint: &str,
) -> Result<(SceneConfig, SceneBuildMeta), Box<dyn Error>> {
    match mode {
        EvalMode::ZeroPriorVlm => {
            let stem = video_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("video");
            let cache_key = format!("{}__{}", vehicle_model, stem);
            match infer_scene_with_vlm_cached(video_path, vlm_cache_dir, &cache_key, Some(class_hint)) {
                Ok((inf, latency_ms, from_cache)) => {
                    let mut scene = inf.to_scene_config();
                    scene.target_classes = target_classes.to_vec();
                    scene.reference_speed_kmh = None;
                    let auto_tag = inf
                        .autoscale
                        .as_ref()
                        .map(|a| format!(" | {} ({} çapa)", a.scale_source, a.n_valid_anchors))
                        .unwrap_or_default();
                    println!(
                        "    VLM ({}) : W={:.0}mm, HFOV={:.1}°, h_cam={:.0}mm, pitch={:.1}°{} [{:.0} ms]",
                        if from_cache { "önbellek" } else { "canlı" },
                        scene.ball_diameter_mm.value,
                        match scene.camera {
                            CameraSpec::Hfov(h) => h.value,
                            CameraSpec::Intrinsics { .. } => 0.0,
                        },
                        scene.ground.map(|g| g.camera_height_mm.value).unwrap_or(0.0),
                        scene.ground.map(|g| g.pitch_deg.value).unwrap_or(0.0),
                        auto_tag,
                        latency_ms
                    );
                    Ok((
                        scene,
                        SceneBuildMeta {
                            vlm_init_ms: Some(latency_ms),
                            vlm_from_cache: Some(from_cache),
                            vlm_fallback: false,
                        },
                    ))
                }
                Err(e) => {
                    eprintln!("    UYARI: VLM çıkarımı başarısız ({}), class-prior yedeğine dönülüyor.", e);
                    Ok((
                        build_class_prior_scene(target_classes.to_vec()),
                        SceneBuildMeta {
                            vlm_init_ms: None,
                            vlm_from_cache: None,
                            vlm_fallback: true,
                        },
                    ))
                }
            }
        }
        EvalMode::ClassPrior => Ok((
            build_class_prior_scene(target_classes.to_vec()),
            SceneBuildMeta::default(),
        )),
        EvalMode::CalibratedCam => {
            let scene = if is_forespeed {
                build_forespeed_calibrated_cam_scene(video_path, target_classes.to_vec())
            } else {
                build_vs13_calibrated_cam_scene(target_classes.to_vec())
            };
            Ok((scene, SceneBuildMeta::default()))
        }
        EvalMode::Oracle => {
            let session_file = video_path.with_extension("session.json");
            let mut scene = if session_file.exists() {
                SceneConfig::load(&session_file)?
            } else if is_forespeed {
                build_forespeed_oracle_scene(video_path, target_classes.to_vec())
            } else {
                build_vs13_oracle_scene(target_classes.to_vec(), vehicle_model)
            };
            scene.reference_speed_kmh = None;
            Ok((scene, SceneBuildMeta::default()))
        }
    }
}

// Ablasyon bayraklarını (zemin düzlemi ve CPE modeli) sahne sözleşmesine uygular
fn apply_ablation_overrides(scene: &mut SceneConfig, disable_ground: bool, cpe_model_arg: Option<&str>) {
    if disable_ground {
        scene.ground = None;
    }
    if let Some(arg) = cpe_model_arg {
        if arg.eq_ignore_ascii_case("none") || arg.eq_ignore_ascii_case("off") {
            scene.cpe_model = None;
        } else {
            scene.cpe_model = Some(PathBuf::from(arg));
        }
    }
}

// Sızıntısız geometrik kutu kapısı: kamera yakınında aşırı geniş veya ufukta aşırı küçük kutuları eler
fn is_in_geometric_gate(r: &SpeedRecord, img_w: u32, is_forespeed: bool) -> bool {
    if is_forespeed {
        true
    } else {
        let w_max = (img_w as f64 * 0.65).max(700.0);
        r.box_w >= 70.0 && r.box_w <= w_max
    }
}

// Sızıntısız ham Kalman değerlendirme hızlarını seçer (pass_time_sec kesinlikle kullanılmaz)
fn select_kalman_eval_speeds(records: &[SpeedRecord], img_w: u32, is_forespeed: bool) -> Vec<f64> {
    let primary: Vec<f64> = records
        .iter()
        .filter(|r| {
            r.detected
                && !r.is_clipped
                && !r.is_stationary
                && r.track_age >= 4
                && r.kalman_speed_3d_mm_s > 2500.0
                && is_in_geometric_gate(r, img_w, is_forespeed)
        })
        .map(|r| r.kalman_speed_3d_mm_s * 0.0036)
        .collect();

    if primary.len() >= 3 {
        primary
    } else {
        records
            .iter()
            .filter(|r| r.detected && !r.is_clipped && !r.is_stationary && r.kalman_speed_3d_mm_s > 2500.0)
            .map(|r| r.kalman_speed_3d_mm_s * 0.0036)
            .collect()
    }
}

// Sızıntısız NRC değerlendirme (hız, güven ağırlığı) çiftlerini seçer
fn select_nrc_eval_pairs(records: &[SpeedRecord], img_w: u32, is_forespeed: bool) -> Vec<(f64, f64)> {
    let primary: Vec<(f64, f64)> = records
        .iter()
        .filter(|r| {
            r.detected
                && !r.is_clipped
                && !r.is_stationary
                && r.track_age >= 4
                && r.kalman_speed_3d_mm_s > 2500.0
                && r.nrc_weight > 0.0
                && is_in_geometric_gate(r, img_w, is_forespeed)
        })
        .map(|r| (r.nrc_speed_3d_mm_s * 0.0036, r.nrc_weight))
        .collect();

    if primary.len() >= 3 {
        primary
    } else {
        records
            .iter()
            .filter(|r| {
                r.detected
                    && !r.is_clipped
                    && !r.is_stationary
                    && r.track_age >= 4
                    && r.kalman_speed_3d_mm_s > 2500.0
                    && r.nrc_weight > 0.0
            })
            .map(|r| (r.nrc_speed_3d_mm_s * 0.0036, r.nrc_weight))
            .collect()
    }
}

// Sızıntısız NRC eğitim CSV satırlarını seçer (değerlendirme ile birebir aynı geometrik dağılım)
fn select_nrc_training_records(records: &[SpeedRecord], img_w: u32, is_forespeed: bool) -> Vec<&SpeedRecord> {
    let primary: Vec<&SpeedRecord> = records
        .iter()
        .filter(|r| {
            r.detected
                && !r.is_clipped
                && !r.is_stationary
                && r.track_age >= 4
                && r.kalman_speed_3d_mm_s > 2500.0
                && is_in_geometric_gate(r, img_w, is_forespeed)
        })
        .collect();

    if primary.len() >= 3 {
        primary
    } else {
        records
            .iter()
            .filter(|r| {
                r.detected
                    && !r.is_clipped
                    && !r.is_stationary
                    && r.track_age >= 4
                    && r.kalman_speed_3d_mm_s > 2500.0
            })
            .collect()
    }
}

// Tahmin ile yer gerçeği arasındaki imzalı hata (km/h) ve mutlak yüzde hatayı (%) hesaplar
fn compute_speed_error(pred_kmh: f64, gt_speed_kmh: Option<f64>) -> (Option<f64>, Option<f64>) {
    match gt_speed_kmh {
        Some(gt) if pred_kmh > 0.0 && gt > 0.0 => {
            let err = pred_kmh - gt;
            let pct = (err.abs() / gt) * 100.0;
            (Some(err), Some(pct))
        }
        _ => (None, None),
    }
}

// Bir f64 dizisinin medyanını hesaplar
fn median_f64(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        Some(sorted[mid])
    } else {
        Some(0.5 * (sorted[mid - 1] + sorted[mid]))
    }
}

// Bir f64 dizisinin verilen yüzdelik dilimini (0.0..=1.0) hesaplar
fn percentile_f64(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

// Bir boru hattı aşamasının kare başına ortalama, medyan ve p95 süresini hesaplar
fn summarize_stage<F>(results: &[VideoBatchResult], extractor: F) -> StageStatsMs
where
    F: Fn(&PipelineTimings) -> f64,
{
    let mut per_frame = Vec::with_capacity(results.len());
    let mut total_ms = 0.0;
    for r in results {
        let stage_ms = extractor(&r.timings);
        total_ms += stage_ms;
        if r.timings.total_frames > 0 {
            per_frame.push(stage_ms / r.timings.total_frames as f64);
        }
    }
    let mean_ms_per_frame = if !per_frame.is_empty() {
        per_frame.iter().sum::<f64>() / per_frame.len() as f64
    } else {
        0.0
    };
    StageStatsMs {
        mean_ms_per_frame,
        median_ms_per_frame: median_f64(&per_frame).unwrap_or(0.0),
        p95_ms_per_frame: percentile_f64(&per_frame, 0.95),
        total_ms,
    }
}

// Tüm videoların zamanlama ve doğruluk özet raporunu oluşturur
fn build_timing_summary(
    eval_mode: EvalMode,
    rayon_threads: usize,
    total_wall_sec: f64,
    results: &[VideoBatchResult],
) -> TimingSummaryReport {
    let total_frames: usize = results.iter().map(|r| r.timings.total_frames).sum();
    let total_compute_ms: f64 = results.iter().map(|r| r.timings.total_compute_ms).sum();
    let total_e2e_ms: f64 = results.iter().map(|r| r.timings.total_end_to_end_ms).sum();
    let weighted_compute_fps = if total_compute_ms > 0.0 {
        total_frames as f64 / (total_compute_ms / 1000.0)
    } else {
        0.0
    };
    let weighted_end_to_end_fps = if total_e2e_ms > 0.0 {
        total_frames as f64 / (total_e2e_ms / 1000.0)
    } else {
        0.0
    };
    let fps_list: Vec<f64> = results.iter().map(|r| r.timings.compute_fps).collect();
    let mean_compute_fps = if !fps_list.is_empty() {
        fps_list.iter().sum::<f64>() / fps_list.len() as f64
    } else {
        0.0
    };
    let median_compute_fps = median_f64(&fps_list).unwrap_or(0.0);

    let vlm_times: Vec<f64> = results.iter().filter_map(|r| r.vlm_init_ms).collect();
    let vlm_init = if eval_mode == EvalMode::ZeroPriorVlm || !vlm_times.is_empty() {
        let n_cached = results.iter().filter(|r| r.vlm_from_cache == Some(true)).count();
        let n_live = results.iter().filter(|r| r.vlm_from_cache == Some(false)).count();
        let n_fallback = results.iter().filter(|r| r.vlm_fallback).count();
        let mean_ms = if !vlm_times.is_empty() {
            vlm_times.iter().sum::<f64>() / vlm_times.len() as f64
        } else {
            0.0
        };
        Some(VlmTimingSummary {
            n_total: vlm_times.len(),
            n_live,
            n_cached,
            n_fallback,
            mean_ms,
            median_ms: median_f64(&vlm_times).unwrap_or(0.0),
            p95_ms: percentile_f64(&vlm_times, 0.95),
        })
    } else {
        None
    };

    let raw_errs: Vec<f64> = results.iter().filter_map(|r| r.error_kmh).collect();
    let raw_pcts: Vec<f64> = results.iter().filter_map(|r| r.error_pct).collect();
    let nrc_errs: Vec<f64> = results.iter().filter_map(|r| r.nrc_error_kmh).collect();
    let nrc_pcts: Vec<f64> = results.iter().filter_map(|r| r.nrc_error_pct).collect();

    let (raw_mae_kmh, raw_rmse_kmh, raw_mape_pct) = if !raw_errs.is_empty() {
        let mae = raw_errs.iter().map(|e| e.abs()).sum::<f64>() / raw_errs.len() as f64;
        let rmse = (raw_errs.iter().map(|e| e.powi(2)).sum::<f64>() / raw_errs.len() as f64).sqrt();
        let mape = raw_pcts.iter().sum::<f64>() / raw_pcts.len().max(1) as f64;
        (Some(mae), Some(rmse), Some(mape))
    } else {
        (None, None, None)
    };

    let (nrc_mae_kmh, nrc_rmse_kmh, nrc_mape_pct) = if !nrc_errs.is_empty() {
        let mae = nrc_errs.iter().map(|e| e.abs()).sum::<f64>() / nrc_errs.len() as f64;
        let rmse = (nrc_errs.iter().map(|e| e.powi(2)).sum::<f64>() / nrc_errs.len() as f64).sqrt();
        let mape = nrc_pcts.iter().sum::<f64>() / nrc_pcts.len().max(1) as f64;
        (Some(mae), Some(rmse), Some(mape))
    } else {
        (None, None, None)
    };

    let n_rejected = results.iter().filter(|r| r.is_rejected).count();
    let accepted_coverage_pct = if !results.is_empty() {
        ((results.len() - n_rejected) as f64 / results.len() as f64) * 100.0
    } else {
        0.0
    };
    let acc_nrc_errs: Vec<f64> = results
        .iter()
        .filter(|r| !r.is_rejected)
        .filter_map(|r| r.nrc_error_kmh)
        .collect();
    let accepted_nrc_mae_kmh = if !acc_nrc_errs.is_empty() {
        Some(acc_nrc_errs.iter().map(|e| e.abs()).sum::<f64>() / acc_nrc_errs.len() as f64)
    } else {
        None
    };

    TimingSummaryReport {
        eval_mode: eval_mode.as_str().to_string(),
        rayon_threads,
        n_videos: results.len(),
        total_frames,
        total_wall_sec,
        peak_rss_mb: read_peak_rss_mb(),
        weighted_compute_fps,
        weighted_end_to_end_fps,
        mean_compute_fps,
        median_compute_fps,
        decode: summarize_stage(results, |t| t.decode_ms),
        detect: summarize_stage(results, |t| t.detect_ms),
        static_filter: summarize_stage(results, |t| t.static_filter_ms),
        cpe_feat: summarize_stage(results, |t| t.cpe_feat_ms),
        cpe_infer: summarize_stage(results, |t| t.cpe_infer_ms),
        sgpe: summarize_stage(results, |t| t.sgpe_ms),
        dual_depth_kalman: summarize_stage(results, |t| t.dual_depth_kalman_ms),
        nrc_infer: summarize_stage(results, |t| t.nrc_infer_ms),
        csv_write: summarize_stage(results, |t| t.csv_write_ms),
        render_bev: summarize_stage(results, |t| t.render_bev_ms),
        total_compute: summarize_stage(results, |t| t.total_compute_ms),
        total_end_to_end: summarize_stage(results, |t| t.total_end_to_end_ms),
        vlm_init,
        raw_mae_kmh,
        raw_rmse_kmh,
        raw_mape_pct,
        nrc_mae_kmh,
        nrc_rmse_kmh,
        nrc_mape_pct,
        n_rejected,
        accepted_coverage_pct,
        accepted_nrc_mae_kmh,
    }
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
    if upper.contains("T1P1") {
        Some(29.0 * mph_to_kmh)
    } else if upper.contains("T1P2")
        || upper.contains("T1P3")
        || upper.contains("T1P5")
        || upper.contains("T1P6")
        || upper.contains("T2P1")
        || upper.contains("T2P2")
        || upper.contains("T2P3")
        || upper.contains("T2P4")
        || upper.contains("T2P5")
        || upper.contains("T2P7")
    {
        Some(30.0 * mph_to_kmh)
    } else if upper.contains("T1P4") || upper.contains("T2P6") {
        Some(31.0 * mph_to_kmh)
    } else if upper.contains("T2P8") {
        Some(29.0 * mph_to_kmh)
    } else {
        None
    }
}

// Marka/model veya kamera adı okumadan saf genel sınıf önseli (Class-Prior) sahne sözleşmesi üretir
fn build_class_prior_scene(target_classes: Vec<u32>) -> SceneConfig {
    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: 2060.0, // Genel binek araç genişliği önseli (aynalar dahil mm)
            source: ValueSource::Assumed,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: 70.0, // Genel tüketici kamerası HFOV önseli (derece)
            source: ValueSource::Assumed,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 1500.0, // Genel yol kenarı kamera yüksekliği önseli (mm)
                source: ValueSource::Assumed,
            },
            pitch_deg: SceneValue {
                value: 5.0, // Başlangıç tahmini; SGPE v1+v2 her videoda otomatik günceller
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: None,
    }
}

// ForeSpeed video yolundan kamera ailesini (Eufy/Kasa/Lorex/Ring/Swann/Anran) çıkarır
fn forespeed_camera_family(video_path: &Path) -> &'static str {
    let path_str = video_path.to_string_lossy().to_lowercase();
    if path_str.contains("eufy") {
        "ForeSpeed_Eufy"
    } else if path_str.contains("kasa") {
        "ForeSpeed_Kasa"
    } else if path_str.contains("lorex") {
        "ForeSpeed_Lorex"
    } else if path_str.contains("ring") {
        "ForeSpeed_Ring"
    } else if path_str.contains("swann") {
        "ForeSpeed_Swann"
    } else if path_str.contains("anran") {
        "ForeSpeed_Anran"
    } else {
        "ForeSpeed_Other"
    }
}

// ForeSpeed CCTV kamerasının katalog HFOV değerini dosya yolundan çözümler
fn forespeed_camera_hfov_deg(video_path: &Path) -> f64 {
    let path_str = video_path.to_string_lossy().to_lowercase();
    if path_str.contains("eufy") {
        108.0 // Eufy Solo OutdoorCam Pro 2K (T8441)
    } else if path_str.contains("kasa") {
        85.0 // Kasa Spot KC105 (3.3mm lens, 1/2.7" sensör)
    } else if path_str.contains("ring") {
        110.0 // Ring 2nd Gen
    } else if path_str.contains("cam8") {
        105.0 // Lorex 4K Cam8
    } else {
        95.0 // Lorex / Swann / Anran 1080p analog kameralar
    }
}

// Yalnızca kamera kalibrasyonu bilinen (araç genişliği ve T1/T2 yönelimi BİLİNMEYEN) ForeSpeed sahnesi
fn build_forespeed_calibrated_cam_scene(video_path: &Path, target_classes: Vec<u32>) -> SceneConfig {
    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: 2060.0, // Araç modeli/yönelimi gizli; genel binek sınıf önseli
            source: ValueSource::Assumed,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: forespeed_camera_hfov_deg(video_path),
            source: ValueSource::Measured,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 2500.0,
                source: ValueSource::Assumed,
            },
            pitch_deg: SceneValue {
                value: 19.6,
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: None,
    }
}

// Yalnızca kamera kalibrasyonu bilinen (araç modeli genişliği BİLİNMEYEN) VS13 sahnesi
fn build_vs13_calibrated_cam_scene(target_classes: Vec<u32>) -> SceneConfig {
    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: 2060.0, // Araç modeli gizli; genel binek sınıf önseli
            source: ValueSource::Assumed,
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
                value: 1.45, // SGPE v1+v2 her videoda otomatik günceller
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: None,
    }
}

// VS13 veri setindeki araç modellerinin fabrika toplam genişlikleri (Oracle üst sınır kıyaslaması için)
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
        2060.0
    }
}

// ForeSpeed üst sınır (Oracle) sahne sözleşmesi: bilinen kamera HFOV + Ford F-150 T1/T2 boyutu
fn build_forespeed_oracle_scene(video_path: &Path, target_classes: Vec<u32>) -> SceneConfig {
    let is_t1_side = video_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_uppercase()
        .contains("T1");
    let vehicle_dim_mm = if is_t1_side { 5890.0 } else { 2459.0 };

    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: vehicle_dim_mm,
            source: ValueSource::Measured,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: forespeed_camera_hfov_deg(video_path),
            source: ValueSource::Measured,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 2500.0,
                source: ValueSource::Assumed,
            },
            pitch_deg: SceneValue {
                value: 19.6,
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: None,
    }
}

// VS13 üst sınır (Oracle) sahne sözleşmesi: bilinen GoPro HFOV + araç modeli fabrika genişliği
fn build_vs13_oracle_scene(target_classes: Vec<u32>, vehicle_model: &str) -> SceneConfig {
    SceneConfig {
        ball_diameter_mm: SceneValue {
            value: vs13_vehicle_width_mm(vehicle_model),
            source: ValueSource::Measured,
        },
        camera: CameraSpec::Hfov(SceneValue {
            value: 64.5,
            source: ValueSource::Measured,
        }),
        ground: Some(GroundSpec {
            camera_height_mm: SceneValue {
                value: 1200.0,
                source: ValueSource::Measured,
            },
            pitch_deg: SceneValue {
                value: 1.45,
                source: ValueSource::Assumed,
            },
        }),
        cpe_model: CpeEstimator::default_model_path(),
        target_classes,
        reference_speed_kmh: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yeni::geometry::Point3D;

    // Testler için sahte SpeedRecord oluşturur
    fn make_record(
        frame_idx: usize,
        ts: f64,
        box_w: f64,
        speed_mm_s: f64,
        nrc_speed_mm_s: f64,
        nrc_weight: f64,
        track_age: usize,
        clipped: bool,
    ) -> SpeedRecord {
        SpeedRecord {
            frame_idx,
            timestamp_sec: ts,
            detected: true,
            raw_cx: 960.0,
            raw_cy: 540.0,
            box_w,
            box_h: box_w * 0.8,
            point_3d: Some(Point3D { x: 0.0, y: 0.0, z: 20000.0 }),
            sigma_z_mm: 200.0,
            raw_speed_3d_mm_s: speed_mm_s,
            kalman_point_3d: Point3D { x: 0.0, y: 0.0, z: 20000.0 },
            kalman_speed_3d_mm_s: speed_mm_s,
            kalman_vx_mm_s: 0.0,
            kalman_vy_mm_s: 0.0,
            kalman_vz_mm_s: -speed_mm_s,
            contact_u: 960.0,
            contact_v: 600.0,
            contact_sigma_v: 3.0,
            cpe_source: None,
            cpe_quality: 0.9,
            z_pinhole_mm: Some(20000.0),
            z_ground_mm: Some(20100.0),
            chi2: Some(0.4),
            discrepancy_pct: 0.5,
            is_on_ground: true,
            is_clipped: clipped,
            is_out_of_view: false,
            is_stationary: false,
            du_dt: 10.0,
            dv_dt: 2.0,
            yolo_conf: 0.9,
            kalman_innovation_m: 0.1,
            heading_change_deg: 0.5,
            track_age,
            window_dt: 1.0 / 30.0,
            nrc_delta_v_m_s: (nrc_speed_mm_s - speed_mm_s) / 1000.0,
            nrc_speed_3d_mm_s: nrc_speed_mm_s,
            nrc_weight,
            is_converged: true,
            smoothed_speed_kmh: nrc_speed_mm_s * 0.0036,
        }
    }

    // Tüm CLI değerlendirme kiplerinin doğru çözümlendiğini doğrular
    #[test]
    fn test_eval_mode_parse() {
        assert_eq!(EvalMode::parse("zero-prior-vlm").unwrap(), EvalMode::ZeroPriorVlm);
        assert_eq!(EvalMode::parse("class-prior").unwrap(), EvalMode::ClassPrior);
        assert_eq!(EvalMode::parse("calibrated-cam").unwrap(), EvalMode::CalibratedCam);
        assert_eq!(EvalMode::parse("oracle").unwrap(), EvalMode::Oracle);
        assert!(EvalMode::parse("invalid-mode").is_err());
    }

    // Class-Prior kipinin araç modeli veya kamera klasör adından hiçbir gizli bilgi okumadığını doğrular
    #[test]
    fn test_class_prior_never_peeks_vehicle_or_camera() {
        let tmp = Path::new("/tmp/vlm_unused");
        let (s_mazda, _) = build_scene_for_mode(
            EvalMode::ClassPrior,
            Path::new("datasets/vs13/Mazda3/Mazda3_101.MP4"),
            "Mazda3",
            false,
            &[2, 5, 7],
            tmp,
            "car, bus, truck",
        )
        .unwrap();
        let (s_peugeot, _) = build_scene_for_mode(
            EvalMode::ClassPrior,
            Path::new("datasets/vs13/Peugeot208/Peugeot208_50.MP4"),
            "Peugeot208",
            false,
            &[2, 5, 7],
            tmp,
            "car, bus, truck",
        )
        .unwrap();
        let (s_fore_t1, _) = build_scene_for_mode(
            EvalMode::ClassPrior,
            Path::new("datasets/forespeed/Eufy/T1P1.mp4"),
            "Eufy",
            true,
            &[2, 5, 7],
            tmp,
            "car, bus, truck",
        )
        .unwrap();

        assert_eq!(s_mazda.ball_diameter_mm.value, 2060.0);
        assert_eq!(s_peugeot.ball_diameter_mm.value, 2060.0);
        assert_eq!(s_fore_t1.ball_diameter_mm.value, 2060.0);
        assert!(s_mazda.reference_speed_kmh.is_none());
        match (s_mazda.camera, s_fore_t1.camera) {
            (CameraSpec::Hfov(h1), CameraSpec::Hfov(h2)) => {
                assert_eq!(h1.value, 70.0);
                assert_eq!(h2.value, 70.0);
            }
            _ => panic!("Beklenen CameraSpec::Hfov"),
        }
    }

    // Calibrated-Cam kipinin kamera HFOV bilgisini kullanırken araç genişliğini gizli tuttuğunu doğrular
    #[test]
    fn test_calibrated_cam_never_peeks_vehicle_width() {
        let tmp = Path::new("/tmp/vlm_unused");
        let (s_vs13, _) = build_scene_for_mode(
            EvalMode::CalibratedCam,
            Path::new("datasets/vs13/Peugeot208/Peugeot208_50.MP4"),
            "Peugeot208",
            false,
            &[2, 5, 7],
            tmp,
            "car, bus, truck",
        )
        .unwrap();
        let (s_eufy_t1, _) = build_scene_for_mode(
            EvalMode::CalibratedCam,
            Path::new("datasets/forespeed/Eufy/T1P1.mp4"),
            "Eufy",
            true,
            &[2, 5, 7],
            tmp,
            "car, bus, truck",
        )
        .unwrap();

        assert_eq!(s_vs13.ball_diameter_mm.value, 2060.0);
        assert_eq!(s_eufy_t1.ball_diameter_mm.value, 2060.0);
        match (s_vs13.camera, s_eufy_t1.camera) {
            (CameraSpec::Hfov(h_vs13), CameraSpec::Hfov(h_eufy)) => {
                assert_eq!(h_vs13.value, 64.5);
                assert_eq!(h_eufy.value, 108.0);
            }
            _ => panic!("Beklenen CameraSpec::Hfov"),
        }
    }

    // Kare seçiminin pass_time_sec'ten tamamen bağımsız ve yalnızca geometrik kapıya dayalı olduğunu doğrular
    #[test]
    fn test_label_free_selection_strictly_geometric() {
        let records = vec![
            // Çok küçük kutu (< 70 px) -> dışlanmalı
            make_record(0, 1.0, 45.0, 20000.0, 20500.0, 2.0, 10, false),
            // Isınmamış iz (track_age < 4) -> dışlanmalı
            make_record(1, 2.0, 150.0, 20000.0, 20500.0, 2.0, 2, false),
            // Kırpılmış kutu -> dışlanmalı
            make_record(2, 3.0, 300.0, 20000.0, 20500.0, 2.0, 10, true),
            // Geçerli 3 geometrik kare (farklı zaman damgaları — pass_time_sec yok!)
            make_record(3, 4.0, 120.0, 20000.0, 21000.0, 3.0, 8, false),
            make_record(4, 15.0, 220.0, 20500.0, 21200.0, 4.0, 12, false),
            make_record(5, 42.0, 380.0, 21000.0, 21400.0, 5.0, 15, false),
            // Aşırı geniş kutu (> 0.65 * 1920 = 1248 px) -> dışlanmalı
            make_record(6, 43.0, 1400.0, 21000.0, 21400.0, 5.0, 16, false),
        ];

        let kalman_speeds = select_kalman_eval_speeds(&records, 1920, false);
        let nrc_pairs = select_nrc_eval_pairs(&records, 1920, false);
        let train_recs = select_nrc_training_records(&records, 1920, false);

        assert_eq!(kalman_speeds.len(), 3);
        assert_eq!(nrc_pairs.len(), 3);
        assert_eq!(train_recs.len(), 3);
        assert_eq!(train_recs.iter().map(|r| r.frame_idx).collect::<Vec<_>>(), vec![3, 4, 5]);
    }

    // Ablasyon bayraklarının zemin düzlemi ve CPE modelini doğru biçimde kapattığını doğrular
    #[test]
    fn test_ablation_overrides() {
        let mut scene = build_class_prior_scene(vec![2, 5, 7]);
        assert!(scene.ground.is_some());
        apply_ablation_overrides(&mut scene, true, Some("none"));
        assert!(scene.ground.is_none());
        assert!(scene.cpe_model.is_none());
    }
}
